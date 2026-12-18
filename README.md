# CRCA on SMACv2

Phase 1 defines the five concurrent objectives and implements the Terran 5v5 environment adapter, random-policy rollouts, padded episode batches and a replay check. See [the implementation plan](CRCA_SMACv2_Implementation_Plan.md#phase-1) for the acceptance criteria and subsequent phases.

## Run Phase 1

From this directory, use the existing Python 3.11 environment with the SMACv2 dependencies. In a fresh Git checkout, run `git submodule update --init -- smacv2` before installing the local checkout with `python -m pip install -e ./smacv2`. Set `SC2PATH` if PySC2 does not find your StarCraft II installation. The map loader checks the installation's `Maps/` and `SC2Data/Maps/` directories and the bundled checkout. Pass `--map-file` to select a specific copy.

```sh
.venv/bin/python -B -m unittest discover -s tests -v
.venv/bin/python -B -m crca.phase1 run --output runs/terran_phase1 --seed 2026
.venv/bin/python -B -m crca.phase1 inspect runs/terran_phase1/rollouts/baseline_batch.npz --episode 0 --step 0
```

The default run requests 10 real smoke episodes, a separate 100-episode random baseline and a replay of one fixed action trace from a fresh StarCraft II process. The output directory must be new. For a quick live check pass `--smoke 1 --baseline 0 --no-replay`.

| Run artifact | Contents |
|---|---|
| `config.json`, `runtime.json`, `schema.json` | Resolved settings and seeds, runtime revisions and game build, map checksum and feature names |
| `scenarios.jsonl`, `episodes.jsonl` | Exact reset configurations, sampled slots and spawn coordinates, returns, outcomes, support coverage, timing and excluded attempts |
| `rollouts/*_batch.npz` | Up to five complete episodes per split, with final frames, masks and shifted-action reconstruction through `EpisodeBatch` |
| `replay_trace.json` | Reset configuration, fixed actions, rewards, episode boundaries and frame checksums |
| `summary.json` | Win rate, returns, throughput, outcome and coverage counts, integrity results and replay agreement |

## Data and objective definitions

The [Terran config](configs/terran_5v5.json) follows the bundled Terran YAML and enables `state_timestep_number`. The expected native schema has 5 slots per team, 82 observation values per ally, 121 global state values, 11 action IDs and a 200-step limit. The central state includes normalized time, the previous joint action and the native shared cooldown/energy field. The regime descriptor contains the three configured unit-type probabilities and the reflected-spawn probability.

The [objective definitions](crca/objectives.py) resolve group membership by each episode's actual sorted allied slots. T1 uses individual slots, T2 uses same-role groups with at least two members, T3 uses pairs of present roles, T4 uses Medivacs, and T5 uses the full team. The group function can restrict membership to living agents. These are the participant definitions for later diagnostics. Each rollout stores the scalar SMACv2 team reward, and the native `battle_won` flag supplies the win metric.

The native finite horizon is terminal under this configuration. A continuing cutoff retains the final frame and permits bootstrapping. Dead units occupy their original slots with a forced no-op. The adapter records the local revision's visibility behavior. An unseen enemy can clear earlier enemy features during observation construction, as demonstrated by the test fixture.

## Verification on this workspace

The scripted tests exercise the native schema and action mapping, reset and termination handling, visibility, deterministic scenario generation, reward preservation, episode padding, the run artifacts and replay. The installed StarCraft II build 98745 exited during startup before PySC2 could connect. The live smoke episodes, baseline and replay are pending an API-capable launch. [Live run summary](runs/phase1_live/summary.json)

## Run Phase 2

Phase 2 uses PyTorch for five independent recurrent actors. Each slot has a 64-unit GRU and a policy head with a 64-unit hidden layer. The actor reads its own observation, one-hot previous action and unit type. The policy head also receives the regime descriptor. The rollout collector resets the actors' hidden states at the start of each episode.

```sh
.venv/bin/python -m pip install torch
.venv/bin/python -B -m unittest discover -s tests -v
.venv/bin/python -B -m crca.phase2 --output runs/terran_phase2 --seed 2026
```

The default run samples masked categorical actions for ten episodes. Pass `--greedy` for deterministic action selection with ties resolved by lowest legal action ID. The run saves `initial_actor.pt`, scenario manifests, per-step actor traces and an `actor_batch.npz`. Its summary reports probability normalization, illegal action mass, recurrent replay agreement, and entropy and action counts by unit type. Normalized entropy uses decisions with at least two legal actions.

To use the policy outputs in a subsequent phase, load the batch with `EpisodeBatch.load` and call `actors.replay(batch)`. This reconstructs recurrent state from the beginning of each episode. It returns policy distributions for all frames, including the final observation, and selected log probabilities and entropy for valid living decisions.

## Run Phase 3 on another machine

Use a Git clone with submodules initialized or copy the project, including the contents of `smacv2/`, `crca/`, `configs/` and `tests/`. For a Git clone, initialize the submodule with `git submodule update --init -- smacv2`. The file `smacv2/smacv2/__init__.py` should exist before installation. Create a Python 3.11 environment and install the local SMACv2 package and PyTorch. StarCraft II must expose its local API. Set `SC2PATH` to the installation directory if PySC2 cannot find it.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -e ./smacv2 torch
.venv/bin/python -B -m unittest discover -s tests -v
```

Start with one real update and two held-out episodes. Supply a new output directory for each run.

```sh
.venv/bin/python -B -m crca.phase3 train --output runs/phase3_smoke \
  --seed 2026 --updates 1 --eval-episodes 2 --no-eval-at-start
.venv/bin/python -B -m crca.phase3 inspect runs/phase3_smoke --episode 0 --step 0
```

The default toy configuration runs to approximately 2,500 training environment steps, with up to four complete episodes per update and eight fixed held-out scenarios at step zero, every 500 steps and at the end. A joint action counts as one environment step. The trainer finishes an episode at the budget boundary, so the final number can exceed the requested budget. Held-out episodes use the same frozen categorical policy as rollouts and a separate scenario stream and simulator instance. This keeps the validation return comparison on-policy.

```sh
.venv/bin/python -B -m crca.phase3 train --output runs/phase3_toy --seed 2026
.venv/bin/python -B -m crca.phase3 inspect runs/phase3_toy --episode 0 --step 0
```

The trainer initializes the actors and base critic from the run seed. Use `--device cuda` to place the models on an available CUDA GPU. The default single CPU thread suits this small pilot and can be changed in [the toy config](configs/phase3_toy.json). The learning rates, entropy coefficient and step budget in that config are starting values for the pilot.

| Run artifact | What to inspect |
|---|---|
| `updates.jsonl` | TD RMSE and value scales, actor and critic gradient norms before clipping, policy change on the same histories, entropy, forced decisions, advantages and legal-action value spread |
| `evaluations.jsonl` | Wins and episode counts, timeout rate, returns, length, Q versus realized discounted return, constant-reference RMSE, and target action-value spread. The constant is fitted to complete training episodes and is unavailable at step zero |
| `validation_predictions.jsonl` | Initial predicted and realized discounted return for each held-out episode |
| `episodes.jsonl`, `scenarios.jsonl`, `validation_scenarios.jsonl` | Outcomes, seeds, native reward scaling, team and spawn coverage, and trial interruptions |
| `last_update.npz`, `last_batch.npz` | Latest update's legal counterfactual values, advantages, TD targets, next sampled actions, policy probabilities before and after, and the original episode inputs |
| `latest.pt`, `step_*.pt` | Actor, online critic, target critic, optimizer states and progress. Numbered checkpoints correspond to completed evaluations during training |
| `summary.json` | Completion status, step counts and final validation or failure details |

The inspection command uses zero-based episode and step indices within the latest batch. For a terminal transition, check that the TD target equals its reward. A next action of `-1` marks a step with no bootstrap. For an active agent, compare the recorded action's Q with its policy-weighted counterfactual baseline. Their difference is the cached actor advantage. To see original observations and masks for a transition, run `python -m crca.phase1 inspect <run>/last_batch.npz` with the same indices.

For a startup error, run `python -m crca.phase3 --traceback train` with the same training options and a fresh output directory. If a run directory was created, its `summary.json` also records the traceback.

For the first toy run, check that the rollout and replay log probabilities agree, the TD values and gradients stay finite, and the critic's legal-action value spread is measurable. Read the held-out learning curve alongside these diagnostics. With eight evaluation episodes, each win changes the measured rate by 12.5 percentage points.

To continue the base learner, give `--resume` the previous checkpoint, use a new output directory and set a larger **cumulative** budget.

```sh
.venv/bin/python -B -m crca.phase3 train --resume runs/phase3_toy/latest.pt \
  --output runs/phase3_base_continued --steps 5000
```

Resume restores the next training scenario, optimizer states and target-sampling RNG. It starts a fresh StarCraft II process. Inspect the logged native reward denominator and runtime metadata when comparing resumed runs, since the simulator process state can affect reproducibility.

## Original Phase 4 on `version1`

Fit the shared individual-contribution representation described in Phase 4 of
the **CRCA Detailed Implementation Roadmap**. The encoder maps the online
critic history, selected action (one-hot), unit type and regime descriptor
through a 64-wide hidden layer to a 32-dimensional embedding. A signed linear
advantage head reads that embedding and the regime descriptor. Its target is
the chosen joint action's native target value minus the policy-weighted value
of the agent's legal alternatives, holding other agents' actions fixed.

Use a trained native Phase 3 checkpoint. If one is already available, start
directly with the Phase 4 command. Otherwise, produce a checkpoint first.

```sh
python -m crca.phase3 train --output runs/native_teacher --steps 5000 --eval-episodes 20

python -m crca.phase4 --teacher runs/native_teacher/latest.pt \
  --output runs/phase4_smoke --train-episodes 4 --eval-episodes 2 --epochs 2
```

Phase 4 freezes the actors, online critic and target critic, then collects
disjoint training and validation episode streams using the frozen policy. It
uses online histories for encoder inputs and target histories for detached
advantage labels. Only the shared encoder and advantage head are trained by
the active-agent mean squared error, averaged across valid decision rows.
The default run collects 64 training and 24 validation episodes and optimizes
for 20 epochs. These sizes are starting points for isolated representation
testing. The saved rollout split and fitted weights are available for Phase 5
diagnostics.

| File | What to inspect |
|---|---|
| `config.json`, `runtime.json` | Native teacher identity and SHA-256, seed, model and simulator settings |
| `train_batch.npz`, `validation_batch.npz` | Frozen complete episode batches for subsequent relation experiments |
| `train_targets.npz`, `validation_targets.npz` | Model inputs, active masks, native actual values, legal counterfactual values, policy weights, baselines, advantages, baseline residuals and row provenance |
| `metrics.jsonl` | Initial and per-epoch training/validation MSE, MAE, target/prediction scale, prior constant MSEs, skill, sign accuracy and coverage, role-wise and choice-only metrics |
| `contribution.pt`, `*_predictions.npz` | Trained shared model, teacher metadata, embeddings and predicted advantages in fixed slots |
| `summary.json` | Native rollout results, frozen-teacher and counterfactual identity checks, and held-out prediction gate |

The constant comparisons predict zero and the mean advantage estimated on the
training split, using the same per-decision weighting as the loss. Advantage
sign accuracy is reported on labels above `--sign-threshold` (default 0.001).
The completion gate records whether held-out prediction MSE beats the stronger
constant baseline. A completed smoke run establishes execution. Representation
quality requires a sufficiently informative native teacher and held-out data.

## Original Phase 5 on `version1`

Learn relational representations from the completed Phase 4 run, using the
same native Phase 3 checkpoint and the original disjoint rollout batches.
The actors, online/target critics and contribution model stay frozen. Phase 5
trains the shared query, key and value projections and a symmetric signed pair
head. The saved batches allow this stage to run offline without a StarCraft II
process.

```sh
python -m crca.phase5 --teacher runs/native_teacher/latest.pt \
  --phase4 runs/phase4_smoke --output runs/phase5_smoke --epochs 2
```

For the full isolated experiment, point `--phase4` at the 64-training-episode,
24-validation-episode Phase 4 run and use `--epochs 20` (default). Keep the
original `contribution.pt`, `train_batch.npz`, `validation_batch.npz`,
`scenarios.jsonl` and `validation_scenarios.jsonl` together in that directory.
The contribution checkpoint's teacher hash is checked against `--teacher`.
Use a fresh output directory for each experiment.

For each valid decision, the frozen encoder produces an `N × 32` contribution
matrix. Shared bias-free query, key and value projections compute scaled
dot-product attention with dead slots and self-edges masked. The residual
`C_tilde = C + beta * W @ V` uses `beta=1` by default. A shared
`64 → 64 → 1` linear-output pair head averages the two input orders to predict
one signed interaction for each unordered living pair.

The frozen target critic evaluates `Q(actual) - Q(replace i) - Q(replace j) +
Q(replace both)` consistently across the four joint actions, reusing cached
single replacements. The default replaces living agents' actions with legal
stop (action 1). If stop is unavailable, a legal replacement is sampled from
the frozen policy. `--replacement policy` is a separate seeded experiment
that samples a replacement for each living slot. All pair evaluations hold
the state, target histories and other agents' actions fixed. If either
replacement equals its recorded action, the interaction target is exactly
zero. Training uses mean squared error over unordered living pairs per
decision, then averages valid decisions (including zero loss for decisions
with fewer than two living agents).

| File | What to inspect |
|---|---|
| `config.json` | Teacher and encoder hashes, Phase 4 split provenance, replacement mode and seed |
| `train_targets.npz`, `validation_targets.npz` | Individual contributions, recorded/replacement actions, actual/single/double critic values, signed labels, masks and row provenance |
| `metrics.jsonl` | Epoch 0 and later pair MSE, MAE, signed accuracy, coverage, zero and train-mean baselines, skill, same-role/cross-role/support and individual role-pair metrics |
| `metrics.jsonl` attention diagnostics | Row-sum and masking errors, prediction symmetry, entropy by living-agent count and query/key/value/pair-head gradients |
| `relation.pt`, `*_predictions.npz` | Trained attention and pair head, enriched `N × 32` contexts, `N × N` attention and signed pair predictions |
| `summary.json` | Frozen-module, split, legality and four-value identity checks; held-out skill gates for all pairs and both-changed pairs |

Examine held-out error against the stronger constant baseline, especially for
pairs with both actions replaced. A high proportion of unchanged replacements
can make all-pair errors artificially small. Inspect target spread, sign
coverage and attention entropy alongside the numerical correctness gates.
Phase 6 will use the relational representations in the native team critic.

## Original Phase 6 on `version1` — joint native relational CRCA

The complete Version 1 learner activates the Phase 4 encoder and Phase 5
attention after native Phase 3 warm-up. The reference activation initializes the
new modules with a recorded seed, preserves the existing online and lagged
target base critic, actors, Adam moments and next training scenario, and adds a
near-zero correction MLP. The isolated Phase 4 and 5 runs remain diagnostic
experiments. The same native Phase 3 checkpoint is sufficient to start Phase 6.

For each joint action, the critic computes

```text
c_i     = contribution_encoder([critic_history_i, one_hot(action_i), type_i, z])
C_tilde = masked_self_attention(C)
Q_total = B(b) + F([b, flatten(C_tilde)])
L_TD    = 0.5 * mean_valid((stop_gradient(y) - Q_total)^2)
L_total = L_TD + lambda_c * L_c + lambda_r * L_r
```

Here `b` is the original 500-wide critic input in the default 5v5 regime,
and the correction receives 660 features. The target includes only the
forward-path networks (critic GRUs, base, encoder, attention and correction).
Every legal replacement and sampled bootstrap action recomputes the
action-dependent embeddings, attention and correction. Pair targets reuse the
cached actual and single-replacement values. All teacher labels are detached
and cached before the online update. The same native actor loss uses the cached
full-critic individual advantages, with the actors remaining decentralized.

### Run from a trained native checkpoint

Start with a one-update smoke test. Use the exact native Phase 3 checkpoint
you previously used for Phase 4/5 if available.

```sh
python -m crca.phase6 train --teacher runs/native_teacher/latest.pt \
  --output runs/phase6_smoke --updates 1 --eval-episodes 2
```

The default auxiliary coefficients are `--lambda-c 0.1 --lambda-r 0.1`,
with `--beta 1`, legal stop replacements and learned attention. They are pilot
settings. Use the gradient and held-out metrics to choose coefficients on
validation data. `--replacement policy` tests policy-sampled legal baselines.
`--attention-mode uniform` keeps the value projection trainable while fixing
attention to the mean over eligible teammates. Alignment is disabled.

For a complete run starting from scratch, request a warm-up and cumulative
training-step budget. The native parent is saved alongside the joint run.

```sh
python -m crca.phase6 train --warmup-steps 5000 --steps 10000 \
  --output runs/version1_full --eval-episodes 20
```

The parent checkpoint is `runs/version1_full_warmup/latest.pt`. The joint run
is `runs/version1_full`. `--steps` counts native environment decisions including
warm-up. A full episode may cross the requested boundary. If `--steps` is
omitted, the Phase 3 training configuration's step budget is added to the
parent's count. `--updates` caps new joint updates only. Training and validation
episode budgets, evaluation cadence and thread settings use `--training-config`
(the ordinary `configs/phase3_toy.json` by default). Phase 6 inherits the parent
environment, network widths, native learning settings and seed.

To continue a joint checkpoint, choose a fresh run directory and a larger
cumulative step budget. The original auxiliary configuration, optimizer state,
target lag, replacement/TD RNG and fixed diagnostic data are restored.

```sh
python -m crca.phase6 train --resume runs/version1_full/latest.pt \
  --output runs/version1_continue --steps 15000
python -m crca.phase6 inspect runs/version1_continue --episode 0 --step 0
```

### Matched pilot and metrics

Use the same native parent, cumulative step budget, episode budget and
validation scenarios for a native-only control and the relational learner.
For example, given a warm-up parent trained through 5000 steps:

```sh
python -m crca.phase3 train --resume runs/native_teacher/latest.pt \
  --output runs/base_control --steps 10000 --eval-episodes 20 --eval-at-start
python -m crca.phase6 train --teacher runs/native_teacher/latest.pt \
  --output runs/relational --steps 10000 --eval-episodes 20
python -m crca.phase6 compare --base runs/base_control --relational runs/relational
```

The comparison checks matched scenario IDs, seeds and parent hash, reports
paired native win and return differences at common requested evaluation
budgets, and includes actual environment steps to expose boundary overshoot.
Repeat the relational command with `--attention-mode uniform` and a new output
directory for the attention control.

| Artifact | What to inspect |
|---|---|
| `activation.json`, `config.json`, `schema.json` | Parent provenance, warm-up step count, initialization seed, preserved target lag, module sizes |
| `updates.jsonl` | TD, individual and pair losses, weighted losses, each loss's gradient on each critic module, full-critic actor gradients, entropy, KL, returns, Q/base/correction RMS, memory and evaluation counts |
| `updates.jsonl` → `relational_credit` | Current individual and pair MSE, constants, skill, signed credit, role slices, attention entropy and masking, four-value identity and replacement counts |
| `evaluations.jsonl` → `target_counterfactuals` | Held-out current credit metrics and `fixed_diagnostic` metrics, native win rate, return and Q calibration, with actual and requested evaluation budgets |
| `fixed_diagnostic_batch.npz`, `fixed_diagnostic_targets.npz` | First joint held-out batch and its original target snapshot; repeat evaluation uses the same data and labels to measure representation drift |
| `last_update.npz`, `last_batch.npz` | Pre-update teacher targets, legal alternative values, actual/single/double Q values, predicted advantages, attention, enriched contexts and pair masks |
| `latest.pt`, `step_*.pt`, `summary.json` | Resumable native/relational experiment state and final run status |

The initial evaluation reports correction RMS relative to base RMS before
joint updates. The auxiliary metrics on fresh batches use the current teacher;
the fixed diagnostics retain their initial targets and baseline constants. An
evaluation before the first joint update uses zero as the constant predictor;
later fresh evaluations use the preceding training batch's fitted constants.
Keep the initial evaluation enabled for a fixed probe at activation. Runtime
gradient metrics are computed before clipping and include both raw and weighted
loss contributions. Process peak RSS is a lifetime process high-water mark;
CUDA peak allocated memory is measured per update when using CUDA.
