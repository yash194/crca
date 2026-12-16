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

## Probe T4 healing in Terran 5v5

The T4 probe enables StarCraft II's score interface and reads
`score_details.total_healed.life` before and after each decision. It runs a
full-health control and a controlled heal with one injured ally and one Medivac,
then samples ordinary random episodes. The controls check whether the score's
change agrees with the recipient's observed HP gain. The probe writes diagnostics
in its own run folder, with the native reward recorded alongside the healing data.
If the debug HP command leaves the ally uninjured, the positive control falls
back to a fresh battle and waits for an enemy to damage a living ally in heal
range. The summary records the injury source and any debug attempt. A positive
score during combat is recorded even if simultaneous damage prevents a clean HP
comparison.

```sh
python -m crca.t4_probe --output runs/t4_probe
python -m crca.t4_probe --output runs/t4_probe_fine --sample-game-loops
python -m crca.t4_probe --output runs/t4_combat --episodes 0 --injury-source combat
```

The optional finer observations divide one normal simulator decision interval into
single game loops. The policy still sends one joint command for the interval.
Use `--episodes 0` to run just the two controls, `--injury-source combat` to start
with normal combat damage, or `--no-controls` to collect only random rollouts.

Read `summary.json` for the control results and `steps.jsonl` for the
counter values, allied HP, energy, heal commands, order targets, and action errors.
A positive score delta is assigned to a Medivac when it was the only living one
at the start of the step. Steps with several possible healers retain the team
total and leave each Medivac's amount unknown. The T4 probe also labels when a
zero came from an omitted protobuf scalar in an otherwise present score message.
When the score message itself is unavailable, the healing value stays unknown.

## Probe T1 effective attacker damage

On `t4rewardtest`, run all three controlled Terran 5v5 cases with:

```sh
python -m crca.t1_probe --output runs/t1_damage_controls
```

The probe runs one attacker against a surviving target, one attacker through a
lethal hit, and two attackers sharing a target. The other allied slots are
Medivacs. The lethal case weakens the target through ordinary attacks and uses
an observed death to cap effective damage at the target's remaining HP. It
compares the lethal HP loss with a typical earlier nonlethal drop as evidence of
possible overkill. Check `lethal_interval` and `lethal_step_t1_by_attacker` in
the summary for the final hit.

Read `summary.json` for each case verdict and `steps.jsonl` for the actual
target HP, change in StarCraft II's team damage counter, cooldown changes and
per-attacker T1 score. The candidate score is effective HP lost divided by
`--damage-ref` (default 20), clipped to the range from zero to one. A disappearing
target needs a death observation before it can be scored as lethal. When both
attackers could have contributed, their individual scores remain unknown and
the target's total effective HP loss is still reported.

The shared-target control also checks whether a nonlethal volley from both
identical Marauders agrees with the damage per hit measured in an earlier solo
case from the same command. If both shots are detected by impact and the total
agrees, `shared_damage_estimate` shows the inferred damage and T1 score for
each attacker. These estimates are for this control. The logs preserve unknown
individual credit for the shared hit.

By default the probe collects intermediate game loops inside each decision for
finer timing. Use `--case single_lethal` to select a particular case. The probe
collects measurements for validation before they are used as training rewards.

## Probe T2 and T3 pair rewards

On `t4rewardtest`, run the controlled cases followed by 20 ordinary Terran 5v5
episodes in a new output directory.

```sh
python -m crca.relational_probe --output runs/t2_t3_verification --episodes 20
```

Use `--episodes 0` for controls only, `--no-controls` for ordinary episodes only,
or `--task t2` and `--task t3` to select one probe. Ordinary episodes use
seeded legal actions with a preference for available attacks and heals. Use
`--policy random` for uniform legal actions.

- **T2** checks a staggered same-target volley, a sole attacker with an eligible
  partner, and an unresolved simultaneous volley. The staggered control uses a
  24-game-loop decision and releases the second attacker after the first
  observed impact. Ordinary battles use the configured step size and one joint
  action per decision. The probe tracks weapon cooldown increases and attack
  orders across decisions and checks observed HP loss against the player damage
  counter. `--shot-window` bounds the pending shot evidence in game loops
  (default 16). The pair score uses `--t2-damage-ref` (default 20 HP).
- **T3** uses an enemy Marauder to wound the friendly Marauder while the
  airborne Medivac stays close. The setup and waits use eight-game-loop
  decisions. The Medivac closes the gap when healing is out of range, and
  the wounded Marauder moves toward it. A control retries with the original
  combat layout if the isolated layout fails. A verified heal opens the test
  window. Only the scheduled attack decision uses 24 game loops so the shot
  can land. The controls check a hit on the final window decision, a hit after
  the window, and a window cut short after the heal. The trace records HP,
  positions, and heal availability before and after each control step.
  A positive heal is assigned only
  with a sole possible healer, a unique recipient supported by orders or
  commands, and matching observed HP gain. `--window` defaults to 3 decisions
  after the heal, and `--t3-heal-ref` and `--t3-damage-ref` default to 20 HP each.

To rerun only the three T3 controls, use a fresh output directory.

```sh
python -m crca.relational_probe --task t3 --episodes 0 --output runs/t3_controls_v3
```

`summary.json` reports control verdicts and, for ordinary episodes, eligible
pair decisions, verified positives, verified zeros, and masked labels with
reasons. `steps.jsonl` records commands, game loops, hit evidence, damage
counter reconciliation, and healing evidence. `pairs.jsonl` records the
T2/T3 scores, including the shared enemy or the post-heal window. A masked
score is `null`. The command exits with status 2 when a control is inconclusive
or an ordinary episode is interrupted, and retains the run logs for inspection.

## Train with T1–T5 rewards

On `t4rewardtest`, enable the measured task objectives in the Phase 3 trainer.

```sh
python -m crca.phase3 train --task-rewards --output runs/tasks_smoke \
  --updates 2 --eval-episodes 2 --no-eval-at-start
```

The trajectory records T1 per allied slot, T2 per same-role combat group, T3
per Medivac/combat role group, and T4 once for the support group. T5 uses the
native SMACv2 reward. Pair scores are averaged within the eligible role groups.
An unresolved pair masks its group for that decision. T3 uses the next three
decisions and stores its score at the heal decision after the window closes.
Rollout and evaluation collect game-loop evidence with one joint action per
decision. This adds simulator calls to collect attribution data.

The roadmap defines each `J_k` as a discounted return. The trainer reports
`C_k = -J_k` for episodes with complete measurements for that task, using the
trainer's discount. Each task also has a masked TD loss and a policy-gradient
term based on the frozen critic's legal-action counterfactual advantages.
The native T5 weight is 1. The initial weights for T1–T4 are 0.1 each. T1
retains the Medivac measurement and fits its value channel. The Medivac
actor gets direct healing credit through T4 when its weight is positive.
Native reward, win rate, and native value calibration remain available in the
usual fields.

The `task_rewards` object in a training config enables this mode and can
override `weights` in T1–T4 order, `window`, `shot_window`, `t1_damage_ref`,
`t2_damage_ref`, `t3_heal_ref`, `t3_damage_ref`, and `t4_heal_ref`. All reference
scales default to 20 HP. The configured weights apply to both the task TD and
actor losses. Start a fresh run for the task heads. Task-enabled checkpoints
can resume with their saved configuration.

- `task_measurements.jsonl` contains raw measurements, scores, and pair-level attribution from training and evaluation.
- `updates.jsonl` contains `task_losses` and `task_costs`, with label and mask counts. `evaluations.jsonl` reports held-out `task_costs`.
- `last_batch.npz` stores task rewards and eligibility. `python -m crca.phase3 inspect` shows their masks, TD targets, and values for the selected step.
