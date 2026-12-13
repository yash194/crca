# CRCA on SMACv2 · Sequential implementation and testing plan

**Start with Phase 1.** The first deliverable is a reproducible batch of real Terran 5v5 episodes collected with a random legal policy. You should be able to inspect one transition, explain every input, and reproduce the episode setup before building a network.

This plan covers **Continual Relational Credit Assignment (CRCA), Steps 1–10, in one SMACv2 regime**. It follows the eight phases of the roadmap. Each numbered phase builds on the last accepted version. Within a phase, finish each lettered checkpoint before adding the next component.

| Phase | Build and verify | Research steps | Evidence to carry forward |
|---|---|---|---|
| [1](#phase-1) | Environment adapter and rollout buffer | 1–3 | Verified episodes, schema and random baseline |
| [2](#phase-2) | Independent recurrent actors | 1–3 | Legal, reproducible local policies |
| [3](#phase-3) | Base critic, counterfactuals and policy learning | 4, 9 | Warm-up checkpoint and learning curves |
| [4](#phase-4) | Individual contribution encoder and head | 5 | Held-out advantage prediction results |
| [5](#phase-5) | Directed attention and signed pair predictions | 7 | Interaction tests and pair errors |
| [6](#phase-6) | Full relational critic and joint training | 7–9 | Matched base and full runs |
| [7](#phase-7) | Optional cosine alignment | 6, 8 | Controlled alignment comparison |
| [8](#phase-8) | Evaluation, ablations and credit validation | 10 | Reproducible results per training seed |

**How the phases fit the training algorithm.** The roadmap separates development into eight phases. The final trainer has two main stages, base warm-up and full relational training. Phases 4 and 5 use frozen checkpoints to debug the new modules independently. For the reference training run, activate the new modules immediately after warm-up as specified in Algorithm 1. Keep any extra pretraining as a separately labelled experiment and account for its cost. Phase 7 can be skipped.

## Decisions to keep fixed during development

- **Learning signal.** Use the single configured SMACv2 team reward. Measure win probability separately. The five concurrent objectives cover individual performance, same-role cooperation, cross-role cooperation, support and collective coordination. Their rewards and the function connecting them to wins are undefined. Use diagnostics in Phase 8 and leave additional reward functions and task value heads out of this implementation.
- **Information boundary.** During execution each actor sees only its local history, own type, legal actions and permitted regime descriptor. Global state, other agents' private histories, target networks and relational modules stay on the training side.
- **Architecture.** Follow the roadmap's independent GRU and policy head per allied slot and independent critic GRU per slot. Share the contribution, relation, correction and optional alignment networks across agents where applicable. Recompute slot types each reset. A slot can change role across episodes.
- **Scope.** Start with one-step TD and fresh on-policy batches. Multi-step TD is an optional later comparison. Continual storage, transfer and forgetting experiments belong to Steps 11 onward.

### Suggested project layout

Keep the local `smacv2/` checkout as the environment dependency. Build a sibling `crca/` package, with `tests/`, `configs/` and `runs/` at the project root. Filenames below are proposed deliverables. Only this plan exists for CRCA so far.

| Location | Responsibility |
|---|---|
| `crca/env_adapter.py`, `rollout.py`, `batch.py` | Normalize the SMACv2 interface and store complete episodes |
| `crca/actor.py`, `critic.py`, `counterfactual.py` | Local policies, recurrent central critic and detached target calculations |
| `crca/contribution.py`, `relation.py`, `alignment.py` | Independently testable credit modules |
| `crca/learner.py`, `train.py`, `evaluate.py`, `metrics.py` | One update loop with phase switches, experiment entry points and logging |
| `configs/terran_5v5.yaml` | Resolved environment settings, model settings, seeds, budgets and feature switches |
| `runs/<run_id>/` | Resolved config, versions, scenario manifest, episode and update logs, checkpoints and phase verdict |

### How to decide when to advance

1. **Correctness is mandatory.** Stop on illegal actions, nonfinite values, data leakage, broken target isolation or failed numerical fixtures. In float32 start with absolute tolerance `1e-6` for probabilities and `1e-5` for scalar versus batched calculations on small fixtures. Use exact comparisons for masks and integer indices.
2. **Learning needs evidence.** A module should fit a small, learnable frozen example before a long run. Check generalization on separate episodes. If the target is nearly constant, mark the test inconclusive and collect more informative examples. A low absolute loss can be trivial.
3. **A performance gain is a research result.** A correct component may fail to improve wins. Preserve that result, diagnose it, and compare variants under equal budgets. Never silently discard a seed or select a checkpoint using the final test set.
4. **Save a verdict after every phase.** Record the parent checkpoint, changed components, test results, measured values with denominators, failures, and a decision of pass, investigate or blocked. Re-run earlier correctness tests after every change.

All numerical budgets, thresholds and widths below are **proposed starting points** unless identified as local environment settings. They are not measured results.

## Phase 1

### Establish the environment and random baseline

**Question.** Can the learner trust the data it will receive? Build the environment adapter, rollout collector, padded batch and `tests/test_env.py` plus `tests/test_batch.py`. No neural networks yet.

#### 1A · Verify the exact environment

1. Verify the imported `smacv2` path resolves to this checkout, record its commit, and check the SC2 installation, game build, PySC2 and map availability. The local map registry resolves `10gen_terran` to `SMAC_Maps/32x32_flat.SC2Map`. Check that the game can load it.
2. Start from [the Terran YAML](smacv2/smacv2/examples/configs/sc2_gen_terran.yaml). Pass a deep copy of its `env_args` to `StarCraftCapabilityEnvWrapper`. The wrapper modifies nested configuration entries. The standalone random-agent example uses 10 vs 11, so use the YAML for this experiment.
3. Keep 5 allies, 5 enemies, difficulty 7, step multiplier 8, unit ranges enabled, standard action masking and non-conic vision. The map limit is 200 decisions. Keep the configured positive, scaled team reward. Set **`state_timestep_number=True`** to include normalized time in the critic state. Leave `state_last_action=True`, `obs_last_action=False` and `obs_timestep_number=False`.
4. Use configured Marine, Marauder and Medivac probabilities 0.45, 0.45 and 0.10 with the 0.5 reflected/surrounded spawn mixture. The generator rejects all-Medivac teams and copies the allied composition to the opponent for 5v5. A Medivac is not guaranteed. For this fixed regime use the proposed descriptor `z = [0.45, 0.45, 0.10, 0.50]`. Do not reveal sampled enemy positions or hidden composition to actors.
5. Call `get_env_info()`, then `reset()`. Inspect actual observations, state, feature names, capabilities and masks. Compare against the source-derived expectations below. Allocate tensors from the verified interface.

| Quantity | Expected for this configuration | Check |
|---|---:|---|
| Action width A | 11 | 0 dead no-op, 1 stop, 2–5 north/south/east/west, 6–10 target slots |
| Local observation O | 82 | 4 movement + 5 × 8 enemy + 4 × 8 other ally + 6 own |
| Own type U | 3 | Marine, Marauder, Medivac in that order. Reshape flat capabilities to [5,3] for this config |
| Native global state S | 120 before enabling time, 121 after | 5 × 7 allies + 5 × 6 enemies + 5 × 11 previous actions + optional time |
| Recurrent input width | 96 | 82 observation + 11 previous action + 3 explicit own type, as specified by the method |

Use the native combined cooldown/energy channel initially. It holds energy for Medivacs and cooldown otherwise. If testing the PDF's separate channels later, split by unit type, zero the unused channel and version the resulting 126-wide state. The explicit own type also appears in the observation. Preserve the specified recurrent input and document this redundancy. Add neither previous actions nor time twice to the state.

#### 1B · Capture one correct episode

- On reset, cache the **actual sorted ally slots** and their types. Use zero previous-action vectors initially. At each decision use the current local observations, global state and `get_avail_actions()`. A dead agent has only action 0. A live agent always has stop available. For Medivacs, target slots index eligible allies. For other Terran units they index enemies.
- Cache each frame once, including the one returned by reset. In this checkout `get_obs()` shuffles observation processing and updates visibility bookkeeping. In `get_obs_agent()` an unseen enemy can clear the entire enemy feature matrix inside the enemy loop. Add a fixture with a visible enemy followed by an unseen one and record the behavior. If changing simulator behavior later, version the fix and rerun all controls under the same version.
- Sample uniformly over legal actions, step the joint action once, and store the returned scalar reward unchanged. Read the next frame before resetting. Use `info["battle_won"]` for outcomes. A battle can end with Medivacs still alive. Never infer wins from reward magnitude.
- Preserve separate `terminated`, `truncated` and `bootstrap_allowed` fields. For the initial finite-horizon experiment, keep `continuing_episode=False` and treat the native horizon as terminal. Record native timeouts separately via the change in `env.timeouts`. The local code sets `info["episode_limit"]` only in continuing mode. An external cutoff on a continuing trajectory can bootstrap only from a valid final frame. Test a genuine battle ending on the last allowed step.
- A protocol error can return `(0, True, {})`. Quarantine that episode and log the restart. Validate reset output after retries. Use a fresh environment or a controlled restart for interrupted first episodes. Always close the environment.

#### 1C · Batch and reproduce episodes

Let B count episodes and T be the longest transition sequence in the batch. With N allied slots, keep the following contract throughout all phases.

| Stored data | Shape | Validity rule |
|---|---|---|
| Observations, states | `[B,T+1,N,O]`, `[B,T+1,S]` | Include the final frame |
| Available actions, alive | `[B,T+1,N,A]`, `[B,T+1,N]` | Boolean, taken at the indexed frame |
| Chosen actions, shared rewards | `[B,T,N]`, `[B,T]` | Integer action IDs and one scalar reward per transition |
| Terminated, truncated, bootstrap allowed, filled | Each `[B,T]` | Boolean. Filled is true only for real transitions |
| Unit type, regime descriptor | `[B,N,U]`, `[B,Z]` | Static within an episode in this regime |

Build previous actions by shifting within each episode. Keep the final action for the final frame. Use the **pre-action** alive mask for policy and credit losses so a unit's last living action counts. Exclude padding before policy normalization or supply a safe dummy mask and remove its outputs. Test unequal lengths by changing padded values and checking that valid outputs and losses stay unchanged.

**Reproducibility check.** Seed Python, NumPy, PyTorch when introduced, and SC2 separately. The local distribution objects create private `default_rng()` instances, including nested position generators. Seed them explicitly in the adapter or replay saved reset configurations. Save actual teams and spawn coordinates, plus initial observation and state checksums. Replay a fixed action trace twice. Distinguish differences in scenario generation from simulator variation. Log the reward scaling denominator because this checkout derives part of `max_reward` from the first episode's enemy health.

| Measure | First test and decision | If it fails |
|---|---|---|
| Shape mismatches, illegal selections, live no-ops, dead non-no-ops | Zero across 10 smoke episodes and the baseline | Inspect wrapper arguments, slot order and mask timing |
| Reward and transition integrity | Sum of stored rewards equals the live episode total within tolerance. Last valid frame exists for every episode | Check resets, reward scaling, duplicate steps and off-by-one indexing |
| Outcome accounting | Wins + losses + draws/timeouts reconcile to completed episodes. Report excluded runs separately | Inspect timeout counters, Medivac-only endings and restart handling |
| Scenario coverage | Count compositions, spawn modes, support-present episodes, healing opportunities, deaths and timeouts | Add controlled fixtures for missing cases. Keep them separate from the random baseline |
| Random performance | Over 100 suggested episodes record wins/count, mean discounted and raw return, episode length, timeout fraction and environment steps/s | Inspect a complete trace before interpreting unusual returns |

**Advance when** the integrity tests pass, the scenario replay check is documented, and the random baseline plus a small inspectable batch are saved. Zero random-policy wins alone is acceptable. Keep smoke and development episodes separate from final evaluation.

## Phase 2

### Replace random actions with recurrent local policies

**Question.** Can every agent act legally from its own history? Add `actor.py` and `tests/test_actor.py`. Keep the Phase 1 collector and batch format. Do not start RL optimization yet.

**2A · One agent first.** Feed `[observation, one_hot(previous_action), own_type]` into a 64-unit GRU. Concatenate its output with `z`, then use a 64-unit hidden layer and A logits. Mask illegal logits before softmax. Sample a categorical action during training. Define greedy evaluation with a deterministic tie rule. Handle dead agents as deterministic no-op and exclude them from entropy and policy loss.

**2B · Five independent agents.** Use a module list with a GRU and head per slot. Reset all hidden states at episode boundaries. Replay stored sequences with unchanged weights and gradients enabled. Reconstruct the selected log probabilities from the same observations, masks and previous actions used during collection.

| Test and metric | Advance criterion | First diagnosis |
|---|---|---|
| Largest probability-sum error and illegal probability mass | Row error ≤ 1e-6, illegal mass exactly zero, no invalid samples | Mask polarity, all-masked padding or softmax axis |
| Logits under changes to global state and other agents' private histories | No change with this agent's inputs and mask held fixed | Central information entered the actor |
| Maximum difference between rollout and replay log probabilities | ≤ 1e-5 on a short deterministic float32 fixture | Shifted actions, hidden-state reset, stochastic layers or changed parameters |
| Synthetic sequence loss | Finite, nonzero gradients reach early recurrent inputs and actor weights on a nondegenerate fixture | Hidden states detached or sequences flattened across time |
| Entropy and action frequencies by unit type | Record over 10 episodes, including fraction of forced decisions | Inspect a collapsed policy before training. Compute normalized entropy only where at least two actions are legal |

**Save** the initial actor, rollout trace, mask tests and untrained-policy baseline. Advance after the first four tests pass and the policy completes real episodes. An untrained actor need not beat uniform random.

## Phase 3

### Train the base actor–critic and establish the reference checkpoint

**Question.** Can the base critic learn collective return and supply a useful policy gradient? Add `critic.py`, `counterfactual.py`, `learner.py` and corresponding tests. Keep all contribution, attention, correction and alignment paths disabled.

#### 3A · Learn one scalar joint value

Use separate critic GRUs with the same per-agent input format as Phase 2. Concatenate global state, flattened critic histories, current joint one-hot actions and descriptor into `b`. Feed this through a two-hidden-layer MLP with widths 64 and 64 and a linear scalar output `B`. With the Phase 1 settings and 64-wide histories the proposed input is `121 + 5×64 + 5×11 + 4 = 500`.

Initialize frozen copies of the critic GRUs and base network. Unroll target histories separately from the start of each episode. Use the current masked actor to sample the next joint action only where bootstrapping is allowed.

```text
y = reward                                           if bootstrap is disabled
y = reward + gamma * Q_target(next_frame, next_action) otherwise
delta = stop_gradient(y) - Q_online(current_frame, recorded_action)
L_TD = 0.5 * mean_valid(delta²)
target = (1 - kappa) * target + kappa * online
```

Start with `gamma=0.99` and `kappa=0.005`. Apply the target update after the optimizer step. Test a true terminal with deliberately invalid next inputs to ensure no next policy is evaluated. For a continuing transition with reward 2, next value 28 and current value 25, expect target 29.72 and loss 11.1392.

**Gate.** Verify exact initial copies, the target update equation, zero actor/target gradients during critic learning and padding invariance. On a small fixed batch, freeze labels including sampled actions. Aim for at least 90% MSE reduction on a learnable fixture. If it fails, inspect action encoding, history alignment and optimizer membership before changing capacity.

#### 3B · Calculate individual counterfactual advantages

For each active agent, keep the state, target histories, descriptor and other agents' actions fixed. Evaluate every legal replacement using the target critic. Use one slow loop as the reference and compare it to the batched version.

```text
q_actual = Q_target(recorded_joint_action)
q_i(b)   = Q_target(recorded_joint_action with only i replaced by b)
base_i   = sum over legal b of pi_i(b) * q_i(b)
A_i      = stop_gradient(q_actual - base_i)
```

Cache the values and policy probabilities without gradients before any update. No extra simulator calls are needed. These advantages can have either sign and need not sum to the team reward.

**Gate.** Test actual 20 and baseline 13 gives +7. A single legal action gives zero. The policy-weighted sum of `q_i(b) - base_i` must be zero within tolerance. Check maximum batched versus loop error, illegal replacement count and target gradient count. If every advantage is zero despite diverse legal choices, vary one action at a time and inspect whether the critic uses the joint-action block.

#### 3C · Enable policy learning

Collect fresh episodes with fixed actors. Compute and cache targets and advantages. Update the critic, update target copies, then update actors from the cached advantages using a separate optimizer. Discard the batch after the actor step. Unroll actor GRUs with gradients.

```text
L_actor = -mean_valid(sum_active(log pi_i(recorded_action) * A_i + lambda_H * entropy_i))
```

This is the rollout-average surrogate from Algorithm 1. Sum over living agents, then average over real transitions. Keep that reduction identical across comparisons. Test that a positive advantage raises the chosen probability on a simple isolated example with entropy disabled. Reverse the sign and verify the opposite change.

| Monitor during warm-up | Interpretation and response |
|---|---|
| TD RMSE, mean and spread of Q and targets, gradient norms before clipping | Exploding estimates suggest bad terminal bootstraps, scale changes or target drift. Check 3A first |
| Held-out Q versus observed discounted returns on complete on-policy episodes | Compare RMSE and mean bias against a constant fitted on training episodes. Separate win and loss cases. Realized returns are noisy |
| Advantage mean, standard deviation, quantiles and legal-action value spread | Near-zero spread gives little policy signal. Verify 3B and inspect action dependence |
| Masked entropy, fraction of forced choices, policy gradient norm, policy change on fixed histories | If entropy vanishes early, inspect masks, learning rate and entropy weight. A flat policy with nonzero advantages suggests detached log probabilities |
| Validation win rate, return, timeout rate and length versus environment steps | If return rises without wins, inspect endings and unit survival. Keep win rate as the primary outcome |

**Advance when** 3A–3C pass, a short online run stays finite, and the frozen critic produces measurable action-dependent labels on held-out episodes. If wins remain flat, examine the curves above and extend or tune the base run before attributing changes to relational learning. Save a reproducible warm-up checkpoint and continue a copy as the **base-only control** through the same total budget as Phase 6.

## Phase 4

### Learn individual contributions in isolation

**Question.** How accurately can a shared local representation predict the frozen critic's advantage? Add `contribution.py` and `tests/test_credit.py`.

**4A · Make a stable teaching dataset.** Restore Phase 3. Freeze actors, critic GRUs, base critic and targets. Collect fresh complete episodes, split by episode and scenario before fitting, and cache detached labels from 3B. Save the teacher checkpoint ID and label distribution by role. Keep the frozen data out of subsequent actor updates.

**4B · Train only the contribution encoder and prediction head.** Use online critic histories for inputs and target histories for labels.

```text
c_i     = encoder([h_critic_i, one_hot(action_i), type_i, z])    → 64 → 32
A_hat_i = head([c_i, z])                                         → 64 → 1
L_c     = mean_valid(mean_active((A_hat_i - A_i)²))
```

Use a signed linear output. Set the per-step loss to zero when there are no active agents. Check that predicting 5 for a target of 7 gives loss 4 for a single example.

**Measure** held-out MSE, MAE, target and prediction standard deviations, role-specific errors and sign agreement on labels above a predeclared magnitude threshold. Report coverage of that threshold. Compare against zero and the training-set mean with identical masks and weighting. Use `skill = 1 - MSE_model / MSE_reference` only if the reference error is meaningfully above zero.

**Advance when** only the encoder and head change, inactive examples have no effect, a tiny learnable set can be fit, and held-out errors are reported against both constants. Positive skill against the stronger constant is evidence of predictive value. If absent, inspect label variance and role imbalance. The local encoder lacks some global information the teacher uses, so a residual error is expected. Save the frozen split, predictions and isolated weights for Phase 5 testing.

## Phase 5

### Separate attention from signed interaction learning

**Question.** Can the model distinguish which agents exchange information from whether a pair's actions help or hinder one another? Add `relation.py`, `tests/test_attention.py` and `tests/test_interactions.py`. Freeze the Phase 3 teacher and Phase 4 encoder during these tests.

#### 5A · Directed attention over active agents

Project the contribution rows C into queries, keys and values. Start with width 32 and `beta=1`. Compute scaled dot products, mask dead agents and self-edges before softmax, then form `C_tilde = C + beta * W * V`. Scatter back into fixed slots with inactive outputs zero. Explicitly bypass rows with no valid neighbor.

**Gate.** Test 0, 1, 2 and 5 living agents. For at least two, each living row sums to 1 within tolerance. Otherwise return zero weights. Diagonal and inactive entries must be exactly zero. With two agents each has only one neighbor, so use three or more to test learned attention patterns. Verify joint permutation of agent rows and masks permutes the shared block's output consistently.

#### 5B · Predict symmetric, signed effects

Use legal stop as the initial pair replacement for both living agents. Keep each replacement identical wherever it appears in the four evaluations. Hold histories fixed. First test a scalar reference implementation, then batch unordered active pairs.

```text
Delta_ij = Q(actual) - Q(replace i) - Q(replace j) + Q(replace both)
D_hat_ij = 0.5 * (head(c_tilde_i, c_tilde_j) + head(c_tilde_j, c_tilde_i))
L_r      = mean_valid(mean_unordered_active_pairs((D_hat_ij - stop_gradient(Delta_ij))²))
```

Use a shared `64 → 64 → 1` pair head with signed linear output. Set the per-step pair loss to zero for fewer than two agents. With 5 active agents there are 10 pairs. Train the projections and pair head only.

| Fixture or metric | Expected behavior and diagnosis |
|---|---|
| Additive synthetic critic | Every pair target is zero. Nonzero values suggest inconsistent replacements or indices |
| Synthetic interaction term `k * x_i * x_j` with both indicators 1 and replacements 0 | Recover +k for positive k and a negative value for negative k. Also check `20 - 14 - 12 + 10 = 4` |
| Swap i and j | Pair predictions and targets agree within tolerance. Attention may be asymmetric |
| Replacement equals a recorded action | Target is zero. Log this frequency and report errors separately for pairs where both actions change |
| Held-out pair MSE, MAE, sign agreement and target spread | Compare against zero and training-mean predictors by same-role, cross-role and support subsets. Save pair counts |
| Attention entropy by number of living agents and gradient norms | Check for uniform or collapsed rows on diverse inputs. Inspect masks and projection gradients before tuning |

**Advance when** numerical fixtures pass, gradients are isolated, and held-out performance on informative pairs is documented. If labels are mostly zero, inspect stop frequency and the frozen critic's interaction sensitivity. A legal policy-sampled replacement can be tested separately with a recorded seed. Save teacher values, replacements, attention matrices and signed predictions for selected episodes.

## Phase 6

### Integrate the full relational actor–critic

**Question.** Does the relational correction improve learning when every action-dependent feature is recomputed correctly? Extend `critic.py` and `learner.py`. Add `tests/test_joint_update.py`.

#### 6A · Switch on the correction safely

At the first update after the warm-up budget, activate the contribution encoder and head, attention, pair head and correction MLP. Use the same Phase 3 parent within each seed. In the reference run, initialize the added modules from the recorded initialization seed. Keep the isolated Phase 4–5 weights for diagnostic comparisons.

```text
Q_full = B(b) + F([b, flatten(C_tilde)])
```

With the proposed dimensions the correction input is 660. Use two 64-wide hidden layers and a small final-layer initialization. On a frozen batch log RMS correction, RMS base value and maximum absolute change. With correction explicitly zeroed, outputs must match the base critic. With small initialization, aim for RMS correction below 1% of base RMS when the base scale is meaningful. If the base is near zero, inspect absolute differences on the reward scale.

Copy the newly activated **forward-path** modules into the target exactly once. Preserve the existing target GRUs and base target so their accumulated lag survives activation. The target contains critic GRUs, base, encoder, attention projections and correction. Auxiliary prediction heads and the optional direction network need no target copy.

#### 6B · Test one full update

1. Collect fresh episodes with actors fixed. Reconstruct actor, online critic and target critic histories separately.
2. Under no-grad, cache TD targets, individual advantages and pair labels from the same pre-update target snapshot. Use the full target critic for actual, replacement and bootstrap joint actions. Recompute the action encoding, contributions, attention and correction for every changed joint action. Keep the current state and histories fixed for replacements.
3. Compute online outputs. Optimize `L_critic = L_TD + lambda_c * L_c + lambda_r * L_r`. Start with alignment disabled. Backpropagate through valid recurrent sequences.
4. Polyak-update the target forward path. Update actors using **cached detached advantages** from step 2. Never substitute the contribution head's prediction. Discard the actor batch.
5. Check for stale values by comparing with a slow, independent full recomputation on a tiny batch. Test invariance to padding, pair order and counterfactual chunk size.

Check each loss separately after clearing gradients. Use a nondegenerate fixture with at least three living agents and nonzero correction weights. Exact zero initialization can block upstream TD gradients on the first step.

| Loss | Parameters allowed to receive gradients |
|---|---|
| TD | Critic GRUs, base, contribution encoder, attention projections, correction |
| Individual | Critic GRUs, contribution encoder and individual head |
| Pairwise | Critic GRUs, contribution encoder, attention projections and pair head |
| Alignment when enabled | Critic GRUs, contribution encoder and direction network |
| Actor | Actor GRUs and policy heads only |
| All losses | Target parameters remain frozen |

**Gate.** Confirm allowed paths have a measurable gradient on the fixture, forbidden paths have none, and frozen parameters remain unchanged outside explicit target updates. Compare cached advantages before and after the optimizer steps. A cache must retain its original values.

#### 6C · Run a matched online comparison

Branch the warm-up checkpoint into base-only and full CRCA. Give both identical additional environment-step budgets and evaluation scenarios. Start with 10 update cycles to catch numerical issues before a longer pilot.

| Track alongside Phase 3 metrics | What to investigate |
|---|---|
| Raw and weighted losses, gradient norms per loss on the shared encoder and critic GRUs | Large auxiliary gradients can dominate TD. Adjust one coefficient at a time on validation runs |
| Correction RMS, base RMS and held-out return error around activation | A sudden value jump suggests a bad initialization or target synchronization |
| Individual and pair errors on current data and a fixed diagnostic set with its original labels | Separate moving-teacher effects from representation drift. Report each source of labels explicitly |
| Counterfactual evaluations per transition, update time, peak memory and environment steps/s | Batch legal alternatives, reuse consistent single replacements and chunk large batches. Check numerical agreement after optimization |
| Paired validation win-rate and return differences at equal training steps | Compare the whole curve and the fixed endpoint. A brief jump is insufficient evidence of improvement |

**Advance when** the activation and update checks pass, checkpoint reload reproduces fixed-batch predictions, and both branches complete the pilot. Save both runs, including regressions. The main CRCA implementation is now testable without alignment.

## Phase 7

### Test optional regime-direction alignment

**Question.** Does auxiliary alignment help beyond the full model? Skip this phase if Phase 6 still has unresolved correctness failures. Add `alignment.py` and `tests/test_alignment.py`.

Use one shared direction MLP `Z → 64 → 32` for the regime. Use the original contribution vector before attention. In a single regime the descriptor is constant, so this test only evaluates alignment within that regime.

```text
g       = direction(z)
rho_i   = dot(c_i, g) / (norm(c_i) * norm(g) + epsilon)
label_i = tanh(stop_gradient(A_i) / sigma)
L_a     = mean_valid(mean_active((rho_i - label_i)²))
L_total = L_critic + lambda_a * L_a
```

Use positive epsilon and sigma. Start with sigma based on the training-only distribution of absolute advantages, with a positive lower bound. Freeze it across the comparison. Test zero vectors and both signs. For advantage 7 and sigma 7, the target is about 0.762.

**Measure** cosine range, nonfinite gradients, vector norms, fraction of saturated targets with absolute value above 0.99, alignment MSE, individual and pair skill, and change in validation wins. If nearly all labels saturate, inspect sigma. When vector norms collapse, inspect the normalization and gradient path.

**Advance when** disabling alignment reproduces Phase 6 under identical seeds, and enabling it passes the gradient checks in 6B. Compare zero and positive weights from a matched parent with equal additional steps. Retain the simpler disabled setting by default unless validation supports an improvement. Record the comparison either way.

## Phase 8

### Evaluate performance, credit quality and reproducibility

**Question.** Which components improve team performance, how reliable is that effect, and what do the learned credit signals actually predict? Build the final evaluation runner and variant configs. Reuse the evaluation code introduced for Phase 1.

#### 8A · Lock the comparison protocol

- Separate training, development validation and final test scenario manifests. Cache actual reset configurations and game version. Use the same ordered evaluation cases for every variant. Preserve the standard team distribution for the main score. Label hand-selected support cases as a separate diagnostic set.
- Choose the total training environment-step budget, warm-up boundary, evaluation cadence, checkpoint rule and primary metric before the comparison. Count a joint decision as one environment step, including warm-up. Log evaluation steps, excluded episodes, retries and auxiliary training compute separately.
- Use greedy masked evaluation with fresh hidden states and no learning. If also testing stochastic policies, report them separately. For comparisons use the fixed-budget checkpoint. Save periodic checkpoints for learning curves and recovery.
- For a pilot, try one seed, 8 complete episodes per update, 50,000 warm-up steps within 200,000 total steps and validation every 10,000 steps over 32 scenarios. Finish the current rollout at a boundary, log the actual count and compare at common budgets. These pilot numbers test the pipeline. Choose the final budget from baseline learning curves and available compute before opening the test set.
- For the final comparison start with at least 3 independent training seeds, preferably 5 or more if affordable, and 200 held-out episodes per seed and variant. Increase replication if differences remain uncertain. Episodes estimate one policy's performance. Training seeds measure training variability.
- Tune the base learning rates and entropy weight first, then freeze them for component comparisons. A possible pilot starts with Adam, actor LR 0.0003, critic LR 0.001, entropy weight 0.01 and gradient norm cap 10. Try auxiliary weights 0.01, 0.1 and 1 individually on validation, watching weighted gradients. These are engineering proposals. Keep a record of unsuccessful trials.

#### 8B · Run the smallest comparisons that answer each question

Use the same actor architecture and native reward for the CRCA variants. All learned CRCA variants use target-critic counterfactual advantages for policy updates. Disable unused modules or verify that they have no path to the losses. Run the rows in order, skipping the optional row when appropriate.

| Variant | Changed component | Comparison and interpretation |
|---|---|---|
| Random legal | No learned policy | Phase 1 reference for outcome and action distributions |
| A · Base | Recurrent actors and base critic only | Establish whether the basic learning pipeline works |
| B · Individual only | Add encoder and individual loss to A, no correction | B vs A isolates auxiliary individual supervision through the shared critic histories |
| C · Correction without attention | Add correction to B with `beta=0` and no pair loss | C vs B measures additional action-conditioned correction capacity |
| D · Attention without signed supervision | Enable attention in C, keep pair loss off | D vs C tests relational aggregation |
| E · Full CRCA | Add signed pair supervision to D | E vs D tests the pair loss. E vs A is the primary overall comparison |
| F · Optional alignment | Add alignment to E | F vs E tests the direction loss |
| QMIX | Train a separate monotonic value-mixing baseline | Compare on the same SMACv2 configuration and environment budget. Report any unavoidable differences |

The bundled RLlib example and archived results have their own assumptions. Verify map, wrapper, reward handling, game build and evaluation policy before comparing. Use a compatible SMACv2 QMIX implementation for a matched run or label the external comparison unavailable. Report trainable parameter counts and runtime for each variant.

#### 8C · Score every run consistently

| Metric | Definition and reporting rule |
|---|---|
| Primary win rate | Completed wins / completed evaluation episodes. Count timeouts as non-wins. Show numerator and denominator |
| Environment performance | Mean sum of rewards, mean discounted return `sum_t gamma^t r_t`, episode length, timeout rate and survival counts |
| Sample efficiency | Plot held-out validation win rate against training steps. Compute area by trapezoids over a shared interval divided by interval length |
| Stability | Report each seed, mean and sample standard deviation. For matched seeds report per-seed differences E minus A in percentage points and their mean. Flag uncertainty with few seeds |
| Credit prediction | MSE, MAE, constant-reference skill, signed agreement with coverage, label spread and eligible counts. Use a common frozen teacher set for cross-model prediction comparisons |
| Cost | Training steps/s, time to budget, peak memory, trainable parameters and target storage separately |

For the five objectives, define role groups before evaluation. An initial Terran convention groups agents by unit type and treats Medivacs as support. Record the convention so it can be revised. For pair diagnostics use unordered living pairs at each real step. Report sample counts and the fraction of episodes with eligible examples.

| Objective | Diagnostic to save | Missing cases |
|---|---|---|
| T1 · Individual | Advantage distribution and prediction error by role and legal choice count | Exclude inactive agents |
| T2 · Intra-role | Signed interaction distribution within each role | Exclude singleton groups |
| T3 · Inter-role | Signed interaction distribution for each distinct role pair | Mark unavailable with fewer than two present roles |
| T4 · Support | Support-agent advantages, support-involving pair effects and chosen heal actions per eligible decision | Mark unavailable when no support or no eligible decision. A selected action does not establish successful healing |
| T5 · Collective | Win rate, return and joint-value error | Use complete valid episodes for return comparisons |

These groups overlap. Keep support pairs in their applicable role groups and never sum the five diagnostics into a team reward.

#### 8D · Check what the credit signals mean

Prediction error against a target critic measures agreement with that critic. For independent evidence, select a small stratified set of held-out situations and test whether the action rankings predict realized outcomes.

1. Freeze the policy. Replay a saved scenario and action prefix in fresh episodes. Verify the original pre-action state, local observations, masks and histories match within tolerance. Record the fraction of prefixes reproduced. The native wrapper does not expose a general snapshot restore operation.
2. Compare the recorded action with a legal replacement, then follow the same frozen policy from each branch using the actual previous action in its recurrent input. For individual advantage, use the policy-weighted average over alternatives or repeated policy samples. For pairs use the same four branches and replacements as in Phase 5.
3. Compare predicted differences with differences in realized discounted returns. Report mean absolute error, sign agreement away from zero, repetitions and uncertainty. Match random streams where feasible. Report the computation separately from training.
4. If prefixes cannot be reproduced reliably, document the limitation and restrict conclusions to critic agreement and measured team performance. Directed attention alone does not establish causal credit.

**Finish when** another run can reconstruct the configuration and checkpoint, the per-seed results and exclusions are available, and the comparisons distinguish verified behavior from unresolved claims. A single-regime result cannot establish continual retention or transfer.

## Run record and recovery

For each run save the resolved configuration, source revisions, environment versions, seed streams, scenario IDs, model and optimizer states, target copies, scheduler state if used, phase switches, counters and RNG states. Checkpoint between complete on-policy batches. On resume, verify the next scenario ID and a fixed-batch forward pass before collecting new data. Record any simulator state that cannot be restored exactly.

| File proposed under each run | Minimum contents |
|---|---|
| `episodes.jsonl` | Split, scenario, seed, composition, spawn type, steps, returns, outcome, timeout, restart, validity |
| `updates.jsonl` | Global step, phase, valid counts, losses, norms, Q and advantage summaries, entropy, time and memory |
| `evaluation.csv` | Variant, checkpoint, training seed, held-out scenario, win indicator, length, return and exclusions |
| `phase_review.md` | Question tested, parent run, change made, expected and observed metrics, failed tests, decision and next action |

When a regression appears, replay the last accepted fixture with the new component disabled. If it still fails, inspect the collector, batch or checkpoint before tuning the new module. If it passes, enable one new path at a time and compare the first diverging tensor.

## Source map

- [Revised Steps 1–10](CRCA_Revised_Steps_1_to_10.pdf) · pp. 1–11 define tasks, state, recurrent policies and warm-up. Pages 12–24 define credit, attention, optimization and evaluation.
- [Detailed implementation roadmap](CRCA_Detailed_Implementation_Roadmap.pdf) · pp. 1–3 cover the phase order and data contract. Pages 4–10 cover the network stages and tests.
- [Complete training algorithm](CRCA_Complete_Training_Algorithm.pdf) · Algorithm 1, lines 1–22 cover rollout and activation, 23–55 cover values and supervision, and 56–70 cover updates and evaluation.
- Local SMACv2 revision `577ab5a` · [wrapper](smacv2/smacv2/env/starcraft2/wrapper.py), [team and spawn generators](smacv2/smacv2/env/starcraft2/distributions.py), [map registry](smacv2/smacv2/env/starcraft2/maps/smac_maps.py), [simulator interface](smacv2/smacv2/env/starcraft2/starcraft2.py), [baseline instructions](smacv2/RUNNING_EXPERIMENTS.md).
