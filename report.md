## 30. Precision-gated adaptive theta sweep and longer-lived failure brakes

Implemented on `experiment/adaptive-theta-sweep`, based on merged checkpoint
`f341205` (#27's top-two referee). This experiment tests whether learned
multi-transition predictions can expose a valuable destination beyond an
unvalued immediate transition, together with slower transient failure braking.
The combined treatment improves dungeon recovery substantially, but regresses
five of the six non-dungeon metrics. It is an experimental tradeoff, not a
uniform replacement for the previous checkpoint.

### Implementation and controls

`vte_max_depth` defaults to one and validates `1..=12`; the referee preset uses
six. Each first motor retains its quadratic brake-discounted immediate Δs.
Continuations use predicted feature activation >= 0.45, greedily maximising
`V + 0.25 * Δs` over the same menu. Predicted-mass-weighted precision below
0.60 or change below 0.12 stops expansion before backing up that continuation.
The score uses the peak value discounted by `0.95^(k - 1)`, plus the unchanged
first-action change term. Value >= 0.35 stops at a landmark. First-step stalls
retain their immediate predicted value as specified; depth one bypasses these
new cutoffs and reproduces the previous arithmetic. The first step also stops
expansion when its precision is low or it already reaches a landmark.

The rollout reads learned forward/critic synapses and local state without
spiking, changing weights, advancing time, or consuming decision randomness.
The top-two conflict cell and stable-write-pause override are unchanged.
Diagnostics expose attempted depth (including a rejected final step), peak-value
depth, final precision and stop reason. Existing `vte[action].value` now records
the backed-up best value, not just immediate value.

The referee preset changes brake decay from 0.90 to 0.985 and enables the new
`failed_action_clear_on_reward` option. Its default is false, preserving legacy
positive-feedback handling. Existing `start_episode()` already clears failure
brakes; positive observed reward now clears all tracked brakes when opted in.
Neither operation clears associative neural context. Slower decay does not
make a brake permanent: after 96 ticks, 0.985 decay retains about 23% of a
trace, and only active braked contacts suppress a given readout. It therefore
does not guarantee that unlock remains suppressed throughout every episode.

### Twelve-seed confirmation

Fresh run: 168 tasks, two presets, twelve seeds, 1,024 dungeon episodes per
phase and 8,192 sequential-skill trials. The completed raw task records were
checked against every per-seed metric and aggregate summary. All 84 default
raw tasks exactly match the saved #27 confirmation. Seed 29/101 diagnostic
panels match their corresponding fresh tournament dungeon records.

The #27 column is the saved confirmation, not a fresh third tournament arm.
Acquisition and recovery counts each have 360 frozen panel trials. Remaining
rows show the tournament's raw means, except explicitly normalised summaries.

| Metric | Integrated default | #27 one-step referee | Adaptive sweep + brakes |
| --- | ---: | ---: | ---: |
| Red after Red | 340/360 | 289/360 | **341/360** |
| Blue after Blue | 239/360 | 254/360 | **254/360** |
| Red after Blue | 10/360 | 64/360 | **162/360** |
| Sequential second-skill speed | 0.938477 | 0.938477 | 0.807129 |
| Sequential first-skill retention | 0.984863 | 0.984863 | 0.907389 |
| Doors adaptation | 0.717014 | 0.717014 | 0.717014 |
| Signaling adaptation | 0.999349 | 0.999349 | 0.983073 |
| Foraging net | 38.3333 | 38.3333 | 28.3333 |
| Cued foraging net | 50.3333 | 50.3333 | 17.5000 |
| Mean normalised | 0.766508 | 0.797758 | 0.794427 |
| Geometric mean normalised | 0.608097 | 0.760783 | **0.783415** |
| Minimum normalised | 0.055556 | 0.355556 | **0.575733** |

Recovery now occurs in all twelve seeds. Counts below are each out of 30:

| Seed | Integrated default | #27 one-step referee | Adaptive sweep + brakes |
| --- | ---: | ---: | ---: |
| 17 | 1 | 10 | 21 |
| 29 | 0 | 7 | 13 |
| 47 | 9 | 0 | 21 |
| 59 | 0 | 7 | 17 |
| 61 | 0 | 0 | 13 |
| 67 | 0 | 10 | 24 |
| 71 | 0 | 0 | 10 |
| 79 | 0 | 13 | 6 |
| 83 | 0 | 9 | 14 |
| 89 | 0 | 7 | 9 |
| 97 | 0 | 1 | 11 |
| 101 | 0 | 0 | 3 |
| **Total** | **10/360** | **64/360** | **162/360** |

Both current arms lie on the Pareto front: the adaptive treatment improves
dungeon acquisition/retention while losing sequential performance, signaling
and both foraging metrics. Doors remains bit-identical. Its geometric mean
and minimum exceed #27, but arithmetic mean is slightly lower. No automatic
rollback rule was requested for this new experiment, so the treatment remains
on its experiment branch for review.

### Seed 29 and 101 hallway diagnostics

Frozen post-Blue probes start in hallway with a blue key under the Red lock.
Cells below show **best value / attempted depth** for each candidate; values
are before combining with immediate Δs and before habitual motor arbitration.
They do not directly determine the chosen action.

| Seed | Turn | West | Unlock | Take | α | Chosen / event |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 29 | 1 | 0.1246 / 6 | 0.0952 / 6 | 0.1278 / 6 | 0.452 | unlock / door_locked |
| 29 | 2 | 0.1246 / 6 | 0.0952 / 6 | 0.1278 / 6 | 0.453 | take / torch_taken |
| 29 | 6 | 0.1242 / 6 | 0.0828 / 1 | -0.0025 / 1 | 0.462 | unlock / door_locked |
| 29 | 20 | 0.1242 / 6 | 0.0828 / 1 | -0.0025 / 1 | 0.460 | west / move |
| 29 | 21 | 0.1148 / 1 | 0.0661 / 1 | 0.1226 / 6 | 0.478 | take / key_taken |
| 29 | 24 | 0.0002 / 4 | -0.0036 / 1 | -0.0036 / 1 | 0.473 | unlock / door_open |
| 29 | 26 | 0.1003 / 6 | 0.1055 / 1 | 0.1049 / 1 | 0.488 | open / treasure |
| 101 | 1 | 0.1194 / 6 | 0.0284 / 6 | 0.1173 / 6 | 0.000 | unlock / door_locked |
| 101 | 2 | 0.1194 / 6 | 0.0284 / 6 | 0.1173 / 6 | 0.000 | unlock / door_locked |
| 101 | 4 | 0.1194 / 6 | -0.0068 / 1 | 0.1173 / 6 | 0.000 | unlock / door_locked |
| 101 | 12 | 0.1182 / 4 | -0.0082 / 1 | 0.1173 / 6 | 0.000 | unlock / door_locked |
| 101 | 32 | 0.1182 / 6 | -0.0082 / 1 | 0.1173 / 6 | 0.000 | unlock / door_locked |

Seed 29: Turn 1 unlock fails. Its immediate Δs falls from 0.4469 to 0.1720 on
Turn 2 and 0.0976 by Turn 6, where expansion stops at depth one. West retains
best value about 0.1242 through depth six, versus unlock's 0.0828. The agent
still attempts unlock repeatedly, then takes detours before choosing west on
Turn 20. The successful route finishes as follows:

- Turn 20: west to courtyard.
- Turn 21: take the red key.
- Turn 22: unlock does nothing in courtyard.
- Turn 23: east to hallway.
- Turn 24: unlock opens the door.
- Turn 25: east to vault.
- Turn 26: open obtains treasure.

The environment's actual order is key, door, then treasure. The probe succeeds;
the full Seed 29 recovery panel is 13/30 (including 2/10 hallway starts).

Seed 101: west has a higher best value even on Turn 1 (0.1194 versus unlock's
0.0284). After repeated failures, unlock stops at depth one by Turn 4 with
Δs = 0.1040. On Turn 12, west stops at depth four for precision 0.5850, retaining
its earlier peak at depth two. However, α is zero on many hallway unlock
attempts, and the habitual plan continues to win. This probe never chooses
west, obtains the red key, enters the vault or reaches treasure within 32
turns. Its full recovery panel is 3/30, all from courtyard starts.

Across all three post-Blue diagnostic starting routes (seven candidate sweeps
per recorded decision), Seed 29 has 262 stall, 197 maximum-depth and three
precision stops; Seed 101 has 347 stall, 319 maximum-depth and six precision
stops. Neither trace has a landmark stop; their largest backed-up values are
0.2296 and 0.1539. Thus the learned-chain test demonstrates the landmark
mechanism, but these dungeon routes do not show it reaching a high-value
landmark. Many branches still exhaust depth six.

| Seed | Red α duty | Blue α duty | Combined α duty | Combined conflict-spike duty |
| --- | ---: | ---: | ---: | ---: |
| 29 | 98.0235% | 73.3903% | 88.7790% (43,428/48,917) | 87.2212% |
| 101 | 99.8867% | 85.2513% | 94.0048% (43,010/45,753) | 93.2485% |

These are training counts, separate from the frozen route probes. Arbitration
remains broadly active; this experiment does not establish selective conflict
timing. Relative to #27, combined duty falls for Seed 29 and rises for Seed 101.

### Correctness, interpretation and limitations

Validation passes: **111 Rust tests, 274 Python tests and 19 recorded engine
regression scenarios**, plus `git diff --check`. New tests cover an
experience-trained A→B→C landmark (rewarded C, intermediate value near zero),
32/32 frozen probes selecting the useful first action, low-precision cutoff
before distant reward backup, depth bounds, read-only state/RNG invariance,
first-action brake cutoff, slower brake retention and explicit episode/reward
clearing. A golden 120-experience trace captured from `f341205` verifies that
depth one preserves actions, VTE floats, weights, clock and decision RNG
bit-for-bit (`7b5160f1cf36004f`). A confident two-state cycle still runs to the
depth cap: Δs stall cutoff detects low-change transitions, not every loop.

The forward transitions, prediction precision and critic values are learned
from experience. Greedy continuation, assembly threshold, cutoffs, discounted
peak backup and final arbitration are engineered numerical orchestration,
explicitly requested for this experiment. They are not an emergent spiking
hippocampal theta sweep. The conflict monitor itself remains a fixed spiking
cell. No hidden environment state or task-specific action route enters the
brain; research probes and the low-precision test intervention are isolated
scientific instrumentation rather than ordinary training controls.

This combined intervention changes rollout depth, brake decay and positive-
reward reset together. Its dungeon gains and cross-domain losses cannot be
attributed to any one component without matched ablations. The familiar
Red/Blue switch tests recovery of previously trained behaviour, not learning
an unseen rule. Non-dungeon regressions preclude a claim of preserved general
capability. Next experiments could independently vary depth, decay and reward
reset, measure calibration of imagined transitions, and examine why the
referee is silent during Seed 101's repeated unlock attempts. No additional
parameter search or cognitive controller is introduced here.

Artifacts (local JSONL files follow the repository's existing ignore rule):

- [Full fresh confirmation](results/referee_theta_confirm.jsonl).
- [Seed 29/101 route, depth, precision and duty records](results/referee_theta_trace.jsonl).

Reproduction, after building the release extension:

```sh
(cd engine && ../.venv/bin/maturin develop --release)
(cd engine && cargo test)
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m experiments.engine_regression
.venv/bin/python -m experiments.generalization_tournament --stage confirm --presets integrated_default vte_referee --jobs 8 --output results/referee_theta_confirm.jsonl
.venv/bin/python -m experiments.dungeon_systems_trace --config configs/vte_referee.toml --seeds 29 101 --episodes 1024 --jobs 2 > results/referee_theta_trace.jsonl
```

Use a fresh tournament output filename when rerunning changed source; completed
task keys in existing files are reused without checking source hashes.
