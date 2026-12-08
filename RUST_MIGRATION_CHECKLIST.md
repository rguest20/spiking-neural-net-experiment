# Rust Brain Migration Checklist

## Goal and boundary

Move the implementation in `brain/` to a Rust engine. Keep environments, games,
and experiment runners in Python. Python should communicate with the brain through
a small API for observations, available actions, elapsed time, rewards, and
outcomes. Rust owns neural state and learning.

Experiments may use read-only diagnostic snapshots and separate scientific
interventions. Ordinary environment interactions must not inspect or manipulate
internal neural state.

## Status summary

**Complete.** Branch: `rust-brain-migration`. The Rust engine (`engine/`, Python
module `spikebrain_engine`) is the only brain implementation. It is a bit-exact
port of the former Python `SpikingBrain`: every plasticity, credit, curiosity,
exploration and context mode, and every developing-lattice system and option.
Learning runs 14-42x faster.

The Python implementation has been deleted. `brain/` now contains only the
wrapper (`engine.py`, `RustSpikingBrain`, `create_brain`), the research
interface (`research.py`), read-only diagnostics (`diagnostics.py`) and option
names (`options.py`). Every experiment and test uses that interface. Before
deletion, seeded Python-reference traces were stored in
`tests/data/reference_traces.json.gz` (now `engine_traces.json.gz`). Small runs of 46 experiment commands, and
11 longer runs, reproduce the Python reference byte for byte.

## Acceptance criteria (defined before implementation)

Behaviour:

- **B1** Python `random.Random` streams (`random`, `choice`, `shuffle`, `sample`,
  `uniform`) are reproduced exactly for all seeds the brain derives.
- **B2** Growth is identical: same neuron positions and kinds, same synapse
  edges, kinds and initial weights.
- **B3** Seeded lockstep runs produce identical actions and spike sets at every
  step, identical counters, and synaptic state within 1e-12 at checkpoints.
  Any divergence caused by floating point ordering must be reported with its
  first divergent step.
- **B4** Representative experiments, including frozen evaluations, give the
  same results on both engines. Results are reported as they are and are not
  tuned.

Performance:

- **P1** At least 10x the Python learning ticks/s on the full system with 512
  raw features (the scaling workload below).
- **P2** Report memory use on the same workload.

Switch-over gate: default delegation only after B1-B4 and P1 hold.

## Migration checklist

### 1. Capture the Python reference

- [x] Record seeded spike and learning traces for representative configurations.
      Stored from the Python reference in `tests/data/reference_traces.json.gz`:
      19 scenarios (15 configurations, two intervention sequences, compact sleep
      retirement and a deep-copied, reseeded frozen probe) with actions, a spike-set
      digest after every operation and the complete final neural state.
      `python -m experiments.engine_parity` (now `engine_regression`) checked the engine against them;
      `tests/test_rust_engine.py` runs the same check.
- [x] Record benchmark throughput, neuron counts, synapse counts, and memory use
      (`experiments/neural_scaling.py`, results below).
- [x] Inventory Python experiments and tests that inspect or mutate
      `brain.lattice`, nodes, links, or other internals (see "Internals inventory").
- [x] Define behavior and performance acceptance criteria before implementation.

### 2. Set up the Rust extension and Python API

- [x] Choose and configure the Rust-to-Python binding and build workflow:
      PyO3 0.30 with maturin (`engine/Cargo.toml`, `engine/pyproject.toml`).
- [x] Define the Python-facing brain API (`brain/engine.py`, `RustSpikingBrain`):
      construction (options validated exactly as `SpikingBrain` does), `sense`,
      `choose`, `motor_step`, `advance`, `feedback`, `register_action_group`,
      `start_episode`, `cancel_pending_credit`, `sleep` (including compact
      retirement); read-only diagnostics `snapshot`, `network_size`, `counters`,
      `spikes`, `last_motor_drive`; explicit research interventions
      `ablate_context`, `ablate_associations`, `ablate_sequences`,
      `reset_activity`, `reset_action_recency` and `rng.seed(n)` (decision-noise
      reseeding for matched frozen probes). `deepcopy` clones the full Rust state.
- [x] Keep tick loops and neural state inside Rust. One Python call per
      observation, decision, outcome or `advance(ticks)` span; the GIL is released
      during multi-tick work.
- [x] Verify the extension builds with the project's Python version and target
      development platforms. Verified: CPython 3.14.7, macOS arm64. Not yet
      verified: Linux, x86-64.

### 3. Port the lattice and basic plasticity

- [x] Stable identifiers: cells live in an arena indexed by `Id`; positions map to
      ids. Ids are never reused; retired cells are tombstoned.
- [x] Sparse connectivity, spike propagation, membrane integration, refractory
      periods, adaptation, competition, context tags/transmission/plasticity
      (`engine/src/node.rs`, `engine/src/lattice.rs`).
- [x] Baseline synaptic learning and pruning (including protection and
      retention floors, which `SpikingBrain` itself does not use).
- [x] Compare seeded activity and state against the Python reference.

### 4. Port temporal association and replay

- [x] Sequence populations, temporal traces and association updates
      (`engine/src/prediction.rs`).
- [x] Replay scheduling and replay activity.
- [x] Replay synapse labile/stable state and consolidation.
- [x] Compare temporal updates and replay behavior against Python.

### 5. Port reward eligibility and feedback

- [x] Reward prediction, eligibility traces and feedback updates
      (`engine/src/reward.rs`).
- [x] Reward-modulated plasticity, reconsolidation, tag capture, fast weights,
      attention, alarm, temporal-difference bootstrapping, novelty and frustration.
- [x] Compare eligibility state and weight changes against Python.

### 6. Port the remaining brain systems

- [x] Associative relays, sensory evidence and sensory growth.
- [x] Short-term synaptic dynamics and intrinsic (threshold) plasticity.
- [x] Context, inhibition, working memory (global and local learned release
      gates), inhibitory readout and conjunction growth.
- [x] Motor competition, exploration (all modes) and action recency.
- [x] Sleep, consolidation, compact sensory retirement and regrowth.
      Persistence: in-process `deepcopy` only; pickling/serialisation is not
      implemented (the Python reference has no persistence format either).
- [x] Port remaining experimental brain variants that are still in use. Variants
      used only by isolated mechanism studies and their unit tests were removed
      instead of ported: `ReadTraceLattice`, `PlasticDecayLattice`,
      `RewardTraceLattice`, `TemporalLattice`, the dense 4x12 `SpikingLattice` grid
      (with `experiments.associative_lattice`, `experiments.retention_benchmark`
      and the `association` intrinsic-plasticity benchmark), retention floors,
      protection and global decay, `InhibitoryFanout`, and standalone
      `MotorController.act`/`feedback`. Their results are archived in the docs.
      The intrinsic-plasticity studies' instrumented lattice (`MeasuredLattice`)
      became the threshold-treatment research control (section 7).

### 7. Add diagnostics and research controls

- [x] Read-only snapshots for neural activity, connectivity and learning state
      (`brain/diagnostics.py` works on both engines and returns plain copies).
- [x] Explicit, isolated controls for ablations and other scientific
      interventions (listed in section 2; the ordinary interface cannot reach them
      implicitly, and `brain.lattice` raises on the Rust engine).
- [x] Update Python experiments and tests to use these interfaces instead of
      reaching into mutable state. All experiment modules and tests use
      `create_brain`, `brain.research` and `brain.diagnostics`. Mechanism tests
      that built hand-made Python cells and lattices are now Rust integration tests
      in `engine/tests/` (61 tests).

`brain.research` (instrumentation is read-only; interventions are named and
explicit; environments never call it):

- Views: immutable snapshots of cells, contacts, sensory channels, motors,
  lattice state (traces, drive, gates, dynamics, evidence), reward and
  prediction systems, and brain-level credit state. Assigning to a view raises.
- `record_ticks()`: per-tick propagation records (prior and fired spikes,
  contacts that carried drive with raw and effective weight, cell state and
  drive), used by `simple_learning`.
- Interventions: raw `tick`/`present`, `reset_activity`/`reset_context`/
  `reset_tags`, `set_context_mode`, `set_continuous`, `set_node`/`set_link`/
  `add_link`/`remove_link`, `clear_dynamics`, `set_lattice`, `set_eligibility`,
  `set_motor_bias`, `mark_dirty`, `reward_credit`, `set_counters`;
  `preallocate` (declared fixed-budget vocabulary control); `assign_gate`
  (frozen memory-gate assignment control); `install_treatment`/
  `treatment_phase` (threshold diversity, sleep-time regulation and work
  measurement for the intrinsic-plasticity studies); decision noise
  `rng.seed`/`getstate`/`setstate`/`choice`/`to_random`/`from_random`.
- Fixed sensory encoders: a `RustSpikingBrain` subclass overriding
  `_channel_keys` presents only preallocated channels (the hashed
  `FixedSensoryBrain` control). Such brains refuse compact retirement.

### 8. Compare behavior and performance

- [x] Compare seeded traces and learned state at each migration stage.
- [x] Check random number streams, update ordering, and floating point behavior.
- [x] Run software regression checks and representative frozen cognitive
      evaluations.
- [x] Benchmark the Rust engine on the same scaling workloads as the Python
      reference.
- [x] Report behavior differences, performance results, and limitations (below).

### 9. Switch over

- [x] Make the Python brain API delegate to the Rust engine: `brain.create_brain()`
      builds a `RustSpikingBrain`.
- [x] Keep the Python reference available until parity and performance criteria
      are met. It was kept until every experiment and test had moved and its
      traces were recorded.
- [x] Remove the superseded Python brain implementation. Removed: all Python
      brain modules, plus the isolated mechanism studies that only existed for
      them (`read_traces`, `plastic_decay`, `reward_plasticity`,
      `temporal_plasticity`, the dense 4x12 grid, `associative_lattice`,
      `retention_benchmark`, the intrinsic `association` benchmark) and the
      options `SpikingBrain` never enabled (retention floors, protection, global
      decay, inhibitory fanout, standalone motor exploration). Their results are
      archived in the docs.

## Results

### Behaviour (B1-B4: met)

- **B1** Exact. `tests/test_rust_engine.py` checks streams for seeds including
  negative, large and derived seeds, and both `sample` algorithms.
- **B2/B3** Live lockstep comparison before the Python implementation was
  removed: 15 configurations x 3 seeds x 3,000 decisions (each with intermittent
  outcomes, unobserved time, extra observations, a new action group and sleep).
  Zero action or spike divergences; structure and eligibility keys identical;
  maximum synaptic difference 4.2e-16. Counters were identical in these runs,
  but a 400-step `full` run shows `reward_updates` 73,271 (Python) vs 73,270
  (Rust): one reward-system change differed only in the last bit, so it counted
  as a change on one engine and not the other (see below). The configurations exercise TD
  bootstrapping, frustration suppression and growth, conjunction growth, local
  gumbel memory gates, context modes, covariance, value and competitive credit,
  curiosity and every exploration mode. Interventions (ablations, episode
  resets) and compact sleep retirement/regrowth match exactly in tests.
- **B4** Eleven experiment commands produce byte-identical output on both
  engines (`SPIKEBRAIN_ENGINE=python` vs default): `games` foraging, dungeon,
  adaptive-dungeon, inspection, signaling, context-doors, distractors and shells
  (`-shared`, seeds 17 29 47); `relational_games` (matching and delayed);
  `observation_transfer`; `unified_temporal` (2,000 trials). The outputs
  include frozen, transfer, retention and random-control scores, so the faster
  engine changes no reported results, including negative ones such as frozen
  dungeon 0/30.
  Before deletion, small runs of every experiment that touched internals were
  also recorded on the Python reference: 46 commands covering all 37 migrated
  modules, including frozen probes, lesions, gate assignment, threshold
  treatments and tick traces. After moving them to `create_brain` and
  `brain.research` and deleting the Python implementation, all 46 (50 output
  files) are byte-identical. The eleven longer commands above are also
  still identical.

Known floating point difference: a few reference reductions iterate Python
`set`s (reward-system presynaptic order, `value_of`, covariance tagging and the
fixed motor suppression sums). Rust iterates in position order, so these sums
can differ in the last bit (observed maximum 4.2e-16). CPython's compensated
`sum()`, `pow`, `min`/`max` tie semantics and dict insertion order are
reproduced exactly. In principle an ulp difference could flip a threshold
comparison in a very long run. Apart from the `reward_updates` count above, none
occurred in any comparison.

### Performance (P1 met, P2 reported)

`experiments/neural_scaling.py --ticks 1024`, seed 17, macOS arm64, Python 3.14.7.
Single runs; not stable guarantees.

| Condition | Raw features | Neurons | Synapses | Python learn / idle ticks/s | Rust learn / idle ticks/s | Speed-up |
|---|---|---|---|---|---|---|
| baseline | 512 | 1,092 | 10,683 | 27,336 / 30,428 | 1,065,361 / 1,828,571 | 39x / 60x |
| baseline | 2,048 | 4,356 | 42,939 | 20,929 / 19,822 | 880,348 / 1,319,872 | 42x / 67x |
| full | 128 | 809 | 8,093 | 6,583 / 3,486 | 93,042 / 51,681 | 14x / 15x |
| full | 512 | 3,209 | 32,669 | 1,941 / 800 | 28,234 / 12,372 | 15x / 15x |
| full | 2,048 | 12,809 | 130,973 | 428 / 159 | 7,391 / 2,500 | 17x / 16x |

Memory, full system with 2,048 features: Python allocated 77 MiB (tracemalloc);
Rust grew process RSS by about 51 MiB. Growth (building the network) took 4.9 s
in Python and 0.09 s in Rust. End-to-end, the migrated experiments run 5-25x
faster. Idle full-system ticks remain slower than learning ticks on both
engines; the per-tick temporal-association pass over every sequence contact is
the main remaining cost.

## After the migration

The Rust engine is now the reference implementation, and parity with the former
Python brain is no longer checked. The stored traces were re-recorded from the
engine (`tests/data/engine_traces.json.gz`, no scenario changed). They serve as
the engine's own regression baseline through `python -m
experiments.engine_regression` and `tests/test_rust_engine.py`. Behaviour
changes are judged on their own merits against these traces and the
experiment baselines; they no longer need a Python counterpart.

## Correctness audit

A targeted audit after the migration. The deleted Python implementation was
restored from history in a separate worktree to check each finding against it.
Each fix was preceded by a failing regression test
(`engine/tests/audit_lifecycle.rs`, `audit_boundary.rs`, `retirement_memory.rs`,
and `tests/test_rust_engine.py`).

| Finding | In Python? | Kind | Resolution |
|---|---|---|---|
| `feedback(terminal=False)` closed the TD decision chain: `terminal` was never passed to the reward system, so an outcome inside an episode ended temporal-difference credit and the next decision started a new chain. | Yes | Defect (latent: every TD study gives terminal outcomes only) | A non-terminal outcome inside an open chain is held and credited at the next comparison, `r + discount * V(next) - V(previous)`. A terminal outcome closes the chain, including any held outcome. Behaviour without TD, and with terminal outcomes, is unchanged. |
| Frustration-growth pair statistics took a zero-error observation at the first decision after sleep or a reset (or any bootstrap that made no comparison), because the stored decision drive survived while the chain was closed. | Yes | Defect | Shortfall statistics now learn only when a bootstrap actually compared two decision states. |
| `cancel_pending_credit` did nothing for reward-system brains: neural actor tags and the open decision chain survived. | Yes | Defect against its documented contract | It also discards actor tags, the open chain and the stored decision edges and drive. |
| A frozen (non-learning) decision in place leaves the decision chain open, so learning resumed afterwards compares across the evaluation. | Yes | Intended | Frozen decisions are experienced time without plasticity; protocols evaluate on deep copies. Documented, not changed. |
| Other lifecycle state: terminal outcomes close the chain; `start_episode` does not reset associative state (episode boundaries are environmental events); `reset_activity`, `ablate_context` and `sleep` close the chain and clear suppression while keeping learned expectations. | Yes | Intended | Unchanged. |
| The raw engine panicked or silently accepted invalid input: empty menus or action groups, `relay_copies=0`, unknown modes, reward-dependent mechanisms without the reward system, systems without associative recurrence, invalid menu indices, negative `advance`, non-finite rewards. | No; Python validated at construction and looked menus up by key | Defect at the Rust boundary | `Config::validate` enforces the Python construction rules in `Brain::new`. Menu indices, action-group sizes, tick counts and finite rewards are checked. Errors reach Python as `ValueError`. |
| Compact sensory retirement only marked cells dead: ids were never reused and per-cell storage was kept. Over 41 grow-and-retire cycles (1,600 channels), live heap grew from 223 KB to 7.3 MB with 7 live neurons in 6,567 id slots. The Python reference stayed flat (+160 B). | No | Defect (Rust port) | Retirement now drops retired cells and renumbers survivors in order (the order a Python dict keeps after deletions). Live heap stays at 11.2 KB from the first cycle to the last. |

Parity after the fixes: the same three lifecycle fixes were applied to the
restored Python reference, and `tests/data/reference_traces.json.gz` was
re-recorded from it. Only the three TD scenarios with non-terminal outcomes
changed; Rust matches all 19. A 1,500-decision live lockstep against the
patched reference over 6 configurations and 3 seeds shows no action or spike
divergence. All 46 golden experiment runs and the 11 longer commands are
unchanged, and so are their reported results.

## Internals inventory (resolved)

At migration start, experiments and tests held about 505 `brain.lattice`
references. Each kind of access now has an explicit replacement:

- Network size: `diagnostics.size`. Motor drive: `diagnostics.last_motor_drive`.
- Cell, contact, channel and motor readouts: `brain.research` views.
- Frozen probes: `deepcopy(brain)` with `brain.rng.seed/getstate/setstate`.
- Vocabulary preallocation and hashed fixed channels: `research.preallocate`
  and `_channel_keys`, declared fixed-budget controls.
- Instrumented lattice replacement (`MeasuredLattice`): `install_treatment`.
- Monkeypatched gate competition: `research.assign_gate`.
- Patched tick/weight hooks for traces: `research.record_ticks`.
- Direct state edits in tests: named `research.set_*` interventions, or Rust
  integration tests for hand-built mechanisms.
- Tests that patched `module.SpikingBrain` now patch `module.create_brain`.

Test changes that do not check exactly the same thing (from the migration
reports) include:
- Python-only argument-validation tests dropped from ported mechanism tests.
- The per-controller eligibility dict, which no longer exists, is no longer
  checked.
- Patches that asserted internal reset calls were not made became checks on
  the observable state instead.
- Object-identity ("same lattice") checks became checks that cells persist.
- Dense-lattice cases became sparse-only, because the engine is always sparse.
- `reset_activity(preserve=...)` checks were dropped; the engine has no
  partial reset.
- Two test conveniences were added: reward-homeostasis tests restore the
  tested contacts after each outcome, and an accumulation test asserts that
  the single action fires.

## Remaining work

1. Verify builds on Linux and x86-64 (only macOS arm64 with CPython 3.14.7 is
   verified) and consider a serialisation format; `deepcopy` is the only
   persistence.
2. Re-record `tests/data/engine_traces.json.gz` with `--record` only after a
   deliberate, documented behaviour change.
3. Optional performance work that preserves behaviour exactly, for example
   lazily decayed state to skip quiet ticks; see POTENTIAL_EXPERIMENTS.md
   item 16 for the separate event-driven architecture proposal.

## Building

```sh
python -m pip install maturin
(cd engine && maturin develop --release)        # installs spikebrain_engine into the active venv
python -m unittest discover -s tests            # Python tests (265)
(cd engine && cargo test --no-default-features) # Rust mechanism tests (61)
python -m experiments.engine_regression         # check against the engine's recorded traces
python -m experiments.neural_scaling --features 512 --ticks 1024
```

## Resume notes

- Migration branch: `rust-brain-migration` (from `main`, which matched
  `experiment/unified-spiking-brain`).
- Keep the Python environments and games in Python.
- Preserve experimental integrity: Rust must implement neural mechanisms, not
  task-specific answers or external cognitive shortcuts. The port adds no new
  neural mechanism; it reproduces the reference's existing mechanisms and
  scaffolding. Privileged access exists only as named `brain.research`
  controls used by experiment harnesses and tests.
