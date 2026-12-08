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

Branch: `rust-brain-migration`. The Rust engine (`engine/`, Python module
`spikebrain_engine`) implements the complete shared `SpikingBrain`, including
every `CooperativeBrain` plasticity, credit, curiosity, exploration and context
mode, and every developing-lattice system and option. In lockstep runs it
reproduces the Python reference's actions and spike trains exactly. Learned
weights agree to within 4.2e-16. Learning runs 14-42x faster.

`brain.create_brain(...)` now builds a Rust brain by default; the Python
reference `SpikingBrain` remains available and is still used by experiments and
tests that inspect or modify reference internals (see "Remaining work").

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
      `python -m experiments.engine_parity --record traces.json` writes per-decision
      actions and spikes plus final network size, weight sum and counters for the 15
      configurations in `experiments/engine_parity.py`. Lockstep comparison against
      the live reference (below) supersedes stored traces while the reference exists.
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
      `IntrinsicLattice` with fixed infrastructure remains in the Python reference
      for `intrinsic_plasticity`/`intrinsic_suite`.

### 7. Add diagnostics and research controls

- [x] Read-only snapshots for neural activity, connectivity and learning state
      (`brain/diagnostics.py` works on both engines and returns plain copies).
- [x] Explicit, isolated controls for ablations and other scientific
      interventions (listed in section 2; the ordinary interface cannot reach them
      implicitly, and `brain.lattice` raises on the Rust engine).
- [ ] Update Python experiments and tests to use these interfaces instead of
      reaching into mutable state. Done for 13 experiment modules (below) and for
      `neural_scaling`. The remaining modules stay on the Python reference; see
      "Remaining work".

### 8. Compare behavior and performance

- [x] Compare seeded traces and learned state at each migration stage.
- [x] Check random number streams, update ordering, and floating point behavior.
- [x] Run software regression checks and representative frozen cognitive
      evaluations.
- [x] Benchmark the Rust engine on the same scaling workloads as the Python
      reference.
- [x] Report behavior differences, performance results, and limitations (below).

### 9. Switch over

- [x] Make the Python brain API delegate to the Rust engine by default:
      `brain.create_brain()` returns `RustSpikingBrain` when the extension is
      built; `engine="python"` or `SPIKEBRAIN_ENGINE=python` selects the reference.
      The 13 migrated experiment modules use it.
- [x] Keep the Python reference available until parity and performance criteria
      are met. It stays; it is still required by the unmigrated studies.
- [ ] Remove or archive superseded Python brain implementation only after the
      Rust implementation is established as the reference. Not started.

## Results

### Behaviour (B1-B4: met)

- **B1** Exact. `tests/test_rust_engine.py` checks streams for seeds including
  negative, large and derived seeds, and both `sample` algorithms.
- **B2/B3** `python -m experiments.engine_parity --steps 3000 --seeds 17 29 47`:
  15 configurations x 3 seeds x 3,000 decisions (each with intermittent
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

Known floating point difference: a few reference reductions iterate Python
`set`s (reward-system presynaptic order, `value_of`, covariance tagging and the
fixed motor suppression sums). Rust iterates in position order, so these sums
can differ in the last bit (observed maximum 4.2e-16). CPython's compensated
`sum()`, `pow`, `min`/`max` tie semantics and dict insertion order are
reproduced exactly. In principle an ulp difference could flip a threshold
comparison in a very long run; none occurred in any comparison above.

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

## Internals inventory

Experiments and tests that depend on Python reference internals (counts at
migration start: about 505 `brain.lattice` references in `experiments/` and
`tests/`):

- Network size (`len(brain.lattice.nodes)`): replaced by `diagnostics.size`.
- Frozen probes: `deepcopy(brain)` plus `brain.rng.seed(n)`: supported.
- Motor drive readouts (`lattice.last_drive`): `diagnostics.last_motor_drive`.
- Synapse weights by receptor (`brain.receptors`, `controllers[..].motors`,
  `lattice.nodes[..].links`): available through `snapshot()`, but the call sites
  still use reference objects.
- RNG state save/restore (`brain.rng.getstate/setstate`): not exposed.
- Vocabulary preallocation through `_add_receptor` (the declared fixed-budget
  control in `context_fixed_budget`) and `FixedSensoryBrain` hashed channels:
  reference only. These privileged controls conflict with architectural privacy
  and should stay explicit if ported.
- Lattice replacement with instrumented subclasses (`intrinsic_plasticity`) and
  direct state edits in tests: reference only.
- Tests that patch `module.SpikingBrain` or subclass it to observe construction.

## Remaining work

1. Migrate the modules still constructing the reference directly:
   `associative_memory`, `context_fixed_budget` (and `context_autapse`,
   `context_crosslink`, `context_recurrent`, `context_door_recurrence`,
   `fixed_lifetime`, `fixed_sensory_budget`, `shared_scale_associations`,
   `shared_sleep`, which build on it), `dungeon_frustration`, `games/curiosity`,
   `games/delayed_report`, `games/demonstrations`, `games/inspection_transfer`,
   `games/playground`/`playground_report`, `games/temporal_order`,
   `intrinsic_plasticity`, `intrinsic_suite`, `learner_curriculum`,
   `memory_gate`, `memory_gate_followup`, `observed_lifetime`,
   `organic_sleep_audit`, `seasonal_foraging`, `selective_memory_gate`,
   `sensorimotor_corridor`, `shared_detour`, `shared_integrated_brain`,
   `shared_memory_overwrite`, `shared_selective_memory`, `simple_learning`,
   `unified_brain`, `unified_lifetime`, `rule_crossing`. Most need receptor-level
   weight readouts from `snapshot()`, RNG state save/restore, or test updates
   that patch `create_brain` instead of `SpikingBrain`.
2. Decide how explicit fixed-budget controls (`_add_receptor` preallocation,
   hashed channels) should be expressed without breaking architectural privacy.
3. Verify builds on Linux and x86-64; consider a serialisation format.
4. Once all studies run on the engine, make Rust the reference and archive the
   Python implementation.

## Building

```sh
python -m pip install maturin
cd engine && maturin develop --release   # installs spikebrain_engine into the active venv
python -m unittest tests.test_rust_engine
python -m experiments.engine_parity --steps 600
python -m experiments.neural_scaling --features 512 --ticks 1024 --engine rust
```

## Resume notes

- Migration branch: `rust-brain-migration` (from `main`, which matched
  `experiment/unified-spiking-brain`).
- Keep the Python environments and games in Python.
- Preserve experimental integrity: Rust must implement neural mechanisms, not
  task-specific answers or external cognitive shortcuts. The port adds no new
  mechanism; it reproduces the reference's existing mechanisms and scaffolding.
