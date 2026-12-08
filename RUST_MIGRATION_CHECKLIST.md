# Rust Brain Migration Checklist

## Goal and boundary

Move the implementation in `brain/` to a Rust engine. Keep environments, games,
and experiment runners in Python. Python should communicate with the brain through
a small API for observations, available actions, elapsed time, rewards, and
outcomes. Rust owns neural state and learning.

Experiments may use read-only diagnostic snapshots and separate scientific
interventions. Ordinary environment interactions must not inspect or manipulate
internal neural state.

## Migration checklist

### 1. Capture the Python reference

- [ ] Record seeded spike and learning traces for representative configurations.
- [ ] Record benchmark throughput, neuron counts, synapse counts, and memory use.
- [ ] Inventory Python experiments and tests that inspect or mutate
      `brain.lattice`, nodes, links, or other internals.
- [ ] Define behavior and performance acceptance criteria before implementation.

### 2. Set up the Rust extension and Python API

- [ ] Choose and configure the Rust-to-Python binding and build workflow.
- [ ] Define the Python-facing brain API for construction, sensing, action
      selection, elapsed ticks, feedback, sleep, diagnostics, and explicit
      research interventions.
- [ ] Keep tick loops and neural state inside Rust to limit language-boundary
      calls.
- [ ] Verify the extension builds with the project's Python version and target
      development platforms.

### 3. Port the lattice and basic plasticity

- [ ] Define stable neuron and synapse identifiers and Rust-owned state storage.
- [ ] Port sparse connectivity, spike propagation, membrane integration,
      refractory periods, adaptation, and competition.
- [ ] Port baseline synaptic learning and pruning behavior.
- [ ] Compare seeded activity and state against the Python reference.

### 4. Port temporal association and replay

- [ ] Port sequence populations, temporal traces, and association updates.
- [ ] Port replay scheduling and replay activity.
- [ ] Port replay synapse labile/stable state and consolidation.
- [ ] Compare temporal updates and replay behavior against Python.

### 5. Port reward eligibility and feedback

- [ ] Port reward prediction, eligibility traces, and feedback updates.
- [ ] Port reward-modulated plasticity, reconsolidation, and related options.
- [ ] Compare eligibility state and weight changes against Python.

### 6. Port the remaining brain systems

- [ ] Port associative relays and sensory growth.
- [ ] Port short-term synaptic dynamics and intrinsic plasticity.
- [ ] Port context, inhibition, working memory, and conjunction growth.
- [ ] Port motor competition, exploration, and action recency.
- [ ] Port sleep, consolidation, pruning, and persistence behavior.
- [ ] Port remaining experimental brain variants that are still in use.

### 7. Add diagnostics and research controls

- [ ] Provide read-only snapshots for neural activity, connectivity, and learning
      state needed by experiments.
- [ ] Provide explicit, isolated controls for ablations and other scientific
      interventions.
- [ ] Update Python experiments and tests to use these interfaces instead of
      reaching into mutable Rust state.

### 8. Compare behavior and performance

- [ ] Compare seeded traces and learned state at each migration stage.
- [ ] Check random number streams, update ordering, and floating point behavior.
- [ ] Run software regression checks and representative frozen cognitive
      evaluations.
- [ ] Benchmark the Rust engine on the same scaling workloads as the Python
      reference.
- [ ] Report behavior differences, performance results, and limitations.

### 9. Switch over

- [ ] Make the Python brain API delegate to the Rust engine by default.
- [ ] Keep the Python reference available until parity and performance criteria
      are met.
- [ ] Remove or archive superseded Python brain implementation only after the
      Rust implementation is established as the reference.

## Starting baseline

Measured on Python 3.14.7, macOS arm64, seed 17, using the full system with
512 raw features and 1,024 quiet learning ticks:

- Full network after growth: 3,209 neurons and 32,669 synapses.
- Learning enabled: about 640 ticks/s unprofiled.
- Learning disabled: about 4,732 ticks/s unprofiled.
- In the enabled profile, `SpikingLattice.tick` and
  `PredictionCircuit.observe_tick` each took about 1.5 seconds cumulatively.
- Replay potentiation ran 342,768 times, called from temporal association
  updates in `PredictionCircuit.observe_tick`.
- Reward eligibility checks were a further significant cost in the enabled
  profile.

These are single-run investigation results, not stable performance guarantees.
The benchmark runner is `experiments/neural_scaling.py`; the relevant Python
implementation is currently under `brain/`.

## Resume notes

- Current Git branch at checklist creation: `experiment/unified-spiking-brain`.
- No migration implementation has started.
- Keep the Python environments and games in Python.
- Preserve experimental integrity: Rust must implement neural mechanisms, not
  task-specific answers or external cognitive shortcuts.
