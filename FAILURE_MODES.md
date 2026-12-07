# Shared-brain failure modes

These are cognitive experiment results, not software test failures. Migration
does not imply that the shared brain has recovered the former scaffolded
performance. Protocols, budgets and caveats are documented in
[EXPERIMENTS.md](EXPERIMENTS.md#shared-lattice-alternatives-to-historical-scaffolds)
and [GAMES.md](GAMES.md).

> **Evidence status:** Except for the explicitly labelled current one-seed
> and three-seed probe rows, the numerical results below are retained from
> earlier fixed-hashed protocols. The current detour, selective-memory, overwrite,
> integrated-sign and inspection-transfer defaults use organically growing
> `SpikingBrain`; historical figures have not been remeasured under those
> protocols and are not current default scores.

| Capability | Observed failure |
| --- | --- |
| Delayed navigation | With 6,000 training episodes, three fixed-lattice seeds reached 1–10 of 100 frozen detours in the baseline and 0–2 with recurrent self-links. The difficult route confounds navigation with memory. |
| Selecting and revising a brief cue | Three seeds across five relevant channels reached 9/480 detours without recurrence and 1/480 with recurrence after 512 warmup and 256 training episodes per rule. Late-cue revision was also mostly unsuccessful. |
| Visual-to-action transfer | Three seeds recognized 36/36 old and 36/36 new noisy signs after training, but achieved 0/36 changed-goal and 0/36 distractor detours. Recognition used a separate output group and the base visual masks were trained. |
| Large shared association set | At 32 associations, the three seeds consistently favored a single yes/no answer rather than learning the mappings. Hashed singleton and pair inputs activated about 161 of 200 receptor positions on average; collisions and dense input are confounds. |
| Sleep and reversal | Exact six-detail reconstruction after sleep was 2/48, 0/48 and 1/48 across three seeds. Reversed-event accuracy was 5/48, 3/48 and 1/48 with sleep, versus 18/48, 18/48 and 16/48 without it. |
| Interference | After training 32 associations on the same yes/no effectors as landmark queries, hidden-landmark correctness fell to 0/48 in all three seeds, with and without sleep. Event outputs retained scores but use separate effectors. |
| Multi-step dungeon | Frozen lifetime diagnostics recorded 180/180 dungeon timeouts across three seeds, including missing the torch and failing to enter the vault. |
| Inspection and transfer | The shared inspection path has not demonstrated learned inspection or convincing cross-environment generalization. |
| Observation-only transfer (current, one seed) | With 144 source observations and 8 target repeats, seed 17 scored 32/64 in fresh, aligned and mismatched conditions before target practice; removing shared marks from the aligned probe also scored 32/64. After 64 target trials all scored 60/64. Node counts grew from 5 to 2,065 (fresh) and 2,389 (aligned/mismatched). The later gain is target practice, not observed transfer. |
| Growing observed lifetime (current, one seed) | Seed 17, dungeon-first/off: the brain grew 20→5,080 nodes after 36 watched dungeon actions, 90 forage demonstrations and 96 inspection demonstrations, with no direct motor reward credit. After all phases, frozen dungeon probes timed out 30/30 from each start. Foraging scored 82 sick, 40 energy and 22 ignored /144 (before: 96 sick, 48 energy); inspection opened 8/32 conflicting and 32/32 agreeing plaques, using 52 inspections (before: 0/64 and none). Removing sigils gave 8/32 conflicting and 19/32 agreeing openings, with 54 inspections. `changed_weights=48,071` includes new/removed edges as well as altered existing weights. One seed only; no causal imitation or general capability claim. |
| Short lifetime mode comparison (current, three seeds) | Seed 17/29/47 used 128 crossing, 256 temporal, 16 playground and 64 relational trials per mode. Across context off/full, tags, transmission, plasticity and combined, context reset scored 24/48 in every mode; node counts and crossing, temporal, matching, delayed and sensitivity results varied (full table in [EXPERIMENTS.md](EXPERIMENTS.md#short-lifetime-probes-one-seed-result-and-three-seed-mode-comparison)). The isolated controls had different histories. These short budgets and diverging trajectories do not establish a general context benefit, robust transfer or compaction benefit. |

These results do not establish why each failure occurs. Future work should
separately examine sparse encoding, delayed credit, recurrent state,
interference and homeostatic regulation using matched controls and held-out
evaluation, without restoring task-specific reasoning.

## Remaining architectural limitations

- Playground sensory neurons grow as new features and pairs appear. There is
  no artificial fixed neuron budget, but memory and execution time are finite.
  The fixed hashed encoder remains an experimental comparison and has
  substantial collisions.
- `SpikingBrain.sleep()` preserves the organically growing sensory vocabulary
  by default; `sleep()` keeps its prior `None` return and does no retirement.
  Its experimental `compact=True` mode can retire whole weak, locally quiet
  sensory channels and is intentionally lossy. In the verified three-seed
  audit, `max_weight=0.04` removed nothing; `max_weight=0.13` retired eight
  novel channels (16 nodes) from 44 to 28 per seed and matched the control's
  40/40 familiar and novel-combination probes. Re-exposure regrew 44 nodes;
  after 160 further scalar-reward lessons, both conditions scored 40/40.
  These small probes do not establish redundancy, unfamiliar-rule transfer,
  or safe deletion. The aggressive `0.65` run with default `max_channels=8`
  retired 16 nodes, removing four trained cues and reducing familiar scores
  to 26/40, 28/40 and 13/40 against 40/40 controls. It later relearned to
  40/40 after 160 lessons, with the compacted brains at 36 nodes. A separate
  `--max-weight 0.65 --max-channels 20` run retired all 20 non-bias channels
  (44→4 nodes), with the same familiar scores and 40/40 after 160 relearning
  lessons. These are distinct pruning extents. They demonstrate forgetting
  and subsequent relearning, not a memory or runtime benefit. Full-audit
  timing and traced peak memory include clones, training and evaluation and
  are not brain-only savings.
- Historical standalone mechanism studies still contain designed neural
  circuits; their results are not evidence of shared-brain capabilities.
- The former `brain/recurrent_readout.py` and specialized `SleepLattice`
  circuit are removed. Shared `ReplayNode`/`ReplaySynapse` support remains in
  use; shared-brain sleep behavior was not removed.
- The shared controller still calculates exploration noise, motor homeostatic
  bias and reward/eligibility updates in Python. These are architectural
  learning and competition rules, not learned neural regulation; moving them
  into spike-based mechanisms remains future work.
- Demonstration studies externally select the actions shown. Current
  observers encode witnessed actions and outcomes as sensory observations;
  they do not directly credit the witnessed motor pathway. The `--intrinsic`
  external prediction-error bonus was removed. Existing `--curiosity` modes
  are local plasticity mechanisms on the brain, not that removed external
  bonus. These protocols still do not establish autonomous planning or
  imitation.
