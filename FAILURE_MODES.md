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

## Architectural investigation: 7 December 2026

Code inspection and small current-runtime probes identify constraints, not a
complete causal explanation of the historical scores. No learning architecture
was changed in this investigation. Python 3.14.7 passed 84 focused software
tests covering the shared brain, motors, selective memory, sleep, reward
plasticity, temporal plasticity and neural context.

- **Growth is predominantly sensory expansion.** The normal shared encoder
  allocates a receptor and relay for the bias, each raw feature and each
  unordered feature pair. With `k` simultaneous features, it activates
  `1 + k + k(k-1)/2` channels, each with `relay_copies` receptor/relay pairs.
  Each relay projects to all motor groups. There are no relay-to-other-relay
  candidate connections in the normal constructor; recurrence adds only a
  self-link candidate. More copies therefore do not by themselves add an
  associative processing hierarchy. Growing encoding avoids fixed-hash
  collisions but does not establish learned representations.
- **Observation learning lacks an associative pathway.** In a seed-17
  two-action brain, four co-present features allocated 24 nodes. After an
  initial presentation, 32 repetitions of `start_episode()`, `sense(...,
  learn=True)` and four blank `advance(..., learn=True)` ticks changed no
  existing links without recurrence. With recurrence, only the 11 relay
  self-links changed. Both conditions had zero inhibitory neurons, zero
  cross-relay candidate connections and no motor reward eligibility. This
  verifies a limitation of that protocol, not that all observation protocols
  leave all state unchanged.
- **Persistence is not selective working memory.** After the recurrent
  exposure above, a frozen single-cue relay remained active for six blank
  ticks and was quiet on ticks seven and eight. The non-recurrent relay was
  quiet on the first blank tick. This one-cue probe is not a learned
  write/overwrite gate, distractor-resistance test or general delay bound.
- **Default regulation is not an inhibitory neural circuit.** The normal
  shared constructor uses `SpikingLattice`, not `IntrinsicLattice`; the
  threshold-regulation mechanism in `brain/intrinsic.py` is not automatically
  installed. Motor winner selection and optional homeostatic currents are
  controller rules. The generic lattice's default inhibitory grid is bypassed
  by the shared brain's empty-node constructor.
- **Credit and consolidation have limited scope.** Shared reward eligibility
  tags contributing relay-to-motor contacts and decays by 0.82 per decision,
  not per elapsed neural tick. An unrevisited contact retains approximately
  0.00213 after 31 further decisions and 0.00000372 after 63. The shared
  `sleep()` consolidates dirty labile weights into stable components and
  resets activity; it does not generate replayed neural trajectories.
  `max(labile, stable)` also keeps a weakened labile component from reducing
  effective strength until the stable component is revised. These are
  plausible delayed-credit and reversal constraints, not proven causes of
  each benchmark failure.

A current short rerun of `experiments.shared_detour.run(seed, 256)` produced:

| Seed | Baseline before / after / context reset | Recurrent before / after / context reset | Random |
| --- | --- | --- | --- |
| 17 | 0 / 50 / 50 | 0 / 0 / 0 | 0 |
| 29 | 0 / 0 / 0 | 0 / 0 / 0 | 1 |
| 47 | 0 / 0 / 0 | 0 / 0 / 0 | 0 |

All scores are out of 100 frozen detours. Brains grew from six nodes to
24-26 nodes. This is the current growing protocol with a much smaller budget
than the historical 6,000-episode fixed-lattice run; do not pool the results.
The seed-17 gain survives context removal and therefore does not establish
cue-memory use. The other seeds and all recurrent conditions failed.

The first proposed architectural experiment is a general sparse associative
population with excitatory/inhibitory recurrence and local regulation,
independent of feature meanings and game rules. It should first be evaluated
on paired versus unpaired sensory exposure, partial-cue recall, unrelated
patterns and recurrent-edge ablation before claiming working memory,
observation transfer or planning. This is a proposal requiring architectural
approval, not an implemented or demonstrated capability.

## Follow-up: continuous associative prototype

The first proposal is now an opt-in `associative=True` mechanism, not the
default learner. Sensory allocation and recurrent connectivity grow inside
the brain from raw single-feature observations; no feature-pair vocabulary is
preallocated. Ordinary training carries activity across observations and
episodes. Local inhibition, intrinsic regulation and recurrent consolidation
operate inside the brain; regulation does not reset activity. See the full
[protocol and results](EXPERIMENTS.md#experimental-associative-recurrence).

- Simple AB exposure learned partial-cue B reactivation across seeds 17, 29
  and 47; a recurrent anatomical lesion on frozen clones removed it.
- Adding BC did not produce reliable compositional recall. At gaps of three
  or 12 ticks, A evoked all three B features but only one C feature. At 32
  ticks, A evoked C but not B. These are not robust A-to-B-to-C chains.
- Non-simultaneous A/B/B/C exposure evoked C under A at short gaps but not
  at 32 ticks. Continuing neural activity can teach sequential associations;
  "unpaired" is not a no-learning control.
- An initially inadequate inhibitory range allowed ongoing A/B/C activity
  even under unrelated D. Correcting that range suppressed this contamination
  in the final runs without external activity resets. Both natural-state and
  explicitly context-cleared cloned probes are now reported.
- The small E/F interference phase retained the measured A responses, but
  does not establish general retention or revision. New E/F experience grew
  the network from 30 to 43 nodes.
- The current 256-episode detour comparison still scored 0/256 held-out cases
  before and after in both modes on all three seeds. Memory/action transfer,
  a learned world model and planning remain unestablished.

That first prototype still supplies neural wiring rules and local plasticity
in Python. It did not provide learned feature abstraction, neural reward
prediction or internally generated trajectory replay. Existing legacy
self-recurrence/reset protocols remain separate comparison mechanisms; their
historical scores must not be pooled with this continuous-state experiment.

## Follow-up: remaining general neural mechanisms

The optional `systems` composition now adds heterogeneous short-term synaptic
transmission, elapsed-time credit across plastic pathways, spike-based reward
prediction, fast/slow temporal circuitry, spontaneous neural replay and
actual-motor efference copy. See
[mechanisms and scientific controls](EXPERIMENTS.md#experimental-developing-neural-systems).
These are general neural mechanisms, not external solvers. Ordinary
environments cannot allocate their vocabulary, write representations, clear
context or force memory consolidation. The default learner is unchanged.

Important implementation findings:

- The fast temporal trace alone had decayed before quiet replay opportunities,
  and the initial replay test produced no reinforced transitions. Adding a
  slower, cell-local activity trace made previously active cells excitable
  during internally initiated bursts. This is not a saved episode or selected
  important memory; broad spontaneous coactivation remains a confound.
- Short-term transmission can differ from persistent weights. Motor inhibition
  now accounts for the actual per-tick release gain rather than assuming
  raw weights always equal transmitted drive.
- Reward-modified recurrent contacts must not be consolidated twice by the
  original associative clock and the new readout/critic clock.
- Context-cleared scientific clones must also clear new physiological traces,
  synaptic resources and neural credit; otherwise they do not isolate learned
  connectivity. No such clearing occurs during ordinary episodes.
- The long credit trace is broader, not automatically more selective.
  Overlapping experiences and global valence can still misassign credit.
  An alternating-valence probe initially saturated both critic channels for
  both cues: shared 100-tick source credit outlasted the predictor's response.
  A separate ten-tick critic-source trace restored signed cue conditioning
  across three seeds while preserving long actor credit. That correction
  does not establish improved action learning.
  There is no neural TD bootstrap, learned task boundary, selective working
  memory gate, learned abstraction hierarchy or counterfactual planner.
- Fast temporal candidates still sample only eight existing peers per new
  cell. Particular action/outcome contacts are not guaranteed, and indirect
  association is not the same as a reliable predictive circuit. Increasing
  vocabulary size alone can make that coverage problem worse.

CPU measurements reached 6,665 neurons/96,157 synapses at about 67 MiB of
traced post-growth Python allocation, but only about 244 active and 183 quiet
learning ticks/second in the full stack. This supports a future array-backed
simulation investigation, not an immediate GPU migration or an assumption
that more neurons solve the cognitive failures.

The final environment-only curriculum ran all six conditions across seeds
17/29/47 at 128 trials per stage, then baseline/full at 512. All 305 software
tests passed. The cognitive results remain mixed or negative:

- Simple two-action baseline acquisition reached 8/8 held-out-nuisance
  probes on every seed, but fell to 4/8 by the lifetime's end. Full post
  scores were 6/8, 0/8, 8/8 at 128 and 6/8, 1/8, 6/8 at 512.
  Larger training budgets did not remove seed sensitivity or reliably retain
  the skill. Unknown frozen nuisance channels can be absent, so these small
  panels are not evidence of learned novel-noise filtering.
- All full runs had 96 internal replay ticks, yet no expected-next-tone
  fast-cell firing, no detour wins and no dungeon wins. Replay and efference
  circuitry exist; effective action-conditioned prediction and planning are
  not demonstrated.
- Full foraging utility stayed negative and mask/reversal performance stayed
  poor. Omitting neural reward improved simple-stage acquisition on seed 29,
  so the new reward/credit system cannot be claimed to improve every task.
  Its fast critic-clock correction restored cue valence discrimination, not
  robust actor learning.
- Baseline seed 47 reached 6/12 detours at 512 trials. A constant route can
  achieve half the balanced goals; this is not established working memory.

See the [complete results and confounds](EXPERIMENTS.md#final-curriculum-findings).
The next useful investigations are neural assembly separation, population
coding, structural contact growth and more selective temporal credit—not
external resets, computed answers or a larger vocabulary alone.

## Follow-up: simple acquisition credit assignment

The simple-acquisition failure is now explained and resolved. The remaining
failures are not. See the
[protocol, tables and controls](EXPERIMENTS.md#simple-acquisition-credit-assignment-investigation).

**Verified causes**, each established with isolated controls across six
seeds:

1. **The pairing window equalled the tag lifetime.** The neural reward system
   paired a motor spike with every presynaptic spike in roughly the last 100
   ticks. Both lamps, every background and the unchosen motor received
   identical weight changes. Changing only the environment's
   inter-trial interval, with the neural rule unchanged, moved the learner
   from chance to 48/48.
2. **Residual tags from earlier decisions.** Each outcome was credited to
   roughly 14 previous decisions. A diagnostic-only tag clear restored
   learning.

**Excluded for this task:** overlapping lamp assemblies (the other lamp was
active on at most 4% of decision ticks), absent contacts, short-term
depression and fast-cell motor credit. The earlier critic-readout timing
hypothesis was **rejected**: holding the readout constant did not help.

**What changed in the brain.** Two general, local mechanisms are now the
`SpikingBrain` default whenever `"reward"` is enabled. A third,
reconsolidation, was added afterwards (see the follow-up below):

- A 0.5-per-tick spike-timing pairing window for tagging, while tags keep
  their 0.99-per-tick lifetime.
- Synaptic tag capture, in which outcomes consume the tags they convert, in
  proportion to `|reward|`.

Pairing alone was tested first. It regressed retention with delayed outcomes
at short intervals; capture resolved that. Neither mechanism suffices alone.
The legacy rule remains available as an explicit comparison
(`full-legacy-credit`), and the earlier `full` results reproduce exactly.

**Results.**

- Reward-only learners now score 48/48 acquisition, reversal relearning and
  retention on every seed, at intervals of 4 or 32 ticks with outcome delays
  of 0 or 4.
- The full stack averages 45–48/48.
- In the curriculum, the full learner's held-out-nuisance simple skill is
  8/8 post and 8/8 at lifetime end on all seeds at 128 trials. At 512 it
  scored 6, 8, 8 post and 7, 8, 8 final before reconsolidation, and
  8, 8, 7 / 8, 8, 8 with it. Legacy credit scored 6, 0, 8 / 7, 0, 8 and
  6, 1, 6 / 6, 0, 8; the baseline decays to 4/8.

**Reconsolidation follow-up.** The foraging failure was partly a
measurement problem. The frozen panel mixes two seasons with opposite rules,
so a stationary policy's optimum there is 0, and "avoidance" was not a lost
skill.

A seasonal probe showed that first-season discrimination works: 24/24 safe
and 0/48 toxic cues eaten across six seeds. The reversal after an unannounced
season change fails for two verified reasons:

- Consolidated eat contacts were almost immune to punishment. The stable
  component stayed at 0.15–0.24 while the labile component fell to about 0.
- The newly safe species was almost never sampled (the losing action has
  about a 1% chance, and ignoring earns relief).

Reconsolidation of reactivated contacts (now the default) cut persistent
toxic eating after the reversal from 17/48 to 3/48 in frozen probes. It also
made the full stack near-perfect on the simple task at 4-tick intervals
(48 / 47.7–47.8 / 48), and at 512 trials gave the first positive foraging
training utility (+39 and +33 on two of three seeds). It did not make the
newly safe species attractive. Broad exploration noise, tried only as a
diagnostic, also did not.

**Still failing, or newly exposed:**

- *Foraging reversal.* Under an unannounced rule change, reversal remains
  slow. One seed of three still settles into avoidance. A neural context
  inferred from recent outcomes is a likely missing capability; it has not
  been tested.
- *Reversal trade-off.* With reconsolidation, explicitly reversed rules
  overwrite the contradicted contacts. At 128 trials the original 16-action
  report rule was retained less often after the reversal stage (1/1/1 vs
  2/3/2), and a season that cycles back recovers slightly less of its
  unrevised memory.
- *16-action reports, delayed reports, tone prediction, reversal, detour and
  dungeon* show no meaningful change; detour and dungeon wins remain zero.
- *Remaining full-stack cost.* Each added system (short-term dynamics, replay
  or prediction circuitry) costs a few trials relative to reward alone. This
  is measured but not attributed to a single cause.
- *Lamp-versus-background held-out probes* improved, but remain statistically
  ambiguous.
- *Untested capture trade-off.* Capture means a full-magnitude intermediate
  outcome consumes credit that a later outcome would also need. Current
  curriculum episodes deliver a single outcome, so this trade-off is untested.

## Follow-up: 16-action report and pattern completion

See the
[investigation](EXPERIMENTS.md#16-action-report-pattern-completion-and-evidence-gated-association).

**Verified causes.**

- *Cue unavailable at the decision.* Lit relays were active at the decision
  tick in only about 50% of trials in the baseline, and 1–25% in the full
  stack, because short-term depression removed the reverberation.
- *Pattern completion, confirming hypothesis 1 for overlapping patterns.*
  Absent lights fired in 94–98% of subset-mask trials, merging 0101, 1010
  and 1111 and misdirecting credit.

**Evidence-gated association (now the default for associative brains).**

- It fixed the documented compositional-recall failure: A evoked both B and
  C at every gap.
- It removed spurious non-simultaneous association at gaps of 12 ticks or
  more.
- It tripled the baseline's frozen report score (4.7 → 15.0/32) and raised
  reward-only from 8.7 to 13.5/32.
- It removed most of the full stack's simple-task cost at long intervals.
- With it, the curriculum's simple skill is retained 8/8 on all seeds at both
  budgets.

**Still failing.**

- The full stack's report score did not improve with evidence gating
  (11.5 → 10.8/32). Opt-in slow readout currents helped it (15.0/32), but
  every learner remains at roughly two report classes. Unseen masks score 0.
- The constant bell cue dominates readout and credit, completion is only
  partly reduced, and excitatory-only readout struggles to separate a
  superset from its subsets.
- A diagnostic located the core limit. With the lights present at the
  decision, four disjoint single-light masks were learned 32/32 on every seed
  by every learner. The four overlapping trained masks reached only
  9.8–19.7/32. Overlapping-pattern discrimination, not sparse-success
  credit, is the missing capability. Learned inhibitory readout or assembly
  competition is the proposed next mechanism; it is not implemented.
- Slow readout collapses the legacy-credit baseline (15.0 → 5.0/32), because
  that credit rule does not scale tags by each relay's contribution.
- The +39/+33 foraging training utility at 512 trials was not reproduced
  with evidence gating (-11/-10/-19). The seasonal probe shows no systematic
  deficit, so that earlier gain is fragile rather than established.
- Quiet-time replay can no longer potentiate recurrent associations.

## Follow-up: overlapping patterns, inhibition and bias credit

See [the investigation](EXPERIMENTS.md#overlapping-patterns-inhibitory-readout-and-bias-credit).

**Verified, with the lights present at the decision:**

- Under neural reward the bias channel never learned, so "nothing present"
  could not be reported. Bias credit, now the default and enrolled for actor
  credit only, fixed this.
- Opt-in feedforward inhibitory readout, together with bias credit, raised
  the full stack from 19.8 to 29.5/32 on overlapping masks over six seeds.
  The disjoint control stayed at 32/32.
- With bias credit, 512-trial foraging was net-positive on two of three seeds
  again.

**Still failing:**

- *The curriculum's delayed (bell) report* stays around 11–20/32. Pattern
  completion during the delay makes subsets look like the superset; this
  needs selective, completion-resistant working memory. Bias credit made the
  full stack worse on that delayed task (14.2 → 10.8).
- *Exploration traps* persist: a strongly dispreferred action keeps only
  about a 1% chance.
- *Inhibitory readout* has no curriculum benefit yet and adds about 85
  neurons, so it remains opt-in.

## Follow-up: punishment strength

A stronger punishment signal is not the missing capability. See the
[results](EXPERIMENTS.md#punishment-strength-and-adaptive-alarm).

**What helped.** Fixed three-fold punishment and an adaptive alarm both sped
up unlearning after an unannounced foraging season change. Safe-species
eating after the switch rose from 0.11 to 0.33 (fixed) and 0.40 (alarm).

**What did not.**

- *Discrimination got worse.* The alarm learner ate more toxic food (0.34 vs
  0.25), and overlapping-mask scores fell from 25.5 to 21–22/32.
- *A three-fold success signal caused compulsive eating*, with net foraging
  -38 to -57.
- *The curriculum was unchanged:* `full-alarm` matched `full`.

The alarm stays opt-in.

**Relief is not the cause of avoidance.** Positive errors after ignoring a
predicted-bad food were about 3.6 times larger for toxic than for safe species
in the full brain. Removing relief from the actor reduced avoidance but
raised toxic eating as much as safe eating. Net foraging utility fell in
every variant, for example from -18.2 to -19.5 or -23.3 in the full brain.
The missing capability is knowing which species is currently safe.

**Surprise-scaled exploration did not release the traps.** Volatility,
meaning recent unsigned error above its usual level, barely rose after the
foraging switch: the exploration multiplier went from 1.20 to 1.33, because
an avoiding brain receives few surprising outcomes. The stationary 1111
report failure does not raise volatility at all. Raw unsigned error raised
noise everywhere (about 2.5 times), worsening foraging from -18.2 to -26.8
without fixing 1111.

## Follow-up: seasonal foraging and fast synaptic memory

See [the experiment](EXPERIMENTS.md#seasonal-foraging-fast-synaptic-memory).

**Verified.** With fast synaptic memory (gain 10), the brain forages
profitably through unannounced, cycling seasonal rule changes at 90-day
seasons: +17.7 on average, positive on 6/6 seeds, versus -20.2 by default.
Adding leaky-homeostatic exploration gave +25.2.

**Still failing.**

- *Shorter seasons* are still slightly negative (30 days: -2.0; 60 days:
  about 0).
- *No savings* when a season returns: no stored representation of the
  season is formed.
- *Felt-outcome observations* did not help.
- *Stationary discrimination worsens:* overlapping masks fell from 25.5 to
  18.0/32, so fast memory stays opt-in.

Inferring a latent context, and letting it regulate fast versus slow
learning, remains the open problem.
Volatility-gating the fast gain kept 90-day foraging positive on every seed
(+12.0) and partly restored overlapping-mask discrimination (20.7 versus
18.0/32 for the fixed gain; the default is 25.5).

## Follow-up: seasonal clues and conjunction cells

See [the experiment](EXPERIMENTS.md#seasonal-clues-and-error-driven-conjunction-cells).

**Seasonal clues alone did not help**, as predicted. Using them requires
conjunctions such as "red with dim light", which an additive single-feature
readout cannot express.

**Error-driven conjunction cells plus fast memory** made nine-season
foraging clearly positive: +11.5 with clues and +22.8 without, against about
-1 without conjunctions. The gain does not come from using the clues.

**No savings on season return yet.** Red × season-clue conjunctions learn the
correct preference, but slowly: margins of about 0.02–0.09 per cell, with
credit shared across about 15 co-active sources. The bias channel's ignore
prior and the clue features' single-feature "ignore" preferences outweigh
them. A stored, reusable idea of the season is therefore not yet demonstrated.

## Follow-up: seasonal savings achieved

See the [results](EXPERIMENTS.md#seasonal-savings-reliability-weighted-credit-and-conjunction-consolidation).

Three opt-in mechanisms together produced clue-dependent savings across five
cycles of unannounced seasonal rule changes:

- error-driven conjunction cells;
- reliability-weighted credit;
- fast-to-slow consolidation in conjunction cells.

**Results.** Net utility was +48.5 with clean clues and +72.0 with noisy
clues (6/6 seeds positive). Early-season performance rose every cycle. The
same brain without clues scored -16.8 and showed no savings.

**Causal check.** A frozen probe just before a returning season chose the
right food from the clues alone: 3.33 of 4 safe cues eaten intact, versus
0.33 of 4 after the conjunction readout was lesioned. Clearing transient
context did not remove it.

**Side effects.** Overlapping-mask discrimination improved to 27.8/32. The
simple task was unchanged.

**Still open.**

- Seed 59 did not learn the mapping.
- Conjunctions are only pairwise.
- The mechanisms are opt-in and have been tested on one task family.
- The delayed bell report, detour, dungeon and tone prediction remain
  unsolved.

## Follow-up: working memory and the integrated default

See [selective working memory](EXPERIMENTS.md#selective-working-memory) and
[integrated default](EXPERIMENTS.md#integrated-default).

**Verified.**

- *Delayed report.* Sensory memory cells, loaded only by their own sensor
  and cleared by action, raised the isolated delayed report from about 8–10
  to about 25/32 at every delay, including the untrained delay 8.
  Clearing transient context or lesioning the memory readout returned it to
  8/32.
- *Seasonal savings.* These held on 10 seeds with clues of reliability 0.8 or
  more and seasons of 60 days or more. Partial clues suffice. The noisy-clue
  advantage seen with six seeds was sampling noise.
- *Integrated default.* All matched benchmarks improved or held steady
  against the previous default, with exact reproduction of earlier results
  via `PREVIOUS_DEFAULTS`.

**Still failing.**

- *Detour, dungeon and tone prediction* remain at 0.
- *Memory gating is not learned.* The fixed clear-on-action rule would
  prevent a cue from surviving several actions, as detour requires.
- *Short seasons* (30 days) and *unreliable clues* (0.6) do not produce
  savings.
- *Mechanisms interfere when combined.* The integrated brain scores below
  each mechanism's isolated peak, and it uses about 1.75 times as many
  neurons.

## Follow-up: dungeon, temporal-difference learning and curiosity

See [the experiment](EXPERIMENTS.md#dungeon-temporal-difference-learning-and-novelty).

**Verified.** Undiscounted TD bootstrapping turned rare lucky wins into a
learned plan on two of six seeds. Wins per 1,024 episodes rose from 5 to
about 180, and the frozen greedy policy executed the optimal six-step plan
from the courtyard 10/10 times, including taking the torch. Without TD:
0/6 seeds, 0/30 frozen.

**Still failing.**

- *Most seeds never complete the chain often enough* for TD to propagate
  value (4/6 seeds).
- *Blue-key starts fail:* the learners repeat `unlock` with the wrong key,
  never conditioning on the key's colour, and the longer chains are never
  learned.
- *Simple novelty curiosity hurt or did nothing.* With novelty in the
  value, the critic came to expect the bonus and exploration collapsed
  after habituation. Actor-only novelty led to no wins.
- *A discount below 1* produced a uniform positive TD error under uniformly
  negative values, collapsing the policy onto one action; γ = 1 removed
  this.

**Context separation in the dungeon.** Focused blue-key training taught one
learner the key distinction (frozen 10/10 from the hallway with the blue
key), but it erased the courtyard plan on both learners (10/10 → 0/10).
Single-feature associations, such as "torch not held → take", transferred
between rooms. Mixed training never learned the distinction. Repeating an
action that no longer changes anything is the common failure signature.
