# Shared-brain failure modes

Open limits of the growing `SpikingBrain`. The integrated results refer to
the defaults used when neural reward is enabled. Opt-in experiments and
earlier controls are identified where they inform an open failure.
[Experiment records](EXPERIMENTS.md) · [Game protocols](GAMES.md)

## Learning and control

- **Delayed navigation and memory across actions.** The integrated
  curriculum scored zero frozen detour wins. Sensory memory has a fixed
  12-tick hold window by default and motor spikes clear it. That mechanism
  helps delayed report of familiar cues.
  In focused paired-report probes, opt-in learned release survived six
  intermediate moves on three of six seeds after one-move training. An
  opt-in keep pulse carried active memory through twelve moves, with an
  elapsed-time-matched quiet probe and a refresh lesion verifying the
  contribution of that pulse. With longer detour practice, four of six
  learned-release brains reached both goals with continuously visible cues.
  Opt-in local gates learned to release one of two competing cues and preserve
  the other in focused discard and replacement probes. One detour seed used
  this mechanism on both goals after visible-cue practice in matched frozen
  probes. No fresh seed replicated the brief-cue result, and direct brief-cue
  practice still produced single-route policies. Reliable generalization to
  unfamiliar cue combinations and continuous navigation remain open.
  [Integrated curriculum](EXPERIMENTS.md#integrated-default) ·
  [Working memory](EXPERIMENTS.md#selective-working-memory) ·
  [Learned release](EXPERIMENTS.md#learned-working-memory-release) ·
  [Decision-driven refresh](EXPERIMENTS.md#working-memory-refresh-during-decisions) ·
  [Detour controls](EXPERIMENTS.md#detour-with-matched-credit-and-cue-visibility) ·
  [Independent release](EXPERIMENTS.md#independent-release-of-active-working-memories)
- **Reporting overlapping patterns.** Integrated readout reached 29.5/32
  when familiar masks were visible at the decision. At 512 trials per
  curriculum stage, it reported only 2 of 4 trained masks immediately and
  10 of 20 delayed probes on each of three seeds. Reliable reporting of
  unseen masks and retention across conflicting mappings remain open.
  [Report-task controls](EXPERIMENTS.md#16-action-report-pattern-completion-and-evidence-gated-association) ·
  [Integrated results](EXPERIMENTS.md#integrated-default)
- **Predicting action consequences.** The integrated curriculum still
  scored zero on fast-cell tone prediction. The brain produces spontaneous
  replay activity, but these probes have yet to demonstrate reliable
  action-conditioned prediction or the use of replay for planning.
  [Curriculum findings](EXPERIMENTS.md#final-curriculum-findings) ·
  [Integrated results](EXPERIMENTS.md#integrated-default)
- **Dungeon exploration and context separation.** The integrated default
  scored zero frozen wins in the stage-only comparison. In a later matched
  six-seed experiment, opt-in temporal-difference learning acquired the
  courtyard route on 2/6 seeds. Routing shortfalls to uniform conjunction
  growth raised that to 5/6, with all three gains in the pilot. Both
  conditions failed every frozen blue-key start. Earlier focused blue-key
  practice taught one of two TD learners the hallway route and erased the
  courtyard route in both.
  [Dungeon experiments](EXPERIMENTS.md#dungeon-temporal-difference-learning-and-novelty) ·
  [Shortfall-growth follow-up](EXPERIMENTS.md#follow-up-on-frustration-and-sensory-conjunctions)
- **Foraging under fast or weakly signalled reversals.** Savings on return
  to a season are reliable in the measured regime of at least 60 days and
  clue reliability of 0.8 or higher. They weaken at 0.6 reliability and
  were absent at 30 days. Earlier reversal controls found that an
  avoidance policy can keep the learner from sampling the newly safe
  option. Surprise-scaled exploration failed to release that trap. A
  decaying action-recency trace sampled ignored actions without surprise,
  but at a matched 60-day exploration budget broad noise found the new safe
  food earlier and action recency lost more utility than standard noise.
  [Seasonal robustness](EXPERIMENTS.md#seasonal-savings-robustness-anomalies-and-generalization) ·
  [Exploration controls](EXPERIMENTS.md#punishment-strength-and-adaptive-alarm) ·
  [Neglected-action resampling](EXPERIMENTS.md#neglected-action-resampling-with-a-decaying-motor-trace)

## Transfer and retention

- **Observation and inspection transfer.** In the growing observation-only
  probe, aligned demonstrations, mismatched demonstrations and no
  demonstrations all scored 32/64 before target practice on the one seed
  tested. Learned inspection on unfamiliar layouts and cross-environment
  transfer remain unestablished. The older inspection scores used a
  fixed-hashed protocol and recurring sigils that could support successful
  key choice without learning which view helps.
  [Observation-only transfer](EXPERIMENTS.md#observation-only-transfer-to-interactive-choice) ·
  [Inspection controls](GAMES.md#transfer-inspection-to-unfamiliar-layouts)
- **Long-term interference and relational generalization.** In the
  three-seed short lifetime comparison, context modes traded off earlier
  crossing and temporal performance, and held-out matching and delayed
  matching remained inconsistent. Robust retention across a longer
  shared lifetime, and transfer to unfamiliar sequences, rules and
  environments, still lack matched evidence.
  [Short lifetime probes](EXPERIMENTS.md#short-lifetime-probes-one-seed-result-and-three-seed-mode-comparison)

## Architecture and scale

- **Representation and regulation.** The reward-enabled brain grows
  pairwise conjunctions under a fixed growth rule. Learned hierarchical
  abstraction and flexible memory gating remain open. Motor exploration
  and optional homeostatic bias still depend on supplied controller rules.
  [Developing systems](EXPERIMENTS.md#experimental-developing-neural-systems) ·
  [Conjunctions](EXPERIMENTS.md#seasonal-clues-and-error-driven-conjunction-cells)
- **Growth cost and lossy retirement.** The integrated curriculum used
  about 1.75 times as many neurons as the previous default. Sensory
  retirement is opt-in and limited to the non-associative shared
  encoder. Aggressive retirement discarded learned cues in the retention
  audit, and the audit leaves runtime and memory savings unverified.
  [Scaling measurements](EXPERIMENTS.md#cpu-scaling-and-gpu-decision) ·
  [Retirement audit](EXPERIMENTS.md#organic-growth-and-frozen-retention-audit)

Frozen probes omit unknown sensory channels. Success with unfamiliar
scenery can therefore reflect performance with those channels absent.
[Evaluation caveats](EXPERIMENTS.md#environment-only-curriculum)
