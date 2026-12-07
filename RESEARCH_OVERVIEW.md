# Spikebrain: an experimental learner

**Research overview - 6 December 2026**

## In one paragraph

Spikebrain explores whether small networks of simulated spiking neurons can
learn useful behavior, memory and cooperation through experience. The goal is
not to hand-code solutions to individual puzzles, but to understand which
general learning mechanisms let a system discover solutions for itself. Recent
experiments show that two independently initialized agents can develop useful,
bidirectional signaling conventions for simple tasks. They can also get stuck,
avoid exploration and forget previously successful conventions. This is a
research prototype, not a general artificial intelligence or a model of human
consciousness.

The repository also contains older routing, associative-memory and game
experiments. They are separate prototypes, not capabilities of one unified
brain. The original text-routing demo emits binary classifications rather than
natural-language answers. This overview concentrates on the current shared
spiking cooperative learner; results from the older controllers should not be
combined into claims about its abilities.

## What a brain actually does

The cooperative agents receive observations, exchange arbitrary signals and
select actions by competition between motor neurons. Outcomes supply scalar
reward or punishment. Recent neural activity makes particular connections
eligible for learning; reward changes those connections. Periodic "sleep"
consolidates selected synaptic changes.

Here, "sleep" is a scheduled consolidation operation, not demonstrated
biological sleep or a process that reasons out task solutions offline.

```text
Environment observations
          |
          v
Sensory channels -> spiking activity -> competing motor neurons -> action
                           ^                                  |
                           |                                  v
                    synaptic learning <-------------- outcome feedback

Agent A -- arbitrary signals --> Agent B
Agent A <-- arbitrary signals -- Agent B
```

Each agent has its own weights, prediction state, input traces and random
streams. A signal has no supplied meaning. Its usefulness must emerge through
experience with the other agent. The environment can decide which action
succeeds, but the brain cannot inspect the hidden rule or the partner's private
observation.

The current encoder supplies individual sensory marks and all co-present pairs
of marks. That is a designed representational aid, not evidence that the brain
invented its own sensory vocabulary. Decisions ultimately depend on neural
activity and learned connection strengths.

## The playground

The shared playground has three stations:

| Station | Task | Information and cooperation |
| --- | --- | --- |
| Grove | Eat safe food and avoid toxic food | One agent sees the species; the other chooses whether to eat. |
| Vault | Select the appropriate key | The information flows in the opposite direction from grove. |
| Bench | Choose a sorting gate | The informed agent describes the situation through arbitrary signals. |

An optional fourth station, **prisoners choice**, lets the same independent
brains play three-round matches. Each round has an arbitrary declaration,
simultaneous cooperate/betray choices and visible outcomes. Mutual cooperation
earns one point each; unilateral betrayal earns the betrayer three and the
other zero; mutual betrayal earns zero each. Each brain learns from its own
points. No token meanings, promises or strategy are supplied. This is a new
environment for studying competing objectives, not a demonstrated ability to
negotiate trust or plan strategically. Enable it with `--prisoners-choice`.
Initial four-seed checks mostly produced exploitation or mutual betrayal;
the strongest persistent mutual cooperation occurred with signals disconnected.
That does not demonstrate communication-based trust.

Follow-up isolated practice added longer conversations and optional feedback
of each brain's own total at match end. In one pair, learned turn-taking gave
three points each versus one each with transmission removed; changing a
particular token also disrupted play. Other pairs exploited one another,
needed no signals, or lost the communication advantage with more practice.
These are limited message-linked game policies, not general negotiation.
The original payoffs are unchanged, and no word meanings or action sequences
were supplied.

Agents can emit four tokens or remain silent. Multi-tick exchanges allow a
reply to depend on an earlier signal. In free play, both must agree on a station.
Stations temporarily deplete, sleeping partners may be unavailable, and the
grove's safe-food rule changes during training.

An optional private spotlight highlights a currently useful station to one
agent. This tests whether signaling can help choose where to cooperate, rather
than only what to do after arriving.

**A crucial limitation:** the ordinary bench supplies a coarse `same` or
`different` cue. Learning to communicate that cue is not learning to compare
two raw objects. A harder version supplies the travelers' individual traits
without a comparison label. That harder task remains unsuccessful.

## What has been demonstrated

Different experiments answer different questions. A perfect score in the
isolated communication task does not mean perfect autonomous free play.

### 1. Simple bidirectional communication

An isolated exercise privately highlights one of three goals, alternates which
agent is informed, permits arbitrary signal exchange and rewards both agents
only when they choose the highlighted goal together.

With motor homeostasis and 12,000 training trials per pair:

- Five of six independently trained pairs achieved **72/72** frozen probes.
- The remaining pair achieved **60/72**.
- Both development pairs achieved **36/36 in each direction**.
- Their performance fell to **24/72** when communication was disconnected.
- Independently disconnected training scored **24/72** on all four tested
  development/fresh seeds.
- Shuffled signals and directional mutes also reduced performance.

Frozen probes disable learning and exploration noise. They use unseen clutter,
so the results are not simply scores on the exact training scenes.
Disconnecting and replacing signals tests whether transmission makes a causal
difference.

These results support learned, useful signaling in this limited environment.
They do not demonstrate human language, unrestricted reasoning or understanding
an arbitrary new partner. The 24/72 disconnected score is not a fully random
pair baseline: the informed agent can still learn its own correct choice.

### 2. Multiple station skills in the same pair

A fixed basic-training curriculum followed by 12,000 free-play turns was tested
on two development seeds and two fresh seeds:

| Final frozen station performance | Result |
| --- | --- |
| Three pairs | Grove 36/36, vault 36/36, coarse bench 24/24 |
| Fourth pair | Grove 36/36, vault 24/36, coarse bench 24/24 |
| Disconnected-trained pairs | Grove 12/36, vault 12/36, coarse bench 12/24 |

All four connected pairs exceeded fixed-action baselines simultaneously at the
three stations. However, **equal-budget interleaved station practice achieved
perfect station scores in all four pairs**. The newer curriculum is useful
experimental scaffolding, not a demonstrated improvement over that simpler
control.

The grove baseline deserves special care: always ignoring food is correct in
two of its three states. Therefore, 24/36 is not evidence of learning the full
grove task.

### 3. Lobby signaling: promising but inconsistent

With basic training and motor homeostasis, frozen free-play spotlight capture
was **178/359** across four pairs, versus **73/429** after disconnected training.
Substituting the final signal changed listener commitment on roughly
28-46% of eligible probes; disconnected-trained pairs showed no such sensitivity.

But a fixed-ready probe was much less consistent: one pair achieved **87/96**
joint spotlight choices, while the other three achieved **29/96, 33/96 and
34/96**. The strong result did not replicate cleanly on fresh seeds.

The evidence supports some signal-dependent lobby behavior, not a reliably
generalized negotiation strategy. Pooled free-play rates are descriptive:
different learned policies change which opportunities occur.

## What does not yet work reliably

- **Retention across overlapping tasks:** changing the cue-to-goal mapping in a
  visually similar room can wipe out the old behavior even after a pair has
  mastered the original room. The next section separates this from drift
  during continued practice of one task.
- **Raw relational comparison:** after basic training, raw-bench probes scored
  11/24 and 14/24; after the shorter retention diagnostic, both scored 12/24.
  This is not convincing evidence of comparison learning.
- **Learning what is worth learning:** intrinsic learning-progress mechanisms
  have been implemented, but do not yet reliably improve exploration, transfer
  or lobby negotiation.
- **Immediate mastery after basic training:** several station protocols were
  incomplete when the curriculum ended. Later free-play improvement must not
  be credited to an already-mastered foundation.
- **A universal brain across all old toys:** older standalone games use
  different controllers, sometimes including external planners or memory
  systems. Running those games does not train this cooperative pair.
- **Broad partner understanding:** earlier stranger-swap experiments showed
  limited recovery of useful signaling, not a general ability to understand
  unfamiliar agents. No new stranger-swap success is claimed here.

## Neural mechanisms versus external scaffolding

This is a hybrid architecture. Calling it a spiking system does not make every
operation a biologically realistic neural circuit.

| Layer | What supplies it |
| --- | --- |
| Activity propagation and motor competition | Simulated spiking neurons and synaptic connections |
| Learned action tendencies | Plastic synaptic efficacy, stable/labile components and eligible activity |
| Reward prediction, curiosity and homeostatic state | Local analog fields and Python arithmetic attached to neural components |
| Observations, hidden task rules and rewards | External environment simulation |
| Curriculum, sleep timing and experimental interventions | External scheduling and evaluation |
| Ordinary bench comparison category | Explicit sensory scaffolding, removed in the raw-trait challenge |

The agents do not share weights or receive a supplied signal dictionary.
Nevertheless, the sparse encoder, update formulas, curriculum and evaluation
are engineered choices. Successful behavior demonstrates the capability of
this particular hybrid system, not the emergence of a fully biological brain.

## Why basic training is legitimate

The optional curriculum gives every supported shared-brain toy a fixed practice
block at each implemented difficulty, then permits free choice:

1. Public-cue station practice, with each agent taking its own action attempts.
2. Private-cue station cooperation.
3. The raw-trait bench challenge.
4. Joint-choice practice with an independently initialized partner.
5. Normal persistent free play.

The same brains and their sleep clocks persist throughout. The default
curriculum gives 1,650 completed practice attempts, plus sleep interruptions.
There is no "repeat until successful" gate. Failures count toward the budget.

This is an externally provided opportunity to learn, not an externally supplied
solution. The current option covers the cooperative playground, not every
legacy game.

## Why homeostasis helped

Earlier pairs often settled on whichever action or station first worked.
Motor homeostasis changes neuron excitability using recent firing, giving
underused outputs an opportunity to compete. That substantially improved
discovery of communication conventions.

Its weakness is that frequent activity is penalized even when it is productive.
A good convention can therefore keep being perturbed. The follow-up
reward-sensitive variant applies inhibition after negative terminal outcomes,
leaves neutral outcomes alone, and lets positive feedback relax prior
inhibition. It uses local eligible activity, not a task-specific assessment of
which action should have been chosen.

The follow-up has now tested that variant:

- At 12,000 isolated trials, scores were **72/72, 72/72, 72/72 and 48/72**:
  useful communication emerged, but this was not uniformly better than the old
  rule.
- At 48,000 trials, scores were **72/72, 72/72, 72/72 and 60/72**. Both
  development pairs retained perfect conventions. The matched old-rule scores
  were **60/72, 48/72, 60/72 and 60/72**. One fresh pair remained incomplete.
- Disconnected training scored **24/72** on every tested pair.
- With one goal occurring 80% of the time, performance weighted to that
  distribution varied from **10% to 95%**. A simple frequent-goal habit achieved
  80% without homeostasis. The new rule therefore did not reliably preserve
  productive repetition.
- In the full playground, **none of the four pairs exceeded the grove
  fixed-action baseline while mastering the other stations**. This was a clear
  regression relative to ordinary homeostasis with the same basic training.
  Frozen spotlight capture also fell from 178/359 to 152/368.

A separate diagnostic found that frequent, usually successful contacts could
still be weakened by the underlying aversive synaptic rule. Correcting that
local erosion with an existing symmetric rule did not reliably fix skewed
coordination.

**Conclusion: retain reward-sensitive homeostasis as an experimental option,
not a recommended replacement.** The isolated retention improvement is
interesting; poor transfer and inconsistent useful repetition remain negative
results. The variant also moves adaptation to terminal feedback, so timing must
be controlled before assigning the improvement solely to reward sensitivity.
No raw-comparison capability or general solution is claimed.

## What the retention and lattice experiments established

**Continued practice can suppress a convention that the synapses still
support.** Restoring the earlier motor inhibition on two checkpoint copies
recovered the original scores with the later excitatory weights still in
place. The same intervention failed later in one of those pairs. A separate
partner-swap probe found that a pair could retain a perfect score together
even as one member became less compatible with its earlier partner. The
[retention runner](experiments/games/coordination_retention.py) measures
these effects separately from a simple end-of-training score.

**Reduced motor inhibition drift helped in one environment.** With a small
leak in motor inhibition, four development pairs scored 72/72 at the
12,000, 24,000 and 48,000-trial checkpoints. One of two fresh pairs
dropped to 60/72 at the intermediate checkpoint and recovered by the final
one. Extending training to 96,000 trials exposed two further drops to 60/72.
In the full playground, one of four leaky
pairs exceeded all three fixed-action baselines, compared with four of four
under ordinary homeostasis. Terminal-timed updating without sensitivity
to reward sign reached 240/288 at the final checkpoint. The sign-sensitive
version reached 288/288 on the same four development seeds.

**Different tasks need enough distinct sensory evidence.** Learning a second
room with nearly identical cues erased every previously correct old-room
probe across all four tested global motor-inhibition variants. Restoring
the earlier weights of contacts shared between rooms recovered all 288
old-room choices in the leaky pairs and removed all correct new-room choices.
More distinct public inputs improved retention substantially. Even with those
inputs, interleaved learning frequently failed to acquire the second mapping.
Slowing the erosion of frequent synapses also impaired adaptation.

**One lattice can retain a partner's pulse and use it to choose an action.**
In [the delayed-signal pilot](experiments/games/delayed_coordination.py), a
fixed recurrent circuit carries a received pulse across blank ticks. Later
sensory activity joins the recalled spike at the same receptors and learned
motor synapses used for immediate responses. After practice in two distinct
rooms, six independent pairs reproduced all 864 matched final-pulse choices
at a delay of 101 simulated ticks. The intact circuit scored 756/864 and the
recurrent-link cut scored 276/864. The experiment uses designed recurrence
and an externally timed read pulse.

Six pairs started from fresh weights and trained with a 12-tick
gap. They scored 408/432 at 101 ticks on unseen clutter. The same frozen
probe scored 132/432 with recurrent links cut. In two matched control runs,
training with the rings cut yielded 36/72 and 24/72 even when intact rings
were available during testing. Correct choices reinforced synapses driven
by the recalled activity. The simulator supplied the rewards and the sleep
schedule. With distinct public cues, blocked training through this circuit
in a second room yielded 384/432 in the original room and 408/432 in the
second. With largely shared cues, both tested pairs lost the original mapping.

In two matched distinct-room runs, the consolidated synapses alone supported
276/288 delayed choices after training in both rooms. The labile components
alone supported 168/288. Training without scheduled sleep yielded 96/288.
This places learned long-term efficacy, recurrent working activity and motor
selection on the same graph in the delayed-signal experiment.

The next retention test is to gradually reduce the difference between the
rooms while holding the action mapping, practice budget and probe panels
fixed. A useful candidate should preserve the original mapping, learn the
second mapping and still revise an obsolete mapping within a single room.
These three outcomes give the same-lattice memory work a clear standard
for broader integration.

## Learned temporal context

The [temporal-context experiment](experiments/games/temporal_context.py) asks
whether recent event order can influence action when the immediate query is
identical. Two sequences receive conflicting reward mappings. A 48-cell
recurrent population is added to the existing `CooperativeBrain` lattice;
local coactivity strengthens recurrent synapses, while the existing reward
rule learns motor contacts. No room labels, external episode store, or
context-specific policy is supplied. Fixed cell count and random projections,
sensory-phase motor gating, episode reset, and environment reward/timing remain
experimental scaffolding.

Clutter probes use new combinations drawn from the same 16-mark sensory pool
seen in training. This checks whether the sequence representation tolerates
familiar distractor features, not unseen-symbol generalisation.

Under the historical potentiation-only rule, across four development seeds
after 12,000 blocked trials, the brain retained
both clean mappings on **168/192** frozen probes, with one seed forgetting the
first mapping. It scored **96/192** when recurrent state was reset before the
query or temporal projections were cut. Reversing event order and correspondingly
swapping the reward mapping yielded **168/192**; the genuinely indistinguishable
control matched three-action chance at **64/192**. Two clutter marks reduced
performance to **120/192**. Timing variation alone, or combined with clutter,
gave **96/192**, the context-blind baseline of always choosing one of the two
rewarded actions (uniform guessing among all three would score 1/3). The 10%
misleading-reward condition scored **192/192** on these seeds. Initial
potentiation-only follow-ups revised one sequence's mapping and revisited an
initially punished sequence after an absence while retaining the other
sequence; the later plasticity audit below found a retention regression on one
of four seeds under the conservative balanced update.

Sleep consolidation is performed by the brain's existing `sleep()` method,
which stabilizes locally strengthened recurrent synapses. Sleep and no-sleep
conditions tied at **168/192**, so this experiment has not shown that sleep
improves temporal-context learning. It also does not yet compress or abstract
sequences. Timing invariance is the clearest unresolved mechanism.

The audit found that the temporal runner's recurrent update had only
potentiation: its `lattice.tick()` call leaves the existing `ReplayNode`
depression inactive, while reward updates motor contacts and sleep consolidates
dirty synapses upward. A conservative local pre-active/post-silent depression
and slow stable-trace weakening are now active by default in this experiment
(`0.00005` and `0.000025`). Across the same four seeds, clean-context accuracy
held at **168/192**, while recurrent contacts at the labile cap fell from
**662/960** to **326/960**. Familiar clutter remained **120/192**, matching the
potentiation-only control, and 10% misleading outcomes scored **192/192**.
Stronger depression and an added local outgoing-weight budget reduced
saturation further but fell to **96/192** on clutter probes. They remain
experimental options. The conservative update also revised the changed
sequence mapping on **192/192** short probes, but after revisiting a once-bad
context it retained the other preferred context on only **72/96** probes.
The correction reduces saturation; it does not resolve temporal generalisation
or interference. The immediate next mechanism to test is a local eligibility
trace that can bridge more than one tick before treating a quiet target as
negative evidence.

## Homeostatic sleep-time topology experiment

The `sleep-homeostatic-topology` branch tests local structural plasticity on
the same lattice. Its base coordinates are a flat 2D grid, with an optional
3D embedding. During sleep, nearby cells receive weak plastic contacts. A
neuron's prediction-error trace and reversals in its own labile synapse updates
provide a local complexity signal. Sleep projects a nearby group into 4D after
that signal crosses an upper threshold; continued conflict can add a 5D layer.
Projection afferents receive seeded weight variation and parent/child cells
receive fixed lateral inhibitory contacts. A central winner-take-all variant
was tested and removed after it damaged sign-memory retention. Copied output
efficacy starts at the source strength. After repeated low-conflict, low-error
experience, sleep merges their learned efficacy back into lower-dimensional
cells and removes the extra units. Unused evidence does not decay just because
time passes.

The flat update rules are: `error_trace = 0.8 * error_trace + 0.2 *
min(1, abs(prediction_error))`; on an update-sign reversal,
`conflict = min(1, 0.8 * conflict + 0.35)`, otherwise `conflict *= 0.9`.
Expansion begins at `0.40`; contraction requires three sleep cycles below
`0.12`. Grid links default to `0.0` because current coordinates follow cell
creation order rather than a meaningful sensory layout; an explicit nonzero
weight can enable them for ablation. Projection links start at `0.025`, copied
afferents vary by up to 25%, and copied outgoing efficacy defaults to 100% of
its source. These constants are uncalibrated experimental settings.

This remains an explicitly **opt-in comparison**, enabled with
`homeostatic_topology=True` or `--homeostatic-topology`. Hysteresis thresholds,
the 9-cell local-region limit and a 128-cell growth ceiling are fixed
experimental controls. The implementation uses only Python's standard
library, tuple coordinates, trace averages and threshold comparisons. It does
not receive room identities, infer task rules, select useful features or keep
per-room policies. Coordinate assignment, conflict thresholds and the sleep
schedule are architectural scaffolding, so any improvement would belong to
this hybrid design rather than an unscaffolded discovery of spatial topology.

The comparison is based on `main` at `4d71e5e`, with identical seeds and frozen
probes. Controls include temporal-order reversal, recurrent-state reset,
recurrent-path cuts, ambiguous histories and the existing sign-memory
retention probes. Results and capacity limits are recorded alongside the
benchmark commands below; a higher score is not assumed in advance.

Across four temporal-context seeds, clean return improved from **168/192** on
`main` to **192/192** with topology. Reset-state and recurrent-path-cut
controls both remained **96/192**, and the identical-history negative control
remained **64/192**. The topology run also scored **192/192** when the mapping
was reversed along with event order, versus **168/192** on `main`. This is a
small clean-context gain while the ablations still show that recurrent state
matters; it does not show improved handling of room changes.

The four-seed shared-room retention probe was worse. After the original
12,000-trial acquisition, frozen original-room accuracy fell from **288/288**
on `main` to **216/288** with topology. After 12,000 trials on the second
room, accuracy on that new mapping was **252/288**, below the `main` result of
**276/288**. Both systems scored **0/288** on the old mapping after the full
second-room branch. At the 3,000-trial checkpoint, new-room scores tied at
**216/288** overall. This is a concrete acquisition/retention regression, not
evidence of better room separation.

All room-task agents reached 5D with eight local regions, roughly 92–96 extra
cells per agent, and zero contractions. They repeatedly hit the region cap at
sleep. The temporal agents also reached 5D and eight regions; only one region
contracted in two of four seeds. The topology therefore grew under conflict
but rarely recognized the task as habituated. In the three-seed sign-memory
retention probe, old and new associations remained **24/24** as in the control,
while the topology treatment increased live links and pruning substantially
(for example, timer condition: 252 live links and 1,795 prune events versus
72 and 96 on `main`). These counters show structural churn without a measured
retention gain there.

The original four-seed room run fell from **288/288** on `main` to
**216/288** with grid weight `0.005`. Seed-17 ablations isolated grid wiring:
no grid/no projections scored **72/72**, no grid with projections scored
**72/72**, and grid-only scored **60/72**; the grid created 6,048 links per
agent between cells placed by creation order. Those coordinates did not
encode meaningful sensory locality, so grid weight now defaults to zero.

With grid wiring disabled but the original cloned routes intact, acquisition
scored **264/288** across four seeds. Disabling projection growth restored the
two failing seeds (47 and 59) to **72/72**, showing that projection growth
itself also interfered with acquisition. Seeded afferent variation and local
inhibition without central winner-take-all scored **252/288** in the final
four-seed run (17: 60, 29: 48, 47: 72, 59: 72). That remains below the
**288/288** main baseline. The no-growth ablation is available through
`--topology-no-projection-growth`.

A central winner-take-all variant reached **276/288** on the room task, but
sign-memory timer, saturation and combined-sleep results collapsed. Removing
winner-take-all restored those sign probes to **24/24** old and new examples
for each tested sleep condition. The room gain therefore came with unacceptable
interference and was not retained.

Contraction also had two independent implementation hazards: averaging
opposing plastic weights could cancel both associations, and removing regions
while iterating could skip subsequent regions. Contraction now preserves the
stronger same-sign efficacy, refuses to collapse opposing plastic weights, and
processes each region safely. These code fixes do not rescue the overall
topology experiment.

The decision is to keep this as an isolated, failure-bearing branch and not
adopt it as the brain's core topology. The measured room and memory results do
not justify the added compute and complexity. See
[`HOMEOSTATIC_TOPOLOGY_POSTMORTEM.md`](HOMEOSTATIC_TOPOLOGY_POSTMORTEM.md) for
the full report and limitations.

## How to interpret the evidence

The preceding implementation pass contained **over 1.1 million training
trials/practice attempts**, excluding frozen probes, sleep interruptions,
software tests and a separate curiosity control. That is not 1.1 million
independent brains. The work included failed mechanisms and regressions,
documented alongside successful results.

The reward-sensitive follow-up added **726,600** training trials/practice
attempts across 42 pair-condition runs, bringing the documented total to
**1,841,700**. Many runs deliberately reuse the same initialization seeds across
conditions to make comparisons fair; these totals must not be treated as that
many independent observations or unique agents.

The software regression suite passes **176 tests**. Passing software tests
means the simulator and specified learning updates behave as intended; it
does not mean every cognitive benchmark passes.

The evidence uses independent seeds, held-out clutter, frozen evaluation,
disconnected training, directional mutes and signal substitution. These are
useful controls, but sample sizes of independent pairs remain small. Fresh-seed
replication means new brains learned under independently generated rules; it is
not zero-shot transfer of one trained brain to an unseen rule.

"Bad habits", "avoidance", "communication breakdown" and "forgetting" are useful
descriptions of measured behavior. They do not imply emotions or subjective
experience.

**Bottom line:** this prototype has demonstrated limited learned cooperation
and bidirectional signaling. It has not demonstrated general intelligence,
reliable raw comparison or indefinitely stable communication. Understanding
those boundaries is part of the scientific result, not something to hide.

## Try it and read more

From the repository root:

```bash
python3 -m experiments.games playground --basic-training \
  --plasticity aversive --exploration homeostatic \
  --spotlight --depletion-turns 24 --rounds 12000 --seeds 17 29 47 59

python3 -m experiments.games.coordination_retention --exploration leaky-homeostatic
python3 -m experiments.games.delayed_coordination --annex-trials 12000

python3 -m unittest discover -s tests
```

The detailed protocols, seed-by-seed outcomes, negative results and architectural
caveats are in [GAMES.md](GAMES.md). The core implementation is
[CooperativeBrain](brain/cooperative.py), with the
[playground environment](experiments/games/playground.py) and
[frozen reporting controls](experiments/games/playground_report.py).
