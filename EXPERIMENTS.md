# Experiments for learning associations in the lattice

## Goal

Give the lattice examples such as a picture paired with the word `horse`. After repeated presentations, show it the picture alone and check whether it can produce `horse` from the activity that reaches its output nodes. Start with recall of a familiar picture, then test unfamiliar pictures of horses, and finally measure what happens to that association as the lattice learns other words.

An unused connection should gradually lose influence while remaining available for relearning. Measure three outcomes independently: how quickly the lattice learns new associations, how long it recalls old ones, and how quickly it recovers an old association after a refresher.

## Experimental associative recurrence

`SpikingBrain(..., associative=True)` is an opt-in, continuously active
association experiment. It is not the old self-recurrence mode and cannot be
combined with `recurrent_context=True`. Existing defaults remain unchanged.

### Neural mechanisms and environment boundary

- The brain allocates receptors only when it encounters raw features during
  learning. This mode encodes single features, not externally calculated
  feature-pair conjunctions. The experiment does not allocate a vocabulary,
  call `_add_receptor()` or select neural representations.
- Each new non-bias relay forms initially zero-weight recurrent candidates
  with up to eight randomly sampled existing relays, in both directions.
  The wiring generator is independent of action exploration and does not
  inspect feature meanings, rewards, game rules or desired answers. Incoming
  degree is not capped; the small probe graphs are relatively dense.
- Local coactivity and recent presynaptic firing strengthen these contacts;
  non-coactive firing weakens their labile components. Ordinary observation
  learning does not update the relay-to-motor contacts. Those still learn from
  the brain's own actions and scalar feedback.
- One inhibitory cell per eight allocated associative relays receives fixed
  excitatory input and learns negative output efficacy from its local
  targets' spike averages. This is a simplified homeostatic inhibitory rule,
  not a full implementation of biological inhibitory STDP. Allocation-order
  inhibitory groups are supplied architecture, not emergent specialization.
- Each relay scales its recurrent outgoing efficacy to a bounded total.
  Scaling can change both labile and stable components: stable memory is not
  exempt from homeostatic forgetting.
- Every 64 learning ticks, the brain internally regulates intrinsic thresholds
  from local driven activity and consolidates changed recurrent contacts.
  This process does not reset spikes, membrane activity or context, and is
  independent of environmental episode boundaries. It is not trajectory
  replay or a demonstrated neural sleep mechanism.

Normal association training uses only `sense()` and `advance()`. The detour
environment uses observations, `choose()` and scalar outcome feedback.
Neither ordinary path calls `start_episode()`, `ablate_context()`, `sleep()`
or private neural construction methods. In associative mode, `sense()` and
`choose()` preserve transient activity internally. Terminal feedback clears
pending motor reward eligibility but not neuronal activity, lattice firing
traces or contextual activity; continuous credit across outcomes is still a
future architectural question.

Scientific instrumentation is separate: read-only activity/weight reports,
cloned frozen evaluation and an explicitly labelled recurrent anatomical
lesion. `ablate_associations()` removes all recurrent associative candidates
and contacts on an evaluation clone, not on the learner during training.
Natural-state probes preserve the copied transient state. Context-cleared
probes call `ablate_context()` only on their evaluation clone. No probe feeds
its result back into the trained brain.

### Continuous-state protocol

```sh
python3 -m experiments.associative_memory --seeds 17 29 47 --repeats 16 --gap-ticks 3 --game-trials 256
python3 -m experiments.associative_memory --seeds 17 29 47 --repeats 16 --gap-ticks 12
python3 -m experiments.associative_memory --seeds 17 29 47 --repeats 16 --gap-ticks 32
```

The environment presents A, B, C and unrelated D once each as three raw
features, through ordinary sensory experience. All conditions then clone this
familiarized state; it is not an untrained baseline. E and F remain unseen.
The paired schedule presents AB, BC and two blank slots; the non-simultaneous
schedule presents A, B, B and C. AB-only presents AB and three blank slots.
At 16 repeats each condition has 64 slots, with two sensory ticks plus the
configured gap per slot: 320, 896 or 2,176 training ticks. Familiarization uses
20, 56 or 136 ticks respectively. Paired and non-simultaneous conditions
match each raw feature's exposure count and elapsed time, not total firing.
Blank observations activate only the existing bias channel.

Unpaired means non-simultaneous, not independent or incapable of learning.
Sequential events can legitimately associate through continuing activity.
Increasing the gap is environmental timing, not enforced forgetting.

Frozen evaluation presents two of a pattern's three features and observes six
further ticks. It reports each target feature's actual firing, missing sensory
channels and off-cue activity rather than turning absent inputs into successful
silence. Both natural-state and context-cleared panels are reported. The
interference phase introduces E+F through new sensory experience; it does not
preallocate their representations.

### Verified results and negative findings

> These results used the original association rule, which is reproducible with
> `predictive_associations=False`. The current evidence-gated rule fixes the
> compositional failure below; see
> [the report-task investigation](#16-action-report-pattern-completion-and-evidence-gated-association).

On Python 3.14.7, seeds 17, 29 and 47 gave the following identical
feature-count results in both natural-state and context-cleared panels.
Entries are B / C / D features firing under the partial A cue, each out of
three:

| Gap | Familiarized | Non-simultaneous | AB-only | Paired AB/BC | Recurrent lesion |
| --- | --- | --- | --- | --- | --- |
| 3 | 0 / 0 / 0 | 0 / 3 / 0 | 3 / 0 / 0 | 3 / 1 / 0 | 0 / 0 / 0 |
| 12 | 0 / 0 / 0 | 0 / 3 / 0 | 3 / 0 / 0 | 3 / 1 / 0 | 0 / 0 / 0 |
| 32 | 0 / 0 / 0 | 0 / 0 / 0 | 3 / 0 / 0 | 0 / 3 / 0 | 0 / 0 / 0 |

This establishes a limited learned AB association dependent on recurrent
contacts. It does **not** establish robust compositional recall: adding BC
changes which features A reactivates, and the long-gap paired condition loses
B activation. The short-gap non-simultaneous condition also associates A
with C. The gap sweep therefore matters; a three-tick control is not a null.
No A/B/C features fired under the unrelated D cue in these final runs.

After 64 further E+F slots, the reported A-to-B/C counts were retained at
each gap, without D/E/F activation under A. The brain grew from four initial
nodes to 30 after A-D familiarization, then to 43 after E/F experience.
All conditions had zero pair channels. This small interference probe is
not evidence against catastrophic forgetting in large shared lifetimes.

An earlier development run capped each inhibitory contact at magnitude 0.65
while recurrent outgoing drive could total 3.0. Natural-state probes then
reported A/B/C activity even under unrelated D, while context clearing removed
much of the apparent recall. Expanding the inhibitory range to 4.0 permitted
local regulation to suppress that contamination in matched reruns. This
negative result motivated a neural regulation correction, not an external
reset or adjusted scoring criterion. There is not yet a no-inhibition or
threshold-regulation-off factorial comparison.

The optional current detour comparison trained 256 episodes and evaluated
256 held-out signal cases per mode and seed. Both the baseline and associative
mode scored 0/256 before and after on all three seeds. Baseline brains ended
at 136 nodes; associative brains ended at 40, 38 and 40. The encoder and
activity policies differ, so these are not isolated neuron-count or recurrent
connectivity comparisons. No navigation, selective working memory,
observation-to-action transfer, world model or planning capability is claimed.
Next experiments should investigate assembly competition and cue-dependent
reactivation, longer retention/reversal, and learned action-conditioned
prediction without external memory gates or route search.

## Experimental developing neural systems

`SpikingBrain(..., systems=("short-term", "reward", "replay", "prediction"))`
composes the remaining proposed neural mechanisms on the associative lattice.
An empty tuple preserves the existing default; unknown or repeated names are
rejected. Nonempty systems enable singleton sensory encoding and continuous
associative activity. They cannot be combined with the separate legacy
`recurrent_context=True` experiment or sensory retirement.

### Mechanisms, not supplied cognitive solutions

- **Short-term transmission:** each enrolled recurrent, fast-readout and
  cortical/fast mirror contact has local facilitation and vesicle resources.
  Facilitation time constants are sampled from 8/32/128 ticks and recovery
  constants from 12/48/192, with baseline utilization 0.2. One presynaptic
  release is consumed per contact per tick; repeated readout does not deplete
  it twice. The heterogeneous assignment is task-neutral. These transient
  dynamics continue in frozen inference; they are not persistent learned
  weights or an externally selected memory.
- **Reward and broader credit:** positive/negative reward-predicting cells
  learn from experience. Their actual spikes supply the predicted valence;
  reward-teacher spikes are excluded. Scalar outcome minus neural prediction
  modulates eligible plastic contacts, including recurrent and fast contacts,
  not just the selected motor readout. Eligibility decays by 0.99 per neural
  tick in this composition, with approximately a 100-tick time constant.
  Critic-source traces use a separate 0.9 decay, approximately ten ticks:
  lengthening delayed actor credit must not equally smear reward-predictor
  credit across unrelated preceding cues.
  Through `SpikingBrain`, actor tags are set within a short spike-timing
  pairing window (0.5 per tick) and are consumed in proportion to `|reward|`
  when an outcome converts them into plasticity (tag capture). A negative
  error on a reactivated contact also revises its consolidated component
  (reconsolidation). The earlier rule, in which the 0.99 clock was also the
  pairing window, tags were never consumed and consolidated contacts were
  nearly immune to punishment, tagged nearly every recent relay. See
  [the credit-assignment investigation](#simple-acquisition-credit-assignment-investigation).
  Episode labels never clear credit; the `terminal` flag has no effect on
  tags. This replaces the old per-decision
  reward rule when enabled; the two are not applied together. It is **not
  bootstrapped temporal-difference learning**.
- **Fast/slow pathways:** each experienced raw sensory relay grows a fast
  cell coupled to its slower relay. Task-neutral, initially zero recurrent
  candidates between fast cells learn directional associations from local
  pre/post firing. Fast temporal updates use 0.05 potentiation and 0.008
  noncoincident depression; the slow associative rate is 0.01 when either
  fast-population option is enabled, versus the prior prototype's 0.08.
  Local inhibition and bounded outgoing recurrent efficacy remain in place.
  Fast sequence contacts are not promoted to stable components on the same
  clock as slower cortex. This is a simplified complementary-timescale
  hypothesis, not a biological hippocampus/cortex model.
- **Internal replay:** after at least 16 quiet input ticks, the circuit can
  initiate six ticks of weak spontaneous excitation, with opportunities
  separated by 128 ticks. Bias comes from each cell's own slowly decaying
  firing activity, plus seeded noise; there is no stored episode list, reward
  ranking or trajectory sampler. Existing connectivity influences ensuing
  activity. Slow plasticity and the existing 64-learning-tick consolidation
  clock can learn during that activity. Actual motors are inhibited during
  replay. New sensory input interrupts the excitation, not neural state.
  Frozen inference cannot initiate new learning replay. Spontaneous
  coactivation can also invent associations: a replay counter is not proof
  of faithful sequence replay or improved memory.
- **Action-conditioned temporal learning:** physical motor spikes drive
  efference-copy cells, with initially zero temporal candidates to fast
  sensory cells. Witnessed-action tokens have no privileged motor connection.
  The circuit can learn action/outcome coactivity; it does not search routes,
  evaluate hypothetical actions or construct symbolic transition tables.
  Each new fast cell samples at most eight existing peers. This does not
  guarantee a direct contact for a particular action/outcome; no additional
  activity-driven structural rewiring is implemented.

Consolidation and regulation occur internally without an episode reset.
Reward-modified associative contacts are consolidated once by their existing
clock, not a second time by the readout/critic consolidation path.
Developing modes share the same readout-consolidation clock even when neural
reward is omitted and the legacy credit rule is used.
The implementation still supplies numerical neural learning and wiring rules,
fixed population organization, motor access gating and the existing generic
motor exploration/competition. These are not emergent learned regulation or
reasoning. Bigger networks and extra mechanisms alone are not evidence of a
viable world view.

### Scientific boundary and validation

Ordinary interactions are raw `sense()`/`choose()` or `motor_step()`, scalar
observed feedback and elapsed `advance()` time. Growth remains internal.
There is no external vocabulary allocation, representation write, context
clear, forced consolidation or supplied answer sequence. Deliberate
`ablate_context()`, `ablate_associations()` and `ablate_sequences()` are
scientific controls, not normal environment actions.

The explicit context lesion now also clears fast firing traces, replay
excitability, short-term resource/facilitation state, neural reward eligibility
and queued reward-teacher activity. Learned weights remain unchanged. This
matters: clearing only the original lattice would leave hidden physiological
memory in new components. Natural-state evaluation preserves these states.
Deleting contacts also removes their associated physiological/credit records.

Focused tests verify continuous thought across sensory/action calls and
terminal feedback, real motor efference versus witnessed tokens, directional
temporal plasticity, internal replay, cortical consolidation, complete
scientific context lesions, single consolidation of rewarded associations,
experience-driven growth and frozen persistent-weight safety. Frozen
physiology is allowed to evolve. These are software/mechanism tests, not
cognitive benchmark assertions.

An alternating-valence conditioning probe exposed that clock coupling.
With the original shared 0.99 clock, both positive and negative critic cells
learned both cues and their predicted valences cancelled to zero. At reward
arrival eight ticks after the cue, the preceding cue's source trace still
measured 0.605 against the current cue's 0.923. Separating the critic clock
from actor eligibility corrected this specific interference without an
episode reset. In 128 alternating cue exposures with eight-tick outcome
delay and 32 quiet ticks, seeds 17/29/47 subsequently produced positive-cue
signed peaks about +1 and negative-cue peaks -1; after eight probe ticks they
were approximately +0.210/-0.210. Pre-exposed, reward-untrained clones
predicted zero. Critic threshold is 0.1 with no membrane carry-over or
refractory ticks, so one learned input can evoke a spike.

This establishes small cue-specific neural valence conditioning, not
calibrated long-horizon value prediction, TD learning or improved actions.
The signed response decays, and long-delayed critic learning still needs
investigation. The independent actor eligibility clock remains unchanged.

### Environment-only curriculum

```sh
python3 -m experiments.learner_curriculum --seeds 17 29 47 --trials 128 --rest-ticks 256 --conditions baseline full no-short-term no-reward no-replay no-prediction
python3 -m experiments.learner_curriculum --seeds 17 29 47 --trials 512 --rest-ticks 256 --conditions baseline full
```

One persistent, growing learner progresses through:

1. Two light symbols and two available report actions, with nuisance input.
2. Four-light mask reporting with 16 available actions.
3. The same mask report after a brief cue and environmental delay.
4. Actions changing an observed tone through hidden environmental transitions.
5. Foraging with observed energy/sickness outcomes and changing circumstances.
6. Delayed detours with raw signals.
7. Dungeon actions, initially easier starting situations, then original
   full-task frozen evaluation.
8. Reversal of the mask-report outcome rule.

The first stage is intentionally simpler; the 16-action task is not quietly
replaced by binary scoring. Training masks remain 0/5/10/15, and masks
1/2/4/8/7/11 are held out. Delay 8, foraging sites 16-19 and dungeon probe
clutter are excluded from training. Available action menus are environmental
affordances, not allocated sensory representations. Rewards grade actual
outcomes; they do not tell the learner which action to choose.

After each stage the environment advances 256 quiet learning ticks, without
calling sleep, resetting activity or selecting what to replay. All conditions
receive the same quiet schedule. Frozen reports before and after rest and
retention of every preceding stage are taken on independent natural-state
clones, never fed back into training. Eight stages give 2,048 explicit quiet
ticks, reported separately from active training. Trial budgets are matched,
but successful/silent actions and early dungeon endings can change actual
action counts and elapsed active time.

The full condition uses all four systems. Omission conditions remove one
mechanism, not a task-specific controller. `no-replay` retains the fast
population and its slow cortical rate, but does not initiate replay.
`no-prediction` removes actual-motor efference copies while retaining the
fast sequence population required for replay. Different physical
architectures, neural growth histories and chosen actions mean these are
mechanism comparisons, not perfectly matched anatomical lesions.

Independent random-action controls act only in their environments; they never
write to a learner or credit externally selected actions. Tone prediction is
scored by read-only raw-neuron firing before the observed next tone is supplied:
pre-action versus a six-tick post-action window, expected target, off-target
activity, missing channels and exact selective coverage. Both sensory-relay
and fast-cell populations are reported. No external classifier, argmax,
transition lookup or policy uses this measurement. An explicit sequence
lesion is applied only to frozen clones; intact and lesioned brains can choose
different actions, so their subsequent tone trajectories are not matched.
Silent choices reduce the number of actual transitions.

The curriculum reuses environment definitions, not older shared-game training
orchestration. Some historical runners still use privileged resets or forced
sleep; they are not used here and have not all been migrated by this work.
Their behavior and results must not be presented as this private, continuous
learner's capabilities.

Limitations matter:

- The two-action panels have only eight cases each. Apparent gains are
  preliminary, not evidence of a general learning-to-learn capability.
- Unknown nuisance/clutter channels do not grow during frozen evaluation;
  they can be absent from the neural input. Success with these probes is not
  evidence that the brain learned to attend away from represented novel noise.
- Untrained mask/action combinations test more than perceptual generalization.
  They do not establish that unseen output mappings are identifiable from
  sparse scalar rewards, or that a supplied action label is understood.
- Reversed and original mask rules require incompatible actions for identical
  cues. Paired old/new/silent counts are reported; both rules cannot be
  simultaneously satisfied in an unlabelled frozen interaction.
- The curriculum's main panels preserve natural state. Full context lesions
  are separately validated, and the earlier association protocol reports both
  states; there is not a full context-state factorial curriculum here.

### Final curriculum findings

> These results used the earlier reward credit rule, which is now reproducible
> as `full-legacy-credit`. Current `full` results with paired, captured credit
> are in
> [the credit-assignment investigation](#simple-acquisition-credit-assignment-investigation).

Python 3.14.7 completed all 18 seed/condition runs at 128 trials per stage,
then baseline/full runs for the same three seeds at 512. Both budgets include
2,048 explicit quiet ticks. Stage retention panels, trial budgets and
active-plus-rest tick accounting were checked in the generated outputs.
The final software regression suite passed **305 tests**; cognitive failures
below are not converted into software-test failures.

The following are held-out-nuisance two-action scores immediately after its
training/rest phase and again after the entire lifetime, each out of eight.
Constructor-state scores were 4/8 for both architectures on every seed.

| Trials/stage | Seed | Baseline post | Full post | Baseline final | Full final |
| --- | --- | --- | --- | --- | --- |
| 128 | 17 | 8 | 6 | 4 | 7 |
| 128 | 29 | 8 | 0 | 4 | 0 |
| 128 | 47 | 8 | 8 | 4 | 8 |
| 512 | 17 | 8 | 6 | 4 | 6 |
| 512 | 29 | 8 | 1 | 4 | 0 |
| 512 | 47 | 8 | 6 | 4 | 8 |

The random controls gave 4/8, 5/8 and 3/8 for seeds 17/29/47. These small
panels show simple baseline acquisition and subsequent functional retention
loss, but not whether that loss erased weights or arose from natural-state
interference. The full stack is inconsistent, and more training did not
reliably fix it. It must not be presented as uniformly stronger than the
previous learner. At 128 trials, omitting neural reward gave post scores
6/8, 8/8, 8/8 and final scores 8/8 on all three seeds; critic/actor credit,
representation interference and their interactions need further isolation.
All developing conditions retain the common readout-consolidation clock.

Further negative findings:

- Full 16-action trained-mask scores were 0/4, 1/4, 1/4 at 128 trials and
  0/4 on all seeds at 512. There was no reliable unfamiliar-mask
  generalization or successful reversal of a well-learned mask rule.
- Some delayed-report answers were correct, but a constant report can
  succeed on one mask at every delay. These panels do not establish
  selective, distractor-resistant working memory.
- Full brains recorded **96 internally initiated replay ticks per seed** at
  both budgets; `no-replay` recorded zero. The earlier no-downtime development
  schedule had made full/no-replay indistinguishable because replay was never
  initiated. Quiet environmental time corrected that control, not the
  learner's answers. Thousands of replay-time contact updates did not produce
  demonstrated tone prediction or a consistent retention advantage.
- Full fast-cell expected-next-tone firing and exact selective coverage were
  zero in every final run. The target channels were present. Clone-only
  sequence lesions did not uncover a successful predictor. This is a
  negative action-conditioned prediction result, despite implemented
  temporal plasticity and efference copy.
- Full detour wins were 0/12 and dungeon wins 0/30 on every seed at both
  budgets. All 128-trial omission conditions also failed these tasks.
  At 512, baseline seed 47 reached 6/12 detours, while its other seeds stayed
  at zero. A blind route can account for half the balanced goals; this is
  not evidence of cue-dependent navigation or planning.
- Full foraging net utility was -5/-10/-7 at 128 and -11/-15/-17 at 512.
  Near-zero baseline utility can reflect ignoring food rather than learning
  safe consumption. Longer training did not reliably improve adaptation.

At 128 trials baseline brains ended at 213 neurons and full brains at
350/347/347; full 512-trial brains ended at 347 each. Growth is real, but
these numbers do not establish useful representation capacity.
There is no demonstrated learned world model, general reasoning, planning
or positive cross-environment transfer. The small signed-valence
conditioning result and earlier AB recall remain narrower positive evidence.

Next experiments should isolate assembly competition/pattern separation,
sensory dwell time and population coding, experience-driven structural
contacts, actor-credit timescales and genuinely neural temporal value
bootstrapping. Use matched activity/constant-policy controls before
interpreting delayed or detour scores. None requires an external task solver,
important-memory selector or route-search controller.

### Simple acquisition: credit-assignment investigation

```sh
python3 -m experiments.simple_learning --seeds 17 29 47 59 61 67 --intervals 4 32 --conditions associative reward reward-legacy-credit reward-pairing-only reward-capture-only full full-legacy-credit full-pairing-only full-capture-only
python3 -m experiments.learner_curriculum --seeds 17 29 47 --trials 128 --rest-ticks 256 --conditions baseline full full-legacy-credit no-short-term no-reward no-replay no-prediction
python3 -m experiments.learner_curriculum --seeds 17 29 47 --trials 512 --rest-ticks 256 --conditions baseline full full-legacy-credit
```

**Question.** Why did the full stack fail simple two-action acquisition
and retention, when the associative baseline learned it? Three
explanations were tested: overlapping sensory assemblies, misassigned actor
credit, and absent or ineffective contacts and timing.

**Protocol.** `experiments.simple_learning` uses one learner with two
actions. Two lamps each appear with four backgrounds; six combinations are
practised 24 times each, in one shuffled schedule of 144 trials. Two
combinations are held out. In each, the lamp conflicts with a background
that was perfectly predictive during practice. A second phase uses new lamps
with the reversed mapping and the same backgrounds. Phase-0 retention is then
measured.

The environment supplies only observations, a menu, a ±1 outcome and elapsed
time. Two timing variables are swept: an outcome delay of 0 or 4 ticks, and a
choice-to-choice interval of 4 or 32 ticks. Frozen clones are evaluated in
natural, context-cleared and recurrence-lesioned states. Six seeds were used
(17/29/47/59/61/67). Read-only instrumentation records spikes, effective
transmission and the actor tags present at each outcome.

**Verified cause 1: the pairing window was the tag lifetime.** The
reward system tagged a contact whenever its target spiked after *any* earlier
presynaptic spike, weighted by `0.99^gap`. That is the same clock as the
tag's roughly 100-tick lifetime.

At each outcome, every recently active relay was tagged to the chosen motor
at the 1.0 cap: both lamps and all backgrounds. All of these received an
identical weight change. The unchosen motor's leftover tags received a
same-signed change. The credit therefore carried no discriminative
information.

Isolated control: only the environment's interval was changed, with the
neural rule unchanged. The reward-only learner went from chance (25–26/48 on
seeds 17/29/47) at 4 ticks to 48/48 at 512 ticks.

**Verified cause 2: residual tags from earlier decisions.** A shortened
pairing window still leaves the previous decision's tag at about 0.93
seven ticks later. Each outcome was therefore applied to roughly the previous
14 decisions.

A diagnostic-only intervention, monkeypatched in scratch runs and never part
of the learner, cleared tags after each outcome. With the short pairing
window, it restored 48/48 acquisition, relearning and retention on every seed
and regime for the reward-only learner.

**Excluded or rejected.**

- *Overlapping assemblies.* The other lamp's relay was active on 0–4% of
  decision ticks in every system combination. Context-cleared panels equalled
  natural ones.
- *Absent contacts or depression.* Relay-to-motor contacts are all-to-all,
  and reward-only has no depression.
- *Fast-cell motor credit.* Excluding fast cells from actor credit made no
  difference.
- *Reward modulation of recurrent contacts.* Restricting modulation to motor
  and critic targets produced small, mixed changes.
- *Critic readout timing.* An earlier hypothesis blamed the reward-predictor
  readout decaying before a delayed outcome. Holding the readout undecayed
  did not help (mean retention 26.7 → 26.7). Clearing residual tags did
  (26.7 → 48). That hypothesis is rejected.

**Mechanisms.** Two local, task-neutral changes were each chosen a priori
and tested separately and together:

- *Spike-timing pairing window* (`reward_pairing_decay=0.5`). A
  postsynaptic spike tags a contact by `0.5^gap` presynaptic recency, about
  one transmission tick. The tag still decays at 0.99 per tick while awaiting
  an outcome. This is the standard three-factor separation of a coincidence
  window from an eligibility trace.
- *Synaptic tag capture* (`reward_tag_capture=1.0`). When an outcome's
  neuromodulatory signal converts a tag into plasticity, that tag is consumed
  in proportion to `|reward|`. A zero outcome consumes nothing, and a
  0.5-magnitude outcome consumes half. Capture is keyed to outcome signals,
  not episode boundaries or the `terminal` flag, and it never resets
  activity. Without an outcome, a tag keeps its full lifetime.

A two-decision probe measured the earlier cue's tag on a later, different
action. Pairing reduced it from 0.97/0.86/0.60 to 0.125/0/0 at gaps of
0/12/48 ticks. The earlier decision's own tag remained (1.0/0.86/0.60) until
capture consumed it at its outcome. A 0.8 pairing sensitivity run failed at
4-tick intervals.

Mean frozen phase-0 practised-case scores, out of 48, over six seeds
(acquired / relearned after reversal / retained after interference):

| Credit rule | 4 / 0 | 4 / 4 | 32 / 0 | 32 / 4 |
| --- | --- | --- | --- | --- |
| reward, legacy | 28.0 / 21.8 / 36.3 | 37.5 / 27.0 / 34.2 | 40.2 / 28.2 / 36.5 | 34.5 / 34.3 / 26.0 |
| reward, pairing only | 48.0 / 45.3 / 46.7 | 37.0 / 31.3 / **26.7** | 48 / 48 / 48 | 48.0 / 48.0 / 46.7 |
| reward, capture only | 31.7 / 27.0 / 25.7 | 45.0 / 31.5 / 38.0 | 43.5 / 31.2 / 36.8 | 46.2 / 36.8 / 31.5 |
| **reward, pairing + capture** | **48 / 48 / 48** | **48 / 48 / 48** | **48 / 48 / 48** | **48 / 48 / 48** |
| full, legacy | 36.7 / 22.7 / 37.8 | 38.7 / 24.7 / 35.8 | 40.3 / 27.0 / 36.5 | 35.3 / 26.5 / 34.5 |
| full, pairing only | 42.5 / 31.7 / 43.5 | 44.8 / 33.5 / 45.3 | 47.3 / 43.2 / 45.5 | 46.8 / 44.5 / 44.3 |
| full, capture only | 45.2 / 35.7 / 41.5 | 42.8 / 34.8 / 39.3 | 45.3 / 32.8 / 43.3 | 44.8 / 36.3 / 40.5 |
| **full, pairing + capture** | 47.7 / 45.7 / 47.3 | 47.7 / 47.3 / 47.5 | 46.7 / 45.8 / 45.5 | 46.7 / 45.5 / 45.0 |
| associative (no neural reward) | 48 / 48 / 48 | 48 / 48 / 48 | 48 / 48 / 48 | 48 / 48 / 48 |

Each column is interval / outcome delay, in ticks. Reward with pairing and
capture scored 48/48 on every seed in every cell. Neither component suffices
alone.

Pairing alone was a real regression at 4/4: retention fell below legacy,
and lamp-versus-background held-out probes fell to 0–4/16. Capture resolved
both. Those probes now scored 16/16 on all seeds at 4/0, and 8–16/16
elsewhere; the associative baseline scored 9–16/16. They remain ambiguous,
because a background was also perfectly predictive during practice.

Constant left or right policies score 24/48. Context-cleared clones were
equal to natural-state clones, or within a few trials.

**Adopted as the default.** Legacy credit is demonstrably non-selective, and
the combined rule was equal or better in every regime. `SpikingBrain`
therefore now uses `reward_pairing_decay=0.5, reward_tag_capture=1.0`
whenever `"reward"` is enabled, together with the reconsolidation rule below.
Passing `reward_pairing_decay=None, reward_tag_capture=0.0,
reward_reconsolidation=False` restores the earlier rule for historical
comparison; the curriculum's `full-legacy-credit` condition does this. The
standalone `NeuralRewardSystem` class keeps neutral defaults. All earlier
`full` and omission results in this document used the legacy rule. Brains
without `"reward"` are unaffected.

**Remaining full-stack cost (pairing + capture only).** Adding any other
system to reward cost a few trials. For example, at interval 32 the means
were: reward + short-term 47.2 / 44.3 / 42.5; reward + prediction
43.3 / 45.0 / 39.0; full 46.7 / 45.8 / 45.5. Two candidate explanations were
tested:

- *Assembly overlap* was excluded: the other lamp was active on at most 4% of
  decision ticks in every combination.
- *Reward modulation of recurrent contacts* produced small, mixed changes in
  a diagnostic that restricted modulation to motor and critic targets.

The cost was not attributed to a single cause. Reconsolidation, below,
removed most of it at interval 4.

### Foraging reversal and reconsolidation

```sh
python3 -m experiments.learner_curriculum --seeds 17 29 47 --trials 512 --rest-ticks 256 --conditions baseline full full-legacy-credit full-no-reconsolidation
```

**The frozen foraging panel cannot measure discrimination.** The safe species
depends on an unannounced season. The curriculum's frozen panel probes
seasons 0 and 1 with identical cues and no intervening experience. Species 0
is safe in one of those seasons and toxic in the other, species 1 the
reverse, and species 2 is toxic in both. A stationary policy's best net
utility is therefore **0**, which ignoring everything achieves. An earlier
statement in this document, that paired, captured credit "forgoes safe
meals", was a misreading of this panel. The panel is unchanged. Utility
during ordinary training, and a separate seasonal probe, are reported
alongside it.

**Seasonal probe (scratch harness).** One learner forages through six
seasons of 30 or 90 days on two actions, eat or ignore. Rewards are +1 for
eating the safe species, −1 for a toxic one and 0 for ignoring. At the end of
each season a natural-state frozen clone is tested on held-out sites: four
safe-species cues and eight toxic cues. Six seeds were used.

- *First-season acquisition works.* With paired, captured credit the full
  stack ate 24/24 safe and 0/48 toxic cues at both season lengths. Legacy
  credit ate indiscriminately. Reward-only and the associative baseline
  rarely learned the first season.
- *The reversal at the season change fails.* Traces of the eat contacts
  showed two causes.
  - **R2, verified: consolidated contacts were almost immune to
    punishment.** Effective weight is `max(labile, stable)`. Negative
    errors lowered only the labile component. The stable component shrank
    only after three consecutive contradictions, and then by at most 4%.
    After the reversal, species-0 → eat labile fell to 0.00–0.16 while its
    stable component stayed at 0.15–0.24. One seed still ate the now-toxic
    species on 27 of 34 encounters.
  - **R1, verified: the newly safe species was almost never sampled.** The
    controller's exploration temperature scales with the drive range, which
    leaves a losing action roughly a 1% chance. Ignoring also earned relief
    errors of +0.15 to +0.39. Each sampled success moved the species' eat
    drive by only about 0.04, because credit is normalised across roughly
    eight co-active sources.
  - The existing broad exploration mode, used only as a diagnostic, nearly
    doubled safe-species sampling but also raised toxic eating. Frozen
    probes still failed, so exploration noise alone is insufficient.

**Mechanism: reconsolidation of reactivated contacts**
(`reward_reconsolidation=True`). When a tagged contact (one reactivated by its
own use) receives a negative modulated change while its stable component
dominates, the stable component is revised by the same amount. Contacts that
were not reactivated keep the legacy protection.

This is a local, synapse-level form of destabilization on reactivation. It is
not a task boundary, a reset or a selected memory. In the seasonal probe it
cut frozen toxic eating after the reversal from 17 to 3/48 (90-day seasons),
but it did **not** produce eating of the newly safe species. That species
scored 5/24 without reconsolidation and 4/24 with it.

The trade-off: when the season cycles back to an earlier safe species, the
unrevised memory recovered slightly better without reconsolidation (16/24
vs 13/24 frozen safe eating, 30-day seasons).

Simple-task results, six seeds (acquired / relearned / retained, and
held-out conflict probes out of 16):

| Interval / delay | full, pairing + capture | full, + reconsolidation (default) |
| --- | --- | --- |
| 4 / 0 | 47.7 / 45.7 / 47.3; held-out 13–16 | **48.0 / 47.7 / 48.0; 16 ×6** |
| 4 / 4 | 47.7 / 47.3 / 47.5; 12–16 | **48.0 / 47.8 / 48.0; 16 ×6** |
| 32 / 0 | 46.7 / 45.8 / 45.5; 14–16 | 47.3 / 45.3 / 45.0; 14–16 |
| 32 / 4 | 46.7 / 45.5 / 45.0; 8–16 | 47.7 / 45.2 / 46.0; 15–16 |

Reward-only scored 48/48/48 on every seed in every regime, with and without
reconsolidation.

**Curriculum with the defaults at that point** (seeds 17/29/47). These rows
predate evidence-gated association; they are now reproduced by
`full-no-predictive`. The later section on pattern completion reports
current `full` results.
`full-legacy-credit` again reproduced the earlier `full` exactly.

| Trials | Condition | Simple post /8 | Simple final /8 | Foraging training: safe / toxic meals (net) |
| --- | --- | --- | --- | --- |
| 128 | baseline | 8, 8, 8 | 4, 4, 4 | 18/26 (-8), 4/11 (-7), 7/14 (-7) |
| 128 | full, legacy credit | 6, 0, 8 | 7, 0, 8 | 21/38 (-17), 15/44 (-29), 21/49 (-28) |
| 128 | full, no reconsolidation | 8, 8, 8 | 8, 8, 8 | 17/17 (0), 3/15 (-12), 15/37 (-22) |
| 128 | **full** | **8, 8, 8** | **8, 8, 8** | 16/17 (-1), 11/23 (-12), 13/30 (-17) |
| 512 | baseline | 8, 8, 8 | 4, 4, 4 | 13/26 (-13), 111/123 (-12), 6/17 (-11) |
| 512 | full, legacy credit | 6, 1, 6 | 6, 0, 8 | 75/159 (-84), 106/229 (-123), 61/148 (-87) |
| 512 | full, no reconsolidation | 6, 8, 8 | 7, 8, 8 | 12/22 (-10), 4/12 (-8), 1/4 (-3) |
| 512 | **full** | **8, 8, 7** | **8, 8, 8** | **97/58 (+39)**, 5/15 (-10), **87/54 (+33)** |

The final full learner retains the simple skill through the whole lifetime on
every seed at both budgets. The baseline falls to 4/8.

At 512 trials, `full` is the only condition with positive foraging utility
during training. On seeds 17 and 47 it ate safe food about 1.6 times as often
as toxic food, despite a 1/3 safe base rate. Seed 29 settled into avoidance.
On the ambiguous frozen panel these learners scored -13 and -7, close to the
random policy's -13; seed 29 scored 0.

At 128 trials (short seasons) no condition forages profitably. Frozen-panel
utilities for `full` were -2, 0 and 1.

At 128 trials the reversal panel shifts slightly from the old rule toward the
new one: old-rule correct 1/1/1 vs 2/3/2, new-rule correct 1/1/1 vs 0/1/1.
Correspondingly, the original 16-action report retention after explicit
reversal training falls (1/1/1 vs 2/3/2). That is reconsolidation revising
contradicted contacts. There was no difference at 512.

The omission conditions at 128 trials (new credit) scored simple post 5–8 and
final 4–8.

Unchanged:

- 16-action reports reached at most 2/4 trained masks, with 0 unseen.
- Delayed-report panels remain confounded by constant reports.
- There were no fast-cell expected-tone spikes and no exact selective
  transitions.
- Reversal panels stayed at 0–3/4, and dungeon wins remained zero. There was
  one detour win (1/12), at chance level for a blind route.
- Replay still ran 96 ticks per lifetime.

**Interpretation.** Three local credit mechanisms inside the brain's own
plasticity made simple acquisition, relearning and lifetime retention
reliable: a spike-timing pairing window, tag capture and reconsolidation of
reactivated contacts. They also produced the first positive, discriminative
foraging utility in this curriculum, on two of three seeds at 512 trials.

These are credit-assignment results. They are not improved reasoning,
prediction, planning, rapid reversal or transfer. Hidden-season reversal
remains slow: the brain has no learned context inferred from recent outcomes,
and sparse successes move a learned preference only slowly.

Capture trades credit across intermediate outcomes, because a full-magnitude
intermediate reward consumes tags that a later outcome would also credit. The
curriculum delivers one outcome per episode, so this trade-off is not yet
tested by a cognitive benchmark.

Next experiments:

- Neural context inferred from recent outcomes, needed for rapid reversal
  under unannounced rule changes.
- Credit for the 16-action report under sparse success.
- The residual full-stack cost at long intervals.
- Multi-outcome episodes under capture.

### 16-action report: pattern completion and evidence-gated association

```sh
python3 -m experiments.associative_memory --seeds 17 29 47 --repeats 16 --gap-ticks 3
python3 -m experiments.learner_curriculum --seeds 17 29 47 --trials 128 --rest-ticks 256 --conditions baseline full baseline-no-predictive full-no-predictive
```

**Question.** Why does the brain fail to report which of the four trained
light masks (0000/0101/1010/1111) it saw, out of 16 available reports? The
lights are observed first. `choose()` then presents a separate `bell:report`
observation, and the motor decision is made two ticks later.

**Protocol (scratch harness).** A fresh learner sees only this stage for 512
trials. Frozen clones are then probed on each trained mask eight times
(scored out of 32) and on the six unseen masks twice. Read-only
instrumentation records which lit relays are active when the decision is
computed, and how often lights that were *not* presented fire during 0101 or
1010 trials. Six seeds were used.

**Verified causes.**

1. **The cue was often not represented when the decision was made.** The
   motor decision reads spikes at a single tick. Lit relays were active at
   that tick in only about 50% of trials in the associative baseline and the
   reward-only learner, and 1–25% in the full stack. Adding short-term
   dynamics alone reduced this to 3–12%. Relays that fire every few ticks
   deplete the resources of their recurrent contacts, removing the brief
   reverberation that kept the lights available.
2. **Pattern completion merged the masks (hypothesis 1).** The superset mask
   1111 teaches associations among all four lights, so 0101 and 1010
   reactivated the absent lights. Absent lights fired in **94–98%** of
   0101/1010 trials in the baseline and reward-only learners, almost as often
   as the presented ones, and in 16–74% in the full stack, growing with
   training. The completed lights then received credit. In one seed light 2,
   which belongs only to 0101, ended with a 0.58 contact to `report:1010`.
   This is overlapping-assembly interference. It was absent from the two-lamp
   task, whose cues never co-occur.

**Mechanism 1: evidence-gated (predictive) association**
(`predictive_associations`, now the default for associative brains). Each
relay records the recency of its *own* feedforward sensory input; support
decays by 0.5 per tick. A recurrent contact is potentiated only when its
target is coactive *and* has recent input (support of at least 0.25).

If the contact drives an unsupported target to fire while an observation is
ongoing (any sensory input within two ticks), the prediction exceeded the
evidence. Its labile and consolidated components are then reduced by the
same amount. During quiet time there is no evidence, so recurrent contacts
are not potentiated; the existing mild noncoincident decay still applies.

This is a local delta rule in the spirit of dendritic prediction models. It
uses no task identity, pattern labels or resets, and the scientific context
lesion also clears the evidence record.

In a unit probe, a two-feature cue completed a trained third feature on
12/12 presentations under the legacy rule. With evidence gating the contacts
fell from 1.30 to 0.72, and completion stopped after three presentations.

**Partial-cue recall improved.** In `experiments.associative_memory`, the A
cue evoked these B/C/D features (out of three each), seeds 17/29/47, identical
across seeds:

| Gap | Paired AB/BC, legacy | Paired AB/BC, evidence-gated | Non-simultaneous, legacy | Non-simultaneous, evidence-gated |
| --- | --- | --- | --- | --- |
| 3 | 3 / 1 / 0 | **3 / 3 / 0** | 0 / 3 / 0 | 3 / 3 / 0 |
| 12 | 3 / 1 / 0 | **3 / 3 / 0** | 0 / 3 / 0 | **0 / 0 / 0** |
| 32 | 0 / 3 / 0 | **3 / 3 / 0** | 0 / 0 / 0 | 0 / 0 / 0 |

AB-only stayed at 3/0/0, and the recurrent lesion still removed all recall.
After E/F interference the paired result was retained at 3/3/0.

This resolves the documented failure of compositional A→B→C recall. It also
removes the spurious A→C link from non-simultaneous exposure at gaps of 12
ticks. At a 3-tick gap, continuing activity still links consecutive events,
which is legitimate temporal association.

**Report task**, frozen trained masks out of 32 (mean of six seeds):

| Learner | legacy association | evidence-gated | evidence-gated + slow readout |
| --- | --- | --- | --- |
| associative baseline | 4.7 | **15.0** (two seeds 24/32, 3–4 actions used) | 5.0 |
| reward only | 8.7 | 13.5 | **16.8** |
| full | 11.5 | 10.8 | 13.5 (slow readout alone: 15.0) |
| full without short-term | — | 14.3 | 15.0 |

Evidence gating reduced absent-light firing to 82–88% in the baseline and
2–59% in the full stack. Completion is reduced, not eliminated: 1111 trials
supply several supported reverberation ticks of potentiation, while each
subset trial supplies roughly one depression. Every unseen-mask probe scored
0/12.

**Mechanism 2, kept opt-in: slow readout currents** (`readout_decay=0.5`).
A sensory relay that spiked `age` ticks ago still drives its readout targets
by `0.5 ** age`, like a slow synaptic current. It helped the reward-based
learners: full 11.5 → 15.0, and reward with evidence gating 13.5 → 16.8.

It collapsed the legacy-credit baseline (15.0 → 5.0). The legacy
per-decision eligibility tags every contributing relay at full strength
rather than in proportion to its weaker, lingering contribution. With slow
readout, learners used only two distinct reports. The constant bell is
present at full strength at every decision and is tagged at full strength,
while the lights arrive at a quarter strength. The uninformative cue
dominates readout and credit (bell contacts reached 0.56–0.65).

Excitatory-only readout also leaves small margins for separating a superset
(1111) from its subsets. Learned inhibitory readout, or competition among
sensory assemblies, is the evidence-backed next mechanism here; it is not
implemented.

**Simple task** (six seeds, acquired / relearned / retained). Evidence gating
left the associative and reward-only learners exactly unchanged. In the full
stack it removed most of the remaining cost at long intervals:

| Interval / delay | full, legacy association | full, evidence-gated |
| --- | --- | --- |
| 32 / 0 | 47.3 / 45.3 / 45.0 | 47.8 / 47.3 / 47.3 |
| 32 / 4 | 47.7 / 45.2 / 46.0 | 47.7 / 47.5 / 47.5 |

At 4-tick intervals the differences stayed within one trial.

**Curriculum with all current defaults** (seeds 17/29/47). The
`full-no-predictive` and `baseline-no-predictive` comparisons exactly
reproduced the previous `full` and `baseline` results, and
`full-legacy-credit` still reproduced the original results.

- *Simple skill.* `full` scored 8/8/8 post and 8/8/8 final at both 128 and
  512 trials. `baseline` scored 6/8/8 post and 8/8/4 final at 128, and
  8/8/8 post and 8/6/6 final at 512; the legacy-association baseline decays
  to 4/4/4.
- *Reports.* 16-action trained-mask scores were 1, 1, 3 and 1, 2, 2 out of
  4, with 0 unseen.
- *Tone prediction.* At 512 trials seed 29 produced the **first exact
  selective next-tone transition** recorded in this curriculum (1 of its
  transitions). This is anecdotal.
- *Foraging.* At 512 trials, the positive training utility seen with legacy
  association (+39 and +33) was not reproduced: -11, -10 and -19. The
  controlled seasonal probe showed no systematic deficit; 90-day seasons were
  slightly better and 30-day seasons slightly worse. The earlier two-seed
  gain was a fragile trajectory and is not a robust capability.
- *Still failing.* Detour, dungeon and reversal are unchanged.

**Diagnostic: is the remaining failure credit or representation?** An
environment variant made the decision *with the lights present* (`choose`
on the lights; no bell and no delay), training 512 trials on six seeds.

- *Four disjoint single-light masks* (0001/0010/0100/1000): **32/32 frozen on
  every seed** for the associative baseline, reward-only and full learners.
  Sparse-success credit among 16 actions is therefore not the limit.
- *The overlapping trained masks* (0000/0101/1010/1111): baseline 9.8,
  reward 12.2 and full 19.7 out of 32 (mean). No learner fully separated all
  four; the full learners fully separated two or three masks.

The remaining report failure is discrimination of **overlapping patterns**: a
superset, its subsets and the empty pattern, read out through excitatory
contacts from single-feature relays. Candidate general mechanisms are
experience-driven conjunctive or pattern-separated representations, and
learned inhibitory readout. Both are architectural additions requiring a
deliberate design; neither is implemented.

**Limitations.** Under evidence gating, quiet-time replay can no longer
potentiate recurrent associations, because replay activity has no sensory
support. Replay had shown no measurable benefit. Evidence support and the
observation window are fixed numerical choices, not learned. Gating depends
on each relay having a dedicated sensor, which is true of the current
singleton encoder.

### Overlapping patterns: inhibitory readout and bias credit

```sh
python3 -m experiments.learner_curriculum --seeds 17 29 47 --trials 128 --rest-ticks 256 --conditions full full-legacy-credit full-no-bias-credit full-inhibitory
```

**Question.** Excitatory-only readout cannot let a present feature count
*against* an action. Does learned inhibition separate overlapping patterns?

**Protocol (scratch harness).** One learner sees only the report task, with
the lights present at the decision (`choose` on the lights). It trains for
1,536 trials and is probed frozen 8 times per mask, giving 32 probes. Six
seeds were used. Four disjoint single-light masks serve as a control.

**Mechanism: feedforward inhibitory readout** (`inhibitory_readout=True`,
opt-in, requires `"reward"`). Each experienced sensory channel grows an
interneuron. It is driven by the same sensor as its relay, so it fires on the
same tick, in parallel with the relay rather than after it, as in
feedforward inhibition.

Its motor contacts obey Dale's law: they are never excitatory, start at zero
and change only through neuromodulated three-factor credit. A punished action
after the feature was present strengthens inhibition, and a rewarded one
weakens it. Interneurons enrol for actor credit only; they have no
outcome-predictor contacts and no local Hebbian learning. They also connect
to motors of menus registered later.

**Finding during the trace: the bias channel never learned under neural
reward.** The always-present observation relay was not a credit source, so
every report's bias contact stayed at its initial 0.12. A "nothing present"
pattern (mask 0000) therefore tied across all 16 reports; earlier 0000
successes were tie-break luck. The legacy credit rule does train this channel.

`bias_credit=True`, now the default with `"reward"`, enrols the bias relay
for actor credit only. A first version also gave it outcome-predictor
contacts. Because the bias accompanies every cue, both reward-predicting
cells then learned to fire for every cue and cancelled the signed prediction
to 0, failing the cue-valence software test. Actor-only enrolment fixed this.

**Results**, frozen trained masks out of 32. Per-mask detail with both
mechanisms in `full`: 0101 and 1010 are correct on every seed, 0000 is 6–8
out of 8, and 1111 is 8 out of 8 on five of six seeds.

| Learner | neither | + bias credit (default) | + bias credit and inhibition |
| --- | --- | --- | --- |
| reward only | 12.3 | 19.0 | 22.5 |
| full | 19.8 | 25.5 | **29.5** (30, 24, 32, 30, 30, 31) |

The disjoint control scored 32/32 in every condition, except one `full`
default seed at 30. Without bias credit, inhibition alone reached 14.8
(reward) and 23.5 (full).

A trace of a plateaued learner without bias credit showed the remaining trap
on 1111. Its report had lost all excitatory support, and every light
inhibited it, so exploration (about 1% for a strongly dispreferred action)
almost never sampled it again. The broad-exploration controller, used only as
a diagnostic, helped slightly: 17.3 → 19.0 for reward and 21.0 → 23.3 for
full.

**Simple task** (six seeds, acquired / relearned / retained):
`full-inhibitory` scored 48.0 / 47.5 / 48.0 and 48.0 / 47.8 / 48.0 at 32-tick
intervals, with every held-out probe 16/16. The default `full` scored
47.8 / 47.2 / 46.5 and 47.3 / 47.3 / 47.3. Reward-only learners scored 48
everywhere. Without bias credit, the reward-only held-out lamp/background
probes at 4-tick delays fell to 8/16 on most seeds; with it they were 16/16.

**The delayed (bell) report remains unsolved.** In the curriculum's version
the lights precede a bell, and the decision comes two ticks later. All
conditions stayed between 10.8 and 20.0/32 (mean), even with opt-in slow
readout. One seed reached 32/32 with inhibition plus slow readout.

Typical learners answered 0000 and 1111 correctly and reported 0101 and 1010
as 1111. Pattern completion during the delay makes subsets resemble the
superset by decision time, while the interneurons' direct evidence has decayed
to a quarter strength. Bias credit made the full stack worse here
(14.2 → 10.8): with near-identical decision-time input, the learned prior
dominates. This needs selective, completion-resistant working memory, not a
readout change.

**Curriculum** (seeds 17/29/47). `full-legacy-credit` still reproduced the
original results exactly. The simple skill scored 8/8/8 post and final for
`full`, `full-no-bias-credit` and `full-inhibitory` at both budgets.

Foraging training utility at 512 trials:

- `full` (bias credit): -11, +23, +43.
- `full-no-bias-credit`: -11, -10, -19.
- `full-inhibitory`: -10, -17, +53.

`full` recorded one dungeon win (1/30, seed 29, 512 trials), the first in this
curriculum; it is anecdotal. Reports, delayed reports, tone prediction,
detour and reversal were essentially unchanged. Inhibitory readout added
about 85 interneurons (434/426/430 neurons at 128 trials).

**Decision.** Bias credit is a fix of an oversight. It helped the report,
held-out probes and foraging, so it is the default with a legacy switch.
Inhibitory readout gives a verified, specific gain for overlapping patterns
present at the decision. It has no curriculum benefit yet, because that
curriculum's report is the delayed version, so it remains opt-in.

### Punishment strength and adaptive alarm

**Question.** Is there too little punishment for failure, by analogy with
pain or embarrassment, and would a stronger success signal help?

**Fixed gains (scratch diagnostic, six seeds, defaults at the time).** Actor
learning from negative or positive outcomes was scaled three-fold.

- *Stronger punishment* helped foraging after a season switch: safe-species
  eating rose from 0.15 to 0.51 and three seeds finished net-positive.
- *It did not help where the failure is not signal strength.* Overlapping
  masks fell from 20.3 to 16.0/32. The legacy-credit simple task stayed near
  chance, because a louder but non-selective signal is still non-selective.
- *Three-fold reward* caused compulsive eating, with net foraging -38 to -57.
  This is reward overvaluation, not an environment exploit.

**Mechanism tested: adaptive alarm** (`reward_alarm_gain`, opt-in, default
0). The reward system keeps a running average (rate 0.1 per outcome) of
unexpected badness, `max(0, -prediction error)`. Actor learning from
worse-than-predicted outcomes is scaled by `1 + gain × alarm`. Positive
surprise is never amplified, the critic is unchanged, and the scientific
context lesion clears the alarm. A gain of 2.0 (at most three-fold) was
chosen a priori.

| Six seeds, current defaults | Foraging net over 3 × 90-day seasons (mean) | After switch: eats safe / toxic | Overlapping masks at decision (/32) | Simple task |
| --- | --- | --- | --- | --- |
| default | -18.2 | 0.11 / 0.25 | 25.5 | 47–48 |
| fixed three-fold punishment | **-4.5** | 0.33 / 0.27 | 22.0 | 48 |
| adaptive alarm | -10.5 | **0.40** / 0.34 | 21.0 | 47–48 |

Alarm made the learner try the newly safe species most often and reduced food
avoidance: the season-3 ignore rate was 0.43–0.88, versus 0.77–0.96 by
default. But it also ate more toxic food, so it discriminated less well than
the fixed gain.

Both punishment variants **hurt overlapping-pattern discrimination**. The
hardest mask keeps producing surprising failures, so amplified punishment
deepens its exploration trap.

In the curriculum, `full-alarm` matched `full`. Its simple skill scored
8/8/8 post and final at both budgets. Its 512-trial foraging training
utility was -6, +36 and +37, versus -11, +23 and +43.

**Relief from avoided punishment.** Choosing `ignore` (outcome 0) while the
critic predicts a negative outcome gives a positive error, so ignoring is
reinforced. This could plausibly cement avoidance. It was measured over six
seeds and three 90-day foraging seasons, with two scratch-only actor
interventions. The critic was unchanged in both. In one, a null outcome
taught the actor nothing (relief-gated). In the other, the actor learned from
the raw outcome rather than the error.

- *Relief is mostly aimed correctly.* In the full brain, the mean error after
  ignoring was +0.101 for a currently toxic species and +0.028 for a safe one.
  In reward-only brains it was +0.069 and +0.056.
- *Removing relief reduced avoidance:* the season-3 ignore rate fell from
  0.89 to 0.68–0.70.
- *But removing it worsened foraging.* Safe and toxic eating after the switch
  rose together, from 0.11 / 0.25 to 0.28–0.29 / 0.34–0.39. Net utility fell
  from -18.2 to -19.5 (relief-gated) and -23.3 (raw outcome) in the full
  brain, and from -13.3 to -24.7 (relief-gated) in reward-only brains.

Relief is legitimate advantage learning and protects against toxic food. The
limiting problem is that the brain cannot tell which species is safe *now*.
A context inferred from recent outcomes, so that predictions become
season-specific, is the indicated next mechanism. Removing relief is not.

**Surprise-scaled exploration** (`surprise_exploration`, opt-in, default 0).
Instead of a fixed exploration floor, the controller's learning-time
exploration temperature is multiplied by `1 + gain × surprise`. Surprise of
either sign counts. The reward system tracks fast (rate 0.2) and slow (rate
0.02) running averages of unsigned prediction error, and the context lesion
clears them.

Two forms of the surprise signal were compared:

- *Volatility* (default form): fast minus slow, floored at 0. This is
  unexpected uncertainty, so irreducible outcome noise does not keep
  exploration high.
- *Absolute*: the fast average itself.

The gain was 3.0, chosen a priori. Results over six seeds:

| Condition | Foraging net | After switch: eats safe / toxic | Exploration multiplier before → after switch | Overlapping masks (/32) |
| --- | --- | --- | --- | --- |
| default | -18.2 | 0.11 / 0.25 | 1.00 → 1.00 | 24.2 |
| volatility | -21.7 | 0.10 / 0.23 | 1.20 → 1.33 | 24.5 |
| absolute | -26.8 | 0.20 / 0.32 | 2.27 → 2.63 | 24.2 |

The simple task was unaffected, at 47–48/48 in every condition.

It did not help, for two verified reasons.

- *The foraging rule change is nearly invisible to a surprise detector.* By
  the switch the brain mostly ignores food, ignoring yields small errors, and
  volatility barely rises. The exploration trap hides the evidence that
  would release it.
- *The 1111 report failure is stationary.* It fails identically every time,
  so volatility stays low. Absolute surprise raised noise everywhere, which
  increased indiscriminate eating without rescuing 1111. This agrees with the
  earlier broad-exploration diagnostic.

It remains an opt-in comparison.

**Decision.** Punishment strength trades discrimination for faster unlearning;
it does not supply a missing capability. Adaptive alarm remains an opt-in
comparison, not a default. Faster reversal under unannounced rule changes
probably needs context inferred from recent outcomes, and escape from
exploration traps, more than a stronger punishment signal.

### Seasonal foraging: fast synaptic memory

```sh
python3 -m experiments.seasonal_foraging --season-days 90 --conditions full full-fast10 full-fast10-leaky-homeostatic
python3 -m experiments.seasonal_foraging --season-days 60 --conditions full full-fast full-fast10 --felt
```

**Question.** Can the brain keep working when the rule changes without
announcement, the way an animal must track which food is safe *now*?

**Protocol.** `experiments.seasonal_foraging` runs six cycling seasons, in
which the safe species is the season number modulo 3. Seasons 3–5 therefore
revisit seasons 0–2. Each day presents one random species with nuisance
weather and site features, and the brain may eat or ignore it. Eating the safe
species gives +1, a toxic species gives -1, and ignoring gives 0.

The environment never announces the season, resets the learner or forces
consolidation. Frozen natural-state and context-cleared probes on held-out
sites run on clones at each season's end. The reported measures are:

- net utility;
- eating of safe and toxic species in the last third of each season;
- early-third net utility on first exposure versus on return, as a savings
  test.

A random policy averages -1/6 per day, and constant ignoring scores 0. Six
seeds were used.

**Diagnosis.** After the first season, the default brain ate almost nothing:
late-season safe and toxic eating were both about 0.07–0.09. A decomposition
of drive at the end of season 1 found three causes:

- the newly safe species was strongly avoided (ignore about 0.52–0.56 versus
  eat 0.07–0.21), because it had been punished in season 0 and ignoring it
  earns relief;
- the bias channel had learned a global ignore prior (about 0.17);
- nuisance features also leaned toward ignoring.

One learner that happened to resample the safe species flipped decisively
(eat 0.87, ignore 0.16). Learning worked once evidence arrived; obtaining that
evidence, and acting on it quickly enough, did not.

**Mechanism: fast synaptic memory** (`reward_fast_gain`, opt-in, default 0).
Actor readout contacts gain a signed fast component. Each modulated actor
change also moves the fast component by `gain` times as much. It decays
toward zero by 0.99 per learning tick, so it lasts on the order of 100 ticks,
and it does not decay during frozen evaluation. The context lesion clears it.

Effective weight is `max(0, slow + fast)`, and for inhibitory readout the
same expression applies to the inhibitory magnitude. Recent outcomes therefore
briefly dominate the slower, consolidated weight; the slow weight keeps its
retention.

**Results** (net utility; random policy -30, -60 and -90 respectively):

| Condition | 30-day seasons | 60-day seasons | 90-day seasons |
| --- | --- | --- | --- |
| full (default) | -15.7 | -19.7 | -20.2 |
| fast gain 3 (a priori) | — | -12.3 | — |
| fast gain 10 | -2.0 | +0.5 (4/6 seeds ≥ 0) | **+17.7 (6/6 positive)** |
| fast gain 10 + leaky-homeostatic exploration | -2.2 | +1.5 | **+25.2 (6/6 positive)** |

Late-season eating of safe and toxic species after the first switch, at 60
days, was 0.07 / 0.09 by default and 0.26 / 0.08 with gain 10. At 90 days it
was 0.50 / 0.17 with gain 10, and 0.65 / 0.24 with leaky-homeostatic
exploration added.

The a-priori gain of 3 was insufficient; gain 10 was a single, reported
sensitivity value. The existing local- and leaky-homeostatic exploration
controllers increased sampling of the newly safe species but, at gain 3,
did not make net utility positive.

**Negative findings.**

- *Felt observations did not help.* Presenting `felt:energy` or `felt:sick`
  as raw sensory events after eating made no reliable difference: -1.7 vs
  +0.5, and +3.2 vs +1.5 with leaky-homeostatic exploration.
- *There were no savings.* Early-third net utility was similar on first
  exposure and on return, for example -5.3 versus -5.2 at 90 days. This is
  fast adaptation, not a stored, reusable representation of the season.
  Inferring and holding a latent context remains unimplemented.
- *It is a stability–plasticity trade-off.* With gain 10, overlapping-mask
  discrimination fell from 25.5 to 18.0/32: a recency-dominated policy swings
  on single outcomes. The simple task (47–48/48) and the 128-trial
  curriculum were unaffected.
- *Short seasons remain negative* (30 days: about -2), though much less so
  than the default.

**Volatility-gated fast memory** (`reward_fast_volatility=True`). The fast
gain is scaled by `min(1, 3 × volatility)`, so fast memory engages only while
recent unsigned errors exceed their usual level. This only partly resolved
the trade-off.

| Condition | 90-day net | 60-day net | Overlapping masks (/32) |
| --- | --- | --- | --- |
| default | -20.2 | -19.7 | 25.5 |
| fixed fast gain 10 | +17.7 (6/6 positive) | +0.5 | 18.0 |
| volatility-gated fast gain 10 | +12.0 (6/6 positive) | +1.8 | 20.7 |
| volatility-gated + leaky-homeostatic | +13.3 | -8.5 | 21.3 |

**Decision.** Fast synaptic memory is the first mechanism here that lets the
brain profit under unannounced rule changes. With 90-day seasons it was
positive on every seed. It remains opt-in because it costs stationary fine
discrimination.

The natural next step is to let a learned context, or the brain's own
volatility, regulate the balance between the fast and slow components,
instead of using a fixed gain. Savings should be the success test for that
latent context.

### Seasonal clues and error-driven conjunction cells

```sh
python3 -m experiments.seasonal_foraging --seasons 9 --season-days 60 --cue-reliability 1.0 --conditions full-fast10 full-fast10-conjunctions
python3 -m experiments.seasonal_foraging --seasons 9 --season-days 60 --conditions full-fast10 full-fast10-conjunctions
```

**Environment clues.** With `--cue-reliability r`, every observation also
carries three raw seasonal clues. Each independently shows the season's value
with probability `r`, otherwise a random value of the same kind; the
environment never says what the clues mean or which species is safe.

| Season (safe species) | Light | Flowers | Day length |
| --- | --- | --- | --- |
| 0 (red) | dim | none | short |
| 1 (gold) | medium | blooming | medium |
| 2 (violet) | bright | seeding | long |

**Prediction, confirmed.** Using a clue requires a conjunction: "red with dim
light → eat, red with medium light → ignore" cannot be expressed by an
additive single-feature readout. With full-reliability clues and six seeds:

- the default brain scored -21.2, against -19.7 without clues;
- fast memory scored -1.3, against +0.5 without clues;
- neither showed savings on return;
- a first single-feature ambient cue gave the same result.

**Mechanism: error-driven conjunction cells** (`conjunctions=True`, opt-in,
requires `"reward"`). After each learning outcome, every pair of sensory
feature relays active at that decision updates a running average (rate 0.2)
of the signed prediction error. A pair averaging at least 0.5 in magnitude
over at least eight co-occurrences grows one cell; at most one cell grows per
outcome.

- *Its inputs* come from both parents' sensors at 0.6 each, against a
  threshold of 1.0 with no membrane carry-over. It fires only when both
  features are present, on the same tick as the relays.
- *Its outputs* are neutral plastic readout contacts (0.12) to every motor,
  and it is enrolled in actor and critic credit. It has no unmodulated
  Hebbian learning, and it connects to menus added later.
- *Its growth* comes from a supplied structural-plasticity rule using local
  co-activity and the broadcast error. Nothing is preallocated.

A predictable outcome does not trigger growth; a non-additive one does. In a
software test, A or B alone rewarded but A+B punished grows exactly one cell,
which fires for A+B but not A alone.

**Results**, net utility over nine 60-day seasons (three cycles), six seeds:

| Condition | With clues | Without clues |
| --- | --- | --- |
| fast gain 10 | -1.0 | -1.3 |
| fast gain 10 + conjunctions | **+11.5** (4/6 positive) | **+22.8** (5/6 positive; 25, 54 and 50 on three seeds) |

Early-third net utility per cycle (savings test):

- *With clues:* -2.2, -2.8, -2.3 without conjunctions; -0.2, -1.8, -1.3 with
  them.
- *Without clues:* -5.5, -2.0, -1.7 without conjunctions; -5.7, -2.7, -2.0
  with them.

Brains grew 7–42 conjunction cells with clues (8–39 without). At six seasons,
conjunctions alone scored -13.3 with clues versus -21.2 for the default.

**What the conjunctions do and do not do.**

- *Gain unrelated to the clues.* Conjunction cells clearly help foraging
  under unannounced rule changes when combined with fast memory. The gain is
  at least as large without clues, so it comes from extra readout capacity
  (for example, within-species and species × nuisance cells), not from
  season-specific knowledge.
- *Clue conjunctions learn the right rule, too slowly.* Traces before
  seasons 3 and 6 showed red × season-0-clue cells holding increasingly
  positive eat preferences across cycles: seed 17 rose from 0.04–0.07 to
  0.02–0.09, summing to about +0.43, and seed 59 from 0.02–0.03 to 0.06–0.07.
  Red's single-feature preferences meanwhile became neutral or negative.
- *They are outweighed at decisions.* The bias channel's ignore prior
  (about 0.17) and the clue features' own single relays, which mostly learn
  "ignore" because two of three species are toxic in every season, dominate.
  Credit is shared across about 15 co-active sources, so each conjunction's
  readout moves only about 0.007 per outcome.
- *Growth timing.* Conjunctions for a season's clues tend to grow when an old
  rule is contradicted, often after a switch, so they can pay off only on a
  later return.
- *No savings yet.* Early-season performance on return did not improve
  across cycles.

**Status.** The representation exists and learns in the right direction. The
remaining bottleneck is how fast the conjunction readout learns relative to
dense, shared credit. Candidate next steps:

- let reliably predictive sources (low recent error variance) take a larger
  share of credit;
- consolidate the fast component into conjunction cells;
- run longer cycles.

Do not judge success without the savings test.

### Seasonal savings: reliability-weighted credit and conjunction consolidation

```sh
python3 -m experiments.seasonal_foraging --seasons 15 --season-days 60 --cue-reliability 0.8 --conditions full-fast10-conjunctions-attention-consolidation
python3 -m experiments.seasonal_foraging --seasons 15 --season-days 60 --conditions full-fast10-conjunctions-attention-consolidation
```

Three follow-ups to the conjunction result were tested separately and
together.

1. **Reliability-weighted credit** (`reward_attention=True`). Each actor
   contact keeps slow running averages (rate 0.05) of the outcome and its
   square, taken when it was used, and its share of credit is weighted by
   `1 / (1 + 4 × variance)`. Contacts whose use always produced the same
   outcome, such as a red × dim-light conjunction to "eat", take most of the
   credit. Contacts with conflicting histories, such as red alone, the bias
   channel or a clue alone, take less. This is local to each synapse and is
   similar to reliability weighting in Kalman-filter learning models.

   A first version compared each source's own critic weight with the
   network's overall prediction, in the style of Mackintosh attention. It
   stayed inert, with associability 0.90–1.00 for every source, and was
   replaced.

2. **Fast-to-slow consolidation for conjunction cells**
   (`conjunction_fast_consolidation=0.1`). After each outcome, 10% of a
   conjunction cell's fast component moves into its slow labile weight.
   Context-specific cells keep what they recently learned, while
   single-feature contacts stay fast and forgetful.

3. **Longer runs:** 15 seasons, giving five cycles of the three rules.

**Results** over 15 × 60-day seasons, six seeds. All conditions include
fast-memory gain 10. The random policy scores -150.

| Condition | Total net | Net per cycle | Early-third net per cycle (savings) |
| --- | --- | --- | --- |
| default (no fast memory), clues | -20.8 | -17.0, -4.2, -0.8, 0.5, 0.7 | -6.3, -1.7, -0.3, 0.0, 0.2 (by eating nothing) |
| fast memory only, clues | +4.7 | 2.0, -3.3, 0.3, 2.2, 3.5 | -2.2, -2.8, -2.3, -1.7, 0.0 |
| + conjunctions, clues | +28.3 | 6.3, 2.2, 3.0, 7.7, 9.2 | -0.2, -1.8, -1.3, 2.0, 2.7 |
| + conjunctions + reliability, clues | +42.5 | 4.3, 6.2, 8.0, 10.2, 13.8 | -1.0, -0.2, -0.7, -1.2, 3.8 |
| + conjunctions + consolidation, clues | +45.3 | 6.7, 3.7, 11.3, 11.8, 11.8 | -0.3, -0.2, 2.2, 2.3, 3.2 |
| **+ all three, clean clues** | **+48.5** | 3.2, 6.3, 12.7, 12.7, 13.7 | **-2.0, -0.7, +1.0, +2.3, +3.5** |
| **+ all three, noisy clues (0.8)** | **+72.0 (6/6 positive)** | 3.5, 12.5, 18.0, 17.7, 20.3 | **-4.8, +0.5, +4.5, +4.7, +6.2** |
| + all three, **no clues** | -16.8 | 3.8, -4.7, -10.7, -2.3, -3.0 | -6.7, -5.2, -6.8, -3.2, -2.5 |

Seed totals for all three mechanisms were 57, 78, -19, 61, 67 and 47 with
clean clues, and 72, 125, 15, 69, 78 and 73 with noisy clues. The noisy-clue
advantage was observed, not predicted; it is not yet explained.

**The savings depend on the clues.** The same brain without clues showed no
early-season improvement and was net-negative.

**Causal check.** Brains were trained for 12 seasons with noisy clues (0.8),
over six seeds. Frozen clones were then probed with season-0 clues just
before the returning season, when the brain's recent experience still said
violet was safe:

| Frozen probe | Safe (red) eaten | Toxic eaten |
| --- | --- | --- |
| intact | 3.33 / 4 | 1.17 / 8 |
| conjunction readout lesioned | 0.33 / 4 | 0.83 / 8 |
| transient context cleared | 3.17 / 4 | 1.83 / 8 |

Before receiving any outcome in the new season, the brain switches to the
right species from the clues alone. Lesioning the conjunction cells' motor
readout removes this, while clearing transient activity does not. The season
knowledge is therefore a learned, stored clue-and-species association carried
by experience-grown conjunction cells, not persistent activity. One seed (59)
had not learned it.

**Side effects** (six seeds) with all three mechanisms:

- *Overlapping-mask report:* 27.8/32, against 25.5 for the default and 18.0
  for fast memory alone. Four seeds scored 30/32.
- *Simple task:* acquisition, relearning and retention stayed at 46.8–48.0.
- *128-trial curriculum* (`full-seasonal-bundle`, three seeds): the simple
  skill scored 8/8/8 post and final, and the other panels matched `full`.

**What this is and is not.** Under unannounced, cycling rule changes, the
brain learns which observable context signals which rule. It stores that
mapping in conjunction cells it grew itself, and it applies the mapping when
the context returns, before any new outcome. This is a measurable
learning-to-learn signature: early-season performance rose cycle after
cycle.

The supplied parts are numerical learning and growth rules: the pair-error
growth statistic, the reliability weighting and the consolidation fraction.
No season label, feature meaning, answer table or reset is used. The
mechanisms remain opt-in. Limitations:

- only pairwise conjunctions;
- a fixed growth threshold;
- one task family;
- six seeds.

### Seasonal savings: robustness, anomalies and generalization

```sh
python3 -m experiments.seasonal_foraging --seeds 17 29 47 59 61 67 71 83 89 97 --seasons 15 --season-days 60 --cue-reliability 0.8 --conditions full-fast10-conjunctions-attention-consolidation
```

**Ten seeds and 15 seasons**, with fast memory, conjunctions, reliability
weighting and consolidation:

| Clue reliability / season length | Net (mean) | Seeds positive | Early-third net per cycle |
| --- | --- | --- | --- |
| 0.6 / 60 days | +7.8 | 5/10 | -6.3, -1.5, -0.7, 0.2, 0.9 |
| 0.8 / 60 days | **+53.2** | 9/10 | -6.7, 0.0, 2.5, 3.6, 4.7 |
| 1.0 / 60 days | **+60.5** | 9/10 | -4.5, -0.6, 0.7, 4.2, 5.7 |
| 0.8 / 30 days (random -75) | -1.2 | 3/10 | -2.8, -1.6, -0.2, 0.1, -0.2 |
| 0.8 / 90 days (random -225) | **+85.3** | 9/10 | -5.9, 3.7, 4.4, 7.9, 7.0 |

The savings result holds with clues that are at least 0.8 reliable and
seasons of 60 days or more. It degrades gracefully with noisier clues and
fails at 30-day seasons.

**Noisy versus clean clues.** The six-seed advantage of noisy clues (+72.0
versus +48.5) did not survive ten seeds: clean clues scored +60.5 and noisy
clues +53.2. Noise does change the representation. Over six seeds and 12
seasons, noisy clues grew about twice as many conjunction cells (440 versus
212; species × clue 221 versus 125), because random clue values create more
mispredicted pairs.

**Seed failures depend on the trajectory, not the seed.** Seed 59 failed with
noisy clues and succeeded with clean ones; seed 47 the reverse. The clearest
failure (seed 47 with clean clues) grew the fewest cells (11), so too little
conjunction growth is one failure mode.

**Generalization**, as frozen probes after 12 seasons over six seeds, with
the season-0 rule. Safe red cues eaten /4 and toxic cues eaten /8. Missing
clues also stand in for never-seen clue values, because frozen evaluation
does not allocate unknown features.

| Probe | Clean-trained | Noisy-trained (0.8) |
| --- | --- | --- |
| all three clues | 3.33 / 0.17 | 3.33 / 0.67 |
| two clues (one dimension missing) | 3.33 / 0.17 | 3.17 / 0.83 |
| one clue | 3.33 / 0.50 | 2.67 / 1.00 |
| no clues | 1.00 / 1.33 | 0.67 / 1.33 |
| conflicting: two dimensions say season 0, one says season 1 | 3.33 / 0.00 | 3.00 / 3.00 |

The representation is redundant across clue dimensions, so partial clues
suffice and behaviour genuinely depends on the clues. Clean-trained brains
follow the majority of conflicting clues precisely. Noisy-trained brains
treat each clue as only partly reliable, and so eat more toxic food under
conflict.

### Selective working memory

**Question.** The delayed report failed because lights observed before a
delay were not represented faithfully at the decision. Absent lights were
reconstructed by pattern completion, and short-term depression erased the
reverberation that should have kept them active.

**Mechanism** (`sensory_memory=τ`, `memory_action_reset`; both require
`"reward"`):

- *Memory cells.* Each experienced sensory channel grows an excitatory
  memory cell. With inhibitory readout enabled it also grows an inhibitory
  memory partner, so evidence *against* an action persists too.
- *Loading only from observation.* A cell starts holding only when its own
  sensor fires, so it stores what was observed, never what recurrent
  completion inferred.
- *Holding.* It keeps firing for a cell-intrinsic window of τ ticks, like
  plateau-potential persistent firing, sustained by a weak self-contact,
  unless it is inhibited.
- *Readout.* Readout contacts learn only through neuromodulated credit. The
  excitatory cell is enrolled in actor and critic credit; the inhibitory
  partner in actor credit only.
- *Clearing.* With `memory_action_reset=True`, physical motor spikes inhibit
  memory cells, so carrying out an action clears working memory, much as
  completing a task set would.
- *Lesions.* The scientific context lesion clears hold counters.

**Protocol (scratch harness).** A fresh learner trains for 1,536 trials on the
curriculum's delayed report: lights, then a delay of 0, 1, 2 or 4 ticks, then
the bell. Frozen probes test each trained mask 8 times at delays 0, 1, 2, 4
and the untrained 8, giving 32 probes per delay. Six seeds; τ = 12, chosen to
cover delay 8 plus the bell. A single constant answer scores at most 8/32.

| Condition | Delay 0 | 1 | 2 | 4 | 8 (untrained) |
| --- | --- | --- | --- | --- | --- |
| full (previous default) | 10.3 | 10.5 | 8.3 | 8.7 | 8.0 |
| inhibitory readout | 10.2 | 8.2 | 8.0 | 8.0 | 8.0 |
| memory | 13.7 | 13.3 | 14.5 | 15.3 | 17.2 |
| memory + inhibitory | 11.7 | 10.2 | 11.7 | 12.2 | 13.0 |
| memory + action reset | 23.8 | 23.5 | 22.0 | 22.7 | 22.7 |
| **memory + inhibitory + action reset** | **25.2** | **25.0** | **24.7** | **25.3** | **25.3** |

Performance is flat across delays, including the untrained delay 8, and
close to the 27.8/32 measured when the lights are present at the decision.
Without action reset, memories from the previous trial interfere.

**Causal controls** at delays 2 and 8, scored /32 over six seeds:

| Frozen probe | /32 |
| --- | --- |
| intact | 24.8 (seeds: 32, 24, 23, 32, 22, 16) |
| transient context cleared after the delay, before the bell | **8.0** on every seed |
| memory cells' readout lesioned | 8.5 |

The memory is transient activity in the memory cells. Two seeds were perfect
at every delay; the others mastered three or two of the four masks.

**Limitations.**

- The hold window is a fixed cell property, not learned.
- Clearing on action is a fixed, general rule rather than learned gating. It
  would prevent a cue from surviving several actions, as detour requires.
  Learned load, hold and release remain future work.

### Integrated default

```sh
python3 -m experiments.learner_curriculum --seeds 17 29 47 --trials 512 --rest-ticks 256 --conditions full full-previous-defaults
```

These options earned their place in matched experiments: inhibitory readout,
conjunction cells, reliability-weighted credit, fast memory (gain 10) with
consolidation in conjunction cells, and sensory memory (τ = 12) with action
reset. Together they are `INTEGRATED_OPTIONS` in [`brain/options.py`](brain/options.py), and
they are now the `SpikingBrain` defaults whenever `"reward"` is enabled.
Explicit values still override them, and brains without neural reward are
unchanged.

`full-previous-defaults` (`PREVIOUS_DEFAULTS`) switches them all off. It
reproduced the earlier curriculum `full` results exactly on every seed, and
the new `full` was identical to `full-integrated`. Named single-mechanism
comparisons in the curriculum, seasonal and simple-task harnesses are defined
relative to `PREVIOUS_DEFAULTS`, so their documented results remain
reproducible; a seasonal check reproduced -19.7. **In earlier sections,
`full` means the previous default.** `INTEGRATED_OPTIONS` was later promoted
again to add the stability stack and failure brake; this section's options are
now `INTEGRATED_PREVIOUS_OPTIONS` (see
[promoted default](#promoted-default-and-the-reliability-gated-vte-referee)).

| Benchmark | Previous default | Integrated default |
| --- | --- | --- |
| Overlapping masks at decision (six seeds) | 25.5/32 | **29.5** |
| Delayed report, isolated (six seeds; delays 0/1/2/4/8) | 10.3 / 10.5 / 8.3 / 8.7 / 8.0 | **20.8 / 19.5 / 19.8 / 19.0 / 19.0** |
| Seasonal foraging, 10 seeds, 15 × 60 days, clues 0.8 | about -20 | **+44.6** (9/10 positive) |
| Seasonal early-third net per cycle | — | -3.0, -1.1, 0.7, 1.9, 1.9 |
| Simple task (six seeds, all regimes) | 46.5–48 | 46.7–48 (48 in all but one cell) |
| Curriculum simple skill, post and final (128 and 512 trials) | 8/8/8 | 8/8/8 |
| Curriculum delayed-report panel, trained masks (128 / 512) | 6, 5, 6 / 4, 5, 6 of 20 | **10, 12, 7 / 10, 10, 10** of 20 |
| Curriculum 16-action report, trained masks (128 / 512) | 1, 1, 1 / 1, 1, 1 of 4 | 1, 2, 1 / 2, 2, 2 of 4 |
| Curriculum foraging training net (512) | -11, +23, +43 | -4, +77, -10 |
| Neurons at the end of the curriculum | about 350 | about 600–630 |

Detour, dungeon and fast-cell tone prediction remained at 0 in the
curriculum.

**Costs and limits.**

- About 1.75 times as many neurons, with a corresponding runtime.
- Combining mechanisms gives up some of each one's peak. The delayed report
  scored 19–21 versus about 25 for working memory alone, and seasonal
  foraging +44.6 versus +53.2 for the seasonal mechanisms alone.
- Curriculum foraging remains seed-dependent.

The scaling table and other earlier CPU measurements predate integration.

### Learned working-memory release

The opt-in `learned_memory_release=True` condition replaces direct motor-to-memory inhibition with a pair of spiking cells that compete alongside the physical motors. Active sensory relays and held evidence project to both gate cells. The existing reward eligibility rule trains the inputs to the gate that fires. A release spike inhibits all active sensory hold cells on the next tick. The gate receives the same generic decision pulse at every motor opportunity, can fire while the physical motor is silent and stays quiet between decisions. The hold window, the global release output and training exploration are supplied circuit properties. Observations and scalar outcomes use the usual brain interface.

```sh
python3 -m experiments.memory_gate --seeds 17 29 47 59 61 67 --trials 512
```

Each condition received 512 trials per stage on the same brain. In the first stage the learner saw a card, made a move, reported the first card after a delay, then saw and reported a second card. The environment gave one scalar outcome after both reports. Training used delays of 1–4 ticks. Frozen probes used all four card pairs at delays 2, 4 and the untrained delay 6, for 48 probes per seed. Completing a trial requires the move and both correct reports. A policy that always moves and guesses both cards independently would average 12/48 completions. The remaining stages were the curriculum's delayed mask report and detour. The visible-cue detour control repeated the initial light at each step and used the integrated default brain.

| Condition | Paired reports /288 | Different cards /144 | Paired reports after all stages /288 | Familiar delayed masks /120 | Frozen detour /72 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Integrated default, 12-tick hold | 108 | 48 | 145 | 64 | 0 |
| Fixed clear, 32-tick hold | 108 | 36 | 145 | 62 | 0 |
| Fixed hold without clearing, 32 ticks | 57 | 6 | 85 | 31 | 0 |
| Learned release, 32-tick hold | 120 | 48 | 217 | 51 | 0 |
| Integrated default with visible-cue detour | 108 | 48 | 144 | 64 | 0 |

Every untrained brain completed zero paired trials. The learned condition scored **48, 12, 48, 12, 0 and 0 out of 48** immediately after paired practice. On the two perfect seeds, the gate kept memory during every intermediate move and released it after every first report, including at delay 6. Silencing the release output on frozen copies reduced their different-card completions from 24/24 each to 3/24 and 5/24. Across all six lesioned copies, different-card completions dropped from 48/144 to 8/144. This isolates a causal contribution from gating to the focused task. The two high-performing seeds retained 47/48 and 48/48 after subsequent tasks. The other seeds improved to 18/48, 32/48, 24/48 and 48/48. The later probes combine any changes to the gate with changes to the motor readouts.

The learned condition's familiar-mask score fell relative to the default, and every condition scored 0/180 on unseen masks. All conditions failed frozen detour, including with the cue visible throughout. This leaves the route-acquisition and terminal-credit problem open at this budget. The experiment tests one global release decision. Learning to select individual contents, revise them and carry them through longer action sequences remains open. See the [working-memory experiment backlog](POTENTIAL_EXPERIMENTS.md#working-memory).

#### Release across unfamiliar numbers of moves

```sh
python3 -m experiments.memory_gate_followup reports --trials 512
python3 -m experiments.memory_gate_followup reports --trials 1536 --conditions fixed-clear fixed-hold learned
python3 -m experiments.memory_gate_followup reports --trials 512 --conditions learned --readout-control
python3 -m experiments.memory_gate_followup reports --trials 1536 --report-warmup 512 --conditions learned --readout-control
```

The paired-card experiment now repeats the ordinary move opportunity before the first query. Every move and both reports must succeed to complete a trial. A one-move schedule and a balanced one-to-three-move schedule train separate brains. The frozen move counts are 1, 2, 4, 6 and 10. Each cell below pools 48 probes per seed over the six original seeds. All conditions in the 1,536-trial comparisons use a 32-tick hold window. Frozen copies also record first-card memory-cell firing before each query.

| 1,536-trial condition | 1 move /288 | 2 moves /288 | 4 moves /288 | 6 moves /288 | 10 moves /288 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed clear, one move | 144 | 144 | 144 | 144 | 144 |
| Fixed hold, one move | 99 | 111 | 116 | 183 | 120 |
| Learned release, one move | 200 | 202 | 205 | 221 | 132 |
| Fixed clear, varied moves | 131 | 129 | 132 | 132 | 132 |
| Fixed hold, varied moves | 81 | 89 | 91 | 142 | 96 |
| Learned release, varied moves | 176 | 213 | 210 | 256 | 154 |

Two of six learned brains completed all 48 six-move probes after 512 one-move trials. At 1,536 trials, three of six did so after training with either schedule. The varied schedule performed best at six moves. Expiration of older holds helped the fixed-hold control at longer intervals. On the learned varied schedule, silencing release reduced different-card completions at four moves from 88/144 to 37/144, and at six moves from 121/144 to 102/144. The smaller effect at six moves is consistent with natural expiration helping erase the first card before the second query.

The assigned-gate control imposes keep for moves and release for reports on frozen copies only. After 512 one-move trials it left completions identical at every tested move count, including the failing seeds. On the varied schedule it raised six-move completions from 100/288 to 169/288, with the remaining failures attributable to the rest of the learned policy under that intervention. Replacing 512 of 1,536 paired trials with rewarded visible-card reports lowered six-move completions from 221 to 117 on the one-move schedule and from 256 to 182 on the varied schedule. This matched the number of rewarded episodes. The tasks differ in their sensory timing and reward timing, so the comparison measures the curriculum as a whole.

#### Working-memory refresh during decisions

`memory_keep_refresh=True` adds a fixed subthreshold output from the keep cell to every sensory hold cell. The keep spike and an active hold cell's self-contact together cross its reload threshold. A keep spike alone cannot start a hold, and the usual window still expires in quiet time. Release still inhibits all hold cells. Only the inputs that select keep or release are learned. This is an opt-in circuit variant.

```sh
python3 -m experiments.memory_gate_followup reports --seeds 17 29 47 59 61 67 71 83 89 --trials 1536 --conditions learned-long learned-refresh
```

The comparison used a 32-tick window with refresh and a 64-tick fixed window, both with the learned release gate. Six previous seeds and three fresh seeds trained for 1,536 episodes. The table uses the one-move training schedule. Each frozen copy saw either 12 move opportunities or one move and 33 added quiet ticks, giving the same elapsed time between the first cue and its query. One frozen control silenced the keep output to memory while leaving keep and release competition intact.

| Frozen condition | First cue cell still firing /432 | Complete paired reports /432 |
| --- | ---: | ---: |
| 64-tick fixed window, 12 moves | 397 | 330 |
| 64-tick fixed window, elapsed-time-matched quiet | 397 | 330 |
| 32-tick window with refresh, 12 moves | 397 | 317 |
| 32-tick window with refresh, elapsed-time-matched quiet | 0 | 189 |
| Refresh output silenced, 12 moves | 0 | 180 |

The fresh refresh seeds scored 48/48, 5/48 and 48/48 at 12 moves, falling to 24/48, 0/48 and 24/48 after the refresh lesion. This isolates decision-driven renewal of the hold beyond its configured lifetime. The 64-tick control gave equal first-cue persistence and slightly better behavioral scores after one-move practice. The varied one-to-three-move schedule gave less consistent results with either retention mechanism. Report accuracy remained seed-dependent even when the cue was still firing.

#### Detour with matched credit and cue visibility

```sh
python3 -m experiments.memory_gate_followup detour --seeds 17 29 47 --starts standard mixed --trials 2048
python3 -m experiments.memory_gate_followup detour --seeds 17 29 47 --trials 2048 --training-steps 10 --conditions terminal td learned
```

Fresh brains trained for 2,048 detour episodes per condition. The brief cue appeared before the first move, and the visible cue repeated at each decision. The five-move training comparison used the standard start or a uniformly sampled open starting cell, excluding goal cells. Goals were drawn from the same separate random stream in both cases. All frozen probes used the original start and five-move budget. Alongside the natural 12-episode panel, the paired probe started each goal from the same frozen neural state and random stream. This separates a single rewarded route from cue-dependent success on both routes.

| Five-move training condition | Standard starts, brief /36 | Standard starts, visible /36 | Mixed starts, brief /36 | Mixed starts, visible /36 |
| --- | ---: | ---: | ---: | ---: |
| Terminal reward and fixed clear | 0 | 5 | 0 | 0 |
| TD and fixed clear | 6 | 6 | 0 | 0 |
| TD and fixed hold | 0 | 0 | 0 | 0 |
| TD and learned release | 12 | 2 | 3 | 0 |

No five-move training condition won for both goals from a matched frozen state. Mixed starts gave 287–756 successful exploratory training episodes per run, compared with 0–160 from the standard start. The extra successes mainly taught behavior that failed to transfer to the five-move probe. In the brief-cue learned-release arm, two seeds scored 6/12 from the ordinary start, and the paired probe showed each was following a route to one goal.

With ten moves allowed during standard-start practice, TD plus learned release scored **24/36** on the ordinary visible-cue five-move frozen panels and **7/36** with a brief cue. The corresponding terminal-reward scores were 1/36 and 0/36, and fixed-clear TD scored 0/36 in both. Seeds 17 and 29 with learned release and visible cues completed both goals from each of the 12 matched frozen states. The brief-cue runs completed zero matched pairs. On seed 17, the ordinary visible panel scored 7/12 despite perfect paired probes, indicating sensitivity to the difference between continuous play and probes that start from the same snapshot.

```sh
python3 -m experiments.memory_gate_followup detour --seeds 17 29 59 61 67 --trials 2048 --training-steps 10 --conditions td learned
python3 -m experiments.memory_gate_followup detour --seeds 17 29 --trials 2048 --training-steps 10 --conditions learned --cues visible
python3 -m experiments.memory_gate_followup transfer --seeds 17 29 47 --trials 2048
```

The replicated visible-cue route result held on two of three fresh seeds, 61 and 67. Across all six, four learned-release brains completed both goals from every matched frozen state under visible cues, compared with zero fixed-clear TD brains. Silencing the release output dropped paired success from 12/12 to 0/12 on seeds 17, 29 and 61, while seed 67 remained at 12/12. The brief-cue condition yielded zero both-goal successes on the three fresh seeds too.

The transfer study split each 2,048-episode visible-trained brain into matched copies with another 2,048 episodes of either visible-cue or brief-cue practice. It compared fixed-clear TD, learned release, and learned release with refresh on seeds 17, 29 and 47. None of the nine original brains or 18 continued-practice copies completed both goals with a brief cue. Seed 29's learned-release brain held both visible routes through either continuation. Seed 17 lost that behavior in both continuations. The refresh variant on seed 29 acquired both visible routes after its brief-cue continuation and still needed visible cues in the probes.

In representative brief-cue traces from seeds 17 and 29, the visible-trained gate fired release on the first or second movement and the initial cue cell was silent by the next decision. Silencing release under brief cues did not recover both routes on either seed. Global release can help navigation with current observations and can also clear a cue the learner still needs. These experiments establish learned keep and release in paired report, action-driven refresh, and a causal benefit for some visible-cue routes. The general ability to retain a goal while replacing other held observations is still open.

#### Independent release of active working memories

`memory_release_scope="local"` with learned release creates a separate keep/release competition for each sensory hold pair as it grows. A hold cell must be firing for its gate to compete alongside the motors. At most 12 coactive sensory relays can form input contacts to each pair during learning. The usual reward eligibility rule teaches these contacts. The release branch inhibits only its own excitatory and inhibitory hold cells. Optional keep refresh also acts on that pair. The circuit receives spikes and reward feedback without slot names, task rules or a command to erase internal state. `local_gate_noise="gumbel"` gives the local competition an exploration distribution without the bounded noise cutoff. Frozen evaluation disables exploration and contact growth.

```sh
python3 -m experiments.selective_memory_gate --trials 1536 --revision-trials 1024
python3 -m experiments.selective_memory_gate --trials 1536 --warmup-trials 512 --revision-trials 1024
python3 -m experiments.selective_memory_gate --seeds 71 73 79 83 89 97 --trials 1536 --conditions global local-gumbel
python3 -m experiments.selective_memory_gate --seeds 71 73 79 83 89 97 --trials 1536 --warmup-trials 512 --conditions global local-gumbel
python3 -m experiments.selective_memory_gate --trials 1536 --hold-out-pair --conditions global local-gumbel
```

The environment presents one card in each of two slots and a sensory signal indicating which slot is being emptied. After making a move, the learner reports the color of the card that remains. Trials balance both slot instructions and the four color pairs. All conditions use the same 16-tick hold window. Ordinary quiet time separates trials. Frozen probes use delays 2, 4 and 7, while training uses 1–3. A selective trial starts with both cues firing, then the emptied slot's cue falls silent while the other stays active. The paired probe changes only the empty-slot signal on matching copies. A pair counts only if the learner moves, clears the requested cue, keeps the other, and gives the correct report under both signals.

| Original six seeds | Reports /144 | Selective trials /144 | Correct and selective under both signals /72 |
| --- | ---: | ---: | ---: |
| Fixed hold | 111 | 0 | 0 |
| Global learned release | 105 | 0 | 0 |
| Local release, bounded noise | 107 | 63 | 9 |
| Local release, Gumbel noise | 98 | 93 | 27 |
| Fixed hold, single-card warm-up | 84 | 0 | 0 |
| Global release, single-card warm-up | 105 | 0 | 0 |
| Local release, bounded noise, warm-up | 112 | 105 | 27 |
| Local release, Gumbel noise, warm-up | 116 | 126 | 41 |

Warm-up replaces 512 of the 1,536 discard trials with delayed single-card reports. All warmed brains reached 12/12 frozen single-card reports before discard practice. With Gumbel noise and no warm-up, original seeds 59 and 61 passed all 12 paired probes. None of the six fresh seeds passed every probe without warm-up, and they produced only 3/72 joint successes. Warm-up raised fresh joint successes to 18/72, including 12/12 on seed 79. Silencing the local release output dropped those 18 to zero. Fresh report-only totals were 105/144 for warmed local release and 95/144 for warmed global release. The no-warm-up totals were 71/144 and 108/144 respectively. The strongest result depends on the training schedule and remains seed-dependent.

Holding out one opposite-color pair during discard practice left both individual card channels familiar. Neither the global control nor the Gumbel local condition passed a held-out probe with correct selective behavior under both signals across the six tested seeds. This experiment therefore establishes flexible gating for some trained combinations, with compositional generalization still open.

**Replacement.** After discard practice without warm-up, a 1,024-trial phase places a new card in the emptied slot. In the paired probe the replacement always differs from the previous card, and matching frozen copies are asked to report each slot. Gumbel local release answered both queries correctly in 63/144 paired probes, compared with 51/144 for fixed hold and 57/144 for global release. The expected memory state, with the retained and new cards firing and the superseded card silent, occurred in 60/144 Gumbel probes. In 30/144, both that state and both correct answers occurred. Neither control produced the expected hold state. Silencing local release reduced the 30 joint successes to zero and report-only success from 63 to 51. This verifies revision in a subset of trials and leaves reliable revision across cues and seeds open.

**Detour.** The matched comparison used TD, a 32-tick hold and 2,048 episodes at ten moves per training episode. Frozen episodes still allow five moves. Training sets were either always visible or always brief. The paired visible column counts a seed only when it reached both goals from every matched frozen start. Direct brief-cue practice yielded no both-goal successes under any condition, despite several single-route policies.

```sh
python3 -m experiments.memory_gate_followup detour --seeds 17 29 47 --trials 2048 --training-steps 10 --conditions learned local local-gumbel local-gumbel-refresh
python3 -m experiments.memory_gate_followup detour --seeds 17 59 61 67 --trials 2048 --training-steps 10 --conditions local-gumbel --cues visible
```

| TD condition | Ordinary visible-cue wins /36 | Ordinary brief-cue wins /36 | Both routes after visible-cue practice /3 |
| --- | ---: | ---: | ---: |
| Global release | 24 | 7 | 2 |
| Local release, bounded noise | 6 | 18 | 1 |
| Local release, Gumbel noise | 12 | 17 | 1 |
| Local release, Gumbel noise and refresh | 23 | 11 | 2 |

After visible-cue practice, the Gumbel local brain on seed 17 also reached both goals in **12/12 matched frozen pairs with brief cues**. In its left-goal trace, it kept the goal hold active on all five moves and fired other release branches during the first four. In the right-goal trace the goal hold cleared after the first move and the brain still completed the route. Silencing the initial goal's hold-cell outputs made both cues lead right. Silencing all local release outputs made both routes fail. These controls show that the learned circuit used retained goal activity for the left route and depended on local release to complete the paired probe.

None of the three fresh seeds replicated both brief-cue routes. Seeds 59 and 61 acquired both routes with the cue visible and failed the matched brief-cue probe. On the positive seed, ordinary brief-cue evaluation scored 6/12, all on the left. Adding 4, 16 or 36 quiet ticks between episodes gave 7/12 each time, with one left win and six right wins. Every condition used the same five-move budget and advanced time through the ordinary interface. The matched result supports cue-dependent behavior in the training snapshot and leaves reliable continuous navigation open.

### Dungeon: temporal-difference learning and novelty

**Question.** Can the brain find the torch and win the dungeon? Winning from
the courtyard needs a six-step chain within ten moves: take the red key,
move east, take the torch, unlock, move east, open. The only feedback is +1
for treasure, otherwise -1 at the end.

On the dungeon stage alone (three seeds × 512 episodes) the integrated
default took the torch in 0.26 of episodes, versus 0.35 for a random policy,
and won 1 of 1,536. It did not improve with training. The previous default
won 3 of 1,536; random won 0.

**Mechanism 1: temporal-difference value learning** (`reward_td=True`,
opt-in).

- At each learning decision, the reward cells' incoming drive from the
  active sources, `min(1, Σ weights)` per valence, gives a graded value of
  the new state.
- The TD error `intrinsic + γ·V(now) − V(previous decision)` teaches the
  actor through its existing long-lived tags. It teaches the critic through
  a snapshot of the previous decision's source traces, so the new state's
  cells do not take credit for the old state's error.
- An observed outcome closes the chain with `r − V(last decision)`, and the
  outcome consumes it. Episode labels are not used.

**Mechanism 2: novelty curiosity** (`novelty_gain=κ`, opt-in, requires TD).
Each sensory feature relay habituates, with novelty `1 / (1 + exposures/5)`.
The most novel active feature adds `κ × novelty` as intrinsic reward inside
the TD error. With `novelty_value=False` it teaches only the actor.

**Discounting bias.** With γ = 0.9 the critic correctly learned that every
state leads to failure (value about -0.52), but each step then produced a
uniform positive error, `0.9·(−0.52) + 0.52 ≈ +0.05`. That reinforced
whatever was done, and the policy collapsed onto one action ("west" in
3,542 of about 3,800 decisions). Every chain is closed by an observed
outcome, so undiscounted TD (γ = 1, the default `td_discount`) is
appropriate here and removed the collapse.

**Results**, 3,072 episodes on the dungeon stage's three training starts,
then the strict frozen panel: a deterministic greedy policy, unfamiliar
scenery, 30 episodes from three starts.

| Condition | Seeds that learned | Wins per 1,024 episodes (learners) | Frozen panel |
| --- | --- | --- | --- |
| integrated default (no TD) | 0/6 | 0–2 | 0/30 on all six seeds |
| **TD** | **2/6** (29, 59) | 5 → 71 → 173 and 5 → 103 → 185 | **10/30** on both learners; 0 elsewhere |
| TD + novelty in value (κ 0.5 or 1.0) | 0/3 each | early deep exploration, then collapse | 0/30 |
| TD + actor-only novelty (κ 0.5 or 1.0) | 0/3 each | no collapse, no wins | 0/30 |

On the TD learners, door opening rose from 0.05–0.06 to 0.28–0.29 and vault
entry from about 0.02 to 0.26–0.27. Non-learning TD seeds still increased
torch-taking; for example seed 67 rose from 0.26 to 0.59. TD also left the
simple task intact, at 47–48/48 in every regime with the integrated
defaults.

**Frozen behaviour by start**, for both learning seeds:

| Start | Frozen wins | Typical policy |
| --- | --- | --- |
| courtyard | **10/10** | take (red key) → east → unlock → take (torch) → east → open |
| hallway with a blue key | 0/10 | repeats `unlock` with the wrong key |
| garden with a blue key | 0/10 | repeats `unlock` |

From the courtyard the learners execute the optimal six-step plan
perfectly. From the blue-key starts they learned "in the hallway, unlock"
without conditioning on the key's colour. Those starts need seven- or
eight-step chains (go back west and take the red key) that were rarely, if
ever, completed during training.

**Novelty findings.** With novelty in the value, the critic came to expect
the bonus. Once states habituated, the vanished bonus produced negative
errors that suppressed exploration: torch-taking fell to 0.03–0.05.
Actor-only novelty avoided that collapse but still did not lead to the door
and vault. Simple feature novelty is not useful curiosity here; something
closer to learning progress or prediction error about action consequences
may be needed.

**Can the architecture learn the key distinction? (scratch harness, seeds
29 and 59).** After the 3,072 mixed episodes, each learner continued with TD
for 2,048 episodes, either from the blue-key starts only or, as a control,
with the same mixed starts. Frozen wins per start, out of 10:

| Seed / continuation | Courtyard | Hallway + blue | Garden + blue | First action in hallway, red / blue key |
| --- | --- | --- | --- | --- |
| 29 / blue only | **0** (was 10) | 0 | 0 | unlock / unlock |
| 29 / mixed control | 10 | 0 | 0 | unlock / unlock |
| 59 / blue only | **0** (was 10) | **10** | 0 | unlock / **take** |
| 59 / mixed control | 10 | 0 | 0 | unlock / unlock |

During blue-only training, seed 59's hallway-plus-blue wins rose from 22 to
95, 124 and 128 per 512 episodes, and `unlock` with the blue key fell from
80% to 11% of hallway decisions. Seed 29 improved slowly, from 3 to 19 wins
per 512 episodes, with west rising from 2% to 11%. With mixed continuation,
blue-start wins stayed at 1–10 per 512: frequent courtyard successes keep
reinforcing "hallway → unlock" regardless of key.

So the architecture can learn the distinction given focused experience,
which the natural mix does not provide. But learning it **catastrophically
overwrote the courtyard plan** on both seeds. Seed 59's frozen traces after
blue-only training show why:

- From the hallway with the blue key, it takes the torch, goes west, takes
  the red key, then east, unlock, east, open.
- From the courtyard, it repeats `take` indefinitely.

The new route reinforced "torch not held → take" in the hallway. In the
courtyard that single-feature association, together with `room:courtyard`,
keeps voting for `take`. The contexts are not adequately separated.

Both failures, `unlock` with the wrong key and `take` after the key is held,
are repetitions of an action that no longer changes the observed state. This
motivates a general *frustration/surprise* mechanism: when an action's
expected consequence does not occur, the brain should temporarily reduce
confidence in its current preference and attend to features that
distinguish the situation. It was implemented next, and it did not help
(see below).

**Frustration (opt-in, negative result).** `frustration_gain` (requires
`reward_td`) keeps, for each contact that drove a learning decision, a slow
expectation of its TD error (an EMA with rate 0.1). When a step falls short of
that expectation, the contact's effective weight is temporarily suppressed:
by the shortfall times the gain, capped at 0.9, decaying by
`frustration_decay` per tick, and halved again after a step that meets the
expectation. A shortfall also offers the conjunction growth rule an error
signal. Nothing in it refers to rooms, keys or actions.

The test used the same 3,072-episode mixed-start dungeon and six seeds as the
TD-only condition:

| Condition | Seeds learning the courtyard plan | Wins per 1,024 episodes, last block (courtyard/hall-blue/garden-blue) | Frozen panel | Repeats without state change | Conjunctions |
|---|---|---|---|---|---|
| TD | 29, 59 | 170–183 / 1–3 / 0 on learners | 10/30 on learners (courtyard 10/10, blue 0) | 0.16–0.48 | 109–136 on learners |
| TD + frustration, decay 0.95 | none | seed 59 only: 20 / 4 / 0 | 0/30 on every seed | 0.16–0.33 | 0–9 |
| TD + frustration, decay 0.8 | none | 0–127 / 0–4 / 0–1 | 0/30 on every seed | 0.15–0.38 | 0–26 |

Frustration made behaviour more varied and slightly reduced looping. With the
brief variant, training wins rose on some seeds (seed 17: 29 → 127). But no
seed formed a habit that survived frozen greedy evaluation, and both previous
learners lost their courtyard plan. The likely cause, which is a hypothesis
and not traced at the spike level, is that while TD values are still forming,
ordinary non-improving steps count as shortfalls against early lucky
expectations. The suppression then acts as exploration noise on exactly the
contacts that TD is strengthening, and it also starves the outcome-based
conjunction statistic. Suppressing an action preference is not the same as
attending to the features that distinguish the situation. That second half,
attention to discriminating features, is still missing. Frustration remains
opt-in and off by default.

**Interpretation.** Temporal-difference bootstrapping is the mechanism that
turns rare successes into a learned multi-step plan. It does so only when
early exploration happens to produce a few wins, which occurred on two of six
seeds. TD and novelty remain opt-in; they have not been evaluated across the
whole curriculum, whose dungeon stage is only 128–512 episodes long.

#### Follow-up on frustration and sensory conjunctions

The follow-up asks whether TD shortfalls can help the brain learn distinct
actions for different sensory contexts. It compares TD alone, the original
suppression rule with decay 0.8, and two alternatives that send the shortfall
to the existing conjunction-growth mechanism.

- `frustration_mode="growth"` applies the shortfall uniformly to sensory
  pairs that fired before the preceding action.
- `frustration_mode="attention"` scales each pair's signal by the difference
  between the two relays' contributions to the winning motor. Each current
  is normalized by the strongest active sensory relay's current. This
  favors pairing a weakly represented feature with a stronger contributor.

Both alternatives use gain 1.0 and leave motor transmission unsuppressed.
They average shortfalls, including zero shortfalls on steps that met
expectations, in a separate statistic from terminal outcome errors. The
average uses a rate of 0.2 and can grow a cell after at least eight
co-activations and a score of 0.025. The conjunction cell spikes only when
both parent sensors fire. Its motor weights learn through ordinary reward
credit. Pair growth uses spikes and contact currents, so the experiment
provides no designated key, room or torch pairs.

```sh
python3 -m experiments.dungeon_frustration --seeds 17 29 59 --jobs 4
python3 -m experiments.dungeon_frustration --seeds 47 61 67 --conditions td growth --jobs 4
```

Each condition receives 3,072 interleaved starts through the existing
dungeon environment and a frozen 30-episode panel with unseen scenery.
All conditions use the full curriculum's motor groups and integrated
reward configuration. The per-episode scenery seed is the brain seed plus
1,009 plus the zero-based episode index. The frozen panel uses the brain
seed plus 2,404. This setup did not reproduce the historical TD scores for
seeds 29 and 59, so conclusions use the fresh matched controls.

Pilot results for seeds 17, 29 and 59. Each start has 30 frozen trials
across the three seeds. The repeated-move fraction in the last training
block counts successive identical actions that both left the scene unchanged.

| Condition | Seeds winning from the frozen courtyard | Frozen courtyard / hall-blue / garden-blue | Repeated-move fraction | Total conjunctions (from shortfalls) |
| --- | --- | --- | --- | --- |
| TD | none | 0 / 0 / 0 | 0.22–0.30 | 3–33 (0) |
| TD + suppression | none | 0 / 0 / 0 | 0.13–0.21 | 0–6 (shared statistic) |
| TD + uniform growth | 17, 29, 59 | 30 / 0 / 0 | 0.29–0.34 | 367–382 (365–377) |
| TD + attention-weighted growth | 29, 59 | 20 / 0 / 0 | 0.24–0.35 | 26–316 (23–210) |

All untrained frozen probes scored zero. In the last 1,024 training
episodes, uniform growth won 173–218 times from the courtyard and 2–32
times from the hallway with the blue key. The blue-key wins were confined
to exploratory training. Suppression reduced repeats. Uniform growth
increased repeats on two seeds and still acquired the courtyard route on
all three.

The confirmation used seeds 47, 61 and 67 and repeated TD alone and
uniform growth. Both conditions scored 10/10 from the courtyard on 47 and
61, and 0/10 on 67. In the final training block, courtyard wins on
47 and 61 rose from 179 and 150 with TD to 188 and 211 with growth.
Seed 67 grew 298 conjunctions and never won in training. Across all six
seeds, TD learned the courtyard route on **2/6** and uniform growth on
**5/6**. The confirmation added no new frozen courtyard learners relative
to TD. Every frozen blue-key probe failed under both conditions.

The new growth rule adds capacity. Its gains are consistent with useful
conjunction activity, with changed exploration during training, or with
both. Attention weighting reduced the number of recruited cells at this
gain, so this comparison does not isolate pair selection from network
size. The courtyard routes survived unfamiliar scenery. This study
started with untrained brains. Retention of previously acquired skills and
transfer to a different lock rule remain open.

Next experiments

- Ablate the shortfall-grown cells on frozen copies to check whether they
  still contribute to the learned courtyard route.
- Compare uniform and attention-weighted recruitment at matched cell
  counts to test the effect of pair selection.
- Test whether focused blue-key training after courtyard acquisition can
  teach the longer routes while retaining the courtyard route. Learned
  predictions of sensory consequences could provide a more direct signal
  when an action stalls.
- Evaluate TD in the full curriculum.

### CPU scaling and GPU decision

```sh
python3 -m experiments.neural_scaling --features 32 128 512 2048 --ticks 256
```

One seed-17 Python 3.14.7 run on the current CPU gave the following full-system
sizes and approximate throughput. Growth presents raw observations in batches
of 16; the timed workload interleaves observations and quiet ticks, followed
by 256 quiet learning ticks. Memory is traced Python allocation immediately
after growth, not process RSS, GPU allocation or the later lifetime peak.
These small single-run timings are workload-dependent, not scaling guarantees.

| Raw features | Neurons | Synapses | Allocated Python MiB | Active ticks/s | Quiet ticks/s |
| --- | --- | --- | --- | --- | --- |
| 32 | 113 | 1,405 | 1.0 | 19,100 | 16,400 |
| 128 | 425 | 5,917 | 4.0 | 6,400 | 3,900 |
| 512 | 1,673 | 23,965 | 16.6 | 1,760 | 890 |
| 2,048 | 6,665 | 96,157 | 67.0 | 244 | 183 |

Each full run recorded 14 internal replay ticks across the timed workloads.
At 2,048 features the associative-only comparison had 4,356 neurons and
42,939 synapses, approximately 20.7 MiB and 19,400 active ticks/s. These are
different architectures and activity loads, not a controlled neuron-count
effect. A separate 512-feature/1,024-quiet-tick `cProfile` run identified
propagation, temporal plasticity and neural reward eligibility as major
Python hotspots.

**Keep CPU as the reference for now.** A larger network is affordable for
research, but the full model's Python object/dictionary operations already
limit throughput. A GPU is not a drop-in acceleration: first establish an
array-backed sparse/event implementation and equivalent spike/learning
behavior on matched controls. Then benchmark larger populations and parallel
seeds before choosing CPU vectorization, GPU or both. No GPU backend or new
dependency has been added, and size alone does not remedy the observed
learning/credit/assembly limitations.

## Experimental activity tags and local context

The optional `context_mode` on `SpikingLattice` and `SpikingBrain` defaults to
`off`. Other modes independently enable short-lived tags, graded transmission
modulation and graded plasticity modulation; `full` enables all three. Tags
mark transmission or simultaneous pre/post firing, not proof of causation.
They decay with lattice ticks, including while context modulation is disabled.
The captured local sample is blended toward current activity as the tag ages;
an old tag therefore cannot indefinitely substitute an obsolete context.
A separately decaying per-neuron activity trace
provides a local sample, and successful local updates learn one bounded scalar
preference per synapse. Long-term efficacy remains in the existing stable
weight. Both context modulation and tag modulation retain a positive floor:
an absent or expired tag scales eligible plasticity to 0.25 rather than
disabling it. Transmission remains available.

This is a prototype, not a demonstrated solution to context-dependent
learning. In particular, a scalar average of source and target activity can
alias unrelated histories. The ordinary shared sensorimotor topology does not
by itself provide learned recurrent context, and its decision sensing normally
resets spikes and membrane activity. No task or environment label is supplied
to the mechanism. Its state is created on active plastic connections, and the
sparse shared tick visits active/pending nodes rather than scanning all
synapses. Resetting context invalidates the slow local trace, but a true
activity ablation must also reset spikes and membrane state. Preferences and
long-term weights are not erased by either reset.

Context-modulated stable-weight contradiction accumulates graded local
similarity evidence before repeated negative feedback can weaken a stable
connection. This permits revision but does not prove that the scalar reliably
recognizes unfamiliar situations. A small nonzero evidence floor also permits
sufficiently repeated unfamiliar contradictions to revise stable efficacy.
The prototype still has a hard threshold: stable contradiction is held at zero
until its evidence threshold is reached. This is a limitation relative to the
desired consistently graded modulation, not evidence that requirement has
been fulfilled.
Connections without a learned preference
retain the original repeated-contradiction behavior instead of becoming immune.
In the contextual temporal-reservoir
normalization mode, stable weights are not reduced just to meet the outgoing
budget: the effective budget is the greater of the configured budget and the
sum of stable weights, so it can exceed the configured budget. The original
normalization is unchanged when contextual plasticity is off.

For observed actions, experimental modes add a motor-suppressed tick to tag
the witnessed transmission; the `off` mode does not. Thus observation-heavy
comparisons have different tick counts and cannot isolate context alone.

### Fixed-neuron controls

`python3 -m experiments.context_fixed_budget --seeds 17 29 47 --trials 512`
compares all eight modes, including separate tag, transmission and plasticity
ablations, on matched initialization and training schedules. Every brain
starts with 424 nodes: all single and pair channels of the declared synthetic
sensory vocabulary are preallocated, irrespective of rewards or test
examples. The encoder's pair channels, action competition, exploration,
consolidation schedule, rewards and evaluation are external scaffolding. No
task IDs or context vectors enter the brain. The probe asserts that the node
count remains fixed.

The first environment rewards a raw shade, the second has unfamiliar detail
values but the same shade/action relation, and the third rewards a different
raw pattern. The second is evaluated before any experience there; test
details are disjoint from all training details. Sequential and interleaved
schedules have matching task budgets. The third environment presents the same
observable distribution as the first with potentially conflicting rewards;
without informative history its rule is not always identifiable. Reversal
flips the shade/action relation on the same observations. A separate temporal
probe asks for different actions after two preceding sensory events followed
by an identical query, with and without clearing all transient state before
the query. Frozen probes use copies; resetting context per independent trial
avoids carrying evaluation order into the main scores. The logged
`context_carried` ablation instead allows that carryover.

The fixed probe reports action accuracy, early acquisition, changed synaptic
weights, relay-population Jaccard overlap, elapsed wall time and peak Python
allocations from `tracemalloc`. The peak includes probe copies and is not
resident memory; runtime is sensitive to concurrent load. Population overlap
includes the externally designed encoder and should not be interpreted as
emergent semantic organisation.

With seeds 17, 29 and 47, the untrained second-environment scores were
13/16, 10/16 and 9/16. After first-environment training, every mode scored
16/16 there **before** second-environment training: limited transfer of the
shared shade association to unseen details, not evidence of broad transfer.
The first-environment random control scored 7/16, 9/16 and 6/16; all modes
reached 16/16 on its held-out probe by the first 64 training trials.

After sequential training on the unfamiliar pattern rule, all modes scored
8/16 on the earlier shade rule and 16/16 on the pattern rule. After matched
interleaved training, the three-seed scores were:

| Mode | Earlier shade rule | Unfamiliar pattern rule |
| --- | --- | --- |
| Off | 16, 8, 8 | 8, 16, 16 |
| Tags | 16, 8, 8 | 8, 16, 16 |
| Transmission | 16, 10, 8 | 8, 14, 16 |
| Plasticity | 16, 16, 16 | 8, 8, 8 |
| Combined | 16, 16, 16 | 8, 8, 8 |
| Tags + transmission | 16, 10, 8 | 8, 14, 16 |
| Tags + plasticity | 16, 16, 16 | 8, 8, 8 |
| Full | 16, 16, 16 | 8, 8, 8 |

These are out of 16 for each seed. Retaining the earlier policy at the expense
of the conflicting new one is not successful contextual differentiation.
After 512 reversal trials, all modes scored 16/16 on the reversed rule, so
revision remained possible in this simple test. Before temporal training, seed
17 scored 14/32 and seeds 29 and 47 scored 16/32 in every mode. After training,
all modes scored 16/32 both with and without the transient-state reset,
equivalent to a fixed action: learned temporal context was not demonstrated. In full mode,
disabling transmission modulation at evaluation did not change the reported
earlier-rule score, and carrying context across evaluation trials also left
that score unchanged.

Between 56 and 57 plastic weights changed after initial shade training, and
93 to 96 after the subsequent training phases. The mean relay Jaccard overlap
was 0.300 within shade classes and 0.162 across them for all runs; this is
largely determined by the common sensory encoding. Traced Python peak memory
was 2.83-3.02 MiB in baseline runs and 3.12-3.19 MiB with experimental modes;
whole-run times were 1.43-1.61 and 1.71-2.28 seconds respectively, while
another lifetime experiment was running. The measurements include probes and copies; timings depend on machine load and
peaks are not just per-synapse storage. This small, synthetic experiment and three development
seeds do not establish a general benefit.

### Observation-only transfer to interactive choice

`python3 -m experiments.observation_transfer --seeds 17 --source-repeats 36 --target-repeats 8`
uses one organically growing `SpikingBrain` per condition. It observes 144
balanced key attempts and their outcomes without making decisions or assigning
direct motor credit, then trains interactive key choices in a separate plaque
environment. The environments share sigil marks and action menus; only the
aligned condition uses the same mark-to-key relation. The mismatched control
uses the same observation schedule with the accepted keys swapped, while the
fresh control receives no source observations. No signal identifies a relation
between environments. This tests direct key choice, not inspection.

On seed 17, fresh, aligned and mismatched conditions all scored 32/64 before
target training; removing shared marks from the aligned probe also scored
32/64. After 64 target trials, all three scored 60/64. Node counts grew from
five initially to 2,065 in the fresh condition and 2,389 in the aligned and
mismatched conditions. This single-seed run shows no observation-transfer
advantage: subsequent improvement is target practice, not transfer. The
benchmark criteria are unchanged; its focused unit test checks report/control
structure and does not require the aligned score to exceed the mismatched
score.

Earlier six-seed results below are **historical**. They used fixed-hashed
brains and direct observed-action credit, which the current observation-only
protocol no longer uses; they cannot be reproduced from this branch and are
not evidence of current transfer.

| Historical target attempts before frozen test | Fresh /64 | Aligned source /64 | Mismatched source /64 |
|---|---|---|---|
| 0 | 16, 23, 8, 10, 28, 14 | 64, 64, 64, 64, 64, 64 | 0, 0, 0, 0, 0, 0 |
| 16 | 64, 46, 32, 56, 64, 64 | 64, 64, 64, 64, 64, 64 | 0, 0, 0, 0, 0, 0 |
| 64 | 64, 64, 64, 64, 64, 64 | 64, 64, 64, 64, 64, 64 | 17, 31, 6, 0, 7, 15 |
| 256 | 64, 64, 64, 64, 64, 64 | 64, 64, 64, 64, 64, 64 | 64, 64, 64, 64, 64, 64 |

Those old entries were seeds 17, 29, 47, 59, 61 and 67. Their apparent
alignment advantage is not a result of the current experiment. The source and
target used recurring marks, externally constructed sensory channels and
distinctive sigils, so even those data did not establish general transfer to
new symbols, rules, recurrence, geometry or contextual inference.

`python3 -m experiments.context_crosslink` separately predefines generic
nearest-neighbour connectivity among *all existing relays*, then uses ordinary
lattice coactivity learning to train A+B and B+C sensory patterns. It compares
untrained and unpaired controls, A+B alone, and removal of B-to-C links. The
same 424 nodes are used, and training has matched per-pattern exposure and
tick counts. The local topology and tested sensory patterns are designed
experimental scaffolding; this is not yet a recurrent-context mechanism in the
normal shared-brain lifecycle.

On seeds 17, 29 and 47, all six main modes produced the same cross-linking
result: A alone evoked B and C after A+B and B+C training; neither untrained
nor unpaired exposure did so. A+B alone evoked B but not C, and cutting B-to-C
links removed C's response. C evoked A and B, while unrelated D evoked none.
This tests local spike propagation through learned associations, not temporal
context or transfer between environments. Its relay topology is deterministic
and identical across seeds, so the three seeds are not independent wiring
replications. Same-tick coactivity initially failed in tag modes because
existing links lacked a tag; the shared tick now tags these contacts.

Next experiments should integrate and test a general local recurrent
connectivity mechanism on the existing shared neurons, rather than assuming
the scalar trace is recurrent context. They should use histories that make
different outcomes observable, held-out rules and independent wiring seeds,
and compare context-reset, tag and modulation ablations. The observation-path
extra-tick confound and the dynamically growing, engineered-reservoir lifetime
control also need fixed-budget alternatives. Continue the separate task
integration before considering historical controllers obsolete.

### Supplementary longer lifetime comparison

For each of `off`, `tags`, `transmission`, `plasticity`, `combined` and `full`,
the lifetime runner used seeds 17, 29 and 47 with 1,000 crossing trials, 2,000
temporal trials, 200 playground rounds, 1,000 trials each for matching and
delayed matching, and 200 crossing refresh trials. It also ran isolated-brain
controls. After refresh, the shared-brain frozen scores were:

| Mode | Crossing, out of 64 | Matching, out of 64 | Temporal, out of 48 |
| --- | --- | --- | --- |
| Off | 62, 61, 60 | 37, 31, 47 | 48, 48, 48 |
| Tags | 63, 61, 59 | 38, 30, 44 | 48, 48, 48 |
| Transmission | 62, 59, 60 | 38, 30, 45 | 47, 48, 47 |
| Plasticity | 63, 61, 60 | 38, 30, 47 | 48, 48, 48 |
| Combined | 64, 58, 60 | 36, 30, 45 | 48, 48, 48 |
| Full | 63, 60, 60 | 39, 30, 45 | 48, 48, 48 |

Values are in seed order. After initial crossing training the shared scores
were 64, 64 and 62-63 out of 64, so some crossing performance was lost later.
The delayed-matching first-value sensitivity was 0/12 in every shared run
except `full` seed 17, which was 1/12; successful delayed matching was not
established. The full-mode social vault scores after refresh were 18/36, 0/36
and 1/36, versus 12/36 on each seed with context off. This small, confounded
comparison does not establish a general social improvement.

The temporal result depends on the engineered 48-cell reservoir: cutting both
its input and recurrent links after playground reduced temporal performance
to 24/48 in every shared run. The same trained histories are repeated during
the probe. This is not evidence that the new local activity trace learned
temporal context. The lifetime setup dynamically grows sensory channels and
attaches two task-associated reservoirs; shared final counts ranged from
3,424 to 3,668 neurons. Those counts and observed tick counts vary with
experience, so this is not the fixed-neuron, perfectly matched control.
Experimental modes add the observational tick described above. Frozen
evaluation copies preserve slow activity between trials, so order may also
affect these scores.

For each mode's entire six-run process (three shared and three isolated),
wall time and peak resident memory were respectively: off 66.86 s/183 MiB,
tags 93.34 s/277 MiB, transmission 101.40 s/271 MiB, plasticity 93.72 s/276
MiB, combined 100.70 s/269 MiB and full 100.87 s/274 MiB. These process
peaks include evaluation copies, dynamic networks and the other experiment
infrastructure; runtime also reflects concurrent system load. They are not a
per-synapse memory measurement.

### Continuous-sensing diagnostic

`python3 -m experiments.context_fixed_budget --seeds 17 29 47 --modes off full --trials 512 --continuous-temporal`
keeps transient activity between the temporal cue and query without adding
neurons or wiring. On all three seeds, both modes scored 0/32 before and after
training; resetting activity before the query gave 14/32, 16/32 and 16/32.
For seed 17 before training, all 32 queries were quiet, and a motor fired
during the intervening sensing ticks on every trial. This is a confounded
failure of the naive continuous control, not a recurrent-context ablation or
evidence that continuous activity is inherently unsuitable. The existing
shared topology lacks learned relay recurrence, and normal sensing resets
activity. Motor suppression, generic local recurrent wiring, and lifecycle
learning would need a coherent design and independent fixed-budget controls;
none is claimed here.

### Local recurrence on existing relays

`python3 -m experiments.context_recurrent --seeds 17 29 47 --modes off full --trials 512 --rate 0.1`
compares a fixed 424-node network with and without generic nearest-neighbour
candidate links between its existing sensory relays. Motor outputs are
suppressed while the cue and query are presented; local lattice learning runs
on the sensing ticks in both conditions. This also decays existing relay-to-motor
weights, so it is not an isolated change to recurrence. The topology follows
preallocation order and is the same across seeds. It is an experiment, not
integration into the ordinary lifecycle.

The no-recurrence control scored 16/32 on every seed and mode. With candidate
recurrence, seven relay links formed in each run, but seeds 17 and 29 made no
decision on all 32 queries; seed 47 scored 16/32. Resetting activity before
the query gave 16/32 in all cases. With rate 0.25, the same outcomes occurred
in the `off` mode. On seed 17, tracing the learned network showed the cue
activated the query relay before query sensing finished; that relay was then
refractory when its sensory input arrived. These results identify one failure
mode, not a proof that all local recurrence fails.

Repeating the same experiment with `--relay-refractory 0` removes relay
refractoriness uniformly in both recurrence conditions. This avoids the
quiet queries on seeds 17 and 29, but every seed and mode still scores 16/32
with or without recurrence and with or without the query reset. The change
isolates one timing symptom, not a learned temporal representation; it is
only an experimental control and does not change ordinary neurons.

### Learned relay self-excitation

The opt-in `SpikingBrain(..., recurrent_context=True)` gives each existing
shared sensory relay a candidate self-link, without adding neurons or
task-specific wiring. Local coactivity can create and strengthen that link;
when a recently active relay falls silent, its labile self-efficacy decays.
The relays also use a uniformly lower threshold, zero refractory ticks and
adaptation. Sensing retains transient activity, suppresses all motor groups,
and enables local lattice learning during training. These changes are a
bundle, not a controlled test of self-excitation alone. Self-links are
labile rather than consolidated by the ordinary reward-credit sleep path.
Evaluation freezes learning, and independent delayed-game episodes reset
transient activity at their boundaries. Other lattice ticks still follow
their callers' existing learning flags; motor-decision ticks do not enable
this local learning.

`python3 -m experiments.context_autapse --seeds 17 29 47 59 61 67 --modes off tags transmission plasticity combined full --trials 1024`
compares the integrated option with a control using the same intrinsic relay
settings and sensing lifecycle but no candidate self-links. Each uses 424
nodes, the same initialization and trial sequences, and frozen probes. The
task presents one of two cues followed by a common query. Evaluation uses
delays 0-4 and 8; training uses randomly selected delays 0-3. It resets
transient state and context at each trial boundary, and also tests resetting
them immediately before the query or removing learned self-links. This is a
small, designed sensory vocabulary and task, not a general memory test.

All six no-recurrence controls scored 16/32 after training in every mode.
With self-excitation and `off`, `tags`, or `plasticity`, all six reached
32/32 after 64 trials and retained 32/32 at delays 0-4; delay 8, query
reset, and self-link removal each reduced all scores to 16/32. The two
query-time firing populations overlapped by 0.5 Jaccard at delay 0. Four
self-links formed and 12 plastic weights changed in each run. After 256
reversal trials each reached 32/32 on the reversed rule, with 0/32 on the
old rule after 1,024 reversal trials. Random controls scored 21, 12, 13,
19, 18 and 16/32. These observations support short-lived neural activity
and revision on this task, not retention of incompatible mappings.

Transmission modulation weakened the effect: with `transmission`,
`combined`, or `full`, only two of six seeds scored 32/32 after 1,024
training trials, all fell to 16/32 at delay 2, and all scored 16/32 after
1,024 reversal trials. Each self-excitation run took approximately 1.5-2.6
seconds on average across seeds depending on mode, with mean traced peaks
4.92-5.16 MiB including probe copies. Wall times may include concurrent load
and are not a controlled performance comparison. The mechanism stays
experimental; this synthetic success does not establish a benefit for
unfamiliar tasks or a long shared lifetime.

For the sequential/interleaved fixed-budget protocol above, adding
`--recurrent-context` resets transient activity between independent examples,
but preserves it between cue and query in the temporal probe. With 512 trials
and seeds 17, 29 and 47, the optional recurrence did not improve the
conflicting-rule retention/acquisition trade-off: sequential old/new scores
were 8/16 and 16/16 in both `off` and `full`, exactly as without it.
Interleaved scores were 16/8, 8/16, 8/16 in `off` and 16/8 in all three
`full` runs, again matching the baseline. Transfer to unseen details and
simple reversal remained 16/16 in all conditions. The separate temporal probe
improved from 16/32 without recurrence to 32/32 with it; resetting before
the query reduced it to 16/32. The within/across-shade population overlap
remained 0.300/0.162 for every condition. The recurrent variant changed
142-145 weights by the end, compared with 93-96 without recurrence; this
includes newly formed self-links. These are designed synthetic observations,
and their conflicting rules have no distinguishing input on a single example.

`python3 -m experiments.context_door_recurrence --seeds 17 29 47 --modes off full`
tests a separate delayed-door environment from a fresh 423-node fixed-sensory
brain, with 96 practice and 32 reversal visits. Its frozen probe has 48
held-out trials per door. Resetting both recurrent activity and local context
after the sign and delay but before the choice provides an independent
ablation. The signs, rewards, trial boundaries, motor translation and hashed
sensory encoding are external; the brain is not given the hidden door label.

For seeds 17, 29 and 47 in `off` mode, frozen trained door-0/door-1 scores
with recurrence were 33/39, 23/43 and 20/43, versus 36/12, 24/24 and
12/36 without recurrence. Resetting before the choice changed the recurrent
scores to 36/12, 20/28 and 20/28. After reversal, recurrent scores on the
changed/unchanged doors were 0/46, 0/48 and 5/42; the mechanism failed to
revise the changed door in these runs. With `full` modulation, trained
recurrent scores were 34/16, 28/19 and 11/38 and reset scores were 32/16,
28/20 and 12/36, so the temporal benefit was not reproduced. Random door
scores were 10/15, 12/13 and 16/15. Traced peaks with recurrence were
21.21-25.63 MiB versus 9.22-11.54 MiB for baseline, including frozen copies.
The runs overlapped other work and timing is not a controlled comparison.
This is encouraging cue-dependent performance only before reversal in `off`
mode, not a demonstration of flexible contextual learning.

### Fixed sensory encoding

`python3 -m experiments.fixed_sensory_budget --seeds 17 29 47 --trials 512`
compares the preallocated vocabulary control against an opt-in
`FixedSensoryBrain`: a shared `SpikingBrain` that deterministically hashes each
raw singleton and pair into 210 existing sensor channels plus a bias channel.
Both use 424 nodes and the same physical initialization, seeds and budgets;
the different mappings change which physical neurons represent the inputs.
No feature is selected using outcomes. This bounds sensory growth, but distinct
observations can collide: the 210 non-bias singleton/pair keys in the
synthetic vocabulary occupy only 135 channels. The hashing is external sensory
infrastructure, not a learned representation.

On all three seeds, both encodings reached 16/16 after 64 initial training
trials and transferred that shade association to unseen details at 16/16.
After sequential conflicting-pattern training, both scored 8/16 on the old
shade rule and 16/16 on the new rule. Under interleaving, hashed old/new
scores were 14/10, 10/14 and 9/15 out of 16, versus 16/8, 8/16 and 8/16
for the vocabulary control. Both reached 16/16 on a simple reversed rule.
These small tasks do not establish contextual differentiation; the conflicting
rules are not identifiable from a single observation. Across these runs,
whole-run times were 1.02-1.27 seconds for hashed and 1.08-1.19 seconds for
the vocabulary control, with traced peaks of 1.84-1.87 and 1.80-1.93 MiB,
respectively. Peaks include copies and wall time reflects machine load.

### Organic growth and retention boundary

Ordinary `SpikingBrain` organically adds sensory singleton/pair channels as
observations arrive; it has no fixed neuron budget. This is distinct from the
fixed-size `FixedSensoryBrain` control above. Reward updates retain a
labile-weight floor of 0.012; resetting activity does not erase labile or
stable weights, reward-prediction state, or context state. Default
`SpikingBrain.sleep()` remains non-compacting and returns its original `None`
result. An experimental opt-in `sleep(compact=True, ...)` can retire a bounded
number of weak, locally inactive sensory channels together with their relay
copies. It uses local spike age and outgoing efficacy, not task scores or
environment answers, and cleans related aliases and sparse state. Retired
coordinates are not reused. Fixed/custom encoders without a regrowth contract
reject retirement before sleep; ordinary subclass sleep remains supported.

This is intentionally lossy channel retirement, not established safe
compaction. A disconnected-node upper-bound check and membrane quiescence do
not prove that a node contains no knowledge; a recurrent-context test also
shows sleep can clear `pending` while context activity remains. The default
non-compacting audit stays at 44 nodes. Even exact receptor retirement needs
coordinated cleanup of sparse and eligibility maps, and any deletion can
discard weak or quiet state.

#### Organic growth and frozen-retention audit

Run `python3 -m experiments.organic_sleep_audit --seeds 1 2 3`. Each seed uses
160 scalar-reward choices to grow from 4 to 12 neurons, followed by 16
unrewarded novel sensory observations that grow the brain to 44 nodes. The
matched control uses ordinary non-compacting sleep; the experimental
condition requests retirement with `max_weight=0.13`, `min_idle_ticks=30`
and `max_channels=8`. It retires the eight novel singleton channels
`novel:0`–`novel:7`, each with its sensory node and relay (16 neurons total),
leaving 28 nodes. The conservative `max_weight=0.04` setting removes zero
channels in this study.

| Seed | Nodes before/after opt-in sleep | Familiar control / compacted | Novel-combination control / compacted | After 160 matched relearning choices |
| --- | ---: | ---: | ---: | ---: |
| 1 | 44 → 28 | 40/40 · 40/40 | 40/40 · 40/40 | 40/40 · 40/40 |
| 2 | 44 → 28 | 40/40 · 40/40 | 40/40 · 40/40 | 40/40 · 40/40 |
| 3 | 44 → 28 | 40/40 · 40/40 | 40/40 · 40/40 | 40/40 · 40/40 |

The familiar/combinations results match the non-compacting control in these
small 40-probe tests. Novelty re-exposure regrows the compacted brains to 44
nodes. After 160 further scalar-reward lessons, both compacted and control
conditions score 40/40; this fixed-budget relearning check does not measure a
learning curve or establish that the retired features were redundant. The
novel-combination probes reuse familiar cues with unrewarded novel features;
they do not test unseen rules or transfer, and retired novelty can be ignored
while frozen.

For comparison, the aggressive `max_weight=0.65` run here used the default
`max_channels=8`. It retires eight channels (16 neurons), including `cue:0`–
`cue:3` and `novel:0`–`novel:3`. Familiar retention falls to 26/40, 28/40 and
13/40, versus 40/40 controls; unseen-combination scores are 26/40, 23/40 and
22/40. After 160 additional lessons, both conditions recover to 40/40 while
the compacted brains have 36 nodes.

A separate run with `--max-weight 0.65 --max-channels 20` retired all 20
non-bias channels, reducing the network from 44 to 4 nodes. It produced the
same three familiar scores (26/40, 28/40 and 13/40), then reached 40/40 after
160 relearning lessons. This run is distinct from the default-eight-channel
case; do not conflate their pruning extent or node counts. Together these
results show forgetting under aggressive settings followed by relearning,
not evidence that compaction improves memory.

The full audit, including clones, training and frozen evaluation, took about
0.13–0.20 seconds per seed and used 0.68–0.79 MiB peak traced memory across
reported runs. These are whole-audit measurements, not brain-only cost or
evidence of runtime/memory savings from retirement. The one experiment
establishes a working opt-in mechanism and a small matched probe, not generally
safe deletion, broad generalization or an efficacy benefit.

### Six-environment fixed-budget lifetime

`python3 -m experiments.fixed_lifetime --seeds 17 29 47 --modes off tags transmission plasticity combined full`
preallocates all action groups and 199 non-bias hashed sensory channels on
one 423-node lattice. It trains crossing, six foraging seasons, signaling
and its reversal, dungeon navigation, inspection, and delayed doors in that
order. There are no task identifiers or added context populations. Each
mode uses the same seed and training budget. The tagged conditions were
rerun after adding the positive tag floor, and all four contextual-modulation
conditions were rerun after fixing stale tag samples.
Frozen probes use copies and held-out scenery, but contextual activity can
carry between evaluation trials. This is a confound for mode comparisons.

The three entries in each cell are seeds 17, 29 and 47. Crossing and
foraging are measured after all six environments; signaling is measured
after its reversal, before the later tasks; dungeon is measured after all
six. Signaling cells give reversed/original-rule scores out of 128, and
foraging cells give safe/toxic eats out of 48/96 available patches.

| Mode | Crossing /64 | Foraging safe/toxic | Signaling reversed/original | Dungeon /30 |
|---|---|---|---|---|
| Off | 63, 64, 62 | 2/46, 0/12, 8/14 | 125/2, 77/25, 110/8 | 2, 4, 11 |
| Tags | 63, 64, 62 | 2/46, 0/12, 8/14 | 125/2, 77/25, 110/8 | 0, 0, 0 |
| Transmission | 63, 64, 61 | 2/34, 0/25, 11/15 | 128/0, 118/4, 110/6 | 9, 7, 8 |
| Plasticity | 62, 64, 62 | 1/31, 0/7, 7/14 | 122/5, 62/35, 97/14 | 4, 3, 7 |
| Combined | 64, 64, 61 | 1/34, 8/13, 8/20 | 109/19, 58/34, 87/20 | 7, 10, 0 |
| Full | 64, 64, 61 | 1/34, 8/13, 8/20 | 109/19, 58/34, 87/20 | 0, 0, 2 |

Crossing scores did not change between its initial trained probe and the
final probe; untrained scores were 29, 27 and 23/64, and random scores were
32, 37 and 31/64. Signaling's reversed-rule score changed by at most one
point between its reversal probe and the final probe, but the original
convention was mostly lost. Random switched-rule signaling scored 37, 37
and 35/128. In the baseline, frozen dungeon scores immediately after
training were also 2, 4 and 11/30; the random policy scored 0/30 on each
seed. Inspection scored 64/64 in every run except one full-mode run at
63/64, usually without inspecting. Stable visible sigil identities are a
shortcut, so these results do not establish geometry learning.

After door reversal, changed/unchanged door scores out of 48 each were
24/16, 8/28, 36/4 in `off`; 20/12, 4/36, 48/0 with tags;
16/12, 0/38, 24/20 with transmission; 12/16, 24/20, 12/36 with plasticity;
28/4, 4/41, 28/16 combined; and 12/16, 20/28, 8/37 in `full`.
A high score on one door can result from a fixed action while the other
door fails. The random changed-door control scored 15, 12 and 15/48.
These probes do not demonstrate temporal context.

Whole-run traced peaks were 9.34-9.50 MiB in `off` and 14.45-14.71 MiB
in the experimental modes; they include frozen copies, not just synaptic
state. Observed wall times ranged from 25.42 to 48.04 seconds. Some runs
overlapped the software regression suite or another experiment, so these
times are descriptive and not a reliable performance comparison.

The same six-environment lifetime was repeated on seeds 17, 29 and 47 in
`off` and `full`, both with and without `--recurrent-context`. The candidate
used the same 423 nodes, training budgets, world seeds and initial motor
weights, but also changes relay intrinsic parameters and sensing dynamics.
Scores below are ordered by seed. Door training is door-0/door-1 correct
out of 48 each; reversal is changed/unchanged correct out of 48 each.
Crossing and signaling are frozen after all six tasks.

| Mode | Recurrence | Crossing /64 | Door training | Door reversal | Signaling /128 | Dungeon /30 |
|---|---|---|---|---|---|---|
| Off | No | 63, 64, 62 | 12/32, 4/44, 16/28 | 24/16, 8/28, 36/4 | 125, 77, 110 | 2, 4, 11 |
| Off | Yes | 55, 54, 46 | 37/40, 48/36, 16/41 | 13/41, 0/48, 5/43 | 66, 107, 20 | 0, 0, 0 |
| Full | No | 64, 64, 61 | 12/36, 8/40, 36/8 | 12/16, 20/28, 8/37 | 109, 59, 86 | 0, 0, 2 |
| Full | Yes | 64, 63, 64 | 0/44, 5/38, 33/8 | 44/0, 8/36, 8/40 | 65, 71, 40 | 0, 0, 1 |

With recurrence in `off`, crossing was 57, 55 and 57/64 immediately after
its own training, then 55, 54 and 46 after all tasks: both weaker acquisition
and additional loss versus baseline. Trained door performance improved on
these seeds, but reversal and other abilities regressed. `Full` did not
reproduce the door-training improvement, and some high reversal scores
correspond to ignoring the unchanged door. Foraging remained poor: recurrent
`off` safe/toxic counts were 4/53, 0/42 and 4/64 out of 48/96 available
patches. Baseline `off` scores were 2/46, 0/12 and 8/14. These results do
not justify enabling recurrence by default.

Whole-run traced peaks were 29.41-29.95 MiB for recurrent `off` and
34.69-37.04 MiB for recurrent `full`, compared with 9.35-9.51 and
14.56-14.57 MiB for their respective baselines. Frozen copies contribute
to these peaks. Recurrent runs took 53.60-69.89 seconds (`off`) and
128.19-138.18 seconds (`full`), versus 22.89-24.70 and 46.17-46.41 seconds
for baseline; some runs overlapped other tests or probes, so timing is not
a controlled benchmark.
The six-environment run does not independently measure population overlap,
per-synapse memory or learned recurrence, and neither its scores nor the
small synthetic transfer control establish general cross-environment transfer.

## One brain across environments

The experimental `SpikingBrain` uses a single sparse lattice with shared
sensory receptors and relays for all action groups. Every relay projects to all
groups, and reward changes eligible synapses on that lattice. Motor competition
is restricted to available actions; other motors are inhibited during that
decision. Competitive reward updates affect only alternatives in the active
group. The playground uses this architecture by default for each independently
initialized agent; it does not combine two individuals into one. Its former
`--legacy-brain` option and menu-isolated controller have been removed.
Rule Crossing and relational games default to the shared architecture and
reuse one brain across selected tasks per seed; the old `--learner spiking`
and `--learner table` options have both been removed. The `RuleBrain` table
learner depended on the deleted `SleepMemory` scaffold and is not runnable
from the current CLI.

Rule Crossing now senses each traveler's raw traits with traveler identity.
It does not supply precomputed same/different relations. Relational games
likewise expose raw observations; hidden relations are used to sample
examples, provide outcomes and score evaluation, not as sensory input.
Sensory encoding, externally specified action menus, motor
gating, exploration, reward feedback, and experiment scheduling are designed
infrastructure. Motor groups retain distinct synapses, even for action names
appearing in multiple menus. With baseline plasticity, learning in one group
does not directly update another group's motor weights. Shared topology alone
is therefore not evidence of transfer, a unified learned representation, or a
biological brain. Ordinary decisions reset transient lattice activity, and
the other historical experimental controllers and their learned weights remain
separate. The engineered `TemporalReservoir` used by earlier lifetime studies
has been deleted. The current lifetime runner does not add that reservoir and
does not support `--reservoir-cells`. Its old reservoir-dependent results
below are historical, not current capabilities.

### Sequential two-environment probe

Run `python3 -m experiments.unified_brain --seeds 17 29 47 --trials 1000`.
Each brain experiences 1,000 Level 1 single-traveler crossing trials, then
1,000 playground vault trials, then 1,000 interleaved trials of each. Crossing
uses raw traits, a randomly generated rule, and disjoint held-out travelers;
vault uses direct rune observations, not the playground's communication
protocol. Vault evaluation uses the same rune vocabulary with unseen clutter.
Neither test proves generalization to new rules. Frozen probes use copies and
do not update weights. An isolated control uses one brain per task; random
actions and untrained brains are also measured. The isolated control uses
independently initialized networks and is not weight-matched to the shared one.

| Shared brain, baseline plasticity | Seed 17 | Seed 29 | Seed 47 |
| --- | --- | --- | --- |
| Random crossing / vault | 25/64, 10/36 | 37/64, 13/36 | 35/64, 14/36 |
| Untrained crossing / vault | 32/64, 12/36 | 32/64, 11/36 | 35/64, 10/36 |
| After crossing training | 64/64, 12/36 | 64/64, 16/36 | 64/64, 10/36 |
| After vault training | 64/64, 36/36 | 64/64, 36/36 | 64/64, 24/36 |
| After interleaving | 64/64, 36/36 | 64/64, 36/36 | 64/64, 24/36 |

The isolated controls also finished at 64/64 crossing and 36/36, 36/36,
24/36 vault, respectively. With `--order vault-first`, the shared brain
finished at 64/64 crossing on all seeds and 36/36, 24/36, 24/36 vault;
the isolated controls finished at 64/64 and 36/36, 36/36, 24/36. Vault
scores did not decrease during the subsequent crossing phase, but seed 29's
shared brain learned less vault initially than its isolated control.

On seed 47, the shared brain did not consistently produce the correct action
for one rune. Its `alpha` relay's red motor weight was 0.349, versus 0.012 for
each alternative, but the mean total red drive was only 0.724 versus 1.248 for
each alternative. This suggests competing shared inputs can overwhelm the
rune-specific evidence; the recorded drives alone do not identify which inputs
cause this. Existing `aversive-competitive`
plasticity reached 36/36 vault on that seed but crossing fell from 57/64 after
crossing practice to 56/64 after interleaving; its isolated control finished
at 62/64 crossing. The same mode finished at 64/64 and 36/36 for both tasks
on the other two seeds. This is a trade-off, not evidence that the mode
generally restores all abilities. `--trace` prints final rune relay weights
and actions, and mean motor drives, for investigating the failed policy.

The existing leaky motor-homeostasis mode likewise reached 36/36 vault on seed
47 while falling from 64/64 crossing after vault training to 61/64 after
interleaving; its isolated control finished at 62/64. It finished at 64/64
crossing and 36/36 vault on seeds 17 and 29. Local motor homeostasis instead
finished at 12/36 vault on all three shared-brain runs, and crossing at 62/64,
61/64 and 60/64. These modes were compared on the same small development
seeds; fresh seeds and ablations are needed before selecting a mechanism.

### Temporal context and vault

Run `python3 -m experiments.unified_temporal --seeds 17 29 47 --trials 2000`.
One shared brain first practices two reversed event sequences, then practices
the directly observed vault, then interleaves both. Each phase has 2,000
trials per task and the existing scheduled consolidation runs every 16 trials.
An isolated control trains separate brains on the same task schedule. The
experiment uses existing aversive plasticity and leaky motor homeostasis, not
the baseline settings from the previous table.

| Frozen probe, shared brain | Seed 17 | Seed 29 | Seed 47 |
| --- | --- | --- | --- |
| Random temporal / vault | 14/48, 11/36 | 19/48, 16/36 | 16/48, 10/36 |
| Untrained temporal / vault | 13/48, 6/36 | 12/48, 12/36 | 24/48, 13/36 |
| After temporal practice | 48/48, 10/36 | 48/48, 12/36 | 48/48, 15/36 |
| After vault practice | 48/48, 36/36 | 48/48, 36/36 | 48/48, 36/36 |
| After interleaving | 48/48, 36/36 | 48/48, 36/36 | 48/48, 36/36 |
| Context reset | 24/48, 36/36 | 24/48, 36/36 | 24/48, 36/36 |

Isolated controls also finished at 48/48 temporal and 36/36 vault on all
three seeds, falling to 24/48 temporal when transient activity and context
were reset. This reset does not isolate recurrent connections alone. A fixed
temporal action scores 24/48 on the balanced two-history probe. The temporal
probes repeat the two trained histories without clutter, so they show
retention of those histories, not generalization to unfamiliar sequences.
The vault probes reuse known runes with unseen clutter. No learned transfer
between tasks is established.

In the full cooperative playground, a short 100-round, no-sleep run with
seeds 17 and 29 gave frozen shared-brain scores of 24/36 grove, 12/36 vault,
and 12/24 bench on both seeds. The original controller gave 12/36, 12/36,
12/24 on both seeds. These short runs do not establish learned communication:
24/36 grove can be achieved by always ignoring food, and vault and bench are
at fixed-action baselines. Seed 29's shared brain scored 0/36 on the old grove
rule after reversal, down from 24/36 at the midpoint. The station visits,
experiences and initial wiring differed between architectures, and the sample
is too small to attribute the difference to sharing.

### One lifetime across tasks

> **Historical long-run results:** The multi-seed and larger-lattice results in
> this subsection used the now-deleted engineered `TemporalReservoir`.
> Current `experiments.unified_lifetime` does not use temporal reservoir cells
> and does not support `--reservoir-cells`; the old commands and results below
> are not reproducible with the current runner. The explicitly labelled short
> one-seed probes later in this subsection are current-protocol results.

#### Historical long-run shared lifetime (not reproducible)

The former runner used the same lattice for crossing, two temporal histories
and then playground interaction with a separately initialized partner.
Isolated controls used separate brains for the tasks; initialization and
experience were not matched exactly. Frozen probes tested the original
crossing and temporal tasks after each phase; social probes measured the pair.
The engineered temporal-reservoir ablation cut sensory inputs as well as
recurrent connections.

After playground training, crossing scored 64/64, 64/64 and 62/64 on seeds
17, 29 and 47; temporal scored 48/48 on each and 24/48 after the reservoir
inputs were cut. Social scores were 24/36 grove, 12/36 vault and 12/24 bench
on all three seeds, consistent with fixed-action baselines. With 1,200
playground rounds on seeds 17 and 47, crossing and temporal scores were
retained, but social outcomes varied: grove 24/36 on both, vault 12/36 and
24/36, bench 24/24 and 0/24. This does not demonstrate learned
communication. The temporal probes repeated trained sequences, not unseen ones.
The 1,200-round results predate fixed probe tie-breaking and are historical.
These longer runs used different budgets and should not be combined with the
separate short one-seed probe below.

An archived extension added `--relational-trials 1000 --refresh-trials 200`
to continue the same brain through matching, delayed matching, and then 200
more crossing trials.
For seeds 17, 29 and 47, crossing after relational training fell to 63/64,
60/64 and 58/64; after the refresher it was 62/64, 61/64 and 60/64.
Temporal remained 48/48 throughout. Matching was 39/64, 32/64 and 47/64
immediately after its practice, 39/64, 33/64 and 47/64 after delayed training,
and 37/64, 31/64 and 47/64 after crossing refresh. Delayed matching scored
3/8, 2/8 and 1/8 with 0/12 first-value sensitivity on all three seeds.
Social probes remained at the same fixed-action-consistent scores. Additional
crossing experience partially recovered two seeds but did not restore all
scores and reduced matching on two seeds; this is recovery, not retention.
The isolated controls avoid interference by design and were not
initialization-matched.

#### Short lifetime probes: one-seed result and three-seed mode comparison

This separate, limited run uses
`python3 -m experiments.unified_lifetime --seeds 17 --crossing-trials 128 --temporal-trials 256 --playground-rounds 16 --relational-trials 64 --context-mode off`.
The shared brain reported 1,792 nodes. Its crossing probe progressed from
32/64 untrained to 56/64 after crossing practice, 57/64 after playground, and
52/64 after relational practice; the isolated crossing control scored 56/64.
Temporal performance rose from 12/48 untrained to 48/48 after practice and
remained 48/48 after relational practice, but fell to 24/48 on the
context-reset probe. Matching scored 28/64 held out; delayed matching scored 1/8
versus 3/8 for random actions.

This is one seed with short budgets. The repeated temporal probes establish
retention of these trained histories in this run, not generalization to
unfamiliar sequences. The crossing change after relational practice is a
possible interference signal, not a robust estimate. Matching and delayed
matching did not show reliable success. This probe does not establish
generalization or a compaction benefit.

The same budgets and seed with `--context-mode full` gave a different
trade-off. Run it with
`python3 -m experiments.unified_lifetime --seeds 17 --crossing-trials 128 --temporal-trials 256 --playground-rounds 16 --relational-trials 64 --context-mode full`.

All modes used the same short budgets and seeds 17, 29 and 47, with shared
and isolated controls. The table summarizes shared-brain results in seed
order 17/29/47; isolated controls had different histories and are not pooled.
The isolated crossing endpoint for context off on seed 17 was 56/64.

| Mode | Shared nodes (17/29/47) | Crossing after relational /64 (17/29/47) | Temporal after relational /48 (17/29/47) | Matching after practice /64 (17/29/47) | Delayed /8 (17/29/47) | First-value sensitivity /12 (17/29/47) |
| --- | --- | --- | --- | --- | --- | --- |
| Context off | 1,792 / 2,282 / 1,944 | 52 / 57 / 55 | 48 / 24 / 48 | 28 / 25 / 40 | 1 / 2 / 4 | 8 / 10 / 11 |
| Context full | 1,962 / 1,854 / 1,722 | 63 / 60 / 53 | 24 / 24 / 24 | 26 / 26 / 43 | 2 / 2 / 2 | 0 / 1 / 0 |
| Tags | 1,778 / 1,994 / 1,848 | 48 / 58 / 50 | 48 / 24 / 48 | 29 / 26 / 40 | 1 / 2 / 4 | 9 / 8 / 11 |
| Transmission | 1,756 / 1,892 / 1,944 | 58 / 51 / 53 | 24 / 24 / 24 | 29 / 27 / 40 | 1 / 2 / 2 | 0 / 0 / 0 |
| Plasticity | 1,778 / 2,282 / 1,944 | 53 / 61 / 56 | 48 / 24 / 48 | 25 / 27 / 38 | 1 / 2 / 3 | 5 / 7 / 11 |
| Combined | 1,762 / 1,996 / 1,944 | 57 / 60 / 53 | 24 / 24 / 24 | 26 / 27 / 41 | 2 / 2 / 2 | 0 / 0 / 0 |

The context-reset probe scored 24/48 in every mode. On seed 17, crossing
progressed from 56/64 after crossing to 57/64 after playground and 52/64
after relational training with context off; context full scored 62/64 after
crossing and 63/64 after relational training. With context full, seed 47
scored 48/48 after temporal practice before falling to 24/48 after later
training. The off-mode random delayed baseline on seed 17 was 3/8.

These are three development seeds with short budgets. Modes led to different
experience and node growth, so scores are descriptive rather than a clean
causal estimate. Results show mixed trade-offs in crossing, temporal
performance, matching and sensitivity; they establish neither robust
contextual benefit nor transfer, generalization or compaction benefit.

### Continuing into foraging and dungeon (historical reservoir runs)

The historical continuation added `--foraging --dungeon-episodes 256` to the
relational and refresh lifetime command. Those phases used neural action
selection and observed outcome rewards, not the legacy foraging veto or
dungeon planner. They ran in the same lattice when shared, with separate
brains in the isolated control. Foraging probes tested unseen sites and
recurring rules; dungeon probes tested unfamiliar scenery and three starts.
Neither phase was an equivalent test of the legacy scaffolding's capabilities.

On shared seeds 17, 29 and 47, crossing after both phases remained 62/64,
61/64 and 60/64, and matching remained 37/64, 31/64 and 47/64, unchanged
from after refresh. Temporal remained 48/48 in those runs, which depended on
the engineered reservoir. Social scores were unchanged and remained
consistent with fixed actions. In the last foraging season the frozen policy
ignored 144, 128 and 128 of 144 patches, respectively; the remaining choices
included toxic eats.
Dungeon practice found treasure in 111, 119 and 45 of 256 episodes, but
original-lock frozen probes scored 0/30 on all seeds. Changed-lock probes
scored 10/30, 10/30 and 20/30 with blue-key starting states; before-training
and random controls scored 0/30, so this is not evidence of rule reversal.
Foraging probes after dungeon were unchanged from immediately before it.

The final shared lattices contained 4,819, 4,929 and 4,889 nodes. Sensory
channels and action groups grew during these runs, and the two temporal
reservoirs added engineered task-associated cells. These historical results
do not establish improved contextual interference. Isolated controls used
different initialization and experiences.

### Larger-lattice comparison (historical, not reproducible)

The archived runner accepted `--relay-copies N` and
`--reservoir-cells N`, defaulting to one and 48 respectively. Each additional
relay copy was driven by the same raw sensory channel and had independently
initialized plastic motor links; temporal sensory projections also expanded.
The now-unsupported `--reservoir-cells` option increased each of the two
engineered recurrent populations while retaining the same input and recurrent
fanout per neuron.

The former comparison used `--relational-trials 1000 --refresh-trials 200`
and crossed one or two relay copies with 48 or 96 reservoir cells. Each run
used seeds 17, 29 and 47, 1,000 crossing trials, 2,000 temporal trials, 200
playground rounds, and 1,000 trials each for matching and delayed matching.
Evaluation froze learning on copies and reset probe RNGs consistently across
phases. An isolated-brain control received the same budgets; its initial
wiring and social experience were not matched to the shared brain. These
results cannot be reproduced with the current runner or its switches.

| Shared-brain frozen results, seeds 17 / 29 / 47 | 1 relay, 48 cells | 2 relays, 48 cells | 1 relay, 96 cells |
| --- | --- | --- | --- |
| Final lattice nodes after refresh | 3,494 / 3,606 / 3,572 | 7,060 / 7,048 / 7,092 | 3,642 / 3,580 / 3,688 |
| Crossing after playground, /64 | 64 / 64 / 62 | 64 / 64 / 63 | 64 / 64 / 62 |
| Crossing after relational training, /64 | 63 / 60 / 58 | 63 / 57 / 57 | 62 / 61 / 58 |
| Crossing after refresh, /64 | 62 / 61 / 60 | 63 / 57 / 60 | 63 / 61 / 60 |
| Temporal after relational training, /48 | 48 / 48 / 48 | 48 / 48 / 48 | 48 / 24 / 48 |
| Matching after its practice, /64 | 39 / 32 / 47 | 35 / 33 / 48 | 38 / 30 / 46 |
| Delayed matching held-out, /8 | 3 / 2 / 1 | 2 / 2 / 2 | 3 / 1 / 2 |
| First-value sensitivity, /12 | 0 / 0 / 0 | 1 / 0 / 0 | 0 / 0 / 0 |

Two relays did not consistently reduce interference and increased the loss
on seed 29. The 96-cell reservoir failed to learn the two trained temporal
histories on seed 29 in both the shared and isolated conditions: both scored
24/48 after training and after the reservoir-input ablation, versus 48/48
before ablation with 48 cells. Social scores were generally consistent with
fixed-action baselines; no communication capability was established. Neither
variant restored delayed matching.

Duplicated relays received identical inputs and did not add independently
distinguishable sensory features. They also increased motor drive and changed
initialization and reservoir input projections; this was not a controlled
test of capacity alone. The 96-cell population changed wiring and connectivity
density as well as size. Self-directed playground experiences also differed
between configurations. Final node totals varied with experienced sensory
channels, so a larger configured reservoir did not necessarily yield more
total nodes on every seed. These three development seeds and repeated trained
histories did not establish generalization or rule out benefits from other
architectures. The settings and defaults belonged to the retired reservoir
experiment and do not describe a current reservoir-size option.

In separate sequential Rule Crossing runs with 512 rewards per level, seeds
17 and 29 achieved 50% balanced accuracy on Level 4, 56.2% and 60.4% on
Level 5, and 45.3% and 54.7% on Level 6. The Level 4 score was a fixed
majority-gate response. The historical per-rule spiking controls scored
53.1% and 52.1%, 58.3% and 56.2%, and 54.7% and 54.7%, respectively.
They have different initializations and training histories. Relational and
delayed matching results are documented in [GAMES.md](GAMES.md#relational-and-delayed-comparison-games).

### Verified migration and investigation work

- [x] Current environment-facing alternatives use shared `SpikingBrain`
      observation, action and reward interfaces where implemented. Removed
      task-specific controllers are not retained as matched controls, and the
      replacement protocols are not claimed to be equivalent to historical
      scaffolded experiments.
- [x] Historical results, current protocols and controls are distinguished in
      the experiment records. Fixed-hashed implementations remain explicit
      controls; ordinary sensory vocabularies grow organically.
- [x] Completed the three-seed organic sleep-retirement audit and the short,
      three-seed lifetime comparison across context off/full, tags,
      transmission, plasticity and combined modes. These establish specific
      observed results only: they do not establish safe compaction, general
      transfer or a generally useful contextual mechanism.

### Open scientific limitations and future research

- A longer, matched multi-seed comparison of current lifetime protocols
  remains future work. Match seeds, budgets, experience schedules and controls
  where feasible; include frozen, random and neural-ablation probes. The
  three-seed short comparison is not evidence of a general benefit or harm.
- Test retention, interference, reversal and transfer to unfamiliar rules and
  environments under current organically growing protocols. No convincing
  cross-environment generalization has been established.
- Investigate whether recurrent activity and contextual modulation help across
  tasks without supplying task solutions. Existing local mechanisms and
  one-seed results do not settle this question.
- Study sensory encoding and computational cost as vocabularies grow. Fixed
  hashed encoders remain explicit controls with collisions; `fixed_lifetime`
  remains a bounded-size control, not a requirement for the default.
- Evaluate opt-in compaction as an intentionally lossy mechanism, including
  forgetting and relearning; current measurements do not show a memory or
  runtime benefit.

Future experiments must keep benchmark criteria unchanged and report negative
results as well as improvements.

## Starting point

- The then-current `brain/lattice.py` (since ported to [`engine/src/lattice.rs`](engine/src/lattice.rs)) used local co-firing to form links. After separate `A+B` and `B+C` training, cueing `A` triggers `A → B → C`. Removing the learned `B→C` links stops `C` from firing. The hand-placed stimuli give the network a geometry in which those links can form.
- An exploratory check with 40 presentations of each pair preserved `A → B → C` when the pairs were interleaved. When all `A+B` presentations came first, cueing `A` fired only `A` by the end. The existing plasticity rule weakens inactive links by multiplying their weight by `0.95` per training tick and deletes them below `0.05`.
The former non-spiking writable-slot benchmark was removed with the routing
experiment. Its measurements are historical and are not a current memory
control. The generic spiking connection demos `experiments.associative_lattice`
and `experiments.retention_benchmark` were later removed with the Rust
migration; the results in this section are historical.

The spiking baseline's default probes covered untrained, unpaired, paired, unrelated-cue, and link-removal conditions.

### Initial retention run

`experiments.retention_benchmark` (removed) compared blocked and interleaved presentations, then present `C+D` 80 times before probing `A` and giving one `A+B` refresher. In the current run, the pruning rule forgot the `A → B → C` chain after the gap. A `0.55` positive floor retained the chain, but also activated `D`.

The active source rule preserved the chain just like the floor rules in this setup. Its key difference is that unrelated training does not decay links whose source stays inactive. This avoids global forgetting, though the cue still activates `D` through the layout’s learned chain. Use additional unrelated-pattern controls before treating preservation as selective retention.

### Synthetic picture to word probe

> **Historical, removed experiment:** `experiments.picture_word` was a
> supervised, hand-wired bitmap-to-label study. Its old command is not
> runnable from this branch, and its scores are not shared-brain results.

The historical task used three hand-designed binary bitmap patterns for each
label. Two variants trained the lattice, and a third tested transfer. With
active source decay, it recalled all six training pictures and all three
held-out variants. At 25% deterministic pixel dropout, recall was 4/6 for
training pictures and 1/3 for held-out variants. A label-permutation control
followed the supplied pairing on 0/9 probes. Feature blocks and output nodes
were spatially arranged by category, and local links could not reach every
remapped target. This exposed a layout shortcut and locality limit; it was
not evidence of image understanding.

The removed picture experiment used a local eligibility trace so picture
cells could connect to a label cell firing on the next tick. Its trace lasted
only a few ticks and links joined immediate neighbours. The prior suggestion
to separate input/output layouts and rerun the permutation control was for
that retired circuit, not a current development plan.

### Penalizing incorrect word spikes

> **Historical, removed experiment:** `experiments.picture_word_benchmark`
> tested supervised, hand-wired picture-to-word output penalties. Its command
> and circuit are unavailable in this branch.

Each historical layout assigned four pixels to each of three categories. A
labelled cue contained three pixels from its category and one from another.
Every pixel could form a direct link to every word output. All six label
assignments got a fresh lattice and the same training schedule. On the
training tick that presented the correct word, a wrong word firing triggered
a weight reduction on its incoming links from the current picture cells.

Three seeded layouts select the penalty by exact recall on validation patterns. Three different seeded layouts are trained and evaluated on their own held-out masks using the selected penalty and a baseline of zero. Exact recall requires that only the intended word fire during the six-tick probe.

| Held-out outcome | Zero penalty | Selected penalty of 0.65 |
| --- | ---: | ---: |
| Correct word alone | 0/648 | 308/648 |
| Multiple words | 648/648 | 268/648 |
| Wrong word alone | 0/648 | 54/648 |
| Quiet on a labelled cue | 0/648 | 18/648 |
| Quiet on a blank cue | 18/18 | 18/18 |
| Quiet on a cue with two pixels from each of two categories | 0/54 | 6/54 |

Exact recall with the penalty ranged from 49/108 to 53/108 across the six assignments. The penalty helped the lattice select a single intended word on some held-out masks, and ties still triggered output on most probes. These are synthetic masks with direct candidate links to the word outputs.

### Lateral inhibition at word outputs

> **Historical, removed experiment:** `experiments.picture_word_competition`
> tested a supervised picture-to-word circuit with designed excitation and
> inhibition. Its command and circuit are unavailable in this branch.

This version presented each image mask and its word together. It estimated a
positive input weight from their co-firing frequency. During recall, each word
got excitatory and inhibitory relays with three fixed thresholds. Stronger
input recruited more relays. The excitatory relays charged their own word
neuron, and inhibitory relays suppressed competing word neurons. These were
designed task-specific pathways, not shared-brain learning.

The comparison uses the same held-out patterns and all six label assignments. For the ambiguity control it enumerates every mask with two pixels from each of two categories. The connected and disconnected circuits use the same learned input weights and relay thresholds. The earlier penalty protocol uses its own learning rule, so the two circuit rows isolate the effect of inhibition.

| Condition | Correct word alone | Multiple words | Wrong word alone | Quiet on labelled cues | Quiet on blank cues | Quiet on tied cues |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Training penalty | 308/648 | 268/648 | 54/648 | 18/648 | 18/18 | 36/1,944 |
| Inhibition disconnected | 570/648 | 78/648 | 0/648 | 0/648 | 18/18 | 0/1,944 |
| Lateral inhibition connected | 564/648 | 0/648 | 0/648 | 84/648 | 18/18 | 1,944/1,944 |

Inhibition suppressed every multiple-word response on labelled masks and silenced six masks the disconnected circuit recalled correctly. The relay layout, inhibitory strengths, and thresholds are set by design. The excitatory evidence comes from labelled examples, and the reported experiment presents each cue in a single tick.

Co-firing and delayed potentiation now share a check for fixed links and use each target cell's inhibitory flag. Before the fix, a delayed spike raised an existing fixed weight from `0.55` to `0.65` and could forge a new plastic link into an inhibitory cell. Active-source decay still weakens a plastic link when its source fires without its target.

### Learn a sensorimotor loop from delayed reward

Run `python3 -m experiments.sensorimotor_corridor`. The current runner uses
`SpikingBrain` with organically grown sensory channels and relays; it does not
prewire a fixed association-relay population. The environment encodes direction
and proximity as one of four observable states. A move changes the position
and may change the next observation. Training explores by occasionally
stimulating a motor cell. The environment returns `+1` for reaching the goal
and `−1` for timing out after four decisions. That scalar outcome updates
eligible synapses along the recent action path, with smaller updates for
earlier decisions.

| Frozen evaluation | Reached goal across five seeds |
| --- | ---: |
| Before training | 202/500 |
| After 240 training episodes per seed | 500/500 |
| After reversing the beacon signal | 0/500 |
| After 240 more episodes per seed with the reversed signal | 500/500 |

During frozen evaluation, the motor cells drive movement without exploratory
stimulation. Training receives the outcome of each episode. The environment
supplies the sensory observation, two available actions and reward schedule;
the brain grows its sensory channels and learns the motor associations.

### Shared-lattice alternatives to historical scaffolds

> **Historical results below are not reproducible from this branch.** The
> former `--legacy` paths and their task-specific Python cognitive scaffolds
> have been deleted. Measurements and descriptions are retained as scientific
> history only; scaffolded scores are not neural capabilities. Do not remove
> the obsolete flag from an archived command and treat it as a reproduction:
> the same script names now run different shared-lattice protocols. Current
> shared-brain failures and caveats are collected in
> [FAILURE_MODES.md](FAILURE_MODES.md).

The detour, selective-memory, memory-overwrite, integrated-sign and
inspection-transfer defaults, `observation_transfer`, and `observed_lifetime`
now use organically growing `SpikingBrain`; reusable functions can still
accept an injected brain. Fixed-hashed implementations remain explicit
controls in such studies as `fixed_lifetime`, association scaling and sleep.
These controls are not the default brain. The old measurements below are from
earlier protocols and do not describe the current growing defaults. Other
mechanism demonstrations may use separate designed circuits; they are not
evidence of shared-brain capabilities.

The environment supplies raw features, action menus, outcomes and scalar
rewards. It still controls experiment order, teaching schedules, sleep timing,
and frozen evaluation. Fixed-hashed singleton and pair features are external
controls with collisions; the growing default expands sensory receptors from
observed raw features.
The experimental recurrent condition uses learned neural self-links, not an
external latch or gate. Context-reset probes clear transient activity and
context; they do not erase learned weights or activity tags. Recurrent
context remains opt-in, not a demonstrated solution.

| Probe | Shared-brain result and limitations |
| --- | --- |
| Detour, seeds 11/22/33, 6,000 episodes | Baseline reached 10/100, 1/100 and 2/100; recurrence reached 0/100, 1/100 and 2/100. Random reached 0/100 for each. Resetting context did not change those counts. The five-step route is itself difficult, so this does not isolate a memory failure. |
| Five-channel selection, seeds 11/22/33 and all five useful channels, 512 warmup + 256 episodes per rule | Baseline reached 9/480 and recurrence 1/480 in the frozen initial-rule probes. A longer seed-11 run with 6,000 warmup and 2,500 episodes per rule reached 0/32 in both conditions after initial training. This does not demonstrate selection or reliable adaptation. |
| Late cue, seeds 11/22/33, 512 warmup + 800 episodes | Baseline reached 2/48 contradictory useful, 0/48 contradictory distractor and 9/96 agreeing trials combined; recurrent reached 0 in all categories. Random reached 0 in all categories. A late cue arrives after the first action; the hidden rule determines reward, not a supplied write decision. |
| Visual signs and detour, seeds 11/22/33, 512 warmup + 120 mixed episodes | Both conditions recognized all 36/36 old and 36/36 new noisy sign probes after training, but reached 0/36 on changed-goal and 0/36 on distractor detours. Sign outputs are a separate physical action group; recognition alone is not transfer to navigation. Noise is held out, but the base masks were trained. |
| Scale, seeds 11/22/33, 4 repeats, 32 associations | At the last checkpoint, positive and negative query scores respectively were 0/64 and 64/64, 64/64 and 0/64, and 0/64 and 64/64. Each policy effectively favored one answer rather than learning the associations. On average 160.78–161.91 of 200 receptor positions, including bias, were active per training observation: dense hashed pair features and collisions may contribute. Training and checkpoint probes took about 10 seconds and 1.25–1.27 MiB peak traced allocations per seed, excluding setup and initial probes. |
| Sleep and reversal, seeds 11/22/33 | Event predictions after sleep were 37/48, 40/48 and 23/48, versus shuffled-outcome controls of 6/48, 12/48 and 11/48. Exact six-detail reconstruction was 2/48, 0/48 and 1/48. After reversal, sleep achieved 5/48, 3/48 and 1/48 versus wake-only 18/48, 18/48 and 16/48. No sleep benefit or robust completion was shown. |
| Shared sleep lifetime, seeds 11/22/33 | Training 32 associations with the same yes/no effectors as reconstruction reduced hidden-landmark correctness to 0/48 in every sleep and wake-only run; positive association queries were 0/32, 0/32 and 4/32 in sleep runs. Event outputs retained their scores but use separate effectors. This is interference, not demonstrated general retention or transfer. |

The sleep alternative uses six individual yes/no landmark queries plus an
event-prediction action, with feedback for each. Its probes include displaced
and occluded observations, shuffled outcomes, random actions, reversal and
no-sleep controls. It is not equivalent to the legacy prototype completion
output or training budget. The above failures are not repaired by reinstating
the external scaffolds. Improving sparse sensory representation, delayed
credit and recurrent activity requires further controlled experiments.

### Take a detour using a remembered cue

Archived invocation (obsolete; the historical controller is unavailable on this branch): `python3 -m experiments.sensorimotor_detour --legacy`. A wall blocked the direct route from the start to either goal. The only open first move added one unit of Manhattan distance to either goal. At the next junction the open exits looked the same in both tasks. The environment supplied an arbitrary goal cue on the first step and local exits on every step. It returned `+1` for reaching the chosen goal within five moves or `−0.03` at timeout. All intervening feedback was zero. Symmetric `+1`/`−1` feedback initially left the agents near their untrained success rate, so the reported detour used the smaller timeout penalty.

| Frozen condition, five seeds | Before training | After 6,000 episodes per seed |
| --- | ---: | ---: |
| Current observation only, delayed credit | 2/500 | 250/500 |
| Retains the cue, final-action credit | 2/500 | 0/500 |
| Retains the cue, delayed credit | 2/500 | 500/500 |

An external Python latch retains the cue across decisions and supplies it with the current observation to an association relay. Motor neurons compete on incoming drive, and the controller can generate an exploratory pulse during training. The selected motor pathway leaves an eligibility trace that decays between actions. The terminal reward changes the weights on these traces. The environment supplies local cues, applies each action, and returns the outcome.

The detour uses an external cue latch and a designed relay layout. It tests whether a learned policy uses the supplied retained cue and delayed credit in a fixed maze, not whether the neural circuit learned to retain the cue. A later integration experiment can train association recall, word selection, and motor policies in one lattice, then rerun each benchmark after training the others to measure interference.

### Learn which signal to remember

Archived invocation (obsolete; the historical controller is unavailable on this branch): `python3 -m experiments.selective_memory --legacy`. Five binary channels appeared once at the start of each detour. One channel determined the correct goal and the other four varied independently. Each channel got an equal starting score and the same access to one bit of working memory. An external Python gate chose a channel and adjusted its score toward the terminal outcome; that selection was not neural. The selected value travelled around a three-neuron loop between decisions. Each loop corresponded to a bit value and could drive the association relays when the next exit observation arrived.

The default protocol first gives the motor circuit 6,000 single-cue episodes, with the available channel rotating randomly. It then resets the gate scores and freezes the motor weights. The gate gets 2,500 episodes with all five channels. The experiment repeats with every channel as the useful one, then switches the useful channel and gives the gate another 2,500 episodes to adapt. Each frozen probe covers all 32 combinations of the five input bits for that run.

| Frozen control | Goal reached across five channel assignments |
| --- | ---: |
| Reward-trained gate | 160/160 |
| Same motor weights with a uniformly selecting gate | 95/160 |
| Useful input bit flipped | 0/160 |
| Recurrent link disconnected after training | 0/160 |
| Useful channel changed, before adaptation | 80/160 |
| Useful channel changed, after adaptation | 160/160 |

The trained gate selected the useful channel on 160/160 probes both before and after the change. Other channels stay eligible for future selection. The gate learns the value of storing a channel while the single-slot capacity, recurrent wiring, and sensor layout are supplied by design.

In an archived joint-training run from scratch (`--legacy --warmup 0 --episodes 12000`), the scaffolded system reached the goal on 96/160 probes. Two of five runs reliably selected the useful channel, and one of those solved all 32 probes. Single-cue motor practice made the subsequent channel-selection result reproducible across the five runs. This result is not reproducible from the current branch.

### Learn when to overwrite working memory

Archived invocation (obsolete; the historical controller is unavailable on this branch): `python3 -m experiments.memory_overwrite --legacy`. After the first move the agent received a late cue at the junction. One of two equally wired channels signaled the current goal and the other provided a distractor. Each could carry either bit. Which channel was useful alternated across runs. The first cue filled an empty memory slot automatically. With a slot already active, the late cue drove two competing spiking pathways for keeping and writing. Each pathway had a readout and an inhibitory relay that suppressed the rival readout. A simultaneous tie left both readouts quiet. Terminal reward updated the eligible input synapse to the pathway that fired.

A write sends an excitatory pulse to the replacement loop and an inhibitory pulse to the other loop. The motor circuit receives 6,000 practice episodes and then runs with frozen weights while the write gate trains for 800 episodes per run. Every test condition evaluates both initial bits and both late bits. An additional check used fresh seeds `116 127 138 149 160` after the gate parameters were set.

| Frozen condition on the fresh seeds | Goal changed | Contradictory distractor | Late cue agrees |
| --- | ---: | ---: | ---: |
| Untrained gate | 0/80 | 80/80 | 160/160 |
| Trained gate | 80/80 | 80/80 | 160/160 |
| Trained gate, reset inhibition cut | 40/80 | 80/80 | 160/160 |

A spike check showed that a rewrite left only the new loop active. Removing the inhibitory links left both loops active. This experiment uses a designed keep-or-write circuit and tests a single late cue before the agent commits to a branch.

### Learn new signs while navigating

Archived invocation (obsolete; the historical controller is unavailable on this branch): `python3 -m experiments.integrated_brain --legacy`. The visual association cells, competing word outputs, working-memory loops, write gate, and motor cells shared one lattice. The controller scheduled sensory presentations and motor decisions around the same three-tick memory cycle. A recognized sign fired a word neuron, whose outgoing synapse emitted the late cue used by the memory gate. The gate could replace the original goal or retain it when the sign was a distractor.

The same graph gets 8,000 episodes of motor practice, 800 episodes of gate training with contradictory direct cues, and lessons on two initial signs. During the next 120 detours it receives lessons on two new signs at the junction. Word teaching and terminal rewards update different synapses in the same episode. The old signs receive no refresher lessons during this phase. Old and new signs share some visual pixels, giving the new lessons a way to interfere with old associations.

In three runs with seeds `107 118 129`, adding one extra pixel to each probe gave the following results. Motor weights continued to change during mixed training. Direct navigation scored 96/96 before and after it in both conditions.

| Frozen outcome after mixed training | Standard active-source decay | Use-dependent retention |
| --- | ---: | ---: |
| Old signs recalled (36/36 before training in both cases) | 12/36 | 36/36 |
| New signs recalled (0/36 before training in both cases) | 36/36 | 36/36 |
| Changed goal reached using the picture | 23/36 | 36/36 |
| Contradictory distractor recognized and ignored | 24/36 | 36/36 |
| Changed goal reached with the word signal disconnected | 0/36 | 0/36 |

Shorter motor practice left some seeds with incomplete navigation before the mixed phase. The longer warm-up reached the direct-cue baseline on two additional seed sets. The experiment uses synthetic signs, a fixed corridor, supplied visual labels, and designed readout wiring.

The original ring readout is phase-sensitive. In a targeted probe, inserting one or two idle ticks before a motor decision left the stored spike circulating but prevented a motor response. Inserting three restored the response. The default integrated schedule advances word and gate operations in whole ring cycles.

### Stress-test continuous activity, relearning, and capacity

> **Historical, removed experiment:** `experiments.association_stress` was a
> specialized hand-wired visual circuit with a separate task-specific memory.
> Its command, source and architecture are removed; the scores below are
> preserved as scientific history only, not shared-brain learning.

An archived implementation compared the circuit under standard decay,
permanent protection and fading protection. The fading rule capped a local
protection trace and multiplied it by `0.9` when the source was active and
the target stayed quiet. A reversal cycle presented one corrected example
of each of two previously learned signs.

| Decay rule | Cycles until both reversed pairings recalled | Held-out three-pixel combinations at 4 labels | Held-out combinations at 24 labels |
| --- | ---: | ---: | ---: |
| Standard | 6 | 9/12 | 13/72 |
| Permanent protection | 263 | 9/12 | 3/72 |
| Fading protection | 12 | 10/12 | 15/72 |

For capacity, each sign uses four pixels from a shared bank of 16. Training presents three of its four possible three-pixel masks. The fourth contains a combination that was never presented during training. No two labels share the same three-pixel mask. The reported scores measure this codebook and sequential teaching schedule. At 24 labels, fading protection recalled none of the first four labels' held-out masks, even though it recalled 15/72 overall.

### Scale sparse feature banks

Archived invocation (obsolete; the historical controller is unavailable on this branch): `python3 -m experiments.scale_associations --legacy`. It compared 128, 256, and 512 feature cells and probed the same circuit at 24, 48, and 96 signs. Four pools each produced one active feature. Each teaching or probe mask used three of those four features. The two probe omissions were held out from association training.

The assigned condition gives each sign a sparse code directly. The competitive encoder fits nearest-prototype pools on noisy, unlabelled examples and adjusts only the winner in each pool. It sees the training samples for the full vocabulary before the associations are taught sequentially. Its prototypes stay frozen during association learning, and its probes use fresh noisy samples. The encoder uses distance-based competition, and the association circuit uses spiking neurons.

| Feature cells at 96 signs, three seeds | Assigned held-out | Competitive held-out | Competitive first four |
| ---: | ---: | ---: | ---: |
| 128 | 272/576 | 206/576 | 1/24 |
| 256 | 455/576 | 403/576 | 7/24 |
| 512 | 547/576 | 557/576 | 21/24 |

Across the three seeds at width 512, the competitive circuit relearned a swap between two retained early signs in 9, 9, and 17 cycles. At the two smaller widths, each competitive run had fewer than two fully recalled signs among its first four at the end of training. The swap uses the same training masks with their two labels exchanged and tests the held-out masks after each cycle.

An archived command (`--legacy` is obsolete) capped pairwise overlap at one feature and preserved consolidation indefinitely: `python3 -m experiments.scale_associations --legacy --encoders assigned --assigned-overlap 1 --permanent`. At width 128 this reached 576/576 at 96 signs, including all 24 early-sign probes. A swap took 240–248 cycles. This condition combined changes to both the codebook and the retention rule, so it shows the storage and relearning tradeoff for that combination.

An archived one-seed run at 192 signs used the now-obsolete command `python3 -m experiments.scale_associations --legacy --widths 512 1024 --sizes 96 192 --seeds 11 --encoders competitive`. Expanding from 512 to 1,024 feature cells increased held-out recall from 288/384 to 375/384 and early-sign recall from 4/8 to 8/8. The swap took 7 and 15 cycles respectively in this seed.

The archived `python3 -m experiments.scale_associations --legacy --wide` command (obsolete; unavailable on this branch) extended the competitive encoder sweep to 384 signs across three seeds. Inputs activated one winner per pool, and probes used three active cells. The encoder learned from the full set of unlabelled training inputs before the sequential association lessons.

| Feature cells | Held-out recall at 384 signs | Earliest four signs | Swap cycles by seed |
| ---: | ---: | ---: | --- |
| 1,024 | 1,679/2,304 | 11/24 | ineligible, 9, ineligible |
| 2,048 | 2,225/2,304 | 21/24 | 9, 12, 10 |
| 4,096 | 2,287/2,304 | 24/24 | 12, 21, 13 |

The wide runs update spiking cells, cells with residual charge or refractory state, and cells receiving drive. Fixed lateral inhibition uses shared target lists with a per-source exemption for its own word. That represents the same inhibitory connections with fewer stored entries. A 450-event check matched spikes and learned feature weights against the explicit circuit. The associative lattice at 4,096 features and 384 labels contains 6,016 neurons.

An archived one-seed extension used the now-obsolete command `python3 -m experiments.scale_associations --legacy --widths 4096 8192 --sizes 384 768 --seeds 44 --encoders competitive`. At 768 signs, held-out recall rose from 1,488/1,536 to 1,522/1,536. The earliest four signs scored 8/8 in both runs, and the swap took 13 and 21 cycles respectively. The largest associative lattice had 12,032 neurons.

### Fixed-bank capacity at 4,096 feature cells

The archived `python3 -m experiments.scale_associations --legacy --fixed-bank` command is obsolete and unavailable on this branch. Each historical seed fit one competitive encoder on the unlabelled training inputs for all 3,072 signs, froze it, and taught one association at a time. Checkpoint probes read the weights without updating them. The first four and most recent four signs were scored separately. The retention column counts the probes that passed after the first four lessons and still passed at the checkpoint. This separates observed forgetting from failures already present at the start.

| Signs taught | Held-out recall across three seeds | First four | Newest four |
| ---: | ---: | ---: | ---: |
| 256 | 1,471/1,536 | 24/24 | 24/24 |
| 384 | 2,138/2,304 | 23/24 | 23/24 |
| 768 | 3,910/4,608 | 17/24 | 21/24 |
| 1,536 | 6,064/9,216 | 10/24 | 24/24 |
| 3,072 | 7,484/18,432 | 1/24 | 19/24 |

The first loss on the early panel appears between the 256 and 384 checkpoints. Every probe on that panel initially passed. At 3,072 signs, none of the three runs retained two fully recalled labels from the first four, the prerequisite for the swap test. The earlier wide sweep fitted the encoder on 384 signs. The 384-sign checkpoint here uses the encoder fitted on all 3,072.

In an archived seed-11 control with assigned codes at the same width, fading protection first showed a loss on the early panel at the 1,024-sign checkpoint. At 3,072 signs it recalled 2,961/6,144 probes overall, 2/8 early probes, and 8/8 recent probes. Changing only the protection rule to permanent raised recall to 6,084/6,144 and retained all eight early probes, with a label swap taking 246 cycles. The former `--fixed-bank`, `--encoders`, and `--permanent` command combination is no longer supported by the current `scale_associations` CLI, so this measurement cannot be rerun from this branch.

### Consolidate repeated experiences during sleep

Archived invocation (obsolete; the historical controller is unavailable on this branch): `python3 -m experiments.sleep_generalization --legacy`. Each wake episode contained coarse locations of seven shared or distinctive landmarks, transient clutter, and a later sensory event. The four layouts shared common features and differed in where three landmarks sat. Across two sleep cycles, the model grouped episodes by cue overlap without access to layout labels or later events during grouping. Each sleep batch was assigned against the existing prototypes before they were updated. New groups were built in canonical cue order and required each cue to match every other member. The model updated the summaries, built the readout, and cleared the episode buffer. This was an offline consolidation rule that installed synapses in the spiking simulator. It draws on the distinction between fast episode storage and gradual integration described in [McClelland, McNaughton, and O’Reilly](https://pubmed.ncbi.nlm.nih.gov/7624455/).

At recall, frequent features shared by many prototypes get less input weight. Candidate prototypes compete through inhibitory relays. A prototype spike can reinstate its stable features and activate a neuron for a frequent later event. The API reports completion and prediction only when it observes a single prototype across the readout window. The benchmark controls the landmark vocabulary, spatial binning, grouping threshold, and readout wiring. It measures synthetic layout recognition.

| Property | Probe | Default three-seed result |
| --- | --- | ---: |
| Separation | Two similar layouts activate distinct prototypes | 18/18 pairs |
| Completion | Recover the stable layout with one distinctive landmark hidden | 144/144 |
| Abstraction | Recognize held-out shifted examples with new clutter | 144/144 |
| Abstraction beyond a bin | Recover the layout with one landmark moved into another coarse cell | 144/144 |
| Prediction | Emit the frequent later event from a partial cue alone | 144/144 |
| Prediction control | Shuffle the later events across wake episodes | 0/144 |

The circuit left all three shared-landmark-only probes quiet. It compressed 288 wake episodes into 12 prototypes, reducing stored feature entries from 2,584 to 121. The compact JSON payload for those summaries was 4,254 bytes, compared with 34,649 bytes for the individual episodes. The summary includes subthreshold evidence and effective observation counts. Runtime graph objects are outside the comparison.

Nearest-episode retrieval using the same coarse features recovered the hidden landmark on 140/144 partial probes and predicted the event on 119/144. It also reinstated clutter on 144/144 probes. The consolidated circuit recovered the hidden landmark on 144/144, predicted the event on 144/144, and emitted no extra layout features in that test. Five additional seeds (`101 102 103 104 105`) reproduced 240/240 completion and prediction, with 0/240 correct predictions after the event shuffle.

The archived `python3 -m experiments.sleep_relearning --legacy` command is obsolete and unavailable on this branch. It compared all six orders of an ambiguous three-episode batch and tested changes over repeated sleep cycles. Sleep separated the 60% firing threshold from the evidence it retained. When a prototype received new observations, old feature counts, event counts, and the effective observation count faded together with a default half-life of 16 new episodes for that prototype. Very weak evidence was retired.

- All six orders produced the same summaries. This verifies invariance to arrival order within a batch. The canonical grouping heuristic and the division into sleep batches can still affect which groups form.
- A detail seen in 11 of 20 episodes stayed below the readout threshold, then became recallable after five further supporting episodes and one sleep cycle.
- When the later event switched, the circuit abstained after the first sleep, predicted the new event after the second, and retired the previous event evidence after the seventh. Each sleep in this test received ten episodes with the new outcome.
- A separate run with 32 distinct prototypes predicted all 32 associated events after two sleep cycles.

In this circuit the candidate associations and inhibitory links are specified by the graph. Relabelling positions with a fourth spatial coordinate would leave those links the same. A spatial comparison would need a locality rule and matched budgets for neurons and connections.

## 1. Build the retention benchmark

Keep the current `A → B → C` experiment as a baseline. Add a runner that trains a block of associations, freezes learning, resets transient activity, and probes every cue after each block. Use two chains in one lattice with the option to teach a bridge between them. Include physically nearby distractors that receive the same number of presentations as target patterns.

| Experiment | Change | What to measure |
| --- | --- | --- |
| Blocked vs interleaved training | Present the same pairs equally often in different orders. | Old and new recall after each block. |
| Spaced practice | Give selected old pairs a small number of refreshers at fixed intervals. Keep total presentations matched when comparing schedules. | Recall gained per refresher and its effect on learning new pairs. |
| Retention across gaps | Leave a cue unused for increasing numbers of unrelated training presentations. Probe it without updating links. | Retention curve and the point at which the association stops evoking its target. |
| Relearning | After a gap, reteach the old pair. Give a fresh, equally difficult pair the same number of presentations. | Presentations needed to reach the same recall criterion. |
| Interference | Vary the number of learned pairs, how much their patterns overlap, and whether their bridges are trained. | Fraction of intended targets recovered and unrelated patterns activated. |
| Pairing and geometry controls | Shuffle pairings while holding presentation counts fixed. Repeat over mirrored and seeded placements with matched distances. | Whether recall tracks the experienced pairing, the placement, or both. |

Use fixed seeds and inspect a complete cue-by-response matrix. Record recall latency, the fraction of active nodes, and whether activity settles within the probe window. A network that activates every pattern would have high target recall and high false recall. Report both.

## 2. Keep dormant links and compare learning rules

Start with a positive floor for learned excitatory weights and keep every formed connection in the graph. Decay only during continued training for the first comparison so that running a frozen probe gives the same result twice. Keep membrane leak separate from synapse decay. Membrane charge can reset between experiences while the synapses persist.

For a learned excitatory link that missed `n` training updates, an initial rule is `effective_weight = floor + (weight - floor) * retention**n`. When its endpoints co-fire again, apply potentiation to that effective weight and record the update. Choose the floor by checking the combined drive of multiple weak links. Even individually weak connections can cause false recall when many fire together. Track the formed-link count and the count near the floor separately.

| Experiment | Comparison | What would support the change |
| --- | --- | --- |
| Positive floor | Current pruning rule, no decay, and decay to a floor with no deletion. | A dormant link survives, then recovers faster than learning the same association from scratch. New learning and false recall stay measurable alongside it. |
| Use-dependent protection | Give repeatedly reinforced links a slower decay rate. Compare with a uniform rate under the same schedules. | Frequently used memories retain an advantage while new pairs still become reliable. |
| Fast and slow strength | Try a bounded fast component for recent experience and a slower component that grows with repeated co-firing. | Better retention across blocks at a comparable false-recall rate. This is a later variant once the single-rate rule is measured. [Benna and Fusi, *Computational principles of synaptic memory consolidation*](https://arxiv.org/abs/1507.07580) |
| Effector threshold | Sweep the output threshold or decision margin using validation probes. Compare with the same weights and unchanged feedback. | Fewer false responses on unfamiliar cues, with the abstention rate shown beside recall. |
| Dormant-link cost | Compare eager per-tick updates with evaluating elapsed decay when a link is used. | Matching weights and outcomes, with measured runtime and memory as the graph grows. |

Verify that a formed link remains in a saved and reloaded model after long disuse, and that its strength can increase again. Log the effective weight along a representative route before and after a target falls silent. This helps distinguish weak transmission from interference elsewhere in the lattice.

## 3. Teach the first image-to-word associations

Begin with a few visually distinct icons and labels such as `horse`, `dog`, and `car`. Use a simple encoder that maps a normalized small bitmap to a sparse visual pulse pattern. Assign each word its own output pattern of comparable size. Keep the first visual and word patterns in regions where local links can connect them. Vary their placement within that constraint when testing. Output pattern IDs can be rendered as words by a fixed decoder. This first milestone is word selection from a small vocabulary.

A training manifest should give each example an image path, word, and split, with an optional source or subject group for related images. The data loader passes only image pixels to the visual encoder. During training, present the image pulses together with the word pulses, reset transient activity, and repeat over many examples. During evaluation, present just the image, freeze learning, and let the output activity determine the response. The word in the manifest is used later for scoring. Save a learning curve over presentations per association and include an option to abstain when no word pattern is strong enough.

| Experiment | Setup | What to learn |
| --- | --- | --- |
| Familiar-image recall | Teach several image-word pairs and probe each training image by itself. Include an untrained image and shuffled pairings. | Whether the lattice can learn an arbitrary pairing from experience and emit its associated word. |
| Label permutation | Change which word is paired with each icon, then train a fresh lattice. | Whether the learned output follows the supplied pairing. |
| Partial and noisy recall | Train larger visual patterns. Hide a patch, drop active cells, or add a few distractor pulses at probe time. | How much visual evidence is needed before the correct word is recovered. [Hopfield, *Neural networks and physical systems with emergent collective computational abilities*](https://www.dna.caltech.edu/courses/cs191/paperscs191/Hopfield82.pdf) |
| Held-out shapes | Train on icons rendered in several styles or poses. Split by original drawing or subject before making transformations. | Whether the representation supports recognition of new examples within a category. |
| Real photographs | Move to a small balanced subset of CIFAR-10 containing `horse` and confusable classes such as `deer` and `dog`. Use the training split for fitting and validation and reserve the test split for the final evaluation. | Whether the association generalizes beyond the toy icons. [Official CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html) |
| Encoder comparison | Compare downsampled pixels, local contrast features, and a separately identified frozen vision encoder. Add nearest-neighbour recall on the same input representation. | How much performance comes from the visual representation and how much the lattice adds. |
| Add a word later | Train the initial vocabulary, introduce a new word and images in a separate block, then probe both sets. Include a small refresher condition. | Whether the retention rule helps when acquiring a new category. |
| Delayed pairing | Introduce a delay between image pulses and word pulses. Compare simultaneous co-firing with a short local trace of recent activity. | Whether the lattice can learn that a word refers to something it saw a few ticks earlier. |

Keep familiar-image recall separate from held-out recognition. Report per-word accuracy, a confusion matrix, and the abstention rate. Include unfamiliar images and visually similar categories. Fit preprocessing and output thresholds using training and validation data, with the test set kept for the final comparison.

## 4. Extend the model when the benchmarks expose a limit

- **Learn through intermediate nodes.** Move image and word regions beyond direct neighbour range. Compare the current co-firing rule with a rule that preserves a short local trace of recent spikes. Probe which intermediate links carry the response by removing or suppressing them in a copy of the trained network.
- **Use context to resolve ambiguity.** Pair the same cue with two words under different context patterns. Probe both contexts and the cue on its own. Score cross-context errors and abstentions.
- **Compare learned and supplied replay.** First use a fixed schedule of old examples. Later test whether internally reactivated patterns help retention during idle periods. Match the replay budget and measure whether mistaken recalls get reinforced.
- **Scale local computation.** Compare active-node processing and elapsed-time decay with whole-lattice updates. Measure visited nodes, formed links, memory, and elapsed time. Consider a Rust implementation once profiling identifies a bottleneck that matters, using the same fixtures and spike traces to check equivalence.

## Local Git checkpoints

| Checkpoint | Contents and reproducible result |
| --- | --- |
| Preserve the current lattice experiments | The existing Python scripts, README, and this roadmap. Run the spiking and cued-recall demos as a reference. |
| Measure sequential retention | A seeded runner with blocked and interleaved schedules, controls, and a reproducible forgetting curve. |
| Keep and recover dormant links | The floor-based learning rule, checkpoint round-trip, and relearning comparison against the existing rule. |
| Learn image-to-word pairs | A small example manifest, training and probing commands, and learning curves for familiar and held-out pictures. |

Record the Git revision, Python version, example manifest version, seeds, training order, learning-rule parameters, and probe settings with each benchmark result. Keep downloaded datasets, generated traces, and model checkpoints outside the source commits. Small deterministic fixtures can go in Git alongside the experiment they support.

## Intrinsic neuronal threshold plasticity

This experiment started from stable main at `4d71e5e` and used Python 3.14.7. The 162 existing tests passed both before and after exposing membrane retention, potentiation rate, and synaptic retention as node properties. The original associative spike trace and the delayed-report and delayed-matching outputs matched exactly across that change.

The baseline keeps each circuit's construction thresholds. In the original unrestricted runs, the fixed treatments multiply each threshold by an independently seeded factor within ±2% or ±8%, using the same random draws at both amplitudes. The adaptive treatment starts with construction thresholds. During wake, each eligible neuron counts ticks with positive net drive and how often it fired on those ticks. After at least 32 waking ticks, the harness schedules intrinsic sleep at the next trial boundary. A neuron with at least four driven ticks in the window can move its threshold by 0.25% of its original value. A response fraction below 25% lowers the threshold and one above 75% raises it, with bounds of 90–110% of construction. A training phase also flushes the final partial window. The update uses only local drive and spikes. The harness supplies sleep timing, and the existing environments supply sensory inputs and rewards. Sleep in this experiment performs threshold updates without replay. Node identities, available connections, and the rules for synaptic learning are shared across treatments.

### Frozen evaluation

Each benchmark used the same six seeds per treatment and budget. Seeds 17, 19 and 23 formed the pilot group, and seeds 59, 61 and 67 formed a second group specified before the runs. Each seed trained its own circuit where the benchmark uses seeded wiring or schedules. Associative recall uses a fixed layout and training order. Delayed reporting probes held-out masks and delays of 8, 16 and 42 ticks. Delayed matching probes eight pairs per seed excluded from reward training, first with the original reward rule and then after reversing it. All probes freeze both synaptic and intrinsic learning.

| Extended-budget outcome | Baseline | Fixed ±2% | Fixed ±8% | Adaptive | Adaptation frozen from start |
| --- | ---: | ---: | ---: | ---: | ---: |
| Association, cue A activates C after training A+B and B+C | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 |
| Same probe with B→C links cut | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 |
| Association, cue A activates D after subsequent C+D training | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 |
| Delayed report, old signs after training new signs | 144/144 | 0/144 | 0/144 | 0/144 | 144/144 |
| Delayed report, new signs | 144/144 | 0/144 | 0/144 | 0/144 | 144/144 |
| Delayed matching, original reward rule | 22/48 | 25/48 | 22/48 | 24/48 | 22/48 |
| Delayed matching, after rule reversal | 23/48 | 23/48 | 24/48 | 21/48 | 23/48 |

At both budgets, cue A continued to activate C after C+D training, then reached D through a third hop. In the greater fixed treatment, firing crossed learned B→C links in networks where the largest relative threshold gap on those links was 11.4 percentage points. The link-cut control establishes a functional contribution from B→C. The adaptive rule raised the driven cells' thresholds together in this layout, so that treatment gives limited evidence about associations across strongly differentiated neurons.

Delayed-report actions failed in all three threshold-changing treatments at both budgets. At the extended budget, restoring construction thresholds on the trained networks recovered correct recognition of every new sign. Correct reports recovered to 65/144 for either fixed treatment and 127/144 for the adaptive treatment. Shuffling relative threshold changes across cells recovered 0/144, 0/144, and 20/144 respectively. Threshold placement affected how the learned circuits expressed their associations. The report circuit contains fixed relays with a threshold of 1.0 driven by links of weight 1.0, so even small increases can interrupt propagation. Restoring thresholds left a residual action deficit, consistent with altered activity during training. The construction-threshold baseline also scored 72/144 when a competing recognised sign followed the target, showing a limit of the existing retention circuit.

Delayed matching scored 25/48 before training in every treatment. No treatment demonstrated reliable learning of the relation or its reversal. At the short budget, scores after the initial rule ranged from 24/48 to 27/48, and scores after reversal ranged from 23/48 to 24/48.

### Activity and cost

At the extended budget, 20–24 of 53 delayed-report neurons and 27–31 of 46 delayed-matching neurons changed thresholds on the second group of seeds. Each task's learned factors reached the 0.90 and 1.10 bounds across these runs. Across active cells in those brains, the correlation between final threshold factor and the fraction of spikes on ticks without an external pulse or current ranged from −0.36 to −0.32 for delayed report and −0.71 to −0.64 for delayed matching. These correlations mix prewired cell populations and do not establish specialisation for persistent activity.

The table gives per-run medians for the extended-budget second seed group. Timing runs include instrumentation and were separate from Python allocation tracing. Transmissions count training-time traversals of synapses. In the association task, training resets between single-tick paired presentations, so propagation is exercised during probes.

| Benchmark and treatment | Training ms | Evaluation ms | Sleep ms | Active nodes / total | Active synapses / final total | Transmissions | Intrinsic updates | Peak traced KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Association, baseline | 9.3 | 0.66 | 0.003 | 8/48 | 0/96 | 0 | 0 | 58.6 |
| Association, adaptive | 9.4 | 0.66 | 0.020 | 8/48 | 0/96 | 0 | 64 | 62.0 |
| Delayed report, baseline | 52.6 | 16.60 | 0.088 | 49/53 | 80/80 | 27,424 | 0 | 237.0 |
| Delayed report, adaptive | 41.8 | 12.40 | 0.386 | 44/53 | 70/80 | 12,816 | 345 | 234.2 |
| Delayed matching, baseline | 432.7 | 2.43 | 0.185 | 46/46 | 580/580 | 1,351,413 | 0 | 186.2 |
| Delayed matching, adaptive | 495.2 | 2.43 | 1.579 | 46/46 | 580/580 | 1,368,379 | 705 | 189.4 |

The delayed-report treatment did less propagation as it lost the ability to report. The adaptive delayed-matching run took about 14% longer during training with similar numbers of transmissions. The additional wake work scales with driven positions, and the additional sleep work scales with positions driven during the window.

Keep the construction-threshold defaults. These threshold treatments produced no reliable net benefit and substantially degraded an established capability. The combined treatment, learned membrane integration, and learned synaptic retention remain untested. Room acquisition and return, selective memory, isolated delayed credit, and cooperative communication were outside this threshold pilot. An independent membrane-retention treatment would test temporal integration without modifying firing thresholds, and a circuit sensitivity control could quantify how much propagation margin the delayed-report relays require.

Run `python3 -m experiments.intrinsic_plasticity` with `--benchmark delayed-report` or `--benchmark delayed-matching`, using budgets of 128 and 512 or 512 and 2048 respectively. The `association` benchmark used the removed `4 × 12` lattice; its results above are historical. This command reproduces the longer delayed-report run on the second group of seeds.

```sh
python3 -m experiments.intrinsic_plasticity --benchmark delayed-report \
  --budget 512 --seeds 59 61 67 \
  --treatments baseline modest greater adaptive adaptive-frozen \
  --include-fixed-infrastructure \
  --output intrinsic-delayed-report.json
```

Use `--measure-memory` on a separate run for peak traced allocations. Each JSON record includes the treatment, seed, budget, frozen probe results, resource counters, and per-neuron initial and final threshold factors and spike counts.

### Why delayed reporting regressed

Several fixed connections in the recognition and recurrent-memory paths deliver exactly 1.0 to a cell whose construction threshold is also 1.0. The baseline cell fires on equality. In seed 59, a sign excited its recognition relay with net drive 1.0 on tick 2. The relay started at zero membrane potential and was ready to fire. At an adaptive threshold of 1.0025 it stayed silent. With thresholds altered only in the memory ring, the same sign reached the ring before a successor failed on the same 1.0 drive. One missed spike ends the ring's activity for that trial.

The sleep controller itself can alternate a relay between passing and blocking. During the first sign-training block, the excitatory relay at `(3, 0)` fired on all six driven ticks in the first window, so sleep raised its threshold from 1.0 to 1.0025. It fired on zero of the six driven ticks in the next window, so sleep brought the threshold back to 1.0. The cycle repeated at wake ticks 99 and 132, with the same trace in all six seeds. A smaller positive rate would still cross this circuit's zero-margin boundary.

Frozen probes used the same seeds, signs, and delays as the pilot. All six seeds and each of the two budgets reproduced the original regression and full-restoration scores. The table reports correct new-sign actions at the extended budget.

| Frozen intervention | Fixed ±2% | Fixed ±8% | Adaptive |
| --- | ---: | ---: | ---: |
| Treatment as trained | 0/144 | 0/144 | 0/144 |
| Baseline-trained synapses with treatment thresholds | 0/144 | 0/144 | 0/144 |
| Baseline-trained synapses with treatment threshold increases applied only at fixed-link targets with zero construction margin | 0/144 | 0/144 | 0/144 |
| Treatment-trained synapses with only those threshold increases capped at construction values | 65/144 | 65/144 | 127/144 |
| Treatment-trained synapses with all construction thresholds restored | 65/144 | 65/144 | 127/144 |
| Construction thresholds and baseline-trained readout-to-motor weights | 144/144 | 144/144 | 144/144 |

The selective cap restored recognition and the expected readout spike on all 144 probes. Isolating altered thresholds to the rings on a baseline-trained network reduced ring activity at the go cue to 12/144 for either fixed treatment and 36/144 for the adaptive treatment. Recognition stayed at 144/144 in that control. Port thresholds could also block the handoff. Isolating threshold changes just to the final readout, go, or motor group produced no loss of correct reports.

There was also an effect on training. Across 3,072 new-sign reward trials at the extended budget, the two corresponding readouts fired 3,072 times in baseline training, zero times in either fixed treatment, and 26 times in the adaptive treatment. A readout spike provides the eligibility for reward to change its motor links. Both weights stayed at 0.20 for every new-sign output in the fixed treatments. The motor-weight swap pinpoints the residual errors after signal propagation was restored.

The separate A+B/B+C benchmark has convergent input. In the six-seed extended run, the B and C pattern cells received 1.30 drive on their recall ticks from pairs of learned links. The smallest measured drive margin across their firing thresholds was about 0.225 even with the ±8% treatment. That difference in propagation margin explains why disrupting a fixed relay in delayed report did not predict disruption of multi-hop recall in the association layout.

The diagnostic restores thresholds and copies weights only in frozen counterfactuals. It logs per-tick input, membrane potential, refractory state and spikes for representative trials, along with sleep-time threshold changes and per-stage outcomes. To reproduce the extended run, use the following command.

```sh
python3 -m experiments.delayed_report_diagnostics --episodes 512 \
  --include-fixed-infrastructure \
  --output results/delayed-report-diagnostics-512.jsonl
```

### Intrinsic plasticity with fixed relays

Cell construction now marks wired infrastructure. The threshold experiment excludes these cells from innate variation, sleep-time adjustment, and the post-training threshold shuffle by default. The designation applies to the cell's intrinsic settings. Outgoing synapses on a fixed sensory or readout cell can still learn through the existing synaptic rules.

In delayed report, the sensory and go inputs, recognition relays, memory ports, prewired ring, and go-gated readouts are fixed. The four cells integrating learned sensory evidence and the two motor cells remain eligible. Delayed matching fixes its sensory inputs and leaves its recurrent and motor cells eligible. The associative lattice uses the same open population as the prior experiment. The treatment uses the existing circuit declarations and local spike history without using sign identity, reward rules, or benchmark scores to choose which cells may adapt.

The matched rerun used six seeds at both training budgets, with the same environmental schedules and seeded threshold draws. Both amounts of innate variation and the adaptive treatment reported **144/144** old signs after new training and **144/144** new signs at each budget, matching baseline. All 47 fixed cells in each delayed-report brain retained their original thresholds. At the extended budget, each adaptive brain changed thresholds in four to six of its six eligible cells. The competing-sign probe remained at 72/144 for all treatments. Multi-hop recall remained intact, and delayed matching and reversal showed no reliable improvement.

This first protected sweep still varied the motor effector thresholds. The map labels it **Relay-only protection**. Use `--include-fixed-infrastructure` to reproduce the unrestricted regression and threshold traces. This result establishes compatibility with the existing delayed-report capability. Further behavioural or causal evidence is needed to establish useful specialisation.

### Replay a neuronal map

Generate the map from one or more delayed-report diagnostic JSONL files. Include both protected and unrestricted runs from the same budget and seeds to compare them.

```sh
python3 -m experiments.neuronal_map protected.jsonl unrestricted.jsonl \
  --output neuronal-map.html
```

Open the resulting file in a browser. The map replays the recorded trial tick by tick, with a green outline for each spike. Amber and blue show raised and lowered thresholds in the selected replay profile. Select a cell to inspect its input, membrane potential, threshold and sleep history. The outcome table compares frozen probes across the selected seeds, including the control that restores construction thresholds after training.

If a file preview blocks JavaScript, add `--serve 8765` to the command and open the printed localhost address in your browser.

### Matched benchmark sweep

The sweep compares construction thresholds, protected ±2% and ±8% innate variation, and protected sleep-time threshold adaptation. The same seeds, environmental schedules, training budgets, and frozen panels are used across treatments within each benchmark. No threshold updates are made on probe inputs. Delayed report holds out masks and delays, delayed matching holds out pairs, and cooperative coordination holds out clutter. The corridor and selective-memory probes reuse their environments and measure frozen performance on known task inputs.

Fixed infrastructure retains its construction thresholds. The extended setup also marks cooperative sensory receptors, the guided signal-memory and navigation relays, the prewired selective-memory ring, and the fixed parts of the sign write gate. The cooperative circuits can grow new receptors during training. Newly added cells are enrolled at construction, so only eligible cells receive intrinsic variation. Existing outgoing synaptic learning and reward rules apply to both fixed and eligible cells. Cooperative trials apply the local threshold update at their existing 16-trial sleep boundaries. The other benchmarks use short wake windows and apply changes at their respective trial boundaries.

| Frozen probe | Baseline | Fixed ±2% | Fixed ±8% | Adaptive |
| --- | ---: | ---: | ---: | ---: |
| Association, cue A activates D after learning C+D | 6/6 | 6/6 | 6/6 | 6/6 |
| Delayed report, old signs after new training | 144/144 | 144/144 | 144/144 | 144/144 |
| Delayed report, new signs | 144/144 | 144/144 | 144/144 | 144/144 |
| Delayed matching, held-out pairs after reversal | 23/48 | 23/48 | 24/48 | 21/48 |
| Temporal context, both learned histories | 148/288 | 150/288 | 145/288 | 148/288 |
| Room coordination, main room after acquisition | 408/432 | 408/432 | 408/432 | 408/432 |

### Neglected-action resampling with a decaying motor trace

**Question.** Can a local action-recency trace release an avoidance trap when
the reward surprise is low, and can it do so at the same exploration budget as
ordinary action noise?

**Mechanism.** `exploration="action-recency"` stores a transient trace on each
motor neuron. At every learning decision the trace decays, an incoming current
favours less recent effectors, and the winning motor increases its trace. The
current uses only local motor history and readout drive; it receives no reward,
safe-action, species or season signal. Frozen choices neither use nor update the
trace, and `ablate_context()` clears it. The default gain is 1.0 and decay is
0.9. Broader Gumbel noise is the comparison condition. The experiment harness
only records decisions, non-greedy selections, outcomes and the day of the first
safe meal.

**Protocol.** Six seeds ran `full-fast10` in standard, broad-noise and
action-recency conditions. The first protocol used six 30-day cycling seasons,
the second used six 60-day seasons, and the stationary control used one 60-day
season. Measures were net utility, the fraction of choices that differed from
the non-noisy winning drive, first meal of the newly safe species after the
first switch, cumulative utility before that meal, and early performance on
first exposure and return. At 60 days broad noise and recency were closely
matched at 0.167 and 0.168 non-greedy choices respectively.

| 60-day condition | Net | Exploration | Day of first safe meal | Cost before meal |
| --- | ---: | ---: | ---: | ---: |
| standard noise | 0.50 | 0.097 | 37.50 | -6.33 |
| broad noise | -14.83 | 0.167 | 18.50 | -4.50 |
| action recency | -7.33 | 0.168 | 25.33 | -5.67 |

At the matched budget, recency made the first safe meal earlier than standard
noise and had substantially better utility than broad noise. It nevertheless
made that meal later and accumulated more cost than broad noise, while remaining
worse than the standard policy overall. Early first-exposure and return net
were -5.83 and -5.33, so the trace did not add useful savings.

The 30-day cycling run repeated the trade-off: standard, broad and recency nets
were -2.00, -8.17 and -6.50. Recency first sampled the switched safe food on
day 13.33, compared with 15.00 for broad noise and 8.33 for standard noise.
The stationary control scored 7.17 for recency versus 8.00 for standard noise
and 5.17 for broad noise. Exploration rates were not identical across every
regime (0.192/0.174 on short seasons and 0.200/0.239 in the stationary
control), which limits those two comparisons.

A post-hoc gain sweep at 60 days produced the same directional trade-off:
lower gains sampled later but protected utility; higher gains sampled earlier
while increasingly eating toxic food. Gain 0.5 scored +6.67 with a 0.119
exploration rate, but this was selected after observing outcomes and is not
evidence of a robust default.

**System ablations.** The motor trace itself does not read reward, replay or
prediction state; the focused three-action unit test reopens weak motors with
an otherwise baseline `CooperativeBrain`. Its useful behavioural effect is
nevertheless not independent of the surrounding learner:

| 60-day, six-season condition | Net | Day of first safe meal | Safe / toxic meals after switch |
| --- | ---: | ---: | ---: |
| full, fast reward 0, standard | -19.67 | 27.17 | 3.83 / 15.17 |
| full, fast reward 0, recency | -30.17 | 21.50 | 5.33 / 17.00 |
| full, fast reward 10, standard | 0.50 | 37.50 | 4.67 / 9.50 |
| full, fast reward 10, recency | -7.33 | 25.33 | 7.83 / 12.83 |

Recency alone obtains evidence sooner, but without fast synaptic reward memory
that evidence does not persist strongly enough to compete with the learned
ignore policy. It therefore creates more trials and more toxic meals without
forming a useful preference. With fast memory 10, a sampled safe outcome can
briefly strengthen `eat`, but the same operation applies after action selection
regardless of whether the cue is safe. The trace consequently supplies samples;
the reward system decides whether those samples become useful or harmful.

The six-seed systems sweep separated the other dependencies:

| Recency systems, fast reward 10 | Net | First safe day | Safe / toxic after switch |
| --- | ---: | ---: | ---: |
| reward | -18.17 | 27.17 | 4.50 / 10.67 |
| short-term + reward | -8.50 | 19.17 | 8.83 / 13.17 |
| replay + reward | -14.83 | 38.00 | 1.33 / 11.00 |
| prediction + reward | -14.17 | 35.67 | 3.50 / 12.67 |
| short-term + reward + replay + prediction | -7.33 | 25.33 | 7.83 / 12.83 |

Short-term synaptic dynamics are the material non-reward dependency. During
the first switch, reward-only recency decisions had 0.740 mean active
`eat`/`ignore` drive margin, versus 0.398 with short-term dynamics. Reward-only
also retained 4.925 active associative relays per decision versus 2.431 with
short-term dynamics. The recurrent depletion therefore makes the existing
preference less dominant and gives the recency current enough influence to
release ignored actions. Replay and prediction did not reproduce that effect.

The remaining failure is not a shortage of action currents. The trace is
stored on the two motor neurons, so it encourages `eat` after recent `ignore`
and vice versa for every observation. In the first switch, recency and broad
noise used `eat` on 7.83 and 7.67 safe presentations but on 12.83 and 15.83
toxic presentations respectively. Of recency's toxic meals, 7.33 per season
were non-greedy. A resampling opportunity created by an `ignore`-dominated
policy is therefore spent without regard to which species is present. Broad
noise can encounter the switched safe cue earlier by chance, whereas the
deterministic global trace may arrive at that cue while its `ignore` phase is
active.

**Decision.** Action recency can release a formerly ignored motor action
without waiting for surprise, but action coverage alone is not enough: the
saved cost before the first safe meal does not offset indiscriminate eating
after the release. The mechanism remains opt-in. This result does not support
making it the integrated default or claiming that the brain learned when a
resample is informative. It should also not be interpreted as a standalone
exploration module: its behavioural quality depends materially on short-term
synaptic dynamics and fast reward memory. A sensory-state-local and
outcome-conditional trace is a narrower next hypothesis, but it should remain
a neural mechanism rather than an external safe-action selector.

```sh
python3 -m experiments.seasonal_foraging --season-days 30 \
  --conditions full-fast10 full-fast10-broad full-fast10-action-recency
python3 -m experiments.seasonal_foraging --season-days 60 \
  --conditions full-fast10 full-fast10-broad full-fast10-action-recency
python3 -m experiments.seasonal_foraging --season-days 60 --seasons 1 \
  --conditions full-fast10 full-fast10-broad full-fast10-action-recency
```
| Room coordination, main room after annex training | 240/432 | 240/432 | 240/432 | 240/432 |
| Room coordination, new annex after training | 396/432 | 396/432 | 396/432 | 396/432 |
| Delayed coordination, return to main room at 101 ticks | 312/432 | 312/432 | 312/432 | 312/432 |
| Delayed coordination, annex at 101 ticks | 396/432 | 396/432 | 396/432 | 396/432 |
| Sign retention, old and new sign recall combined | 144/144 | 144/144 | 144/144 | 144/144 |
| Sign retention, navigation with direct cues | 192/192 | 132/192 | 132/192 | 192/192 |
| Sign retention, learned picture changes the navigation goal | 72/72 | 36/72 | 36/72 | 72/72 |
| Selective memory, reaches goal after useful channel changes | 192/192 | 152/192 | 160/192 | 192/192 |
| Detour with delayed credit | 600/600 | 550/600 | 500/600 | 600/600 |
| Detour with final-action credit | 0/600 | 0/600 | 0/600 | 0/600 |
| Corridor after beacon reversal and retraining | 600/600 | 600/600 | 600/600 | 600/600 |
| Large association circuit, held-out recall at 3,072 signs | 5,045/12,288 | 5,041/12,288 | 5,020/12,288 | 5,045/12,288 |

The simple associative route still depends on its learned B→C links. Cutting those links removed all six indirect A→C recalls for each treatment. Delayed matching stayed near chance before and after reversal. In temporal context, clearing the state reduced every treatment to 144/288, and the small intact advantage showed no consistent improvement across treatments.

Fixed variation affected action learning even when sign recognition remained intact. In the historical integrated navigation experiment, restoring all thresholds after training left seeds 11 and 22 at 12/32 under either fixed amplitude. A matched training control that varied just the motor thresholds reproduced 12/32 on both seeds. Varying only the eligible evidence cells scored 32/32 on both seeds. Frozen restoration also failed to recover the selective-memory and delayed-credit regressions on the failing seeds checked. The removed selective-memory gate scored channel choice with external reward bookkeeping, and the detour's cue latch was external scaffolding. These historical experiments measured the impact of intrinsic thresholds within those former protocols.

All four treatments lost the same amount on return to the main room after 4,096 trials per room. Disconnecting communication after the initial room reduced joint success to 132/432 in every treatment. Delayed coordination trained with a 12-tick gap. At a 101-tick evaluation gap, cutting recurrence reduced return performance from 312/432 to 120/432 in every treatment. In two extended immediate-coordination runs with 12,000 trials per room, baseline and adaptive each scored 144/144 after first-room acquisition, 120/144 on return, and 120/144 in the annex.

The large benchmark used 16,384 instantiated neurons and two independent seeds. All 3,072 eligible evidence neurons changed thresholds with adaptation. At the last checkpoint, every treatment recalled 3/16 probes from the earliest signs and 15/16 from the most recent signs. The adaptive run matched baseline on overall recall. Competitive sensory encoding is existing experimental scaffolding and was fitted from the same training samples in each matched run.

Across the sweep, protected sleep-time adaptation preserved the established capabilities measured here. Scores on delayed matching and temporal context showed no reliable benefit, and the large run still forgot early signs. The results support the infrastructure constraint and do not yet demonstrate useful emergent specialisation.

The current `experiments.intrinsic_suite` choices, verified against its CLI,
are `association`, `delayed-report`, `delayed-matching`, `temporal-context`,
`room-and-communication`, `delayed-coordination`, and `reversal`. The four
former suite benchmarks `sign-retention`, `selective-memory`, `delayed-credit`,
and `scale` were removed because they depended on legacy task-specific
circuits/scaffolds that are no longer in this branch. Their recorded scores
above are historical only and cannot be reproduced by the current suite.
Remaining suite choices also do not reproduce the deleted control paths.
Each JSONL row records the seed, treatment, scores, elapsed time, and
per-lattice counts of fixed, eligible, active, and changed neurons, as well as
sleep updates and synaptic transmissions.

```sh
python3 -m experiments.intrinsic_suite delayed-report \
  --seeds 11 22 33 59 61 67 \
  --output results/intrinsic-suite.jsonl
```

This current runner accepts a benchmark name plus `--budget`, `--seeds`,
`--treatments`, and required `--output`; the old `--vary-only` control option
is not available.

### Preserve motor effector thresholds

The motor-only training control reproduces the navigation regression while the evidence-only control preserves navigation. Motor cells are the final action interface. Several motor circuits use a construction threshold of 0.04 with a reward-plastic input weight floor of 0.04. When a floor-weight input is the only drive, a small positive shift can prevent the winning action from firing. A shift can change which actions receive credit during training even if restoring the original thresholds at evaluation has no effect on the resulting policy.

The tested circuits now hold effector thresholds at their construction values. The existing action competition and reward updates on incoming synapses still operate. Evidence neurons, recurrent computational neurons, and reward-learning relays remain eligible for intrinsic changes. The explicit motor-only control described in the historical measurements is not exposed by the current suite CLI.

In the historical sweep, the selective-memory, delayed-credit detour, and corridor fixture had no cells eligible for intrinsic threshold changes under this boundary. They still trained their existing synapses and could verify behavioural compatibility; they provided no evidence for intrinsic specialisation. The updated map showed all 49 fixed cells in delayed report and the four eligible evidence cells. The older relay-only and unrestricted recordings are preserved as measurements, but are not selectable through the current suite CLI.

| Previously regressing frozen probe | Relay-only protection, ±2% | Relay-only protection, ±8% | Relays and effectors protected, either amplitude |
| --- | ---: | ---: | ---: |
| Integrated navigation with direct cues | 132/192 | 132/192 | 192/192 |
| Integrated navigation, learned picture changes the goal | 36/72 | 36/72 | 72/72 |
| Selective memory, reaches goal after useful channel changes | 152/192 | 160/192 | 192/192 |
| Detour with delayed credit | 550/600 | 500/600 | 600/600 |

Each regression rerun used the same six seeds and training budgets. All six eligible evidence neurons in integrated navigation retained their seeded threshold variation. Sleep-time adaptation changed two evidence thresholds per seed, matching baseline on both navigation probes.

The full verification repeated 248 matched runs across 11 benchmarks and four extended room runs. The earlier outcome totals for recall, delayed matching, temporal context, reversal, and cooperative communication were reproduced. At 16,384 cells, adaptive recall again matched baseline at 5,045/12,288. Fixed ±2% and ±8% remained slightly lower at 5,041/12,288 and 5,020/12,288. All 167 software regression tests passed.

### #18: sequential knowledge stability

The question was whether the learner can preserve an acquired skill while
remaining able to learn several later skills. A/B use the same two stimuli and
actions but opposite mappings; each has a distinct, visible sensory context.
C and D introduce new stimulus sets and contexts. Background features vary.
The environment provides observations, actions and ordinary scalar reward; it
does not supply task labels beyond the context cue. Frozen probes run on
clones and never train the learner. Blockwise probes distinguish non-acquisition
from a skill that was learned and then lost.

Each main condition used six seeds (17, 29, 47, 59, 61, 67), both A→B and
B→A orders, 4,096 or 8,192 examples per skill, and checkpoints at 64 through
the full budget. Independent A/B training verified learnability. An
externally interleaved A/B condition was a positive rehearsal control. Each
frozen panel contains 256 cases per skill.

The integrated baseline independently acquired A and B at 1.0 accuracy in
all six seeds. After A→B training, B reached 1.0 while A fell to 0.0 after
4,096 B examples; after B→A, the original B skill averaged 0.094. After
training C and D, those forgotten skills remained near zero while the newer
skills reached 1.0. The interleaved positive control retained mean accuracies
of 0.945 on A and 0.971 on B. This is direct evidence of learned-then-lost
knowledge in the sequential condition, rather than failure to learn A or B.

The existing reward synapse already has decaying edge-level eligibility,
labile and stable components, reward-dependent tag capture, and periodic
consolidation. I added `synaptic_inertia`, which scales updates according to
the existing stable component. A symmetric sweep from 1 to 512 showed a clear
retention–plasticity range. Weak settings delayed loss but did not prevent it.
At 512, after 4,096 examples each of B, C and D, A averaged 0.919 in A→B and
0.958 in B→A; all later skills reached 1.0. A 256-case probe follow-up then
extended each skill to 8,192 examples. A remained at 0.918 in A→B and 0.839
in B→A, while B/C/D each scored 1.0 in both orders. Thus this local mechanism
substantially reduces forgetting while preserving later acquisition on this
task sequence; it does not eliminate all forgetting, particularly in the
reverse order.

I also tested the proposed STC-style asymmetry: stable contacts receive a
1.1 potentiation multiplier; depression is damped by inertia; positive
eligibility×reward above 0.5 captures labile strength into stable strength;
otherwise labile strength relaxes toward the stable baseline by 10% at a
consolidation boundary. A prediction error with eligibility above 0.5
temporarily reduces inertia to 10% and can reconsolidate a contradicted
contact. With this release active, A retention fell to about 0.51 in both
orders after 8,192 examples per skill, although B/C/D stayed near ceiling.
Disabling error-triggered release raised A retention to 0.815 in A→B, but
later skill scores declined; in B→A, the old B skill averaged 0.858 and A
0.605. The asymmetric variant did not beat symmetric inertia. Its sensitivity
to surprising outcomes is a useful failure result: opening protected contacts
too readily can recreate interference.

This mechanism is a functional neural approximation. It uses the brain's
eligibility and reward pathways, but it does not model protein synthesis or
physical spine remodeling. The coefficient is an experimental parameter, not
a biological timescale. The task set is small and context cues make tasks
distinguishable; broader game transfer and noisy-rule correction remain
untested.

### Self-initiated replay and interleaving

The current engine already starts a brief replay internally after at least 16
quiet ticks, on a periodic schedule, using recent replay activity and noise.
Observed input cancels that replay. This can produce activity between
observations without an environment naming a memory. It does not yet select
an old situation because the active situation is similar: its trigger is
quiet-time scheduling, not cue overlap or prediction error. The long A/B
training blocks provide observations every few ticks, so the sequential
stability results above do not test the quiet-time replay pathway. In the
earlier #17 screens, replay omission had no consistent effect, which also
does not establish that this replay mechanism protects knowledge.

A useful next test is endogenous, context-sensitive pattern completion. A
partial familiar cue or the brain's own prediction error could activate a
related recurrent pattern; subsequent rehearsal should remain internal and
should not emit actions or invent reward outcomes. Compare it with quiet-time
replay, replay ablation and externally interleaved A/B examples. The brain
must choose which pattern to reactivate and when using neural activity and
local history alone. Measure reactivation content, old-skill retention and
continued learning on novel contexts.

Reproduce the long sequential sweep with:

```sh
python3 -m experiments.knowledge_stability --max-trials 4096 --seeds 17 29 47 59 61 67 \
  --conditions full full-no-reconsolidation full-synaptic-inertia-1 full-synaptic-inertia-4 \
  full-synaptic-inertia-16 full-synaptic-inertia-32 full-synaptic-inertia-64 \
  full-synaptic-inertia-128 full-synaptic-inertia-256 full-synaptic-inertia-512 \
  full-synaptic-asymmetry-512 full-synaptic-asymmetry-no-release-512
python3 -m experiments.knowledge_stability --max-trials 8192 --seeds 17 29 47 59 61 67 \
  --conditions full-synaptic-inertia-512 full-synaptic-asymmetry-512 \
  --protocols sequential-AB sequential-BA
```

### #18 follow-up on soft bounds and context gated release

Two opt-in reward rules use the same inertia coefficient of 512. Both damp
depression by the existing stable strength and scale potentiation by the
remaining headroom below 0.65. Positive eligibility × outcome above 0.5 can
capture 45% of the positive gap between labile and stable strength at a
consolidation boundary. Uncaptured labile strength moves 10% toward the stable
baseline at each boundary until the gap is negligible. The labile and stable
values represent absolute magnitudes, with inhibitory polarity applied
separately. The expressed magnitude includes the fast component and is also
capped at 0.65 on contacts governed by the soft rule.

The release condition keeps a synapse's first captured sensory pattern as a
reference. It compares this reference to the encoded sensory population at the
current observation. For a weakening update with eligibility × absolute
prediction error above 0.5 and cosine similarity above 0.85, the update uses
10% of the usual inertia and can depress the stable component by the resulting
bounded step. The engine uses sensory cell positions, without a task identifier
or a cue selected by the harness. The binary cosine can also reject a familiar
context presented against a different background.

The symmetric control reproduced the pre-asymmetry actions, spikes, network
topology and weight bits in a fixed-seed, 192-trial Rust regression. The 408
symmetric checkpoint records at the 8,192 budget also matched all previously
logged fields. Rust tests covered soft potentiation, capture and relaxation,
release under matched and mismatched patterns, and finite weights at extreme
prediction errors.

Mean final frozen accuracy after learning A/B in the indicated order, then C
and D. Each result averages six seeds and 256 probe examples per skill and seed.

| Trials per skill | Order | Condition | A | B | C | D |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 4,096 | A→B | Symmetric | .920 | .999 | 1.000 | 1.000 |
| 4,096 | A→B | Soft | .999 | .018 | .999 | .999 |
| 4,096 | A→B | Soft with context release | .993 | .031 | 1.000 | .998 |
| 4,096 | B→A | Symmetric | 1.000 | .961 | 1.000 | 1.000 |
| 4,096 | B→A | Soft | .011 | .999 | .999 | 1.000 |
| 4,096 | B→A | Soft with context release | .027 | .999 | .999 | 1.000 |
| 8,192 | A→B | Symmetric | .918 | 1.000 | 1.000 | 1.000 |
| 8,192 | A→B | Soft | .997 | .042 | .995 | .999 |
| 8,192 | A→B | Soft with context release | .997 | .035 | .998 | .999 |
| 8,192 | B→A | Symmetric | 1.000 | .839 | 1.000 | 1.000 |
| 8,192 | B→A | Soft | .025 | .997 | .995 | 1.000 |
| 8,192 | B→A | Soft with context release | .024 | .999 | .996 | .998 |

Neither soft condition rose above chance on the conflicting second skill at
any frozen acquisition checkpoint in either order or budget. At the end of
the second phase of the 8,192-trial runs, the new skill scored .379/.434
without release and .483/.407 with release (A→B/B→A). By the final probe,
the network generally expressed the first mapping even under the second
cue. C and D use new stimulus channels and still acquired well. The
context gate permitted about 2% of qualifying depression events during the
second training phase. These runs establish a tradeoff for the combined
rules. They do not identify whether headroom, capture, relaxation, or the
consolidation context accounts for the second skill's failure. Symmetric
inertia remains the better condition for combining retention and acquisition
in this task pair. The experiment does not measure self-initiated replay.

```sh
python3 -m experiments.knowledge_stability --max-trials 4096 --seeds 17 29 47 59 61 67 \
  --conditions full-synaptic-inertia-512 full-synaptic-soft-asymmetry-512 \
  full-synaptic-soft-asymmetry-context-release-512
python3 -m experiments.knowledge_stability --max-trials 8192 --seeds 17 29 47 59 61 67 \
  --conditions full-synaptic-inertia-512 full-synaptic-soft-asymmetry-512 \
  full-synaptic-soft-asymmetry-context-release-512 --protocols sequential-AB sequential-BA
```

### #18 follow-up on temporal context and the uncertainty pause

The experiment crosses two opt-in options with symmetric inertia 512 as the
shared control. `temporal_context` gives each active sensory channel a
self-recurrent trace with a 256 tick time constant. Each observation delivers
one fixed pulse per active input. The normalized trace is mixed with a
normalized current observation at a nominal 60:40 ratio. The always-on bias
channel is excluded. A motor contact records the current pattern on its first
stable consolidation. Lower similarity to that pattern attenuates stable
readout, stable depression and subsequent consolidation, with a gain floor of
0.35. The trace uses the existing sensory encoder and simulation time. Task
names, block boundaries and reset signals are absent from the experience
interface. This first implementation uses leaky activity per channel and does
not add connections between the trace units.

`uncertainty_pause` uses the existing fast and slow averages of absolute
reward prediction error. It pauses stable reward updates when their difference
exceeds 0.15 and resumes when the difference reaches 0.05 or below. The pause
holds pending consolidation until the gate clears and leaves labile and fast
reward updates active. Recurrent associative plasticity and motor competition
retain their usual rules.

The six paired seeds ran A→B→A and B→A→B at maximum budgets of 4,096 and
8,192. The first two block lengths were drawn between 75% and 100% of the
maximum and kept identical across conditions for each seed and order.
Before the return, each of the 16 balanced cue/background cases was presented
to its own frozen clone for one choice, once immediately and once after 256
unrewarded idle ticks. The original brain then received another 256
opportunities on the returning skill. The longer frozen panel uses a single
clone per skill and measures the effect of repeated unrewarded cues.

```sh
python3 -m experiments.knowledge_stability --max-trials 8192 \
  --seeds 17 29 47 59 61 67 --protocols return-AB return-BA \
  --conditions full-synaptic-inertia-512 full-temporal-context-512 \
  full-uncertainty-pause-512 full-context-and-pause-512
```

Run the same command with `--max-trials 4096` for the shorter sweep.

Mean across the six original seeds and both orders, one case per cue and
background for the first choice and 256 cases per skill for the frozen panel.

| Maximum block | Condition | Second skill at trial 256 | Second skill before return | First choice on return | First choice after idle | First skill, full panel |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 4,096 | Symmetric 512 | .938 | 1.000 | .948 | .943 | .935 |
| 4,096 | Context | .938 | 1.000 | .927 | .927 | .961 |
| 4,096 | Pause | .900 | 1.000 | .948 | .948 | .946 |
| 4,096 | Both | .980 | 1.000 | .969 | .974 | .986 |
| 8,192 | Symmetric 512 | .914 | 1.000 | .906 | .911 | .904 |
| 8,192 | Context | .972 | 1.000 | .938 | .938 | .946 |
| 8,192 | Pause | .969 | 1.000 | 1.000 | 1.000 | .993 |
| 8,192 | Both | .990 | 1.000 | .964 | .969 | .982 |

The combined condition led acquisition at trial 256 in both sweeps. With
the longer blocks, pause alone recovered all 192 first-choice probes in
both the immediate and idle panels. The pause was active for a mean of
103 of the first 256 conflicting experiences and 1,177 of 7,252
experiences across the second phase. Its action is therefore intermittent
throughout training and extends beyond the initial switch.

The 8,192 maximum comparison was repeated on seeds 71, 79, 83, 89, 97 and
101. In that cohort, immediate return scores were .901 for symmetric 512,
.854 for context alone, .984 for pause alone and .995 for both. The full
panel on the first skill was .890, .931, .977 and .999, respectively.
All four acquired the second skill at 1.000 in both cohorts. Use the same
command with the replication seed list to reproduce the second cohort.

| Condition | Second skill at trial 256 | Immediate first choice | First choice after idle | First skill, full panel |
| --- | ---: | ---: | ---: | ---: |
| Symmetric 512 | .910 | .904 | .906 | .897 |
| Context | .980 | .896 | .898 | .938 |
| Pause | .968 | .992 | .992 | .985 |
| Both | .984 | .979 | .984 | .990 |

The table pools the 12 seeds and both orders at the longer budget.
The pause accounted for most of the improvement on first-choice recall.
Adding context improved early acquisition and the full return panel relative
to pause alone. The first-choice rank switched between seed cohorts. These
results apply to two conflicting mappings with visible cues and leave
generalization to uncued switches and other tasks open.

The Rust suite passed with 74 tests. The added checks exercise stable
write protection and resumed consolidation, as well as the context
dependence of an anchored readout. The symmetric 512 control still matches
the pre-asymmetry trajectory bit for bit.

### #19: cross-game stability and adaptation

The same mechanisms that protected context-cued mappings in #18 were tested
in dungeon navigation, delayed doors, signaling, and seasonal foraging. Each
condition had the same seeds, environment rules, schedules, and budgets. The
baseline uses the integrated full reward brain with zero synaptic inertia and
both gates off. The main comparison pairs temporal context with the
uncertainty pause, with and without inertia of 512. Additional conditions
toggle each gate independently as experimental controls. All three mechanisms
run inside the Rust learner. The harness supplies observations and scalar
outcomes, receives actions, and scores frozen copies at the checkpoints.
Doors and signaling omit their legacy forced sleeps in every condition.
The trained networks have no
externally reset neural context or forced consolidation at a rule change.

```sh
PYTHONHASHSEED=0 python -m experiments.game_retention \
  --games doors signaling foraging cued-foraging \
  --conditions baseline inertia context pause both context-only pause-only context-and-pause-only \
  --seeds 17 29 47 59 61 67 71 79 83 89 97 101 --jobs 4 > game-retention.jsonl
PYTHONHASHSEED=0 python -m experiments.game_retention \
  --games dungeon dungeon-starts \
  --conditions baseline inertia context pause both context-and-pause-only \
  --seeds 17 29 47 59 61 67 \
  --dungeon-episodes 3072 --jobs 8 > dungeon-retention.jsonl
```

#### Seasonal foraging

Each of 12 seeds ran 15 seasons of 60 days. In the cued variant, each of
three visible environmental clues independently shows its seasonal value
with probability 0.8 and otherwise draws a random value. Net reward is safe
food eaten minus toxic food eaten. At the end of each cued season, the
frozen policy was tested on held-out sites, giving four safe and eight toxic
observations per seed and season. The random policy's expected net reward
over 15 seasons is −150.

| Condition | Uncued net reward per seed | Cued net reward per seed | Cued frozen safe eaten /720 | Cued frozen toxic eaten /1,440 |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 32.0 | 45.7 | 321 | 87 |
| Inertia 512 | −116.0 | 50.0 | 497 | 123 |
| Inertia 512 + context | −104.9 | 71.2 | 601 | 121 |
| Inertia 512 + pause | −94.2 | 35.8 | 440 | 149 |
| Inertia 512 + both | −87.1 | 63.9 | 551 | 126 |
| Context only | 46.1 | 51.6 | 360 | 101 |
| Pause only | 29.1 | 43.1 | 314 | 93 |
| Context + pause, zero inertia | 34.0 | 56.3 | 384 | 139 |

With inertia 512 and both gates, cued net reward improved in both seed cohorts
and in 7 of 12 individual seeds. Frozen net reward improved in 11 of 12 seeds.
The frozen policy ate more safe food and also ate more toxic food. Pooled
reward across the first 20 days of returning seasons 3–5 fell from −12 to −19.
Without inertia, the pair improved cued net reward in 9 of 12 seeds, with
little change in the frozen score. The two cohorts disagreed on whether the
pair without inertia helped uncued foraging. All four settings using inertia
512 reduced uncued reward on every seed.

#### Delayed doors and signaling

Doors used 48 practice and 16 reversal visits per door, with 48 balanced
frozen trials per door and seed at each checkpoint. The unchanged door
measures whether learning the changed rule disturbs a separate skill.
Signaling used 144 trials per mapping and 128 held-out-clutter probes per
seed. The partner's reversal is uncued. The old and new signaling scores
after reversal reflect which mapping the same policy expresses.

| Condition | Doors trained, changed / stable (each /576) | Doors after reversal, changed / stable (each /576) | Signaling trained /1,536 | Signaling switched / old after reversal (each /1,536) |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 576 / 576 | 391 / 573 | 1,536 | 1,525 / 11 |
| Inertia 512 | 475 / 505 | 8 / 564 | 1,535 | 1,141 / 395 |
| Inertia 512 + context | 385 / 414 | 76 / 545 | 1,531 | 1,288 / 248 |
| Inertia 512 + pause | 481 / 449 | 44 / 576 | 1,536 | 1,237 / 299 |
| Inertia 512 + both | 450 / 416 | 36 / 575 | 1,535 | 1,309 / 224 |
| Context only | 568 / 528 | 331 / 576 | 1,523 | 1,529 / 7 |
| Pause only | 576 / 576 | 195 / 575 | 1,536 | 1,535 / 1 |
| Context + pause, zero inertia | 576 / 528 | 237 / 576 | 1,536 | 1,536 / 0 |

After the switch, every condition using inertia fell below the random
policy's expected one-in-three success rate on the changed door. The two
gates together reduced the changed-door score even with zero inertia. In
signaling, the gates with inertia preserved more responses to the original
mapping, at the expense of responding correctly to the revised partner.

#### Dungeon lock reversal and wrong-key starts

The adaptive dungeon used the same learner across 3,072 red-lock episodes,
3,072 blue-lock episodes, and 256 more red-lock episodes, with 32 moves
available per episode. The two rules share the map and observations. The
lock color is hidden, and successful use consumes the key. Each phase cycles
through the courtyard, the hallway holding blue, and the garden holding
blue. Separate frozen clones tried both locks after every phase. This
compares return performance with acquisition and separates winning from a
preloaded key from learning the whole route. Treasure is reachable within
the move limit from all three starts under both rules.

| Condition | Initial red wins /180 | Red wins after blue /180 | Blue wins after blue /180 | Red wins after return practice /180 |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 70 | 0 | 40 | 1 |
| Inertia 512 | 0 | 0 | 64 | 0 |
| Inertia 512 + context | 0 | 0 | 70 | 0 |
| Inertia 512 + pause | 13 | 0 | 69 | 0 |
| Inertia 512 + both | 0 | 0 | 71 | 0 |
| Context + pause, zero inertia | 112 | 0 | 50 | 1 |

The untrained brain won 5 red and 1 blue probes out of 180 each. The pair
with zero inertia acquired more of the initial red route, including 41/60
from the courtyard against the baseline's 30/60. All post-training blue
wins started with a blue key already held. Every condition with initial red
wins scored zero on red after blue practice. After 256 episodes back on red,
the baseline and zero-inertia pair each produced one frozen win.

The fixed-lock experiment used the original map and ten moves per episode.
It taught the red lock for 3,072 mixed-start episodes, then continued for
2,048 more episodes either with all three starts or with the two wrong-key
starts. Each continuation began from a copy of the same trained learner.
Both dungeon experiments used the existing TD reward learning and the same
terminal reward of +1 for treasure or −1 otherwise. Each frozen score uses
ten runs per start and seed with novel scenery features, which the frozen
encoder cannot allocate, on the same map used in training.

In the fixed-lock experiment, each cell contains courtyard, hallway, and
garden wins in that order, with 60 frozen episodes per start. The four
inertia conditions each scored zero across every frozen checkpoint.

| Condition | After mixed training | Continued mixed starts | Continued wrong-key starts |
| --- | ---: | ---: | ---: |
| Baseline | 20 / 0 / 0 | 30 / 0 / 0 | 10 / 10 / 0 |
| Inertia 512 + both | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Context + pause, zero inertia | 30 / 0 / 0 | 40 / 0 / 0 | 20 / 21 / 0 |

After wrong-key practice, the baseline retained courtyard wins on one of two
seeds that had acquired the route. With both gates and zero inertia, two of
three retained it, and both of those seeds also won from the hallway holding
blue. The better hallway score includes one seed that had zero courtyard
wins before the continuation. No condition produced garden wins in this
ten-move frozen protocol.

#### Why inertia hurt dungeon acquisition

The diagnostic reran the initial fixed-red block at checkpoints of 96, 384,
1,536, and 3,072 episodes. Its read-only snapshots measured the symmetric
update multiplier `1 / (1 + inertia × stable)` on plastic contacts into
motor cells. The reported multiplier is the median across motor contacts per
seed and then across seeds. It describes how much of a proposed update could
be applied at the sampled weights. Actual updates also depend on eligibility
and prediction error. The same multiplier scales both potentiation and
depression, and the scaled change drives labile and fast motor updates. It
also scales updates into the reward critic.

```sh
PYTHONHASHSEED=0 python -m experiments.game_retention \
  --games dungeon-diagnostics --seeds 17 29 47 59 61 67 \
  --conditions baseline inertia both context-and-pause-only paired-inertia-16 paired-inertia-64 \
  --jobs 6 > dungeon-diagnostics.jsonl
```

| Condition | Motor update multiplier at episode 96 | Motor update multiplier at episode 3,072 | Training treasures /18,432 | Frozen courtyard wins /60 |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 100% | 100% | 714 | 20 |
| Context + pause, zero inertia | 100% | 100% | 864 | 30 |
| Context + pause, inertia 16 | 53.7% | 51.8% | 113 | 0 |
| Context + pause, inertia 64 | 21.4% | 21.0% | 38 | 0 |
| Context + pause, inertia 512 | 3.2% | 2.0% | 7 | 0 |
| Inertia 512 alone | 2.8% | 1.9% | 5 | 0 |

With both gates and inertia 512, motor contacts were already strongly damped
by episode 96. Across all six seeds there had been one treasure. By the end,
the uncertainty pause had been active for just 0.12% of TD and outcome
comparisons, while inertia alone reproduced the acquisition failure. With
both gates and zero inertia the pause was active for 1.36% of comparisons,
and the learner acquired more routes than the baseline. In the first frozen
courtyard probe on seed 17, the baseline and the zero-inertia pair both took
the key and completed the six-move route. The pair with inertia 512 repeatedly
walked west into a wall.

The dose comparison and early snapshots point to excessive damping before
the learner has acquired the route. Stable synaptic strength can build during
unsuccessful exploration, and the rule already uses it to attenuate later
reward updates. The comparison varies inertia everywhere it is applied.
The relative contributions of damping the motor pathway, the critic, and
other reward-plastic contacts remain unresolved.

#### What reaches the uncertainty pause

The 0.12% figure came from the full fixed-red acquisition block. The pause
updates its averages at TD comparisons between decisions and at applied
outcomes. Idle simulator ticks do not update those averages. The statistic
is the fraction of those comparisons spent paused. The trigger uses the
positive part of the fast-minus-slow difference.

Read-only instrumentation on the first 96 fixed-red episodes per seed
recorded 5,184 between-decision TD comparisons and 576 terminal outcomes
across the six seeds in each paired condition. The movement comparisons can
carry a value difference even when there is no immediate reward. Every
timeout supplies an explicit negative terminal reward.

| Paired condition | Mean absolute movement TD error | Exactly zero movement errors | Mean absolute terminal error on failures | Terminal comparisons paused live /576 | Terminal comparisons paused in terminal-only replay /576 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inertia 512 | .0515 | 54 | .6693 | 25 | 453 |
| Zero inertia | .0913 | 513 | .2934 | 25 | 194 |

The offline replay kept the recorded errors fixed and applied the existing
0.15 and 0.05 thresholds. Replaying all comparisons reproduced the live
pause decisions. Replaying only terminal errors held the gate between
terminals and raised its duty cycle during almost entirely unsuccessful
exploration. This probes the sensitivity of the detector to its event stream.
Improved detection of rule changes or improved learning would require a
matched run with the gate intervention active.

The adaptive red-to-blue run with both gates and zero inertia showed a live
pause response at the switch. Across six seeds, it was active for 419 of
10,442 comparisons in the last 96 red episodes (4.01%) and 2,215 of 16,881
in the first 96 blue episodes (13.12%). These windows used the 32-move
protocol, after 3,072 total red episodes at the switch. The learner still
scored zero on the red panel after blue practice.

The learning mechanisms remain opt-in. The pair improved initial dungeon
learning with zero inertia and cued foraging with or without inertia. It
also reduced adaptation to revised delayed doors at both settings. The
inertia setting that preserved knowledge in #18 impaired both acquisition
of the red route and adaptation to uncued seasons in these games.

#### Closed-loop follow-up

An exploratory implementation changed three update paths. Inertia is now
scaled by a motor contact's running mean signed outcome, clipped below zero,
so early contacts have little protection until their outcomes have been
positive. The uncertainty pause updates its error averages at observed
feedback, including terminal outcomes, rather than at each TD comparison.
The temporal readout gradually relaxes its stable contribution as the slow
absolute prediction error rises. These are general engine-level rules.
The inertia coefficient remains a maximum multiplier, and the context
release signal is currently global to the learner.

The matched six-seed screen compared the paired gates at zero inertia with
the same gates at 512 using the original task protocols. The changes have
mixed effects and do not support enabling the 512 setting by default.

| Game | Paired gates, zero inertia | Paired gates, dynamic inertia 512 |
| --- | ---: | ---: |
| Dungeon, initial red frozen wins /180 | 32 | 0 |
| Dungeon, blue frozen wins after blue practice /180 | 0 | 0 |
| Wrong-key starts, red wins after initial training /180 | 10 | 14 |
| Wrong-key starts, hallway-blue wins after focused continuation /60 | 0 | 10 |
| Delayed doors, changed-door wins after reversal /576 | 99 | 120 |
| Delayed doors, stable-door wins after reversal /576 | 288 | 283 |
| Signaling, revised mapping /768 | 767 | 651 |
| Signaling, original mapping after reversal /768 | 1 | 117 |
| Uncued foraging, net reward /6 seeds | 212 | 19 |
| Cued foraging, net reward /6 seeds | 268 | 428 |

The revised signaling score shows the retention tradeoff directly: dynamic
inertia preserved some responses to the old mapping while reducing adaptation
to the new one. In the dungeon, dynamic protection still prevented initial
red-lock acquisition, despite improving focused hallway learning in the
separate wrong-key protocol. It remains unclear whether the relevant signal
is too weak, too slow, or poorly aligned with the useful action contacts.
The change to feedback-only uncertainty updates did not rescue red-to-blue
retention: red frozen wins remained zero after blue practice. The global
context release improved delayed-door adaptation slightly, but did not
restore the zero-inertia paired-gate score. These screens do not isolate the
three changes from one another. Follow with one-factor ablations and a lower
inertia range before drawing conclusions about the dynamic rules.

#### Competence-gated inertia, event uncertainty and plasticity-only context gating

The next screen separated the three proposed changes. The engine now has an
opt-in global competence signal: an EMA of observed reward feedback, updated
by `0.02 × (reward - competence)` on each applied feedback event. It scales the
inertia term in the symmetric reward update, so protection rises with sustained
positive outcomes and falls with negative ones. This is a broad reward-history
proxy, not a task-specific success counter. Event uncertainty updates fast and
slow prediction-error traces at observed outcomes. Context-gated plasticity
scales reward changes on anchored motor contacts by `TemporalContext::gain`,
while leaving the anchored readout gate unchanged. Unanchored contacts retain
their ordinary update. These are opt-in general mechanisms; the inertia setting
is a maximum coefficient, not a fixed update percentage.

The dungeon probes were corrected to include both familiar and unfamiliar
observations. The earlier frozen probe used only unfamiliar scenery, and every
condition scored zero on red immediately after red training in that protocol.
Those zero scores could not measure forgetting. This matched six-seed rerun
used 1,024 red episodes, 1,024 blue episodes and 256 red return episodes per
seed. Each frozen panel used 10 trials per start (180 total) with familiar
observations and a separately scored panel with unfamiliar scenery.

| Condition | Red familiar after red /180 | Red familiar after blue /180 | Blue familiar after blue /180 | Red familiar after return /180 | Red unfamiliar after red /180 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 114 | 0 | 85 | 35 | 80 |
| Context-gated plasticity | 129 | 0 | 90 | 28 | 111 |
| Event uncertainty pause | 54 | 0 | 74 | 16 | 40 |
| Paired gates + competence-gated inertia 64 | 158 | 0 | 84 | 51 | 116 |

The familiar probe confirms red-to-blue forgetting in the baseline: the red
policy worked before the switch and failed on all red probes after blue
training. Context-gated plasticity did not prevent that loss, though its
initial unfamiliar-scene score was higher. Paired gates plus inertia 64 also
failed to retain red after blue. All four conditions learned the blue task to
some extent. Only 256 red return episodes restored a small number of red wins.
The earlier unfamiliar-only measurement overstated what could be concluded;
this probe now separates acquisition, generalization and retention.

The event-only pause impaired acquisition as well as retention. Its initial
red score was less than half of baseline, with 710 training wins across the
six seeds versus 2,404 for baseline. In this sparse task, repeated terminal
failures kept the uncertainty gate active during the very period when the
agent needed to consolidate new route behavior. Event timing avoided dilution
from idle ticks, but prediction-error magnitude alone did not distinguish
useful surprise from ordinary early failure.

The matched delayed-door screen also showed the context-plasticity tradeoff.
Changed-door wins after reversal were 146/288 with context-gated plasticity,
139/288 with temporal context alone and 247/288 at baseline. The stable door
remained near ceiling in all three conditions (283, 288 and 285/288,
respectively). The gate therefore reduced adaptation without a measurable
retention gain on the stable door. Event uncertainty scored 99/288 on the
changed door and 288/288 on the stable door; the fixed, non-event pause
control matched baseline at 247/288 and 285/288.

Competence-gated inertia alone was dose-sensitive in foraging. Across six
seeds, uncued net reward was 157 at coefficient 16, 128 at 64 and 78 at 512,
against baseline 212. Cued net reward was 371, 310 and 345, against baseline
312. Combining temporal context and the pause with competence-gated inertia
64 scored 247 uncued and 400 cued, compared with 189 and 412 for the paired
gates without inertia. This is a promising interaction for uncued foraging,
but it does not establish a general benefit, and it did not protect dungeon
red recall. The inertia EMA also starts changing from individual outcomes;
it is gradual and bidirectional, but it is not a minimum-evidence mastery
gate.

The final matched screen combined all three mechanisms with inertia 64. It used
the same six seeds and training budgets as the individual comparisons. The
dungeon results below use familiar frozen probes, so the red-before/after-blue
comparison measures retention directly.

| Game measure | Baseline | All three, inertia 64 |
| --- | ---: | ---: |
| Dungeon, red after red training /180 | 114 | 124 |
| Dungeon, red after blue training /180 | 0 | 0 |
| Dungeon, blue after blue training /180 | 85 | 93 |
| Dungeon, red after 256 red return episodes /180 | 35 | 31 |
| Delayed doors, changed door after reversal /288 | 247 | 225 |
| Delayed doors, stable door after reversal /288 | 285 | 288 |
| Uncued foraging, net reward /6 seeds | 212 | 96 |
| Cued foraging, net reward /6 seeds | 312 | 379 |

Combining the mechanisms did not protect red dungeon performance. It improved
cued-foraging reward in aggregate, with gains on four of six seeds, while
uncued-foraging reward fell on four of six seeds. Delayed-door adaptation was
slightly lower and stable-door performance remained near ceiling. This is a
task-dependent interaction, not evidence for a broadly stronger learner.
Keep the mechanisms opt-in. Fresh seeds and longer matched learning curves
would be needed before treating the cued-foraging difference as robust.

The remaining biological question is how to distinguish expected uncertainty
during initial failure from unexpected change after a learned policy, without
using the environment's hidden rule or state. The terminal-reward EMA is also
only a simple competence proxy: future metaplasticity experiments should test
whether evidence accumulation and decay can be made local to eligible synapses
without choking exploration or corrective learning.

#### Post-blue route trace, endogenous replay and inhibitory readout

To locate the red failure, a frozen probe recorded the action, actual motor
drive and critic value before each action. On seed 29, red training had scored
30/30 familiar probes across the three starts. From the hallway already
holding a blue key, its red policy initially took the torch, walked west to
the courtyard, took the red key, returned east and opened the red door. After
blue training, the same start took the torch and repeatedly tried to unlock
the red door while still holding the wrong key. The post-blue policy did
“march straight to the door” from this start.

At the same hallway-with-blue-key observation, the selected motor drive
switched from west at 2.245 to unlock at 3.536. The direct sensory-relay
motor contact to west fell from 0.872 to 0.629, while unlock rose from 0.911
to 1.120. The critic remained positively biased: `V(s)` moved from +0.696 to
+0.630, while the sampled direct positive critic contacts declined from
0.203 to 0.116. The direct motor contact changes were not 5×; the relative
motor ranking reversed, and the remaining positive critic value still
supported the blue action. From the no-key courtyard start, the current
all-mechanisms arm instead repeated `take` after already holding the red key,
despite `V(s) = -0.336`. In the inhibitory arm the same loop persisted at
`V(s) = -0.448`. Both traces point to a motor loop the critic alone does not
explain.

All replay and inhibition arms retained the competence-gated inertia,
context-gated plasticity and event uncertainty settings from
`full-biological-64`; only the named systems-level mechanism was varied.

The endogenous replay treatment added a matched 128 cue-free neural ticks
after every episode. Both arms used the same full learning configuration and
learned during those ticks. One arm had the replay system; the control kept
the prediction circuit but disabled replay. No task cues, outcomes or stored
trajectories were supplied during rest. This was a research-harness timing
intervention through `brain.research.tick`, separate from the ordinary game
interface.

| Condition (3 seeds; 1,024 red and 1,024 blue episodes per seed) | Red familiar after red /90 | Red familiar after blue /90 | Blue familiar after blue /90 | Replay ticks /36,864 |
| --- | ---: | ---: | ---: | ---: |
| Endogenous replay during matched quiet intervals | 20 | 0 | 39 | 36,864 |
| Replay disabled during the same intervals | 31 | 0 | 27 | 0 |

Replay generated 8,585,867 replay-edge events in this screen, but it did not
retain a red win. Red acquisition was lower with replay (679 versus 1,194
training wins); blue acquisition was similar (971 versus 979). The current
dungeon protocol has zero replay ticks because observations arrive before the
quiet-time trigger. The added rest made replay active, but this replay process
did not interleave useful red trajectories and may have reinforced recent
activity instead.

The inhibitory-readout screen held associative learning enabled in both arms
and changed only whether sensory-linked inhibitory interneurons were grown.
Across three seeds, associative control scored 81/90 red after red training
and 0/90 after blue; the inhibitory arm scored 60/90 and 0/90. Blue-after-blue
scores were 58/90 and 52/90, respectively. The inhibitory arm grew 31
interneurons per seed and produced negative motor currents. On the post-blue
hallway cue, active inhibition contributed about −0.10 to unlock while the
net unlock drive was 3.54; the agent still repeated the wrong action. On the
no-key courtyard cue, inhibition was spread across actions, and the agent
still repeated `take`. This implementation reduced some drive but did not
create selective enough competition to restore red behavior.

These traces localize the immediate failure mainly to the motor readout's
changed ranking, with a still-positive critic on blue-key starts and a
separate motor loop on the no-key start. Neither replay nor this general
sensory-interneuron treatment preserved red on this small screen. The replay
control also shows why merely allowing quiet time is insufficient: an
endogenous replay mechanism must reactivate useful older activity without
being handed task labels or routes. Continue with internally generated
context-sensitive replay or more selective local inhibitory competition,
using the same frozen familiar probes and logging motor and critic signals.

#### Context-protected stable weights and frustration-driven conjunction growth

The next screen tested whether context-mismatched negative updates were
eroding stable motor contacts, and whether generic shortfall learning could
provide a useful additional sensory conjunction. It used seeds 17, 29 and 47,
1,024 red episodes followed by 1,024 blue episodes per seed, and 30 familiar
frozen probes from each of the three starts after each phase. All arms used
the same integrated brain and `full-biological-64` settings. The new
`context_protected_contradiction` option leaves labile updates active but
skips stable motor depression when the contact's temporal gain is below 0.85.
Frustration growth and suppression used their existing generic TD-shortfall
mechanisms; neither was given room, key, door or task labels.

| Condition (3 seeds) | Red familiar after red /90 | Red familiar after blue /90 | Blue familiar after blue /90 | Red training wins /3,072 | Blue training wins /3,072 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current full-biological-64 | 60 | 0 | 52 | 1,568 | 1,518 |
| Context-protected contradiction | 53 | 0 | 50 | 874 | 1,559 |
| Frustration-driven conjunction growth | 71 | 0 | 44 | 1,817 | 1,514 |
| Frustration suppression | 13 | 0 | 39 | 886 | 1,587 |

The stable-protection mechanism engaged on seed 29: the seven anchored west
contacts and seven anchored unlock contacts on the hallway cue each had median
temporal gain about 0.64, below the 0.85 threshold. On the red-start cue,
west's summed stable motor weight stayed at 0.752 across blue training,
compared with 0.796 to 0.570 in the current arm. This did not retain red
behavior: the frozen red score remained 0/30 for seed 29 (and 0/90 across the
screen). In the same protected seed, unlock stable weight rose from 0.764 to
0.789 and its labile weight remained substantial; from the hallway holding
blue, the agent still repeatedly selected `unlock` and received `door_locked`.
Thus preventing stable erosion alone did not stop new competing motor drive
from winning.

The context diagnostic also limits the proposed interpretation: west and
unlock contacts had the same temporal gain on that shared hallway cue. The
dungeon exposes `room`, `key`, `torch` and whether the door is unlocked, but
does not expose which key the door accepts. The exact `hallway + blue key +
locked door` observation occurs under both hidden lock rules. A
`red_door + blue_key` conjunction is therefore unavailable to the learner,
and the current temporal context cannot identify the hidden rule from that
observation alone. This is an environment identifiability limit, not evidence
that a stronger context coefficient would solve it.

Generic frustration growth improved red acquisition in this small screen
(71/90 probes after red versus 60/90 current), but did not preserve any red
wins after blue; its seed-29 west stable weight fell from 0.941 to 0.464.
Suppression sharply reduced acquisition (13/90) and also retained no red
behavior. These are exploratory three-seed results, not a robust gain. The
candidate stable-protection code remains opt-in. A useful next systems-level
test must provide internally generated recall or competition that can
distinguish older activity without receiving a hidden-rule label; alternatively,
the environment may expose a genuinely observable door cue in a separately
declared experiment, while keeping the hidden-rule task as a control.

#### State-specific failed-action brake and phasic jitter

This follow-up implemented an explicitly experimental, external working-memory
scaffold: a bounded map from a deterministic hash of active sensory receptors
and a motor to a short-lived inhibitory value. Negative outcome or TD errors
add suppression, the value decays each decision, and a separate one-decision
Gumbel jitter can follow a negative error. Frozen feedback updates this map
without changing synapses. Both mechanisms default to off. This is a control
for a possible basal-ganglia/working-memory mechanism, not evidence that the
neural circuit itself acquired working memory.

In ordinary dungeon training, the reward schedule remained terminal-only.
For frozen dungeon probes, the research harness delivered the observed
`door_locked` event as immediate negative feedback so the next in-episode
decision could use the transient brake. That distinction keeps the standard
training benchmark unchanged while testing whether the scaffold can pivot
after a failed attempt.

| Condition (6 seeds; 1,024 red then 1,024 blue episodes per seed) | Red after red /180 | Blue after blue /180 | Red after blue /180 | Red training wins /6,144 | Blue training wins /6,144 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full-biological-64 control | 124 | 93 | 0 | 2,477 | 3,168 |
| Failed-action brake, gain 2.0 | 64 | 81 | 0 | 1,492 | 2,605 |
| Failure jitter, gain 0.35 | 108 | 108 | 0 | 2,364 | 3,218 |
| Brake plus jitter | 157 | 107 | 0 | 2,183 | 3,247 |

The combined arm raised initial red acquisition relative to control in this
screen, but every arm still had zero post-blue red wins. The two components
interacted: brake-only harmed acquisition, jitter-only was lower than control,
and the combination acquired red on more probes. None protected the learned
red route from blue training.

The seed-29 combined-arm trace explains why the post-failure pivot did not
happen. After a failed `unlock`, the map recorded one entry and a shortfall of
1.0. On the next hallway observation, the exact sensory hash had changed,
because the dungeon adds newly randomized scenery tokens on each observation.
The matching brake was therefore 0.0 for both `unlock` and `west`; the agent
selected `unlock` again. On attempts 1 and 2, measured drives were respectively
`unlock 5.261 / west 1.821` and `unlock 5.200 / west 1.477`. The route never
shifted to west or reached the red key. The added jitter also did not break the
ranking and sometimes increased the winning motor's measured drive. This is a
failure of exact-hash retrieval under nuisance variation, not evidence that a
matching 2.0 brake is too weak: the direct same-input Rust control moved the
winner to the runner-up without changing synaptic weights.

The delayed-door check used six seeds and 48 trials per door for adaptation
and retention probes. All four conditions produced the same actions: revised
rule performance was 513/576 opens across both doors, and old-rule retention
was 313/576. Each trial has one choice and calls `start_episode()` before the
next trial, so the transient map is cleared before a failed action can affect
another decision. This mechanism therefore cannot improve this task in its
current form.

Uncued foraging used six seeds and 15 seasons of 60 days. Brake-only increased
total net reward from 96 to 159, but early return-season reward fell from −38
to −42, toxic frozen-probe eating rose from 2/144 to 5/144 on those returns,
and second-return safe eating fell from 35/72 to 32/72. The combined arm had
109 total net reward, with worse early exposure and return reward (−51 and
−48), though second-return reward improved from −40 to −22. Jitter-only
reduced total net reward to 50. These mixed outcomes do not show reliable
reversal adaptation with stable retention.

The exact state hash is too brittle for the dungeon's varying sensory clutter,
while negative TD comparisons can suppress useful actions during acquisition.
Keep the scaffold opt-in. A biologically motivated follow-up is to test
pattern completion from distributed sensory activity, so a noisy observation
can reinstate a similar active context, and to limit the brake to a clearly
negative observed outcome rather than every small negative TD comparison.
Treat any external similarity matching as an explicit control, not as an
emergent neural result.

#### Synaptic failed-action depression with frozen TD comparisons

The failed-action brake now uses the fast component of active contacts onto
the chosen motor. The state hash and its working-memory map were removed.
An error writes a bounded amount per contact. The transmitted current depends
on which contacts reactivate, their dynamics, and how much the brake decayed.
An excitatory contact can transmit a negative transient current while carrying
a brake. Inhibitory contacts increase their signed inhibition. Contacts carrying
a brake decay in both training and frozen evaluation and skip normal fast
reward updates and fast consolidation until the brake clears. Clearing a brake
zeros that contact's shared fast component. Frozen TD comparisons write only
the transient comparison state and can trigger the brake. The failure signal
from TD alone still depends on a drop in value. An unchanged value with a
discount of one produces zero error.

The comparison used six seeds with 1,024 red and 1,024 blue training episodes
per seed, with terminal-only training rewards. Frozen navigation probes used
familiar scenery and provided observed door outcomes. Each trial allowed up
to 32 decisions. Temporal context, uncertainty pause, competence-gated inertia
at 64, and context-gated plasticity were paired in all arms. Both brake arms
used 0.90 decay per neural tick and a failure jitter gain of 0.35.

```sh
python -m experiments.dungeon_systems_trace --conditions current d2-nogo-brake d2-nogo-brake-3.5 --seeds 29 17 47 59 61 67 --jobs 6
```

| Condition | Red after Red /180 | Blue after Blue /180 | Red after Blue /180 |
| --- | ---: | ---: | ---: |
| Control | 124 | 93 | 0 |
| Synaptic brake 2.0 plus jitter | 111 | 102 | 1 |
| Synaptic brake 3.5 plus jitter | 154 | 104 | 12 |

Gain 2.0 produced one post-Blue win from the blue-key hallway start in seed
59. Gain 3.5 produced 12 post-Blue wins in seed 29 alone, three from the
blue-key hallway and nine from the blue-key garden. None of the three arms
won from the post-Blue courtyard start. With both features off, the current
control reproduced the previous six-seed training and probe scores, and the
seed-29 hallway actions, drives and critic values matched exactly.

In the seed-29 hallway trace with gain 3.5, the first locked-door attempt
selected unlock with drive 3.709 against west at 1.545. On turn 2 unlock fell
to 1.433 while west was 1.330. The learner took the torch. After additional
unlock failures and other actions, west won on turn 20 with drive 1.922
against unlock at 0.408. The learner then took the red key, went east, unlocked
the red door, went east again and opened the chest on turn 25. Gain 2.0 broke
the immediate unlock repetition but drifted into repeated torch-taking in
this trace. Useful routes emerged only when sufficient braking overlapped
with an available alternative in the motor competition.

The frozen probes show recovery after observed feedback in one seed at the
stronger gain. Training also used the brake, so this comparison combines
changes in the acquired policy with decision-time effects. The task still
aliases both lock rules before feedback. The local brake follows shared
contacts and can partially carry into another room through overlapping
features. Generalization to unfamiliar scenery was outside this screen.

#### Synaptic brake replication on fresh seeds and other games

The follow-up used fresh seeds 101–112, selected before running the
comparisons. It held the `full-biological-64` learner fixed and compared
four settings: control, brake at 3.5 with decay 0.90, jitter at 0.35, and
both together. The dungeon used the same terminal-only training and familiar
frozen probes with observed door outcomes as the previous screen. The other
games used their existing observation, reward and probe schedules.

```sh
python -m experiments.dungeon_systems_trace --conditions current d2-nogo-brake-3.5 failed-action-brake-3.5 failure-jitter --seeds 101 102 103 104 105 106 107 108 109 110 111 112 --jobs 6
python -m experiments.game_retention --games doors signaling foraging cued-foraging --conditions full-biological-64 d2-nogo-brake-3.5 failed-action-brake-3.5 failure-jitter --seeds 101 102 103 104 105 106 107 108 109 110 111 112 --jobs 2
```

| Dungeon familiar probes | Control | Brake only | Jitter only | Brake + jitter |
| --- | ---: | ---: | ---: | ---: |
| Red after Red /360 | 168 | 221 | 175 | 325 |
| Blue after Blue /360 | 155 | 177 | 199 | 208 |
| Red after Blue /360 | 0 | 2 | 0 | 3 |

The combined arm scored higher than control on nine of twelve seeds for each
acquisition measure. It also won 5,403 red training episodes versus 3,349
for control, out of 12,288. Post-Blue recovery remained rare. The three
combined-arm wins came from the blue-key hallway start on seed 111. Brake
alone recovered one hallway and one garden probe on seed 108. No arm
recovered a Red courtyard start after Blue.

| Cross-game measure | Control | Brake only | Jitter only | Brake + jitter |
| --- | ---: | ---: | ---: | ---: |
| Delayed doors, changed door under revised rule /576 | 418 | 192 | 418 | 192 |
| Delayed doors, changed door under old rule /576 | 2 | 243 | 2 | 243 |
| Delayed doors, unchanged door /576 | 565 | 572 | 565 | 572 |
| Signaling, revised mapping /1,536 | 1,520 | 1,508 | 1,513 | 1,506 |
| Signaling, original mapping after reversal /1,536 | 16 | 28 | 23 | 30 |
| Uncued foraging, total net reward | 452 | 267 | 208 | 108 |
| Cued foraging, total net reward | 645 | 396 | 605 | 261 |

The delayed-door brake strengthened the old response at the cost of the new
response. Each trial resets the brake before the next decision, so the change
comes from training. A matched check overriding `reward_fast_gain` confirmed
that the contrast depends on the fast reward component. At gain 5, revised
opens fell from 253 to 102 with brake and jitter. At gain 0, the two runs
produced identical results for every seed, with only 3 revised opens out of
576 in either arm. The gain-0 comparison is at the floor for adaptation.
This interaction is consistent with the brake using the same synaptic field
as ordinary fast reward credit, which can be cleared along with a brake.
Signaling adaptation was already near ceiling in all four arms.

Uncued foraging with the brake incurred fewer net losses in the first
20 days after season changes. Summed across 14 changes and 12 seeds, early
net reward went from −279 to −148 with the brake alone and to −177 with both
features. Over all 15 seasons, net reward fell with both settings. On the
frozen probes, toxic eating rose from 57/1,440 to 270/1,440 with brake only and
129/1,440 with both. Cued foraging also lost total reward. The combined
setting beat control on total reward for two of twelve uncued seeds and
one of twelve cued seeds.

#### Independent synaptic failure brake with a 4.0 ceiling

The brake now has its own `Synapse::failure_brake` value and tracked edges.
It decays on every neural tick and has a 4.0 ceiling per contact. Motor
readout subtracts it from a credit contact's drive. On inhibitory contacts,
it reduces the magnitude and stops at zero. Writing, decaying or clearing
a brake leaves ordinary fast reward credit available for its usual updates
and consolidation.

The replication repeated both commands above on the same twelve seeds and
four settings. The dungeon win panels kept the original reward schedule.
The runner also logged the post-Blue courtyard and hallway starts for
seeds 101 and 108. A separate courtyard diagnostic fed back −1 for actions
that left all observed scene fields unchanged. In the standard protocol a
repeated `take` can return `key_taken` although the inventory stays the same.
That event has no explicit negative reward. Only a value drop can trigger
the brake in that case.

| Cross-game measure | Control | Brake only | Jitter only | Brake + jitter |
| --- | ---: | ---: | ---: | ---: |
| Delayed doors, changed door under revised rule /576 | 418 | 418 | 418 | 418 |
| Delayed doors, unchanged door /576 | 565 | 565 | 565 | 565 |
| Signaling, revised mapping /1,536 | 1,520 | 1,534 | 1,513 | 1,526 |
| Uncued foraging, total net reward | 452 | 281 | 208 | 353 |
| Cued foraging, total net reward | 645 | 384 | 605 | 505 |

The delayed-door regression disappeared across all seeds. With both
features, total foraging reward recovered from 108 to 353 without season
cues and from 261 to 505 with cues. Both remained below the respective
controls, with four of twelve seeds beating control in each variant.
Uncued foraging early net reward from the first twenty days after each
season change was −148, versus −279 for control.

| Dungeon familiar probes | Control | Brake only | Jitter only | Brake + jitter |
| --- | ---: | ---: | ---: | ---: |
| Red after Red /360 | 168 | 224 | 175 | 210 |
| Blue after Blue /360 | 155 | 185 | 199 | 189 |
| Red after Blue /360 | 0 | 0 | 0 | 0 |

The combined setting still improved the frozen acquisition scores over
control, with a smaller gain than before the change. Red after Red fell
from 325 to 210 and post-Blue recovery fell from three wins to zero.
Brake alone led Red acquisition in this run and jitter alone led Blue
acquisition. Control and jitter-only records matched the previous run on
every seed for all five game variants.

The standard post-Blue courtyard trace stayed in the courtyard for all 32
decisions on both seeds with brake and jitter. Seed 101 kept taking the red
key it already held. Seed 108 repeatedly tried to unlock in the courtyard.
With separate stall feedback enabled, seed 101 exited east on turn 10 and
found treasure on turn 14. On the exit decision, net drive was 0.443 for
`take` and 0.481 for `east`. Seed 108 exited east on turn 2 after its first
failed unlock and timed out in the hallway. The two stall-feedback traces
had 35–47 observed motor sources per decision and their highest active
post-decision per-contact brakes were 0.084 and 0.116, respectively.
An isolated release build of the independent brake with the old 1.5 ceiling
reproduced both seeds' outputs exactly, including their standard and
stall-feedback trajectories. The feedback changed the routes at both ceilings.

#### Endogenous stall detection from exact receptor matches

The opt-in failed-action circuit now compares the sorted, deduplicated
receptors on the first observation after an action with those on the
preceding observation. Equality adds a shortfall of 0.5 to that action's
brake and can trigger one decision of jitter. The next observation consumes
the pending sensory check. Outcome and TD credit keep their own reference
to the action because that comparison can happen later. The brake also
reacts to reward below zero or prediction error below −0.05. Zero reward
with a sufficiently negative prediction error still qualifies.

The comparison repeated the four arms on seeds 101–112, with terminal
rewards only for dungeon training and frozen probes. This differs from
the preceding screen, whose frozen probes gave explicit door outcomes.
The dungeon still randomizes the pebble and echo tokens every turn and
the detector receives the complete encoded stimulus. The cross-game
runner retained its existing feedback schedules.

```sh
python -m experiments.dungeon_systems_trace --conditions current d2-nogo-brake-3.5 failed-action-brake-3.5 failure-jitter --seeds 101 102 103 104 105 106 107 108 109 110 111 112 --jobs 6
python -m experiments.game_retention --games doors signaling foraging cued-foraging --conditions full-biological-64 d2-nogo-brake-3.5 failed-action-brake-3.5 failure-jitter --seeds 101 102 103 104 105 106 107 108 109 110 111 112 --jobs 2
```

| Dungeon familiar probes | Control | Brake only | Jitter only | Brake + jitter |
| --- | ---: | ---: | ---: | ---: |
| Red after Red /360 | 168 | 259 | 167 | 211 |
| Blue after Blue /360 | 155 | 216 | 175 | 210 |
| Red after Blue /360 | 0 | 1 | 0 | 0 |

The only post-Blue win started in the courtyard on seed 106 with the brake
alone. No treatment recovered a post-Blue hallway or garden probe. The
disabled control reproduced the preceding dungeon score and training records,
and the cross-game control records matched.

| Cross-game measure | Control | Brake only | Jitter only | Brake + jitter |
| --- | ---: | ---: | ---: | ---: |
| Delayed Doors, changed door under revised rule /576 | 418 | 418 | 418 | 418 |
| Signaling, revised mapping /1,536 | 1,520 | 1,536 | 1,528 | 1,527 |
| Uncued foraging, total net reward | 452 | 340 | 330 | 477 |
| Cued foraging, total net reward | 645 | 363 | 742 | 526 |

All delayed-door scores matched. Uncued foraging with both features beat
control on six of twelve seeds. It earned more net reward overall, but
ate toxic cues 215/1,440 times in frozen probes versus 57/1,440 for control.
Cued foraging improved with jitter alone and fell with the brake enabled.
These are aggregate results on the previously used seed panel.

In the post-Blue courtyard traces, seed 101 only changed its choice from
`take` to `unlock` on turn 8 and never left the courtyard. Seed 108 changed
from `unlock` to `east` on turn 16 and reached the hallway without a key,
where it continued attempting `unlock` until timeout. Exact matches gave a
0.5 shortfall on turns 7, 8 and 27 for seed 101 and turn 16 for seed 108.
Changing scenery prevented a match on the other repeated observations.
The table reports the summed brake on active contacts after each decision
for the motor that kept repeating. This is a synaptic value before
transmission scaling, not net motor drive.

| Turn | 101 action | 101 stall | 101 brake on take | 108 action | 108 stall | 108 brake on unlock |
| ---: | --- | --- | ---: | --- | --- | ---: |
| 1 | `take` |  | 0.000 | `unlock` |  | 0.000 |
| 2 | `take` |  | 0.085 | `unlock` |  | 0.000 |
| 3 | `take` |  | 0.062 | `unlock` |  | 0.000 |
| 4 | `take` |  | 0.056 | `unlock` |  | 0.000 |
| 5 | `take` |  | 0.033 | `unlock` |  | 0.000 |
| 6 | `take` |  | 0.030 | `unlock` |  | 0.000 |
| 7 | `take` | yes | 1.265 | `unlock` |  | 0.000 |
| 8 | `unlock` | yes | 1.995 | `unlock` |  | 0.082 |
| 9 | `take` |  | 0.741 | `unlock` |  | 0.056 |
| 10 | `take` |  | 0.611 | `unlock` |  | 0.050 |
| 11 | `take` |  | 0.570 | `unlock` |  | 0.030 |
| 12 | `take` |  | 0.325 | `unlock` |  | 0.022 |
| 13 | `take` |  | 0.211 | `unlock` |  | 0.027 |
| 14 | `take` |  | 0.232 | `unlock` |  | 0.012 |
| 15 | `take` |  | 0.108 | `unlock` |  | 0.010 |
| 16 | `take` |  | 0.128 | `east` | yes | 1.254 |
| 17 | `take` |  | 0.059 | `unlock` |  | 0.308 |
| 18 | `take` |  | 0.049 | `unlock` |  | 0.239 |
| 19 | `take` |  | 0.044 | `unlock` |  | 0.163 |
| 20 | `take` |  | 0.030 | `unlock` |  | 0.110 |
| 21 | `take` |  | 0.016 | `unlock` |  | 0.099 |
| 22 | `take` |  | 0.089 | `unlock` |  | 0.059 |
| 23 | `take` |  | 0.070 | `unlock` |  | 0.078 |
| 24 | `take` |  | 0.065 | `unlock` |  | 0.031 |
| 25 | `take` |  | 0.036 | `unlock` |  | 0.111 |
| 26 | `take` |  | 0.026 | `unlock` |  | 0.079 |
| 27 | `take` | yes | 1.261 | `unlock` |  | 0.067 |
| 28 | `take` |  | 0.465 | `unlock` |  | 0.041 |
| 29 | `take` |  | 0.505 | `unlock` |  | 0.031 |
| 30 | `take` |  | 0.261 | `unlock` |  | 0.024 |
| 31 | `take` |  | 0.200 | `unlock` |  | 0.018 |
| 32 | `take` |  | 0.139 | `unlock` |  | 0.011 |

#### Sensory stall detection with receptor overlap at 0.70

This screen replaced exact equality with cosine overlap of sorted receptor
sets. The threshold was 0.70, with the same 0.5 shortfall as the exact-match
screen. The test with four fixed features, two rotating features and the
encoder's bias receptor measured 5/7 overlap and switched to the runner-up
on the first decision after the match. The benchmark commands, seeds,
conditions and terminal-only dungeon rewards match the preceding screen.

| Dungeon familiar probes | Control | Brake only | Jitter only | Brake + jitter |
| --- | ---: | ---: | ---: | ---: |
| Red after Red /360 | 168 | 349 | 256 | 353 |
| Blue after Blue /360 | 155 | 251 | 226 | 249 |
| Red after Blue /360 | 0 | 66 | 0 | 48 |

Brake alone recovered Red on seven seeds, with 59 courtyard, two hallway,
and five garden wins after Blue. The combined arm recovered Red on eight
seeds, with 39 courtyard, four hallway, and five garden wins. Both arms
used the detector during training and evaluation. The control reproduced
its previous benchmark records and fixed dungeon traces.

| Cross-game measure | Control | Brake only | Jitter only | Brake + jitter |
| --- | ---: | ---: | ---: | ---: |
| Delayed Doors, changed door under revised rule /576 | 418 | 418 | 418 | 418 |
| Signaling, revised mapping /1,536 | 1,520 | 1,533 | 1,527 | 1,524 |
| Uncued foraging, total net reward | 452 | 429 | 320 | 422 |
| Cued foraging, total net reward | 645 | 454 | 603 | 324 |

Brake only and brake plus jitter raised toxic eating on frozen uncued
probes from 57/1,440 to 510/1,440 and 482/1,440, respectively.
The repeated exposure schedule helps explain the risk of false positives.
Counting raw observations plus the bias receptor, no different-species
transition crossed 0.70. Among successive days with the same species,
936/3,547 uncued pairs and 1,907/3,502 cued pairs crossed 0.70 despite
time advancing. The exact detector would match only 79 and 30 of those
pairs. These are cue overlap counts, independent of whether the agent
selected a motor on each day.

The fixed post-Blue traces for the combined arm logged each sensory
comparison. Turn numbers below identify the next decision, after the
previous action and its observation.

| Seed and start | Opening actions | First stall flagged | Result |
| --- | --- | --- | --- |
| 101 courtyard | Take red key, then try unlock | Turn 3, 5/7 overlap after the failed unlock | Stayed in courtyard |
| 101 hallway with blue key | Try unlock | Turn 2, 5/7 overlap after the failed unlock | Stayed in hallway |
| 108 courtyard | Take red key, then repeat take | Turn 3, 6/7 overlap after the duplicate take | Stayed in courtyard |
| 108 hallway with blue key | Take torch, then try unlock | Turn 3, 6/7 overlap after the failed unlock | Stayed in hallway |

Across these four traces, all 120 no-op actions with a subsequent
observation triggered a brake. Of four progressing actions with a subsequent
observation, one also triggered a brake. That action picked up the torch
in seed 101's hallway, and its next observation overlapped 5/7.
The guide traces use a separate scenery stream from the scored panel.
In particular, one scored courtyard probe on seed 108 won with the
combination even though this fixed trace timed out.

Brake alone changed the two courtyard routes. On seed 101 the failed
unlock on turn 2 was followed by 5/7 overlap, and east won on turn 3.
The brain took the torch and opened the chest on turn 7. On seed 108
the second take on turn 2 was followed by 6/7 overlap. After additional
failed actions it went east on turn 17 and opened the chest on turn 21.
The fixed hallway traces still timed out. Seed 101 detected its first
failed unlock at 5/7 on turn 2. Seed 108 took the torch first and
detected its first failed unlock at 6/7 on turn 3. Successful moves
also sometimes crossed the threshold, including seed 101's first
east move at 5/7 on the following observation.

#### Trial-boundary clearing and a 0.78 sensory-overlap threshold

The next matched 12-seed run (101–112) combined two detector changes:
`feedback` now clears the pending sensory action and prior receptor set on
terminal or nonzero outcomes, and the cosine threshold rose from 0.70 to
0.78. The unit test confirms that 6/7 overlap still triggers a brake while
5/7 does not, and that a terminal outcome prevents an identical first cue in
the following trial from being treated as a stall. The full Rust suite passed.

| Dungeon familiar probes /360 | Control | D2 NoGo brake | Brake only | Jitter only |
| --- | ---: | ---: | ---: | ---: |
| Red after Red | 168 | 316 | 354 | 244 |
| Blue after Blue | 155 | 240 | 238 | 217 |
| Red after Blue | 0 | 3 | 4 | 0 |

The brake-only Red-after-Red total edged up from 349 to 354 versus the 0.70
screen, but Blue-after-Blue fell from 251 to 238 and Red-after-Blue dropped
from 66 to 4. It therefore did not preserve the earlier transfer result.

| Cross-game measure | Control | D2 NoGo brake | Brake only | Jitter only |
| --- | ---: | ---: | ---: | ---: |
| Delayed Doors, changed door under revised rule /576 | 418 | 418 | 418 | 418 |
| Signaling, revised mapping /1,536 | 1,520 | 1,532 | 1,536 | 1,498 |
| Uncued foraging, total net reward | 452 | 353 | 261 | 227 |
| Cued foraging, total net reward | 645 | 475 | 400 | 742 |

The initial combined run did not recover foraging: brake-only uncued reward
fell from 429 to 261 and cued reward from 454 to 400 versus the 0.70 screen.
To identify the cause, both edits were then tested separately on the same
seeds and conditions:

| Brake-only variant | Red after Red /360 | Blue after Blue /360 | Red after Blue /360 | Uncued net | Cued net | Doors /576 | Signaling /1,536 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.70, no boundary clear | 349 | 251 | 66 | 429 | 454 | 418 | 1,533 |
| 0.78 only | 354 | 238 | 4 | 429 | 448 | 418 | 1,535 |
| Boundary clear only | 349 | 251 | 66 | 261 | 400 | 418 | 1,536 |
| Both changes | 354 | 238 | 4 | 261 | 400 | 418 | 1,536 |

The cutoff increase caused the dungeon transfer loss: it leaves the previous
results unchanged in foraging, but drops Red-after-Blue from 66 to 4. In the
seed 101 post-Blue courtyard trace, the 0.70 detector flagged a 5/7 overlap
after a successful east move and the next action unlocked the door. At 0.78
that action was not braked; the learned policy repeated `take` and remained
in the courtyard. This indicates that the formerly labeled false-positive
transitions were behaviorally consequential, though the benchmark alone
cannot establish that braking successful moves is a sound general mechanism.

The outcome-boundary clear caused the foraging regressions: it reduced
uncued net reward from 429 to 261 and cued reward from 454 to 400, while
leaving dungeon scores unchanged. The earlier across-trial suppressions
were therefore not harmless false positives in these tasks; removing them
changed action selection and reduced aggregate reward. Delayed Doors stayed
at 418 in all four variants and Signaling remained near ceiling (1,533–1,536).
Both edits pass their unit tests, but these results do not support enabling
either as a default. They remain opt-in pending a general stall signal that
distinguishes a repeated unsuccessful action from a valid state transition.

#### Action-conditioned forward synapses and covert VTE lookahead

`configs/vte_lookahead.toml` extends `biological_64` with an opt-in forward
model and covert vicarious trial and error (VTE). `PredictionCircuit` grows a
separate, non-transmitting population of forward synapses from every fast
feature cell and every motor efference cell onto every fast feature cell,
with no peer cap. When the brain makes a training decision, it records the
active feature cells and the chosen efference cell. On the next observation,
each target's summed, clamped prediction is corrected by a local delta rule
(`forward_model_rate * (observed - predicted)`, weights within [0, 1]).
In this first version episode boundaries did not reset this, so the
transition from a terminal action to the next episode's start was learned as
experienced (changed in #23 below).

Before motor competition, each candidate's efference cell is probed
read-only. Relays predicted at ≥0.5 are scored by the critic
(`V = positive − negative`), and the predicted change is
`1 − cosine(current features, ŝ)`. The motor receives
`1.0·V + 0.5·change` before noise. Nothing spikes, no clock or
eligibility advances, and no weights change. With `vte_lookahead = false`, or
with both gains at 0, all 12 dungeon seeds reproduced `biological_64` exactly.
The Seed-29 brake trace and `engine_regression` were also unchanged.

Of these components, the forward synapses and their local delta rule are
neural. The rollout itself is orchestration code that reads synaptic weights
and is not spike-propagated simulation. The ≥0.5 readout threshold, the cosine
and the change-efficacy prior are hand-designed. The change term is an
intrinsic prior favoring predicted state transitions. It does not identify
rooms or correct actions.

Unit tests (`engine/tests/vte_lookahead.rs`) use an episodic two-state world.
After unrewarded exploration, action 0 from A predicts B (change ≈1) and
action 1 predicts A (change ≈0). After B is rewarded on its own, a frozen probe
from A selects action 0 by the value term alone (change gain 0). This is
latent learning, because A was never paired with reward. In a 12-seed sweep
the VTE probe chose action 0 12/12 times; the habit-only control did so 4/12
times. A first looped version, in which every action from B returned to A,
failed. An additive non-negative forward model cannot represent an action
whose outcome depends on the state (action 0 toggled A↔B).

| Dungeon familiar probes /360 (seeds 101–112) | `biological_64` | `dungeon_brake_3_5` | VTE | VTE value only | VTE change only | VTE + brake |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Red after Red | 168 | 316 | 253 | 204 | 179 | 267 |
| Blue after Red | 20 | 58 | 17 | 48 | 26 | 36 |
| Red after Blue | 0 | 3 | 0 | 0 | 0 | 17 |
| Blue after Blue | 155 | 240 | 194 | 171 | 202 | 240 |

Compared with its own `biological_64` base, VTE raised acquisition: Red after
Red rose from 168 to 253 and Blue after Blue from 155 to 194. Each term alone
gave less, but 12 seeds cannot separate an interaction from seed variance.
VTE did not match the failure brake. It recovered no Red probes after Blue.
Combined with the brake, VTE produced the largest post-Blue recovery
recorded under this sensory-overlap configuration (17/360 across 5 seeds,
against 3/360 for the brake alone), but Red after Red was lower (267 against
316).

The route traces show where covert lookahead helps and where it fails.
- **Before reversal.** In the seed 29 hallway after Red training, the forward
  model predicted that `west` leads to the courtyard (0.98). `west` received
  the highest value (+0.22 against +0.16 for `unlock`), and the brain moved
  west on turn 2.
- **After Blue.** The same hallway probe repeated `unlock` for all 32 turns.
  The VTE biases were nearly flat (+0.21 to +0.25) and the critic values were
  about 0.
- **Courtyard, seed 101 after Blue.** `take` was repeated for 32 turns.

Three general limitations are visible:
1. **Unpredictable scenery dominates the change term.** Random scenery
   features change every turn and are not predicted, so every action
   predicts about 0.5 change. The change term therefore cannot identify a
   stalled `take` or `unlock`.
2. **The additive model cannot express state × action outcomes.** For
   example, after Blue it predicted `key:red` in the seed 101 courtyard for
   every action, including the moves, before any key had been taken.
3. **The VTE bias is small next to the habit drive differences.** After Blue
   it is about 0.03 across actions, against habit drive gaps of 1–2.

| Cross-game measure (seeds 101–112) | `biological_64` | `dungeon_brake_3_5` | VTE | VTE + brake |
| --- | ---: | ---: | ---: | ---: |
| Delayed Doors, changed door under revised rule /576 | 418 | 418 | 418 | 418 |
| Signaling, revised mapping /1,536 | 1,520 | 1,532 | 1,523 | 1,526 |
| Uncued foraging, total net reward | 452 | 353 | 431 | 382 |
| Cued foraging, total net reward | 645 | 475 | 424 | 604 |

Single-trial adaptation was preserved: Doors was unchanged and Signaling stayed
near ceiling. Uncued foraging was roughly preserved (431 against 452), but cued
foraging fell from 645 to 424. In foraging, the forward model must predict
the outcome of eating, which depends on the species. That is again a
state × action interaction, so the covert bias there is probably noise rather
than foresight. This is unconfirmed; no foraging traces were inspected.
The shared detour (`experiments.sensorimotor_detour --config ...`) scored
0/500 for every preset and for the random policy. The legacy aversive
configuration also scores 0/100 after 2,000 episodes. This floor predates the
change, so the run gives no evidence either way about multi-step detour
planning.

#### #23: conjunctive forward synapses, predictability precision and episode boundaries

The additive forward model was replaced, behind the same opt-in switch, by
sparse conjunctive synapses `(pre-action feature cell i, efference cell m) →
next feature cell j`.
- **Prediction.** A prediction sums the active conjunctions' weights onto
  each target and clamps the total to [0, 1].
- **Marginal fallback.** If no active conjunction has been experienced, a
  motor-only marginal prediction is used instead.
- **Learning.** On the next observation, every active conjunction learns by
  `rate · (observed − predicted)`. The update covers the observed targets
  and any target predicted above 0.01. Weights stay in [0, 1], and weights
  below 1e-4 are pruned.
- **Precision.** Each feature cell keeps an EMA of its own squared
  prediction error (`var += 0.05 · (err² − var)`, starting at 0.1).
  Precision is `1 / (1 + 8 · var)`.
- **Rollout scoring.** Both vectors in the change term's cosine are weighted
  by precision. A relay enters `V(ŝ)` when `ŷ · precision ≥ 0.5`.
- **Boundary clearing.** Pending forward state (pre-action features and
  efference) is cleared on `start_episode`, `reset_activity`,
  `ablate_context` and terminal feedback.
- **Gains.** `vte_lookahead.toml` now uses gains 2.0/1.2, and
  `configs/vte_brake.toml` adds the 3.5 failure brake.

A normalised (mean) readout was tried first and rejected. It could not
represent a deterministic room when flickering scenery was also active: a
scenery conjunction must predict both rooms, which capped the room
prediction at about 0.5. The summed readout fixes this.

Neural versus external components:
- **Neural:** the conjunctive and marginal weights, the delta rule, and the
  error-variance trace are local synaptic or cellular state learned from
  experience. Feature names are never used.
- **External orchestration:** the conjunctions are lookup tables rather
  than grown cells, and the rollout reads weights instead of propagating
  spikes. The precision formula, the 0.5 relay threshold, the change prior
  and the gains are hand-set.
- **AGENTS.md caveat:** clearing pending state at episode boundaries was an
  explicit request. It conflicts with the guidance that episode boundaries
  are environmental events, not permission to reset neural state. It clears
  only the one-step pairing of a decision with its next observation; no
  weights or activity are touched.

Unit tests (`engine/tests/vte_lookahead.rs`) explore with the covert gains
silenced and probe with gains 2.0/1.2.
- **Looped A↔B world.** Action 0 flips the room and action 1 stays. The
  model predicts both directions (ŷ > 0.8 for the correct room, < 0.2 for
  the other). The change score is > 0.8 for the flip and < 0.2 for the stay.
  The additive model could not represent this.
- **Flickering scenery.** With two scenery features each present at
  p = 0.5, the rooms reach precision > 0.8 and the scenery < 0.5. Staying
  then scores change < 0.15 even with both scenery features on, and flipping
  scores > 0.7.
- **Episode boundaries.** With two-step episodes, neither terminal feedback
  nor `start_episode` lets a B-conditioned conjunction form. A matched run
  without any boundary does learn one.

All presets without VTE, the Seed-29 brake trace and `engine_regression`
remain bit-identical.

| Dungeon familiar probes /360 (seeds 101–112) | `biological_64` | `dungeon_brake_3_5` | VTE 2.0/1.2 | VTE + brake 2.0/1.2 | VTE 1.0/0.5 | VTE + brake 1.0/0.5 | additive VTE + brake (before #23) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Red after Red | 168 | 316 | 101 | 169 | 219 | 232 | 267 |
| Blue after Red | 20 | 58 | 0 | 1 | 3 | 9 | 36 |
| Red after Blue | 0 | 3 | 2 | 0 | 0 | 1 | 17 |
| Blue after Blue | 155 | 240 | 214 | 245 | 186 | 217 | 240 |

The conjunctive model with stronger gains **lowered** Red acquisition
(168 → 101 without the brake; 316 → 169 with it). Blue acquisition rose
slightly (155 → 214; 240 → 245). At the earlier 1.0/0.5 gains the losses
shrink, so most of the damage comes from the gain increase. Even at matched
gains, the conjunctive model did not beat the additive one: post-Blue Red
recovery was 1/360 against 17/360. That earlier 17 may therefore have been
seed-level noise. The post-Blue Red recovery problem remains unsolved.

The route traces show the precision mechanism working as intended, while
the decision is still governed by the habit drive.

At the first post-Blue turn, for each action (`west` / `unlock` / `take`):

| Start | Preset | Change | V(ŝ') | VTE bias | Habit drive | Action chosen |
| --- | --- | --- | --- | --- | --- | --- |
| Seed 101 courtyard | VTE | 0.07 / 0.07 / 0.28 | ≈ −0.01 for all | 0.07 / 0.06 / 0.33 | 1.39 / 2.05 / 1.28 | `unlock` for 32 turns |
| Seed 101 hallway, blue key | VTE | 0.32 / 0.43 / 0.39 | +0.11 / −0.01 / −0.01 | 0.60 / 0.50 / 0.45 | 2.50 / 4.93 / 2.30 | `unlock` for 32 turns |
| Seed 29 hallway, blue key | VTE | 0.33 / 0.50 / 0.24 | +0.14 / +0.01 / +0.13 | 0.66 / 0.61 / 0.56 | 1.64 / 3.54 / 3.85 | `take`, then `unlock` |
| Seed 29 courtyard | VTE | 0.09 / 0.07 / 0.27 | ≈ −0.01 for all | 0.09 / 0.06 / 0.30 | 0.97 / 1.17 / 1.83 | `take` for 32 turns |
| Seed 29 hallway | VTE + brake | 0.37 / 0.49 / 0.33 | +0.25 / +0.28 / +0.25 | 0.94 / 1.15 / 0.90 | 2.22 / 3.77 / 2.60 | `unlock` for 26 turns |

Precision on the same turns. For each action, the room/key/torch/door
features predicted at ŷ ≥ 0.3 are listed with their logged precision π. The
mean is weighted by ŷ. Scenery precision covers all `shiny_pebble`/`echo`
tokens in that brain.

| Start | Preset | `west` predicts (π) | `unlock` predicts (π) | `take` predicts (π) | Mean π, `west` / `unlock` / `take` | Scenery π |
| --- | --- | --- | --- | --- | --- | --- |
| Seed 101 courtyard | VTE | courtyard 1.00, key:none 1.00 | courtyard 1.00, key:none 1.00 | courtyard 1.00, key:red 1.00 | 0.99 / 0.99 / 0.99 | 0.28–0.57, median 0.42 |
| Seed 101 hallway, blue key | VTE | courtyard 1.00, key:blue 0.70 | hallway 0.90, key:none 1.00, door:True 0.83 (ŷ 0.56) | hallway 0.90, torch:True 1.00, key:none 1.00, key:blue 0.70 (ŷ 0.67) | 0.91 / 0.93 / 0.93 | 0.28–0.57, median 0.42 |
| Seed 29 hallway, blue key | VTE | courtyard 1.00, key:blue 0.94 | hallway 0.98, key:none 0.84 (ŷ 0.85), door:True 0.96 (ŷ 0.85) | hallway 0.98, torch:True 1.00, key:blue 0.94 (ŷ 0.91) | 0.97 / 0.93 / 0.98 | 0.33–0.74, median 0.41 |
| Seed 29 courtyard | VTE | courtyard 1.00, key:none 0.84 | courtyard 1.00, key:none 0.84 | courtyard 1.00, key:red 1.00 | 0.94 / 0.94 / 0.98 | 0.33–0.74, median 0.41 |
| Seed 29 hallway | VTE + brake | courtyard 1.00, key:blue 0.89 | hallway 0.85, key:none 0.93, door:True 0.78 (ŷ 0.77) | hallway 0.85, torch:True 1.00, key:blue 0.89 (ŷ 0.89), key:none 0.93 (ŷ 0.82) | 0.85 / 0.84 / 0.86 | — |

Precision does not discriminate between the actions: every action's
predicted structural features have similar, high precision. The action
differences come from *which* features are predicted. In both courtyards,
`west` and `unlock` predict the current state, so change is 0.07–0.09. `take`
predicts `key:red`, a key that is not present after Blue, so change is 0.27–0.28.
Low scenery precision is what removes the old ~0.5 change floor from
the stalled actions.

What the traces show:
- **Precision.** Room, key and door features reach precision 0.71–1.0;
  `shiny_pebble`/`echo` tokens reach 0.30–0.80, mostly 0.35–0.55.
- **Courtyard.** The stalled `west` and `unlock` now predict little change
  (0.02–0.09, against about 0.5 before #23).
- **Seed 101 hallway.** The model predicts that `west` reaches the
  courtyard carrying the blue key, and `west` gets the highest value and
  bias.
- **Seed 29 hallway.** `unlock` is still predicted to change state (0.50),
  because its conjunctions carry over from Red training, where unlocking
  consumed the key. State × action conjunctions of order 1 cannot condition
  on key colour × lock.
- **Bias versus habit.** The VTE bias spread (0.1–0.3) remains far below
  the habit gaps (0.7–2.4).
- **Seed 29 overall.** Both VTE presets score 0/30 Red after Red.

| Cross-game (seeds 101–112, `game_retention`) | `biological_64` | VTE | VTE + brake |
| --- | ---: | ---: | ---: |
| Delayed Doors, changed door under revised rule /576 | 418 | 418 | 418 |
| Signaling, revised mapping /1,536 | 1,520 | 1,520 | 1,532 |
| Uncued foraging, total net reward | 452 | 430 | 296 |
| Cued foraging, total net reward | 645 | 645 | 475 |

Cued foraging returned to 645, but **not because conjunctions separated
species outcomes**. In Signaling and in foraging without `felt`, every
trial is `choose` followed by terminal feedback, with no post-action
observation. The new boundary clearing therefore leaves the forward model
with nothing to learn. A cued-foraging run recorded 0 updates, and every
action received the same bias (change 1.0, bias 1.2). The earlier drop to 424
came from spurious "this trial's action → next trial's random species"
transitions that are no longer learned. VTE + brake matches the brake-only
results exactly (Signaling 1,532, cued foraging 475; see the first VTE
table), consistent with VTE being inert there. The small uncued change
(452 → 430) shows that a uniform bias is not perfectly neutral in the
spiking competition.

A direct `seasonal_foraging` sweep with `felt = true` (seeds 101–112, total
net) shows the model active. There, eating is followed by an observed
`felt:energy`/`felt:sick` outcome, and the model learned (e.g. 746 updates
and 32 conjunctions on seed 101):

| Preset | Cued | Uncued |
| --- | ---: | ---: |
| `biological_64` | 49 | 223 |
| VTE | 53 | 263 |
| `dungeon_brake_3_5` | 79 | 175 |
| VTE + brake | 67 | 177 |

These are single sweeps without variance estimates, and the differences are
not established.

Next steps (POTENTIAL_EXPERIMENTS #23):
- Scale the covert bias relative to the habit drive range instead of by
  fixed gains.
- Grow higher-order (feature × feature × action) conjunctive cells on
  persistent forward prediction error.
- Lesion the forward population on frozen copies.

#### Generalization tournament and VTE habit arbitration

Earlier mechanisms were tuned on one game at a time. The
`experiments.generalization_tournament` runner scores every candidate on the
same seeds across five benchmark families. It reuses the existing protocol
functions unchanged and normalises eight metrics onto [0, 1]:

| Metric | Source | Normalisation |
| --- | --- | --- |
| `seq_stability_speed` | #18 second-skill accuracy at its 256th trial, mean of `return-AB`/`return-BA` | (x − 0.5) / 0.5 |
| `seq_stability_retention` | #18 first-skill full-panel accuracy before return | (x − 0.5) / 0.5 |
| `dungeon_acquisition` | mean of Red after Red and Blue after Blue (30-trial frozen panels) | x |
| `dungeon_retention` | Red after Blue | x / 0.5 |
| `doors_adaptation` | changed-door opens after reversal /48 | (x − 0.333) / 0.667 |
| `signaling_adaptation` | revised-mapping food /128 | (x − 0.25) / 0.75 |
| `foraging_uncued`, `foraging_cued` | net reward per seed | (x + 150) / 210 |

Scoring rules:
- Each metric's raw score is averaged over seeds before normalising. Values
  are clamped to [0, 1].
- Rankings use `geo_mean_norm`, the geometric mean with a 1e-3 floor; ties
  are broken by `mean_norm`. `min_norm` gives the worst metric, and Pareto
  membership is computed on the eight normalised metrics.

Caveats on the scale:
- The 0.5 ceiling for `dungeon_retention` is an evaluation-only choice.
- Signaling has three chirps, so chance is 1/3. The specified 0.25 floor
  slightly inflates that metric.
- Every candidate except the brake arms scores 0 retention. Their geometric
  means therefore sit on the floor term and reduce to a scaled geometric mean
  of the other seven metrics.

The screen budget is 2,048 #18 trials and 1,024 dungeon episodes per phase.
Each record logs the raw, normalised and per-seed values plus the resolved
`config_toml`.

**Habit arbitration (`vte_habit_attenuation`).** This option is opt-in,
defaults to 0, and requires `vte_lookahead`.

When it is non-zero, motor competition is arbitrated by an internal trigger.
The arbiter is active when any of these holds:
- the uncertainty pause is set;
- the last outcome fell short of expectation;
- a contributing contact carries a failure brake.

While active, the arbiter injects a negative current equal to
`a × unbraked habitual drive` into each motor before the covert VTE bias
and the brake act. The effective drive is
`(1 − a)·habit − brake + VTE bias`. The trigger uses only signals the brain
already computes, so it is a general mechanism that does not inspect task
state. However, this is a scalar arbitration rule written in code, not a
learned prefrontal circuit.

Two Rust tests cover the option:
- A 4.0-strength imposed habit is overridden by lookahead only while the
  shortfall trigger is active.
- Untriggered attenuation is bit-identical to no attenuation.

Neither the default presets nor the Seed-29 `dungeon_brake_3_5` trace
(`84ce084b…`) changed.

Stage 1 screen (seeds 17, 29, 47, 59, 61, 67). The dungeon column gives wins
out of 180 as Red after Red / Blue after Blue / Red after Blue.

| Rank | Candidate | Seq speed | Seq retention | Dungeon RaR/BaB/RaB | Doors | Signaling | Foraging | Cued | mean | geo | min (metric) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | `bio64_brake_jitter` | 0.942 | 0.967 | 163/119/10 | 0.781 | 1.000 | 25.0 | 49.0 | 0.771 | 0.665 | 0.111 (retention) |
| 2 | `bio64_brake_only` | 0.938 | 0.962 | 119/119/3 | 0.781 | 1.000 | 11.2 | 32.3 | 0.725 | 0.547 | 0.033 (retention) |
| 3 | `biological_64` | 1.000 | 1.000 | 124/93/0 | 0.781 | 0.956 | 16.0 | 63.2 | 0.751 | 0.363 | 0 |
| 4 | `bio64_vte_brake` | 0.910 | 0.965 | 52/127/0 | 0.781 | 1.000 | 26.7 | 49.0 | 0.713 | 0.345 | 0 |
| 5 | `bio64_vte` | 0.989 | 1.000 | 14/90/0 | 0.781 | 0.956 | 18.3 | 63.2 | 0.710 | 0.331 | 0 |
| 6 | `inertia_64` | 0.999 | 0.881 | 116/80/0 | 0.618 | 0.997 | 21.3 | 51.7 | 0.688 | 0.329 | 0 |
| 7 | `bio64_vte_brake_arbiter` | 0.923 | 0.942 | 0/127/0 | 0.667 | 0.983 | −2.5 | 15.3 | 0.631 | 0.303 | 0 |
| 8 | `inertia_512` | 0.968 | 0.955 | 57/88/0 | 0.365 | 0.964 | 13.0 | 57.5 | 0.627 | 0.242 | 0 |
| 9 | `biological_512` | 0.999 | 1.000 | 118/80/0 | 0.344 | 0.926 | 3.5 | 59.8 | 0.649 | 0.222 | 0 |
| 10 | `baseline` | 0.718 | 0.192 | 0/23/4 | 0.000 | 0.646 | −24.8 | −23.0 | 0.284 | 0.063 | 0 (seq retention) |

The Pareto front is `bio64_brake_jitter`, `biological_64`, `bio64_vte_brake`,
`bio64_vte`, `inertia_64` and `inertia_512`.

Confirm stage: top three, 12 seeds (adding 71, 79, 83, 89, 97, 101), 8,192
#18 trials. The dungeon column gives wins out of 360.

| Candidate | Seq speed | Seq retention | Dungeon RaR/BaB/RaB | Doors | Signaling | Foraging | Cued | mean | geo | min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bio64_brake_jitter` | 0.938 | 0.985 | 340/239/10 | 0.717 | 0.999 | 38.3 | 50.3 | 0.767 | 0.608 | 0.056 |
| `bio64_brake_only` | 0.941 | 0.985 | 226/239/7 | 0.717 | 0.997 | 16.2 | 26.2 | 0.717 | 0.548 | 0.039 |
| `biological_64` | 0.993 | 1.000 | 261/179/0 | 0.717 | 0.978 | 22.2 | 52.7 | 0.741 | 0.357 | 0 |

What the screen shows:

- **Brake plus jitter generalises best**, and the result held at 12 seeds.
  - It improves dungeon acquisition and is roughly neutral on cued foraging
    (50 against 53).
  - It costs a little #18 second-skill speed (0.94 against 0.99).
  - Its lead in the geometric mean comes almost entirely from non-zero Red
    after Blue, which occurred on only 2 of 12 seeds (17 and 47: 1 and 9 of
    30). That is evidence of occasional recovery, not reliable retention.
- **Brake without jitter** lowers cued foraging (26 against 53).
- **`biological_64` scores highest on the mean of the seven
  non-retention metrics.** It has the best #18 scores and cued foraging but
  never recovers Red.
- **Inertia 512** (with or without context) costs changed-door adaptation
  (0.34–0.37 against 0.78) and does not improve dungeon retention. Removing
  temporal context and the pause lowers #18 retention and doors.
- **VTE lowers dungeon Red acquisition.** VTE alone scores 14/180 Red after
  Red against 124/180, and VTE + brake scores 52/180. Signaling and cued
  foraging match the non-VTE arms because those tasks give the forward model
  no post-action observation (#23).
- **The habit arbiter is a negative result.** With attenuation 0.65 it
  scored 0/180 Red after Red on all six seeds and lowered foraging (−2.5 and
  15.3).
  - A seed-17 diagnostic (four 256-episode Red-training blocks) found the
    arbiter active on 74% of decisions in the first block. Attenuated drives
    then fell below motor threshold, so 212–255 of every 256 episodes ended in
    a quiet, no-action decision. Exploration stopped and Red was never
    learned.
  - Milder settings did not avoid the problem. At 0.30, 123–246 episodes per
    block ended quiet and Red was not learned. At 0.15, last-block Red wins
    fell from 213 to 62.
  - Early learning fails continually, so a trigger based on shortfall,
    pause or brake is active 60–90% of the time. It is not a selective
    conflict signal.
  - Scaling down habit drive also lowers the total excitation that motor
    competition needs. The VTE bias of 0.1–0.3 cannot replace it.

Limitations:
- The screen uses only 6 seeds and short #18 budgets.
- Doors uses 16 reversal rounds, and its changed-door score is identical
  across most arms.
- Seed-to-seed variance in Red after Blue is large.

Suggested follow-ups (POTENTIAL_EXPERIMENTS #24):
- A contrast-preserving arbiter that compresses habit differences around
  their mean, rather than lowering total drive.
- A trigger normalised by the learner's running failure rate, so it marks
  surprise rather than routine early failure.
- A covert bias scaled to the habit range.

Reproduce:

```sh
python -m experiments.generalization_tournament --stage screen --jobs 10 --output results/screen.jsonl > screen.md
python -m experiments.generalization_tournament --stage confirm --finalists-from results/screen.jsonl --jobs 10 --output results/confirm.jsonl > confirm.md
```

#### Promoted default and the reliability-gated VTE referee

**Default promotion.** `configs/integrated_default.toml` now holds the
tournament winner `bio64_brake_jitter`. That is `biological_64` with
`failed_action_brake = 3.5`, `failed_action_decay = 0.90` and
`failure_jitter_gain = 0.35`, the same content as `dungeon_brake_3_5.toml`.
The previous preset is kept as `configs/integrated_previous.toml`.

The promotion also applies to the Python constructor default:
- `brain.options.INTEGRATED_OPTIONS`, the implicit fallback that
  `brain.engine.resolve_options` applies to every reward-enabled brain, now
  includes the promoted stability and brake settings. A reward-enabled
  `create_brain` call with no explicit options therefore resolves to exactly
  `integrated_default.toml`. This is checked by a Python test.
- If `synaptic_asymmetry=True` is set, temporal context and the uncertainty
  pause fall back to off, because the two are incompatible. If
  `temporal_context=False` is set, context-gated plasticity falls back to off.
- `INTEGRATED_PREVIOUS_OPTIONS` (= `integrated_previous.toml`) reproduces the
  constructor default before this promotion. `PREVIOUS_DEFAULTS` still
  reproduces the pre-integration brain; it now also carries the neutral
  stability values explicitly. `BIOLOGICAL_64_OPTIONS` pins the brake off.
- `brain.options.INTEGRATED_DEFAULT` is the complete promoted brain
  (associative, all systems, predictive associations and `INTEGRATED_OPTIONS`).
- Historical runners pin the previous neutral stability base
  (`STABILITY_PREVIOUS`) under their named conditions, so their documented
  results are unchanged. These are `knowledge_stability`, `game_retention`,
  `dungeon_systems_trace`, the tournament's dungeon base, and the
  `engine_regression` fixtures; the fixtures remain 19/19 bit-identical.
  `knowledge_stability --conditions full` aliases `integrated_previous`.
  Presets loaded with `--config` are complete and override the pinned base.
- **Behaviour change:** conditions that deliberately follow the brain default
  now run the promoted stack. These are curriculum `full`, `no-short-term`,
  `no-replay` and `no-prediction`, plus `full-integrated` in the curriculum
  and seasonal harnesses and `integrated` / `integrated-td` in
  `simple_learning`. Earlier tables for those rows were produced with
  `INTEGRATED_PREVIOUS_OPTIONS`.

**Referee mechanism.** This replaces the attenuation arbiter, a negative
result described above. `vte_habit_attenuation` keeps its name, its [0, 1]
range and its requirement for `vte_lookahead`, but its meaning changes:

- **Forward reliability:** For each candidate efference copy, reliability
  is experience × precision.
  - Experience is the mean of n/(n + 8) over the current features' visit
    counts n for that (feature, efference) pair.
  - Precision is the ŷ-weighted mean predictability precision of the
    conjunctive prediction.
  - The motor-only marginal fallback never counts.
  - The motors' mean gives `forward_reliability`. An untrained model, or a
    task without post-action observations (Signaling, non-felt foraging),
    gives 0.
- **Habit uncertainty:** 1 while the uncertainty pause is set, or while any
  active contact onto a candidate motor carries a failure brake; otherwise 0.
  Raw outcome shortfall no longer triggers it.
- **Arbitration weight:** α = clamp(a × reliability × uncertainty, 0, 1).
- **Arbitration:** When α > 0, a zero-sum current is injected:

  ```text
  referee_i = α·spread·(vte_i − mean vte) − α·(habit_i − mean habit)
  ```

  - `habit` is the unbraked habitual readout.
  - `spread = max(max habit − min habit, 0.12)`.
  - `vte_i` is the covert score `value_gain·V(ŝ′) + change_gain·Δs`.
  - Habit contrast is compressed by (1 − α) around its mean, and a VTE
    preference scaled to the habit range is added.
  - Mean drive is unchanged. The raw VTE bias is not also applied, and the
    synaptic brake still acts afterwards.
- **Inactive behaviour:** When α = 0, behaviour is bit-identical to the
  brake + jitter brain.

The reliability, uncertainty and α are computed from internal signals.
However, the combination rule is a fixed arbitration formula in code, not a
learned prefrontal or striatal circuit.

The preset is `configs/vte_referee.toml`: `integrated_default` plus
`vte_lookahead = true`, value gain 1.0, change gain 0.5,
`forward_model_rate = 0.15` and attenuation 0.70.

The tournament grid entry `bio64_vte_brake_arbiter` now runs with the
referee semantics. It no longer reproduces the table above.

**Tests.** Four Rust tests in `engine/tests/vte_lookahead.rs` cover the
referee:
- **Mean preservation:** Mean drive is preserved exactly, and spread is
  exactly (1 − α) × the original with the VTE gains set to 0.
- **Reliability gating:** An untrained forward model keeps α = 0 even while
  the brake triggers uncertainty. Trajectory, weights and clock are then
  bit-identical to the non-VTE brake + jitter brain.
- **Override:** A trained model overrides a 4.0 habit only when that habit's
  contact is braked. It does not win at attenuation 0, or at 0.7 with no
  brake. Every drive stays above 0.5.
- **Validation:** The option requires lookahead.

Other checks:
- `cargo test` passes 95 tests in both feature modes, and the 271 Python
  tests pass.
- `engine_regression` and the Seed-29 `dungeon_brake_3_5` hash
  (`84ce084b…`) are unchanged.

**Screen (6 seeds, 17–67).**

| Candidate | Seq speed | Seq retention | Dungeon RaR/BaB/RaB (/180) | Doors | Signaling | Foraging | Cued | mean | geo | min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vte_referee` | 0.942 | 0.967 | 176/120/26 | 0.781 | 1.000 | 25.0 | 49.0 | 0.798 | 0.754 | 0.289 |
| `integrated_default` | 0.942 | 0.967 | 163/119/10 | 0.781 | 1.000 | 25.0 | 49.0 | 0.771 | 0.665 | 0.111 |
| `vte_referee_off` (attenuation 0) | 0.909 | 0.965 | 118/103/11 | 0.781 | 1.000 | 26.7 | 49.0 | 0.743 | 0.647 | 0.122 |
| `biological_64` | 1.000 | 1.000 | 124/93/0 | 0.781 | 0.956 | 16.0 | 63.2 | 0.751 | 0.363 | 0 |
| `vte_lookahead` | 0.989 | 1.000 | 14/90/0 | 0.781 | 0.956 | 18.3 | 63.2 | 0.710 | 0.331 | 0 |

`integrated_default` reproduces the earlier `bio64_brake_jitter` screen
exactly. `vte_referee_off` is a matched ablation: the same lookahead, gains
and brake, with the raw, unarbitrated VTE bias. It is worse than both the
referee and plain brake + jitter on acquisition. That points to the referee,
not the extra lookahead, as the source of the gain.

**Confirm (12 seeds, 8,192 #18 trials).**

| Candidate | Seq speed | Seq retention | Dungeon RaR/BaB/RaB (/360) | Doors | Signaling | Foraging | Cued | mean | geo | min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vte_referee` | 0.938 | 0.985 | 350/250/58 | 0.717 | 0.999 | 38.3 | 50.3 | 0.803 | 0.761 | 0.322 |
| `integrated_default` | 0.938 | 0.985 | 340/239/10 | 0.717 | 0.999 | 38.3 | 50.3 | 0.767 | 0.608 | 0.056 |

Red after Blue per seed (/30) was:

| Seed | 17 | 29 | 47 | 59 | 61 | 67 | 71 | 79 | 83 | 89 | 97 | 101 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vte_referee` | 5 | 2 | 11 | 3 | 0 | 5 | 11 | 10 | 0 | 10 | 1 | 0 |
| `integrated_default` | 1 | 0 | 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Recovery is non-zero on 10 of 12 seeds under the referee, against 2 of 12
without it. The other six metrics are bit-identical between the two arms:
- In #18 and Signaling, reliability stays at 0 or no brake fires.
- In Doors and foraging, behaviour is unchanged.

Acquisition also improves slightly.

**Hallway trace (`vte_referee`, frozen probe after Blue, Red lock,
hallway start holding the blue key).** Each row lists, in order:
- the turn;
- α, the forward reliability and the habit uncertainty;
- the mean drive (habit → final);
- the action with the highest habit drive, and the action chosen;
- the VTE change score of `unlock` and of `west`.

| Seed | Turn | α | reliability | uncertainty | mean drive | top habit → chosen | unlock Δs | west Δs |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| 29 | 1 | 0 | 0.69 | 0 | 1.596 → 1.596 | unlock 3.29 → unlock (locked) | 0.41 | 0.32 |
| 29 | 2 | 0.48 | 0.69 | 1 | 1.515 → 1.515 | unlock 3.09→2.02 → take (torch) | 0.38 | 0.33 |
| 29 | 3 | 0.48 | 0.69 | 1 | 2.090 → 2.090 | unlock 4.05→2.95 → unlock (locked) | 0.40 | 0.30 |
| 101 | 1 | 0 | 0.68 | 0 | 2.490 → 2.490 | take 5.21 → take (torch) | 0.49 | 0.34 |
| 101 | 2 | 0 | 0.72 | 0 | 2.520 → 2.520 | unlock 5.32 → unlock (locked) | 0.45 | 0.29 |
| 101 | 3 | 0.50 | 0.71 | 1 | 2.254 → 2.254 | unlock 4.86→3.68 → unlock (locked) | 0.40 | 0.29 |

What the trace shows:
- The referee engages as designed. It engages once the failed `unlock` has
  braked its contacts, keeps the mean drive exactly, and roughly halves the
  habit contrast. No motor goes quiet.
- It does not pick `west`, because the forward model still predicts the
  Blue-era outcome. Under Blue training, `unlock` while holding the blue key
  opened the door. After the switch, `unlock` keeps the largest predicted
  change (Δs 0.38–0.49) even though the door now stays locked.
- V(ŝ′) is nearly flat across actions (0.00–0.16), so value adds little
  preference.
- These two seeds are among the weakest recoveries (2 and 0 of 30). Most of
  the gain comes from seeds where compressed habits let the brake and jitter
  explore sooner.
- Precision does not help here. A stale but formerly deterministic
  transition keeps high precision until enough contradicting transitions
  are learned.

**Training statistics.** Over 1,024 Red and then 1,024 Blue episodes, seeds
29 and 101 had zero quiet episodes. The training win counts were:

| Seed | Red | Blue |
| --- | ---: | ---: |
| 29 | 637 | 595 |
| 101 | 608 | 544 |

However, α > 0 on 85–91% of training decisions, with a mean α of about 0.4.
A residual decaying brake is almost always present on some active contact,
so the binary uncertainty trigger is not selective. The referee therefore
acts mostly as a persistent blend of habit and lookahead, not as an
occasional conflict referee. The benefit comes from mean-preserving
compression, which avoids the earlier starvation, and from reliability
gating, not from selective timing.

Neural and external components:
- **Neural or synaptic:** the forward synapses, visit counts and precision;
  the habit drives; the brake.
- **External:** the arbitration formula and the binary trigger, which are
  fixed rules over internal signals. The tournament scores are evaluation
  only.

Limitations:
- The dungeon results use one 1,024-episode budget.
- Red after Blue is still at most 11 of 30 per seed, so retention is partial.
- The trigger rate makes "uncertainty gating" a misnomer in practice.
- The forward model is not revised fast enough after a rule switch.

Follow-ups are in POTENTIAL_EXPERIMENTS #24.

Reproduce:

```sh
python -m experiments.generalization_tournament --stage screen --seeds 17 29 47 59 61 67 --presets integrated_default biological_64 vte_lookahead vte_referee --jobs 8 --output results/referee_screen.jsonl
python -m experiments.generalization_tournament --stage confirm --presets integrated_default vte_referee --jobs 8 --output results/referee_confirm.jsonl
```

## 25. Brake-discounted covert change and thresholded habit uncertainty

The requested two changes are implemented: covert predicted change is multiplied
by `1 - clamp(total_active_brake / max(failed_action_brake, 1e-6), 0, 1)`;
habit uncertainty requires an individual active motor contact's brake to exceed
`0.25`, or the existing stable-write pause. The brake sum uses the same source
factors as the motor readout. Predicted sensory activations, predicted value and
forward synapses are unchanged by this readout discount. In this repository the
rollout is in `engine/src/brain/lookahead.rs`.

**Result: the implementation works as specified, but the cognitive outcome
regresses.** This is evidence against this pair of changes at these settings,
not evidence of improved recovery or rule learning. No benchmark thresholds,
training budgets or held-out panels were changed.

### Twelve-seed confirmation

Both arms were freshly run on seeds 17, 29, 47, 59, 61, 67, 71, 79, 83, 89,
97 and 101, with 8,192 stability trials and 1,024 dungeon episodes per phase.
All 168 task records completed; none were reused. Acquisition is the mean of
Red-after-Red and Blue-after-Blue success rates. Each dungeon panel has 30
trials per seed, 360 per arm.

| Metric | `integrated_default` | updated `vte_referee` |
| --- | ---: | ---: |
| Sequential speed | 0.938477 | 0.938477 |
| Sequential retention | 0.984863 | 0.984863 |
| Dungeon acquisition | 0.804167 | 0.770833 |
| Red after Red | 340/360 | 316/360 |
| Blue after Blue | 239/360 | 239/360 |
| Red after Blue | 10/360 | 1/360 |
| Doors adaptation | 0.717014 | 0.717014 |
| Signaling adaptation | 0.999349 | 0.999349 |
| Uncued foraging | 38.333333 | 38.333333 |
| Cued foraging | 50.333333 | 50.333333 |
| Mean normalised | 0.766508 | 0.756091 |
| Geometric mean normalised | 0.608097 | 0.453602 |
| Minimum normalised (dungeon retention) | 0.055556 | 0.005556 |

All 72 paired non-dungeon task records have exactly equal raw dictionaries,
so all six non-dungeon metrics remain bit-identical. The integrated default
also reproduces the previous confirmation's dungeon totals. Updated referee
recovery is nonzero on only one seed, versus two for the default and ten for
the previous referee. The previous referee's Red-after-Blue total was 58/360,
its geometric mean 0.761, and its minimum normalised metric 0.322.

Red after Blue per seed (/30):

| Seed | 17 | 29 | 47 | 59 | 61 | 67 | 71 | 79 | 83 | 89 | 97 | 101 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `integrated_default` | 1 | 0 | 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| updated `vte_referee` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 |

### Seed 29 and 101 hallway diagnostics

These are frozen probes after complete retraining, under the Red lock while
holding the blue key. Training changes the learned policy, so the trajectories
are no longer the previous referee's trajectories: both seeds take the torch
on Turn 1 and first fail `unlock` on Turn 2. Neither chooses `west` in its
32-turn hallway trace; neither reaches treasure. Both diagnostic panel totals
match their tournament records exactly.

The following are the actual, brake-discounted covert change scores. Later
rows include detected stalls and cases where `west` finally leads covertly.

| Seed | Turn | Action / outcome | unlock Δs | west Δs | α | Habit uncertainty |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 29 | 1 | take / torch taken | 0.5403 | 0.3115 | 0 | 0 |
| 29 | 2 | unlock / locked | 0.5031 | 0.3064 | 0 | 0 |
| 29 | 3 | unlock / locked | 0.5062 | 0.2806 | 0 | 0 |
| 29 | 6 | unlock / locked | 0.3522 | 0.3028 | 0 | 0 |
| 29 | 27 | take / torch taken | 0.2551 | 0.2785 | 0 | 0 |
| 101 | 1 | take / torch taken | 0.3539 | 0.2800 | 0 | 0 |
| 101 | 2 | unlock / locked | 0.4204 | 0.2652 | 0 | 0 |
| 101 | 3 | unlock / locked | 0.3910 | 0.2863 | 0 | 0 |
| 101 | 4 | take / torch taken | 0.2927 | 0.2744 | 0 | 0 |
| 101 | 6 | take / torch taken | 0.2355 | 0.2747 | 0 | 0 |
| 101 | 8 | take / torch taken | 0.1508 | 0.2747 | 0 | 0 |

Two limits of the requested mechanism are visible:

- The first failed unlock does not create a sensory-stall brake at the next
  observation. Both seeds' Turn 3 receptor overlap is 0.7143, below the existing
  0.78 stall threshold because the observation includes changing scenery. There
  is therefore no active unlock brake to discount on Turn 3. Seed 29 first
  detects a stall on Turn 6, Seed 101 on Turn 4. The environment's `locked`
  event is diagnostic information; the brain receives observations and the
  existing reward protocol, without an added per-event failure signal.
- Brakes are distributed over active contacts and decay with simulated time.
  Even when their sum reduces covert change, an individual contact can remain
  far below 0.25. Across the hallway traces the largest contact brake measured
  after a decision is 0.0556 (29) / 0.0585 (101). Recorded habit uncertainty
  and α remain zero on all 32 turns for both seeds. A covert preference for
  `west` therefore has no arbitration effect on those turns.

Training duty is counted after every learning choice, including quiet choices,
as `active_steps / steps` for α > 0. The combined rate is weighted by actual
decision counts, not the mean of the two phase rates.

| Seed | Red α > 0 / steps | Red duty | Blue α > 0 / steps | Blue duty | Combined duty |
| --- | ---: | ---: | ---: | ---: | ---: |
| 29 | 7,871 / 24,286 | 32.41% | 2,732 / 18,800 | 14.53% | 24.61% |
| 101 | 6,223 / 28,491 | 21.84% | 2,749 / 20,259 | 13.57% | 18.40% |

Duty is substantially below the previously reported 85–91%, but that reduction
does not establish useful conflict selectivity: the referee also misses these
observed hallway stalls. Training wins were 594 Red / 579 Blue for Seed 29
and 307 Red / 512 Blue for Seed 101, versus the previous referee's 637/595
and 608/544. Red-after-Blue evaluation remains 0/30 for both diagnostic seeds.

### Mechanisms, validation and limitations

The existing neural/synaptic components supply habit drives, forward weights,
precision and transient failure brakes. The covert rollout still uses the
existing synaptic tables; its readout, the brake discount, arbitration and
uncertainty threshold are fixed calculations over internal signals. This
experiment adds no environment-specific reasoning, hidden-state access or
external solution algorithm. Diagnostic counters and frozen copies are
read-only scientific instrumentation, separate from ordinary training.

Validation: all 97 Rust tests and 272 Python tests pass, as do all 19 recorded
engine regression checks. New Rust tests verify proportional summed-contact
discounting, saturation, preserved forward weights/value, an unchanged
unbraked alternative and a flipped covert preference; they also check brakes
0, 0.001, 0.249, 0.25 and 0.250001 with and without the stable-write pause.
The prior braked-habit test now uses a brake above the new threshold.

This compares the two requested changes together. Without separate ablations,
their individual causal contributions to the regression are not established.
The familiar post-switch panels test retention/adaptation, not unseen-rule
generalisation. Unchanged performance in the six other metrics shows no
detected regression in those protocols; it does not demonstrate broader
transfer. Follow-ups are proposed in POTENTIAL_EXPERIMENTS #25: discount-only
and threshold-only controls, a scale-aware uncertainty signal, and general
sensory-noise tolerance in stall detection. No additional learning changes
were made to improve these negative results.

Raw artifacts: [confirmation JSONL](results/referee_v2_confirm.jsonl) and
[full diagnostic JSONL](results/referee_v2_trace.jsonl). Both match the repository's
existing JSONL ignore rule and remain available locally.

Reproduce after rebuilding the extension:

```sh
(cd engine && ../.venv/bin/maturin develop --release)
(cd engine && cargo test)
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m experiments.engine_regression
.venv/bin/python -m experiments.generalization_tournament --stage confirm --presets integrated_default vte_referee --jobs 8 --output results/referee_v2_confirm.jsonl
.venv/bin/python -m experiments.dungeon_systems_trace --config configs/vte_referee.toml --seeds 29 101 --episodes 1024 --jobs 2 > results/referee_v2_trace.jsonl
```

Use a fresh tournament output path when rerunning changed engine code: the
runner reuses existing task records by candidate, seed, task and budget.

## 26. Spiking motor-conflict cell

**Result:** replacing the individual-contact brake threshold with a spiking
coincidence monitor restores some post-Blue Red recovery (36/360 versus #25's
1/360 and integrated default's 10/360). It does not reproduce the original
referee's 58/360, and Red acquisition declines. The new trigger is effectively
continuous in the two diagnostic seeds, not selective.

### Implementation and architectural boundary

Each action group now has a fixed `Kind::Conflict` cell at `(-14, menu)`,
including groups registered later. Its threshold is 1.0, membrane retention
and refractory interval are zero, and it is not a credit source. The brain
owns allocation and compaction remapping; research views expose the cells and
the last coincidence current. No environment allocates or edits these cells.

When lookahead is enabled, each nonnegative post-brake motor drive supplies
`0.60 * clamp(drive / leader, 0, 1)` current, or zero when the leader is at most
1e-6. Motor readout already includes the failure brake through
`effective_weight_at`, so it is not subtracted a second time. The conflict cell
is integrated once for the coming motor tick. Its spike gates uncertainty
alongside the existing stable-write pause; forward reliability still scales α.
The brake discount of covert Δs from #25 remains intact.

Early integration is carried in the lattice's current bundle so ordinary tick
bookkeeping publishes the spike, last-spike time and accurate recording of
the pre-integration membrane and current. This avoids an extra simulated tick,
double integration, or putting a current decision's spike in the preceding
tick. The cell gets no input when lookahead is disabled.

This is an actual spiking monitor with engineered inputs, not learned conflict
detection. Normalising the motor drives, setting their gain, and translating
the spike into the existing referee weight remain fixed calculations. The
forward synaptic tables, habit learning, precision and failure brakes are
unchanged. No task-specific action rule, hidden-state access or external
solution search was added. The anatomical ACC analogy is a motivation, not an
experimentally established equivalence.

### Twelve-seed confirmation

All 168 task records were freshly run on the same twelve confirmation seeds,
8,192 stability trials and 1,024 dungeon episodes per phase. The panel and
normalisation are unchanged. Each dungeon total is out of 360.

| Metric | `integrated_default` | conflict-cell `vte_referee` |
| --- | ---: | ---: |
| Sequential speed | 0.938477 | 0.938477 |
| Sequential retention | 0.984863 | 0.984863 |
| Dungeon acquisition | 0.804167 | 0.713889 |
| Red after Red | 340/360 | 270/360 |
| Blue after Blue | 239/360 | 244/360 |
| Red after Blue | 10/360 | 36/360 |
| Doors adaptation | 0.717014 | 0.717014 |
| Signaling adaptation | 0.999349 | 0.999349 |
| Uncued foraging | 38.333333 | 38.333333 |
| Cued foraging | 50.333333 | 50.333333 |
| Mean normalised | 0.766508 | 0.773278 |
| Geometric mean normalised | 0.608097 | 0.703148 |
| Minimum normalised (dungeon retention) | 0.055556 | 0.200000 |

All 84 integrated-default task dictionaries exactly match the previous run;
all 72 paired non-dungeon task dictionaries match between the two current
arms. Thus all six non-dungeon metrics remain bit-identical. Both arms are on
the Pareto frontier: the conflict arm improves retention while sacrificing
acquisition. Recovery is nonzero on eight seeds, versus two for default.

Red after Blue per seed (/30):

| Seed | 17 | 29 | 47 | 59 | 61 | 67 | 71 | 79 | 83 | 89 | 97 | 101 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `integrated_default` | 1 | 0 | 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| conflict-cell `vte_referee` | 0 | 1 | 1 | 10 | 0 | 0 | 0 | 3 | 5 | 10 | 1 | 5 |

The original residual-brake referee remains better on these dungeon metrics:
350 Red-after-Red, 250 Blue-after-Blue and 58 Red-after-Blue; geometric mean
0.761 and minimum normalised score 0.322. This experiment's improvement over
#25 should not be mistaken for improvement over that original arm. Separate
arms have been retrained; these are not matched frozen interventions on the
same learned brain.

### Hallway traces after Blue, under the Red lock

Both probes start in the hallway holding the blue key, with learning frozen.
These are actual brake-discounted change scores. Each trace lasts 32 turns;
the conflict cell spikes on all 32 turns in both seeds. The table includes
initial failures and later changes in covert preference.

| Seed | Turn | Conflict current | Spike | α | unlock Δs | west Δs | Action / outcome |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | --- |
| 29 | 1 | 1.7968 | yes | 0.4797 | 0.4675 | 0.3245 | take / torch taken |
| 29 | 2 | 1.9937 | yes | 0.4828 | 0.4578 | 0.3172 | unlock / locked |
| 29 | 3 | 2.0519 | yes | 0.4764 | 0.4553 | 0.3296 | unlock / locked |
| 29 | 6 | 2.2075 | yes | 0.4783 | 0.3101 | 0.3067 | take / torch taken |
| 29 | 9 | 2.3492 | yes | 0.4761 | 0.2707 | 0.3178 | take / torch taken |
| 29 | 32 | 2.1166 | yes | 0.4771 | 0.3520 | 0.3243 | unlock / locked |
| 101 | 1 | 1.9519 | yes | 0.4578 | 0.3864 | 0.2967 | unlock / locked |
| 101 | 2 | 1.9641 | yes | 0.4556 | 0.4322 | 0.2708 | unlock / locked |
| 101 | 3 | 1.8292 | yes | 0.4611 | 0.4880 | 0.2381 | unlock / locked |
| 101 | 4 | 2.3192 | yes | 0.4591 | 0.3005 | 0.2493 | take / torch taken |
| 101 | 6 | 2.4365 | yes | 0.4643 | 0.1991 | 0.2616 | unlock / locked |
| 101 | 7 | 3.0157 | yes | 0.4643 | 0.0940 | 0.2616 | take / torch taken |
| 101 | 8 | 2.4539 | yes | 0.4643 | 0.1654 | 0.2616 | east / locked |
| 101 | 10 | 2.6049 | yes | 0.4665 | 0.2006 | 0.2868 | west / move to courtyard |
| 101 | 11 | 3.1887 | yes | 0.4831 | 0.1371 | 0.0475 | east / move to hallway |
| 101 | 32 | 2.0905 | yes | 0.4695 | 0.3500 | 0.2395 | unlock / locked |

Seed 29 never chooses west. Seed 101 chooses west once, on Turn 10, but
returns east immediately and does not complete the route. Neither particular
hallway trace reaches treasure. A higher covert Δs for west is not sufficient
to guarantee selection: habit contrast is only partly compressed, and the
referee also includes predicted value. Diagnostic evaluation totals exactly
match the corresponding tournament records: Seed 29 RaR/BaB/RaB = 24/20/1;
Seed 101 = 27/20/5. Their post-Blue Red wins all come from courtyard starts,
with zero hallway-blue or garden-blue wins.

### Training arbitration duty

Counters are read-only and taken after every learning choice. Duty counts
α > 0, not just uncertainty or a conflict spike.

| Seed | Phase | α-active / steps | α duty | Conflict spikes / steps |
| --- | --- | ---: | ---: | ---: |
| 29 | Red | 29,434 / 29,435 | 99.9966% | 29,435 / 29,435 |
| 29 | Blue | 20,052 / 20,052 | 100% | 20,052 / 20,052 |
| 29 | Combined | 49,486 / 49,487 | 99.9980% | 49,487 / 49,487 |
| 101 | Red | 25,877 / 25,878 | 99.9961% | 25,878 / 25,878 |
| 101 | Blue | 19,032 / 19,032 | 100% | 19,032 / 19,032 |
| 101 | Combined | 44,909 / 44,910 | 99.9978% | 44,910 / 44,910 |

The first decision has α = 0 because the forward model has no learned
reliability yet, despite a conflict spike. In contrast with #25's 24.61% /
18.40%, this is near-continuous arbitration. The specified gain demonstrates
the desired two-motor examples (0.7714 for 3.5/1.0; 1.14 for 2.0/1.8), but
the dungeon has six motors. Summing all their normalised positive drives
produces above-threshold current even without a newly failed action. Hallway
currents range from 1.7968–2.3544 (29) and 1.8292–3.1887 (101). A spiking
threshold alone does not solve the population-size/selectivity problem.

Training wins were 253 Red / 533 Blue for Seed 29 and 447 Red / 583 Blue for
Seed 101. Retention and acquisition remain incomplete, and the familiar
post-switch protocol does not establish unseen-rule generalisation or
transfer. No new learned capability is claimed.

### Verification and infrastructure accounting

All 102 Rust tests, 273 Python tests and 19 recorded engine regression
scenarios pass. Tests cover clear and competing plans, the selected unbraked
alternative, spike flags and membership, recording of the spike/current,
one-tick timing, no subthreshold accumulation, zero/negative inputs, the pause
override, dynamic group allocation, compaction remapping, disabled-VTE
trajectories and reseeded RNG, and threshold-treatment RNG isolation.

Adding one silent fixed neuron per group necessarily changes neuron counts.
Count fixtures now include those cells. The fixed-lifetime harness keeps its
original 424 sensory/motor slots and encoder channels, and explicitly accounts
for six extra fixed monitors (430 total). The sleep audit treats fixed
monitors as infrastructure rather than removable isolated cells. These are
topology-accounting changes; training streams and cognitive pass criteria are
unchanged.

Legacy recording files and their expected behavioural hashes were preserved.
The regression comparator permits only added conflict cells that are silent,
at their default state, and disconnected; it still checks all original cells,
synapses, actions and spike traces. The old Rust neural-state hash makes the
same explicit inert-cell check before hashing the unchanged original cells.
A new Python test ensures active or connected added monitors fail comparison.
All 84 integrated-default benchmark records additionally match #25 exactly.

Follow-ups are in POTENTIAL_EXPERIMENTS #26: compare with a matched scalar
gate to isolate the contribution of the spiking implementation, and test
general population-size-aware inhibitory competition. Neither is implemented
here. No gain or threshold was retuned to improve this run.

Raw artifacts: [confirmation JSONL](results/referee_conflict_confirm.jsonl) and
[full diagnostic JSONL](results/referee_conflict_trace.jsonl), retained locally under
the existing JSONL ignore rule.

```sh
(cd engine && ../.venv/bin/maturin develop --release)
(cd engine && cargo test)
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m experiments.engine_regression
.venv/bin/python -m experiments.generalization_tournament --stage confirm --presets integrated_default vte_referee --jobs 8 --output results/referee_conflict_confirm.jsonl
.venv/bin/python -m experiments.dungeon_systems_trace --config configs/vte_referee.toml --seeds 29 101 --episodes 1024 --jobs 2 > results/referee_conflict_trace.jsonl
```

Use a fresh output filename for changed engine code; the tournament runner
otherwise reuses completed task records by candidate, seed, task and budget.

## 27. Top-two conflict coincidence and quadratic change discount

**Result:** Red-after-Blue recovery improves to 64/360, versus integrated
default's 10/360, #26's all-motor conflict cell's 36/360, and the original
residual-brake referee's 58/360. Red acquisition improves over #26 but remains
below default. The six non-dungeon metrics stay bit-identical. Arbitration
duty drops, but remains high; useful selective timing is not established.

### Changes and validation

Only the two requested mechanisms changed. The conflict monitor now receives
`0.60 * (1 + clamp(runner_up / leader, 0, 1))` from the top two nonnegative
post-brake drives, or zero when `leader <= 1e-6`. Top-two extraction uses one
pass, handles ties, consumes no RNG draws and leaves the motor order intact.
Adding weaker alternatives no longer increases coincidence current. For a
positive leader, firing requires a runner-up at least two-thirds as strong.
Motor readout already includes the brake, so it is still applied exactly once.

The covert predicted-change score now uses
`(1 - brake_inhibition).powi(2)`. A half-strength brake therefore retains 25%
of the raw change score, versus 50% with the previous linear discount. The
readout does not rewrite forward synapses, predicted sensory activation or
predicted value. It is not faster forward-model unlearning. The rollout is in
`engine/src/brain/lookahead.rs`; coincidence input is in `brain/motor.rs`.

All 103 Rust tests, 273 Python tests and 19 recorded engine regression checks
pass. The new six-motor test verifies silence at
`[3.5, 0.8, 0.7, 0.6, 0.5, 0.5]` (current 0.737143, α = 0), and firing at
`[2.0, 1.8, 0.5, 0.5, 0.5, 0.5]` (current 1.14, α > 0). It also checks
permutations, tied leaders and a single positive drive. Learned forward
reliability is positive in every probe, so zero reliability cannot explain
silence. The discount test verifies the exact quadratic response at brake
fractions 0, 0.25, 0.5, 0.8, 1 and 2, including saturation, preserved value
and forward weights, an unaffected alternative, and a preference flip at
half-strength braking. Existing spike/tick, pause, compaction and disabled-VTE
trajectory/RNG tests remain passing. No additional infrastructure was added.

### Twelve-seed confirmation

All 168 task records were freshly run, with no reuse, on the same twelve
seeds, 8,192 stability trials and 1,024 dungeon episodes per phase. Panels and
scoring are unchanged. Each dungeon total is out of 360.

| Metric | `integrated_default` | top-two `vte_referee` |
| --- | ---: | ---: |
| Sequential speed | 0.938477 | 0.938477 |
| Sequential retention | 0.984863 | 0.984863 |
| Dungeon acquisition | 0.804167 | 0.754167 |
| Red after Red | 340/360 | 289/360 |
| Blue after Blue | 239/360 | 254/360 |
| Red after Blue | 10/360 | 64/360 |
| Doors adaptation | 0.717014 | 0.717014 |
| Signaling adaptation | 0.999349 | 0.999349 |
| Uncued foraging | 38.333333 | 38.333333 |
| Cued foraging | 50.333333 | 50.333333 |
| Mean normalised | 0.766508 | 0.797758 |
| Geometric mean normalised | 0.608097 | 0.760783 |
| Minimum normalised (dungeon retention) | 0.055556 | 0.355556 |

All 84 integrated-default task dictionaries match #26 exactly, and all 72
paired non-dungeon task dictionaries match between the current arms. Both
arms remain on the Pareto frontier because top-two arbitration trades some
acquisition for greater retention. Compared with #26, dungeon totals change
from 270/244/36 to 289/254/64 (RaR/BaB/RaB). Compared with the original
residual-brake referee's 350/250/58, retention rises while Red acquisition
falls substantially. The current geometric mean rounds to the original
referee's reported 0.761; this is not uniform improvement across metrics.

Red after Blue per seed (/30):

| Seed | 17 | 29 | 47 | 59 | 61 | 67 | 71 | 79 | 83 | 89 | 97 | 101 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `integrated_default` | 1 | 0 | 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| top-two `vte_referee` | 10 | 7 | 0 | 7 | 0 | 10 | 0 | 13 | 9 | 7 | 1 | 0 |

Recovery is nonzero on eight seeds, versus two for default and ten for the
original residual-brake referee. Improvement is concentrated in some seeds;
Seed 101 loses #26's 5/30 recovery and returns to 0/30.

### Seed 29 and Seed 101 hallway traces

These are frozen probes after complete retraining, with a Red lock and the
blue key. Both run to the 32-turn limit without reaching treasure. Neither
chooses west. Seed 29 leaves the hallway north on Turn 9 and remains in the
alcove; Seed 101 stays in the hallway throughout. The following are actual
quadratically discounted change scores, not raw forward change.

| Seed | Turn | Room | Conflict current | Spike | α | unlock Δs | west Δs | Action / outcome |
| --- | ---: | --- | ---: | :---: | ---: | ---: | ---: | --- |
| 29 | 1 | hallway | 0.9212 | no | 0.4679 | 0.2547 | 0.3086 | unlock / locked |
| 29 | 2 | hallway | 0.9567 | no | 0.4725 | 0.1077 | 0.3134 | unlock / locked |
| 29 | 3 | hallway | 0.9606 | no | 0.4674 | 0.1665 | 0.2608 | unlock / locked |
| 29 | 6 | hallway | 0.9920 | no | 0.4678 | 0.1052 | 0.2636 | unlock / locked |
| 29 | 9 | hallway | 0.9957 | no | 0.4658 | 0.0677 | 0.2844 | north / move to alcove |
| 29 | 10 | alcove | 1.1884 | yes | 0.4849 | 0.1155 | 0.0751 | north / wall |
| 101 | 1 | hallway | 0.9640 | no | 0 | 0.4165 | 0.3041 | take / torch taken |
| 101 | 2 | hallway | 1.0505 | yes | 0.4951 | 0.4004 | 0.3076 | unlock / locked |
| 101 | 3 | hallway | 1.0545 | yes | 0.4928 | 0.4360 | 0.3046 | unlock / locked |
| 101 | 4 | hallway | 1.1542 | yes | 0.4959 | 0.2206 | 0.3070 | take / torch taken |
| 101 | 6 | hallway | 1.1129 | yes | 0.4921 | 0.1420 | 0.3213 | unlock / locked |
| 101 | 7 | hallway | 1.1837 | yes | 0.4921 | 0.0425 | 0.3213 | take / torch taken |
| 101 | 32 | hallway | 1.0906 | yes | 0.4906 | 0.3640 | 0.2923 | unlock / locked |

Seed 29's conflict cell spikes on 22/32 turns, while α is active on all 32.
The existing stable-write pause overrides conflict silence on the other ten
turns. Seed 101 spikes and arbitrates on 31/32 turns, staying silent on Turn 1.
The top-two monitor can therefore be silent in a six-motor hallway, but that
does not guarantee α is off.

On Seed 101, west first exceeds unlock's discounted Δs on Turn 4, versus
Turn 6 in #26's trace. It still is not selected. Remaining habit drive and
predicted value also enter arbitration. Both changes were applied together
and each arm was retrained, so the trace difference alone does not isolate a
causal contribution of the quadratic discount. The two diagnostic panel
totals match their tournament records: Seed 29 RaR/BaB/RaB = 30/20/7;
Seed 101 = 30/20/0. Seed 29's seven retained wins come from courtyard starts,
with zero hallway-blue or garden-blue wins.

### Training duty and limitations

Each learning choice contributes one step, including quiet choices. Combined
rates use actual phase decision counts, not an unweighted mean of phase rates.

| Seed | Phase | α-active / steps | α duty | Conflict-spike duty |
| --- | --- | ---: | ---: | ---: |
| 29 | Red | 20,878 / 20,903 | 99.8804% | 99.8421% |
| 29 | Blue | 16,690 / 18,628 | 89.5963% | 88.2167% |
| 29 | Combined | 37,568 / 39,531 | 95.0343% | 94.3639% |
| 101 | Red | 23,986 / 24,015 | 99.8792% | 99.8168% |
| 101 | Blue | 14,513 / 20,192 | 71.8750% | 68.9332% |
| 101 | Combined | 38,499 / 44,207 | 87.0880% | 85.7104% |

These fall from #26's 99.9980% / 99.9978% combined α duty, but remain high,
especially during Red training. The requested drop to a selectively timed
stall/conflict signal is therefore not confirmed. Competition between the
top two plans is still common, and the pause override can keep arbitration
active when the monitor is silent. Duty alone is not evidence that firing
tracks useful conflict.

Training wins were 695 Red / 579 Blue for Seed 29 and 562 Red / 528 Blue for
Seed 101. Retention and acquisition remain incomplete. The familiar switched
panels test retention/adaptation, not unseen-rule generalisation. Unchanged
non-dungeon metrics show no detected loss in those protocols, not new transfer.

The monitor's spike is neural activity; selecting the top two drives,
normalising their input, applying the fixed quadratic discount and computing
the existing referee weight remain engineered readouts. No learned ACC-like
capability is claimed. No environment-specific reasoning, hidden environmental
state, new reward signals or forced neural resets were introduced. Scientific
instrumentation remains separate from the ordinary experience interface.

Potential follow-ups are in POTENTIAL_EXPERIMENTS #27: top-two-only and
quadratic-only matched controls, and diagnostics of the pause override and
habit/value/change contributions. No additional mechanisms were implemented
or retuned to improve these results.

Raw artifacts: [confirmation JSONL](results/referee_top2_confirm.jsonl) and
[full diagnostic JSONL](results/referee_top2_trace.jsonl), retained locally under the
existing JSONL ignore rule.

```sh
(cd engine && ../.venv/bin/maturin develop --release)
(cd engine && cargo test)
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m experiments.engine_regression
.venv/bin/python -m experiments.generalization_tournament --stage confirm --presets integrated_default vte_referee --jobs 8 --output results/referee_top2_confirm.jsonl
.venv/bin/python -m experiments.dungeon_systems_trace --config configs/vte_referee.toml --seeds 29 101 --episodes 1024 --jobs 2 > results/referee_top2_trace.jsonl
```

Use a fresh tournament output filename after changing engine code; completed
tasks in an existing output are reused by candidate, seed, task and budget.

## 28. Saturating conductance for conflict inputs

**Result: the requested acquisition/recovery targets are not met.** Red
acquisition improves slightly from #27's 289/360 to 296/360, remaining below
integrated default's 340/360. Red-after-Blue recovery falls from 64/360 to
33/360. Combined arbitration duty falls, but Blue-phase duty rises and both
diagnostic hallway monitors remain fully saturated.

### Change and correctness checks

The conflict cell now receives
`min(0.60, 0.40 * leader) + min(0.60, 0.40 * runner_up)` from the same top-two
nonnegative post-brake drives. The division by leader and its epsilon guard
are removed. Each input supplies at most 0.60 current, so one input alone
cannot cross threshold 1.0. Weak inputs retain their absolute scale rather
than being promoted to near-threshold current by relative normalisation.

Top-two selection, the spiking cell and tick scheduling, the stable-write pause,
forward-reliability scaling, referee formula, and quadratic Δs brake discount
are unchanged. No new learning mechanism, environment feedback or diagnostic
interface was introduced. The only production change is the input transfer
function in `engine/src/brain/motor.rs`.

All 104 Rust tests, 273 Python tests and 19 recorded engine regression checks
pass. The new conductance test confirms:

| Motor drives | Conflict current | Spike | α |
| --- | ---: | :---: | --- |
| 0.12 / 0.11 | 0.092 | no | 0 |
| 3.5 / 0.5 | 0.80 | no | 0 |
| 2.0 / 1.6 | 1.20 | yes | positive |

Those three probes use positive learned forward reliability and no pause, so
the silent cases cannot pass simply because reliability is zero. A separate
untrained weak-input probe also remains silent. Existing six-motor,
permutation, tie, single-input, spike-recording, compaction, pause-override,
quadratic-discount and disabled-VTE/RNG controls pass. Older fixtures now use
the new currents: for example, the braked 2.0/1.8 pair supplies 1.20 rather
than 1.14. A clear-habit fixture now uses 3.5/0.5; under the requested law,
3.5/1.0 reaches threshold exactly and is no longer a silent case.

### Twelve-seed confirmation

All 168 task records were freshly run, with no reuse, on the same twelve
seeds, 8,192 stability trials and 1,024 dungeon episodes per phase. The panel
and scoring are unchanged. Each dungeon total is out of 360.

| Metric | `integrated_default` | saturated `vte_referee` |
| --- | ---: | ---: |
| Sequential speed | 0.938477 | 0.938477 |
| Sequential retention | 0.984863 | 0.984863 |
| Dungeon acquisition | 0.804167 | 0.752778 |
| Red after Red | 340/360 | 296/360 |
| Blue after Blue | 239/360 | 246/360 |
| Red after Blue | 10/360 | 33/360 |
| Doors adaptation | 0.717014 | 0.717014 |
| Signaling adaptation | 0.999349 | 0.999349 |
| Uncued foraging | 38.333333 | 38.333333 |
| Cued foraging | 50.333333 | 50.333333 |
| Mean normalised | 0.766508 | 0.776056 |
| Geometric mean normalised | 0.608097 | 0.700168 |
| Minimum normalised (dungeon retention) | 0.055556 | 0.183333 |

All 84 integrated-default raw task dictionaries exactly match #27. All 72
paired non-dungeon task dictionaries match between the current arms, leaving
all six non-dungeon metrics bit-identical. Both current arms are on the
Pareto frontier: saturation improves retention over default while sacrificing
acquisition. However, the previous #27 arm dominates saturation on the eight
tournament metrics: six are identical, and both combined dungeon acquisition
and retention were higher under #27. Its mean/geometric/minimum normalised
scores were 0.797758 / 0.760783 / 0.355556.

The requested Red acquisition target is missed by 44 successes; the 64+
post-Blue recovery target is missed by 31. Red acquisition gains seven over
#27, but Blue acquisition loses eight, so combined acquisition also declines
slightly. These results do not support this input law as an improvement over
the prior top-two normalisation at the requested gain and cap.

Per-seed dungeon results (/30; RaR = Red after Red, BaB = Blue after Blue,
RaB = Red after Blue):

| Seed | Default RaB | Saturated RaR | Saturated BaB | Saturated RaB |
| --- | ---: | ---: | ---: | ---: |
| 17 | 1 | 30 | 20 | 0 |
| 29 | 0 | 30 | 20 | 2 |
| 47 | 9 | 21 | 20 | 0 |
| 59 | 0 | 30 | 20 | 5 |
| 61 | 0 | 29 | 20 | 2 |
| 67 | 0 | 28 | 20 | 1 |
| 71 | 0 | 14 | 26 | 10 |
| 79 | 0 | 27 | 20 | 0 |
| 83 | 0 | 27 | 20 | 7 |
| 89 | 0 | 0 | 20 | 0 |
| 97 | 0 | 30 | 20 | 6 |
| 101 | 0 | 30 | 20 | 0 |

Recovery is nonzero on seven seeds, versus two for default and eight for #27.
Seed 89 acquires no Red evaluation successes, while Seed 71 acquires only
14/30. A slightly higher aggregate Red score therefore does not indicate
consistent acquisition across seeds.

### Seed 29 and Seed 101 training duty

Counters are taken after every learning choice, including quiet choices.
Combined duty weights phases by their actual decision counts.

| Seed | Phase | α-active / steps | Saturated α duty | Previous #27 α duty | Conflict-spike duty |
| --- | --- | ---: | ---: | ---: | ---: |
| 29 | Red | 17,486 / 23,446 | 74.5799% | 99.8804% | 62.9660% |
| 29 | Blue | 18,099 / 20,072 | 90.1704% | 89.5963% | 89.4181% |
| 29 | Combined | 35,585 / 43,518 | 81.7708% | 95.0343% | 75.1666% |
| 101 | Red | 13,119 / 28,966 | 45.2910% | 99.8792% | 35.4588% |
| 101 | Blue | 18,750 / 19,925 | 94.1029% | 71.8750% | 93.6010% |
| 101 | Combined | 31,869 / 48,891 | 65.1838% | 87.0880% | 59.1540% |

The aggregate decrease is concentrated in Red training. Blue-phase duty
actually increases for both seeds, especially Seed 101. α duty exceeds spike
duty because the existing stable-write pause can independently engage the
referee. Lower aggregate duty therefore does not establish useful conflict
selectivity or improved learning.

Training wins were 612 Red / 523 Blue for Seed 29 and 285 Red / 561 Blue for
Seed 101, compared with #27's 695/579 and 562/528. Both seeds score 30/30 on
the final Red-after-Red evaluation, but their Red training wins are lower
than in #27; this is not evidence that initial learning became faster.

The separate frozen diagnostic panels exactly reproduce their tournament
totals: Seed 29 RaR/BaB/RaB = 30/20/2, Seed 101 = 30/20/0. Both 32-turn
hallway-blue probes stay in the hallway, never choose west and never reach
treasure. In both probes the coincidence current is exactly 1.20, with a
conflict spike and α > 0 on all 32 turns: both monitored inputs reach their
conductance caps. For example, Seed 101 on Turn 4 has unlock Δs = 0.1648
versus west Δs = 0.2948, but chooses take; Turn 6 has 0.1372 versus 0.2929
and still chooses unlock. The quadratic discount can favour west covertly
without overcoming the remaining habit/value contributions.

### Interpretation and next diagnostics

The input law passes its scalar examples, but it does not ensure the desired
experimental outcome. The actual input is an aggregate motor readout across
active neural contacts; being silent on weak scalar ties does not ensure
silence throughout early training. Conversely, when both inputs are strong
enough to saturate, their relative dominance no longer changes the current.
The retained pause override is another independent trigger. These are limits
of interpreting this fixed transfer function as a selective conflict signal.

The spiking monitor and underlying learned synapses remain neural components.
Top-two extraction, the conductance law, quadratic efficacy discount and
referee are engineered readouts; no learned ACC-like capability is claimed.
No environment-specific reasoning, hidden environmental state, extra reward
signals, forced memory operations or evaluation changes were added. Frozen
panels test familiar rule-switch retention, not unseen-rule generalisation.
The unchanged six metrics show no detected loss in those protocols, not new
transfer. Gains and losses across seeds are reported without retuning.

Potential follow-ups are in POTENTIAL_EXPERIMENTS #28: inspect aggregate drive
scale, contact counts and pause overrides before proposing a different
mechanism. No additional mechanism or parameter tuning was implemented after
these negative results.

Raw artifacts: [confirmation JSONL](results/referee_saturated_confirm.jsonl) and
[full diagnostic JSONL](results/referee_saturated_trace.jsonl), retained locally under
the existing JSONL ignore rule.

```sh
(cd engine && ../.venv/bin/maturin develop --release)
(cd engine && cargo test)
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m experiments.engine_regression
.venv/bin/python -m experiments.generalization_tournament --stage confirm --presets integrated_default vte_referee --jobs 8 --output results/referee_saturated_confirm.jsonl
.venv/bin/python -m experiments.dungeon_systems_trace --config configs/vte_referee.toml --seeds 29 101 --episodes 1024 --jobs 2 > results/referee_saturated_trace.jsonl
```

Use a fresh output filename after changing engine code; the tournament runner
otherwise reuses completed task records by candidate, seed, task and budget.

## 29. Amplitude × relative-margin candidate and automatic rollback

**Decision: reject the selective candidate and restore the 64/360 top-two
checkpoint (#27).** Candidate recovery is 14/360 and geometric mean is
0.626206, below the required 64/360 and 0.761. The candidate reduces arbitration
duty but loses recovery. Its input law and spike-only uncertainty are no
longer active in the working tree or installed engine.

### Predeclared rule and candidate implementation

The candidate used
`min(1.20, 0.40 * (leader + runner_up)) * clamp(runner_up / leader, 0, 1)`,
with zero current for `leader <= 1e-6`. Habit uncertainty depended only on the
conflict spike; the stable-write pause could not engage the referee. The
quadratic Δs brake discount remained unchanged.

Acceptance required all three of the following, evaluated before rounding:

- `geo_mean_norm >= 0.761`;
- Red after Blue at least 64/360;
- no regression in any of the six aggregate non-dungeon raw metrics relative
  to the #27 checkpoint.

The saved checkpoint's full-precision geometric mean is 0.7607829652059235,
reported previously as 0.761. The candidate was tested against the user's
explicit 0.761 cutoff, without silently relaxing it to the saved value. This
rounding distinction does not affect the rejection: the candidate is far
below either threshold and also fails the recovery bar.

Candidate tests verified silence for 0.12/0.11 (current 0.084333) and 4.9/2.3
(0.563265), and firing for 2.0/1.75 (1.05). Reliability was positive in those
controlled probes. Separate tests verified that a stable-write pause cannot
activate α when the conflict cell is silent. The mean-preservation fixture
used strong competing plans rather than a pause intervention. All 104 Rust
tests, 273 Python tests and 19 recorded engine regression checks passed for
the candidate before benchmarking.

### Twelve-seed candidate confirmation

All 168 task records were freshly run on the unchanged confirmation seeds
and budgets: 8,192 stability trials and 1,024 dungeon episodes per phase.
No completed task records were reused. The checkpoint column is the saved
full twelve-seed #27 run; the current confirmation ran default and selective
candidate arms. Each dungeon total is out of 360.

| Metric | `integrated_default` | #27 checkpoint | Selective candidate (rejected) |
| --- | ---: | ---: | ---: |
| Sequential speed | 0.938477 | 0.938477 | 0.938477 |
| Sequential retention | 0.984863 | 0.984863 | 0.984863 |
| Dungeon acquisition | 0.804167 | 0.754167 | 0.726389 |
| Red after Red | 340/360 | 289/360 | 283/360 |
| Blue after Blue | 239/360 | 254/360 | 240/360 |
| Red after Blue | 10/360 | 64/360 | 14/360 |
| Doors adaptation | 0.717014 | 0.717014 | 0.717014 |
| Signaling adaptation | 0.999349 | 0.999349 | 0.999349 |
| Uncued foraging | 38.333333 | 38.333333 | 38.333333 |
| Cued foraging | 50.333333 | 50.333333 | 50.333333 |
| Mean normalised | 0.766508 | 0.797758 | 0.759563 |
| Geometric mean normalised | 0.608097 | 0.760783 | 0.626206 |
| Minimum normalised (dungeon retention) | 0.055556 | 0.355556 | 0.077778 |

All 84 default raw task dictionaries match the saved checkpoint run. All 72
candidate non-dungeon task dictionaries also match the checkpoint exactly,
so all six non-dungeon metrics pass the no-regression condition. Both
candidate summaries were recomputed from their raw task records before
applying the decision rule. No scoring threshold or evaluation criterion
was changed after seeing the results.

Candidate dungeon outcomes per seed (/30):

| Seed | Candidate RaR | Candidate BaB | Candidate RaB | #27 RaB |
| --- | ---: | ---: | ---: | ---: |
| 17 | 30 | 20 | 3 | 10 |
| 29 | 30 | 20 | 2 | 7 |
| 47 | 0 | 20 | 0 | 0 |
| 59 | 30 | 20 | 0 | 7 |
| 61 | 30 | 20 | 8 | 0 |
| 67 | 20 | 20 | 0 | 10 |
| 71 | 30 | 20 | 1 | 0 |
| 79 | 23 | 20 | 0 | 13 |
| 83 | 30 | 20 | 0 | 9 |
| 89 | 0 | 20 | 0 | 7 |
| 97 | 30 | 20 | 0 | 1 |
| 101 | 30 | 20 | 0 | 0 |

Recovery is nonzero on four seeds, versus eight under #27. Candidate Red
acquisition is zero for Seeds 47 and 89. The checkpoint dominates the candidate
on the eight tournament metrics: six are identical, and combined dungeon
acquisition and retention are both higher in the checkpoint.

### Candidate Seed 29/101 duty cycles

Counters include every learning choice. Combined rates use the actual number
of decisions in each phase.

| Seed | Phase | α-active / steps | α duty | Conflict-spike duty |
| --- | --- | ---: | ---: | ---: |
| 29 | Red | 7,145 / 24,101 | 29.6461% | 29.6502% |
| 29 | Blue | 8,344 / 19,634 | 42.4977% | 42.4977% |
| 29 | Combined | 15,489 / 43,735 | 35.4156% | 35.4179% |
| 101 | Red | 8,215 / 21,028 | 39.0670% | 39.0717% |
| 101 | Blue | 4,015 / 20,182 | 19.8940% | 19.8940% |
| 101 | Combined | 12,230 / 41,210 | 29.6773% | 29.6797% |

Each seed has one initial conflict spike without positive α while forward
reliability is still zero. Otherwise the training counts coincide. Diagnostic
traces confirm that positive α requires a conflict spike and that habit
uncertainty exactly follows the spike; there is no pause-only activation.

The frozen candidate panels reproduce the tournament records for both seeds:
RaR/BaB/RaB = 30/20/2 for Seed 29 and 30/20/0 for Seed 101. Lower trigger duty
does not guarantee useful timing. For example, Seed 29 on hallway Turn 6
predicts unlock Δs = 0.1670 versus west Δs = 0.2720, but current 0.9711 leaves
the monitor and α silent, and it chooses unlock. Seed 101 on Turn 6 similarly
has 0.1275 versus 0.3073, current 0.9941 and α = 0, again choosing unlock.
These are diagnostic failures, not evidence that the gate learned conflict.

The candidate changes both the current law and pause override together.
Separate causal contributions are not isolated by this experiment. The
fixed arithmetic, top-two readout and referee remain engineered circuitry;
the actual conflict spike and learned weights are neural state. No hidden
environmental state, task-specific solution, reward change or forced memory
operation was introduced. Familiar rule-switch panels assess retention,
not unseen-rule generalisation. The six other metrics show no detected loss
in their protocols, not new transfer.

### Automatic rollback and final verification

The decision script validated the completed raw results, then applied the
predeclared checks. Geometric mean and recovery failed; all six other metrics
passed. It automatically restored only the checkpoint versions of
`engine/src/brain/motor.rs` and `engine/tests/vte_lookahead.rs`, using prepared
copies reconstructed by reversing #28's changes, without any Git staging,
unstaging, reset or checkout operation.

The active code is again:

```rust
let coincidence_drive = if leader > 1e-6 {
    0.60 * (1.0 + (runner_up / leader).clamp(0.0, 1.0))
} else { 0.0 };
// Within arbitration:
let uncertainty = if paused || conflict_spiked { 1.0 } else { 0.0 };
```

`paused` reads `reward.stable_writes_paused`. The quadratic
`(1.0 - brake_inhibition).powi(2)` discount in `brain/lookahead.rs` is unchanged.
The rebuilt Python extension also uses the restored code. Final checks pass:
103 Rust tests, 273 Python tests and 19 recorded engine regression scenarios.
The candidate-specific test is removed as part of restoring the checkpoint's
test file; the checkpoint's ratio and pause-override tests are restored.

A fresh two-seed verification used the complete 1,024-episode-per-phase
diagnostic protocol. For both seeds, the entire result dictionary exactly
matches `results/referee_top2_trace.jsonl`: panels, training wins, duty counters,
contacts, predicted values and every recorded route turn. Summary:

| Restored seed | RaR | BaB | RaB | α duty | Conflict-spike duty |
| --- | ---: | ---: | ---: | ---: | ---: |
| 29 | 30/30 | 20/30 | 7/30 | 95.0343% | 94.3639% |
| 101 | 30/30 | 20/30 | 0/30 | 87.0880% | 85.7104% |

The full twelve-seed restored score of 64/360 refers to the saved #27
confirmation; rollback validation freshly reran these two seeds, not another
complete twelve-seed tournament. Source/test hashes match the prepared #27
copies, the lookahead hash is unchanged, and the original Git index hash is
unchanged. Existing unrelated staged work and the untracked source archive
were preserved. Candidate source/test copies and their hashes remain in the
local backup directory recorded in the decision artifact for audit.

No selective refinement is retained. The final implementation deliberately
returns to #27's higher-duty checkpoint under the user's performance rule.
No further gate or parameter tuning was attempted.

Artifacts:

- [Selective confirmation](results/referee_selective_confirm.jsonl).
- [Selective diagnostic traces and duty](results/referee_selective_trace.jsonl).
- [Decision, source hashes and restoration verification](results/referee_selective_decision.jsonl).
- [Fresh restored checkpoint diagnostics](results/referee_top2_restored_trace.jsonl).

The JSONL files remain available locally under the existing ignore rule.
Re-running the candidate requires reapplying its formula and spike-only
uncertainty first; the current working tree intentionally runs the restored
checkpoint. The candidate confirmation command was:

```sh
python -m experiments.generalization_tournament --stage confirm --presets integrated_default vte_referee --jobs 8 --output results/referee_selective_confirm.jsonl
```

Final verification commands after rebuilding the restored extension:

```sh
(cd engine && cargo test)
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m experiments.engine_regression
.venv/bin/python -m experiments.dungeon_systems_trace --config configs/vte_referee.toml --seeds 29 101 --episodes 1024 --jobs 2 > results/referee_top2_restored_trace.jsonl
```

Use fresh filenames for future candidate runs, since completed tournament
tasks in an existing output are reused by candidate, seed, task and budget.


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

## 31. Isolating theta depth from slow failure-brake decay

Two matched ablation presets were run from #30: `theta_sweep_decay90` keeps
depth six but restores decay 0.90 and disables positive-reward clearing;
`decay985_depth1` keeps decay 0.985 and positive-reward clearing but sets depth
one. Both use the same twelve seeds and full confirmation budgets. The saved
#27 and #30 confirmations, plus the default arm in #30's run, provide the other
three comparison columns. This changes only preset configuration; no Rust
source was changed for the ablation.

| Measure | Integrated default | #27 (depth 1, decay .90) | Depth 6, decay .90 | Depth 1, decay .985 | #30 (depth 6, decay .985) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Red after Red | 340/360 | 289/360 | 355/360 | 325/360 | 341/360 |
| Blue after Blue | 239/360 | 254/360 | 243/360 | 249/360 | 254/360 |
| Red after Blue | 10/360 | 64/360 | 51/360 | 125/360 | 162/360 |
| Sequential second-skill speed | 0.938477 | 0.938477 | 0.938477 | 0.807129 | 0.807129 |
| Sequential first-skill retention | 0.984863 | 0.984863 | 0.984863 | 0.907389 | 0.907389 |
| Doors adaptation | 0.717014 | 0.717014 | 0.717014 | 0.717014 | 0.717014 |
| Signaling adaptation | 0.999349 | 0.999349 | 0.999349 | 0.983073 | 0.983073 |
| Foraging net | 38.3333 | 38.3333 | 38.3333 | 28.3333 | 28.3333 |
| Cued foraging net | 50.3333 | 50.3333 | 50.3333 | 17.5000 | 17.5000 |
| Mean normalised | 0.766508 | 0.797758 | 0.798278 | 0.765087 | 0.794427 |
| Geometric mean normalised | 0.608097 | 0.760783 | 0.748466 | 0.755032 | 0.783415 |
| Minimum normalised | 0.055556 | 0.355556 | 0.283333 | 0.575733 | 0.575733 |

The depth-six/decay-0.90 arm exactly matches the default on all six
non-dungeon metrics. Its Red-after-Blue score is 51/360, however, below #27's
64/360 promotion threshold. It therefore fails the predeclared promotion rule;
`configs/vte_referee.toml` remains at the #30 depth-six/decay-0.985 setting.
The depth-one/decay-0.985 arm reaches 125/360, isolating a large recovery
gain from the slower-brake configuration, while also reproducing #30's
non-dungeon losses. This supports the diagnosis that the slower brake setting
is associated with those losses; the two-arm design does not isolate the
separate contribution of positive-reward clearing from decay.

Per-seed Red-after-Blue scores, each out of 30:

| Seed | Default | #27 | Depth 6, decay .90 | Depth 1, decay .985 | #30 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 17 | 1 | 10 | 3 | 23 | 21 |
| 29 | 0 | 7 | 4 | 21 | 13 |
| 47 | 9 | 0 | 0 | 13 | 21 |
| 59 | 0 | 7 | 3 | 7 | 17 |
| 61 | 0 | 0 | 9 | 2 | 13 |
| 67 | 0 | 10 | 2 | 11 | 24 |
| 71 | 0 | 0 | 9 | 1 | 10 |
| 79 | 0 | 13 | 8 | 10 | 6 |
| 83 | 0 | 9 | 3 | 1 | 14 |
| 89 | 0 | 7 | 5 | 2 | 9 |
| 97 | 0 | 1 | 2 | 13 | 11 |
| 101 | 0 | 0 | 3 | 21 | 3 |
| **Total** | **10** | **64** | **51** | **125** | **162** |

The isolated decay-0.90 hallway probes do not demonstrate a route improvement.
Seed 29 and Seed 101 both spend all 32 turns in the hallway and fail to reach
the treasure. Seed 29 takes the torch on turns 1, 9, 16, 20, 26 and 31, and
tries unlock on the other turns. Seed 101 alternates take/unlock early, then
mostly repeats unlock. Neither probe chooses west. On Seed 29 Turn 2, the
sweep values are west 0.1519 at depth 6, unlock 0.1734 at depth 4 (stall), and
take 0.1331 at depth 1; α is 0.507 and unlock wins. On Seed 101 Turn 2, west
is 0.0854/depth 6, unlock 0.0862/depth 6, take 0.0622/depth 1; α is zero and
unlock wins. By Turn 12, Seed 101 unlock stops at depth four for stall while
west continues to depth six; the policy still does not switch to west.

Combined training α duty for the two diagnostics is 89.29% on Seed 29
(44,705/50,065 active steps) and 83.55% on Seed 101
(37,225/44,555). The
full counters and turn-level sweeps are retained in the diagnostic artifact.
Unlike #30's probes, which reached treasure on Seed 29, both decay-0.90 probes
fail. A high α duty alone therefore does not ensure the referee selects the
higher-value route.

The tournament completed all 168 tasks. Default raw tasks match the saved
confirmation. The depth-six/decay-0.90 arm's six non-dungeon task results match
the default bit-for-bit. No broad test suite was rerun because this isolation
changes only config values; benchmark records and route traces were checked.

Artifacts:

- [Two-arm confirmation](results/theta_vs_decay_confirm.jsonl).
- [Depth-six, decay-0.90 hallway diagnostics](results/theta_decay90_trace.jsonl).

The named ablation configs remain available under `configs/`. The selected
referee preset is not changed because the depth-six/decay-0.90 arm missed the
64/360 recovery requirement.

## 32. Stall-modulated failure-brake decay

Tested an opt-in `failed_action_transition_decay` on the #30 referee. The
candidate retained 0.985 decay between decisions and applied an additional
`0.90 / 0.985` factor when a new sensory observation had overlap below 0.70.
Same-scene observations kept the 0.985 rate. `None` left the old path
unchanged. A focused test checked repeated same-scene observations against
changed-scene decay. Rust and Python suites passed before benchmarking.

The full 12-seed confirmation completed 168 tasks. Default results match the
prior full confirmation. Adaptive-decay dungeon totals were 285/360 Red after
Red, 253/360 Blue after Blue, and 104/360 Red after Blue, versus #30's
341/360, 254/360 and 162/360.

| Metric | Integrated default | #30 | Adaptive decay candidate |
| --- | ---: | ---: | ---: |
| Red after Red | 340/360 | 341/360 | 285/360 |
| Blue after Blue | 239/360 | 254/360 | 253/360 |
| Red after Blue | 10/360 | 162/360 | 104/360 |
| Sequential second-skill speed | 0.938477 | 0.807129 | 0.849935 |
| Sequential first-skill retention | 0.984863 | 0.907389 | 0.948079 |
| Doors adaptation | 0.717014 | 0.717014 | 0.717014 |
| Signaling adaptation | 0.999349 | 0.983073 | 0.986328 |
| Foraging net | 38.3333 | 28.3333 | 20.0000 |
| Cued foraging net | 50.3333 | 17.5000 | 31.1667 |
| Mean normalised | 0.766508 | 0.794427 | 0.768844 |
| Geometric mean normalised | 0.608097 | 0.783415 | 0.756165 |
| Minimum normalised | 0.055556 | 0.575733 | 0.575733 |

Sequential retention and cued foraging recover partway toward default compared
to #30. They do not reach the default scores, uncued foraging falls further,
and geometric mean falls below the 0.7834 requirement. The candidate therefore
fails the keep rule and is rolled back to #30. Its temporary config field,
reward helper and test were removed; `configs/vte_referee.toml` again uses
`failed_action_decay = 0.985` with `failed_action_clear_on_reward = true` and
no transition-specific decay.

Red-after-Blue by seed, each out of 30:

| Seed | Default | #30 | Adaptive candidate |
|---|---:|---:|---:|
| 17 | 1 | 21 | 10 |
| 29 | 0 | 13 | 23 |
| 47 | 9 | 21 | 10 |
| 59 | 0 | 17 | 6 |
| 61 | 0 | 13 | 10 |
| 67 | 0 | 24 | 12 |
| 71 | 0 | 10 | 5 |
| 79 | 0 | 6 | 11 |
| 83 | 0 | 14 | 5 |
| 89 | 0 | 9 | 2 |
| 97 | 0 | 11 | 0 |
| 101 | 0 | 3 | 10 |
| **Total** | **10** | **162** | **104** |

The source rollback and preset restoration were followed by a fresh release
extension build, **111 passing Rust tests** and **274 passing Python tests**.
The candidate run itself passed **112 Rust tests** (including its new test)
and 274 Python tests. The saved candidate tournament remains for audit.
No hallway trace was requested for this experiment.

Artifacts:

- [Adaptive-decay confirmation](results/referee_adaptive_decay_confirm.jsonl).

## 33. Endogenous cue-triggered pattern-completion replay

Added opt-in cue-triggered replay on top of #30. The option defaults off and
requires associative mode plus the replay system. When enabled, the brain checks
at learning bootstraps and outcomes for a recent familiar sensory cue plus a
conflict, paused stable writes or salient prediction error. A qualifying event
runs four sensory-clamped internal ticks with motor suppression, applies only
small bounded changes to already consolidated stable contacts, and records
burst/contact counters. A 16-tick refractory interval limits repeated bursts.
Ordinary quiet-time replay remains available independently.

The focused tests verify that a familiar cue with a conflict can trigger one
four-tick burst, frozen and novel cues remain silent, routine low-error cues
remain silent, feedback and TD counters receive no replay-generated updates,
motors do not spike during the burst, and the disabled option preserves matched
control trajectories. Config validation and Python round-trip tests cover the
new settings. The cue preset copies #30 and enables replay with the requested
four ticks, 16-tick cooldown and 0.002 stabilization.

### Twelve-seed confirmation

The full 252-task, three-arm run completed at full confirm budgets. The cue arm
matches #30 on every reported score, and the diagnostics below show zero
triggered bursts. Thus the current familiarity gate prevents this experiment
from testing the intended replay effect in these protocols.

| Measure | Integrated default | #30 `vte_referee` | `cue_replay` |
| --- | ---: | ---: | ---: |
| Red after Red | 340/360 | 341/360 | 341/360 |
| Blue after Blue | 239/360 | 254/360 | 254/360 |
| Red after Blue | 10/360 | 162/360 | 162/360 |
| Sequential second-skill speed | 0.938477 | 0.807129 | 0.807129 |
| Sequential first-skill retention | 0.984863 | 0.907389 | 0.907389 |
| Doors adaptation | 0.717014 | 0.717014 | 0.717014 |
| Signaling adaptation | 0.999349 | 0.983073 | 0.983073 |
| Foraging net | 38.3333 | 28.3333 | 28.3333 |
| Cued foraging net | 50.3333 | 17.5000 | 17.5000 |
| Mean normalised | 0.766508 | 0.794427 | 0.794427 |
| Geometric mean normalised | 0.608097 | 0.783415 | 0.783415 |
| Minimum normalised | 0.055556 | 0.575733 | 0.575733 |

### Trigger telemetry

Across the two sequential-skill orders and 12 seeds, cue replay recorded 350,768
trigger checks and 55,506 conflict/surprise signal checks, but zero familiar
cue checks, bursts or stabilized contacts. In the 1,024-episode dungeon traces,
Seeds 29 and 101 likewise recorded no familiar checks or bursts:

| Seed | Phase | Trigger checks | Signal checks | Familiar checks | Bursts |
|---|---|---:|---:|---:|---:|
| 29 | Red | 31,583 | 7,721 | 0 | 0 |
| 29 | Blue | 19,382 | 3,840 | 0 | 0 |
| 101 | Red | 28,389 | 8,456 | 0 | 0 |
| 101 | Blue | 19,412 | 4,269 | 0 | 0 |

The issue is the familiarity criterion, not lack of conflict: thousands of
checks have a conflict/surprise signal, while none of the last-decision active
source sets reaches the 0.15 mean stable motor-contact threshold. Since the
burst never ran during either scored training protocol, unchanged scores are
not evidence that pattern completion or replay stabilization helped. The
focused unit test reaches the intended trigger after explicitly establishing
stable contacts; the full protocols do not meet that same condition.

| Seed | #30 | `cue_replay` |
|---|---:|---:|
| 17 | 21 | 21 |
| 29 | 13 | 13 |
| 47 | 21 | 21 |
| 59 | 17 | 17 |
| 61 | 13 | 13 |
| 67 | 24 | 24 |
| 71 | 10 | 10 |
| 79 | 6 | 6 |
| 83 | 14 | 14 |
| 89 | 9 | 9 |
| 97 | 11 | 11 |
| 101 | 3 | 3 |
| **Total** | **162** | **162** |

Validation: **114 Rust tests and 275 Python tests pass**, and `git diff --check`
passes. The trigger and burst code is opt-in and remains available for follow-up,
but this run does not demonstrate endogenous replay in sequential or dungeon
training. The next experiment should inspect why the active cue readout set has
no sufficiently strong stable contacts, then retest with a measure tied to
consolidated sensory pathways without lowering the threshold merely to force
bursts.

Artifacts:

- [Full three-arm confirmation](results/cue_replay_confirm_latest.jsonl).
- [Seed 29/101 phase and route diagnostics](results/cue_replay_trace.jsonl).
- [Sequential-skill trigger telemetry](results/cue_replay_sequence_telemetry.jsonl).

## 34. Cue replay familiarity from the maximum stable motor contact

Follow-up to #33: replace mean stable contact strength with the strongest
stable motor contact (`max_stable >= 0.15`) as the familiar-cue gate. The
focused case where one established contact clears threshold and the others do
not passed, as did 114 Rust tests and 275 Python tests before the tournament.

The full 252-task confirmation shows that the maximum gate is too permissive.
Replay activated frequently, but the candidate regressed against both #30 and
the integrated default across the suite:

| Measure | Integrated default | #30 `vte_referee` | Max-contact `cue_replay` |
| --- | ---: | ---: | ---: |
| Red after Red | 340/360 | 341/360 | 165/360 |
| Blue after Blue | 239/360 | 254/360 | 240/360 |
| Red after Blue | 10/360 | 162/360 | 47/360 |
| Sequential second-skill speed | 0.938477 | 0.807129 | 0.715658 |
| Sequential first-skill retention | 0.984863 | 0.907389 | 0.855306 |
| Doors adaptation | 0.717014 | 0.717014 | 0.572917 |
| Signaling adaptation | 0.999349 | 0.983073 | 0.955078 |
| Foraging net | 38.3333 | 28.3333 | 25.0000 |
| Cued foraging net | 50.3333 | 17.5000 | 22.1667 |
| Mean normalised | 0.766508 | 0.794427 | 0.614814 |
| Geometric mean normalised | 0.608097 | 0.783415 | 0.565105 |
| Minimum normalised | 0.055556 | 0.575733 | 0.261111 |

Red-after-Blue recovery by seed was 0, 0, 15, 9, 1, 0, 0, 10, 6, 0, 6, 0
for seeds 17, 29, 47, 59, 61, 67, 71, 79, 83, 89, 97 and 101 respectively,
totalling 47/360. In the separate Seed 29/101 traces the gate ran 2,521 and
2,424 replay bursts respectively. Arbiter α was active on 84.96% of Seed 29
training steps and 79.73% of Seed 101 steps. The cue-replay candidate therefore
made the prior over-triggering problem reappear and also reduced recovery.

**Decision: rejected and restored #33's mean-contact gate.** The max-contact
change and its focused test were removed; `credit.rs` is back to the tested
mean criterion. The max-contact full-run output and trace remain as audit
artifacts. After restoration, Rust tests passed again and the release Python
extension was rebuilt from the restored source.

Artifacts:

- [Max-contact three-arm confirmation](results/cue_replay_maxstable_confirm.jsonl).
- [Seed 29/101 max-contact trace](results/cue_replay_maxstable_trace.jsonl).

## 35. Held-out workshop switchyard transfer

Evaluated the frozen `baseline`, `biological_64`, `integrated_default` and
`vte_referee` presets without tuning, alongside a uniform random-action
control. The deterministic Python environment uses six actions, a 40-move
limit, a central-hall start and the five named connected locations
(`storeroom`, `central_hall`, `forge`, `alembic`, `guild_counter`). This follows
all listed locations in the task specification, which calls the layout
four-room while naming five nodes. Each observation contains room, inventory,
station readiness and three seeded ambient tokens. The hidden contract is not
an observation token; the storeroom's selected raw material becomes visible in
`holding` after `interact`.

Each seed received 1,536 ingot-contract episodes, then 1,536 elixir-contract
episodes after an unannounced switch, then 384 ingot episodes after returning
to A. Frozen probes used independent copies and 30 episodes for each of
`A_after_A`, `B_after_B`, `A_after_B` and `A_return`, totaling 360 probes per
measure. Named preset loading pins each TOML preset's omitted VTE settings to
its historical neutral values; only `vte_referee` enables its configured VTE
stack. No TOML or engine source files were changed for the experiment.

### Twelve-seed results

| Preset | Train A | Train B | Train A return | A after A | B after B | A after B | A return |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 450/18,432 | 381/18,432 | 118/4,608 | 10/360 | 8/360 | 7/360 | 6/360 |
| `baseline` | 2/18,432 | 0/18,432 | 0/4,608 | 0/360 | 0/360 | 0/360 | 0/360 |
| `biological_64` | 2/18,432 | 0/18,432 | 0/4,608 | 0/360 | 0/360 | 0/360 | 0/360 |
| `integrated_default` | 1/18,432 | 0/18,432 | 0/4,608 | 0/360 | 0/360 | 0/360 | 0/360 |
| `vte_referee` | 18/18,432 | 6/18,432 | 1/4,608 | 0/360 | 0/360 | 0/360 | 0/360 |

Random frozen wins averaged 32.2, 27.4, 32.0 and 33.8 moves for the four probe
measures, respectively. No frozen preset probe won, so winning-probe mean
steps are undefined for all four neural conditions. Training success was
extremely sparse for each preset. `vte_referee` accumulated the most Phase A
training wins (18) and six in B, but this did not transfer to any frozen probe;
return training added one win and likewise yielded no frozen A return success.
This is evidence that the presets do not yet generalize to the held-out
multi-step workshop task under this schedule, not evidence that the VTE referee
improves transfer. Random action wins exceed the nominal 0/360 expectation
because repeated 40-move attempts can stumble into the required action path.

The environment supplies the raw ingredient associated with the active hidden
contract when `interact` is used in the storeroom. Its identity is observable
immediately afterward through `holding`; therefore, the contract shift is
unannounced but becomes inferable from this environmental outcome. The task
tests route and crafting transfer after that observation, not transfer in the
absence of any post-switch cue. Further work should increase acquisition
without leaking the contract before the learner has an opportunity to act.

Validation: the five fast environment tests pass, including both exact
eight-move solutions, terminal reward rules, timeout and seeded observations.
The full Python suite passes 281 tests; Rust tests pass 114 tests.

Artifact: [12-seed workshop transfer results](results/workshop_transfer.jsonl).

## 36. Endogenous controllable-subgoal dopamine

**Question.** Can an endogenous dopamine-like pulse let the brain self-reward
intermediate milestones in the held-out workshop (#35), without environment
reward shaping? The pulse fires on unexpected but controllable sensory changes
(Redgrave & Gurney, 2006). All presets scored 0/360 there under sparse
terminal reward.

### Mechanism (opt-in `subgoal_dopamine_gain`, default 0.0)

**Trigger.** When an observation follows the brain's own motor choice, with
learning enabled, the brain considers each sensory relay that is active now
but was not active on the previous observation (bias channel excluded).

**Gates.**
- *Controllability:* the relay's per-feature predictability precision from
  the existing conjunctive forward model must be at least 0.70. It counts as
  0 until the relay has been an actual forward-model target in at least two
  transitions.
- *Rarity:* `1 / (1 + exposures / 8)`, using the existing per-relay exposure
  counts.

**Pulse.** `min(gain × max(precision × rarity), 0.50)`. It is added to the
next TD error as actor-only intrinsic reward. The critic target, and
therefore `V(s)`, is unchanged.

**Housekeeping.** The pending pulse is cleared by episode start, activity
reset, context ablation and pending-credit cancellation. The forward model now
counts actual target observations. Telemetry: `subgoal_pulses_fired` and
`subgoal_reward_total` in `counters()`; the pending pulse in `brain_state()`.

**Requirements.** Reward and prediction systems, `reward_td`, and
`vte_lookahead`; the forward model only exists with lookahead.

**What is neural and what is engineered.** Precision, exposures and the
receptor comparison are local quantities the brain already maintains. The
gates, thresholds, rarity constant and cap are hand-set constants, not
learned. No task knowledge, hidden state or milestone identity is supplied.

**Preset.** `configs/subgoal_referee.toml` is `vte_referee` plus
`reward_td = true` plus gain 0.35. `vte_referee` leaves TD off, and the pulse
needs TD. The matched control `subgoal_referee_off` is the same preset with
gain 0.0, i.e. TD only. This separates the pulse from the confound of
enabling TD.

**Tests.** `engine/tests/subgoal_dopamine.rs` covers:
- A controllable A→M milestone builds precision ≥ 0.70 and fires pulses.
- A twin comparison shows the TD error differs by exactly the pulse, the
  A→chosen-action actor contact gains, and the critic value of A is
  identical.
- A p = 0.5 flicker token stays below 0.70 precision and fires 0 pulses.
- Golden trajectory hashes, captured before the change, are bit-identical for
  `integrated_default`, `vte_referee`, `vte_referee + reward_td` and
  `subgoal_referee` at zero gain.
- Configuration validation.

Rust: all tests pass. Python: 281 tests pass.

### Twelve-seed workshop switchyard (seeds 17–101, 30 frozen probes per seed and measure)

| Preset | Train A | Train B | Train A return | A after A | B after B | A after B | A return |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 450/18,432 | 381/18,432 | 118/4,608 | 10/360 | 8/360 | 7/360 | 6/360 |
| `integrated_default` | 1/18,432 | 0/18,432 | 0/4,608 | 0/360 | 0/360 | 0/360 | 0/360 |
| `vte_referee` | 18/18,432 | 6/18,432 | 1/4,608 | 0/360 | 0/360 | 0/360 | 0/360 |
| `subgoal_referee` | 10,259/18,432 | 6,833/18,432 | 3,741/4,608 | 352/360 | 194/360 | 202/360 | 319/360 |
| `subgoal_referee_off` (TD only) | 10,949/18,432 | 10,055/18,432 | 3,612/4,608 | **360/360** | **278/360** | 169/360 | 314/360 |

**Episode milestones in training.** These are read-only environment
instrumentation, counted as episodes reaching each stage (gathered, crafted,
delivered). They were never given to the learner.

| Preset | A | B | A return |
| --- | --- | --- | --- |
| `vte_referee` | 6,649 / 395 / 18 | 6,668 / 167 / 6 | 1,599 / 43 / 1 |
| `subgoal_referee` | 16,169 / 12,428 / 10,259 | 16,688 / 7,964 / 6,833 | 4,483 / 4,174 / 3,741 |
| `subgoal_referee_off` | 16,496 / 13,132 / 10,949 | 16,684 / 11,541 / 10,055 | 4,534 / 4,123 / 3,612 |

**Seed 17 trace** (gathered / crafted / delivered by phase):
- `vte_referee`: 1,423/43/3, then 1,523/14/0, then 377/3/0.
- `subgoal_referee`: 1,360/1,080/885, then 1,432/765/690, then 379/350/309.
  Probes 30/27/18/30.
- `subgoal_referee_off`: 1,419/1,176/964, then 1,482/1,208/1,078, then
  374/340/299. Probes 30/30/2/29.

Mean winning probe length was about 11–13 moves in A and 11–13 in B, against
an 8-move optimum and about 32 for random.

**Pulse telemetry.** Across the 12 seeds `subgoal_referee` fired 274,176
pulses in A, 334,074 in B and 71,652 in A return. The total intrinsic reward
was only about 30 per seed in A (about 0.02 per episode), 5–8 in B and about
1 in A return.

A seed 17 diagnostic matched pulses to the tokens that newly appeared:
- Room, station and holding tokens (room entries, `station:ready`,
  `holding:ore`) triggered them.
- No pulse coincided with only ambient clutter appearing.
- Rarity habituates fast. The mean pulse fell from about 0.005 in the first
  256 episodes to about 0.0005 by 1,000 episodes.
- Most pulses reward ordinary hallway re-entries; the bottleneck tokens are
  not singled out.

### Twelve-seed generalization tournament (confirm stage)

| Candidate | Seq speed | Seq retention | Dungeon RaR / BaB | Red after Blue | Doors | Signaling | Foraging | Cued | geo_mean_norm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vte_referee` | 0.807 | 0.907 | 0.826 | 0.450 | 0.717 | 0.983 | 28.3 | 17.5 | 0.78341 |
| `subgoal_referee` | 0.840 | 0.907 | 0.779 | 0.375 | 0.809 | 0.767 | 33.3 | 29.8 | 0.76635 |
| `subgoal_referee_off` | 0.840 | 0.907 | 0.826 | 0.450 | 0.809 | 0.767 | 33.3 | 29.8 | **0.78980** |

`vte_referee` reproduces #30's 0.7834 exactly.

### Interpretation

The workshop breakthrough comes from enabling TD bootstrapping, not from
subgoal dopamine. With terminal-only reward, the TD critic propagates value
back through the 8-step chain. The matched TD-only control reaches 360/360
after A, versus 0/360 for `vte_referee`.

Adding the pulse made matters worse:
- **Workshop phase B:** 194 vs 278 of 360. Five of 12 seeds collapsed in B,
  against 2 of 12 for the control.
- **Tournament dungeon:** Red after Blue fell from 0.450 to 0.375.
- **Overall:** the tournament geometric mean fell from 0.790 to 0.766, below
  #30's 0.7834.

The only better results were A after B (202 vs 169) and A return
(319 vs 314), both within seed variance. The tournament's other tasks are
identical between the two arms. The dungeon task already enables TD for every
candidate, and the other tasks gain TD through the preset, so all of the
TD-only control's improvement over `vte_referee` comes from TD alone. This is
a confound in the requested comparison.

A likely reason for the failure: the gate rewards any predictable, rare-ish
newly appeared relay, so its main effect is to reinforce early, frequently
taken room transitions. That adds actor inertia to the phase-A routes and so
slows reversal after the contract switch. Milestones such as
`holding:ingot` are rare only while they are also unpredictable. By the time
precision reaches 0.70, their exposure count has usually grown, so they
receive small pulses. Precision and rarity are anti-correlated for exactly
the states this mechanism was meant to find.

**Status.** Opt-in and not promoted. `subgoal_dopamine_gain = 0` remains
bit-identical to the previous engine. A separate, untested question is
whether `reward_td = true` should become part of `vte_referee`. The TD-only
control improves the tournament (+0.0064) and solves the workshop.

**Artifacts:**
- [workshop results](results/workshop_subgoal.jsonl)
- [tournament confirmation](results/subgoal_tournament_confirm.jsonl)

## 37. Promoting TD bootstrapping into the referee preset

**Question.** In #36, the TD-only control (`subgoal_referee` with gain 0)
solved the workshop and raised the tournament score. This experiment asks
whether that result replicates on fresh seeds, and how much of it depends on
covert VTE lookahead rather than TD plus the brake. No Rust source changed.

**New presets.** Both keep `subgoal_dopamine_gain = 0`:
- `configs/vte_referee_td.toml`: `vte_referee` (#30) plus `reward_td = true`
  and `td_discount = 1.0`.
- `configs/td_brake_no_vte.toml`: the same, but with `vte_lookahead = false`
  and `vte_habit_attenuation = 0.0`. This is the lookahead ablation. It keeps
  TD, the failure brake (decay 0.985, cleared on reward) and jitter.

**Cohorts.**
- Original: seeds 17–101 (12 seeds).
- Fresh, never used for tuning: seeds 201–212 (12 seeds).

`integrated_default` and `vte_referee` were added to the original-cohort runs
so the pooled tables are complete. The pooled values use the tournament's own
`summarise` on all 24 seeds' metrics (metric means over 24 seeds, then
normalized geometric mean).

### Generalization tournament (confirm budget)

| Candidate | Cohort | Seq speed | Seq retention | Dungeon RaR/BaB | Red after Blue | Doors | Signaling | Foraging | Cued | geo_mean_norm |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `integrated_default` (pre-#37) | original | 0.938 | 0.985 | 0.804 | 0.028 | 0.717 | 0.999 | 38.3 | 50.3 | 0.6081 |
| | fresh | 0.931 | 0.979 | 0.812 | 0.022 | 0.405 | 0.976 | 20.3 | 34.9 | 0.4657 |
| | **pooled 24** | 0.935 | 0.982 | 0.808 | 0.025 | 0.561 | 0.988 | 29.3 | 42.6 | **0.5543** |
| `vte_referee` (TD off) | original | 0.807 | 0.907 | 0.826 | 0.450 | 0.717 | 0.983 | 28.3 | 17.5 | 0.7834 |
| | fresh | 0.778 | 0.910 | 0.793 | 0.369 | 0.405 | 0.965 | 26.9 | 20.8 | 0.6081 |
| | **pooled 24** | 0.792 | 0.909 | 0.810 | 0.410 | 0.561 | 0.974 | 27.6 | 19.2 | **0.7188** |
| `td_brake_no_vte` | original | 0.840 | 0.907 | 0.801 | 0.208 | 0.809 | 0.767 | 33.3 | 29.8 | 0.7146 |
| | fresh | 0.832 | 0.906 | 0.811 | 0.156 | 0.885 | 0.796 | 43.7 | 25.4 | 0.7080 |
| | **pooled 24** | 0.836 | 0.907 | 0.806 | 0.182 | 0.847 | 0.782 | 38.5 | 27.6 | **0.7126** |
| `vte_referee_td` | original | 0.840 | 0.907 | 0.826 | 0.450 | 0.809 | 0.767 | 33.3 | 29.8 | 0.7898 |
| | fresh | 0.832 | 0.906 | 0.793 | 0.369 | 0.885 | 0.796 | 43.7 | 25.4 | 0.7867 |
| | **pooled 24** | 0.836 | 0.907 | 0.810 | 0.410 | 0.847 | 0.782 | 38.5 | 27.6 | **0.7891** |

### Workshop switchyard (frozen probe wins out of 720; 12 seeds per cohort)

| Preset | A after A | B after B | A after B | A return | Training wins A / B / A return (of 36,864 / 36,864 / 9,216) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random | 22 | 18 | 17 | 18 | 845 / 791 / 217 |
| `integrated_default` (pre-#37) | 0 | 0 | 0 | 0 | 3 / 0 / 0 |
| `vte_referee` (TD off) | 0 | 0 | 0 | 0 | 19 / 7 / 1 |
| `td_brake_no_vte` | 720 | 508 | 302 | 595 | 23,141 / 18,577 / 6,548 |
| `vte_referee_td` | **720** | **548** | **348** | 592 | 22,332 / 18,589 / 6,895 |

By cohort (each out of 360):

| Preset | Original | Fresh |
| --- | --- | --- |
| `td_brake_no_vte` | 360 / 269 / 131 / 316 | 360 / 239 / 171 / 279 |
| `vte_referee_td` | 360 / 278 / 169 / 314 | 360 / 270 / 179 / 278 |

Phase B collapsed (B after B = 0) on 5 of 24 seeds for `vte_referee_td` and
7 of 24 for `td_brake_no_vte`.

### Interpretation

**TD is the main effect.**
- **Workshop:** frozen A after A goes from 0 to 720/720 with either TD arm,
  and 22/720 for random.
- **Tournament:** TD lifts doors adaptation (0.561 → 0.847), both foraging
  tasks and sequence speed. It lowers signaling revision (0.974 → 0.782).
- **Dungeon:** the tournament's dungeon task already enables TD for every
  candidate, so dungeon scores do not depend on the preset's `reward_td`.

**Lookahead.** The covert VTE lookahead is inert in every non-dungeon
tournament task: `td_brake_no_vte` and `vte_referee_td` are identical there.
Its whole tournament contribution is dungeon retention (Red after Blue
0.182 → 0.410), which is why the ablation's geometric mean drops to 0.713.
In the workshop, lookahead adds modestly to phase-B and A-after-B transfer
(+40 and +46 of 720) and makes phase-B collapse less frequent, with equal
acquisition.

**Replication.** `vte_referee_td` was nearly unchanged on the fresh cohort
(0.7867 vs 0.7898). By contrast, `vte_referee` without TD fell to 0.608
because its doors score collapsed on these seeds. The #30 original-cohort
0.7834 therefore overstated `vte_referee`'s out-of-sample reliability.

**What is neural.** TD bootstrapping is the brain's own critic: its
reward-prediction error drives the actor. No environment shaping or task
knowledge is added. The VTE sweep remains engineered orchestration over
learned synapses, as documented in #30.

### Promotion

**Rule met.** Pooled `vte_referee_td` scores 0.7891, above `vte_referee` at
0.7188 and `td_brake_no_vte` at 0.7126, and also wins each cohort separately.
Workshop A after A is 720/720, at least 330/360 per cohort.

**Changes made.**
- `reward_td = true` and `td_discount = 1.0` were added to
  `configs/vte_referee.toml` and `configs/integrated_default.toml`.
- `configs/integrated_previous.toml` is untouched.
- The implicit Python constructor fallback (`resolve_options`) still leaves
  `reward_td = False`. Changing it would silently alter every historical
  runner and regression fixture. The constructor default therefore equals
  `vte_referee` with `reward_td = false`, which a test now pins.
- The preset tests (`config_presets.rs`, `test_rust_engine.py`) were updated.
- The #36 golden-hash test pins `reward_td = false` to reproduce the
  pre-promotion presets. It also confirms that the promoted `vte_referee`
  equals the previously captured `vte_referee + reward_td` trajectory.

**Untested combination.** `integrated_default` plus TD was not an arm of the
promotion rule, so it was checked after promotion on all 24 seeds:
- **Tournament:** geometric mean 0.6220, up from 0.5543. Its dungeon
  retention stays at 0.025, its worst metric, because the dungeon harness
  already used TD.
- **Workshop:** A after A 697, B after B 303, A after B 15, A return 362
  (of 720), up from 0/720 on every measure.

It improves on its predecessor but remains far below `vte_referee` on
retention and transfer.

**Validation.** `cargo test` passes 118 tests and the Python suite passes 281.

**Limitations.**
- Phase B still collapses on about 20–30% of seeds.
- A after B (forward transfer back to the old contract after B training)
  stays below half.
- Signaling revision regresses under TD. That was not investigated here.

**Artifacts:**
- [original tournament](results/exp37_orig_tournament.jsonl)
- [fresh tournament](results/exp37_fresh_tournament.jsonl)
- [pooled summaries](results/exp37_pooled_tournament.jsonl)
- [original workshop](results/exp37_orig_workshop.jsonl)
- [fresh workshop](results/exp37_fresh_workshop.jsonl)
- [post-promotion integrated_default tournament](results/exp37_promoted_integrated_tournament.jsonl)
- [post-promotion integrated_default workshop](results/exp37_promoted_integrated_workshop.jsonl)

## 38. Workshop transfer order and temporal-anchor ablation

**Question.** Does workshop transfer depend on training order, and does
temporal context gating suppress access to a previously learned route?

**Protocol.** Four diagnostic seeds (17, 71, 101, 203) received 1,536
episodes in each single-contract control and in both mixed orders, ingot→elixir
and elixir→ingot. After each block, frozen 30-episode probes measured the
trained and alternate contract. The alternate-contract probe was repeated on
an identical frozen copy after removing all temporal anchors. Probe noise and
environment seeds were matched between intact and ablated copies. The
intervention changes only the readout context anchors on a frozen research
copy. Training and ordinary environment interaction remain unchanged.

**Results.** Every single-contract control scored 30/30 on its trained
contract and 0/30 on the untrained one. The two mixed orders produced highly
seed-dependent retention:

| Training order | Final trained-contract probes | Alternate-contract probes after final block | After anchor ablation |
| --- | ---: | ---: | ---: |
| Ingot→elixir | 90/120 elixir | 39/120 ingot | 34/120 ingot |
| Elixir→ingot | 60/120 ingot | 44/120 elixir | 60/120 elixir |

Anchor removal helped seed 101's elixir probe after elixir→ingot, improving
14/30 to 30/30. It did not improve seed 17 or 71 in that order. After
ingot→elixir, it reduced seed 17's ingot probe from 8/30 to 4/30, changed
neither seed 71 nor 101, and reduced seed 203 from 1/30 to 0/30. In seed 203,
elixir acquisition itself failed after ingot→elixir, with 0/30 elixir wins.

**Interpretation.** Training order matters, and temporal anchors can affect
some frozen choices. Their removal does not reliably restore the other route.
The result does not support context differentiation as the sole bottleneck.
The single-contract controls also show the ceiling is reachable when there is
no competing training history. The next diagnosis should measure acquisition
and the relevant motor contacts through each mixed block, then test a general
plasticity mechanism only if it explains the seed-level changes.

**Mechanisms and limitations.** The brain learned through its neural
mechanisms during ordinary environment interaction. The evaluator supplied
only observations, actions and scalar outcomes. Anchor removal is a deliberate
frozen-copy research intervention, not a capability available to training.
This four-seed diagnostic is exploratory and has no matched random-seed
population estimate. It supports follow-up testing and does not establish a
mechanism for the variability.

**Artifacts:**
- [order diagnostic results](results/workshop_order_diagnostic.jsonl)
- [diagnostic runner](experiments/workshop_order_diagnostic.py)

## 39. Within-phase workshop learning dynamics

**Question.** Does variable transfer start with failing to gather the material,
failing to choose the contract-specific route, or failing to craft after
reaching the route?

**Protocol.** The four #38 diagnostic seeds were trained again in both orders.
Each phase was divided into 128-episode windows. The trace records episode
wins, pickup, crafting, delivery and the first action in the central hall
while carrying the contract material. The environment and brain used the
ordinary interface. The counters only observe environment events and choices.

**Findings.** The contract switch initially disrupts the route in every seed.
Learning usually recovers over several hundred episodes, while some seeds
remain stuck for the full phase:

- Seed 203, ingot→elixir, gathered herb in 1230/1536 episodes but crafted it
  in only 10. Across the phase it chose north 503 times and west 407 times at
  the first material junction, while choosing the required south route only
  22 times. It never solved B.
- Seed 71, ingot→elixir, gathered herb in 1462/1536 episodes and crafted it
  in 705. Its B wins rose from 0–1 per 128-episode window during the early
  route conflict to 45–88 per window after it began choosing south
  consistently.
- Seed 17, elixir→ingot, initially gathered ore in 126/128 episodes. As it
  repeatedly chose south or west instead of north, gathering fell to 44/128,
  then 2/128, and stayed near zero. It scored 6 wins in the entire A phase.
- Seed 203, elixir→ingot, learned the switch after a delay. Crafting rose from
  5–38 per 128 episodes in the first four windows to 93–120 in later windows,
  followed by 875 wins across the phase.
- Seed 101, elixir→ingot, gathered ore in 1502/1536 episodes but crafted it
  only 49 times. At the material junction it chose south 637 times and west
  543 times, compared with only 16 north choices. The alternate route did not
  recover during this training block.

The weak phases therefore have distinct visible failure points. Some runs
keep reaching the material junction but fail to select the new workshop route.
Others start losing the shared pickup behavior after repeatedly taking
unproductive routes. Successful runs eventually shift toward the required
direction. This points to slow and variable policy revision under conflicting
experience. The observation does not identify which plasticity or readout
mechanism causes that revision to stall.

**Limitations.** The four seeds were selected diagnostic cases from #37, not a
new random cohort. The trace records actions and environment milestones but
not synaptic changes at every checkpoint. No architectural change was made.

**Artifacts:**
- [windowed training trace](results/workshop_learning_dynamics.jsonl)
- [trace runner](experiments/workshop_learning_dynamics.py)

## 41. Local homeostatic motor competition on workshop reversal

**Question.** Does cue-local motor inhibition improve phase-switch learning,
and does the existing silent-motor fallback need attention?

**Protocol.** `vte_referee_td` was compared with the same preset plus
`exploration = "local-homeostatic"`, using seeds 17, 71, 101 and 203 in both
ingot→elixir and elixir→ingot orders. Each phase trained for 1,536 episodes.
The runner logged phase wins, the first central-hall action with the new raw
material, successful pickups and silent decisions. Seed 17 also logged
storeroom interaction and silent steps. This is a diagnostic screen, not a
preset change.

**Workshop results.** Aggregate phase-B wins rose in both orders, while one
seed/order pair showed a severe regression:

| Order | Standard | Local homeostatic | Change |
| --- | ---: | ---: | ---: |
| Ingot→elixir | 2,788/6,144 | 3,966/6,144 | +1,178 |
| Elixir→ingot | 1,502/6,144 | 2,980/6,144 | +1,478 |

| Seed and order | Standard wins | Local wins | Local pickups | Local silent decisions |
| --- | ---: | ---: | ---: | ---: |
| 17, ingot→elixir | 1,078 | 1,082 | 1,490 | 0 |
| 71, ingot→elixir | 625 | 868 | 1,489 | 0 |
| 101, ingot→elixir | 1,085 | 1,002 | 1,479 | 0 |
| 203, ingot→elixir | 0 | 1,014 | 1,491 | 0 |
| 17, elixir→ingot | 6 | 1,049 | 1,503 | 0 |
| 71, elixir→ingot | 618 | 6 | 986 | 26,438 |
| 101, elixir→ingot | 3 | 914 | 1,489 | 151 |
| 203, elixir→ingot | 875 | 1,011 | 1,481 | 0 |

Local homeostasis eliminated Seed 17's silent-action collapse and restored
pickup in elixir→ingot. It shifted that failure to Seed 71 in the same order.
Seed 71's silent decisions rose through the phase: 8 in the first 128 episodes,
833 in the third window and 3,668 in the final window. Its pickups fell from
126 in the first window to 23 in the final window. The local inhibition at
the final checkpoint was positive for west (+0.108) and negative for the
other motors, with the strongest negative values near -0.32. The intervention
therefore redistributes the stalled policy but can push a different seed into
motor silence.

**Generalization tournament screen.** The six-seed screen evaluated both
candidates across all seven benchmark tasks:

| Candidate | Sequential speed | Sequential retention | Dungeon Red-after-Blue | Doors changed | Signaling revised | Foraging | Cued foraging | Geometric mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vte_referee_td` | 0.846 | 0.892 | 0.606 | 0.944 | 0.784 | 25.2 | 28.5 | 0.822 |
| `vte_referee_td_local_homeostatic` | 0.825 | 0.951 | 0.578 | 0.976 | 0.703 | 30.7 | 56.5 | 0.839 |

Retention, doors and both foraging measures improved. Signaling revision and
dungeon Red-after-Blue regressed. The local candidate remains experimental
and does not meet a no-regression promotion criterion. The conditional
exploration-noise intervention was not run because Seed 17 no longer stalled.
The new silent failure in Seed 71 merits a separate matched diagnosis before
testing such an intervention.

**Artifacts:**
- [workshop screen](results/exp41_local_homeostatic.jsonl)
- [generalization tournament screen](results/exp41_tournament_screen.jsonl)
- [workshop runner](experiments/workshop_transfer.py)
- [candidate definition](experiments/generalization_tournament.py)

## 42. Mean-preserving local homeostatic motor inhibition

**Change.** Local homeostatic currents now subtract the per-menu mean local
inhibition before scaling and application, making the local component sum to
zero. Homeostatic motor inhibition and motor bias update only after a motor
wins. This prevents silent decisions from accumulating additional homeostatic
drift. The standard exploration path is unchanged.

**Tests.** Added Rust unit tests for zero-sum local currents and repeated
local-homeostatic choices. The repeated-choice test observed two motor
outcomes over 512 decisions and no silent choices. `cargo test` passed, as
did all 281 Python unit tests. The release extension rebuilt successfully.

**Workshop screen.** The change did not recover Seed 71 in elixir→ingot.
Across the other seven seed/order cells the earlier gains largely remained,
but Seed 71 fell from 618 to 2 wins and had 50,401 silent decisions. Its
successful pickups fell from 1,489 to 293. Seed 17 recovered from 6 to 1,082
wins, with 1,505 pickups and zero silent decisions. Aggregate phase-B wins
were 3,966/6,144 for ingot→elixir and 3,008/6,144 for elixir→ingot. The
zero-sum update alone therefore does not fix silent collapse across seeds.

| Seed, order | Standard wins | Zero-sum local wins | Local pickups | Local silent decisions |
| --- | ---: | ---: | ---: | ---: |
| 17, ingot→elixir | 1,078 | 1,082 | 1,490 | 0 |
| 71, ingot→elixir | 625 | 868 | 1,489 | 0 |
| 101, ingot→elixir | 1,085 | 1,002 | 1,479 | 0 |
| 203, ingot→elixir | 0 | 1,014 | 1,491 | 0 |
| 17, elixir→ingot | 6 | 1,082 | 1,505 | 0 |
| 71, elixir→ingot | 618 | 2 | 293 | 50,401 |
| 101, elixir→ingot | 3 | 913 | 1,479 | 196 |
| 203, elixir→ingot | 875 | 1,011 | 1,481 | 0 |

**Generalization screen.**

| Candidate | Seq speed | Seq retention | Red after Blue | Doors changed | Signaling revised | Foraging | Cued foraging | Geometric mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vte_referee_td` | 0.846 | 0.892 | 0.606 | 0.944 | 0.784 | 25.2 | 28.5 | 0.822 |
| `vte_referee_td_local_homeostatic` | 0.832 | 0.951 | 0.578 | 0.976 | 0.732 | 31.2 | 56.5 | 0.848 |

Retention, doors and foraging improved. Signaling revision and dungeon
Red-after-Blue regressed. The candidate remains experimental and is not
promoted. The focused tests verify the local current algebra and one repeated
cue trial, but do not establish zero-silence behavior under long reversal
training. A next experiment should isolate the below-threshold drive path
under Seed 71's reversal before adding an exploration floor.

**Artifacts:**
- [zero-sum workshop screen](results/exp42_workshop_zero_sum.jsonl)
- [zero-sum tournament screen](results/exp42_tournament_screen.jsonl)

## 40. Phase-switch cue-to-motor and reward telemetry

**Question.** Which cue-linked motor inputs, conjunction recruitment and
reward-learning signals accompany route recovery or a stalled reversal?

**Protocol.** Seeds 71, 101 and 203, plus seed 17 for the pickup check, were
trained in both ingot→elixir and elixir→ingot orders. At phase-B episode 0,
128, 512, 1,024 and 1,536, a frozen copy received a fixed observation at the
central hall carrying the new raw material. Read-only tick recording
aggregated active synaptic input to compass motors by room relay, material
relay, learned conjunction cell and other sensory relay. Each group records
effective drive, summed stable/labile/fast weights, failure brake and the
estimated context adjustment to stable transmission. The paired phase signal
summary records stable-write pause duty, mean global competence and TD error
after wrong workstation choices. Conjunction telemetry checks whether the
room/material relay pair was observed and whether a cell was grown. Seed 17
also received a frozen storeroom probe at every checkpoint. The probe does not
change the training brain.

**Selected final-checkpoint comparison.** Effective drives below are sums over
active incoming events during the fixed probe. Conjunction-cell drive is the
largest cue-associated category in these examples. `correct/old` compares the
new contract's required direction with the previous contract's direction.

| Order, seed | Outcome | Correct vs old conjunction drive | Pause duty | Mean competence | Mean TD error on wrong route | Pair cell grown | Critic value at probe | Negative terminal feedback |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Ingot→elixir, 71 | Recovered | south 4.82 / north 2.61 | 0.211 | -0.316 | 0.0043 | Yes, at 1,536 | 0.742 | 911 |
| Ingot→elixir, 203 | Stalled | south 1.10 / north 2.01 | 0.060 | -0.953 | 0.0046 | Yes, at 128 | -1.000 | 1,536 |
| Elixir→ingot, 71 | Recovered | north 4.46 / south 1.97 | 0.228 | -0.427 | -0.0002 | Yes, at 128 | 0.863 | 918 |
| Elixir→ingot, 101 | Stalled | north 0.48 / south 0.52, west 0.63 | 0.050 | -0.947 | 0.0017 | Yes, at 128 | -1.000 | 1,533 |

The direct room and holding relay drives were much smaller than learned
conjunction-cell drive. For ingot→elixir seed 71, the herb relay drove south
0.12 and north 0.08. Seed 203's herb relay contributed effectively zero to
either direction. For elixir→ingot seed 71, the ore relay drove north 0.10
and south 0.03. Seed 101's ore relay drove north 0.01 and west 0.03. The room
relay itself remained weak, with roughly 0.04–0.20 drive. The recovery
difference therefore appeared mainly in the learned cell-to-motor weights.

The pause duty was high early in all reversals, between 0.60 and 0.81 by
episode 128. It fell as training continued. It fell to 0.05–0.06 in the two
stalled seeds, while remaining near 0.21–0.23 in the recovering seed-71 runs.
The wrong-route TD errors at the final checkpoint were all small and did not
separate the cases. Global competence and the sampled critic value tracked the
outcomes more clearly. The stalled probes had critic value -1.0 and almost
every episode ended with negative terminal feedback. These signals are
associated with the stalled policy. The measurements do not establish whether
low competence or pause duty caused the learned route to remain weak.

Conjunction recruitment alone did not separate recovery. Seed 203 and seed
101 recruited the room/material pair early, then remained stuck. Seed 71
recovered in the ingot→elixir order before the matching cell appeared. At the
final checkpoint, the effective stable drive from conjunction cells favored
the correct route for seed 71, while seed 203 retained larger north drive
after ingot→elixir. Failure-brake contribution was zero in the probed active
contacts. Temporal-context attenuation was present across the categories,
but did not selectively restore the correct route in stalled seeds.

**Seed 17 pickup collapse.** In elixir→ingot training, the sampled critic
value at storeroom fell from 0.671 before reversal to -1.0 by episode 512.
The holding-none-to-interact labile weight fell from 0.142 to effectively
zero, while negative incoming drive from other active relays grew from 1.84
to -4.47. The probe selected west at episode 128 and no action from episode
512 onward. Negative terminal feedback accumulated from 122 to 1,530 over
the phase. This links pickup collapse to both loss of the interact pathway
and a strongly negative critic estimate. The data is correlational. It does
not show whether timeouts directly depressed the contact or whether both
changes followed the same failed policy.

**Limitations.** This is a four-seed diagnostic cohort. Drive is a frozen,
fixed-observation measurement with summed active contact events. Temporal
context is a modulation of transmission, not a separate neuron population, so
its reported contribution is the estimated change to stable contact drive.
The probe does not isolate causal contributions among recurrent inputs.

**Artifacts:**
- [checkpoint telemetry](results/workshop_phase_b_telemetry.jsonl)
- [telemetry runner](experiments/workshop_phase_b_telemetry.py)

## 43. Tonic motor floor under strong inhibition

**Change.** Added `tonic_motor_drive` as an opt-in configuration field, defaulting
to false. The `vte_referee_td` preset enables it. When enabled, the motor step
adds the same current to every motor in the active menu when projected drive
falls below 0.03. The projection includes every active synaptic input, because
the lattice propagates sources that are absent from the credit-readout `drives`
vector. The offset is based on the strongest motor that is not in its
refractory window, preserving the menu's drive differences while allowing an
available motor to spike. The tournament's
`vte_referee_td_local_homeostatic` candidate enables the same floor. Inactive
menus remain suppressed.

**Tests.** A Rust unit test injects strong inhibitory contacts from a source
that the readout vector omits, then checks that tonic-off remains silent while
tonic-on selects the least inhibited available motor. `cargo test` passed. The
Python suite passed all 281 tests, and the release extension rebuilt
successfully.

**Workshop screen.** The paired 4-seed, two-order run compared the TD referee
with tonic drive against local-homeostatic exploration with tonic drive. The
initial projection still left 207 silent decisions for Seed 71. A targeted
replay showed the floor was calculating from readout drives while the lattice
also propagated other active synapses. Including those inputs reduced the
remaining silence to 3 decisions and raised Seed 71 to 830/1,536 wins, versus
2 wins and 50,401 silent decisions in #42. The floor therefore resolves most
of the paralysis, though Seed 71 does not reach the requested zero-silence
target.

| Seed, order | TD referee wins | Local + tonic wins | Local + tonic pickups | Local + tonic silent decisions |
| --- | ---: | ---: | ---: | ---: |
| 17, ingot→elixir | 1,078 | 1,082 | 1,490 | 0 |
| 71, ingot→elixir | 625 | 868 | 1,489 | 0 |
| 101, ingot→elixir | 1,085 | 1,002 | 1,479 | 0 |
| 203, ingot→elixir | 0 | 1,014 | 1,491 | 0 |
| 17, elixir→ingot | 5 | 708 | 1,484 | 1 |
| 71, elixir→ingot | 618 | 830 | 1,493 | 3 |
| 101, elixir→ingot | 3 | 953 | 1,497 | 0 |
| 203, elixir→ingot | 875 | 1,011 | 1,481 | 0 |

**Twelve-seed generalization confirmation.** Both arms used tonic drive; the
candidate adds local-homeostatic competition. It improved the aggregate
geometric mean from 0.785 to 0.825. Sequential speed and signaling adaptation
were lower, while sequential retention, dungeon acquisition and retention,
doors, and both foraging measures improved. These results support continued
study of the candidate, not a claim that it has no regressions.

| Mean across 12 seeds | TD referee + tonic | Local + tonic |
| --- | ---: | ---: |
| Sequential speed | 0.804 | 0.782 |
| Sequential retention | 0.907 | 0.943 |
| Dungeon acquisition | 0.826 | 0.843 |
| Dungeon Red-after-Blue retention | 0.450 | 0.533 |
| Doors adaptation | 0.809 | 0.905 |
| Signaling adaptation | 0.786 | 0.748 |
| Uncued foraging net | 37.8 | 41.0 |
| Cued foraging net | 29.8 | 57.3 |
| Geometric mean of normalized metrics | 0.785 | 0.825 |

**Limitations and follow-up.** The floor prevents most below-threshold silent
choices but does not ensure zero silence in a learned, strongly inhibited
network. Three silent decisions remain in Seed 71. Instrument each motor's
projected input, membrane state, refractory state and tick-time spike rejection
for those events before adjusting the floor further.

**Artifacts:**
- [workshop screen](results/exp43_workshop_tonic.jsonl)
- [generalization confirmation](results/exp43_tournament_confirm.jsonl)
- [motor implementation](engine/src/brain/motor.rs)
- [tonic TD preset](configs/vte_referee_td.toml)

**Preset promotion.** `configs/integrated_default.toml` and
`configs/vte_referee.toml` now resolve to the tested Local + tonic TD referee.
`configs/integrated_previous.toml` and `INTEGRATED_OPTIONS` /
`PREVIOUS_DEFAULTS` remain unchanged. The runtime's implicit reward-enabled
constructor fallback still reads `INTEGRATED_OPTIONS`; the promotion applies to
the named TOML presets and the complete `INTEGRATED_DEFAULT` mapping.

## 44. Topology-preserving dendritic spiking VTE

**Change.** Removed per-state-action `Kind::Sequence` recruitment from
`PredictionCircuit`. `spiking_vte` now uses the existing sparse conjunctive
forward weights as dendritic currents on the already allocated feature nodes.
Reusable scratch holds membrane potentials, touched feature indices, active
spikes and branch snapshots. Subthreshold potentials decay with each target
feature's physical membrane-retention value; cells emit covert spikes only when
the integrated potential reaches that feature node's threshold. The Conflict
Cell gate skips both rollout and reliability calculation when habit uncertainty
is zero. Tests compare learned weights and lattice link topology against a
matched `spiking_vte = false` brain.

The simulation uses learned neural weights and actual feature-node thresholds,
but membrane integration runs in reusable rollout scratch rather than by ticking
the live `Lattice`. It leaves live spikes, weights, clocks and RNG state
unchanged. This is an isolated propagation model over learned state-action
weights, not evidence that physical dendritic compartments have been added to
the lattice.

**Verification.** The release extension rebuilt successfully. `cargo test`
passed, including all 26 VTE lookahead tests, and the Python suite passed all
281 tests. On the isolated Seed 29 dungeon check (1,024 episodes per phase),
`spiking_vte` completed in 28.1s and `integrated_default` in 31.0s. Under the
full tournament's eight-worker load, Seed 29 took 44.5s and 48.2s respectively.
Both are below the 140s target.

**Twelve-seed generalization confirmation.** The dendritic candidate narrowly
exceeded the 0.815 promotion threshold. Most aggregate measures were tied;
dungeon retention improved slightly. The candidate's normalized geometric mean
was 0.826 versus 0.825 for `integrated_default`.

| Mean across 12 seeds | `integrated_default` | `spiking_vte` |
| --- | ---: | ---: |
| Sequential speed | 0.782 | 0.782 |
| Sequential retention | 0.943 | 0.943 |
| Dungeon acquisition | 0.843 | 0.846 |
| Dungeon Red-after-Blue retention | 0.533 | 0.567 |
| Doors adaptation | 0.905 | 0.905 |
| Signaling adaptation | 0.748 | 0.748 |
| Uncued foraging net | 41.0 | 41.0 |
| Cued foraging net | 57.3 | 57.3 |
| Mean normalized score | 0.839 | 0.839 |
| Geometric mean of normalized metrics | 0.825 | 0.826 |

**Workshop Switchyard confirmation.** The spiking candidate improved Phase B
training, Phase A return training and A-after-B transfer. Its A-after-A,
B-after-B and A-return probes were lower by 16, 15 and 10 wins out of 360,
while A-after-B improved by 50 wins. The switch and return probes remained
strong, with 329/360 A-after-B and 334/360 A-return wins.

| Measure | `integrated_default` | `spiking_vte` |
| --- | ---: | ---: |
| Phase A training | 9,784/18,432 | 9,514/18,432 |
| Phase B training | 12,443/18,432 | 12,870/18,432 |
| Phase A return training | 3,458/4,608 | 3,588/4,608 |
| A after A probe | 348/360 | 332/360 |
| B after B probe | 340/360 | 325/360 |
| A after B probe | 279/360 | 329/360 |
| A return probe | 344/360 | 334/360 |

**Decision.** The 12-seed geometric mean exceeds 0.815, and the Workshop
Switchyard transfer and return probes show no major regression. Promote
`spiking_vte = true` into `configs/integrated_default.toml`,
`configs/vte_referee.toml` and the complete `INTEGRATED_DEFAULT` mapping.
`Config::default()` and `INTEGRATED_OPTIONS` stay false/unchanged so legacy
construction remains opt-in and `integrated_previous` remains a control.

**Artifacts:**

- Seed 29 timing: [dendritic_spiking_vte_seed29.jsonl](results/dendritic_spiking_vte_seed29.jsonl)
- Generalization confirmation: [dendritic_spiking_vte_tournament.jsonl](results/dendritic_spiking_vte_tournament.jsonl)
- Workshop confirmation: [dendritic_spiking_vte_workshop.jsonl](results/dendritic_spiking_vte_workshop.jsonl)

## 45. Zero-episode-reset continuous stream

**Question.** Does #44 `integrated_default` retain acquisition, reversal and
retention when the training harness never calls `brain.start_episode()`? Added
`--no-episode-reset` to `workshop_transfer.py` and `dungeon_systems_trace.py`.
The default remains false and preserves the existing episode-reset path. The
Workshop frozen probes and Dungeon panels still run on cloned brains with
their ordinary evaluation resets. Dungeon traces can now also be written with
`--output`.

**Workshop Switchyard.** Twelve seeds used the standard A → B → A-return
schedule (1,536, 1,536 and 384 training episodes per seed). The reset control
reproduced the recorded #44 probes exactly.

| Measure | Episodic #44 | Continuous, no reset |
| --- | ---: | ---: |
| Phase A training | 9,514/18,432 | 8,923/18,432 |
| Phase B training | 12,870/18,432 | 11,455/18,432 |
| Phase A return training | 3,588/4,608 | 3,469/4,608 |
| A after A probe | 332/360 | 356/360 |
| B after B probe | 325/360 | 331/360 |
| A after B probe | 329/360 | 278/360 |
| A return probe | 334/360 | 313/360 |

The continuous stream retained slightly higher same-task probes but lost 51
A-after-B probe wins and 21 A-return probe wins. Phase B training fell by
1,415 wins. This indicates weaker reversal/transfer and some acquisition loss
despite strong frozen same-task performance.

**Red → Blue Dungeon.** Each seed trained for 1,024 Red episodes followed by
1,024 Blue episodes. Each frozen panel contributes 30 trials per seed and
start condition.

| Measure | Episodic #44 | Continuous, no reset |
| --- | ---: | ---: |
| Red training wins | 5,694/12,288 (46.3%) | 3,300/12,288 (26.9%) |
| Blue training wins | 7,354/12,288 (59.8%) | 7,209/12,288 (58.7%) |
| Red after Red probe | 357/360 (99.2%) | 325/360 (90.3%) |
| Blue after Blue probe | 252/360 (70.0%) | 256/360 (71.1%) |
| Red after Blue probe | 204/360 (56.7%) | 94/360 (26.1%) |
| Blue after Red probe | 29/360 (8.1%) | 30/360 (8.3%) |

The script's Red-after-Red probe is its within-task acquisition measure; it
drops under continuous operation. The separate #44 generalization tournament
reported 0.846 dungeon acquisition under its own evaluation protocol. Red
retention after Blue fell by 110/360 probes, matching the direction and scale
of the reported cross-task bleed.

**Boundary diagnosis.** Seed 17 timed out with `-1.0` in Red episode 0. Its
91 active failure-brake links remained after terminal feedback (maximum 0.14,
sum 5.898). At the next episode's first decision, the same 91 links remained;
the maximum had decayed to 0.1338 (sum 5.637). Seed 29 showed the same pattern
after a Blue timeout: 231 links remained (maximum 0.1244, sum 8.042), then
0.1189 (sum 7.686) at the next first decision. This is consistent with the
configured 0.985 per-tick brake decay. It confirms that negative terminal
feedback does not clear failure brakes; `failed_action_clear_on_reward` only
clears them when reward is positive. The sampled Red → Blue phase boundary
ended with positive reward for both diagnostic seeds, so those boundaries had
no residual brakes after terminal feedback.

No false sensory stall was detected on the sampled first decisions after
negative timeouts (overlap was `None`). Terminal feedback clears
`previous_receptors` and pending forward predictions, and terminal TD feedback
closes the TD chain. Thus the observed brake residue is real, while the
instrumented stall and open-TD-chain hypotheses were not supported. The
continuous run still regressed after positive phase-boundary outcomes had
cleared brakes, so accumulated failure brakes are a likely contributor rather
than a complete causal account; persistent neural activity and other
cross-episode state remain possible contributors.

**Verification.** Seven focused runner tests pass. They verify that each
training path skips `start_episode()` only when requested and that default
Workshop execution matches an explicit reset path. Both CLI help pages expose
the flag. The Dungeon trace guard was also tightened to omit incomplete VTE
sweep records rather than failing when the instrumented sweep vector is
empty.

**Artifacts:**

- Episodic Workshop: [exp45_workshop_episodic.jsonl](results/exp45_workshop_episodic.jsonl)
- Continuous Workshop: [exp45_workshop_continuous.jsonl](results/exp45_workshop_continuous.jsonl)
- Episodic Dungeon: [exp45_dungeon_episodic.jsonl](results/exp45_dungeon_episodic.jsonl)
- Continuous Dungeon: [exp45_dungeon_continuous.jsonl](results/exp45_dungeon_continuous.jsonl)
- Seed 17 and 29 boundary traces: [exp45_dungeon_boundary_diagnostics.jsonl](results/exp45_dungeon_boundary_diagnostics.jsonl)

## 46. Clear failure brakes on terminal outcomes

**Change.** When `failed_action_clear_on_reward = true`, `Brain::feedback`
now clears transient failure brakes after any terminal outcome or any positive
reward. Neutral non-terminal feedback still preserves them. This prevents a
negative timeout from carrying the previous episode's action brakes into the
next episode without requiring `start_episode()`.

**Verification.** Rebuilt the release extension. `cargo test` passed; the
`failed_action_wm` target also passed after adding coverage that the opt-out
configuration retains terminal brakes. The complete Python suite passed all
283 tests. Seven #45 runner tests passed before the follow-up change.

**Reset-free Workshop results.** The terminal brake reset recovered most of
the #45 continuous-stream loss. Same-task probe scores returned close to the
episodic #44 control, while reversal and return probes remained modestly lower.

| Measure | Episodic #44 | Continuous #45 | Continuous #46 |
| --- | ---: | ---: | ---: |
| Phase A training | 9,514/18,432 | 8,923/18,432 | 9,668/18,432 |
| Phase B training | 12,870/18,432 | 11,455/18,432 | 12,549/18,432 |
| Phase A return training | 3,588/4,608 | 3,469/4,608 | 3,522/4,608 |
| A after A probe | 332/360 | 356/360 | 331/360 |
| B after B probe | 325/360 | 331/360 | 331/360 |
| A after B probe | 329/360 | 278/360 | 298/360 |
| A return probe | 334/360 | 313/360 | 324/360 |

**Reset-free Red → Blue Dungeon results.** Red training and Red-after-Blue
retention recovered substantially from #45, although Red-after-Blue remained
15 probes below the episodic control.

| Measure | Episodic #44 | Continuous #45 | Continuous #46 |
| --- | ---: | ---: | ---: |
| Red training wins | 5,694/12,288 (46.3%) | 3,300/12,288 (26.9%) | 5,618/12,288 (45.7%) |
| Blue training wins | 7,354/12,288 (59.8%) | 7,209/12,288 (58.7%) | 7,089/12,288 (57.7%) |
| Red after Red probe | 357/360 (99.2%) | 325/360 (90.3%) | 356/360 (98.9%) |
| Blue after Blue probe | 252/360 (70.0%) | 256/360 (71.1%) | 247/360 (68.6%) |
| Red after Blue probe | 204/360 (56.7%) | 94/360 (26.1%) | 189/360 (52.5%) |
| Blue after Red probe | 29/360 (8.1%) | 30/360 (8.3%) | 13/360 (3.6%) |

**Boundary check.** In the Seed 17 and Seed 29 reset-free traces, negative
terminal feedback left zero active failure-brake links; the following first
decisions also began with zero brakes. The `last_sensory_stall` field could
still show the preceding decision's value before the next observation (Seed 17
had a stale true value at the Red → Blue boundary), but the first `choose()`
recomputed it as false. No false stall was observed after that first sensory
update. Terminal feedback already clears `previous_receptors`, forward pending
predictions and terminal TD chains.

**Generalization confirmation.** The aggregate improved from #44's
`geo_mean_norm` of 0.826 to 0.837, with mean normalized score increasing from
0.839 to 0.853. This is no aggregate regression; signaling adaptation did
decline from 0.748 to 0.715 and is recorded here rather than hidden by the
aggregate.

| Metric | Episodic #44 `spiking_vte` | #46 `integrated_default` |
| --- | ---: | ---: |
| Sequential speed | 0.782 | 0.794 |
| Sequential retention | 0.943 | 0.957 |
| Dungeon acquisition | 0.846 | 0.846 |
| Dungeon Red-after-Blue retention | 0.567 | 0.567 |
| Doors adaptation | 0.905 | 0.905 |
| Signaling adaptation | 0.748 | 0.715 |
| Uncued foraging net | 41.0 | 59.5 |
| Cued foraging net | 57.3 | 93.2 |
| Mean normalized score | 0.839 | 0.853 |
| Geometric mean of normalized metrics | 0.826 | 0.837 |

**Artifacts:**

- Reset-free Workshop: [exp46_workshop_continuous.jsonl](results/exp46_workshop_continuous.jsonl)
- Reset-free Dungeon: [exp46_dungeon_continuous.jsonl](results/exp46_dungeon_continuous.jsonl)
- Generalization confirmation: [exp46_tournament_confirm.jsonl](results/exp46_tournament_confirm.jsonl)

## #47: Endogenous Event Segmentation & Uninterrupted Frozen Probes

**Question.** Can the brain infer event boundaries from outcomes, sharp sensory changes and TD value resolution while ignoring the environment’s terminal flag? Do frozen probe results hold when one clone carries transient state through 30 consecutive trials?

**Implementation.** Added opt-in `ignore_terminal_flag` (default `false`) and the `autonomous_continuous` preset (the #46 `integrated_default` settings plus the flag). With the flag enabled, `abs(reward) > 0.1`, receptor overlap below `0.25` after an action, or a TD value drop from above `0.40` to below `0.10` without new reward closes the TD chain and clears failure brakes and pending forward state. External terminal flags are ignored in that mode. The engine exposes an `endogenous_boundaries` counter through `counters()` and `brain_state()`.

Both runners now accept `--uninterrupted-probes`. Each 30-trial panel deep-copies once, skips `start_episode()` between trials, and records each outcome and cumulative accuracy. Workshop uninterrupted frozen probes also send observed feedback with learning disabled, so the clone can consume trial outcomes while its learned weights stay frozen. Other runner modes preserve their previous reset and feedback behavior.

**Verification.** `maturin develop --release`, `cargo test`, and the Python unittest suite passed (286 tests). The focused Rust coverage checks external-terminal ignoring, negative outcome and sensory-discontinuity boundaries, TD value-drop boundaries, and the explicit-false control. Runner tests verify one clone and no `start_episode()` calls across each uninterrupted probe panel; the research views expose `endogenous_boundaries`.

**12-seed results.** Training used `--no-episode-reset`; every probe was one uninterrupted frozen clone. Workshop includes the standard A → B → A-return schedule.

### Workshop Switchyard

| Measure | `integrated_default` (#46) | `autonomous_continuous` (#47) |
| --- | ---: | ---: |
| Training A | 9,668/18,432 (52.5%) | 9,513/18,432 (51.6%) |
| Training B | 12,549/18,432 (68.1%) | 12,824/18,432 (69.6%) |
| Training A return | 3,522/4,608 (76.4%) | 3,591/4,608 (77.9%) |
| Probe A after A | 336/360 (93.3%) | 340/360 (94.4%) |
| Probe B after B | 346/360 (96.1%) | 345/360 (95.8%) |
| Probe A after B | 328/360 (91.1%) | 343/360 (95.3%) |
| Probe A return | 346/360 (96.1%) | 351/360 (97.5%) |

### Red → Blue Dungeon

| Measure | `integrated_default` (#46) | `autonomous_continuous` (#47) |
| --- | ---: | ---: |
| Red training | 5,618/12,288 (45.7%) | 5,696/12,288 (46.4%) |
| Blue training | 7,089/12,288 (57.7%) | 7,336/12,288 (59.7%) |
| Red after Red | 356/360 (98.9%) | 354/360 (98.3%) |
| Blue after Red | 30/360 (8.3%) | 26/360 (7.2%) |
| Red after Blue | 174/360 (48.3%) | 206/360 (57.2%) |
| Blue after Blue | 252/360 (70.0%) | 263/360 (73.1%) |

**Boundary counts.** `integrated_default` recorded zero *endogenous* boundaries because it still accepts the external terminal flag. `autonomous_continuous` recorded 41,475 training boundaries over the 12 Workshop runs (3,456–3,457 per run; 3,456 training episodes per run). Dungeon recorded 24,727 training boundaries (2,050–2,077 per run; mean 2,060.6), including 2,048 primary outcome opportunities and 2–29 additional detections per run. The current counter does not label which trigger caused each event, so those extra events cannot be assigned definitively to sensory discontinuity versus value drop.

In uninterrupted Workshop probes, the autonomous preset recorded 360 boundaries per panel (30 per seed), one after each observed terminal outcome. Dungeon recorded 360 per panel except Red-after-Blue at 405 total, where some sensory discontinuities added boundaries. The control counter remains zero. Probe boundary counts do not indicate weight updates: probes use `learn=False`.

**Uninterrupted probe curves.** Each sequence is mean cumulative accuracy in percent across the 12 seeds, in trial order 1 through 30. The per-trial outcome and cumulative values are also retained in the JSONL artifacts.

Workshop:

| Panel | Preset | Trials 1–30 cumulative accuracy (%) |
| --- | --- | --- |
| A_after_A | `integrated_default` | 100.0, 100.0, 100.0, 97.9, 95.0, 95.8, 96.4, 95.8, 96.3, 96.7, 96.2, 95.8, 95.5, 95.8, 95.0, 94.8, 94.6, 94.0, 93.9, 93.8, 93.3, 92.4, 92.4, 92.4, 92.7, 92.6, 92.6, 92.9, 93.1, 93.3 |
| A_after_A | `autonomous_continuous` | 91.7, 95.8, 94.4, 93.8, 95.0, 95.8, 96.4, 96.9, 97.2, 97.5, 97.0, 97.2, 96.8, 96.4, 96.7, 96.9, 97.1, 97.2, 96.9, 97.1, 97.2, 97.0, 96.7, 96.9, 96.0, 96.2, 96.3, 95.5, 95.1, 94.4 |
| B_after_B | `integrated_default` | 100.0, 100.0, 97.2, 95.8, 96.7, 95.8, 95.2, 95.8, 96.3, 96.7, 97.0, 97.2, 96.8, 97.0, 96.7, 96.9, 97.1, 97.2, 97.4, 96.7, 96.8, 96.2, 96.0, 95.8, 95.7, 95.8, 96.0, 96.1, 96.3, 96.1 |
| B_after_B | `autonomous_continuous` | 100.0, 100.0, 100.0, 97.9, 98.3, 98.6, 97.6, 96.9, 97.2, 97.5, 97.7, 97.2, 97.4, 96.4, 96.7, 96.9, 96.6, 95.8, 96.1, 95.8, 96.0, 96.2, 96.4, 96.5, 96.3, 96.2, 96.3, 96.4, 96.3, 95.8 |
| A_after_B | `integrated_default` | 100.0, 91.7, 94.4, 93.8, 91.7, 90.3, 91.7, 90.6, 91.7, 90.8, 90.9, 89.6, 89.1, 88.7, 88.3, 89.1, 89.7, 90.3, 90.4, 90.8, 91.3, 90.5, 90.2, 90.6, 90.3, 90.1, 90.4, 90.8, 90.8, 91.1 |
| A_after_B | `autonomous_continuous` | 91.7, 91.7, 88.9, 89.6, 90.0, 90.3, 91.7, 92.7, 92.6, 91.7, 92.4, 93.1, 92.9, 92.9, 93.3, 93.8, 93.6, 93.5, 93.9, 93.8, 93.7, 93.9, 94.2, 94.4, 94.7, 94.9, 94.8, 94.9, 95.1, 95.3 |
| A_return | `integrated_default` | 100.0, 91.7, 94.4, 95.8, 96.7, 97.2, 97.6, 96.9, 97.2, 96.7, 96.2, 96.5, 96.8, 97.0, 96.7, 96.9, 97.1, 96.8, 96.5, 96.7, 96.0, 95.8, 96.0, 96.2, 96.3, 96.2, 96.3, 96.4, 96.3, 96.1 |
| A_return | `autonomous_continuous` | 100.0, 100.0, 100.0, 95.8, 95.0, 95.8, 95.2, 95.8, 96.3, 96.7, 97.0, 96.5, 96.8, 95.8, 96.1, 95.8, 96.1, 96.3, 96.5, 96.7, 96.8, 97.0, 97.1, 97.2, 97.3, 97.1, 97.2, 97.3, 97.4, 97.5 |

Dungeon:

| Panel | Preset | Trials 1–30 cumulative accuracy (%) |
| --- | --- | --- |
| red_after_red | `integrated_default` | 91.7, 95.8, 97.2, 97.9, 98.3, 98.6, 98.8, 99.0, 97.2, 97.5, 97.7, 97.9, 98.1, 98.2, 98.3, 98.4, 98.5, 98.6, 98.7, 98.8, 98.8, 98.9, 98.9, 99.0, 99.0, 99.0, 99.1, 99.1, 99.1, 98.9 |
| red_after_red | `autonomous_continuous` | 100.0, 95.8, 97.2, 97.9, 98.3, 98.6, 98.8, 99.0, 99.1, 99.2, 99.2, 99.3, 98.7, 98.8, 98.9, 99.0, 99.0, 99.1, 99.1, 99.2, 99.2, 98.5, 98.6, 98.6, 98.3, 98.4, 98.1, 98.2, 98.3, 98.3 |
| blue_after_red | `integrated_default` | 0.0, 4.2, 2.8, 2.1, 5.0, 5.6, 4.8, 6.2, 8.3, 7.5, 7.6, 9.0, 9.0, 8.9, 8.3, 7.8, 7.8, 8.3, 7.9, 7.5, 7.1, 6.8, 7.6, 7.6, 7.3, 8.0, 7.7, 7.4, 8.0, 8.3 |
| blue_after_red | `autonomous_continuous` | 0.0, 8.3, 8.3, 6.2, 6.7, 8.3, 7.1, 7.3, 8.3, 7.5, 8.3, 8.3, 7.7, 8.3, 8.3, 7.8, 7.8, 7.9, 7.5, 7.5, 7.5, 7.2, 7.2, 7.3, 7.0, 7.7, 7.4, 7.1, 7.2, 7.2 |
| red_after_blue | `integrated_default` | 75.0, 58.3, 50.0, 58.3, 55.0, 50.0, 53.6, 51.0, 47.2, 51.7, 50.0, 49.3, 52.6, 51.8, 50.0, 51.6, 50.5, 49.1, 51.3, 50.8, 49.2, 51.1, 49.6, 49.0, 50.0, 50.0, 48.8, 50.0, 49.1, 48.3 |
| red_after_blue | `autonomous_continuous` | 91.7, 66.7, 55.6, 64.6, 60.0, 56.9, 61.9, 57.3, 57.4, 60.8, 58.3, 56.9, 59.6, 58.3, 56.1, 58.3, 57.4, 56.5, 58.3, 57.5, 57.1, 58.3, 56.9, 56.6, 58.3, 58.0, 57.1, 58.3, 57.5, 57.2 |
| blue_after_blue | `integrated_default` | 8.3, 54.2, 69.4, 58.3, 66.7, 72.2, 64.3, 68.8, 72.2, 65.8, 68.9, 71.5, 66.7, 69.0, 71.1, 67.7, 69.6, 71.3, 67.5, 69.2, 70.6, 67.8, 69.2, 70.5, 67.7, 68.9, 70.1, 67.9, 69.0, 70.0 |
| blue_after_blue | `autonomous_continuous` | 16.7, 58.3, 72.2, 58.3, 66.7, 72.2, 65.5, 69.8, 73.1, 66.7, 69.7, 72.2, 68.6, 70.8, 72.8, 69.3, 71.1, 72.7, 69.7, 71.2, 72.6, 70.5, 71.7, 72.9, 70.7, 71.8, 72.8, 71.1, 72.1, 73.1 |

**Interpretation.** Workshop probe totals were 336/360, 346/360, 328/360 and 346/360 for the #46 control, versus 340/360, 345/360, 343/360 and 351/360 for #47. Dungeon same-task retention was effectively maintained (Red-after-Red 354/360 vs 356/360; Blue-after-Blue 263/360 vs 252/360). Red-after-Blue improved from 174/360 to 206/360; Blue-after-Red remained low (26/360 vs 30/360). Across these aggregate curves, Workshop accuracy stayed broadly stable over repeated trials; Dungeon curves vary with the repeating courtyard/hallway/garden start schedule, so their trial-index changes mix start difficulty with any sequential carry-over. These results show no broad loss from uninterrupted operation, but they do not isolate the causal contribution of each segmentation trigger.

**Artifacts:**

- Workshop results: [exp47_workshop_autonomous.jsonl](results/exp47_workshop_autonomous.jsonl)
- Dungeon results: [exp47_dungeon_autonomous.jsonl](results/exp47_dungeon_autonomous.jsonl)

## #48: Autonomous Continuous Generalization Confirmation

**Question.** Does the #47 `autonomous_continuous` preset preserve single-step and transfer performance across the 12-seed Generalization Tournament strongly enough to promote `ignore_terminal_flag = true` into the shared presets?

**Protocol.** Ran the `confirm` stage on seeds 17, 29, 47, 59, 61, 67, 71, 79, 83, 89, 97 and 101, comparing `integrated_default` with `autonomous_continuous`. This completed 168 task/seed jobs across sequential stability, Dungeon, Doors, Signaling and uncued/cued Foraging.

| Metric (raw mean across 12 seeds) | `integrated_default` (#46) | `autonomous_continuous` (#47) | Change |
| --- | ---: | ---: | ---: |
| Sequential stability speed | 0.7944 | 0.7904 | -0.0041 |
| Sequential stability retention | 0.9567 | 0.9421 | -0.0146 |
| Dungeon acquisition | 0.8458 | 0.8569 | +0.0111 |
| Dungeon Red-after-Blue retention | 0.5667 | 0.5722 | +0.0056 |
| Doors adaptation | 0.9045 | 0.9045 | 0.0000 |
| Signaling adaptation | 0.7155 | 0.7806 | +0.0651 |
| Uncued Foraging net score | 59.5 | 34.9 | -24.6 |
| Cued Foraging net score | 93.2 | 81.8 | -11.4 |

| Aggregate | `integrated_default` (#46) | `autonomous_continuous` (#47) |
| --- | ---: | ---: |
| Mean normalized score | 0.852904 | 0.845831 |
| Geometric mean normalized score | **0.837213** | **0.834353** |
| Worst normalized metric | 0.588867 (sequential speed) | 0.580729 (sequential speed) |

**Promotion outcome: not promoted.** The `autonomous_continuous` geometric mean is below the required `0.835` (and below #46's `0.837213`). Uncued Foraging also declined by 24.6 raw points, while Dungeon acquisition/retention and Signaling improved. Keep `ignore_terminal_flag = false` in `integrated_default` and `vte_referee`; retain `autonomous_continuous` as the opt-in preset.

**Artifact:** [exp48_autonomous_tournament.jsonl](results/exp48_autonomous_tournament.jsonl)

## #49: Unexpected Reward Omission for Endogenous Segmentation

**Question.** Can an unexpectedly absent positive outcome close an endogenous event when the observation itself does not change, as in depleted Foraging patches?

**Mechanism.** Added `endogenous_omission_threshold` (default `0.0`, disabled). When `ignore_terminal_flag = true`, the engine compares the pre-feedback TD value with the configured threshold. A non-positive reward closes the event only when the pre-feedback value is above the threshold. The engine reports `endogenous_omission_boundaries` separately from total endogenous boundaries. This is a general reward-prediction signal; the environment still supplies only its ordinary reward. The unit test covers both high- and low-expectation zero-reward feedback.

**Four-seed threshold screen.** Screened thresholds 0.15, 0.25 and 0.35 on seeds 17, 29, 47 and 59, including the Generalization Tournament's Dungeon task (1,024 Red and 1,024 Blue episodes per seed). Threshold 0.15 ranked first and improved both Foraging measures over the autonomous zero-threshold candidate. The autonomous screen candidates had the same Dungeon and Signaling performance; threshold 0.15 yielded 48.8 uncued and 97.5 cued Foraging net points, compared with 34.0 and 90.2 at threshold 0.0. Thresholds 0.25 and 0.35 yielded 31.2/88.5 and 37.2/81.2 respectively. The 0.15 candidate's screen geometric mean was 0.855 versus 0.847 for threshold 0.0 and 0.802 for `integrated_default`.

| Four-seed screen measure | `integrated_default` | Autonomous, 0.0 | Autonomous, 0.15 | Autonomous, 0.25 | Autonomous, 0.35 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sequential stability speed | 0.765 | 0.822 | 0.822 | 0.822 | 0.822 |
| Sequential stability retention | 0.938 | 0.938 | 0.938 | 0.938 | 0.938 |
| Dungeon acquisition | 0.838 | 0.858 | 0.858 | 0.858 | 0.858 |
| Dungeon Red-after-Blue | 0.633 | 0.658 | 0.658 | 0.658 | 0.658 |
| Doors adaptation | 0.979 | 0.979 | 0.979 | 0.979 | 0.979 |
| Signaling adaptation | 0.594 | 0.732 | 0.732 | 0.732 | 0.732 |
| Uncued Foraging net | 59.0 | 34.0 | 48.8 | 31.2 | 37.2 |
| Cued Foraging net | 102.5 | 90.2 | 97.5 | 88.5 | 81.2 |
| Geometric mean normalized | 0.802 | 0.847 | **0.855** | 0.845 | 0.849 |

At threshold 0.15, omission boundaries averaged 115.5 in uncued Foraging and 161.0 in cued Foraging across these four runs. Dungeon training recorded a mean 97.0 Red-phase and 80.8 Blue-phase omission boundaries per seed. The counter therefore confirms that the event fires in Foraging and also fires in Dungeon; it is not specific to patch depletion. Dungeon task scores matched the other autonomous thresholds in this screen, so these additional boundaries did not produce a measurable four-seed Dungeon regression.

**12-seed confirmation.** Compared `integrated_default` with the autonomous preset at threshold 0.15 on seeds 17, 29, 47, 59, 61, 67, 71, 79, 83, 89, 97 and 101.

| Metric (raw mean across 12 seeds) | `integrated_default` | Autonomous, 0.15 | Change |
| --- | ---: | ---: | ---: |
| Sequential stability speed | 0.7944 | 0.7904 | -0.0041 |
| Sequential stability retention | 0.9567 | 0.9421 | -0.0146 |
| Dungeon acquisition | 0.8458 | 0.8569 | +0.0111 |
| Dungeon Red-after-Blue retention | 0.5667 | 0.5722 | +0.0056 |
| Doors adaptation | 0.9045 | 0.9045 | 0.0000 |
| Signaling adaptation | 0.7155 | 0.7806 | +0.0651 |
| Uncued Foraging net | 59.5 | 41.0 | -18.5 |
| Cued Foraging net | 93.2 | 94.9 | +1.8 |
| Mean normalized score | 0.852904 | 0.849452 | -0.003452 |
| Geometric mean normalized | 0.837213 | **0.837735** | +0.000522 |
| Worst normalized metric | 0.588867 (sequential speed) | 0.580729 (sequential speed) | -0.008138 |

**Promotion outcome: promoted.** The confirmed geometric mean clears the 0.8375 threshold. Uncued Foraging remains 18.5 points below the control, but improves by 6.1 points over #48's 34.9; cued Foraging improves by 13.1 points over #48's 81.8. No metric collapsed: the worst normalized value is sequential stability speed, close to the control. These results meet the specified rule, so `ignore_terminal_flag = true` and `endogenous_omission_threshold = 0.15` are now set in `integrated_default`, `vte_referee`, `INTEGRATED_DEFAULT`, and the synced `autonomous_continuous` preset. The Python and Rust reference-config tests were updated. The ordinary constructor fallback and earlier controls retain the disabled omission threshold.

In the 12-seed tournament, training recorded 1,328 omission boundaries in uncued Foraging (110.7 per seed), 1,897 in cued Foraging (158.1 per seed), and 1,122 Red-phase plus 1,019 Blue-phase Dungeon boundaries (93.5 and 84.9 per seed). `integrated_default` recorded zero because it had the feature disabled during this comparison. The Dungeon counts confirm some firing beyond Foraging corridors; causal attribution within Dungeon is not available from this counter alone.

**Artifacts:** [Four-seed screen](results/exp49_omission_screen.jsonl), [12-seed confirmation](results/exp49_omission_tournament.jsonl).

## #50: Consecutive Omission Segmentation for Uncued Foraging

**Question.** Can a general endogenous boundary after repeated non-positive outcomes release transient action commitment in Uncued Foraging without disrupting Dungeon or sequential retention?

**Task inspection and trace.** The Generalization Tournament's Uncued Foraging is the seasonal eat/ignore task in `experiments/seasonal_foraging.py`, not a patch that gradually depletes. Each day presents a species plus weather/site cues; eating gives `+1` for the currently safe species and `-1` for either toxic species, while ignoring gives `0`. The environment passes `terminal=True` after each day, but the promoted integrated preset ignores that flag. In a seed-17 trace, days 18 and 19 were both `ignore` with rewards `0.0` and pre-feedback TD values `0.0974` and `0.1247`; neither crossed the existing `0.15` single-step threshold. The next toxic eat at day 20 returned `-1` and closed the event. Thus the repeated-neutral-outcome signal matched the observed failure mode; the claimed gradual patch depletion does not occur in this benchmark.

`start_episode()` marks an environmental boundary and does not clear neural context. `close_endogenous_boundary()` closes the reward chain, clears transient failure brakes and pending forward/action bookkeeping, and releases `last_chosen_motor`, while retaining learned weights and neural context. The new event peak and omission streak reset at that endogenous boundary. This gives the motor system a fresh transient action commitment without erasing learned state.

**Mechanisms.** Added `endogenous_peak_drop_threshold` and `endogenous_consecutive_omissions`, both disabled by default. The peak-drop setting tracks the maximum pre-feedback TD value since the last endogenous boundary and fires on a non-positive outcome after that peak exceeds its threshold. The streak setting fires on the configured count of consecutive `reward <= 0` outcomes. Total, original omission, peak-drop and streak boundary counts are exposed in diagnostics. Rust unit tests cover eroded TD value and the exact `k` versus `k-1` streak threshold.

**Four-seed screen.** Seeds 17, 29, 47 and 59; 2,048 sequential trials and 1,024 Red/Blue Dungeon episodes per phase. Metrics below are raw tournament means except geometric mean.

| Candidate | Sequential speed | Sequential retention | Dungeon acquisition | Red after Blue | Signaling | Uncued net | Cued net | Geo. mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `integrated_default` | 0.822 | 0.938 | 0.858 | 0.658 | 0.732 | 48.8 | 97.5 | 0.855 |
| Peak drop 0.15 | 0.822 | 0.938 | 0.858 | 0.658 | 0.732 | 48.8 | 97.5 | 0.855 |
| 2 consecutive omissions | 0.822 | 0.938 | 0.858 | 0.658 | 0.732 | **56.0** | 113.8 | **0.859** |
| 3 consecutive omissions | 0.822 | 0.938 | 0.858 | 0.658 | 0.732 | 36.0 | 115.5 | 0.848 |
| Peak drop 0.15 + 2 omissions | 0.822 | 0.938 | 0.858 | 0.658 | 0.732 | **56.0** | 113.8 | **0.859** |

Two omissions met the screen's Uncued threshold of 55 and preserved Dungeon and sequential metrics. Peak-drop added no benefit: it fired zero times in this screen. The Signaling screen mean was 0.732 for every candidate, so the candidate preserved the baseline but did not meet 0.77 as an absolute four-seed cutoff; the 12-seed confirmation below reaches 0.781.

The selected setting produced 137–162 omission-streak boundaries per Foraging seed and none in either Dungeon phase. Dungeon counts and scores matched the control. The mean total Foraging endogenous boundary count rose from 676.5 to 718.5, reflecting both added streak boundaries and the changed action/reward trajectory. Full task-level counts are in the diagnostics artifact.

**12-seed confirmation.** Seeds 17, 29, 47, 59, 61, 67, 71, 79, 83, 89, 97 and 101.

| Metric | `integrated_default` | 2 consecutive omissions | Change |
| --- | ---: | ---: | ---: |
| Sequential stability speed | 0.7904 | 0.7904 | 0.0000 |
| Sequential stability retention | 0.9421 | 0.9421 | 0.0000 |
| Dungeon acquisition | 0.8569 | 0.8569 | 0.0000 |
| Dungeon Red-after-Blue retention | 0.5722 | 0.5722 | 0.0000 |
| Doors adaptation | 0.9045 | 0.9045 | 0.0000 |
| Signaling adaptation | 0.7806 | 0.7806 | 0.0000 |
| Uncued Foraging net | 41.0 | 48.1 | **+7.1** |
| Cued Foraging net | 94.9 | 98.4 | +3.5 |
| Mean normalized score | 0.849452 | 0.853669 | +0.004216 |
| Geometric mean normalized | 0.837735 | **0.841557** | **+0.003822** |
| Worst normalized metric | 0.580729 (sequential speed) | 0.580729 (sequential speed) | 0.000000 |

**Promotion outcome: promoted.** The selected parameter beats the 0.837735 geometric-mean reference, improves Uncued Foraging, and does not regress Dungeon or Signaling. It raises the 12-seed Uncued result to 48.1, so it recovers part of the gap but does not reach the 55 screen target or the #46 score of 59.5. `endogenous_consecutive_omissions = 2` is now set in `integrated_default`, `vte_referee`, `autonomous_continuous`, and `INTEGRATED_DEFAULT`. The peak-drop parameter remains disabled. The general-purpose feature defaults and earlier controls remain disabled.

In confirmation, the selected setting averaged 146.3 streak boundaries per Foraging seed and zero in Dungeon. Existing omission boundaries averaged 117.4 per Foraging seed and 93.5 Red-phase / 84.9 Blue-phase per Dungeon seed. Peak-drop boundaries remained zero. These counters identify where the new mechanism fired; they do not establish that it caused the full score change, since the action and reward sequence also changed.

**Artifacts:** [Four-seed screen](results/exp50_foraging_screen.jsonl), [boundary-count diagnostic rerun](results/exp50_foraging_screen_diagnostics.jsonl), [12-seed confirmation](results/exp50_foraging_tournament.jsonl).

## #59: Continuous Cognitive Suite

**Question.** How do the #50 production default and VTE referee preset perform on risk–reward choice, delayed causal credit and a changing spatial route when execution continues across task trials without `start_episode()` resets? What changes when VTE is disabled?

**Method and architecture boundary.** Added the standalone `experiments/cognitive_suite.py` runner and `tests/test_cognitive_suite.py`. Each benchmark receives only its observations, action menu, rewards and terminal events. There are no calls to `brain.start_episode()`; each preset/benchmark instance runs continuously through its training and probe phases with `ignore_terminal_flag = true`. Frozen probes use a copied brain, run continuously within that probe panel, and do not update weights. Risk-trap rewards are divided by 1.2 only for engine feedback because the engine accepts rewards in `[-1, 1]`; reported net reward remains on the task's requested raw scale, preserving the trap's negative expected value. VTE ablation uses the actual engine option `vte_lookahead = false` and disables spiking VTE and its gains. The `integrated_default.toml` and `vte_referee.toml` files on the #50 baseline are identical, so those two entries are a duplicate preset comparison rather than independent configurations.

The requested spatial obstacle coordinates did not produce the stated 12-step detour on a 5×5 cardinal grid. The suite keeps the upper-route blocks at `(1,3)` and `(2,3)` and adds visible barriers at `(0,2)`, `(1,0)`, `(3,1)` and `(4,3)`, giving checked shortest-path lengths of 8, 12 and 8 across the baseline, detour and shortcut phases. The engine is not given the path lengths or route; the shortest-path calculation is used only to validate and report the environment. This geometry adjustment is a limitation when interpreting results against the originally described `(4,0)` outer wall.

**Verification.** `cargo test` passed all unit, integration and doc tests. `.venv/bin/python -m unittest discover -s tests` passed all 292 tests, including six new cognitive-suite tests. `git diff --check` passed. The runner was smoke-tested on one seed for all three candidates before the 12-seed run.

**Twelve-seed results.** Seeds 17, 29, 47, 59, 61, 67, 71, 79, 83, 89, 97 and 101. Risk-choice metrics are frozen probe rates; net reward is the mean raw total across training and probes. Causal metrics are frozen probe rates, with safe-pace rate conditional on entering. Grid goal rates are frozen probe success fractions; shortcut adoption is the fraction of Phase 3 probes that reached the goal in exactly 8 steps. Mean steps pools successful probes across phases.

| Candidate | Safe choice | Reversal safe | Net reward | Step 0 enter | Step 1 safe pace | Chain success | Baseline goal | Detour goal | Shortcut adoption | Mean steps to goal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `integrated_default` | 1.000 | 1.000 | 119.188 | 0.414 | 0.750 | 0.414 | 0.083 | 0.000 | 0.000 | 17.785 |
| `vte_referee` | 1.000 | 1.000 | 119.188 | 0.414 | 0.750 | 0.414 | 0.083 | 0.000 | 0.000 | 17.785 |
| `no_vte_ablation` | 1.000 | 1.000 | 119.188 | 0.506 | 0.917 | 0.506 | 0.128 | 0.000 | 0.000 | 20.875 |

**Interpretation.** All three variants selected the steady arm on every frozen risk probe, including after reversal. This suite did not show a measurable VTE effect on those one-state bandit choices; total reward was also equal across candidates. On the delayed chain, the VTE-disabled ablation had higher Step 0 entry and conditional Step 1 safe-pace rates, increasing joint chain success from 0.414 to 0.506. This does not support a claim that VTE improved causal attribution here. In the grid task, no candidate succeeded in the detour probes or took the exact 8-step shortcut. The VTE variants had an 8.3% baseline goal rate, versus 12.8% with VTE disabled; among successful probes pooled over phases, VTE variants used fewer steps on average (17.785 versus 20.875), but shortcut adoption remained zero. These low success rates and the adjusted maze geometry limit conclusions about spatial planning.

**Artifact:** [12-seed cognitive suite](results/exp59_cognitive_suite.jsonl).

## #62: Spatial Map Calibration and Two-Step VTE Rollout

**Question.** Does neutral movement feedback plus longer exposure let the continuous 2D benchmark measure route learning cleanly, and does a confidence-gated two-step VTE rollout improve delayed causal choices without harming the generalization suite?

**Changes and controls.** `SpatialDetour` now gives `0.0` on non-goal moves and runs 250 attempts in each of the baseline, detour and shortcut phases, followed by 20 frozen probes per phase. The observable cardinal-grid shortest paths remain 8 → 12 → 8. The environmental shortest-path calculation is evaluation only; action choice remains with the brain. Added `vte_rollout_depth` (engine default 1, range 1–12) as a cap on the existing adaptive rollout, bounded by `vte_max_depth`. A depth-2 backup is discounted by 0.95 and accepted only after the downstream forward-model precision and change gates pass. Rust tests verify a learned two-step chain backs up value at depth 2 while depth 1 and an uncertain downstream prediction do not.

**Verification.** `cargo test` passed all Rust unit, integration and doc tests. `.venv/bin/python -m unittest discover -s tests` passed all 294 tests. `git diff --check` passed. The Rust implementation is a general learned-forward-model mechanism. The calibration changes only the task's movement reward and exposure budget; probes are frozen copies and do not train the measured brain.

**Twelve-seed Cognitive Suite.** Seeds 17, 29, 47, 59, 61, 67, 71, 79, 83, 89, 97 and 101. Rates are means across seeds. Risk choice and all other reported rates are frozen probes; safe pace is conditional on entering. Spatial mean steps pools successful frozen probes across phases.

| Candidate | Safe choice | Reversal safe | Net reward | Step 0 enter | Step 1 safe pace | Chain success | Baseline goal | Detour goal | Shortcut adoption | Mean steps to goal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `integrated_default` (depth 1) | 1.000 | 1.000 | 119.188 | 0.372 | 0.667 | 0.372 | 0.088 | 0.000 | 0.000 | 17.599 |
| `vte_depth_2` | 1.000 | 1.000 | 119.188 | 0.414 | 0.750 | 0.414 | 0.046 | 0.000 | 0.000 | 17.759 |

Depth 2 improved Step 0 entry and chain success by 0.042, with no change in risk-reward results. It did not improve detour completion or shortcut adoption: both stayed at zero. Baseline goal rate fell from 0.088 to 0.046, and pooled mean steps rose slightly. The spatial task therefore still does not demonstrate route or shortcut learning despite the calibration.

**Four-seed Generalization screen.** Seeds 17, 29, 47 and 59. Values are tournament means; dungeon shows acquisition and Red-after-Blue retention.

| Candidate | Seq speed | Seq retention | Dungeon acquisition | Red after Blue | Doors | Signaling | Uncued | Cued | Geo. mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `integrated_default` | 0.822 | 0.938 | 0.829 | 0.417 | 0.979 | 0.732 | 56.0 | 113.8 | 0.836 |
| `vte_depth_2` | 0.822 | 0.938 | 0.908 | 0.575 | 0.979 | 0.732 | 56.0 | 113.8 | 0.865 |

**Twelve-seed Generalization confirmation.** Same 12 seeds as the Cognitive Suite; tournament metrics are raw means except normalized aggregates.

| Metric | `integrated_default` (depth 1) | `vte_depth_2` | Change |
| --- | ---: | ---: | ---: |
| Sequential stability speed | 0.7904 | 0.7904 | 0.0000 |
| Sequential stability retention | 0.9421 | 0.9421 | 0.0000 |
| Dungeon acquisition | 0.8556 | 0.9014 | +0.0458 |
| Dungeon Red-after-Blue retention | 0.4583 | 0.5944 | +0.1361 |
| Doors adaptation | 0.9045 | 0.9045 | 0.0000 |
| Signaling adaptation | 0.7806 | 0.7806 | 0.0000 |
| Uncued Foraging net | 48.1 | 48.1 | 0.0 |
| Cued Foraging net | 98.4 | 98.4 | 0.0 |
| Mean normalized score | 0.8431 | 0.8592 | +0.0161 |
| Geometric mean normalized | 0.832285 | **0.846893** | **+0.014608** |
| Worst normalized metric | 0.580729 (sequential speed) | 0.580729 (sequential speed) | 0.000000 |

The measured depth-1 control's geometric mean is 0.832285 in this rerun, below the historical #50 reference 0.841557 supplied for the promotion rule. Depth 2 exceeds that historical threshold and the measured control, improves both Dungeon metrics, and matches both Foraging scores. Combined with the Cognitive Suite's delayed-chain improvement, this meets the stated promotion rule. `vte_rollout_depth = 2` is promoted in `integrated_default.toml`, `vte_referee.toml`, `autonomous_continuous.toml` and the Python VTE referee options; the engine's general default remains 1 so other configurations are unchanged. Engine regression and post-promotion tests are run as part of this experiment.

**Artifacts:** [12-seed cognitive suite](results/exp62_cognitive_suite.jsonl), [four-seed screen](results/exp62_tournament_screen.jsonl), [12-seed confirmation](results/exp62_tournament_confirm.jsonl).

## #69 Smart Dendritic Branches

**Question and mechanism.** Can a general reward-memory mechanism preserve consolidated stable traces from a prior regime while adapting after surprising negative prediction errors or sensory stalls? `dendritic_branches` defaults to 1 (the #62 scalar path) and accepts 1–8. With multiple branches, a brain-wide regime-belief vector is attracted toward its current dominant component at 0.995 per tick. A negative prediction error below -0.35 or an internal sensory stall moves up to `0.45 × magnitude` from the dominant component to the least-believed alternative; ties prefer an experienced alternative. Training may recruit an unused compartment, while frozen recall can select only an experienced one. Episode starts preserve belief; explicit activity and context resets return it to branch 0 while retaining compartment weights.

Reward-plastic synapses lazily allocate stable strength compartments. Neural transmission and reward-value readout use their belief-weighted sum. Positive consolidation and negative reconsolidation update each compartment in proportion to current belief. The shared labile and fast traces remain shared. The mechanism reads only neural prediction errors, internal sensory overlap and learned branch usage; it has no task or environment labels.

**Verification.** Rust tests confirm a one-branch action, topology and weight fingerprint identical to #62 (`c4991a0`), compartment-specific weakening under a negative update, frozen regime switching on a single strong prediction failure, episode belief preservation, and explicit reset behavior retaining learned compartment weights. `cargo test` and `.venv/bin/python -m unittest discover -s tests` passed (294 Python tests). The synthetic reward-circuit test isolates branch allocation and is an architectural control, not evidence of environment-level learning.

**Four-seed Generalization screen.** Seeds 17, 29, 47 and 59; fixed `PYTHONHASHSEED=0`; each candidate ran on the same unchanged benchmark protocols. Dungeon acquisition is the mean of frozen Red-after-Red and Blue-after-Blue panels; Red-after-Blue is shown as successes out of 120.

| Candidate | Sequential speed | Sequential retention | Dungeon acquisition | Red-after-Blue | Doors changed | Signaling revised | Foraging uncued | Foraging cued | Geo. mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| #62 `integrated_default` | 0.8218 | 0.9385 | 0.9083 | 69/120 (0.5750) | 0.9792 | 0.7324 | 56.00 | 113.75 | 0.864978 |
| `dendritic_2` | 0.8042 | 0.9507 | 0.8583 | 80/120 (0.6667) | 1.0000 | 0.8262 | 52.25 | 109.50 | 0.876472 |
| `dendritic_3` | 0.7969 | 0.9453 | 0.8917 | 91/120 (0.7583) | 1.0000 | 0.7871 | 47.25 | 109.75 | 0.866288 |

Both candidates improved Red-after-Blue retention and exceeded the screen geometric-mean reference. Neither preserved Foraging: both uncued and cued net reward declined for both candidates. `dendritic_2` also lowered Dungeon acquisition by 0.0500; `dendritic_3` lowered it by 0.0167 and lost two Red-after-Red successes (118/120 versus 120/120). Sequential speed declined in both arms. Doors and Signaling improved. Since neither candidate met the Foraging gate, the conditional 12-seed confirmation and Cognitive Suite were not run. No defaults or presets were promoted, and engine regression was not run.

The screen supports improved retention alongside a broader learning cost, not a general improvement. The shared labile/fast traces and brain-wide belief may couple learning across otherwise unrelated environments; the screen does not identify which causes the Foraging and Sequential declines. A follow-up should test whether local or context-dependent branch belief can preserve the Dungeon retention effect without reducing unrelated acquisition.

**Artifact:** [fixed-seed four-candidate screen](results/exp69_screen.jsonl). Confirmation and Cognitive Suite artifacts were not created because the prespecified screen gate failed.

## #72 — Competence-Gated Coherent Dendritic Branches

**Base checkpoint.** Branched directly from #69 commit `cab2d66`, retaining its RewardSystem-level global regime belief and O(1) per-tick relaxation. The release-build `integrated_default` Dungeon seed-17 run completed in 25.6 seconds, consistent with the saved #69 runtime of 47.0 seconds.

**Mechanism.** Added `dendritic_competence_threshold` (default `0.0`, valid range `[0, 1]`). During learning, a negative prediction error or stall can switch the global regime only after global competence reaches the threshold, unless a secondary branch has already been recruited during the current lifetime. Frozen recall still switches toward experienced branches without the competence gate. The threshold-zero path preserves #69 behavior. Rust tests cover early-error blocking, competence-enabled recruitment, frozen recall, and one-branch behavior. No per-node tick scan was introduced.

**Four-seed Generalization screen.** Seeds 17, 29, 47 and 59; 2,048 sequential trials per order and 1,024 Dungeon episodes per phase.

| Candidate | Sequential speed | Sequential retention | Dungeon acquisition | Red after Blue | Doors | Signaling | Foraging uncued / cued | Geo. mean norm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `integrated_default` (#62 control) | 0.8218 | 0.9385 | 0.9083 | 0.5750 | 0.9792 | 0.7324 | 56.00 / 113.75 | 0.864978 |
| `comp_dendritic_2` | 0.7871 | 0.9434 | 0.8583 | 0.5000 | 1.0000 | 0.7734 | 52.00 / 112.25 | 0.857891 |
| `comp_dendritic_3` | 0.8115 | 0.9204 | 0.8333 | 0.6000 | 1.0000 | 0.8379 | 52.50 / 101.75 | **0.870584** |

`comp_dendritic_3` beat the control's screen geometric mean and Red-after-Blue score, and improved Doors and Signaling. However, Dungeon acquisition fell below 0.900 and Foraging fell below 55.0 / 112.0. `comp_dendritic_2` missed the geo-mean gate and also regressed in acquisition and uncued Foraging.

**Confirmation and promotion decision.** Neither candidate met all screen safeguards, so the 12-seed tournament and Cognitive Suite were skipped. Nothing was promoted. The three-branch result is a promising retention signal accompanied by acquisition and Foraging costs; the current evidence does not establish generalization.

**Artifact:** [four-seed screen](results/exp72_screen.jsonl). Confirmation and Cognitive Suite artifacts were not generated because the prespecified gate failed.

## #73 — Belief-Synced Branch Readouts and Active-Contact Regime Guard

**Base checkpoint.** Branched from #72 commit `87b3b03` (`exp72-competence-gated-dendritic`) onto `exp73-belief-consolidation-fix`.

**Audit of the suspected consolidation bug.** The hypothesis was that `Synapse::stable` summed all branches, blocking Branch 1 consolidation whenever Branch 0 was strong and mixing Red and Blue strengths in the critic. The code did not support that hypothesis. `Synapse::consolidate_branches` already set `stable = stable_for_belief(belief)` and moved each branch toward the labile trace against its own value. `Lattice::consolidate_reward_contact` checked its early-return condition against the belief-weighted readout. The critic (`RewardSystem::value_of`), spike transmission (`transmitted_weight_at`) and motor readout all use `weight_for_belief`. The only inconsistency was that the cached scalar `stable` and `weight` fields stayed at the previous belief until the contact was next touched. With `integrated_default`, no behaviour-relevant code reads those scalars while branches are enabled; cue-triggered replay reads them but is disabled. This could not have caused the #69/#72 results.

**Mechanism changes.**
- *Readout sync:* when the regime belief changes, `RewardSystem::sync_branch_readouts` updates the cached `stable` and `weight` of contacts that are still tagged. This affects consistency and instrumentation only; consolidation was already branch-correct and is unchanged.
- *Active-contact guard (replaces #72's recruitment bypass):* when `dendritic_competence_threshold > 0` during learning, a negative prediction error or sensory stall can shift the regime only if:
  - global competence has reached the threshold; and
  - a currently tagged motor contact already has belief-weighted stable strength ≥ 0.20. This check is waived once belief in Branch 0 falls below 0.5.

  The guard reads local consolidation state on the contradicted decision plus the broadly distributed competence signal. It contains no task-specific information. The 0.20 mastery level is a fixed constant and was not tuned. Frozen recall is still not gated.

Branching stays opt-in. New Rust tests check that:
- after Branch 0 reaches 0.55 and belief moves to Branch 1, the scalar readouts show Branch 1's 0.0, and two consolidations write 0.18 and then 0.279 into Branch 1 without changing Branch 0;
- a fresh tagged contact does not recruit a regime at competence 0.80, while the same contact at stable 0.30 does.

The #72 gate test now tags its contact, and the frozen-switch test now checks stored traces instead of the cached weight. `cargo test`, 295 Python tests, `git diff --check` and every `experiments.engine_regression` scenario passed. The screen's `integrated_default` control reproduced #62/#72 exactly (geo mean 0.8649777429815745, identical per-seed values), so the single-branch path is bit-identical.

**Four-seed Generalization screen.** Seeds 17, 29, 47 and 59; 2,048 sequential trials per order and 1,024 Dungeon episodes per phase.

| Candidate | Sequential speed | Sequential retention | Dungeon acquisition | Red after Blue | Doors | Signaling | Foraging uncued / cued | Geo. mean norm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `integrated_default` (#62 control) | 0.8218 | 0.9385 | 0.9083 | 0.5750 | 0.9792 | 0.7324 | 56.00 / 113.75 | 0.864978 |
| #72 `comp_dendritic_3` (reference) | 0.8115 | 0.9204 | 0.8333 | 0.6000 | 1.0000 | 0.8379 | 52.50 / 101.75 | 0.870584 |
| `dendritic_2_fixed` | 0.7710 | 0.9512 | 0.8292 | 0.6500 | 1.0000 | 0.6191 | 51.25 / 106.50 | 0.813218 |
| `dendritic_3_fixed` | 0.8154 | 0.9458 | 0.8417 | **0.7750** | 1.0000 | 0.7988 | 57.00 / 97.75 | **0.874322** |

`dendritic_3_fixed` had the highest screen geometric mean of any dendritic variant so far. Red-after-Blue rose from 0.575 to 0.775, reaching at least 0.667 on all four seeds, compared with 0.367 for the control on seed 47. Sequential retention, uncued Foraging, Doors and Signaling also met or exceeded the control. Dungeon acquisition remained about 0.07 below the control, as in #69/#72. Cued Foraging fell to 97.75, mainly because seed 17 scored 57 against the control's 86. `dendritic_2_fixed` regressed Signaling and Sequential speed and missed the geometric-mean gate.

**Confirmation and promotion decision.** The prespecified screen gate required a geometric mean above 0.864978, Foraging of at least 55.0 / 112.0, and Dungeon acquisition of at least 0.900. `dendritic_3_fixed` passed the geometric mean and uncued Foraging, but failed Dungeon acquisition (0.842) and cued Foraging (97.75). `dendritic_2_fixed` failed several conditions. The 12-seed confirmation and the 12-seed Cognitive Suite were therefore not run, nothing was promoted, and `experiments.engine_regression` was run only as a correctness check.

**Neural vs. external.** Regime belief is a single brain-wide scalar vector inside `RewardSystem`. It is not inferred from task identity, and the environment cannot see or set it. The guard depends only on synaptic consolidation and reward history. Episode boundaries still do not reset belief. The fixed constants (threshold 0.20, mastery level 0.20, shift size) are design choices, not learned values.

**Interpretation.** Requiring a mastered contact before recruitment seems to reduce false recruitment in three-branch mode. Red-after-Blue retention improved further, and Sequential retention and Signaling did not regress. This is a four-seed result and does not show generalisation. The acquisition cost persists across #69, #72 and #73, which suggests it does not come from when regimes switch. The cause is more likely the extra branches themselves: each new branch starts from zero stable strength, and the labile and fast traces are shared. The cued-Foraging drop rests mostly on one seed and needs more seeds before it can be attributed to the mechanism.

**Artifact:** [four-seed screen](results/exp73_screen.jsonl). Confirmation and Cognitive Suite artifacts were not generated because the prespecified gate failed.

## #74 — Warm-Started Dendritic Branch Recruitment

**Base checkpoint.** Committed #73 as `7bdae38` on `exp73-belief-consolidation-fix`, then branched `exp74-warm-dendritic-recruitment` from it.

**Hypothesis tested.** #73 attributed the lost Dungeon acquisition (0.908 → 0.842) to newly recruited branches (`b ≥ 1`) starting at zero stable strength, which would discard shared habits such as `courtyard → take → east → open` after a regime switch.

**Mechanism.** Added `dendritic_warm_start` (opt-in, default `false`, so #73 behaviour is unchanged). In `RewardSystem::shift_regime_if_allowed`:
- before the shift, record which branches have zero `branch_usage`;
- after the shift, for each branch that has just been recruited, copy each plastic reward contact's pre-shift belief-weighted readout into the new branch: `stable_branches[new_b] = stable_for_belief(prev_belief)`;
- then re-sync the cached readouts.

The copy happens once per branch per lifetime, is local to each synapse, and is triggered only by the brain's own regime signal. Contacts that do not yet have a branch vector are skipped, because lazy initialisation already fills every branch from their scalar `stable`.

**Verification.**
- New Rust test `warm_started_branch_inherits_consolidation_and_diverges_only_where_contradicted`:
  - Cold control: Branch 1 starts at 0.
  - Warm start: Branch 1 starts at 0.50 on the shared contact and 0.40 on the contradicted contact.
  - With belief on Branch 1 and repeated negative error on the contradicted contact, its Branch 1 value falls to ≤ 0.15 while Branch 0 stays at 0.40. The shared contact stays at 0.50 on both branches.
- Python round-trip and validation test for the new option.
- `cargo test`, the Python unittests, `git diff --check` and all `experiments.engine_regression` scenarios pass.
- The screen's `integrated_default` control reproduced #62 exactly (geo mean 0.8649777429815745, seed for seed).

**Four-seed Generalization screen.** Seeds 17, 29, 47 and 59; 2,048 sequential trials per order and 1,024 Dungeon episodes per phase.

| Candidate | Sequential speed | Sequential retention | Dungeon acquisition | Red after Blue | Doors | Signaling | Foraging uncued / cued | Geo. mean norm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `integrated_default` (#62 control) | 0.8218 | 0.9385 | 0.9083 | 0.5750 | 0.9792 | 0.7324 | 56.00 / 113.75 | **0.864978** |
| #73 `dendritic_3_fixed` (reference) | 0.8154 | 0.9458 | 0.8417 | **0.7750** | 1.0000 | 0.7988 | 57.00 / 97.75 | 0.874322 |
| `dendritic_2_warm` | 0.7764 | 0.9238 | 0.8417 | 0.6667 | 1.0000 | 0.7285 | 51.25 / 99.50 | 0.837102 |
| `dendritic_3_warm` | 0.7812 | 0.9443 | 0.8542 | 0.6917 | 1.0000 | 0.7285 | 55.25 / 102.75 | 0.847546 |

Per seed, `dendritic_3_warm` scored:
- Red-after-Blue: 0.900, 0.733, 0.833 and 0.300. Seed 59 fell from 0.667 under #73 fixed to 0.300.
- Cued Foraging: 84, 157, 96 and 74.

**Gate decision.** Both candidates failed the screen gate: geo mean ≤ 0.864978, acquisition < 0.900 and cued Foraging < 112. The 12-seed confirmation and 12-seed Cognitive Suite were not run, and nothing was promoted.

**Diagnostic: where acquisition is lost.** Dungeon acquisition is (Red-after-Red + Blue-after-Blue) / 60, so I split it by panel:
- Red-after-Red was 30/30 on all four seeds for the control, every #73 candidate and every #74 candidate (one exception: #73 `dendritic_2_fixed` seed 47, 29/30). Red habits are not lost.
- The whole shortfall is in the Blue-after-Blue panel. Every branched variant was pinned at about 20/30 (for example 20, 20, 20, 20 for `dendritic_3_fixed`), while the control scored 29, 24, 20 and 25.
- A rerun of seed 47 split by start room showed a Blue-after-Blue courtyard score of 0/10 for all three conditions (control, `dendritic_3_fixed`, `dendritic_3_warm`), with 10/10 from both Blue-side starts. On the other seeds, a score of exactly 20/30 suggests that the branched variants lose one entire start room, most likely the courtyard. That was not checked room by room.
- Branches are recruited during Red training, before any contradicting evidence. After Red, branch usage was about 43k / 7k / 6k and belief favoured Branch 1 (0.60 fixed, 0.49 warm). The #73 active-contact guard therefore does not stop recruitment in a stationary task, because high-competence contacts produce occasional large negative errors.

**Neural vs. external.** Warm start is a local synaptic copy triggered by the brain-internal regime signal. It uses no task identity and no hidden environment state, and the environment cannot trigger it. The constants are design choices, not learned values.

**Interpretation.** The hypothesis is refuted. Warm start raised acquisition only slightly (0.842 → 0.854), lowered Red-after-Blue (0.775 → 0.692) and lowered Sequential speed and Signaling. This is consistent with warm-started branches carrying Red habits into the Blue branch and weakening separation. The persistent acquisition cost is not loss of shared Red habits. It is a failure to learn the Blue-phase courtyard route that conflicts with Red, together with spurious recruitment during stationary Red training. These are four-seed observations only.

**Artifact:** [four-seed screen](results/exp74_screen.jsonl). Confirmation and Cognitive Suite artifacts were not generated because the prespecified gate failed.

## #75 — Volatility-Gated Dendritic Regime Switching

**Base checkpoint.** #74 was archived as `85eb741` on `exp74-warm-dendritic-recruitment`. `exp75-volatility-gated-dendritic` was branched from #73 `7bdae38`, so branches still start cold; #74 showed that warm starts carry Red habits into Blue. Only #74's documentation and screen artifact were carried forward, not its warm-start code.

**Hypothesis tested.** #74 found that branches are recruited during stationary Red training. The hypothesis was that isolated exploratory errors cause this, and that requiring sustained outcome volatility (fast minus slow surprise, the signal behind `stable_writes_paused`) would keep Red on Branch 0 and leave later branches for Blue.

**Mechanism.** Added opt-in `dendritic_require_volatility` (default `false`). During learning, it adds one more condition to #73's competence and active-contact checks before a regime can shift on a negative error or stall: either `stable_writes_paused` is set, or `volatility() > 0.15`, the same level that pauses stable writes. Frozen recall is not gated. Volatility is read before the current outcome updates the surprise traces, so one error cannot open the gate by itself. Because the fast trace moves 0.2 per outcome and the slow trace 0.02, a single error of magnitude 1 can raise volatility to about 0.16, so a second surprise straight afterwards counts as sustained. Surprise traces persist across `start_episode`.

**Verification.** Three Rust unit tests in `engine/src/neuromodulation/reward.rs` (`#[cfg(test)] mod tests`):
- `isolated_error_in_a_stationary_stream_does_not_recruit_when_volatility_is_required`:
  - Without the gate, an isolated −1 error recruits Branch 1.
  - With the gate and fast and slow surprise matched, the same error does not, and `branch_usage[1]` stays 0.
  - Frozen recall still switches with the gate on.
- `sustained_volatility_recruits_a_cold_branch_that_then_stays_put`:
  - The first error is blocked; the next one, with volatility above 0.15, recruits Branch 1, whose `stable_branches[1]` starts at 0.0.
  - Once volatility settles below 0.05, an isolated error no longer moves the belief.
  - Consolidation then writes mainly into Branch 1.
- `single_branch_ignores_the_volatility_requirement`: with `dendritic_branches = 1`, a mixed stream of surprises, rewards and a stall leaves belief, usage, prediction, volatility and the contact's stable, labile, weight and branch traces bit-identical with the flag on or off.
- A Python round-trip and validation test for the new option.
- `cargo test` (142 Rust tests), the Python unittests (296), every `experiments.engine_regression` scenario and `git diff --check` pass.
- The screen's `integrated_default` control reproduced #62 (`c4991a0`) exactly (geo mean 0.8649777429815745, seed for seed), so the default single-branch path is bit-identical end to end.

**Four-seed Generalization screen.** Seeds 17, 29, 47 and 59; 2,048 sequential trials per order and 1,024 Dungeon episodes per phase.

| Candidate | Sequential speed | Sequential retention | Dungeon acquisition | Red after Blue | Doors | Signaling | Foraging uncued / cued | Geo. mean norm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `integrated_default` (#62 control) | 0.8218 | 0.9385 | **0.9083** | 0.5750 | 0.9792 | 0.7324 | **56.00 / 113.75** | 0.864978 |
| #73 `dendritic_3_fixed` (reference) | 0.8154 | 0.9458 | 0.8417 | 0.7750 | 1.0000 | 0.7988 | 57.00 / 97.75 | 0.874322 |
| `vol_dendritic_2` | 0.8237 | 0.9341 | 0.8417 | 0.6583 | 1.0000 | 0.7656 | 49.75 / 93.75 | 0.863599 |
| `vol_dendritic_3` | **0.8281** | 0.9443 | 0.8667 | **0.7833** | 1.0000 | 0.7832 | 49.75 / 94.75 | **0.874420** |

Per seed, `vol_dendritic_3` scored:
- Red-after-Red: 30/30 on all four seeds.
- Blue-after-Blue: 22, 26, 20 and 20 (control 29, 24, 20, 25).
- Red-after-Blue: 28, 23, 22 and 21 out of 30, so at least 0.70 on every seed.
- Uncued Foraging: 36, 50, 57 and 56 (control 45, 56, 54, 69).
- Cued Foraging: 51, 163, 101 and 64 (control 86, 167, 95, 107).

Uncued Foraging was identical seed for seed for the two- and three-branch variants.

**`branch_usage` diagnostic.** These replays use the screen protocol and reproduce its panel scores.

| Run | After Red: usage / belief | After Blue: usage / belief | Blue-after-Blue by start (courtyard, hallway, garden) |
| --- | --- | --- | --- |
| #73 `dendritic_3_fixed` s47 | 43k / 7k / 6k; 0.20 / 0.60 / 0.20 | 54k / 34k / 12k; 0.25 / 0.27 / 0.48 | 0 / 10 / 10 |
| `vol_dendritic_3` s47 | 44k / 14k / 7k; 0.52 / 0.30 / 0.19 | 74k / 15k / 35k; 1.00 / 0.00 / 0.00 | 0 / 10 / 10 |
| #73 `dendritic_3_fixed` s17 | 60k / 4k / 3k; 0.17 / 0.30 / 0.53 | 67k / 29k / 11k; 0.30 / 0.22 / 0.47 | 3 / 10 / 9 |
| `vol_dendritic_3` s17 | 60k / 5k / 9k; 0.60 / 0.19 / 0.21 | 89k / 17k / 19k; 0.08 / 0.82 / 0.10 | 2 / 10 / 10 |
| `vol_dendritic_2` s47 | 48k / 20k; 0.70 / 0.30 | 84k / 49k; 0.98 / 0.02 | 0 / 10 / 10 |

The prediction that Red would stay about 100% on Branch 0 was **not** met. The volatility gate recruited secondary branches during Red training at least as much as #73 did. A 128-episode chunked trace of seed 47 shows why. Chunking changes the environment seed stream, so this is approximate. During stationary Red training, uncertainty pauses fired on 24–86 of every 128 outcomes, and still on 24–44 after competence exceeded 0.5. Both #73 and #75 first recruited between episodes 384 and 512, as competence crossed 0.20. Late in Blue the pause rate fell to 4–7 of 128. Red outcomes in this Dungeon remain volatile at the 0.15 threshold throughout training, so sustained volatility does not separate stationary noise from a real rule change here. The Blue courtyard start (0–3 of 10) still fails in every condition, including the control on seed 47.

**Gate decision.** `vol_dendritic_3` passed the geo-mean gate (0.874420 > 0.864978) but failed Dungeon acquisition (0.8667 < 0.900) and both Foraging safeguards (49.75 < 55.0; 94.75 < 112.0). `vol_dendritic_2` failed every gate. The 12-seed confirmation and 12-seed Cognitive Suite were not run, and nothing was promoted.

**Neural vs. external.** The gate reads two brain-internal leaky surprise integrators and the existing pause flag. It uses no task identity or hidden environment state, and the environment cannot set it. The 0.15 threshold was taken from the existing pause threshold, not tuned.

**Interpretation.** The mechanism works as specified in unit tests but is refuted as a fix for spurious recruitment in Dungeon. In this task, Red outcome volatility does not stay below 0.15 once the task is learnt. Red-after-Blue retention (0.783) and sequential speed matched or slightly exceeded #73, but the Blue courtyard deficit and the Foraging cost remain. Seed 17 accounts for most of the Foraging drop. The common factor in #69–#75 is that the brain cannot tell its own noisy competence in a stationary task from a rule change using scalar surprise statistics. These are four-seed results.

**Artifact:** [four-seed screen](results/exp75_screen.jsonl). Confirmation and Cognitive Suite artifacts were not generated because the prespecified gate failed.

## #76 — Single-Branch Conjunction-Cell Contacts in `vol_dendritic_3`

**Base checkpoint.** Committed #75 as `d34ca85` on `exp75-volatility-gated-dendritic`, then branched `exp76-vol-dendritic-conjunction-preserve` from it.

**Hypothesis tested.** `vol_dendritic_3` missed promotion mainly on Foraging (56.00 → 49.75 uncued, 113.75 → 94.75 cued). The hypothesis was that cued Foraging relies on error-grown `Kind::Conjunction` cells (species × seasonal cue), whose inputs already carry the season. Splitting their contacts across regime branches would then hide earlier seasons' learning whenever belief moved. Dungeon's lock rule is not observable, so its regime split should rely on the other contacts.

**Mechanism.** Added `dendritic_exclude_conjunctions` (opt-in, default `false`; #75 is unchanged when off). The new predicate `RewardSystem::branches_source(kind)` returns false for conjunction sources when the flag is on. When it does:
- the contact never receives a `stable_branches` vector, in either `change`/`soft_update` or `Lattice::consolidate_reward_contact`;
- it is updated, consolidated and contradicted through the existing scalar path;
- it is read out at its full scalar `stable` under any belief, because the belief-weighted readouts already fall back to the scalar when no branch vector exists;
- it is ignored by `max_active_stable`, so it cannot open the #73 active-contact recruitment guard.

All other plastic reward sources keep #75's branching unchanged.

**Verification.**
- Two Rust unit tests in `engine/src/neuromodulation/reward.rs`, using three branches and an Associative source and a Conjunction source that both drive the same motor:
  - `excluded_conjunction_contacts_stay_single_branch_across_regime_shifts`:
    - The Associative contact gains three compartments; the Conjunction contact keeps an empty `stable_branches`.
    - After belief moves to the untrained Branch 1, the Conjunction contact still transmits its full stable weight. The Associative contact transmits 0.
    - Further consolidation writes the Conjunction contact's scalar trace and only Branch 1 of the Associative contact.
    - With the flag off, the Conjunction contact is compartmentalised.
  - `excluded_conjunction_mastery_does_not_open_the_recruitment_guard`: a consolidated Conjunction contact (stable 0.50) opens the guard and recruits a branch when branched, and does not when excluded.
- Disabling the exclusion made both tests fail.
- `cargo test` (144), the Python unittests (297, including a round-trip and validation test for the new option), every `experiments.engine_regression` scenario and `git diff --check` pass.
- The screen's `integrated_default` control reproduced #62 (`c4991a0`) exactly (geo mean 0.8649777429815745, seed for seed).

**Four-seed Generalization screen.** Seeds 17, 29, 47 and 59; 2,048 sequential trials per order and 1,024 Dungeon episodes per phase.

| Candidate | Sequential speed | Sequential retention | Dungeon acquisition | Red after Blue | Doors | Signaling | Foraging uncued / cued | Geo. mean norm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `integrated_default` (#62 control) | 0.8218 | 0.9385 | **0.9083** | 0.5750 | 0.9792 | 0.7324 | **56.00 / 113.75** | 0.864978 |
| `vol_dendritic_3` (#75) | **0.8281** | **0.9443** | 0.8667 | **0.7833** | 1.0000 | **0.7832** | 49.75 / 94.75 | **0.874420** |
| `vol_dendritic_3_conj` | 0.7822 | 0.9385 | 0.8250 | 0.3667 | 1.0000 | 0.7539 | 52.25 / 94.75 | 0.814544 |

Per-seed Red-after-Blue for `vol_dendritic_3_conj` was 0.800, 0.467, 0.000 and 0.200, against 0.933, 0.767, 0.733 and 0.700 for #75. Cued Foraging was 62, 158, 95 and 64, against 51, 163, 101 and 64. The identical 94.75 mean is a coincidence. Uncued Foraging improved only on seed 59 (56 → 66). Signaling was identical to #75 on seeds 17, 29 and 47.

**Gate decision.** `vol_dendritic_3_conj` failed the screen gate: geo mean 0.814544 ≤ 0.864978, cued Foraging did not improve over #75, and acquisition 0.825 < 0.865. The 12-seed confirmation and 12-seed Cognitive Suite were not run, and nothing was promoted.

**Diagnostic: regime state on cued Foraging (seed 17, 15 seasons of 60 days).** This reproduces the tournament's protocol; season nets sum to 86, 51 and 62, matching the screen.

| Condition | Branch use over 15 seasons | Conjunction cells at end | Cued net |
| --- | --- | ---: | ---: |
| `integrated_default` | — (single branch) | 143 | 86 |
| `vol_dendritic_3` | Branch 0 for seasons 0–5; one switch to Branch 1 in season 6 (belief 0.85, then 1.00 from season 10); Branch 2 never used | 102 | 51 |
| `vol_dendritic_3_conj` | Branch 0 only; belief `[1, 0, 0]` throughout | 129 | 62 |

The premise did not hold. Belief does not rotate across branches each season; it switches once and stays. Excluding conjunction contacts removed recruitment entirely on this seed, yet cued Foraging recovered only from 51 to 62, against 86 for the control. Both branched runs diverge from the control from season 2, before any branch is recruited. Most of the Foraging gap is therefore not explained by compartmentalised conjunction contacts. It comes from some other effect of the multi-branch configuration, possibly the branch-path update arithmetic or dendritic stall handling, which was not isolated here.

**Diagnostic: regime state in Dungeon (seed 47).**

| Condition | After Red: usage / belief | After Blue: usage / belief | RaR / BaB / RaB (of 30) |
| --- | --- | --- | --- |
| `vol_dendritic_3` | 44k / 14k / 7k; 0.52 / 0.30 / 0.19 | 74k / 15k / 35k; 1.00 / 0.00 / 0.00 | 30 / 20 / 22 |
| `vol_dendritic_3_conj` | 74k / 0 / 0; 1.00 / 0 / 0 | 138k / 0.2 / 0.2; 1.00 / 0 / 0 | 29 / 20 / 0 |

With conjunction contacts excluded, stationary Red training stayed entirely on Branch 0, as #75 intended. However, Blue training then almost never recruited a branch, so Blue overwrote Branch 0 and Red-after-Blue fell to 0/30, below the single-branch control's 11/30. In #75, the mastered contacts that opened the recruitment guard were therefore mainly conjunction contacts. They drove both the spurious recruitment during Red and the useful recruitment during Blue. Other motor contacts rarely reached the 0.20 mastery level when the regime errors arrived. The Blue courtyard start still failed in both conditions (0/10).

**Neural vs. external.** The exclusion is a fixed, per-cell-type property of a general mechanism: contacts from conjunction cells keep a single stable trace. It uses no task identity or environment state, and the environment cannot set it. It is a design choice, not something the brain learned.

**Interpretation.** The hypothesis is refuted on both counts. Conjunction contacts are not responsible for most of the Foraging cost, and they are what makes regime recruitment work in Dungeon. The guard's mastery evidence came mainly from conjunction cells, so removing them stopped spurious and useful recruitment alike. This sharpens #75's conclusion: the current recruitment signal cannot separate a stationary task from a rule change. A different cell population does not fix that; it only moves the switch between "always" and "never". These are four-seed results on one or two diagnostic seeds.

**Artifact:** [four-seed screen](results/exp76_screen.jsonl). Confirmation and Cognitive Suite artifacts were not generated because the prespecified gate failed.

## #77 — Exact Branch 0 Equivalence via Lazy Dendritic Branch Allocation

**Base checkpoint.** Committed #76 as `85801ba` on `exp76-vol-dendritic-conjunction-preserve`, then branched `exp77-vol-dendritic-exact-branch0` from #75 `d34ca85`, so #76's `dendritic_exclude_conjunctions` is absent. Only #76's documentation and screen artifact were carried forward.

**Diagnosis.** A step-by-step comparison of `integrated_default` and #75 `vol_dendritic_3` on seed 17, cued-Foraging stream, found the cause:
- The first internal difference was on day 42, not in season 2: the lattice's `association_consolidations` counter (704 vs 717).
- In #75 the first branched update to a contact eagerly allocated `stable_branches = [s, s, s]`, while the belief was still `[1, 0, 0]`. From then on, branched updates rewrote `stable` from those compartments.
- Several scalar-only writers kept editing the scalar `stable` behind the compartments. These were the 64-tick `Node::consolidate_associations`, credit contradictions, cue replay and normalisation. Those writes were then lost or overwritten at the next branched update or readout sync. This changed which contacts counted as dirty, which changed counters, and eventually changed actions.

The `LABILE_LIMIT` clamp named in the brief was not the cause. The branched consolidation and reconsolidation paths already use the same bounds as the scalar ones. The only `LABILE_LIMIT` clamp is in `soft_update`'s release step, and it applies identically in both paths.

**Mechanism** (always on for `dendritic_branches > 1`; there is no flag):
- `RewardSystem` gains `branches_engaged`. It is set by the first actual change of `regime_belief` in `shift_regime_if_allowed`, and is then never cleared, because the compartments exist in the synapses.
- Until engagement, no contact is allocated compartments. Every update, consolidation, readout and transmission takes the exact scalar #62 arithmetic. `Synapse::weight_for_belief` now returns the cached scalar `weight` for unallocated contacts.
- On engagement, `engage_branches` splits every eligible plastic reward contact into `[stable, 0, …]`: the history goes to Branch 0 and the secondary branches start cold. Contacts first touched later are allocated the same way.
- Contacts that already carry compartments of the right length, such as those constructed by hand in tests, keep using them.

`dendritic_branches = 1` is unaffected. Because no flag protects #75's eager behaviour, `vol_dendritic_3` itself changes and #75's numbers are no longer reproducible on this branch.

**Verification.**
- Rust unit test `branch_zero_matches_the_scalar_trace_until_the_first_shift_then_splits_cold` (`engine/src/neuromodulation/reward.rs`):
  - A 1-branch and a 3-branch reward circuit receive the same stream of rewards, surprising errors and three `consolidate_reward_contact` calls.
  - Stable, labile, weight, contradictions and prediction stay bit-identical, and the 3-branch contact has no compartments.
  - A volatile, competent error then shifts belief: Branch 0 inherits the scalar history and Branches 1–2 are exactly 0.0.
- Python end-to-end test `test_dendritic_brain_matches_single_branch_until_its_first_regime_shift` (`tests/test_rust_engine.py`). It runs the tournament's cued-Foraging protocol for seed 17 for five 60-day seasons (300 learning days plus 120 frozen probe choices). Every action, the season reports, all counters and every node and synapse are bit-identical between `vol_dendritic_3` and `integrated_default`, and belief stays `[1, 0, 0]`. The Foraging environment lives in Python, so this whole-brain equivalence check is a Python test driving the Rust engine; the arithmetic-level check is the Rust test above.
- Mutation check: restoring eager allocation made both tests fail.
- The full 15-season seed-17 run is identical to the control (actions and every counter) through day 379, and diverges on day 380, the step of the first regime shift in season 6.
- `cargo test` (143), the Python unittests (297), every `experiments.engine_regression` scenario and `git diff --check` pass.
- The screen's `integrated_default` control reproduced #62 (`c4991a0`) exactly (geo mean 0.8649777429815745).

**Four-seed Generalization screen.** Seeds 17, 29, 47 and 59; 2,048 sequential trials per order and 1,024 Dungeon episodes per phase.

| Candidate | Sequential speed | Sequential retention | Dungeon acquisition | Red after Blue | Doors | Signaling | Foraging uncued / cued | Geo. mean norm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `integrated_default` (#62 control) | 0.8218 | **0.9385** | **0.9083** | 0.5750 | 0.9792 | **0.7324** | 56.00 / **113.75** | **0.864978** |
| #75 `vol_dendritic_3` (eager, reference) | 0.8281 | 0.9443 | 0.8667 | 0.7833 | 1.0000 | 0.7832 | 49.75 / 94.75 | 0.874420 |
| #77 `vol_dendritic_3` (lazy) | **0.8511** | 0.9316 | 0.9000 | **0.6750** | 0.9792 | 0.6953 | **57.50** / 107.50 | 0.863835 |

Per seed, lazy `vol_dendritic_3` against the control:

| Seed | RaR / BaB / RaB (of 30) | Uncued Foraging | Cued Foraging | Signaling (of 128) | Doors changed (of 48) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 17 | 30 / 30 / 18 (control 30 / 29 / 20) | 45 (45) | 46 (86) | 76 (76) | 44 (44) |
| 29 | 30 / 24 / 20 (30 / 24 / 19) | 56 (56) | 171 (167) | 96 (96) | 48 (48) |
| 47 | 30 / 21 / 17 (30 / 20 / 11) | 60 (54) | 95 (95) | 95 (95) | 48 (48) |
| 59 | 29 / 22 / 26 (30 / 25 / 19) | 69 (69) | 118 (107) | 89 (108) | 48 (48) |

Doors on every seed, and Signaling on three seeds, are now identical to the control. Those runs presumably never shift regime, so they no longer pay the eager-allocation cost that #75 paid; #75's 1.000 Doors and 0.783 Signaling gains are gone with it. Seed 17's cued Foraging remains the main loss: it is identical to the control for seasons 0–5, then nets 46 against 86 after its single switch to Branch 1 in season 6.

**`branch_usage` diagnostic (Dungeon, screen protocol).**

| Seed | After Red: usage / belief | After Blue: usage / belief | Blue-after-Blue courtyard | Red-after-Blue by start (courtyard / hallway / garden) |
| ---: | --- | --- | ---: | --- |
| 47 | 79.6k / 0.9k / 3.9k; 0.26 / 0.16 / 0.58 | 108k / 14k / 15k; 0.97 / 0.03 / 0.00 | 1/10 | 10 / 5 / 2 |
| 17 | 89.6k / 1.5k / 0.03k; 0.20 / 0.32 / 0.48 | 98k / 25k / 17k; 0.72 / 0.13 / 0.15 | 10/10 | 10 / 6 / 2 |

Red training now stays 94–98% on Branch 0 by usage, against #75's 44k / 14k / 7k on seed 47. Red still ends with its belief on a secondary branch, and Blue ends back on Branch 0, so Blue partly writes into Red's compartment. Red-after-Blue's hallway and garden starts fail. Seed 17's Blue courtyard now succeeds (10/10, against 2/10 in #75); seed 47's still fails.

**Gate decision.** Lazy `vol_dendritic_3` improved Foraging over #75 (57.50 / 107.50 > 49.75 / 94.75), and acquisition stays above 0.865. It missed the geo-mean gate by 0.001 (0.863835 ≤ 0.864978). The 12-seed confirmation and 12-seed Cognitive Suite were not run, and nothing was promoted.

**Neural vs. external.** The change is pure bookkeeping inside a general plasticity mechanism. Compartments are created when the brain's own belief first moves off Branch 0. It uses no task identity or environment state, and the environment cannot trigger it.

**Interpretation.**
- The engineering fix works. Until the first regime shift, a multi-branch brain is now the single-branch brain, bit for bit.
- Much of #75's advantage on Doors, Signaling and Red-after-Blue, and much of its Foraging cost, came from eager allocation. Eager allocation acted as an uncontrolled perturbation, and as a warm start (`[s, s, s]`) on every branch.
- With exact equivalence, the branch mechanism's real effect is mixed: better sequential speed, Foraging close to the control, modest Red-after-Blue gains (0.675 vs 0.575), and losses on one seed's cued Foraging and Signaling.
- Two limitations remain after engagement:
  - The scalar-only writers listed above still edit `stable` behind the compartments.
  - Recruitment still does not leave Blue on a branch that Red training did not use.

These are four-seed results.

**Artifact:** [four-seed screen](results/exp77_screen.jsonl). Confirmation and Cognitive Suite artifacts were not generated because the prespecified gate failed.

## #78 — Non-Circular Branch Recruitment and Belief-Synced Scalar Writes

**Base checkpoint.** Committed #77 as `a699f11` on `exp77-vol-dendritic-exact-branch0`, then branched `exp78-noncircular-dendritic-recruitment` from it.

**Diagnosis from #77.** Blue training ended with its belief back on Branch 0 (seed 47: 0.97; seed 17: 0.72). There were two causes:
- `shift_regime_on_surprise` chose its target by minimum `regime_belief`. Once belief had left Branch 0, Branch 0 had belief 0 and was picked again as the "least-believed alternative".
- After engagement, scalar-only writers still edited `stable` behind the compartments: association consolidation, normalisation and evidence depression, sequence learning, credit contradictions and cue replay.

**Mechanism** (always on for `dendritic_branches > 1`; there is no flag):
1. **Target selection** in `RewardSystem::shift_regime_on_surprise`. Further ties go to the lower index.
   - *Learning:* candidates are all `b != dominant`. Choose the minimum `branch_usage[b]`, then the lowest `regime_belief[b]`.
   - *Frozen recall:* candidates are experienced branches only (`branch_usage[b] > 0`, `b != dominant`). Choose the **maximum** `branch_usage[b]`, then the lowest belief.
2. **Belief-synced scalar writes.**
   - New `Synapse::edit_stable(belief, edit)`. It is a pure pass-through for contacts without compartments, so single-branch brains and pre-engagement contacts are unaffected. For branched contacts it:
     - reads `stable` as the belief-weighted readout;
     - runs the scalar edit;
     - distributes the delta into each compartment in proportion to the belief (clamped at 0);
     - resyncs `stable` and `weight`.
   - Routed through `edit_stable`: `Node::learn_associative` (evidence depression and normalisation, via a new `LearnInput::belief`), `Node::learn_sequence`, `Node::consolidate_associations`, the three credit contradictions (via a new `Lattice::contradict_contact`) and cue-replay stabilisation.
   - `Lattice::regime_belief()` returns an empty belief for single-branch brains.

**Verification.**
- New Rust unit tests in `engine/src/neuromodulation/reward.rs`:
  - `learning_shifts_to_the_least_used_branch_instead_of_re_entering_branch_zero`. With usage `[79.6k, 0.9k, 0]` and belief `[0, 1, 0]`, a learning error moves belief to Branch 2, never to Branch 0, and `branch_usage[0]` is untouched. With all three branches used (`[79.6k, 0.9k, 3.9k]`), the least-used alternative still wins.
  - `frozen_recall_snaps_back_to_the_most_experienced_branch`. A frozen failure on Branch 1 moves belief to Branch 0 even though Branch 2 is empty, and records no usage.
  - `scalar_edits_after_engagement_stay_in_the_believed_compartment`:
    - a credit contradiction with belief `[0, 1, 0]` reduces only Branch 1, leaving Branch 0 at exactly 0.55;
    - a scalar `edit_stable` edit writes only into Branch 1;
    - without compartments, the edit is applied to the scalar directly.
- Under the old selection rule (lowest belief, ties to used branches), the learning test's first case would select Branch 0.
- The #77 Python test `test_dendritic_brain_matches_single_branch_until_its_first_regime_shift` still passes. Seed 17's five seasons of cued Foraging are bit-identical to `integrated_default`.
- `cargo test` (146), the Python unittests (297), every `experiments.engine_regression` scenario (0 non-OK) and `git diff --check` pass.
- The screen's `integrated_default` control reproduced #62 (`c4991a0`) exactly (geo mean 0.8649777429815745).

**Four-seed Generalization screen.** Seeds 17, 29, 47 and 59; 2,048 sequential trials per order and 1,024 Dungeon episodes per phase.

| Candidate | Sequential speed | Sequential retention | Dungeon acquisition | Red after Blue | Doors | Signaling | Foraging uncued / cued | Geo. mean norm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `integrated_default` (#62 control) | 0.8218 | 0.9385 | **0.9083** | 0.5750 | 0.9792 | **0.7324** | 56.00 / **113.75** | **0.864978** |
| #77 `vol_dendritic_3` (reference) | **0.8511** | 0.9316 | 0.9000 | **0.6750** | 0.9792 | 0.6953 | 57.50 / 107.50 | 0.863835 |
| #78 `vol_dendritic_3` | 0.8413 | **0.9487** | 0.8833 | 0.3833 | 0.9792 | 0.6953 | **57.75** / 113.00 | 0.834898 |

Per seed, #78 `vol_dendritic_3`, with #77 in parentheses:

| Seed | RaR / BaB / RaB (of 30) | Uncued Foraging | Cued Foraging | Signaling (of 128) | Doors changed (of 48) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 17 | 30 / 26 / 17 (30 / 30 / 18) | 45 (45) | 73 (46) | 76 (76) | 44 (44) |
| 29 | 29 / 26 / 11 (30 / 24 / 20) | 56 (56) | 161 (171) | 96 (96) | 48 (48) |
| 47 | 30 / 20 / 8 (30 / 21 / 17) | 61 (60) | 99 (95) | 95 (95) | 48 (48) |
| 59 | 30 / 21 / 10 (29 / 22 / 26) | 69 (69) | 119 (118) | 89 (89) | 48 (48) |

**`branch_usage` diagnostic (Dungeon, screen protocol).**

| Seed | After Red: usage / belief | After Blue: usage / belief | Blue-after-Blue courtyard | Red-after-Blue by start (courtyard / hallway / garden) |
| ---: | --- | --- | ---: | --- |
| 47 | 78.7k / 3.7k / 2.4k; 0.00 / 0.08 / 0.92 | 78.7k / 18.1k / 43.7k; 0.00 / 1.00 / 0.00 | 0/10 | 8 / 0 / 0 |
| 17 | 89.6k / 0.9k / 0.5k; 0.00 / 0.03 / 0.97 | 89.6k / 36.1k / 17.6k; 0.00 / 0.01 / 0.99 | 6/10 | 10 / 3 / 4 |

The circular re-entry is gone. Branch 0's usage does not change at all during Blue training, and Blue ends on Branch 1 (seed 47) or Branch 2 (seed 17).

The same rule has a side effect that was anticipated in the design. Late in Red training, Red's own errors still move belief off Branch 0. During learning, Branch 0 is now the most-used branch, so it can never be selected again. `persist_regime_belief` only reinforces the dominant branch, so Red finishes on a secondary branch (0.92 and 0.97 on Branch 2).

That secondary branch holds Red's late refinements, but it has low usage, so it is the first target Blue recruits. On seed 17, Blue went on to train Branch 2 (0.5k → 17.6k usage); on seed 47 it used both secondary branches. Red-after-Blue recall can snap back to Branch 0 (the most-used branch), but Branch 0 lacks whatever Red consolidated after leaving it. Hallway and garden starts fail: 0 + 0 of 20 on seed 47, and 3 + 4 of 20 on seed 17.

The following is a hypothesis consistent with these counts, not a measured attribution: Red-after-Blue fell from 0.675 to 0.383 because the non-circular rule protects *usage*, not *content*.

**Gate decision.** The prespecified gate for the 12-seed confirmation needed all three conditions:
- geo > 0.864978: **failed** (0.834898);
- Dungeon acquisition ≥ 0.895: **failed** (0.8833);
- Foraging ≥ 53.0 / 105.0: passed (57.75 / 113.00).

The 12-seed confirmation and 12-seed Cognitive Suite were not run, and nothing was promoted.

**Neural vs. external.**
- Both changes are general bookkeeping in the plasticity and regime-belief mechanism. Target selection uses only the brain's own branch-usage counters and belief. Scalar writes follow the brain's own belief. No task identity, environment state or episode boundary is involved.
- The asymmetric learning-versus-recall rule is a design choice that encodes a prior: new experience should go to fresh compartments, and recall should go to established ones. It is not learned.

**What was learned.**
- Syncing scalar writes into compartments helps the Foraging tasks. Cued Foraging rose from 107.50 to 113.00, and seed 17 went from 46 to 73 after its season-6 shift, still short of the control's 86. Sequential retention also improved (0.9487).
- Stopping Blue from re-entering Branch 0 is not sufficient for retention, and is harmful as implemented. The selection rule is now monotone: a branch that becomes the most used is never re-entered during learning. So any departure from Branch 0 inside a stationary regime (Red) becomes permanent, and it fragments that regime across branches.
- Branch usage is a poor proxy for "which branch belongs to which regime". Retention needs a recruitment signal that can tell *returning to a familiar regime* from *entering a new one* during learning. For example, it could compare how well each compartment's own contacts predict the current outcomes. A plain usage count cannot do this.

**Limitations.**
- These are four-seed results.
- The branch diagnostic covers two seeds.
- The Red-after-Blue explanation is inferred from usage and belief traces, not from per-contact attribution.
- `edit_stable` distributes `delta × belief_b`. For non-one-hot beliefs the readout therefore changes by `delta × Σ belief_b²` rather than by exactly `delta`.

**Artifact:** [four-seed screen](results/exp78_screen.jsonl). Confirmation and Cognitive Suite artifacts were not generated because the prespecified gate failed.

## #79 — Content-Driven Dendritic Branch Selection

**Base checkpoint.** Committed #78 as `3b59a80` on `exp78-noncircular-dendritic-recruitment`, keeping its belief-synced `Synapse::edit_stable` writes. Then branched `exp79-content-driven-dendritic` from it.

**Motivation from #78.** In #78, learning-time shifts went to the least-used branch, which made switching monotone. A stray error during Red moved belief off Branch 0, Branch 0 could never be re-entered, and Red's late refinements were stranded on a secondary branch that Blue then overwrote. A selector should instead compare each compartment's *synaptic content* with the outcome of the current decision.

**Mechanism** (always on for `dendritic_branches > 1`; there is no flag):
- **Decision record.** On every `motor_step`, in both learning and frozen recall, a multi-branch brain stores its own latest decision in `RewardSystem::decision`: the chosen motor, the readout sources that drove it (`last_decision_sources`) and the menu it chose from. This is the brain's own internal state, not environment information.
- **Compatibility** (`RewardSystem::branch_compatibility`). For each compartment `b`:
  - `pref_b` is the mean consolidated strength from the decision sources onto the chosen motor, minus their mean onto the menu's other motors.
  - Only plastic reward contacts count. Inhibitory interneuron contacts count negatively, because they argue against their motor.
  - Contacts not yet split hold their history in Branch 0.
  - `compatibility[b] = valence × pref_b`, and unrecruited compartments (`branch_usage == 0`) are neutral (0).
- **Success recovery** (learning only, after branch engagement):
  - Trigger: a feedback with `reward > 0.1` or prediction error `> 0.25`, or a TD bootstrap with `td_error > 0.25`.
  - If an experienced compartment beats the dominant one by at least `0.02`, belief moves `0.45 × magnitude` towards it, and the readouts are resynced.
  - Each such move is counted in `regime_recoveries`.
- **Failure selection** in `shift_regime_on_surprise`. It is still behind the #73/#75 competence, active-contact and volatility guard during learning, and ungated in frozen recall. The candidates are `b != dominant`; recall uses experienced compartments only. The rule:
  1. If any experienced compartment has compatibility `> 0.02`, re-enter the best one; its content already opposed the failed action.
  2. Otherwise, while learning, recruit the lowest-index unused compartment.
  3. Otherwise, take the highest compatibility. Ties go to the least-used compartment in learning and the most-used in recall, then to the lowest belief.

  With no decision recorded, content is silent and this reduces to #78's usage rule.
- Diagnostics: `regime_recoveries` is exposed with `regime_belief` and `branch_usage` in the reward diagnostics.
- Presets:
  - `content_dendritic_2` and `content_dendritic_3` use the same configuration as #75's `vol_dendritic_2/3`. On this branch the mechanism replaces the old selection, so `vol_dendritic_*` also behaves this way.
  - Both presets were added to the tournament and to the Cognitive Suite candidate lists.

**Verification.**
- New Rust tests in `engine/src/neuromodulation/reward.rs`:
  - `a_rewarded_decision_returns_belief_to_the_compartment_that_predicted_it`. Branch 0 has learned `cue → MOTOR`. Sustained errors move belief onto Branch 1, and a single rewarded `cue → MOTOR` returns it to Branch 0. A further success that the dominant compartment already predicts does not move belief.
  - `a_failed_action_recruits_a_cold_branch_then_re_enters_the_branch_that_opposed_it`. When `MOTOR` fails, Branch 0's compatibility is negative and the unused branches are neutral, so Branch 1 is recruited. Later, Branch 1 has learned `cue → OTHER_MOTOR` and `OTHER_MOTOR` fails. Branch 0 (`compatibility > 0`) is then re-entered in both learning and recall, even though Branch 2 is unused. Without a decision record, the usage fallback still recruits Branch 2.
- Mutation checks: disabling success recovery failed the first test, and disabling content matching on failure failed the second.
- `cargo test` (148), the Python unittests (297), every `experiments.engine_regression` scenario (0 non-OK) and `git diff --check` pass.
- The seed-17 five-season cued-Foraging equivalence test (`test_dendritic_brain_matches_single_branch_until_its_first_regime_shift`) still passes. Success recovery is inert before engagement, and failure selection before engagement picks the same branch as before.
- The screen's `integrated_default` control reproduced #62 (`c4991a0`) exactly (geo mean 0.8649777429815745).

**Four-seed Generalization screen.** Seeds 17, 29, 47 and 59; 2,048 sequential trials per order and 1,024 Dungeon episodes per phase.

| Candidate | Sequential speed | Sequential retention | Dungeon acquisition | Red after Blue | Doors | Signaling | Foraging uncued / cued | Geo. mean norm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `integrated_default` (#62 control) | 0.8218 | **0.9385** | **0.9083** | **0.5750** | 0.9792 | **0.7324** | 56.00 / **113.75** | 0.864978 |
| #77 `vol_dendritic_3` (reference) | 0.8511 | 0.9316 | 0.9000 | 0.6750 | 0.9792 | 0.6953 | 57.50 / 107.50 | 0.863835 |
| #78 `vol_dendritic_3` (reference) | 0.8413 | 0.9487 | 0.8833 | 0.3833 | 0.9792 | 0.6953 | 57.75 / 113.00 | 0.834898 |
| #79 `content_dendritic_2` | 0.8208 | 0.9253 | 0.8958 | 0.4500 | 0.9792 | 0.7109 | **57.75** / 110.75 | 0.844689 |
| #79 `content_dendritic_3` | **0.8677** | 0.9321 | 0.8875 | 0.4750 | 0.9792 | 0.7109 | **57.75** / 112.00 | **0.865753** |

Bold marks the best value among the control and the two #79 candidates; the #77 and #78 rows are references only.

Per seed (#79):

| Seed | `content_dendritic_3` RaR / BaB / RaB (of 30) | `content_dendritic_2` RaR / BaB / RaB | Cued Foraging (d3 / d2) | Signaling (d3 / d2, of 128) |
| ---: | --- | --- | ---: | ---: |
| 17 | 30 / 30 / 10 | 30 / 30 / 10 | 69 / 74 | 76 / 76 |
| 29 | 30 / 20 / 18 | 30 / 23 / 17 | 163 / 158 | 96 / 96 |
| 47 | 30 / 20 / 8 | 30 / 20 / 9 | 97 / 95 | 95 / 95 |
| 59 | 30 / 23 / 21 | 30 / 22 / 18 | 119 / 116 | 97 / 97 |

Uncued Foraging is 45 / 56 / 61 / 69 for both candidates, and Doors is 44 / 48 / 48 / 48.

**`branch_usage` diagnostic (Dungeon, screen protocol).**

| Candidate, seed | After Red: usage; belief; recoveries | After Blue: usage; belief; recoveries | BaB courtyard | RaB by start (courtyard / hallway / garden) |
| --- | --- | --- | ---: | --- |
| d3, 47 | 84.4k / 0.13k / 0.06k; 1.00 / 0.00 / 0.00; 10 | 113.0k / 1.2k / 24.2k; 0.00 / 0.00 / 1.00; 31 | 0/10 | 7 / 1 / 0 |
| d3, 17 | 91.1k / 0.03k / 0.02k; 0.98 / 0.00 / 0.01; 2 | 112.8k / 9.3k / 13.1k; 0.17 / 0.83 / 0.00; 18 | 10/10 | 10 / 0 / 0 |
| d2, 47 | 84.4k / 0.36k; 0.00 / 1.00; 10 | 100.9k / 37.6k; 1.00 / 0.00; 18 | 0/10 | 9 / 0 / 0 |
| d2, 17 | 91.1k / 0.05k; 1.00 / 0.00; 2 | 123.8k / 14.0k; 0.18 / 0.82; 11 | 10/10 | 10 / 0 / 0 |

- **Red stays on Branch 0.** Red training is now at least 99.5% on Branch 0 by usage, against #78's 78.7k / 3.7k / 2.4k on seed 47. Stray Red errors are undone by 2–10 success recoveries, and three of the four runs end Red with belief on Branch 0. In the exception (d2, seed 47) a late error left belief on Branch 1 at the end of the phase, but Branch 1 holds only 0.36k usage.
- **Blue is drawn back onto Branch 0.**
  - During Blue training, Branch 0's usage grows by 16–33k, and 8–21 further recoveries fire.
  - The two compartments can only be told apart through the decision sources of a single decision. Many Blue successes are moves that Red's route shares, and Branch 0 holds far more consolidated strength for those moves than Blue's cold branch does. So the content signal favours Branch 0 for most Blue successes, and Blue partly writes into Red's compartment again.
  - On seed 17, Blue's courtyard succeeds (10/10). Red-after-Blue's hallway and garden starts almost entirely fail: 1 of 80 across the four diagnostic runs.
  - This is an interpretation of the usage and recovery counts, not a per-contact attribution.

**Gate decision.** The confirmation gate required all three conditions:
- `content_dendritic_3`: passed geo (0.865753 > 0.864978) and Foraging (57.75 / 112.00 ≥ 53.0 / 105.0), but **failed** Dungeon acquisition (0.8875 < 0.895).
- `content_dendritic_2`: passed acquisition (0.8958) and Foraging, but **failed** geo (0.844689).

Neither candidate qualified. The 12-seed confirmation and 12-seed Cognitive Suite were not run, and nothing was promoted.

**Neural vs. external.**
- Compatibility is computed from the brain's own consolidated compartment strengths on the contacts that drove its own decision, signed by the outcome it received. Belief moves only through the existing regime-belief mechanism.
- No task identity, hidden rule, environment state or episode boundary is used.
- The comparison is a readout over a handful of contacts (local to the decision's presynaptic cells), computed in the reward system rather than by spiking dendrites. It is a general rule for allocating plasticity, not a Dungeon-specific heuristic, and it encodes no solution.
- The `0.02` margin and `0.45` step size are hand-set.

**What was learned.**
- Content matching fixes the problem #78 exposed: a stationary regime is no longer fragmented across branches.
- Content matching on the *shared* parts of two regimes pulls the new regime back into the old compartment. Single-decision preferences cannot tell "this branch agrees because it is the right regime" from "this branch agrees because both regimes share this move".
- `content_dendritic_3` produced the highest four-seed geo mean so far on this line (0.865753), driven by sequential speed (0.8677) and Foraging (57.75 uncued). Red-after-Blue (0.475) is below the control, and acquisition missed its gate.

**Limitations.**
- These are four-seed results; the branch diagnostic covers two seeds.
- `vol_dendritic_*` presets on this branch now run the #79 selector, so #75, #77 and #78 numbers are not reproducible here without checking out their commits.

**Artifact:** [four-seed screen](results/exp79_screen.jsonl). Confirmation and Cognitive Suite artifacts were not generated because neither candidate passed the prespecified gate.

## #80 - Disagreement-Only Positive Regime Recovery

**Base checkpoint.** Verified #79's 148 Rust tests, 297 Python tests, all 19
`experiments.engine_regression` scenarios and both staged/unstaged whitespace
checks. Committed it as `66b686e` on `exp79-content-driven-dendritic`, then
created `exp80-disagreement-regime-recovery` directly from that branch.

**Question and mechanism.** Does preventing positive recovery on shared,
already-preferred moves preserve a new regime without losing recovery from
stray errors? In `RewardSystem::recover_regime_on_success`:

- Require `pref[dominant] <= 0.0` before considering another compartment.
- Require the best experienced alternative to have `pref >= 0.02`. This is
  an absolute positive-match threshold, replacing #79's relative 0.02
  advantage over the dominant compartment. An alternative that is merely
  less negative is not sufficient.
- Leave the positive reward/prediction-error/TD triggers, step size,
  failure/stall selection, learning guards and frozen recall unchanged.
  Keep #78's `Synapse::edit_stable` writes.
- No new configuration flag or default promotion. Both
  `content_dendritic_2/3` retain their existing settings (2/3 branches,
  competence threshold 0.20, volatility required). Other multi-branch
  presets also use this updated helper; single-branch behavior is unchanged.

**Verification.** All 150 Rust tests and 297 Python tests pass after rebuilding
the release extension; all 19 engine-regression scenarios remain OK.
`git diff --check` passes.

- New Rust feedback test sets preferences to exactly `[0.40, 0.15]` with
  Branch 1 dominant. Reward +1 leaves belief unchanged and recovery count 0.
  This would recover under #79.
- A second focused test covers dominant preference 0.0 or -0.10 and
  alternative preference 0.0, 0.01, 0.02 or 0.40. Recovery occurs only at
  the inclusive positive threshold 0.02 or above. From belief `[0.4, 0.6]`,
  the matching Branch 0 becomes dominant.
- The existing stray-error/success feedback test still passes: errors
  displace belief, then a single success restores Branch 0.
- The seed-17 five-season cued-Foraging equivalence test still compares
  all 420 choices (300 training plus 120 frozen probes), rewards, counters
  and every node/synapse against the single-branch control, bit for bit.
- The screen control exactly reproduces #62's geo mean
  `0.8649777429815745`. The separate Rust single-branch #62 trace test passes.

**Four-seed screen.** Seeds 17, 29, 47 and 59; 2,048 sequential trials per
order and 1,024 Dungeon episodes per phase.

| Candidate | Seq speed | Seq retention | Dungeon acquisition | Red after Blue | Doors | Signaling | Foraging uncued / cued | Geo mean norm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `integrated_default` (#62 control) | 0.8218 | 0.9385 | 0.9083 | 0.5750 | 0.9792 | 0.7324 | 56.00 / 113.75 | 0.864978 |
| #79 `content_dendritic_3` (historical) | 0.8677 | 0.9321 | 0.8875 | 0.4750 | 0.9792 | 0.7109 | 57.75 / 112.00 | 0.865753 |
| #80 `content_dendritic_2` | 0.8052 | 0.9316 | 0.8833 | 0.5917 | 0.9792 | 0.7109 | 57.75 / 112.25 | 0.850643 |
| #80 `content_dendritic_3` | 0.8667 | 0.9414 | 0.9000 | 0.5917 | 0.9792 | 0.7109 | 57.75 / 113.25 | 0.874876 |

`content_dendritic_3` passes all screen gates: geo > 0.864978, acquisition
>= 0.895 and Foraging >= 53.0 / 105.0. It is the selected candidate for
both twelve-seed runs. The two-branch candidate fails geo and acquisition.

| Seed | d2 RaR / BaB / RaB (of 30) | d3 RaR / BaB / RaB | d2 Foraging uncued / cued | d3 Foraging uncued / cued |
| ---: | --- | --- | ---: | ---: |
| 17 | 30 / 30 / 20 | 30 / 30 / 11 | 45 / 74 | 45 / 75 |
| 29 | 30 / 21 / 21 | 30 / 23 / 20 | 56 / 166 | 56 / 160 |
| 47 | 30 / 20 / 10 | 30 / 20 / 14 | 61 / 93 | 61 / 101 |
| 59 | 30 / 21 / 20 | 30 / 23 / 26 | 69 / 116 | 69 / 117 |

**Branch diagnostic.** Same Dungeon training/probe protocol, seeds 17 and
47. Usage and belief vectors are in branch-index order. Recovery counts
are cumulative; frozen panels operate on copies.

| Candidate, seed | After Red: usage; belief; recoveries | After Blue: usage; belief; recoveries | Red Branch-0 usage share | Additional Blue recoveries |
| --- | --- | --- | ---: | ---: |
| d2, 17 | 91,069.7 / 45.3; 0.9998 / 0.0002; 2 | 111,159.2 / 30,559.9; 0.9906 / 0.0094; 2 | 99.95% | 0 |
| d2, 47 | 82,464.8 / 2,067.0; 0.0002 / 0.9998; 0 | 91,633.8 / 49,026.0; 0.0510 / 0.9490; 0 | 97.55% | 0 |
| d3, 17 | 89,936.9 / 41.0 / 988.8; 0.0011 / 0.0015 / 0.9974; 1 | 111,574.1 / 13,972.9 / 9,058.2; 0.1523 / 0.6319 / 0.2158; 1 | 98.87% | 0 |
| d3, 47 | 81,858.6 / 911.8 / 1,646.3; 0.1215 / 0.8109 / 0.0676; 0 | 94,433.8 / 33,849.5 / 6,923.6; 0.0001 / 0.0005 / 0.9995; 0 | 96.97% | 0 |

All four runs have **zero positive recoveries during Blue**, which is stronger
than zero false recoveries. However, the other diagnostic target fails:
Red's Branch-0 usage is below 99% in three of four runs. Only d2/17 ends Red
with Branch 0 dominant. The guard therefore also suppresses some useful
stationary recovery. Belief after Blue is not consistently on Branch 1.

Branch 0 still gains 20,089.5 / 9,169.1 usage during Blue for d2 seeds 17/47,
and 21,637.2 / 12,575.2 for d3. Because the recovery count does not increase,
this cannot be attributed to positive recovery; #79's failure/stall selector
and ongoing belief persistence remain possible routes. Usage is not a
per-contact write count, so these numbers alone do not prove overwriting.

**Twelve-seed Generalization confirmation.** Seeds
17, 29, 47, 59, 61, 67, 71, 79, 83, 89, 97 and 101; 8,192 sequential
trials per order and unchanged 1,024 Dungeon episodes per phase. The #62
column is the historical promoted configuration, not a fresh 12-seed control.

| Metric | #62 historical reference | #80 `content_dendritic_3` | Promotion requirement | Result |
| --- | ---: | ---: | --- | --- |
| Geo mean normalized | 0.846893 | 0.865015 | > 0.846893 | pass |
| Dungeon acquisition | 0.9014 | 0.8889 | >= 0.9014 | **fail** |
| Dungeon Red after Blue | 214/360 (0.5944) | 213/360 (0.5917) | > 214/360 | **fail** |
| Foraging uncued | 48.1 | 50.75 | >= 48.1 | pass |
| Foraging cued | 98.4 | 97.17 | >= 98.4 | **fail** |
| Doors adaptation | 0.9045 | 0.9115 | >= 0.9045 | pass |
| Sequential speed | 0.7904 | 0.8270 | >= 0.7904 | pass |
| Sequential retention | 0.9421 | 0.9525 | >= 0.9421 | pass |
| Signaling adaptation | 0.7806 | 0.7891 | reported, no numeric promotion gate | - |

Exact confirmation geo mean is `0.8650152600018537`; cued Foraging is
`97.16666666666667`, and acquisition is `0.8888888888888888`.
The strict retention requirement needs at least 215 successes, not 214.

| Seed | RaR / BaB / RaB (of 30) | Foraging uncued / cued |
| ---: | --- | ---: |
| 17 | 30 / 30 / 11 | 45 / 75 |
| 29 | 30 / 23 / 20 | 56 / 160 |
| 47 | 30 / 20 / 14 | 61 / 101 |
| 59 | 30 / 23 / 26 | 69 / 117 |
| 61 | 30 / 24 / 19 | 18 / 132 |
| 67 | 30 / 23 / 25 | 46 / 131 |
| 71 | 30 / 23 / 10 | 36 / 79 |
| 79 | 30 / 30 / 10 | 34 / 109 |
| 83 | 28 / 21 / 11 | 70 / 50 |
| 89 | 30 / 20 / 12 | 57 / 47 |
| 97 | 30 / 25 / 29 | 69 / 105 |
| 101 | 30 / 20 / 26 | 48 / 60 |

**Twelve-seed Cognitive Suite.** Same 12 seeds, unchanged continuous-execution
protocol, frozen copied probes and no episode resets. Safe pace is conditional
on entering. The #62 row is the historically promoted depth-2 candidate
reported in #62, not a rerun or a matched ablation.

| Candidate | Safe choice | Reversal safe | Net reward | Enter | Safe pace | Chain success | Baseline goal | Detour goal | Shortcut adoption | Mean steps to goal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| #62 promoted depth 2 (historical) | 1.000 | 1.000 | 119.188 | 0.414 | 0.750 | 0.414 | 0.046 | 0.000 | 0.000 | 17.759 |
| #80 `content_dendritic_3` | 1.000 | 1.000 | 119.829 | 0.322 | 0.667 | 0.322 | 0.046 | 0.000 | 0.000 | 17.759 |

Risk avoidance and its reversal succeed in all seeds' frozen probes. Causal
chain success varies from 0 to 0.60, with zero success on seeds 47, 59, 71
and 89. Baseline spatial goals occur on only three seeds (17: 0.40,
47: 0.10, 61: 0.05). Detour completion and optimal shortcut adoption are
zero on every seed. This is not evidence for route generalization. The mean
steps field averages per-seed successful-probe means, excluding seeds without
any successful spatial probe (six seeds contribute); it must not be
interpreted as an all-attempt route length.

**Promotion decision: do not promote.** Both required twelve-seed runs
completed, but acquisition, strict Red-after-Blue retention and cued
Foraging fail the conjunctive promotion rule. Leave
`configs/integrated_default.toml`, `configs/vte_referee.toml`,
`configs/autonomous_continuous.toml` and `brain/options.py` unchanged.
Engine regression already passes on the unpromoted engine.

**Neural vs. external and limitations.** Knowledge remains in the existing
synaptic compartments, learned through experience. The change is an explicit,
hand-set guard in the existing non-spiking reward-system readout, not an
emergent neural comparator. It reads only the brain's decision sources,
motor menu and compartment preferences, and uses observed outcome signals.
It introduces no environment identity, hidden-state access, solution lookup
or environmental manipulation of neurons. Evaluation aggregation and the
two-seed read-only branch diagnostics remain external instrumentation.

The four-seed improvements partially generalize: sequential speed/retention,
Doors, Signaling and uncued Foraging exceed the historical twelve-seed
reference, but Dungeon acquisition, retention and cued Foraging do not all
hold. The Cognitive Suite shows weaker chain success than the historical
depth-2 reference and no spatial detour/shortcut learning. No new
cross-environment transfer capability is established.

**Next experiments.** Separate failure/stall-driven branch re-entry from
positive recovery in read-only traces. Test a general temporal trace of
compartment disagreement, rather than a single-decision sign gate, against
matched #79 and #80 controls. Do not tune against these confirmation seeds;
the failure of the 99% Red diagnostic and the successful elimination of Blue
positive recoveries must both remain visible.

**Artifacts:** [four-seed screen](results/exp80_screen.jsonl),
[twelve-seed confirmation](results/exp80_confirm.jsonl) and
[twelve-seed Cognitive Suite](results/exp80_cognitive_suite.jsonl).

## #80 promotion - `content_dendritic_3` becomes the named default

**Decision.** At the project owner's direction, #80's `content_dendritic_3`
(`dendritic_branches = 3`, `dendritic_competence_threshold = 0.20`,
`dendritic_require_volatility = true`) is promoted on `promote-exp80-default`.
The branch is cut from `c4344b2`, so #81's selector is **not** included.

This is an explicit owner override of #80's own conjunctive promotion rule,
which it failed on three counts:

- acquisition 0.8889 < 0.9014;
- Red-after-Blue 213/360, which is not > 214/360;
- cued Foraging 97.17 < 98.4.

It is promoted on the strength of its all-time-high 12-seed geo mean
(0.865015 vs #62's 0.846893) and its gains on Sequential, Doors, Signaling
and uncued Foraging. Those three regressions remain part of the record.

**What changed.**

- `configs/integrated_default.toml`, `configs/vte_referee.toml`,
  `configs/autonomous_continuous.toml` and `INTEGRATED_DEFAULT` in
  `brain/options.py` gain the three dendritic settings.
- Unchanged and still single-compartment:
  - `STABILITY_PREVIOUS`;
  - the implicit `resolve_options` constructor;
  - Rust `Config::default()`;
  - all older presets (`spiking_vte`, `cue_replay`, `vte_referee_td`,
    `subgoal_referee`, `td_brake_no_vte`, ...).
- Tournament and Cognitive Suite candidates defined before the promotion now
  pin `SINGLE_BRANCH`, so historical candidates keep the brain they ran on:
  `exp50_*`, `vte_depth_2`, `dendritic_2/3`, `comp_dendritic_*` and
  `dendritic_*_fixed`.
- A new tournament candidate, `single_branch_62`, reproduces the #62 default.
  The seed-17 five-season bit-identity test now uses it as its control.

**Verification.** 150 Rust tests (including the updated preset reference
map), 297 Python tests and all `experiments.engine_regression` scenarios
pass. `git diff --check` is clean.

## #87 Recall-only action-scoped stall VTE referee

**Question.** Can the #86 stall-triggered referee improve frozen Red-after-Blue
recall while leaving learning-time behavior unchanged and avoiding activation
after an outcome has already arrived?

**Change.** Added opt-in `vte_stall_uncertainty` (default false) and an internal
`feedback_since_last_action` marker. An action clears the marker; feedback and
episode/reset/boundary operations set it. The referee receives stall/brake
uncertainty only when the option is enabled, `learn == false`, and the preceding
action remains unresolved. Existing pause and conflict-cell activation remain
unchanged. The seed-29 #80 checksum `0x625827080ed46c2a` still matches with the
new option enabled, including 96 learning decisions, observed weights and
belief, and decision RNG state. A separate test confirms a 4.0-to-1.5 dominant
habit with an unresolved stall activates and compresses the referee, while a
neutral feedback first prevents this new activation.

**Four-seed screen.** Seeds 17, 29, 47 and 59; 1,024 dungeon episodes per
training phase. `integrated_default` is the matched #80 control.

| Metric | #80 control | #87 `recall_stall_vte` | Result |
| --- | ---: | ---: | --- |
| Geo mean normalized | 0.8748760436 | 0.8748760436 | Equal; meets the stated `> 0.874876` cutoff |
| Red-after-Blue | 71/120 (0.5917) | 94/120 (0.7833) | +23 wins |
| Dungeon acquisition | 0.9000 | 0.9000 | Aggregate equal |
| Foraging uncued / cued | 57.75 / 113.25 | 57.75 / 113.25 | Equal |
| Doors / Signaling | 0.9792 / 0.7109 | 0.9792 / 0.7109 | Equal |
| Sequential speed / retention | 0.8667 / 0.9414 | 0.8667 / 0.9414 | Equal |

Acquisition moved between seeds despite an unchanged aggregate: Red-after-Red
and Blue-after-Blue were 30/30, 30/23, 30/20, 30/23 for the control and
30/30, 30/26, 30/20, 30/20 for #87. Thus seed 59 regressed on Blue-after-Blue;
the four-seed aggregate is not evidence of per-seed non-regression. Foraging
was identical for every seed. The screen gate uses the requested aggregate
metrics. The literal numeric geo cutoff was exceeded narrowly, so the
conditional 12-seed runs proceeded even though candidate and control geo
values tie at full reported precision.

**Twelve-seed confirmation.**

| Metric | #80 reference | #87 `recall_stall_vte` | Result |
| --- | ---: | ---: | --- |
| Geo mean normalized | 0.8650152600 | 0.8655210685 | +0.000506 |
| Dungeon acquisition | 0.888889 | 0.893056 | +0.004167 |
| Red-after-Blue | 213/360 (0.5917) | 261/360 (0.7250) | +48 wins |
| Foraging uncued / cued | 50.75 / 97.1667 | 50.75 / 97.1667 | Equal |
| Doors / Signaling | 0.911458 / 0.789063 | 0.911458 / 0.789063 | Equal |
| Sequential speed / retention | 0.826986 / 0.952474 | 0.826986 / 0.952474 | Equal |

Red-after-Blue by seed was 16, 30, 22, 26, 23, 25, 9, 13, 26, 21, 29 and 21
out of 30. The lower scores on seeds 71 and 79 remain visible despite the
aggregate gain.

**Twelve-seed Cognitive Suite.**

| Candidate | Safe choice | Reversal safe | Net reward | Chain enter | Safe pace | Chain success | Baseline goal | Detour goal | Shortcut adoption | Mean steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| #80 `content_dendritic_3` | 1.000 | 1.000 | 119.829 | 0.322 | 0.667 | 0.322 | 0.046 | 0.000 | 0.000 | 17.759 |
| #87 `recall_stall_vte` | 1.000 | 1.000 | 119.829 | 0.322 | 0.667 | 0.322 | 0.046 | 0.000 | 0.000 | 17.759 |

The cognitive profile is bit-identical to #80. Risk avoidance and reversal
remain successful, while chain success is 0.322 and neither detour completion
nor shortcut adoption occurs. The recall change establishes no additional
cross-domain capability.

**Promotion decision: promote `vte_stall_uncertainty = true`.** All listed
12-seed tournament thresholds pass, and every other metric matches or exceeds
#80. The setting is enabled in `configs/integrated_default.toml`,
`configs/vte_referee.toml`, `configs/autonomous_continuous.toml`, and the
integrated/referee defaults in `brain/options.py`. `experiments.engine_regression`
passes all stored scenarios. Verification also passes: 152 Rust tests, 298
Python tests, and `git diff --check`.

**Neural versus external and limits.** The forward model, learned synaptic
weights and motor readout remain the learned mechanism. The new guard is a
hand-set general runtime rule over the brain's stall, feedback and action state;
it is not an emergent neural comparator. The experiment did not change
environment logic or supply an action sequence. The 12-seed retention gain
generalizes on aggregate, but two seeds remain weak and the Cognitive Suite
shows no new chain or spatial skill.

**Artifacts:** [four-seed screen](results/exp87_screen.jsonl),
[twelve-seed confirmation](results/exp87_confirm.jsonl), and
[twelve-seed Cognitive Suite](results/exp87_cognitive_suite.jsonl).

## #89 Action-streak consecutive omissions

**Question.** Can requiring repeated non-positive outcomes to follow the same
motor action preserve #50's passive-loop segmentation while keeping
multi-step TD chains open when actions vary?

**Change.** Added `endogenous_omissions_require_same_action`, default false.
When enabled, `Brain::feedback` advances the consecutive-omission streak only
when `last_outcome_motor` matches the previous omission motor. A different
motor starts the streak at one. Positive reward, endogenous boundary closure,
episode start, activity reset and context ablation clear the remembered motor.
The disabled path retains the unconditional legacy increment. Rust tests cover
legacy motor-independent closure, closure on a repeated motor, and no closure
across an alternating `motor_0 -> motor_1 -> motor_0` sequence. The new rule is
a general event segmentation mechanism over the brain's own action identity;
it does not read environment state.

**Twelve-seed Cognitive Suite.** Seeds 17, 29, 47, 59, 61, 67, 71, 79, 83,
89, 97 and 101.

| Metric | #87 `integrated_default` | `action_streak_omissions` | Change |
| --- | ---: | ---: | ---: |
| Risk–Reward safe choice | 1.000 | 1.000 | equal |
| Risk–Reward reversal safe | 1.000 | 1.000 | equal |
| Risk–Reward net reward | 119.829 | 119.829 | equal |
| Causal Chain enter / safe pace / success | 0.322 / 0.667 / 0.322 | 0.508 / 1.000 / 0.508 | improved |
| Spatial baseline goal | 0.046 | 0.071 | improved |
| Spatial detour goal | 0.000 | 0.000 | unchanged |
| Shortcut adoption | 0.000 | 0.000 | unchanged |
| Mean spatial steps | 17.759 | 17.292 | lower |

The suite gate passed on higher Causal Chain success and baseline spatial
completion. The detour and shortcut phases still had no successful completion.

**Four-seed screen.** Seeds 17, 29, 47 and 59; `integrated_default` is the
#87 control. The candidate exactly matched every reported tournament score.

| Metric | #87 control | `action_streak_omissions` |
| --- | ---: | ---: |
| Geo mean normalized | 0.874876 | 0.874876 |
| Dungeon acquisition | 0.9000 | 0.9000 |
| Red-after-Blue | 94/120 (0.7833) | 94/120 (0.7833) |
| Foraging uncued / cued | 57.75 / 113.25 | 57.75 / 113.25 |
| Doors / Signaling | 0.9792 / 0.7109 | 0.9792 / 0.7109 |
| Sequential speed / retention | 0.8667 / 0.9414 | 0.8667 / 0.9414 |

The screen exceeded the required geo threshold at full precision
(0.8748760436), preserved Foraging, and matched the remaining specified
metrics, so the conditional 12-seed confirmation proceeded.

**Twelve-seed confirmation.** Seeds 17, 29, 47, 59, 61, 67, 71, 79, 83,
89, 97 and 101. The candidate again exactly matched the #87 control.

| Metric | #87 control | `action_streak_omissions` |
| --- | ---: | ---: |
| Geo mean normalized | 0.8655210685 | 0.8655210685 |
| Dungeon acquisition | 0.893056 | 0.893056 |
| Red-after-Blue | 261/360 (0.7250) | 261/360 (0.7250) |
| Foraging uncued / cued | 50.75 / 97.1667 | 50.75 / 97.1667 |
| Doors / Signaling | 0.911458 / 0.789063 | 0.911458 / 0.789063 |
| Sequential speed / retention | 0.826986 / 0.952474 | 0.826986 / 0.952474 |

**Promotion decision: promote `endogenous_omissions_require_same_action = true`.**
The Cognitive Suite improved, confirmation geo mean met the 0.865521 threshold,
and Foraging and Dungeon matched #87 with no tournament regression. The option
is enabled in `configs/integrated_default.toml`, `configs/vte_referee.toml`,
`configs/autonomous_continuous.toml`, and the integrated/referee options in
`brain/options.py`. All `experiments.engine_regression` scenarios pass.

**Neural versus external and limits.** The action identity is an internal motor
signal, while the same-action threshold and boundary rule are hand-set
orchestration over that signal. The Cognitive Suite improvement is evidence of
better multi-step continuity in this benchmark, not a general proof of
reasoning. Spatial detour completion and shortcut adoption remained zero.

**Verification.** 154 Rust tests, 298 Python tests, `experiments.engine_regression`,
and `git diff --check` pass.

**Artifacts:** [12-seed Cognitive Suite](results/exp89_cognitive_suite.jsonl),
[four-seed screen](results/exp89_screen.jsonl), and
[12-seed confirmation](results/exp89_confirm.jsonl).
