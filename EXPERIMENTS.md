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
`full` means the previous default.**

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
  --output delayed-report-diagnostics-512.jsonl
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
  --output intrinsic-suite.jsonl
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

## Sensory-state-local action trace

**Question.** Does storing action recency on the active readout-to-motor
contacts reduce the cross-observation sampling cost of the global motor trace?

**Mechanism.** The opt-in `sensory-action-recency` mode decays transient traces
on contacts from currently spiking readout sources to the available motors.
The selected motor's corresponding contacts receive a local increment. The
trace contributes less current for actions recently selected under that
active neural state. It reads no reward, species, season or safety signal.
Frozen decisions do not use or update it, and the existing context ablation
clears it. Link traces are available through read-only research snapshots.

**Protocol.** We compared standard noise, broad noise, the existing global
motor trace and the new local trace using `full-fast10`, six 60-day cycling
seasons, and seeds 17, 29, 47, 59, 61 and 67. Gain 1.0 was the initial local
condition. Gain 1.25 was selected using only the measured exploration fraction
to match broad noise in this cohort (0.166 versus 0.167); its outcome measures
are therefore exploratory, not an independent confirmatory estimate. Three
new seeds (71, 73, 79) then checked the gain-1.25 condition against the same
comparators. A one-season stationary control was also run on the first six
seeds. Each score is external environment utility; it is not a direct measure
of neural reasoning.

| Six-seed cycling cohort | Net utility | Non-greedy fraction | First safe meal after switch | Cost before meal | Safe / toxic meals after switch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard noise | 0.50 | 0.097 | 37.17 | -6.33 | 4.67 / 9.50 |
| Broad noise | -14.83 | 0.167 | 18.33 | -4.50 | 7.67 / 15.83 |
| Global motor trace | -7.33 | 0.168 | 25.17 | -5.67 | 7.83 / 12.83 |
| Local trace, gain 1.0 | 0.33 | 0.147 | 18.33 | -3.67 | 10.17 / 11.67 |
| Local trace, gain 1.25 | -2.00 | 0.166 | 16.33 | -3.83 | 10.33 / 11.83 |

The gain-1.25 local trace reached a newly safe meal earlier and with lower
pre-meal cost than the standard and global-trace conditions in this cohort,
while making fewer toxic meals than broad noise. Total utility remained below
standard noise. The stationary control scored 6.50 for local gain 1.25, versus
8.00 standard, 5.17 broad and 7.17 global trace; its exploration fraction was
0.208, so this was not an exploration-matched comparison.

| Three-seed follow-up cohort | Net utility | Non-greedy fraction | First safe meal after switch | Cost before meal | Safe / toxic meals after switch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard noise | -4.67 | 0.069 | Not sampled (mean capped at 60) | -7.33 | 0.00 / 7.33 |
| Broad noise | -17.67 | 0.150 | 29.33 | -5.67 | 7.67 / 12.00 |
| Global motor trace | -11.00 | 0.141 | 40.33 | -6.67 | 4.33 / 10.67 |
| Local trace, gain 1.25 | -11.00 | 0.166 | 37.67 | -8.67 | 6.33 / 10.67 |

The small follow-up did not show a consistent improvement: local tracing tied
global tracing on total utility, found the safe food slightly earlier, and
had greater pre-meal cost. Broad noise found it earlier still. These cohorts
also show substantial seed variation in standard exploration. No frozen
trace/readout lesion was run, so the causal contribution of local trace use
has not yet been isolated from downstream readout effects.

**Decision.** The sensory-local trace is a general, opt-in neural mechanism,
but these results do not establish an overall benefit over standard behavior
or a reliable advantage over global recency. Keep it experimental. Before any
default change, run frozen trace and readout lesions and a larger independent
replication; report early acquisition, toxic sampling and stationary utility
together. The harness chooses no safe action and sees no hidden seasonal state.

### Decay-timescale follow-up

We next compared local trace decays of 0.5, 0.7, 0.9 and 0.97, with gain
held at 1.25, on the same six-seed tuning cohort. Longer persistence at 0.97
reduced toxic sampling relative to the shorter traces and global recency:

| Local trace decay | Net utility | Non-greedy fraction | First safe meal after switch | Cost before meal | Safe / toxic meals after switch |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 | 0.67 | 0.136 | 9.00 | -2.83 | 8.83 / 12.17 |
| 0.7 | -2.50 | 0.160 | 18.50 | -5.17 | 8.67 / 15.33 |
| 0.9 | -2.00 | 0.166 | 16.33 | -3.83 | 10.33 / 11.83 |
| 0.97 | 2.17 | 0.135 | 25.17 | -4.00 | 8.83 / 8.00 |

The longer trace had lower exploration than the matched-noise controls, so
the utility result could reflect a more conservative policy rather than more
effective sampling. Gain 1.75 at decays 0.5 and 0.97 brought exploration near
0.16, but net utility fell to -5.83 and -3.33 respectively. Gain 0.75 at
decay 0.97 scored -1.83 with 0.113 exploration. These comparisons do not
support a simple monotonic gain or persistence rule.

The 0.97/gain-1.25 setting was then run on six held-out seeds in two groups.
On seeds 71, 73 and 79 it scored 0.00, versus -4.67 standard, -11.00 global
recency and -17.67 broad noise. On fresh seeds 83, 89 and 97 it scored 3.33,
slightly below standard at 4.00 and above global at 1.33 and broad at -6.33.
Across those six seeds, the local condition averaged 1.67 utility, but its
non-greedy fraction was 0.135 versus 0.081 standard and 0.143 global. This
combined mean is descriptive because the first group had appeared in the
earlier gain follow-up; the fresh three-seed group alone did not beat standard
utility. First-safe-meal time also varied: 51.00 on the first group and 28.33
on the fresh group. This does not establish reliable faster acquisition.

In the six-seed stationary control, long decay scored 6.83 with 0.189
non-greedy choices, versus 8.00/0.194 standard, 7.17/0.200 global and
5.17/0.239 broad. On seeds 71, 73 and 79 it matched standard at 6.33 and
exceeded global at 5.00 and broad at 3.67, with slightly less exploration
than standard. No stationary run was made on seeds 83, 89 and 97.

**Updated decision.** A longer local trace is a plausible way to reduce toxic
resampling compared with global recency, but fresh-seed utility did not exceed
standard and faster discovery did not replicate. Keep the 0.97 setting
experimental. The frozen trace/readout lesions remain necessary to show which
part of the behavior depends causally on local traces.

## Pre-registered action-recency replication and switch branch

Before running the next cohort, fix these conditions and seeds. The replication
uses fresh seeds 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223 and
227; six 60-day cycling seasons; and the `full-fast10` system budget. Compare
standard noise, broad noise, global action recency, sensory-local recency at
gain 1.25/decay 0.97, and sensory-local recency at gain 1.75/decay 0.97. Do
not tune parameters on this cohort. The primary outcome is mean total net
utility across all 12 seeds. Secondary outcomes are non-greedy decision
fraction, first safe meal and pre-meal cost after the first switch, safe and
toxic meals after that switch, early first-exposure and return utility, and
stationary utility from a separate one-season run.

For the matched switch intervention, use the same 12 seeds. Train one
standard `full-fast10` brain through season 0. At the unannounced switch,
deep-copy its complete state into control and treatment branches and clone the
environment RNG state. Both branches therefore start with the same learned
weights, transient neural state, decision RNG and future observation stream.
Only the treatment receives the research intervention enabling local
recency at gain 1.25/decay 0.97. Continue both branches for seasons 1-5. The
primary branch outcome is paired post-switch net-utility difference
(treatment minus control); also report first-switch cost, safe/toxic meals,
first-safe-meal day, and return utility. Report per-seed paired differences,
the mean and standard error. This intervention is a training-time scientific
control; it is not part of ordinary environment interaction.

**Replication results.** The 12-seed cycling cohort matched local gain 1.25 to
the measured exploration fraction of the broad and global controls. The
pre-registered primary outcome favored the local trace:

| Condition | Total net utility | Non-greedy fraction | First safe meal after switch | Safe / toxic meals after switch |
| --- | ---: | ---: | ---: | ---: |
| Standard noise | -0.58 ± 2.73 | 0.10 ± 0.01 | 22.58 ± 5.92 | 9.75 / 11.00 |
| Broad noise | -7.83 ± 3.23 | 0.16 ± 0.01 | 14.67 ± 4.29 | 10.92 / 11.92 |
| Global action recency | -2.50 ± 3.35 | 0.16 ± 0.00 | 11.50 ± 2.70 | 13.33 / 13.42 |
| Local recency, gain 1.25 / decay 0.97 | **6.92 ± 3.74** | 0.16 ± 0.01 | 9.75 ± 2.36 | 15.00 / 11.92 |
| Local recency, gain 1.75 / decay 0.97 | 2.92 ± 4.05 | 0.16 ± 0.01 | 12.33 ± 3.04 | 13.25 / 12.00 |

Values are mean ± standard error across seeds where shown. Paired total-utility
differences for local gain 1.25 were +7.50 ± 2.16 versus standard (positive
on 10/12 seeds), +14.75 ± 2.88 versus broad noise (11/12), and +9.42 ± 2.21
versus global recency (10/12). The higher gain did not improve the result.
Local recency also had higher safe-meal counts than the other conditions, but
toxic meals remained close to the global trace. Early return utility was
-7.33 for local gain 1.25, compared with -6.33 standard, -7.42 broad and
-8.67 global; the primary gain did not coincide with improved early return.

The stationary cohort showed no large penalty but no advantage over standard:
net utility was 4.25 ± 1.93 for local gain 1.25, 4.50 ± 1.76 for gain 1.75,
5.00 ± 1.73 standard, 4.17 ± 2.18 global and 3.08 ± 1.88 broad.

**Matched switch branch.** The branches began with identical neural snapshots,
decision RNGs and environment RNGs on all 12 seeds, and the local-trace
treatment had active trace contacts on all 12.
The paired post-switch net difference was +1.50 ± 3.91 in favor of local
recency (7 positive, 4 negative, 1 tie), so the total-utility effect was
uncertain. Local recency found the first safe meal 7.92 ± 4.12 days earlier
and reduced pre-meal cost by 0.75 ± 0.43, while eating 2.50 ± 1.56 more safe
meals and 0.75 ± 0.22 more toxic meals in season 1. Its early return utility
was +2.25 ± 2.19 higher. This branch intervention supports a causal effect on
adaptation speed, with a toxic-sampling cost and no clear net-utility effect.

**Decision.** This replication supports the local trace as a useful
exploration mechanism at the tested foraging task and settings: it matched
exploration volume while improving total utility over standard, broad and
global recency on this fixed 12-seed cohort. The branch experiment specifically
supports faster adaptation after a switch, but total paired utility remains
uncertain and toxic sampling increases slightly. This is not evidence of
general learning or transfer. Keep the mechanism opt-in; next test the same
fixed settings on an independent environment and inspect whether the local
trace benefit survives a targeted training-time lesion of trace input or
readout contacts.

## Pre-registered cross-environment action-recency transfer

Use the existing signaling game with fresh seeds 229, 233, 239, 241, 251,
257, 263, 269, 271, 277, 281 and 283. It presents two visible lights, three
available chirps, and scalar food/no-food outcomes; the arbitrary mapping
reverses after 144 trials. Compare standard noise, broad noise, global action
recency, and sensory-local recency at the fixed foraging settings gain
1.25/decay 0.97 and gain 1.75/decay 0.97. Do not tune on this cohort. Use 144
trials per mapping and disable the runner's periodic external sleep in every
condition. The same seed gives each condition the same light, clutter, noise
and convention stream.

Primary outcome: total net utility across both 144-trial phases. Secondary
outcomes: per-phase wins and non-greedy fraction; frozen 128-case accuracy
before learning, after the first mapping, immediately after reversal, and
after adaptation; and retention of the first mapping after reversal. This is
an independent environment test of state-local action resampling, not a
benchmark-specific solution or a test of symbolic convention inference.

**Results.** Each entry is mean ± standard error over 12 seeds. The local
trace settings did not transfer a reliable advantage to signaling. Global
recency had the highest total utility; its exploration fraction was close to
the local conditions.

| Condition | Total net utility | Non-greedy fraction | Phase 1 net | Phase 2 net | Frozen after adaptation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard noise | 132.33 ± 10.69 | 0.124 ± 0.006 | 85.50 | 46.83 | 113.7/128 |
| Broad noise | 40.83 ± 5.86 | 0.317 ± 0.010 | 29.33 | 11.50 | 116.2/128 |
| Global action recency | **162.83 ± 4.24** | 0.168 ± 0.006 | 93.83 | 69.00 | 112.1/128 |
| Local recency, gain 1.25 / decay 0.97 | 135.67 ± 5.62 | 0.175 ± 0.006 | 80.33 | 55.33 | 110.1/128 |
| Local recency, gain 1.75 / decay 0.97 | 135.83 ± 8.02 | 0.178 ± 0.007 | 75.00 | 60.83 | 125.5/128 |

Paired total utility for local gain 1.25 was +3.33 ± 8.95 versus standard
(6 seeds higher, 6 lower) and -27.17 ± 5.39 versus global recency (1 higher,
11 lower). It also had fewer wins in the second mapping phase than global
recency (55.33 versus 69.00). The high-gain local setting scored about the
same overall, with more variable results. Its higher adapted frozen score
came with only 2.5/128 retention on the original mapping, indicating
near-complete reversal rather than retaining both conventions.

Broad noise used a much higher exploration fraction (0.317) than the other
conditions (0.124–0.178), so its low utility is not an exploration-matched
comparison. The clearest transfer comparison is local versus global recency:
their exploration rates were similar, while global recency performed better.
Periodic external sleep was disabled in every condition; the brain's internal
learning and regulation processes remained active.

**Decision.** Sensory-state-local action recency did not transfer its
seasonal-foraging advantage to this signaling game. The mechanism remains
opt-in and task-limited. Global action recency is a stronger comparator here,
so future work should explain when action history benefits from context-local
storage before proposing a general exploration improvement.

## Pre-registered sensory-context-overlap follow-up

To test whether varying incidental scene features diluted local action traces,
repeat signaling with fresh seeds 373, 379, 383, 389, 397, 401, 409, 419,
421, 431, 433 and 439. Compare standard noise, global recency and fixed local
recency (gain 1.25/decay 0.97) under two presentation schedules. In the
`varied` schedule, clutter and room-noise tokens vary on every trial as in the
previous transfer test. In the `repeated` schedule, a single clutter/noise
pair is shared by both lights and repeated on every trial; only the visible
light changes between contexts. The mapping, light schedule, number of trials,
feedback and action choices remain unchanged. The environment still exposes
only the raw cues and scalar outcomes. Periodic sleep remains disabled.

The primary statistic is the paired local-minus-global total-utility
difference in each schedule and their interaction (repeated minus varied).
Secondary measures are per-phase utility, exploration fraction, frozen
adaptation under the same held-out variable-clutter probes, and original-map
retention. No gain or decay tuning is allowed on these seeds. If local
recency helps only under repeated scenes, report that as a narrow context
reuse condition rather than general transfer.

**Results.** On the fresh 12-seed cohort, local recency did not catch global
recency in either scene schedule. The interaction was small relative to its
uncertainty, so repeating the same sensory scene did not explain the earlier
foraging benefit.

| Scene schedule | Condition | Total net utility | Non-greedy fraction | Phase 1 / phase 2 net |
| --- | --- | ---: | ---: | ---: |
| Varied nuisance cues | Standard | 117.67 ± 13.52 | 0.138 ± 0.006 | 81.67 / 36.00 |
| Varied nuisance cues | Global recency | 160.83 ± 4.54 | 0.166 ± 0.005 | 93.67 / 67.17 |
| Varied nuisance cues | Local recency | 128.83 ± 5.03 | 0.185 ± 0.005 | 77.67 / 51.17 |
| Repeated scene per light | Standard | 61.33 ± 12.64 | 0.109 ± 0.008 | 43.83 / 17.50 |
| Repeated scene per light | Global recency | 114.33 ± 8.66 | 0.168 ± 0.009 | 69.50 / 44.83 |
| Repeated scene per light | Local recency | 90.83 ± 7.39 | 0.209 ± 0.007 | 50.50 / 40.33 |

Local-minus-global paired utility was -32.00 ± 4.83 in varied scenes (1/12
seeds higher) and -23.50 ± 10.03 in repeated scenes (3/12 higher, 1 tie).
The schedule interaction was +8.50 ± 12.27, with no stable evidence that
repetition narrows the gap. Local recency exceeded standard utility in the
repeated condition, but also made many more non-greedy choices (0.209 versus
0.109), and still lost to global recency. It was not a matched exploration
comparison against standard.

The local treatment reached 124.1/128 frozen accuracy after reversal in the
varied schedule and 125.5/128 in repeated scenes, but retained only 3.9/128
and 2.5/128, respectively, on the original mapping. Global recency reached
125.0/128 and 123.1/128 after reversal, while retaining 3.0/128 and 4.9/128.
Thus these high adapted scores mostly reflect replacing the first mapping,
not retaining both. Standard retained more of the original convention
(20.1/128 varied; 33.0/128 repeated) at somewhat lower adapted accuracy.

**Updated decision.** Sensory-state-local recency is useful in the tested
seasonal-foraging protocol but has not transferred to signaling, even when
the same scene repeats. In signaling, global recency is more effective at a
similar exploration rate. Keep local recency opt-in and describe its benefit
as task-specific. No further tuning on signaling is justified without a new
hypothesis; the next useful comparison would change the action-space structure
under a matched task, not continue searching gains on this mapping game.

## Pre-registered action-space control

To test whether local traces fail in signaling because it offers three rather
than two choices, use fresh seeds 457, 461, 463, 467, 479, 487, 491, 499,
503, 509, 521 and 523. Run the signaling protocol with either its existing
three-chirp menu or a two-chirp menu containing the same two light-mapped
actions and omitting the no-food action. Keep the two visible lights, sampled
convention, varied nuisance cues, reversal, scalar feedback, 144 trials per
mapping and no-sleep schedule. Split the rule and observation RNG streams so
the light/clutter/noise sequence is paired across action counts within seed.
Compare standard, global recency and fixed local gain 1.25/decay 0.97. Do not
tune on this cohort.

The primary statistic is the local-minus-global paired utility difference
within each action count and its two-minus-three-action interaction.
Secondary measures are exploration rate, phase utilities, frozen adapted
accuracy and retention on the original convention. This control tests menu
size, not transfer to a separate environment.

**Results.** On the 12 fresh seeds, global recency had the highest mean total
utility in both action-space conditions. Local recency did not improve over
standard noise with either menu and remained below global recency.

| Actions | Condition | Total net utility | Non-greedy fraction | Phase 1 / phase 2 net | Frozen adapted / retained |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2 | Standard | 174.00 ± 11.43 | 0.091 ± 0.006 | 107.67 / 66.33 | 115.6 / 12.4 |
| 2 | Global recency | **198.17 ± 4.22** | 0.099 ± 0.002 | 108.67 / 89.50 | 123.5 / 4.5 |
| 2 | Local recency | 175.17 ± 6.46 | 0.107 ± 0.005 | 103.50 / 71.67 | 124.1 / 3.9 |
| 3 | Standard | 124.83 ± 7.06 | 0.137 ± 0.008 | 82.33 / 42.50 | 112.2 / 15.8 |
| 3 | Global recency | **143.17 ± 4.74** | 0.167 ± 0.005 | 89.67 / 53.50 | 116.3 / 11.7 |
| 3 | Local recency | 112.00 ± 6.40 | 0.187 ± 0.007 | 74.67 / 37.33 | 116.1 / 11.9 |

Local-minus-global paired utility was -23.00 ± 5.54 for two actions (0/12
seeds higher) and -31.17 ± 7.58 for three actions (1/12 higher). The
two-minus-three-action interaction was +8.17 ± 9.91 and does not indicate a
reliable binary-menu rescue. The local treatment also explored slightly more
than global recency in each menu size. As in the original transfer, adapted
accuracy was high while retention of the old mapping was low; this reflects
reversal rather than preserving both mappings.

**Final assessment.** The sensory-local trace improved seasonal-foraging
utility in its fixed 12-seed replication and accelerated first-safe-meal
acquisition in a matched switch branch. It did not transfer to signaling
under varied or repeated scenes, and changing the menu from three actions to
two did not make it outperform global recency. The supported conclusion is
task-specific usefulness in seasonal foraging, not a general exploration
advantage. Keep it opt-in; further work would need a new mechanistic hypothesis
and a different task before more parameter search is justified.
