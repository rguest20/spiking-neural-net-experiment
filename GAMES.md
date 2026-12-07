# Game experiments

> **Branch and evidence status:** This document preserves measurements from
> earlier versions of the experiments. Results involving `SpikingChoice`,
> `SleepLattice`, `recurrent_readout`, `SleepMemory`,
> `ActionMemory`, `WakeVeto`, `PlanningBrain`, `CueGuide`, `ContextAttention`,
> `InspectionPolicy`, prototype consolidation, external cue/working-memory
> latches, or Python planning and feature selection are historical scaffolded
> results. Those implementations and their legacy CLI modes have been removed
> from this branch; the old measurements cannot be reproduced here and are not
> evidence of capabilities acquired by the neural learner. Current
> demonstrations use growing `SpikingBrain` instances with recurrent sensory
> learning enabled by default, and sensory-only observations of witnessed
> actions/outcomes; they assign no direct motor credit to a witnessed action.
> Historical fixed-hash/direct-credit scores below are not current results.
> See [FAILURE_MODES.md](FAILURE_MODES.md)
> for the current shared-brain failures.

Run the Python games from the repository root. Each seed controls the simulator and the agent's sampling. `--trace` prints selected observations, choices, and consequences.

The ordinary game names run their shared-neural implementations. There is no
`-legacy` game variant on this branch. The `-shared` names remain aliases;
`all` runs each ordinary game once, not the aliases. Each standalone game
starts a fresh brain unless supplied one programmatically; use
[`experiments.fixed_lifetime`](experiments/fixed_lifetime.py) for a single
fixed-size brain trained across multiple environments. The playground still
uses one brain per agent.

```sh
python3 -m experiments.games all --seeds 103 107 131 173
python3 -m experiments.games all --seeds 211 223 227 229
python3 -m experiments.games foraging --seeds 101 --trace
python3 -m experiments.games foraging-shared --seeds 17 29 47
python3 -m experiments.games dungeon --seeds 17 --trace
python3 -m experiments.games dungeon-shared --seeds 17 29 47
python3 -m experiments.games adaptive-dungeon --seeds 17 --trace
```

## Removed historical learning controls

The former game controls used external Python memory, prototype
consolidation, planning, feature selection and action policies alongside
spiking readouts. They are described below only to preserve the scientific
record; their source files and command variants are deleted. Their scores must
not be attributed to the neural learner or treated as runnable baselines.

## Learn from demonstrations in the existing games

```sh
python3 -m experiments.games.demonstrations all --seeds 1091 1093 1097 1103
```

All observers get zero self-practice. Tests use fresh scenery with learning
frozen. Historical dungeon, foraging and inspection controls used
`SleepMemory`, Python planning and feature selection; the old three-gate
protocol directly updated motor pathways. Those implementations and scores
are archived. Current shared variants present witnessed actions and outcomes
as sensory observations without direct motor credit.
Demonstration commands run shared-neural variants; the `-shared` names remain
aliases. The former legacy command variants, including `dungeon-legacy`, are
not supported. `all` runs each shared observer once, with a fresh brain for each.

### Compose a dungeon route from watched clips

The demonstrator shows each clip six times, then the observer calls sleep once. It records visible states, the demonstrator's actions and the resulting states. The frozen test counts only routes completed by the planner, with random fallback disallowed. There are 30 probes from each start per seed.

| Watched demonstrations | Start in hallway with red key | Start in courtyard empty-handed |
| --- | ---: | ---: |
| Six full routes, original readout thresholds | 0/120 | 0/120 |
| Six full routes, calibrated thresholds | 120/120 | 120/120 |
| Six hallway-to-vault clips, calibrated thresholds | 120/120 | 0/120 |
| Six vault clips and six separate key clips, calibrated thresholds | 120/120 | 120/120 |

The original readout sometimes predicted that opening from the hallway would yield treasure. Raising its lowest threshold from 0.65 to 6.2 on development seeds 17 and 19 reduced those false matches. The table uses four other seeds with that threshold fixed. The separately demonstrated vault clip is shown before the key clip in each round. Their visible hallway state connects the two, so the planner can combine the learned steps without a demonstration of the full route. Hallway-only viewing gives it no demonstrated transition for the missing prerequisite. The experiment holds the map and red lock fixed.

#### Shared-neural observation control

```sh
python3 -m experiments.games.demonstrations dungeon-shared --seeds 17 29 47 59 61 67
```

The current observer uses a growing `SpikingBrain`. It senses visible cues,
the demonstrator's action and the observed outcome; it does not retain
eligibility on the witnessed effector or directly credit that action. No
transition table, route search or planner is supplied. The external
demonstrator still follows the chosen clips, and a completed treasure clip
provides an environmental outcome observation. Six repetitions use six
sleeps. The node counts and scores below are **historical** results from a
407-node fixed-hashed observer with direct observed-action credit. They are
not reproducible results for the current observation-only implementation.

On seeds 17, 29, 47, 59, 61 and 67, frozen courtyard wins out of 30 were
2, 0, 0, 1, 0 and 1 after full-route demonstrations, versus zero in all
untrained and random controls. Hallway-only training scored 30, 30, 30, 30,
30 and 26/30 from the hallway, but at most 2/30 from the courtyard.
Separate clips scored 21, 26, 30, 30, 23 and 16/30 from the hallway and
0/30 from the courtyard. Untrained and random hallway controls scored 0/30
on all seeds. Thus observing the suffix often trained a useful local policy,
but the shared network did not reliably learn the full route or compose the
separate clips. These are different protocols and observations from the
historical planner, not a matched demonstration of equivalent capability.

### Watch a fallible forager

The demonstrator always eats the safe species and sometimes eats toxic ones. The occasional-error condition tries each toxic patch with 25% probability. The biased condition tries one of the toxic species with 80% probability and the other with 25%. One observer records the visible consequence of each meal, while the other records the choice to eat or ignore at every patch. Both use the same 60% agreement threshold and 90 watched patches per seed. The frozen probe uses a fixed season and sites absent from the demonstrations.

| Teacher and observer | Safe eats | Toxic eats |
| --- | ---: | ---: |
| Occasional errors, observe consequences | 120/120 | 0/240 |
| Occasional errors, copy choices | 120/120 | 0/240 |
| Biased errors, observe consequences | 120/120 | 0/240 |
| Biased errors, copy choices | 120/120 | 120/240 |

The imitation readout filtered out the occasional errors. The frequent bad habit passed its agreement threshold. Seeing sickness allowed the outcome learner to avoid it.

The historical `foraging-shared` results below used a 402-node fixed-hashed
lattice and direct outcome credit. In the current runner, observed meals and
other witnessed actions/outcomes are sensory inputs only; ignoring reveals no
food outcome. The separate imitation control that externally rewarded copied
actions is not part of the current observation-only result. These historical
scores are not current performance claims.
The six outcome-trained observers ate all 48 safe patches; five ate no
toxic patches and one ate eight under the occasional-error teacher. Under
the biased teacher, all ate 48 safe and zero toxic. Biased imitation ate
47-61 toxic patches. Random controls ate 18-28 safe and 47-57 toxic; untrained
results varied considerably. These data show a narrow association between
visible species marks and outcomes, not adaptation to new seasons or learned
general reasoning.

### Learn where to inspect from watched outcomes

The key associations come from watched attempts at plaques with agreeing cues. On conflicting plaques, a demonstrator tries a randomly chosen view or attempts a key immediately. The existing planner chooses its key from what it sees. `InspectionPolicy` records the observed view and terminal outcome and estimates success minus inspection cost. The control shuffles outcomes within the same visible mount and initial planning condition, keeping the actions and success totals. The historical observation interface was in the removed `experiments/scaffolding/inspection.py`.

Across four seeds, the demonstrator opened 308/768 conflicting plaques. On 384 frozen probes, the outcome-trained observer chose the helpful view and opened the lock on 384/384. The shuffled control opened 139/384 and selected no helpful views. The mount types and layouts were familiar, with fresh visit clutter.

The current `inspection-shared` observer senses witnessed views, actions and
outcomes; it receives no direct motor credit for a witnessed action. The
results below are **historical** measurements from 409-node fixed-hashed
brains with observed-action eligibility and external inspection scaffolding.
They are not results for the current growing observer. Each old brain watched
96 visits and was evaluated on
64 held-out visits. Across those seeds, frozen wins were 64, 64, 32, 61,
50 and 64/64, versus 38, 33, 10, 11, 15 and 26 untrained and 27, 21, 21,
22, 16 and 17 random. The observers inspected on 0, 0, 0, 5, 33 and 0
probes, respectively. Removing visible sigil marks reduced wins to 37, 35,
32, 32, 28 and 32; remounting gave 64, 64, 32, 61, 64 and 64. Familiar
sigils are a strong shortcut, and the low inspection counts do not establish
learned inspection strategy or spatial reasoning. A matched control shuffled
terminal successes across the same demonstrated visits while retaining each
inspection cost. It scored 32, 0, 30, 23, 32 and 55/64, respectively.

### One observed lifetime

Run `python3 -m experiments.observed_lifetime --seeds 17 29 47` for the
current protocol. It uses a growing `SpikingBrain` with recurrent sensory
learning enabled by default for the foraging, full-route dungeon and
inspection demonstrations above. Both foraging-first and dungeon-first
orders are tested; inspection comes last. Each phase uses the same budget as
its standalone protocol and frozen probes follow every phase. This is
observational practice, not self-directed game play. The environment
supplies the demonstrators, scalar outcomes and scheduling; witnessed
actions and outcomes are sensory inputs and receive no direct motor credit.
Neural eligibility, reward updates and shared synapses are in the brain.

#### Current migrated result: seed 17, dungeon first

The default-budget run was
`python3 -m experiments.observed_lifetime --seeds 17 --orders dungeon-first --modes off`.
The shared brain grew from 20 to 5,080 nodes while observing 36 dungeon
actions, 90 foraging demonstrations and 96 inspection demonstrations. The
reported `changed_weights` count of 48,071 compares initial and final edge
maps; it includes newly created or removed edges, not just modifications to
pre-existing contacts.

After all demonstrations, frozen dungeon probes timed out on 30/30 trials
from each start. Foraging scored 82 sick, 40 energy and 22 ignored out of 144,
compared with 96 sick and 48 energy before training. Inspection opened 8/32
conflicting and 32/32 agreeing plaques, using 52 inspections; before training,
it opened 0/64 and did not inspect. Removing the sigil yielded 8/32 conflicting
and 19/32 agreeing openings, with 54 inspections. The run took 26.56 seconds
and peaked at 113.56 MiB traced memory; these whole-run figures include clones
and probes and overlap other work.

This is one seed, not evidence of causal imitation or general capability.
Observed actions and outcomes were sensory inputs only; no direct motor
reward credit was applied.

> **Historical measurements:** The results below used a fixed-hash,
> 418-node shared brain. That setup has been replaced; these figures do not
> describe or reproduce the current runnable protocol. No multi-seed results
> for the current default are reported here.

For seeds 17, 29 and 47, frozen foraging safe/toxic counts after all phases
were 48/0, 48/8, 48/0 with foraging first and 48/0, 48/1, 48/0 with
dungeon first, from 48 safe and 96 toxic probe patches. They matched the
corresponding scores immediately after foraging, so those associations were
retained through the later phases. Both dungeon starts scored 0/30 after
the full-route demonstrations in all six runs: retention of a route was
not demonstrated. Final inspection wins were 64, 64 and 32/64 in either
order, with zero inspections; removing sigils reduced the first two seeds
to 31-33/64 and left the third at 32/64. This is not evidence that the
brain discovered when to inspect. A total of 1,893-1,920 plastic weights
changed per run. Traced peaks of 7.70-7.96 MiB include evaluation copies;
8.13-9.39 second wall times overlap other work and are not controlled
performance measurements. Only three seeds and one final task order were
tested, so broader retention and transfer remain open.

For per-decision failure analysis, add `--diagnostics path/to/new-trace.jsonl`.
Each JSONL record identifies the seed, mode, order, phase and frozen probe.
Dungeon records contain the observations, actions, events, motor drives
and final result (treasure, quiet or timeout) for each episode. Foraging records
include each patch's action and event; `available_outcome` is a counterfactual
evaluation label, not an observation supplied to the brain. Inspection records
contain the observations and decisions before and after a look, the outcome and
the evaluator's conflict and jam labels. The no-sigil ablation is logged separately.
`net_motor_drive` is the lattice's input to each motor on its final tick;
`relay_drive_tied` records a tie in the relay contribution before currents.
Neither alone describes all influences on motor competition.
Dungeon training records additionally show the demonstrated actions, eligible
synapse counts and summed eligibility per motor after each action, followed by
terminal reward and effective-weight changes on the eligible contacts. They
exclude any changes to other contacts and later sleep consolidation.
Traces are opt-in, may increase memory and execution time, and cannot overwrite
an existing file. They do not provide additional training or feedback.
In one seed-17 dungeon-first trace after the dungeon demonstrations, all
30 courtyard and 30 hallway probes timed out. The courtyard probes
recorded 102 `too_dark` events and only one `torch_taken` event; the hallway
probes recorded 174 `too_dark` events and one `torch_taken` event. A
representative courtyard path picked up the key, opened the door and repeatedly
tried to open the treasure without a torch. These are event counts, not
independent failures, and describe one seed; they suggest a failure to select
the torch action, not a proven cause for it.
Across seeds 17, 29 and 47 in dungeon-first order, all 180 frozen probes
from both starts timed out after dungeon training. Hallway probes recorded
1, 1 and 10 `torch_taken` events and 174, 180 and 120 `too_dark` events.
In one seed-47 hallway episode, the brain took the torch and unlocked the
door but repeatedly tried to open the treasure from the hallway instead of
entering the vault. Thus missing the torch is not the only failure mode.
In the first hallway probe after training, the net motor drives for `take` and
`unlock` were 2.979 and 2.986, respectively; the brain chose `unlock`.
For the first demonstrated full route, the final reward encountered 114
eligible contacts, including contacts for all four demonstrated actions.
This motivates examining credit assignment and shared sensory collisions,
but does not by itself establish which caused the error.

As an additional diagnostic, removing both unfamiliar scenery marks only during
frozen dungeon probes, while retaining the same 418-node brains and training,
still yielded 0/30 successes for both starts in all three seeds. In the hallway,
torch-taken event counts fell from 1, 1 and 10 to zero, while `too_dark` counts
rose from 174, 180 and 120 to 240 in each seed. This changes the input
distribution and is not a clean isolation of hash collisions; it rules out
neither interference nor other causes.

### Learn which gates to avoid from rejections alone

The former `three-gates-legacy` command is obsolete; the current
demonstration runner provides the shared-neural variant only.

Each of three familiar cues has one accepting gate and two rejecting gates.
The simulator assigns the accepting gates separately for each seed; the
demonstrator always picks a rejecting gate. The historical experiment watched
72 attempts per seed and used rejection to weaken the synapses to a witnessed
gate. The current path instead senses the demonstrated gate and rejection
without motor credit. Evaluation uses familiar cues with unfamiliar
distractors.

The current demonstration path senses the witnessed gate and rejection as
features; it does not weaken or credit a motor pathway for the demonstrated
gate. The results below are archived measurements from the earlier direct
motor-credit protocol.

| Demonstrations | Correct | Chose a gate it watched fail for that cue |
| --- | ---: | ---: |
| None | 130/360 | — |
| Only one wrong gate per cue | 183/360 | 0/360 |
| Both wrong gates per cue | 360/360 | 0/360 |
| Both wrong gates per cue, actions only | 0/360 | 360/360 |

Seeing one failure repeatedly was enough to avoid that gate and left two viable alternatives. Showing both failures identified the remaining gate through elimination. This experiment tests choice among three actions with a fixed cue vocabulary and one accepting gate per cue.

`three-gates-shared` uses an injectable, organically growing `SpikingBrain`.
Its current implementation presents the demonstrator, attempted action and
rejection as sensory experience without motor credit. The node counts below
come from the earlier 403-node fixed-hashed implementation and do not describe
the current path. The historical imitation control externally rewarded
copying rejected actions.

On seeds 17, 29 and 47, frozen scores on 90 probes with unseen distractors
were 33, 38 and 25 before training; random actions scored 32, 36 and 29.
After watching one rejecting gate per cue, all three scored 30/90 and avoided
every witnessed rejection. After watching both rejecting gates, they scored
67, 85 and 77/90; imitating those rejections scored 0/90 on each seed. These
are small familiar-cue tests, not evidence of general reasoning or transfer.

## Rule-shifting foraging

[Foraging](experiments/games/foraging.py) presents a species' stable marks alongside weather and site distractors. The agent can eat or ignore the patch. Eating returns energy or sickness, and ignoring reveals no outcome for that patch. Exactly one of three species is safe at a time. The simulator changes it without an announcement and later draws sites from an unseen set.

The agent eats when it forecasts energy or when its exploration policy samples the patch. Sleep runs every four turns on the agent's clock, including across season boundaries. The runner prints correct and incorrect safe forecasts, quiet forecasts, safe and toxic eats, and a sampling-only baseline scored on the same patches. For a fitness measure with one point per safe eat and a one-point penalty per toxic eat, ignoring all patches scores zero.

The foraging half-life is 1.5 new observations per prototype. The wake veto suppresses eating after a forecast of energy is contradicted by sickness and expires at the next sleep. The risk-sensitive variant also lowers the sickness output threshold from 0.60 to 0.40 and reduces exploratory eating on a warning from 30% to 12%. If safe and toxic predictions both fire, the warning takes precedence. These policies still need to sample a patch to discover that it has become safe.

A follow-up can give the world a sensory clue that predicts rule changes and vary whether the clue is reliable. Measure the time from a reversal to the first correct safe forecast, toxic eats during relearning, and whether a familiar season can be recalled when it returns.

### Shared-neural foraging

`foraging-shared` presents the same visible marks, weather and sites to a
`SpikingBrain`. It uses outcome rewards of +1 for a safe meal, -1 for sickness
and 0 for ignoring; it does not use the legacy prototype, sampling policy or
wake veto. `play_shared` can accept an existing brain. Evaluation freezes a
copy and tests all three species at sites never seen during practice (144
patches); a random policy is scored on the training patches. The simulator
changes the safe species without announcing the season.

On standalone seeds 17, 29 and 47, frozen evaluation after the first season
ate all 48 safe patches and ignored the other 96. After season 6, seeds 17
and 47 ignored all 144 patches, while seed 29 ate eight toxic patches and
ignored the rest. The first-season frozen probe showed the same avoidance
pattern, so this is not successful retention or reversal learning. These
results are for small, structured simulations, not general foraging.

## Lock-and-key dungeon

[The dungeon](experiments/games/dungeon.py) contains a courtyard, hallway, garden, and vault. Red and blue keys look alike except for their color cue. The vault requires an unlocked door and a torch to retrieve its treasure. The game presents hand-built features for the room, inventory, and door, with interchangeable clutter.

Random practice supplies actual transitions, including failed moves. Each action-specific memory learns to predict the next visible state and the event returned by that action. A bounded breadth-first search calls those predictions to plan toward a treasure event. It replans after every move and falls back to a random move if the forecasts supply no path. Search uses the existing observations and forecast states. Frozen trials use unfamiliar scenery and multiple starting states, then change which key fits the lock.

The dungeon inputs include conjunctions of visible attributes, so a cue can distinguish states that differ by one detail. The dungeon uses more closely spaced firing thresholds than the other games because similar observations can produce close amounts of drive in competing prototypes.

The changed-lock probe compares frozen planning with and without a veto. The veto starts empty in each independent trial. Both search and random fallback honour it. This protects the agent from repeating a contradicted move in the same scene. If the transition model has no successful alternate route, the veto leaves the planner with exploration.

A follow-up can change room connections and teach state changes separately from incidental details such as the key a player is holding when they move. Test whether a new map can be learned without erasing the old one.

### Shared-neural dungeon

`dungeon-shared` is a separate experiment that presents only the room,
visible key, torch, door and scenery; it does not call the legacy transition
memory or planner. The neural policy chooses each move and receives +1 for
treasure or -1 if the episode ends without it (timeout or no action). Training begins in the courtyard,
allows 32 moves per episode, and sleeps every 16 episodes. Frozen probes use
unfamiliar scenery and three starting states, allow 10 moves, and compare
the original and changed locks with before-training and random controls. The
`play_shared` function can continue an existing brain. These probes are not
equivalent to the planner's demonstration or route-search tests.

On standalone seeds 17, 29 and 47, practice found treasure in 80, 111 and
147 of 256 episodes. Frozen original-lock probes scored 0/30 on all three
seeds, as did their untrained and random controls. The changed-lock probes
scored 0/30, 10/30 and 0/30, versus 0/30 for both controls. These start in
part with a blue key, so the changed-lock result does not establish that the
brain learned to adapt to a reversal. Practice permits more moves than the
frozen probe and is not directly comparable.

`adaptive-dungeon-shared` uses the adaptive environment's map and consumed
keys with the same neural policy and protocol. It does not expose the legacy
adaptive game's inspectable signs. On the same seeds, it found treasure in
59, 81 and 30 of 256 practice episodes; original-lock frozen probes scored
0/30, 10/30 and 10/30. Changed-lock probes scored 10/30 on each seed.
These scores do not establish adaptive planning or sign learning.

## Cooperative door

[Signaling](experiments/games/signaling.py) presents a light and clutter. A scripted partner hears one of three chirps and presses a lever. The agent observes only whether food drops. Each seed assigns chirps to levers, with one ineffective chirp. The agent scores predicted food above an unknown consequence and predicted failure below it. It occasionally tries a random chirp while learning.

The runner freezes learning before training, after initial play, immediately after the partner swaps lever assignments, and after the agent plays again. These trials measure learning and reversing an arbitrary convention through feedback from a fixed partner. A follow-up can alternate between partners with conflicting conventions and give the agent a partner identity cue.

`signaling-shared` instead uses the visible light and clutter with scalar food
feedback on an injectable shared lattice. On seeds 17, 29 and 47, frozen
scores on 128 balanced probes with unseen clutter were 128/128 after initial
training, 0/128 immediately after the switch, and 80/128, 112/128 and 88/128
after 144 further trials. Original-rule scores after reversal fell to 48/128,
16/128 and 40/128. Random switched-rule controls scored 49/128, 47/128 and
42/128. The partner and mappings are small and fixed per phase; this does not
show retention of both conflicting conventions.

## Shell game

[The shell game](experiments/games/shells.py) generates fresh marks and an independent prize position each round. During the peek, the brain sees the six marks on the winning cup together with a `prize_here` feature. It consolidates that single episode. Later, the agent probes each cup with the visible subset of its marks and chooses the cup if exactly one restores `prize_here`. If more than one cup does so, the agent records ambiguity and guesses. The runner counts choices based on completion and total wins separately, with seeded guessing as the control.

The tests vary how many marks are visible and whether the cups share four of their six marks. In the shared-mark test, a losing cup can elicit the prize feature when only common marks are visible. A follow-up can vary the delay and introduce several rounds of interference to test whether the brain retains the current peek.

The calibration experiment crosses the original prize-only memory with a version that stores the markings of all three cups at the peek, and compares default and finer firing thresholds on the same rounds. With only the prize cup stored, shared marks have frequency one in memory. When all cups are stored, a mark common to all three prototypes contributes about 0.356 to each and supplies no preference between them. Two distinctive marks contribute 1.90. Under the default thresholds, that drive activates only one excitatory relay. Its 0.60 pulse falls below the prototype neuron's 1.0 firing threshold. The calibrated tiers allow weaker distinctive evidence to win while common marks help drive all candidates equally.

`shells-shared` presents the peek and then the visible marks bound to cup
positions, without externally comparing them. Its neural policy chooses a
cup and receives the prize outcome. On seeds 17, 29 and 47, across four
conditions and 20 frozen rounds each, trained agents won 79/240, random
actions won 81/240, and the untrained probes won 96/240. New marks and prize
positions are sampled on every round. These results do not demonstrate
neural memory for the peek.

## Historical scaffolded results

The measurements in this section and the following historical-control
sections were produced by the deleted Python planners, prototype memories,
and policies described above. They are preserved as historical observations,
not rerunnable controls or neural capabilities.

Seeds `103 107 131 173` generate new practice and evaluation experiences. The worlds are small simulations with structured cues. The probes vary clutter, starting states, outcomes, or visibility within those worlds.

| Game | Result |
| --- | --- |
| Foraging | 107 safe and 170 toxic eats versus 69 safe and 153 toxic eats from the same exploratory samples alone. The score improved from −84 to −63. Always ignoring scores zero. Old safe forecasts sometimes persisted after reversals, and some new safe species never got enough samples within a season for a safe forecast. |
| Dungeon | Found treasure on 120/120 frozen trials, using predicted transitions for every move. Random moves won 0/120. With the key rule changed and learning frozen, the planner won 0/120. |
| Cooperative door | 82/240 food drops before training, 240/240 after it, 0/240 after the partner switched levers, and 240/240 after further play. |
| Shell game | With three visible marks and no overlap, completion found all 240 prizes. With two visible marks it chose no cups, and guessing found 72/240 prizes. With three visible marks and four marks shared among the cups, it found 179/240 prizes, including 154 direct choices from completion. The other 86 rounds produced competing completions and fell back to guessing. |

In the dungeon trace on seed `17`, the agent takes the courtyard key, gets the torch in the hallway, unlocks the door, and opens the chest. After the lock changes, it repeatedly tries the old key because its frozen transition memory keeps offering the same plan despite the failed unlocks.

## Wake veto and readout calibration

These comparisons use fresh seeds `211 223 227 229`.

The dungeon's frozen planner won 120/120 trials with the learned lock. After the switch, repeat forecast errors dropped from 600 to zero with the veto, and both conditions won 0/120. A separate controlled planner check supplied both successful routes and verified that vetoing the red-key unlock routed the search toward the blue key on the next decision.

| Foraging policy | Safe eats | Toxic eats | Toxic after a safe forecast | Score |
| --- | ---: | ---: | ---: | ---: |
| Original | 95 | 150 | 22 | −55 |
| Wake veto | 95 | 143 | 16 | −48 |
| Wake veto and risk-sensitive sampling | 81 | 108 | 14 | −27 |

Ignoring still scores zero. The risk-sensitive policy reduces poisoning at the cost of fewer safe meals and fewer chances to learn that a known hazard has changed.

| Shell probe | Prize-only default direct choices | Prize-only calibrated direct choices | All-cup calibrated direct choices |
| --- | ---: | ---: | ---: |
| Three visible marks, no overlap | 240/240 | 240/240 | 240/240 |
| Two visible marks, no overlap | 0/240 | 240/240 | 240/240 |
| Three visible marks, four shared among cups | 157/240 | 12/240 | 199/240 |
| Two visible marks, four shared among cups | 0/240 | 85/240 | 149/240 |

All direct choices in these trials found the prize. With three visible marks and four shared among cups, calibrating the prize-only memory produced competing completions in 228/240 rounds. Calibrating the all-cup memory produced a unique correct completion on 199/240 rounds and stayed quiet on the remaining 41.

## Wakeful adaptation in the dungeon

The historical `PlanningBrain` was an external experimental controller for prediction, planning, exploration, and feedback. The dungeon exposed the current sensory features and the result of the selected move. It supplied no lock label, correct key, or route to the controller. On feedback, the controller recorded the observed event and successor state for that action. During wake, the most recent observation overrode the consolidated forecast for the same state and action. This memory survived scene resets and expired at sleep. The transition table and search ran in Python, and the consolidated readout used spikes. The implementation (`experiments/scaffolding/planning.py`) has been removed.

The adaptive map adds a third key and consumes keys on successful unlocks. Either alternative can therefore lead to the same post-unlock state the brain learned in practice. Evaluation starts with a torch to keep that feature fixed across reversals. After 384 practice episodes with the red lock, each controller is evaluated on red → blue → red and red → amber → red under a 32-move limit per trial. The simulator changes the lock without a cue or a sleep call. The controls compare frozen planning, a wake veto, and a wake transition memory with random fallback. The repair policy searches for a reachable state where it can retest a failed action. It ranks states with a previously successful outcome first and otherwise favours nearby sensory matches. Repair targets come from the failed prediction, so the controller needs no rule about changing keys.

The sign experiment uses one controller to learn during navigation. It starts with signs for red and blue and later encounters a new amber sign. The historical `CueGuide` (`experiments/scaffolding/cue_guidance.py`, removed) associates visible marks with the action and state that actually opened the door. A sleep cycle consolidates the signs, and the subsequent probes check both older signs and the new one. If the visible marks evoke no unique learned target, the controller can spend one move to inspect the sign. A second probe includes distinctive marks in the initial view to check whether the controller can skip inspection.

On seeds `239 241 251 257`, the repair policy opened both replacement locks before sleep (8/8). The frozen, veto, and wake-memory-only controls each won 0/8 on the changed lock. The repair policy also won 8/8 when the original lock returned. The first change took 2.5 unlock attempts on average and the return took 2.0. Both averaged 11 total moves.

The same brain opened the lock on the first attempt in all 24 learned-sign trials, including the earlier red and blue signs after learning amber. It inspected in all 12 trials that started with shared marks and skipped inspection in all 12 trials that showed distinctive marks.

## Two identical doors with different rules

The historical `-legacy` game variant and its Python working-memory
scaffolds are not present on this branch.

In [Context Doors](experiments/games/context_doors.py), a sign with five arbitrary marks appears once at the start of a visit. After two to five blank corridor frames, the brain faces the same visible lock features at either door. Independent clutter accompanies the lock. There are three keys. The game permutes their roles per seed and sends only the sign features, the visible lock, and the result of trying a key. One door changes to a previously unused key after practice while visits to both doors remain interleaved.

The historical `PlanningBrain` (`experiments/scaffolding/planning.py`, removed) kept the most recent sign for the current visit and used it in both wake transition lookup and spiking recall. It cleared the sign between visits while keeping learned outcomes. This was an external Python latch holding exact sign features. The corridor presented blank frames, so the experiment measured retention with no intervening task. The test used five firing tiers up to 3.0 so the shared lock features could drive both prototypes without saturating the competition before the remembered sign arrived.

After practice and sleep, the brain receives 16 interleaved visits per door with up to three attempts per visit and no consolidation between visits. At the next sleep, the replay condition replays the latest contradictory outcome 12 times for each affected context, state, and action. Each replay comes from an actual outcome held in the brain. All conditions run single-attempt probes after sleep without new feedback, so scores reflect consolidated memory. The wake-frozen control still collects observations for sleep.

### Fresh-seed results

Each cell shows first-try openings for the changed door followed by the unchanged door.

| Policy | Before the switch | After the switch, before sleep | After sleep |
| --- | ---: | ---: | ---: |
| Context, wake updates, and surprise replay | 96/96, 96/96 | 119/128, 128/128 | 96/96, 96/96 |
| Context and wake updates | 96/96, 96/96 | 119/128, 128/128 | 48/96, 96/96 |
| Wake updates without context | 34/96, 37/96 | 63/128, 64/128 | 46/96, 23/96 |
| Context with wake updates frozen | 96/96, 96/96 | 0/128, 128/128 | 35/96, 96/96 |

With context and wake updates, the changed door first opened on the first attempt by its third visit on every seed. The very next visit to the unchanged door after the new key first worked succeeded on the first attempt in 8/8 runs with context and 0/8 without it. The replay result was measured with deterministic outcomes, where a failed key is reliable evidence of a rule change.

`context-doors-shared` presents the sign, blank frames and lock separately to
one neural lattice; it does not retain or repeat the sign in Python. Its
frozen probe balances both doors across all clutter values and delays. On seeds
17, 29 and 47, the changed door scored 4/48, 4/48 and 4/48 after reversal
practice. Ordinary neural sensing resets transient activity before the lock
decision, so these results do not establish memory for the earlier sign.

## Learn which sensory marks matter

The historical `-legacy` game variants and their Python feature-selection
scaffolds are not present on this branch.

The [distractor experiments](experiments/games/distractors.py) extend the identical-door and scripted-partner tasks. Each early sign contains stable marks, a misleading group that usually agrees with the true setting, and random marks. More random marks arrive after the sign leaves view. One of those late marks is unique to the visit. All groups use the same sensory token format. During practice the misleading group agrees with the true setting on 80% of door visits and 90% of partner visits. A separate control sees agreement on every practice visit.

The historical `ContextAttention` (`experiments/scaffolding/context_attention.py`, removed) compared success rates for the same action when a mark was present or absent. It measured how much that distinction reduced squared prediction error, pooling across actions. During the first sleep, it kept features that reached 80% of the strongest gain, requiring at least 12 observations on both sides of each split used in the score. It then consolidated the original outcomes using the selected features. The mask stayed fixed for the rest of the run. Selection and wake memory were external Python code, and filtered cues drove the spiking recall.

The probes first preserve the practice correlation, then reverse the misleading cue while keeping the actual rules intact. Neither probe supplies feedback. Later, feedback resumes and the simulator changes the rule for one door or swaps the partner's responses. The final probes freeze feedback again after consolidation.

### Fresh-seed results

| Task and condition | Familiar mix | Misleading cue reversed | After rule change and sleep |
| --- | ---: | ---: | ---: |
| Doors, retain every mark | 254/768 | 240/768 | 277/768 |
| Doors, learn which marks predict outcomes | 768/768 | 768/768 | 768/768 |
| Doors, learn with a perfectly correlated shortcut | 665/768 | 245/768 | 272/768 |
| Partner, retain every mark | 252/768 | 265/768 | 261/768 |
| Partner, learn which marks predict outcomes | 768/768 | 768/768 | 768/768 |
| Partner, learn with a perfectly correlated shortcut | 712/768 | 238/768 | 259/768 |

On all eight seeds in both tasks, the selector trained with disagreements retained all eight useful marks and discarded every misleading and random mark. After a rule change and before sleep, the unchanged door still opened first try in 256/256 visits and the changed door opened first try in 244/256. In the perfectly correlated control the selector retained both sets of marks. Once the shortcut was reversed, this control produced no plan on any of the reversed-cue probes and scored through fallback guesses.

`distractors-shared` runs both tasks sequentially on an injectable shared
brain, presenting the sign, interference and decision state separately. It
does not use the external selector or context buffer. On seeds 17, 29 and 47,
each task scored 24/48 on familiar, misleading and revised probes; the first
task remained 24/48 after the second. A fixed response can achieve 24/48,
so this is not evidence that relevant features or temporal context were
learned.

## Learn when and where to inspect

The historical `-legacy` game variants and their Python inspection policy
are not present on this branch.

In the [inspection game](experiments/games/inspection.py), a plaque displays an engraved sign and a decal. Those marks always agree during practice with the locks. After that first sleep, some decals contradict the engraving. The brain can choose a key immediately or spend one move looking from the left, right, or rim. One view shows the engraving, one shows the decal, and the other shows both again. The helpful view depends on the plaque mount. The simulator supplies the visible mount, the offered actions and costs, each resulting view, and the final lock event.

The historical `InspectionPolicy` (`experiments/scaffolding/inspection.py`, removed) learned from the terminal result. External Python code grouped outcomes by the visible mount, whether spiking recall found a plan, and which inspection was chosen, including the option to go straight to the lock. It estimated the chance of opening from observed successes and chose the option with the highest estimated success minus its cost. During practice, 30% of choices sampled an option randomly. The key associations remained frozen after their initial consolidation. Spiking recall interpreted the new view, while the external policy made the inspection decision.

Evaluation uses the same visits and a budget of one optional inspection and one unlock attempt for each controller. An opening earns one point and an inspection normally costs 0.20. The random control chooses a random view when spiking recall supplies no plan. The immediate control uses the ordinary planner and its fallback. A price probe raises the inspection cost to 0.85. The controller trained for 288 visits on key associations and 1,024 visits on inspection choices.

| Inspection policy | Agreeing marks | Conflicting marks | Inspections | Net score |
| --- | ---: | ---: | ---: | ---: |
| Learned | 768/768 | 768/768 | 768 | 1,382.40 |
| Random view when recall is quiet | 768/768 | 351/768 | 768 | 965.40 |
| Immediate choice | 768/768 | 254/768 | 0 | 1,022.00 |
| Learned, high cost | 768/768 | 249/768 | 0 | 1,017.00 |

The simulator then swaps the helpful and misleading angles on one mount. Both marks and their key associations stay the same. The full policy keeps the last 24 outcomes per option and starts a local recheck when an option estimated to be at least 80% reliable fails three successive times. It saves the old estimates for that mount and recall condition, then tests each available option three times. It replaces the estimates only if the old option fails every confirmation attempt and an alternative succeeds at least twice. Otherwise it combines the new outcomes with the saved estimates. The controls use ordinary exploration and keep either recent outcomes or all outcomes.

| Memory for inspection results | Changed mount, immediately | Changed mount, after 48 practice visits | Unchanged mount, after practice |
| --- | ---: | ---: | ---: |
| Recent outcomes and targeted rechecks | 0/384 | 384/384 | 384/384 |
| Recent outcomes | 0/384 | 141/384 | 384/384 |
| All outcomes | 0/384 | 0/384 | 384/384 |

Finally, a 10% independent jam chance perturbs feedback during 192 practice visits per seed. Across the eight seeds, 142 of 1,536 visits had a jam. These runs produced zero rechecks and the subsequent clean probes opened 768/768 locks. On an additional sweep of seeds 1000–1063, 1,204 of 12,288 visits had a jam. The learner initiated nine rechecks and confirmed zero changes, then opened 6,144/6,144 clean probes. The mounts in the probes were familiar, and the game tested relearning their inspection angles.

`inspection-shared` uses neural choices for both inspection and keys, with
terminal opening feedback and the observed inspection cost. On seeds 17, 29
and 47, all 64 frozen visits opened after 240 practice visits, but the
policies inspected only 0, 0 and 8 times. The engraving and decal have
distinct stable marks, so the marks themselves permit direct discrimination;
the score does not establish a learned inspection strategy. It also remained
64/64 after remounting. The historical policy used substantially more
practice and was not an equivalent control; that implementation and its CLI
variant have been removed.

## Transfer inspection to unfamiliar layouts

The historical `-legacy` game variant and its Python transfer prior are not
present on this branch.

[The transfer experiment](experiments/games/inspection_transfer.py) generates 30 combinations of plaque seat, bevel, and recess depth. These measurements determine the aperture position. The camera closest to that position shows the engraving. The farthest shows the decal, and the third shows both. Paint and trim vary independently across all geometries. Each seed reserves 10 entire geometry combinations, with all their paint and trim variants, for evaluation. The brain sees the sensory features and outcomes of its actions. The camera rule remains inside the simulator.

All historical controllers used the same consolidated key associations. The three learned controllers took randomly chosen inspection actions during practice with the 20 training geometries. At sleep, the removed `InspectionTransfer` (`experiments/scaffolding/inspection_transfer.py`) built a prior over inspection outcomes using experience from similar sensory profiles. One version used all visible features for similarity. The other used the removed `ContextAttention` (`experiments/scaffolding/context_attention.py`) to select features that predicted whether a given inspection helped. The prior had the weight of two observations. New feedback updated the exact mount's estimate during wake and could outweigh the prior. The prior remained fixed during held-out visits, so adaptation on one held-out mount could not change the prior for another.

The first probe freezes feedback on the held-out mounts. The same controllers then receive feedback with a budget of four visits per mount and again at twelve total visits per mount. Evaluation freezes feedback at each checkpoint. A successful opening earns one point and an inspection costs 0.20. Each visit permits at most one inspection and one unlock attempt.

| Inspection policy | Before feedback | After 4 visits per mount | After 12 visits per mount |
| --- | ---: | ---: | ---: |
| Share using learned features | 751/960 · 0.612 | 840/960 · 0.695 | 912/960 · 0.760 |
| Share using all features | 757/960 · 0.601 | 867/960 · 0.716 | 927/960 · 0.772 |
| Exact mount only | 313/960 · 0.326 | 585/960 · 0.499 | 798/960 · 0.674 |
| Random inspection | 431/960 · 0.249 | 427/960 · 0.245 | 418/960 · 0.235 |

The table shows first-try openings and net points per visit across the twelve seeds. Before feedback, the learned filter used 816 inspections and the all-feature version used 900. That saved enough inspection cost to give the learned filter a higher net score despite six fewer openings. After local practice the all-feature version had the higher score. When recall was quiet, the feature selector kept seat observations across all seeds and bevel observations on three seeds. It discarded depth, paint, and trim. Depth affects the helpful angle through its interaction with bevel, so a marginal relevance filter can discard a useful feature. When the held-out cues agreed, all controllers opened 960/960 locks with zero inspections.

`inspection-transfer-shared` now defaults to an organically growing
`SpikingBrain`; fixed injected brains remain possible for controlled
experiments. The scores below are **historical** results from a 423-node
fixed-hashed implementation. With seeds 17, 29 and 47 and 320 training
visits, each scored 160/160 on held-out geometry before rehearsal and
inspected 80, 80 and 0 times. Because the same distinguishable sigil marks
appear across geometries, those scores could be achieved without learning
the geometry-to-view relationship. After held-out rehearsal, familiar-mount
scores were 318/320, 317/320 and 320/320. They are not results for the current
growing default or evidence of geometric reasoning.

## Relational and delayed comparison games

```sh
python3 -m experiments.relational_games --game matching delayed --seeds 17 19 23 --episodes 512 --delay 2
```

[These experiments](experiments/relational_games.py) use raw traveler traits
and scalar outcome feedback; the hidden relations are used only to sample,
reward and score. The current CLI uses one organically growing `SpikingBrain`
per seed across selected games. It does not expose `--learner spiking` or
`--comparison-cues`. Older independent-circuit and externally supplied
same/different-cue results below are historical controls, not evidence that
the current brain has learned relational comparison. Frozen evaluation
includes pre-game and random-action controls.

- **Matching:** choose whether a hidden trait is the same across two travelers. Practice and evaluation contain equal numbers of matches and mismatches.
- **Two-trait:** choose whether both hidden traits match. Each pool is balanced between both matching and at least one differing.
- **Reversal:** train matching, reverse the action outcomes, and restore the original rule. Before and after each phase, score the active rule on the same held-out parties; also probe the original rule. This is an unannounced reversal, not a test of retaining two independently cued rules.
- **Delayed:** show one of 12 symbols, wait for blank ticks, and show another through the same sensory cells. The environment scores same or different. Matched and mismatched trials are sampled equally during training. Evaluation holds out four identical and four unordered distinct symbol pairs; both presentation orders are absent from practice. Every symbol appears in practice.

The paired games sample balanced hidden relation rows using the Rule Crossing simulator. Practice and held-out **full traveler pairs** are disjoint, including reversed order, but individual trait values and their combinations may overlap. Swapped probes reverse held-out travelers. They do not establish transfer to new trait values or new hidden rules.

The former `rule_crossing` `RuleBrain` table learner depended on removed
`SleepMemory` and has been deleted, along with `--learner table`. The old
relational comparison controls also supplied precomputed same/different
features; the current environment encodes each traveler's raw traits and
does not provide those relations as sensory cues.

Historical delayed-control scores used a hand-wired feed-forward circuit;
the legacy delayed-study chain and engineered reservoir are retired. The
current delayed path presents both raw symbols to the shared brain, suppresses
motors during presentation and preserves the recurrent context between the
two observations. First-value sensitivity is an output probe, not proof of an
internal memory representation. The old results below are not reproducible
from this branch. A missing motor spike counts as incorrect. Practice scores
were split by class because the number of distinct practice pairs differed.

With 1,000 trials each for matching and then delayed matching on seeds 17 and
29, the shared brain scored 27/64 and 39/64 on held-out raw matching pairs;
after delayed training it scored 4/8 on held-out delayed pairs for each seed,
with 0/12 first-value sensitivity. The historical independent controllers
scored 39/64 and 43/64 matching, 4/8 delayed and 0/12 sensitivity. The
initialization and prior experience differ. Supplying external comparisons
raised shared matching to 64/64 and 63/64, but does not demonstrate learned
comparison. With 2,000 trials and zero added blank ticks, shared delayed
matching still scored 4/8 with 0/12 sensitivity on both seeds. Existing
aversive/leaky-homeostatic plasticity also had 0/12 sensitivity after 2,000
trials at delay 2; no successful delayed-comparison mechanism is established.

### Exploratory results

With the commands above, each seed received 512 rewards per game or reversal phase. Totals below combine seeds 17, 19, and 23; they are held-out scores after training. They are small exploratory probes, not a fresh final test set.

| Game | Untrained | Random | Raw trained | Comparison-cue control |
| --- | ---: | ---: | ---: | ---: |
| Matching | 94/192 | 91/192 | 93/192 | 192/192 |
| Two-trait | 45/96 | 47/96 | 53/96 | 92/96 |
| Delayed | 11/24 | 11/24 | 12/24 | not supplied |

Despite raw matching practice reaching 336/384, held-out matching was near chance. Two-trait practice reached 190/192 while held-out performance was 53/96. Swapped held-out scores were 113/192 and 46/96 respectively. The comparison-cue results demonstrate use of externally supplied relations, not discovery of them.

In the reversal game, the switched rule scored 99/192 immediately after the switch and 103/192 after retraining. On return to the original rule, it scored 89/192 before retraining and 113/192 afterward. These results do not establish robust adaptation or retention. In delayed matching, trained outputs depended on the first symbol for 2, 0, and 0 of 12 second-symbol choices across the three seeds. The circuit did not demonstrate reliable delayed comparison. The separate circuit and small held-out set limit comparisons with the paired games.

### Fixed recurrent connections

> **Historical, not reproducible from this branch:** The dedicated delayed-study
> runners described in this and the following sections were retired, including
> `recurrent_memory`, `reward_recurrence`, `context_adaptation`,
> `sensory_plasticity`, `learning_diagnostics`, `three_mechanisms`,
> `post_outcome`, and `temporal_memory`. The measurements below are preserved
> as historical evidence only. Their commands and experiment modules are not
> available here, and these results are not evidence of current neural
> capabilities.

The former recurrent experiment tested whether activity from the first input could persist and support delayed matching. It used the same delayed-game split, raw sensory cells, reward schedule, hidden and motor populations, initial sensory-to-hidden and motor weights, and trial budget for both conditions. The recurrent condition added sparse, randomly chosen, fixed signed connections between hidden neurons. The wiring did not depend on symbol identity or the matching rule. Only motor links learned from reward; the recurrent connections did not learn. The post-training ablation temporarily zeroed those links and repeated the frozen held-out probe.

For each first symbol, the activity probe records hidden spikes immediately before the second observation. The table counts symbols producing at least one hidden spike; distinct spike patterns are also reported by the command. This does not measure subthreshold potentials, nor does it prove the retained activity is used to compare inputs. Each seed has only eight held-out pairs, so these results remain exploratory.

| Blank ticks | Condition | Untrained | Random | Trained held-out | Reversed order | After recurrence ablation | First symbols with pre-second hidden spikes |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | No recurrence | 21/48 | 25/48 | 21/48 | 22/48 | not applicable | 0/72 |
| 2 | Recurrent | 21/48 | 25/48 | 23/48 | 20/48 | 23/48 | 72/72 |
| 5 | No recurrence | 21/48 | 25/48 | 18/48 | 19/48 | not applicable | 0/72 |
| 5 | Recurrent | 21/48 | 25/48 | 22/48 | 23/48 | 22/48 | 21/72 |

At two ticks, each recurrent circuit produced 12 distinct pre-second spike patterns for the 12 first symbols; the non-recurrent circuits produced one empty pattern. Activity decayed more often by five ticks. Neither condition reliably learned delayed comparison, and removing recurrence after training did not reduce the aggregate held-out score. These results support transient input-dependent activity, not successful neural comparison or a causal improvement in performance. The simultaneous-traveler games and cross-task retention were not tested by this experiment.

### Reward-modulated recurrent plasticity

The historical reward-trace lattice (`brain/reward_plasticity.py`) tracked recent presynaptic spikes and postsynaptic spikes on existing recurrent links. Each trace decayed by 0.8 per tick and was capped at one. Positive reward increased an eligible link's magnitude; negative reward decreased it, at rate 0.01, with fixed polarity and magnitude bounded by one. This was a general local co-activity rule; it did not calculate whether symbols matched. Updates were applied in batches of 16 trials, including the final partial batch.

The former experiment compared identical initial circuits and input schedules with fixed recurrent weights, actual reward-gated recurrent weights, and rewards shuffled across each batch before updating recurrent weights. Motor links received actual reward online in all conditions. Each condition generated its own rewards from its own actions, so the shuffled control preserved its batch's reward counts but was not a replay of another condition's feedback. The game supplied only raw symbols and outcomes.

Frozen probes include held-out pairs, reversed order, and post-training recurrent-link ablation. A diagnostic varies the first symbol while holding the second fixed and counts how many second symbols produce different hidden spike patterns immediately after the second input. This external diagnostic does not train the circuit or establish that a comparison was learned.

| Blank ticks | Recurrent learning | Untrained | Random | Held-out | Reversed | Ablated |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | Fixed | 24/48 | 24/48 | 21/48 | 21/48 | 23/48 |
| 2 | Reward | 24/48 | 24/48 | 20/48 | 21/48 | 25/48 |
| 2 | Shuffled reward | 24/48 | 24/48 | 21/48 | 21/48 | 25/48 |
| 5 | Fixed | 24/48 | 24/48 | 18/48 | 20/48 | 20/48 |
| 5 | Reward | 24/48 | 24/48 | 20/48 | 19/48 | 23/48 |
| 5 | Shuffled reward | 24/48 | 24/48 | 20/48 | 16/48 | 22/48 |

Across the six seeds, all 964 recurrent links changed in each plastic condition, but none changed in the fixed condition. At two ticks, mean absolute changes were approximately 0.414 with actual reward and 0.319 with shuffled reward. The hidden post-second diagnostic was sensitive to the first input for all 72 second-symbol probes even before training, in all conditions. At five ticks, pre-second spikes occurred for 22/72 first-symbol presentations with fixed weights, 47/72 with reward, and 66/72 with shuffled reward.

The reward-gated rule changed synapses but did not outperform the controls on held-out matching. For two-tick practice, its frozen policy chose correctly for 48/48 same-symbol pairs but only 71/372 different-symbol pairs. The small test sets, fixed sensory-to-hidden weights, and this particular eligibility rule limit the conclusion: the experiment does not show that recurrent plasticity generally cannot work. It also does not test transfer, retention across games, or relational XOR (now Level 6) with simultaneous travelers.

### Activity-dependent neuronal context

In the historical opt-in node mechanism (`brain/lattice.py`), each spike added 0.5 to that node's adaptation state. At every tick, including refractory ticks, the state decayed by a factor of 0.8; values below 0.000001 were cleared. The state increased the firing threshold, temporarily changing how the node responded to subsequent drive. It depended only on the node's own spikes, not symbol identities, match labels, or game rules.

The former experiment applied adaptation to hidden nodes of the fixed recurrent circuit. Its fixed-threshold control had identical initial wiring and weights, the same raw input and trial schedule, and the same motor-learning budget. Feedback was an external outcome signal; only motor links learned from it. The threshold state was neural activity, not an external comparison. The ablation set the adaptation rate to zero while running a reset, frozen held-out probe after training, then restored it. It changed inference dynamics, not the previously learned motor weights.

| Blank ticks | Condition | Untrained | Random | Held-out | Reversed order | Adaptation ablated |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | Fixed threshold | 23/48 | 25/48 | 25/48 | 25/48 | not applicable |
| 2 | Adaptive threshold | 23/48 | 25/48 | 18/48 | 20/48 | 20/48 |
| 5 | Fixed threshold | 23/48 | 25/48 | 21/48 | 21/48 | not applicable |
| 5 | Adaptive threshold | 23/48 | 25/48 | 18/48 | 18/48 | 20/48 |

At both delays, the adaptive circuits retained nonzero hidden-node adaptation for all 72 first-symbol presentations, with 12 distinct adaptation patterns per seed. This is a measurement of local state, not evidence that the network learned a comparison. The post-second hidden spikes varied with the first symbol for all 72 second-symbol probes in both conditions even before training. At two ticks, the trained action changed with the first symbol for 67/72 second-symbol probes with adaptation versus 22/72 with fixed thresholds. Despite this increased sensitivity, adaptive held-out matching was worse, and disabling adaptation after training did not lower aggregate performance. Adaptive practice scores at two ticks were 45/48 same-symbol and 166/372 different-symbol pairs.

These are exploratory results from six seeds and eight held-out unordered pairs per seed, using one adaptation setting. They do not establish that activity-dependent context generally cannot help. This experiment did not test transfer, retention across games, or relational XOR (now Level 6) with simultaneous travelers.

### Reward-modulated sensory connections

The former experiment tested whether fixed sensory-to-hidden connections limited delayed matching. For each seed it compared fixed sensory weights, reward-modulated weights, and rewards shuffled across each batch, both with and without the activity-dependent threshold mechanism above. Conditions started with identical sensory, recurrent, and motor weights and used the same presentation schedule and 2,048-trial budget. Each condition generated its own rewards through its actions, so feedback could differ between conditions. The shuffled control reassigned its own rewards within each batch; motor connections still received actual rewards in every condition.

The sensory learning rule reuses [reward eligibility](brain/reward_plasticity.py): local presynaptic and postsynaptic spikes create decaying traces, and scalar outcome reward adjusts eligible weights in batches of 16. It does not receive a match label, symbol comparison, or inferred rule. The sensory links have their original initial range of 0.25–1.25, so this experiment sets the generic magnitude bound to 1.25 instead of the existing default of 1.0; initial weights are not rescaled. Fixed recurrent links remain unchanged. The environment generates raw observations and scores actions; it does not supply a solution to the network.

Scores use eight held-out unordered pairs per seed, four matching and four different; the individual symbols also appear in practice. Evaluation freezes learning, includes reversed input order, and counts missing actions as incorrect. The restored-sensory probe temporarily replaces learned sensory weights with their initial values while retaining the trained motor weights, then restores the learned sensory weights; it tests their effect at inference, not the effect of having trained with them. Random actions scored 25/48, and each untrained condition scored 21/48.

| Blank ticks | Threshold | Sensory learning | Held-out | Abstentions | Reversed | Initial sensory weights restored |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 2 | Fixed | Fixed | 22/48 | 0/48 | 23/48 | 22/48 |
| 2 | Fixed | Reward | 4/48 | 20/48 | 4/48 | 23/48 |
| 2 | Fixed | Shuffled reward | 24/48 | 0/48 | 26/48 | 22/48 |
| 2 | Adaptive | Fixed | 21/48 | 0/48 | 24/48 | 21/48 |
| 2 | Adaptive | Reward | 13/48 | 4/48 | 12/48 | 21/48 |
| 2 | Adaptive | Shuffled reward | 20/48 | 0/48 | 20/48 | 19/48 |
| 5 | Fixed | Fixed | 21/48 | 0/48 | 20/48 | 21/48 |
| 5 | Fixed | Reward | 12/48 | 12/48 | 13/48 | 24/48 |
| 5 | Fixed | Shuffled reward | 23/48 | 0/48 | 21/48 | 23/48 |
| 5 | Adaptive | Fixed | 19/48 | 0/48 | 15/48 | 19/48 |
| 5 | Adaptive | Reward | 23/48 | 0/48 | 20/48 | 22/48 |
| 5 | Adaptive | Shuffled reward | 21/48 | 0/48 | 17/48 | 22/48 |

At two ticks, fixed-threshold reward learning scored below its fixed-weight control on every seed. It changed all 2,304 sensory links across the six seeds and had mean absolute change 0.260; the shuffled control changed 2,300 links, with mean absolute change 0.149. Restoring the initial sensory weights increased the reward condition's score from 4/48 to 23/48, while its 20 abstentions account for some, not all, of its errors. With adaptive thresholds at five ticks, reward learning scored 23/48 versus 19/48 fixed and 21/48 shuffled, but the random control scored 25/48 and restoring initial sensory weights scored 22/48.

This particular local learning rule did not establish reliable matching or show that fixed sensory weights are the limiting factor. The small held-out sets, one plasticity setting, and fixed recurrent weights limit the conclusion; other general-purpose rules may behave differently. These probes do not test unseen symbols, transfer, cross-game retention, or relational XOR (now Level 6) with simultaneous travelers.

### Investigating delayed matching

The retired diagnostic runner instrumented the delayed-matching experiment without feeding its measurements or comparisons back into the network. Training, exploration, motor learning, and reward-trace updates followed the preceding experiment. Probes reset activity between trials, froze learning, and preserved the training random generator. It emitted JSON lines at zero, 512, and 2,048 training trials.

#### Reward credit and hidden activity

With fixed neuronal thresholds at two blank ticks, each seed uses the same sampling schedule for the fixed, actual-reward, and shuffled-reward sensory conditions, choosing same- and different-symbol classes with equal probability. Across seeds, all 48 untrained held-out motor decisions are tied before competition; their 27/48 score is therefore a seeded tie-breaking baseline, not evidence of learned comparison.

After 512 trials per seed in the actual-reward condition, the network gave a positive outcome on 1,586/1,602 same-symbol training trials and a negative outcome on 1,455/1,470 different-symbol trials. The average total sensory eligibility trace was 23.51 on those positive same-symbol trials and 34.97 on those negative different-symbol trials. Across all outcomes, positive trials contributed 37,778 units of trace and negative trials contributed 51,250. Reward applies to every eligible sensory connection, not just connections responsible for the chosen action. This association between larger traces and negative outcomes can bias the weight updates downward even when outcomes are nearly balanced. Different-symbol presentations activate two distinct sensory cells; repeated symbols activate the same cell. The measurements do not establish which aspect of the circuit causes the trace-size difference.

By 2,048 trials per seed, mean sensory weight fell from 0.756 to 0.582 in that condition, and 1,583/2,304 sensory links were below their initial weights. On held-out presentations, average hidden spikes immediately after the first input fell from 15.75 to 6.85, and after the second input from 14.29 to 6.04. All 18 held-out abstentions had no hidden spikes immediately before the motor decision; none had both motor neurons refractory at that decision. Held-out accuracy was 5/48. Temporarily restoring the initial sensory weights with trained motor weights raised it to 24/48; restoring initial motor weights instead yielded 15/48. These interventions change inference after training, so they do not isolate all effects of learning history.

The fixed-sensory control retained its initial weights and scored 23/48 held-out. The shuffled-reward control's mean sensory weight rose from 0.756 to 0.825 and it scored 25/48, with no abstentions. Shuffling changes the relation between trace and reward and each condition generates its own outcomes; it is not a replay of another condition's rewards.

For different-symbol training presentations in the fixed-sensory control, the first and second sensory sources had average trace masses of 19.73 and 16.24 at two ticks, but 11.79 and 21.11 at five ticks. These are aggregate local eligibility measurements, not decoded memories. They show that the credit balance changes with delay in this circuit; they do not prove that the first observation was absent or that a specific credit ratio is optimal.

#### Exploration and decoding controls

During the first 512 trials per seed in the fixed-sensory, two-tick condition, 412/779 randomly targeted motor exploration pulses resulted in the targeted motor firing. The other 367 did not: an exploration pulse contributes 1.25 drive, but it competes with learned motor drive and can lose. A targeted pulse that fires may also have selected the motor that would have won anyway, so this is not a count of changed choices.

To test this limitation, a separate control adds 64 units of current to the already randomly selected exploration motor, only when an exploration pulse is issued during training. It supplies no rule, label, or chosen answer. On six fresh delayed-game seeds, all 2,989 targeted pulses reached their selected motor in the stronger-pulse control, versus 1,650–2,124 in the corresponding standard conditions. The frozen held-out probes use no boosted pulse. Untrained held-out and random-action scores were 26/48 and 28/48 respectively.

| Threshold | Sensory learning | Standard held-out | Strong pulse held-out | Standard abstentions | Strong pulse abstentions |
| --- | --- | ---: | ---: | ---: | ---: |
| Fixed | Fixed | 24/48 | 25/48 | 0/48 | 0/48 |
| Fixed | Reward | 5/48 | 19/48 | 18/48 | 5/48 |
| Adaptive | Fixed | 16/48 | 23/48 | 0/48 | 0/48 |
| Adaptive | Reward | 16/48 | 21/48 | 2/48 | 1/48 |

The stronger pulse reduced abstentions in the fixed-threshold reward condition, but its frozen practice policy got 48/48 same-symbol pairs and only 2/372 different-symbol pairs right, versus 48/48 and 29/372 with the standard pulse. The held-out gain does not establish that it learned matching; a near-constant same-symbol choice scores about half of this balanced test. Stronger exploration alone is not a demonstrated solution.

A separate frozen contrast probe holds the second symbol and the motor tie-breaking seed fixed, compares its matching first symbol with each of the other eleven, and repeats this for all twelve symbols. It includes both practice and held-out pairs, so it is a diagnostic rather than a generalisation score. In the fixed-threshold, fixed-sensory standard condition, the post-second hidden spike pattern differed for all 792/792 contrasts across the six seeds, both before and after training. After training, motor actions differed for only 30/792 contrasts. This shows input-dependent hidden activity alongside a largely insensitive motor output; it does not establish that the hidden representation encodes a usable equality rule.

These findings are specific to this circuit, the tested reward rule, and small held-out sets. They do not test cross-game retention or simultaneous-traveler relational XOR. Potential follow-ups include testing general reward baselines, activity homeostasis, or action-linked credit with matched controls—not supplying comparison features or a task-specific decision rule.

### Local credit, exploration, and inhibitory readout

The retired experiment tested three opt-in mechanisms, separately and together:

- [Reward eligibility](brain/reward_plasticity.py) can normalize the tracked incoming traces **per postsynaptic neuron** by dividing each by the larger of one and their sum. This caps total eligible credit per target without checking input identities or outcomes. The same rule applies to positive and negative rewards.
- [Motor exploration](brain/motor.py) can select a randomly ordered motor that is not refractory and add current to the existing random exploration pulse. This experiment uses an additional current of 64. The network still integrates the drive and runs motor competition; no action is selected from a game rule. If all motors are refractory, no pulse is issued. Different circuits may need different current and a selected motor is not guaranteed to fire.
- Motor feedback can include eligible inhibitory links. Positive reward reduces inhibition of the selected motor; negative reward increases it, without reversing link polarity. The experiment randomly gives one quarter of hidden sources inhibitory links to both motors. This assignment is independent of symbol identities and outcomes. Recurrent links retain their prior random signs, so this is not a Dale's-law biological model.

The preliminary six-seed run exposed that stronger pulses could still target refractory motors; the available-motor option was added before testing fresh seeds. The fixed-threshold experiment compares all eight combinations, plus fixed sensory weights and shuffled-reward controls. Conditions share initial sensory and recurrent weights, input schedules, and training budgets; inhibitory conditions deliberately change motor-link signs. Each condition generates its own rewards. Only the environment determines success. Frozen evaluation uses eight held-out unordered pairs per seed, reversed-order probes, and inhibitory-link ablation; the same symbols also appear in practice.

In the table, each cell is held-out correct / reversed-order correct / held-out abstentions, out of 48. Random actions scored 18/48 at both delays. Untrained held-out scores were 15/48, except for inhibitory circuits at five ticks, which scored 13/48.

| Balanced credit | Strong exploration | Inhibitory readout | Two ticks | Five ticks |
| --- | --- | --- | --- | --- |
| No | No | No | 5 / 5 / 17 | 21 / 21 / 4 |
| No | No | Yes | 9 / 8 / 14 | 16 / 14 / 15 |
| No | Yes | No | 16 / 16 / 6 | 22 / 22 / 0 |
| No | Yes | Yes | 14 / 13 / 14 | 23 / 23 / 6 |
| Yes | No | No | 21 / 21 / 4 | 19 / 19 / 5 |
| Yes | No | Yes | 17 / 16 / 9 | 20 / 23 / 6 |
| Yes | Yes | No | 23 / 23 / 0 | 23 / 23 / 0 |
| Yes | Yes | Yes | 22 / 22 / 1 | 17 / 14 / 7 |
| Fixed sensory weights | No | No | 24 / 24 / 0 | 22 / 18 / 0 |
| Shuffled reward, no mechanisms | No | No | 22 / 22 / 0 | 24 / 24 / 0 |
| Shuffled reward, balanced | Yes | Yes | 20 / 21 / 0 | 21 / 24 / 4 |

At two ticks, during the first 512 trials per seed, the unbalanced baseline's average effective sensory trace mass was 26.3 for positive outcomes and 32.2 for negative outcomes. With balancing alone it was 24.1 for each. After training, mean sensory weight was 0.630 unbalanced and 0.741 balanced, versus 0.752 initially; held-out abstentions fell from 17 to 4. These are condition-specific observations, not a guarantee of balanced rewards or stable activity in every circuit.

In the full combined condition, all 3,214 selected exploration pulses fired their target at two ticks; seven of the 3,221 matched random exploration opportunities had no available motor. At five ticks, 3,112 selected pulses fired their target and 109 opportunities had no available motor. The standard baseline fired the target on 1,690/3,221 pulses at two ticks. The counts measure whether the targeted motor fired, not whether the pulse changed what it would otherwise have done.

At two ticks, inhibitory readout alone produced different motor actions on 88/792 frozen first-input contrasts versus 33/792 in the baseline. This did not demonstrate reliable comparison: held-out scores were 9/48 and 5/48 respectively. With all three mechanisms, only 16/792 contrasts produced different actions, and practice scored 48/48 same-symbol pairs but 8/372 different-symbol pairs. Removing the learned inhibitory links at evaluation changed the combined held-out score from 22/48 to 23/48 at two ticks and from 17/48 to 18/48 at five ticks. These small ablations do not show a useful inhibitory contribution.

With the earlier activity-dependent thresholds enabled, an independent six-seed subset yielded the following held-out scores out of 48; random actions scored 24/48 at both delays.

| Condition | Two ticks | Five ticks |
| --- | ---: | ---: |
| No mechanisms | 19 | 20 |
| Balanced credit only | 22 | 21 |
| Strong exploration only | 20 | 18 |
| Inhibitory readout only | 20 | 20 |
| All three | 21 | 21 |
| Fixed sensory weights | 22 | 15 |
| All three, shuffled sensory rewards | 23 | 21 |

The local balancing and exploration mechanisms addressed their measured failure modes in these tests, but the inhibitory pathway did not establish reliable neural comparison. The full combination did not outperform the relevant controls consistently, and output contrasts include practice pairs as well as held-out pairs. Results are exploratory: the held-out sets are small, no unseen-symbol or cross-game transfer was tested, and simultaneous-traveler relational XOR was not tested.

### Post-outcome neural time

The retired experiment tested a limited prerequisite for reflection: continued neural activity after an outcome. It used the two-tick delayed-matching task with fixed recurrent connections, normalized sensory eligibility, and stronger exploration. The environment sampled raw symbol pairs, evaluated the action and returned its scalar outcome. No comparisons, inferred hypotheses, correct actions, or replay were supplied to the circuit.

Each condition starts from the same circuit and presentation schedule per seed. Two additional fixed, randomly wired sensory neurons can signal the observed positive or negative outcome. They are present in every circuit and are used only during the post-outcome window. The motor links receive the actual reward immediately in every condition. Sensory eligibility is sampled either immediately or after four ticks and used for reward updates in batches of 16:

| Condition | Post-outcome ticks | Sensory credit |
| --- | --- | --- |
| Immediate | None | Trace at the decision |
| Wait, frozen credit | Four blank ticks | Trace at the decision |
| Wait, evolving credit | Four blank ticks | Trace after the window |
| Wait, neutral cue | Four ticks, same cue for both outcomes | Trace after the window |
| Wait, outcome cue | Four ticks, separate cues for positive and negative outcomes | Trace after the window |
| Wait, shuffled sensory reward | As outcome cue | Trace after the window, reward shuffled within each batch |

The frozen-credit wait controls for the additional ticks; the neutral cue controls for additional sensory stimulation without distinguishing outcomes. In the shuffled condition, the outcome cue and motor updates still use the real outcome; only sensory-credit rewards are shuffled. Each condition generates its own outcomes from its own actions, so feedback sequences need not match. Eligibility traces evolve during the window, but no synaptic updates occur during it. A cue spike reports the experienced outcome, not the correct action or a comparison between observations.

The window is externally scheduled after every outcome; the network cannot choose when or whether to wait. It does not construct an explicit hypothesis, and activity during the window is not evidence of reflection. The experiment measures hidden spikes and trace mass as well as frozen scores on eight held-out symbol pairs per seed, their reversed order, and practice pairs split by class. The same held-out pairs are repeatedly probed at the checkpoints, so these are exploratory measurements, not an untouched final test. Symbols occur in practice. It does not test broader scene observations, relational XOR, transfer, or retention across tasks.

On the four specified seeds, all conditions scored 15/32 held-out before training:

| Condition | After 512 | After 2,048 | Reversed at 2,048 |
| --- | ---: | ---: | ---: |
| Immediate | 16/32 | 16/32 | 16/32 |
| Wait, frozen credit | 16/32 | 16/32 | 16/32 |
| Wait, evolving credit | 16/32 | 15/32 | 14/32 |
| Wait, neutral cue | 15/32 | 15/32 | 15/32 |
| Wait, outcome cue | 14/32 | 16/32 | 17/32 |
| Wait, shuffled sensory reward | 15/32 | 16/32 | 14/32 |

Across 8,192 training trials in the outcome-cue condition, at least one hidden neuron fired during the window on 7,805 trials, with 168,985 hidden spikes in total. The blank evolving-credit condition had 7,771 active windows and 62,872 hidden spikes. These totals use each condition's own learning trajectory. Despite the additional activity, outcome-cue practice scored 32/32 same-symbol and only 11/248 different-symbol pairs at 2,048 trials; the immediate condition scored 32/32 and 0/248. The equal-class held-out score can therefore be near half even when the circuit predominantly chooses one class. These small exploratory results do not demonstrate neural reflection, reliable comparison, or an improvement from the outcome cue. Longer training and other neural mechanisms remain untested.

### Two timescales for synaptic memory

The opt-in [temporal lattice](brain/temporal_plasticity.py) extends the existing reward-trace lattice with two local states on selected existing synapses:

- **Facilitation** increases when a presynaptic spike travels over the synapse, is capped at one, and decays by 0.95 per tick. When that same source spikes again, its synaptic drive is multiplied by `1 + facilitation` in this experiment. It does not change the stored weight and produces no drive without a new spike. Resetting activity clears it.
- **Stability** starts at zero and changes by `0.0005 × reward × eligibility` on feedback, bounded between zero and 0.9. It scales that synapse's subsequent reward-driven weight changes by `1 - stability`. Both positive and negative updates remain possible; negative feedback also reduces stability. This is a local metaplasticity hypothesis, not a guarantee that a useful skill has been identified or preserved. Stability persists across trial resets in a running circuit but is not saved to a model file.

Both use local neural activity and the existing scalar outcome, without a rule, inferred comparison, or externally selected action. The existing reward-credit rule still assigns feedback to eligible sensory connections without proving that each contributed to the choice. Thus it can stabilise irrelevant or incorrect connections. Facilitation here applies only to sensory-to-hidden connections; recurrent connections are fixed, while motor connections still learn from actual outcome feedback. The original APIs and experiments do not enable these mechanisms by default.

The retired runner crossed facilitation on/off with stability on/off using the same initial wiring, training schedule, and budget for each condition. Each circuit got 2,048 trials of the original delayed-matching task, 2,048 of a reversed outcome rule, and 2,048 after the original rule returned. Conditions generated their own outcomes from their own actions. Frozen checkpoints scored disjoint held-out pairs, their swapped order, and practice pairs; all symbols also appeared in practice. A missing motor spike was incorrect under either rule. These were exploratory repeated probes, not a separate untouched final set.

The memory diagnostic presents every ordered symbol pair with learning frozen, then repeats the same presentation while clearing **only** facilitation immediately before the second symbol. It counts changed hidden spike patterns and motor actions, with motor randomness matched. These pairs include practice and held-out examples, so this is an ablation of a neural mechanism, not a generalisation score. Both presentations of a symbol use the same sensory neuron: facilitation naturally favours repeated use of that neuron, an architectural inductive bias. It does not show learned comparison between separate sensory channels, unseen symbols, or simultaneous travelers in relational XOR. There is no replay or learned choice about what to remember.

In a separate two-synapse correctness probe, both weights start at 0.6. An externally scripted eligibility of one and 2,000 positive feedback events are applied only to the first synapse; its weight reaches 1.0 and stability reaches 0.9, while the other synapse's stability remains zero. After ten negative updates to both synapses, the stable condition's weights are 0.9898 and 0.5; without stability they are 0.9 and 0.5. More contradictory feedback reduces stability and can still reverse the first weight. This illustrates **local** resistance to change while an unused connection stays plastic. It is not a learned skill or a test of retaining useful behaviour.

On the four specified seeds, the untrained facilitation condition had the following hidden-pattern changes when facilitation was removed before the second observation. The control had no such changes.

| Blank ticks | Same-symbol pairs changed | Different-symbol pairs changed |
| ---: | ---: | ---: |
| 2 | 42/48 | 0/528 |
| 5 | 48/48 | 0/528 |
| 10 | 48/48 | 0/528 |
| 20 | 48/48 | 0/528 |
| 40 | 43/48 | 0/528 |

This demonstrates a lingering, source-specific effect on hidden spikes when the same sensory neuron is activated again, including after 40 blank ticks. It does not show spontaneous recall or a memory accessible to other sensory neurons. The untrained motor action never changed under this ablation at any tested delay.

After 2,048 original-rule trials per seed, frozen held-out results were:

| Facilitation | Stability | Two ticks: correct / abstentions | Ten ticks: correct / abstentions |
| --- | --- | --- | --- |
| Off | Off | 16 / 1 | 15 / 0 |
| On | Off | 15 / 2 | 16 / 4 |
| Off | On | 16 / 1 | 14 / 0 |
| On | On | 15 / 2 | 15 / 5 |

Each cell is out of 32 held-out pairs; all untrained conditions scored 13/32. In the facilitation-only condition at ten ticks, removing facilitation changed hidden patterns on 47/48 same-symbol diagnostic pairs after original training, but it never switched an actual motor action to the other action. Five cases changed between an action and no action. Across all four conditions and all three trained checkpoints at two and ten ticks, the diagnostic found no action-to-action switches under facilitation ablation; observed action changes were abstention changes. The diagnostic pairs include practice pairs and do not establish learned matching.

After reversal and restoration, abstentions increased substantially in some circuits. At two ticks, the control scored 0/32 under the restored rule with 23 abstentions; facilitation scored 15/32 with nine abstentions. The latter scored 32/32 same-symbol practice pairs and 0/248 different-symbol practice pairs, so that score does not demonstrate reliable comparison. No condition first established the original skill, so these phases cannot establish retention of a learned skill.

Stability in the full circuits remained small: after original training, the mean was 0.0036 without facilitation and 0.0034 with it at two ticks; at ten ticks it was 0.0080 and 0.0073. Local eligibility was not one on every trial and positive and negative outcomes could cancel, unlike the scripted two-synapse probe. The game results do not demonstrate useful consolidation or establish the number of successful uses required. Neither interference during the blank interval nor cross-game retention was tested.

## Report a sign after a delay

```sh
python3 -m experiments.games.delayed_report
python3 -m experiments.games.delayed_report --seeds 107 118 129 156 203 305 --delays 12 31 101
```

The current runner presents a synthetic sign and a later report cue to a
growing `SpikingBrain` with recurrent context. It learns the randomized
reporting mapping from scalar environmental outcomes; it has no separate
hand-wired ring or `recurrent_readout` implementation. The former
`brain/recurrent_readout.py` circuit has been removed. [Current game
protocol](experiments/games/delayed_report.py)

> **Historical measurements:** The following protocol, ring-circuit
> descriptions and score table are from the removed hand-wired
> `recurrent_readout` version. They are retained as history and are not
> reproducible results for the current runner.

Each phase teaches two picture-to-word associations with supplied labels, then trains actions for 128 reward trials. The second pair shares a pixel with the first pair and gets its own action mapping. The old signs receive no refresher training. Evaluation freezes weights and uses a held-out pair of pixels for each sign, four unseen clutter pixels, and delays beyond the training range of zero to four extra ticks. A one-pixel distractor from the other sign arrives after the original sign. The alternative condition presents a full competing sign instead. The scoring counts abstention as an incorrect response.

| Frozen probe | Three seeds, 8–42 extra ticks | Six fresh seeds, 12–101 extra ticks |
| --- | ---: | ---: |
| Old signs after teaching labels, before motor training | 37/72 | 78/144 |
| Old signs after first motor training block | 72/72 | 144/144 |
| Old signs after learning new ones, standard decay | 0/72 | 0/144 |
| Old signs after learning new ones, use-dependent retention | 72/72 | 144/144 |
| New signs after learning, either decay rule | 72/72 | 144/144 |
| Correct on new signs when either the handoff or recurrence is cut | 0/72 each | 0/144 each |
| Correct on new signs when transient state is cleared before go, or go is omitted | 0/72 each | 0/144 each |
| Correct with a full competing sign | 36/72 | 72/144 |

In all four controls, the original word still fired and the motor was silent on every trial. No motor fired before go. Under standard decay, the old word fell silent after overlapping sign training, locating the observed forgetting in picture recognition. The experiment uses shared pixels and motor neurons, with separate ring and motor-input synapses for each sign. It measures interference through the visual associations.

The whole-sign distractor reliably fired its word neuron. Swapping the same two signs with matched motor randomness changed the selected action on 0/36 pairs and 0/72 fresh pairs. Both rings can circulate together and the shared go cue exposes both readouts. The circuit holds a recognized cue across a delay, but the experiment leaves selecting, protecting and replacing relevant memories unresolved. Ring wiring and the read cue are designed, and trial resets clear the rings. This gives no estimate of spontaneous forgetting during an uninterrupted run. The older integrated detour remains a separate experiment with a runner-mediated sign handoff.

A separate exploratory probe taught only the second sign pair, then trained with both signs present on every reward trial. It alternated which sign came first, used the two training masks and 8–11 extra ticks, and rewarded the response associated with the first sign. After 2,048 reward trials per seed (107, 118, 129), it scored 36/72 on the held-out masks at 12, 31 and 101 extra ticks. Reversing the sign order changed 0/36 actions. Additional practice with competing signs did not yield order-sensitive behaviour under this circuit and reward rule.

## Distinguish the order of two signs

```sh
python3 -m experiments.games.temporal_order --seeds 701 709 719 727 733 739
python3 -m experiments.games.temporal_order --seeds 701 709 719 727 733 739 --interleave --sequence-rate 0.015
python3 -m experiments.games.temporal_order --seeds 701 709 719 727 733 739 --interleave --sequence-rate 0.015 --trace-decay 0.99 --rules last
```

The sign outputs still write to recurrent rings. Each output also facilitates read synapses for its own group of neurons. The facilitation decays each tick and contributes current only when the independent go neuron fires. Readout neurons with different thresholds turn that fading current into a pattern of spikes. Their projections to the motors start with equal weights. The runner presents the pictures and the go cue, then rewards the output assigned to the first or last sign according to the trial rule. It sends neither cue order nor elapsed time as input and never extracts a trace to select an action. [Synaptic dynamics](brain/read_traces.py) · [Experimental protocol](experiments/games/temporal_order.py)

Each seed assigns four signs to two actions. The circuit learns their single-sign responses, then gets 2,048 paired trials with one rule. By default the trace readouts start taking part when paired training begins. Frozen probes use different opposing-action pairings, unseen pixel masks and clutter, and gaps of 7, 13 or 19 ticks between signs. The go delays below are measured from the second sign. Each probe includes both orders of the exact same pictures with matched motor randomness. The trace-off control keeps the wiring and removes facilitation. The equalized control averages the nonzero facilitation values within each time constant while preserving which traces were active and their total strength.

| Frozen test on six seeds | 8 ticks | 18 ticks | 33 ticks | 64 ticks | 112 ticks | Single signs after training |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Trace-off sequential controls | 144/288 | 144/288 | 144/288 | 144/288 | 144/288 | 142–288/288 |
| First sign, pair-only training | 172/288 | 160/288 | 144/288 | 144/288 | 144/288 | 116/288 |
| Last sign, pair-only training | 168/288 | 164/288 | 148/288 | 143/288 | 144/288 | 164/288 |
| First sign, interleaved practice at rate 0.015 | 172/288 | 64/288 | 0/288 | 0/288 | 144/288 | 288/288 |
| Last sign, interleaved practice at rate 0.015 and decay 0.97 | 252/288 | 244/288 | 179/288 | 172/288 | 144/288 | 268/288 |
| Last sign, interleaved practice at rate 0.015 and decay 0.99 | 176/288 | 208/288 | 176/288 | 240/288 | 276/288 | 288/288 |

All single-sign checks started at 288/288. Each interleaved run includes a single-sign trial for each paired trial and uses a lower plasticity rate, so this comparison combines practice and learning-rate changes. Equalized scores were 144/288 at every delay. With decay 0.97 and pair-only first-sign training, swapped orders gave different currents at the motors in 144/144 pairs at 33 ticks, yet changed the action in 0/144. This distinguishes an order signal reaching the motors from a policy that uses it. With the interleaved first-sign condition at 33 and 64 ticks, the motor consistently selected the *last* sign.

Enabling traces during initial single-sign training (`--warmup-traces --episodes 0 --rules last`) produced 288/288 last-sign responses at each delay from 8 to 64 ticks at decay 0.97. There was no order-specific reward training in that run. Stronger facilitation of the more recent sign biases the circuit toward recency once it has learned the individual sign responses. The experiment tracks the latest activation of each sign and uses separate trained brains for the two reward rules. Reliable older-sign selection, repeated events, longer sequences, and switching between rules in one brain remain open.

### Combine decay rates

Using seeds `751 757 761 769 773 787` with `--rules last --interleave --sequence-rate 0.015`, compare `--trace-decay 0.97 0.99`, `--trace-decay 0.97 0.97` and `--trace-decay 0.99 0.99`. Each condition has two equally sized groups of readout neurons per sign and uses the same exploration current.

| Decay rates in the same circuit | 8 ticks | 18 ticks | 33 ticks | 64 ticks | 112 ticks | Single signs after training |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.97 and 0.97 | 276/288 | 276/288 | 220/288 | 208/288 | 144/288 | 271/288 |
| 0.99 and 0.99 | 168/288 | 192/288 | 160/288 | 204/288 | 216/288 | 288/288 |
| 0.97 and 0.99 | 188/288 | 188/288 | 156/288 | 156/288 | 156/288 | 275/288 |

The mixed rates gave different motor input currents for at least 132/144 order swaps at every delay, with an action change in only 12/144 pairs at 33, 64 and 112 ticks. The faster duplicate group performed better at short delays, and the slower duplicate group performed better at 112 ticks. Combining the rates extended the range of the signal available to the motor neurons. The tested reward rule did not turn that into better accuracy across delays.

## Learn how long a trace should last

```sh
python3 -m experiments.games.plastic_timescales --seeds 809 811 821 823 827 829
```

Two sensory inputs have identical recurrent rings and identical trace readouts. A cue spike starts its ring and writes its trace. A later query asks whether the cue is still timely. The circuit uses the same fixed threshold and motor links for both inputs. The game randomly assigns one input an eight-tick deadline and the other a 64-tick deadline. Both inputs see the same schedule of delay values during training. Reward goes to a timely response up to the deadline and an expired response afterward. The brain receives the cue, the query and scalar reward. [Game protocol](experiments/games/plastic_timescales.py)

The synapses start at 0.95 retention per tick. Each writes with a small random perturbation to its log time constant and keeps that active rate for the life of the trace. An attempted read makes that perturbation eligible for scalar feedback, including when the readout is silent. The update uses the reward minus a local moving average and clips the learned coefficient to 0.70–0.997. Updates affect future writes. The recurrent identity, current facilitation and learned decay remain separate state. [Local learning rule](brain/plastic_decay.py)

Each seed gets 6,144 reward trials, followed by the same number after the game swaps the deadlines. Evaluation freezes learning and uses six unseen delays per deadline, three on each side. Shuffled feedback replays the trained run's rewards in random order within each input, keeping the exposure schedule and reward totals. The scoring and response readouts are shared across the controls.

| Frozen probe | Short deadline | Long deadline |
| --- | ---: | ---: |
| Initial decay 0.95 | 24/36 | 18/36 |
| Shuffled feedback | 22/36 | 18/36 |
| Trained | 34/36 | 34/36 |
| Immediately after swapping deadlines | 18/36 | 18/36 |
| Retrained after the swap | 34/36 | 34/36 |

The mean learned coefficients were 0.92443 and 0.98922. After the swap, they moved to 0.92486 and 0.98896 on the newly assigned short and long inputs. Fixed retention at 0.80 let every held-out cue expire, and fixed retention at 0.997 treated every cue as timely. Each scored 6/12. With fewer training trials, adaptation was less reliable. A perturbation can teach little about timing when both rates make the same choice.

A separate recall pulse elicited the correct recurrent content just before the query. On 72/72 matched probes it left the trace level and the eventual action identical to the trial without recall. A fresh sensory observation restored a timely response on 33/33 probes that had correctly expired. The write and recall circuits are wired separately, and the task has one relevant event per trial. This measures learned lifetimes and the effect of recall in that circuit. It leaves source attribution and remembering longer sequences open.

## Consolidate synapses during neural sleep

```sh
python3 -m experiments.games.neural_sleep --seeds 911 919 929 937 941 947 953 967 --stable-decay 0
python3 -m experiments.games.neural_sleep --seeds 911 919 929 937 941 947 953 967 --stable-decay 0 --reversal
```

The sleep-enabled lattice checks two optional triggers at quiet boundaries. The timer reaches its limit after 48 awake simulation ticks. The saturation trigger activates when ten or more labile links are at least 0.60 on a 0.65 scale. If both apply, saturation takes precedence. The environment continues presenting lessons to the same lattice. Each sleep burst runs internally between wake ticks and finishes before the lattice returns another wake output. Continuous activity can defer sleep. [Trigger and replay code](brain/sleep_replay.py)

During each sleep phase, background pulses select from the configured association region. Learned backward links can re-evoke features, and their forward links can reactivate an association. A connection gains stable weight only when its source fires one tick before its target during replay. Sleep then scales the labile weights down and removes links with effective weight below 0.05. The effective weight is the larger of the stable and labile components. The lattice keeps its existing nodes and synapses throughout. The experiment supplies labels during wake practice. Sleep receives neither lesson pairs nor an episode list. [Teaching and evaluation](experiments/games/neural_sleep.py)

| Condition | Old signs after new lessons | New signs | Timer sleeps | Saturation sleeps | Live plastic links |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wake only | 0/64 | 64/64 | 0 | 0 | 448 |
| Timer | 64/64 | 64/64 | 248 | 0 | 192 |
| Saturation | 64/64 | 64/64 | 0 | 273 | 192 |
| Both | 64/64 | 64/64 | 44 | 239 | 192 |
| Timer without replay | 0/64 | 64/64 | 248 | 0 | 96 |
| Saturation without replay | 0/64 | 60/64 | 0 | 273 | 96 |

Each run first teaches two signs and then two more that share pixels with the original pair. Frozen probes use held-out feature combinations plus clutter. In the saturation-without-replay condition, the first block scored 40/64 before the new lessons. The other conditions scored 64/64. Each replay condition pruned 256 plastic links across eight seeds. The link counts cover both directions between features and associations and exclude fixed wiring.

In the reversal run with stable weakening disabled, each replay condition initially scored 64/64, then scored 0/64 for the new labels and 0/64 for the original labels after swapping the two names. The timer control without replay reached 64/64 on the replacement labels. Both associations can survive contradictory training when the stable component can only increase. The older prototype-based sleep experiments still run through their Python scaffolding.

### Revise consolidated associations

```sh
python3 -m experiments.games.neural_sleep --seeds 971 977 983 991 997 1009 1013 1019 --conditions timer saturation both --mixed-reversal
python3 -m experiments.games.neural_sleep --seeds 971 977 983 991 997 1009 1013 1019 --conditions timer saturation both --mixed-reversal --stable-decay 0
```

During a wake learning step, a silent association can receive input from stable links on currently firing features. If that input reaches 80% of its firing threshold and exactly one competing association fires, the active links and their reciprocal partners record a contradiction. It takes three qualifying steps before stable weight begins to fall. Each further qualifying step removes 2.5% of the current stable weight. Supporting wake activity reduces the contradiction count. A single shared feature has insufficient drive in this circuit, and ordinary recall and sleep leave the contradiction counts alone. Sleep replay can consolidate the replacement links through the existing co-firing rule. [Wake weakening and replay](brain/sleep_replay.py)

The mixed-reversal test teaches all four signs on one lattice. It gives one conflicting lesson per old sign, probes recall, then trains the swapped mapping and later restores the original mapping. The two other signs share features with the changed signs and get no refresher lessons during either change. Each row reports 64 held-out probes per column.

| Condition | Old labels after one correction | Correct after swap | Correct after swap, stable only | Other signs after swap | Correct after restoring | Other signs after restoring |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Timer, saturation or both, with weakening | 64/64 each | 64/64 each | 64/64 each | 64/64 each | 64/64 each | 64/64 each |
| Timer, weakening disabled | 64/64 | 0/64 | 0/64 | 18/64 | 36/64 | 64/64 |
| Saturation, weakening disabled | 64/64 | 0/64 | 0/64 | 8/64 | 56/64 | 64/64 |
| Both, weakening disabled | 64/64 | 0/64 | 0/64 | 26/64 | 32/64 | 64/64 |

The stable-only probe clears every labile weight on a frozen copy of the lattice. Correct recall of the replacement labels survives that ablation.

The guard is calibrated to the existing supervised sign circuit, where the paired label produces the competing spike and unrelated memories share only one feature. A more strongly overlapping cue could also reach the guard threshold. The result establishes revision under those controlled conflicts and leaves the source of corrective signals in unsupervised play open.

## Multi-agent playground

Two independent brains share a lobby, a foraging grove, a key vault and an inspection bench. Each has its own lattice, synapses, eligibility, initialization, exploration RNG and sleep clock. A sees the grove species and bench pair. B sees the vault rune. The agents exchange the same four initially arbitrary tokens. They can also remain silent. The simulator delivers the public result of an action and the shared reward at these cooperative stations. An opt-in prisoners-choice station instead supplies individual points.

Each agent defaults to a `SpikingBrain` with shared sensory relays across
its action menus. The former menu-isolated cooperative controller and its
`--legacy-brain` option have been removed; historical results below are not
reproducible from this branch. `experiments.games all` runs the shared-neural
standalone games with fresh brains; it does not transfer one brain between
them.

```sh
python3 -m experiments.games playground --seeds 17 29 --trace
python3 -m experiments.games playground --seeds 17 29 --station-only
python3 -m experiments.games playground --seeds 17 29 --condition controls --stranger-swap --different-rules
python3 -m experiments.games playground --seeds 47 59 --condition controls --stranger-swap
python3 -m experiments.games playground --seeds 47 59 --stranger-swap --different-rules
python3 -m experiments.games all --seeds 17 --rounds 40
```

Traveler traits are sensory inputs by default; `--raw-traits` is not a
supported current CLI option. Historical invocations using that flag are not
runnable as written.

| Option | Effect |
| --- | --- |
| `--rounds N` | 1,200 training turns per seed by default. A turn is one lobby negotiation or one activity (one prisoner round when enabled). Failed attempts and sleep turns advance the clock. |
| `--warmup-rounds N` | Zero by default. Before free play, the same pair practices in rotating blocks of 15 activities per enabled station, without lobby entry or depletion. Sleeping turns advance the same clock but do not count as practice; with the default three stations, 450 activities give each 150. The grove uses its initial rule during practice. |
| `--basic-training [N]` | Opt-in fixed curriculum before free choice; bare flag uses 150. `BASIC_TRAINING_STAGES` has public and private stages for each of three stations plus partner introduction (six station-stage allocations + N introduction = 7N nominal attempts). Public stages alternate actors and therefore take 2N simulator turns per station; the current scheduler runs 10N curriculum turns total before sleep interruptions. Enabling prisoners choice adds N three-round matches (3N rounds). Cannot combine with staged warmup, frozen-only runs or station-only runs. |
| `--depletion-turns N` | A depleted station recovers after 12 lobby turns by default; this can be changed independently of practice. |
| `--signal-ticks N` | Three simultaneous, two-way channel ticks per turn by default. Set one tick to test a single exchange with input traces still available across turns. |
| `--protocol original` | Use one simultaneous exchange in the lobby and one signal from the agent with the private cue at each station. The two-way conversation stays the default. |
| `--plasticity MODE` | Selects the cooperative learner's credit-assignment rules. Experimental modes include `symmetric`, `covariance`, `value` and `precision-aversive`. Value plasticity requires action-centered credit. |
| `--rewards SCHEME` | `task-outcome` (default) makes entry neutral and charges 0.20 for a missed safe patch. `legacy` restores the +0.25 entry reward and neutral misses. `neutral-entry` and `missed-harvest` isolate one change each. |
| `--spotlight` | One awake agent sees a private cue highlighting a randomly chosen ready station. A productive completion at a cooperative station earns a shared +0.25 bonus; prisoner points remain unchanged. |
| `--prisoners-choice` | Add a fourth station with three-round simultaneous cooperate/betray matches and individual points. Disabled by default. Match payoffs receive no spotlight or legacy intrinsic bonus. |
| `--prisoners-signal-ticks N` | One exchange per prisoner round by default. Larger values allow simultaneous replies before either player commits. Independent of the other stations' `--signal-ticks`. |
| `--prisoners-feedback round\|match` | `round` preserves individual terminal credit after each round. `match` delays neural feedback and delivers each player's own total once after round three, retaining ordinary eligibility between rounds. Points and payoffs are unchanged. |
| `--condition NAME` | `normal`, `disconnected`, `shuffled`, `no-observation`, `stable`, `mutual`, `random` or `controls`. Normal already has mutual adaptation. In stable, a fresh A learns with the B from that seed's normal run frozen. |
| `--sleep-every N --sleep-turns N --sleep-offsets A B` | Every 16 turns by default, first at turn 16 for A and turn 8 for B. Sleep lasts two turns. A period of zero disables sleep. |
| `--stranger-swap --recovery-rounds N --rules-seed N` | Train independent pairs under shared rules from seed 910. Clone and exchange partners, adapt for 1,200 turns by default, then repeat with the reunited originals. |
| `--different-rules` | Also exchange partners trained with their original per-seed world rules. Each stranger pair plays under A's rules. |
| `--curiosity MODE` | `none` (default), `novelty`, or `progress` applies an experimental local signal through brain plasticity during terminal credit. |
| `--credit MODE` | `relay` (default) shares predictions across a relay's motor contacts. `action` puts separate reward and curiosity predictors on each contact and enables prediction-error credit. |
| `--exploration MODE` | `standard` (default) uses 0.22 of the drive spread as a temperature floor. `broad` uses 0.5. `homeostatic` adds learned motor-rate inhibition. `terminal-homeostatic` and `reward-homeostatic` adapt inhibition from terminal outcomes. `leaky-homeostatic` discounts old motor inhibition. `local-homeostatic` stores that inhibition on the active contacts. Frozen evaluation uses learned inhibition and disables exploration noise and adaptation. |
| `--frozen` | Skip practice and use fixed weights throughout the run. Normal training already includes frozen probes and channel ablations. Seeded ordering resolves exact tied motor drives. |
| `--station-only` | Practice each station with a fresh pair and no lobby or depletion. Cooperative trials retain the legacy shortcut omitting sleep occupancy. Prisoner practice uses the real clock and pauses/resumes matches; N counts played prisoner rounds, excluding sleep interruptions. |
| `--trace` | Show sample observations at signaling and commitment, token deliveries, actions, consequences, feedback and sleep. Each agent receives only its own observations. |

The old `--intrinsic` external prediction-error bonus is not supported. Its
historical measurements are identified below and are not current CLI results.
The supported `--curiosity` modes remain local brain-plasticity signals, not
an external reward bonus.

### Prisoners choice: declarations and competing individual objectives

```sh
python3 -m experiments.games playground --prisoners-choice --basic-training 10 \
  --rounds 1200 --plasticity combined --seeds 17 29 47 59 --trace
python3 -m experiments.games playground --prisoners-choice --station-only \
  --rounds 1200 --plasticity combined --seeds 17 29 --trace
python3 -m experiments.games playground --prisoners-choice --basic-training 10 \
  --rounds 1200 --plasticity combined --seeds 17 29 47 59 --condition disconnected
```

Both agents enter `prisoners-choice` through the same freely selected lobby menu
as the other stations. Each match lasts three played rounds. In each round,
both independently choose one arbitrary utterance (or silence), receive only
the channel-delivered partner utterance, and then independently commit to
`cooperate` or `betray`. Neither sees the other's current choice before both
have committed. There is one simultaneous declaration exchange per round by
default. `--prisoners-signal-ticks N` permits longer conversations without
changing the three-round horizon, payoff table or the other stations'
conversation length.

| A's action | B's action | A's points | B's points |
| --- | --- | ---: | ---: |
| Cooperate | Cooperate | 1 | 1 |
| Betray | Cooperate | 3 | 0 |
| Cooperate | Betray | 0 | 3 |
| Betray | Betray | 0 | 0 |

By default, each brain receives **its own points** as terminal feedback after each round.
Scores accumulate over the three rounds; there is no additional match-end
reward, cooperation bonus, lying penalty, reward sharing or credit from the
opponent's payoff. The utterances have no predefined intention labels:
truthfulness, promises or trust cannot be inferred merely from a token.
Zero points remain zero, not an added punishment. Existing local learning
mechanisms may still adjust synapses in response to their prediction error.
The generic turn/reward telemetry stores the mean of the two point awards
for diagnostic aggregation only; it is never broadcast as shared feedback.

The optional `--prisoners-feedback match` delays plasticity feedback until
round three and supplies each player's own accumulated points exactly once.
Raw outcomes and scores remain observable after every round. This changes
reward timing, not the payoff rules, and adds no match-end bonus. Incomplete
matches have visible earned points but no delayed terminal feedback yet.
Sleep still clears neural eligibility normally, so credit spanning a sleep
interruption may be lost even though the environmental match resumes.

Agents observe round number, the scoreboard and raw previous choices and
points. They receive the raw result after the final round too. The environment
owns this score ledger and last-outcome display; these are explicit sensory
scaffolding, **not evidence of acquired neural episodic memory**. The brains
do not receive the payoff table, a strategy, inferred intentions or a partner's
undelivered signals. Action selection and any learned signal conventions
remain in their separate neural controllers.

Sleep pauses an unfinished free-play match without choices or points; the same
match resumes when both agents are awake. After round three, players return
to the lobby. Six completed matches deplete the station for the configured
lobby cooldown, irrespective of the actions or scores. A quiet motor output
is explicitly recorded as a no-action round with zero points for both, never
silently converted to cooperate or betray.

With this option enabled, basic training adds N complete three-round matches
before partner introduction: **14N** played practice turns rather than 11N,
plus sleep interruptions. Staged warmup rotates over all four stations in
15-round blocks, so its budget now includes prisoner rounds; a final partial
practice match is not continued into free play. `--rounds` remains an
environment-turn budget, not a guarantee of that many matches. Uniform lobby
coordination uses `ready_count / 16` with four available entry actions; the
three-station default retains `ready_count / 9` and its original initialization.

Reports keep competitive points separate from the three cooperative accuracy
measures. They show played rounds, completed matches, each player's points
and completed-match mean (maximum nine per player), wins/ties, mutual
cooperation, unilateral betrayal, mutual betrayal and no-actions. Frozen
probes play twelve complete matches with normal, `mute-a`, `mute-b`,
disconnected and shuffled channels on cloned fixed-weight agents, resetting
transient perception at the start of each match. Untrained frozen baselines
are also reported. Muting
declarations does not hide public action outcomes. Existing stranger recovery
thresholds still concern the original cooperative tasks, not a fabricated
"correct action" for this competitive game.

Normal trained-pair reports also substitute the last delivered pulse to each
listener with each token or silence. Earlier exchanges and the other
listener's delivery are preserved; an actually silent sender stays silent.
The controls use cloned frozen agents, matched clutter and random streams.
They report changes in listener choices, emitted replies and points across
the full rollout, plus first-round choice changes. Later effects can propagate
through altered outcomes and subsequent replies; they are not all isolated
same-history decisions. Changes in both players after muting are not, by
themselves, evidence of bidirectional communication.

This addition implements an environment, not a cooperation strategy.
High individual scores can result from exploitation; mutual betrayal yields
zero for both. Cooperation, meaningful declarations, strategic planning and
communication-dependent improvement must be measured rather than assumed.

#### Initial fixed-budget checks

The connected and disconnected commands above were run on all four seeds
with `--basic-training 10 --rounds 1200 --plasticity combined`, default sleep,
no spotlight and no other learning interventions. Each run had 140 played
practice turns (30 prisoner rounds), then 1,200 free-play environment turns.
These were checks of the new environment, not a search for optimal strategies.

| Training channel / seed | Free-play completed matches | Mutual cooperation / played prisoner rounds | Free-play points A / B | Final frozen connected mean points per match A / B |
| --- | ---: | ---: | ---: | ---: |
| Normal / 17 | 155 | 0/465 | 15 / 501 | 0 / 0 |
| Normal / 29 | 106 | 3/318 | 6 / 549 | 0 / 3 |
| Normal / 47 | 0 | 0/0 | 0 / 0 | 3 / 0 |
| Normal / 59 | 162 | 365/486 | 374 / 716 | 0 / 6 |
| Disconnected / 17 | 156 | 7/468 | 10 / 772 | 0 / 0 |
| Disconnected / 29 | 159 | 0/477 | 234 / 12 | 0 / 0 |
| Disconnected / 47 | 60 | 0/180 | 249 / 0 | 3 / 0 |
| Disconnected / 59 | 156 | 461/468 | 473 / 470 | 3 / 3 |

For connected-trained seed 29, muting B reduced the frozen mean from 0/3 to
0/0; muting A retained 0/3, and shuffling gave 0/3.25. This is at most
signal-sensitive **exploitation**, not evidence of honest declarations or
token-specific meanings. Connected-trained seed 47 gave 3/0 under either
mute and disconnection, and 5.75/0 with shuffled tokens. Seeds 17 and 59
retained their respective 0/0 and 0/6 means under every channel ablation.
None of the connected-trained pairs mutually cooperated in the final frozen
matches. Seed 47 never autonomously returned to this station after practice.

Untrained frozen connected means were 9/0, 2.58/3.83, 3/3 and 0/4.75 for
17, 29, 47 and 59 respectively, identical with disconnection. In particular,
untrained seed 47 already mutually cooperated on all 36 probe rounds.
Disconnected-trained seed 59 also cooperated on all 36 final frozen rounds,
so that result does not establish a need for communication. Initialization,
independent habits and training noise are important confounds. These twelve
probe matches per pair are not twelve independent training seeds.

The software tests pass; learning useful mutual cooperation and meaningful
declarations remains unresolved. No strategic planner or new neural learning
mechanism was added. Longer fixed-budget practice, matched partner swaps and
final-pulse substitutions are reasonable next controls; no trust, transfer
to harder games or general partner understanding is claimed here.

#### Longer conversations and credit across the three-round game

Two limitations motivated this follow-up. The original station forced one
exchange, even with a larger global conversation setting. More importantly,
terminal feedback cleared neural eligibility after every round, whereas the
contest's objective spans three rounds. The new options test longer dialog
and existing neural eligibility across a whole match. No learner architecture,
payoff, token meaning, preferred action or player role was supplied or changed.

The main matrix ran **64 pair-condition runs and 134,400 played prisoner
rounds** (44,800 three-round matches), excluding frozen probes, sleep pauses
and a separate CLI reproduction. Budgets were fixed at 1,200 or 4,800 rounds.
All pairs started fresh and used `combined`, standard exploration and default
sleep. Seeds 17/29 were development seeds; 47/59 were a repeatedly checked
validation cohort, not an untouched final holdout. Only prisoner practice was
forced: this is external exposure scaffolding, not autonomous lobby learning.
Frozen tests used twelve complete matches and held-out clutter.

The first development comparison varied conversation length and the existing
relay/action reward predictors. Entries below are **mean own points per
match A/B**, with no more than nine available to an individual player.

| Exchanges / credit | Seed 17 intact | Seed 17 disconnected evaluation | Seed 29 intact | Seed 29 disconnected evaluation |
| --- | ---: | ---: | ---: | ---: |
| 1 / relay | 0/0 | 0/0 | 6/0 | 6/0 |
| 1 / action | 0/0 | 0/0 | 9/0 | 9/0 |
| 3 / relay | 9/0 | 6/0 | 0/3 | 0/3 |
| 3 / action | 0/9 | 0/3 | 0/9 | 0/9 |
| 6 / relay | 9/0 | 9/0 | 0/0 | 0/0 |
| 6 / action | 9/0 | 9/0 | 0/9 | 0/9 |

Three exchanges produced some token-dependent exploitation. For seed 17 with
action predictors, replacing the final pulse to A with tokens 1, 2 or 3
instead of the effective token 0 changed all 36 listener choices, including
all twelve first-round choices, and reduced B's mean from nine to zero.
The listener did not gain points. Untrained frozen substitutions changed no
choices on all four seeds. These controls preserve silence, so a zero effect
does not distinguish an insensitive decoder from an absent incoming pulse.
Six exchanges were not consistently better. On fresh seeds, three-exchange
round-feedback pairs mostly exploited independently; seed 59's one-exchange
action-predictor pair also showed a smaller one-way signal effect. At 4,800
rounds, the development three-exchange pairs' intact/disconnected point
differences disappeared, although shuffled tokens could still affect some
choices. More practice did not guarantee continuing useful communication.

Delaying feedback to the end of the match gave a more interesting example.
After 1,200 rounds, seed 29 with relay predictors learned this frozen pattern:

| Round | A | B | Points A/B |
| --- | --- | --- | ---: |
| 1 | Cooperate | Betray | 0/3 |
| 2 | Betray | Cooperate | 3/0 |
| 3 | Betray | Betray | 0/0 |

Both earned **three points per match**, versus **one each** with B muted or
the whole channel disconnected. Substituting final token 2 to A changed
24/36 rollout choices, including 12/12 first-round choices, and reduced both
means to one. B spoke and A was silent in the first two rounds: this is
**one-way, token-dependent turn-taking**, not established two-way negotiation.
Shuffled delivery gave 2.83 points each. The uniform random-action expectation
is three each, so this is a gain over the matched muted policy, not a claim
of above-random optimal play.

Other matched three-exchange/relay/end-match runs at 1,200 rounds were:

| Seed | Connected-trained intact | Same pair disconnected | Disconnected-trained pair, connected evaluation |
| --- | ---: | ---: | ---: |
| 17 | 0/0 | 9/0 | 6/0 |
| 29 | 3/3 | 1/1 | 3/3 |
| 47 | 6/0 | 3/0 | 6/0 |
| 59 | 0/6 | 0/6 | 2/2 |

Thus communication could help, harm, or be unnecessary. Action-predictor
end-match runs were also mixed: intact means on 17/29/47/59 were 6/0, 0/0,
6/3 and 3/3, with no point cost to muting. The corresponding independently
disconnected-trained pairs gave 9/0, 1/4, 6/3 and 4/4.

At 4,800 rounds, the relay/end-match comparison was:

| Seed | Connected-trained intact | Same pair disconnected | Disconnected-trained pair |
| --- | ---: | ---: | ---: |
| 17 | 6/3 | 6/3 | 3/3 |
| 29 | 3/3 | 3/3 | 3/3 |
| 47 | 6/3 | 6/3 | 6/3 |
| 59 | 0/3 | 0/0 | 4/4 |

Some pairs took turns collecting the unilateral-betrayal payoff, yielding the
maximum joint nine points without any round of mutual cooperation. This
also occurred with independently disconnected training, so high points or
alternation alone do not prove negotiation. Seed 29 retained its turn-taking
pattern but no longer needed transmission to obtain its original point totals.
Muting changed both agents' later actions through outcome history; final-pulse
tests still supported only the earlier one-way listener effect.

A credit ablation kept the same end-match returns but cleared eligibility
after rounds one and two, leaving observations and input traces intact.
At 1,200 rounds, relay-predictor means on 17/29/47/59 became 6/0, 6/0, 6/0
and 5/2 instead of 0/0, 3/3, 6/0 and 0/6. At 4,800 rounds, development
means became 9/0 and 0/9 instead of 6/3 and 3/3. This altered who benefited
and often strengthened exploitation; it did not establish that extended
credit is universally better. Some action-predictor ablations produced
cooperation or higher joint scores too. Feedback frequency, magnitude,
habituation, input-trace timing and credit for already-earned points remain
confounds. No explicit foresight or strategic planning is claimed.

Reproduce the useful 1,200-round example through the public CLI:

```sh
python3 -m experiments.games playground --prisoners-choice --station-only \
  --prisoners-signal-ticks 3 --prisoners-feedback match --plasticity combined \
  --rounds 1200 --seeds 29 --trace
```

Repeat with seeds 17/47/59, `--credit action`, `--condition disconnected`,
or `--rounds 4800` as matched controls. The implementation also supports these
options in basic training and ordinary free play, but the isolated results
do not establish lobby transfer or retention of previously trained tasks.
The original one-exchange/per-round defaults and three-station baselines
remain available. The separate temporal-context implementation was not
modified by this investigation.

These are synaptically learned policies using fixed sensory mark-pair encoding,
short signal traces, round/score observations and ordinary eligibility. They
are not learned recurrent temporal-context representations. No promises,
trust classifier, stored opponent policy or external action sequence was added.

Finally, betrayal weakly dominates cooperation for the one-round payoff table:
it never pays less for either partner action. Knowing a partner's intention
cannot make cooperation a strictly better immediate response. Signals can
still coordinate indifferent choices, elicit cooperation or influence later
rounds, but there is no private information here that a listener needs to
decode to choose its best one-round action. A useful next, **separately labelled**
environment would have private stakes where the best response genuinely
depends on the partner's situation. That would test instrumental signaling
without awarding points merely for speech. It would be a changed game, not
a quiet alteration of these baseline payoffs.

### Learning mechanisms and experimental boundaries

- [Spiking policy](brain/cooperative.py). Raw marks and all co-present pairs activate fixed sensory pathways with no outcome-based feature selection. Relays excite the available motor pool, where the lattice selects a spike through competition. One pool handles signals throughout the playground. The non-signaling pools correspond to the effectors available for that interaction. Reward changes the eligible synapses through a normalized local update. Earlier firing remains eligible at a discount of 0.82 per later decision, allowing a station outcome to affect its preceding lobby choices and signal.
- [Environment](experiments/games/playground.py). On each conversation tick, both agents select their emissions before either sees that tick's delivery. Each agent receives pulses through its own input channel. The current task cues remain available during the exchange and the brain can respond to recent pulses. Entry is neutral under the default rewards. The station result supplies the activity reward. Mismatches, attempts to enter the same depleted station, and attempts to enter while the partner sleeps still cost 0.25. Six successful cooperative outcomes deplete a station for twelve subsequent lobby turns. Correctly ignoring a toxic patch counts toward the six and earns zero food reward. The environment publicly indicates when a partner is asleep. The awake agent can still signal, wait or attempt entry. Sleep that starts before a station activity interrupts that entry.
- [Motor eligibility](brain/motor.py) tags an agent's own chosen effector;
  witnessed effectors are not tagged or directly credited. A matching lobby
  commitment credits the agents' own actions. Each awake brain also senses the
  public outcome for its next decision, including when witnessing is disabled.
  Agents receive their own private cues and the tokens delivered by the
  configured channel.
- [Synaptic consolidation](brain/sleep_replay.py) supplies labile and stable contacts and experience-dependent weakening. At sleep, the brain walks its own recently changed contacts and consolidates labile gains. The scheduler and changed-contact queue are simulator and Python bookkeeping. This is local synaptic consolidation without assembly replay, prototype clustering or structural pruning. The contacts keep a small positive floor. Existing `ActionMemory`, `SleepMemory`, `PlanningBrain`, `ContextAttention`, wake veto and surprise replay were reviewed. The playground uses motor eligibility and synaptic consolidation for the learning path. Relay encoding and effector menus are designed parts of the architecture.
- [Controls and probes](experiments/games/playground_report.py). Practice uses Gumbel noise in the motor competition. The base temperature decays from 0.32 to a floor of 0.065, with a floor relative to the current drive spread to retain exploration when weights diverge. Unknown contacts start near a neutral weight, and positive or negative reinforcement shifts motor drive. Frozen probes disable the noise and weight updates. Explicit silence is a firing motor action. A tied drive and a quiet motor readout have their own counts. The shuffled channel resamples from each recipient's previous transmitted-token frequencies and preserves silence.
- Staged practice is an externally scheduled experimental control, not an acquired station preference. It retains each agent's separate weights, eligibility, exploration stream and sleep schedule. Practice is interrupted when either agent sleeps; free play resumes on the same clock. A schedule with no shared awake time is rejected. Frozen post-warmup probes use the initial grove rule, and final probes use the reversed rule; directional ablations do not train either brain.
- Environment, initialization, exploration and channel sampling have separate random streams. Each station and role has its own environmental stream, so a visit to another station does not shift its samples. Frozen free play starts with a fresh lobby and uses 200 turns. Balanced frozen probes force the station and sensory state for evaluation only, using twelve examples per species, rune or pair state and clutter marks withheld from practice. Token substitution holds scene and tie-breaking fixed. These probes also report the dominant emissions and replies, silence and how consistent they are across clutter.

### Initial playground results

These runs used the initial implementation, where witnessing affected learning only after a mismatched lobby commitment. The follow-up below measures explicit observation during activities and its effect on the next decision.

The historical runs through the receptor plasticity comparison used the rewards now available as `--rewards legacy`.

Seeds 17 and 29 are the development cohort. Seeds 47 and 59 are the fresh cohort. Lobby figures use turns with both agents awake. A uniform policy would coordinate successfully on a ready station with probability `ready_count / 9` on each such turn. The tables count only ready entries. A reward figure includes lobby feedback plus activity reward, counted once per shared outcome.

| Normal seed | First 200 lobby | Final 200 lobby | Whole run lobby | Grove | Vault | Bench | Reward per turn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | 52/102 | 54/97 | 330/583 | 0/1 | 0/0 | 162/318 | +0.011 |
| 29 | 63/93 | 67/85 | 379/542 | 178/360 | 0/0 | 0/0 | −0.003 |
| 47 | 40/118 | 71/83 | 385/542 | 182/341 | 0/3 | 6/16 | +0.011 |
| 59 | 58/96 | 71/84 | 373/546 | 160/355 | 0/1 | 0/0 | −0.017 |

| Condition | Development lobby | Development frozen grove / vault / bench | Fresh lobby | Fresh frozen grove / vault / bench |
| --- | ---: | --- | ---: | --- |
| Normal / mutual | 709/1125 | 48/72 · 24/72 · 24/48 | 758/1088 | 48/72 · 33/72 · 24/48 |
| Disconnected | 746/1093 | 48/72 · 24/72 · 24/48 | 774/1067 | 48/72 · 28/72 · 24/48 |
| Shuffled | 749/1083 | 48/72 · 24/72 · 24/48 | 702/1130 | 46/72 · 26/72 · 24/48 |
| No observation | 716/1121 | 36/72 · 24/72 · 24/48 | 672/1158 | 48/72 · 31/72 · 36/48 |
| Stable partner | 721/1099 | 48/72 · 24/72 · 24/48 | 852/978 | 48/72 · 27/72 · 24/48 |
| Uniform random | 444/1431 | 39/72 · 22/72 · 21/48 | 456/1431 | 36/72 · 31/72 · 30/48 |

Lobby coordination exceeded the uniform baseline, including with the channel disconnected. Token substitution changed neither partner's commitment on any of the 48 tested lobby scenes per normal seed. The policies frequently selected the same preferred station, persisted at depleted stations and often revisited them after recovery. Leadership cannot be inferred from these synchronous exchanges. The vault received four visits across the four normal runs, too little exposure to evaluate sustained bidirectional communication in free play. Normal play produced +2.75 total reward across 4,800 turns, with −140 from station activities alone.

The default grove agents earned 247 safe meals and 385 toxic meals across training. Seed 59 met a transient post-reversal criterion at turn 838. The criterion uses a rolling 24 grove visits with at least four safe patches, a majority of safe patches eaten, positive food reward and accuracy above always ignoring. In frozen probes all four pairs ignored every patch, missing 48 safe meals while avoiding 96 toxic ones. The fresh seed 59 vault probe scored 21/36 intact, 15/36 disconnected and 10/36 shuffled, with 13/36 for the untrained pair. That pair had made one unsuccessful vault attempt during free play. Its held-out difference is too weak to attribute to acquisition of a useful convention across the playground.

All normal runs scheduled 74 sleeps for A and 75 for B, with 148 and 150 turns asleep respectively. The default schedules had zero overlap. The per-seed traces count waits, partner-unavailable entries, interrupted visits, and consolidation and observed-failure updates. A reward from a station could reach an earlier signal during practice. The observation-disabled control showed no consistent cost to removing watched attempts.

### Isolated stations and signal interventions

| Isolated practice and frozen test | Seed 17 intact / disconnected / shuffled | Seed 29 intact / disconnected / shuffled |
| --- | --- | --- |
| Grove | 24/36 · 24/36 · 24/36 | 24/36 · 24/36 · 24/36 |
| Vault | 24/36 · 12/36 · 12/36 | 24/36 · 12/36 · 14/36 |
| Bench | 24/24 · 10/24 · 13/24 | 12/24 · 12/24 · 12/24 |

The isolated vault result provides evidence of useful communication from B to A. The isolated bench provides evidence in the other direction for seed 17. These conventions were acquired by different pairs practicing one activity each. The free-play experiments did not show reliable communication in both directions within one pair. Some agents reused a dominant token across activities. Token reuse and stable emissions alone supplied too little evidence of meaningful polysemy.

### Stranger compatibility, interference and optional variants

Matched-rule swaps hold both the safe species and vault mapping fixed while neural initialization and exploration vary. Recovery requires a trailing window of 200 environment turns, at least 12 eligible lobby decisions and 12 visits to each station, and accuracy above 85% in all four measures. Reunion targets the original frozen free-play performance, with the same coverage requirement.

| Matched-rule pair | Original frozen lobby | Stranger frozen lobby | Stranger final 200 lobby | Reunited frozen lobby |
| --- | ---: | ---: | ---: | ---: |
| A17 and B17 | 60/92 | 0/152 | 54/97 | 60/92 |
| A29 and B29 | 76/76 | 0/152 | 53/99 | 54/98 |
| A47 and B47 | 45/107 | 0/152 | 75/78 | 0/152 |
| A59 and B59 | 76/76 | 0/152 | 48/104 | 0/152 |

No pair met the all-station recovery criterion. The matched-rule collapse was consistent with incompatible station preferences in the lobby. Fresh seed 47 retained 24/24 balanced bench performance after reunion despite losing access to it through lobby coordination. The different-rule trials also yielded zero recovered pairs. Their initial stranger lobby results were 0/152 for each development pair and 76/76 for each fresh pair. Seeds 17 and 29 happened to share a vault permutation and differed in their second grove rule. Seeds 47 and 59 differed in both. Transfer remained poorly sampled because both of those stranger pairs stayed with the grove.

Raw-trait bench probes yielded 48/96, the same accuracy as the comparison-cue
bench in four historical runs. This supplies no evidence of relational
learning. In an earlier protocol, the now-removed external prediction-error
bonus yielded two successful switches while the previous station remained
ready across four runs, compared with 28 in normal play. This old result does
not describe a current option or establish deliberate exploration.

The two-seed normal trace took roughly 1.7 seconds, isolated evaluation roughly 1 second, and each cohort's controls and swaps roughly 7–10 seconds in the local Python 3.14 environment. The complete unit suite passed 79 tests. The next experiment can use staged exposure to every activity as an explicit control, then freeze the same pair in free play. That would test whether the integrated lattice can retain conventions that this lobby rarely lets it practice.

### Watch a partner's moves

This experiment used the channels from before multi-tick conversation.

After both lobby commitments are made, each awake agent can sense the
partner's commitment and public result. At an activity, the observer sees a
key, gate or eat/ignore action and its visible outcome. Current witnessed
actions and outcomes are sensory inputs only; no direct motor credit is
assigned to the observed effector. In the grove, an ignored patch appears as
`ignored` regardless of whether it was safe. Disconnecting the token channel
still permits seeing public moves.

The `no-observation` control removes these sensory cues. It keeps ordinary
token delivery, environmental feedback and credit for the agent's own
actions. Frozen masking removes the latest witnessed action and outcome while
retaining the same scene, received token and seeded motor ordering. The tables
below are historical results from the earlier direct observed-action-credit
path; they do not measure the current sensory-only observation protocol.

```sh
python3 -m experiments.games playground --seeds 17 29 47 59 --trace
python3 -m experiments.games playground --seeds 47 59 --condition controls --stranger-swap
python3 -m experiments.games playground --seeds 17 29 --station-only
```

| Normal seed | Station moves seen by A / B | Frozen lobby with moves visible | Frozen lobby with moves hidden |
| --- | ---: | ---: | ---: |
| 17 | 301 / 7 | 58/94 | 58/94 |
| 29 | 423 / 2 | 76/76 | 76/76 |
| 47 | 294 / 1 | 45/107 | 45/107 |
| 59 | 386 / 0 | 76/76 | 76/76 |

Masking individual move and outcome cues changed zero of 171 eligible frozen lobby decisions. Seed 47 learned a functional bench convention, reaching 24/24 in frozen balanced free-play probes. It also reached 24/24 after training with observation disabled, so that result does not establish a benefit from watching. In isolated practice, the vault scored 36/36 and 24/36 for seeds 17 and 29, respectively. Both scored 12/36 with the token channel disconnected. The current free-play roles are fixed, so the signaller's learned motor association for a witnessed move is distinct from whether it can use that association to take over the other role. No fresh-cohort stranger pair met the all-station recovery criterion. The full unit suite passed 81 tests.

### Two-way conversation during a task

Each brain has a private incoming channel driven by the other's signaling motors. Both can send one of four arbitrary pulses or stay silent on every tick, including during station activities. Both choose from the current scene and their own incoming activity. A pulse becomes available after that tick's sends, so either agent can reply on the next tick. The physical move follows the exchange. Credit from the outcome reaches earlier signaling choices through the existing eligibility traces.

The brain retains a decaying input level per pulse type. On reception it rises to one, then falls to 60% of its previous value each channel tick. It is sensed as `heard`, then `recent`, then `fading` before disappearing. A repeat refreshes just that type. The same task observation can therefore reach different motor synapses after different recent pulse sequences. This is a designed short-term input trace implemented in the brain, with learned synapses determining how the activity affects a choice. Traces can carry into the next turn and are cleared when the brain goes to sleep. A sleeping agent drops deliveries.

```sh
python3 -m experiments.games playground --seeds 17 29 47 59 --trace
python3 -m experiments.games playground --seeds 17 29 --station-only
python3 -m experiments.games playground --seeds 17 29 --signal-ticks 1
```

Frozen probes run the full exchange. Each probe presents the same scene and fixes the seeded motor ordering while substituting an incoming pulse to test reply sensitivity. A separate probe reverses only earlier pulses while holding the final pulse fixed, and checks the physical action. Normal runs include frozen checks with either or both directions muted.

In the first conversation runs, both isolated vault pairs achieved 24/36 with both channels open and 12/36 disconnected. On seed 29, substituting the first pulse changed a possible reply on 36/36 scenes for A and 24/36 for B. Reversing earlier pulses changed zero of 24 eligible vault actions on that seed. Across the four free-play seeds, every frozen station score was unchanged with either or both directions muted. The agents visited the vault six times in those four runs. The audit below reruns the controls after bringing grove depletion, public outcomes and the original channel protocol into line with the brief.

### Audit against the multi-agent brief

| Brief sections | Verification |
| --- | --- |
| 1–3 · Runner, architecture and environment | `playground` runs standalone and through `all`. Both agents keep independent lattices, plasticity, brain-owned input traces, exploration streams and sleep state while switching stations. |
| 4–8 · Channel, lobby and stations | The original protocol reproduces the station information roles and one-way signal path. The current conversation protocol supports replies in both directions without changing who can see the private scene. Grove reversal, all lobby outcomes, six-success depletion, twelve-turn recovery, vault permutations, balanced bench probes and raw traits are covered. |
| 9–11 · Learning, sleep and switching | Motor eligibility learns from each agent's own moves. Watched actions/outcomes are sensory observations, with no direct motor credit. Both agents hear public outcomes even with witnessing off. Local labile/stable consolidation remains; the removed external `--intrinsic` bonus is not a current feature. Supported `--curiosity` modes operate through local brain plasticity. |
| 12–13 · Controls and swaps | Normal and mutual are the same experiment. Disconnected, shuffled, observation-off, stable partner and uniform random have matched seeds. Matched-rule and different-rule swaps clone the original brains. The latter deterministically advances a world seed if adjacent partners would have identical rules. Frozen compatibility and lexicons are measured before and after adaptation, including reunion. |
| 14–15 · Diagnostics | The report includes a lobby lexicon grouped by public readiness, station lexicons, ties, silence, causal substitutions, station coverage, reward per turn, sleep activity, growth and pruning counts. A candidate contextual token must be selective across activities for the same agent and pass a station-level signal sensitivity check. That criterion identifies candidates for testing. |
| 16–17 · CLI and tests | The trace shows private cues as diagnostics, each emission, delivery, move, outcome, reward and sleep. Tests cover timing, privacy, direct shared outcomes, depletion, recovery, freeze, observation and swap isolation. |
| 18–20 · Integrity, progression and reporting | The environment owns the rules and scores. The earlier tables preserve the development stages and failed experiments. No game-specific decision algorithm, signal meaning or leader assignment was introduced. |

Stranger recovery still uses a 200-turn window, at least twelve samples from every station and more than 85% on all four measures. It also requires at least one safe meal in the grove window. The display separates correct avoidance and safe meals so abstaining throughout the grove cannot be reported as successful recovery. Reunion uses the original frozen pair's measured performance with the same coverage and safe-meal requirements.

```sh
python3 -m experiments.games playground --seeds 17 29 --trace
python3 -m experiments.games playground --seeds 17 29 --protocol original --trace
python3 -m experiments.games playground --seeds 17 29 --station-only
python3 -m experiments.games playground --seeds 17 29 --condition controls --stranger-swap --different-rules
python3 -m experiments.games playground --seeds 47 59 --condition controls --stranger-swap --different-rules
python3 -m experiments.games all --seeds 17 --rounds 40
python3 -m unittest discover -s tests
```

| Current normal seed | First 200 lobby | Final 200 lobby | Whole-run lobby | Frozen grove / vault / bench | Reward per turn |
| --- | ---: | ---: | ---: | --- | ---: |
| 17 | 54/100 | 55/97 | 331/584 | 12/36 · 12/36 · 12/24 | +0.011 |
| 29 | 50/108 | 49/101 | 322/599 | 24/36 · 12/36 · 12/24 | −0.021 |
| 47 | 55/104 | 57/98 | 340/577 | 24/36 · 24/36 · 0/24 | −0.004 |
| 59 | 56/103 | 58/94 | 331/584 | 24/36 · 12/36 · 12/24 | +0.009 |

| Current condition | Development lobby | Development frozen grove / vault / bench | Fresh lobby | Fresh frozen grove / vault / bench |
| --- | ---: | --- | ---: | --- |
| Normal / mutual | 653/1183 | 36/72 · 24/72 · 24/48 | 671/1161 | 48/72 · 36/72 · 12/48 |
| Disconnected | 642/1202 | 36/72 · 24/72 · 24/48 | 639/1188 | 48/72 · 24/72 · 24/48 |
| Shuffled | 647/1185 | 36/72 · 24/72 · 25/48 | 646/1193 | 47/72 · 23/72 · 24/48 |
| Observation off | 663/1173 | 36/72 · 25/72 · 24/48 | 635/1196 | 48/72 · 25/72 · 36/48 |
| Stable partner | 575/1246 | 36/72 · 24/72 · 24/48 | 564/1253 | 48/72 · 37/72 · 24/48 |
| Uniform random | 452/1409 | 37/72 · 21/72 · 25/48 | 467/1411 | 34/72 · 32/72 · 18/48 |

Current normal pairs entered ready stations on 1,324 of 2,344 eligible lobby turns. The uniform expectation on those same availability states was 681.3 entries. Replacing the latest signal or masking a witnessed move while preserving the shared outcome did not change any tested normal lobby commitments. No normal seed met the post-reversal grove recovery criterion.

Both isolated vault pairs retained 24/36 intact and 12/36 disconnected. In free play, seed 47 attempted 315 vault rounds and achieved 24/36 in frozen vault probes, falling to 12/36 when B's outgoing channel was muted, 12/36 when both were disconnected and 14/36 when shuffled. Muting A's outgoing channel left vault accuracy at 24/36. Earlier pulse order did not change the key choice in the twelve eligible reorder probes. This run demonstrates useful communication in the B-to-A direction. It leaves multi-step dependence and useful communication in both directions within one pair unresolved.

No stranger pairing met the all-station recovery criterion within the 1,200-turn budget in either rules condition. With matched rules, both development stranger pairs initially went 0/152 in the frozen lobby, while the fresh strangers scored 56/96 and 58/94. Original partners in the fresh matched-rule cohort recovered their original frozen lobby counts on reunion. Their original evaluations had incomplete station coverage, so the report leaves full retention unresolved. The different-rules swaps also began at 0/152 for all four pairings.

The original signaling protocol scored 646/1189 in the development lobby and 44/72, 26/72 and 24/48 on the frozen grove, vault and bench. The raw-trait bench scored 54/96 across all four seeds, compared with 36/96 for the comparison-cue condition. Seed 29 supplied the only above-chance raw-trait result at 18/24. Both channel mutes lowered that score, but the evaluation reused the available hair values and did not test a new relation or unseen trait vocabulary. The intrinsic bonus produced 48 switches away from an activity that was still ready, compared with 34 during normal practice. That count does not establish that the agents left specifically because the activity was predictable.

The local Python runs took roughly 11 seconds for the two-seed trace, 12 seconds for isolated practice and 54 seconds per cohort for the controls and both swap conditions while jobs ran concurrently. The complete suite passed 87 tests. A short seeded trace matched byte-for-byte across two Python hash seeds. The experiment code is in [the environment](experiments/games/playground.py), [the evaluator](experiments/games/playground_report.py), [the CLI](experiments/games/__main__.py), [the learner](brain/cooperative.py) and [the regression tests](tests/test_playground.py). The most direct follow-up is equal practice opportunity at all three stations as an explicit control, followed by frozen free play with both directional channel ablations.

### Receptor habituation and prediction-error credit

The original learner allocated the same share of an effector's update to each active contact at equal eligibility. In a controlled probe, a 10-feature cue activated 56 contacts after 120 unrewarded presentations of a common mark with varied clutter. A unit reward changed both the bias link and the previously unseen context–pulse link by 0.00750. Habituation changed the updates to 0.00169 and 0.01855 respectively.

- **Habituation.** Each relay counts its own firing during learning. Its share of the effector's update is proportional to `1 / sqrt(hits)` at equal eligibility. The total per-effector update remains bounded when more clutter is present. Rarity changes how credit is distributed, and a rare distractor can also receive a larger share.
- **Prediction error.** Each eligible relay maintains running estimates of intermediate and terminal reward. The same feedback event updates each relay's estimate once at rate 0.1 times its strongest eligibility, capped at one. Synapses use the error against the prior estimate. Zero reward can weaken a contact that expected a positive payoff. Intermediate entry feedback and terminal rewards do not share an estimate. This is a running reward baseline without bootstrapping a future state's value.
- **Accumulation.** Active contacts keep the existing 0.82 decay and add one on reactivation, capped at 1.5. Distinct emissions retain their own eligibility. A scalar outcome still reaches every eligible emission, so the mechanism leaves open which conversational step was causal.

Frozen policies leave the new firing counts, reward estimates and synapses unchanged. The comparison holds the task rules, seeds, policy exploration settings, sleep and 1,200-turn budget fixed. The five modes measure each mechanism separately and all three together.

```sh
for mode in baseline habituation prediction-error accumulation combined; do
  python3 -m experiments.games playground --seeds 17 29 47 59 --plasticity "$mode" --rewards legacy
done
for mode in baseline combined; do
  python3 -m experiments.games playground --seeds 17 29 --station-only --plasticity "$mode" --rewards legacy
  python3 -m experiments.games playground --seeds 71 83 --plasticity "$mode" --rewards legacy
done
```

| Plasticity | Free-play reward | Vault visits | Frozen grove / vault / bench |
| --- | ---: | ---: | --- |
| Baseline | −6.50 | 318 | 84/144 · 60/144 · 36/96 |
| Habituation | −66.25 | 248 | 84/144 · 60/144 · 48/96 |
| Prediction error | −18.50 | 2 | 84/144 · 51/144 · 48/96 |
| Accumulation | −52.25 | 32 | 96/144 · 48/144 · 48/96 |
| Combined | +129.50 | 7 | 75/144 · 47/144 · 72/96 |

All three mechanisms together raised both seeds 29 and 47 to 24/24 on the frozen bench, with both falling to 12/24 when A's outgoing channel was muted. Seed 47 accounted for +121.25 of the +129.50 total reward. In isolated practice, the combined mode reached 24/24 on the bench for both seeds, up from 12/24 each under baseline. Disconnecting both channels brought both combined pairs back to 12/24. The isolated vault stayed at 24/36 intact and 12/36 disconnected for both seeds and both modes.

Accumulation alone cleared the grove reversal criterion at turn 712 for seed 47. Its frozen grove scored 36/36 and fell to 24/36 with the channel disconnected. Habituation alone changed the credit distribution yet failed to improve total free-play reward. None of the 20 tested free-play pairs changed a frozen lobby commitment when the final incoming token was substituted. In the combined seed 29 bench run, changing the first pulse could change either agent's reply, while reordering earlier pulses left all 12 eligible physical decisions unchanged. The positive results establish useful signals for some tasks. They leave the multi-turn credit problem unresolved.

On additional seeds 71 and 83, the combined mode scored 36/48 on the frozen bench versus 24/48 for baseline. Seed 71 supplied the gain at 24/24. Muting A's channel brought it to 12/24. Total reward across the two fresh seeds was +66.50 versus −34.50 for baseline. Seed 83 remained at 12/24 in both modes. The combined pairs still converged on a favored activity and made just three vault visits across these two runs. Baseline remains the default because the gains were uneven across stations and seeds.

### Completion rewards and a private lobby spotlight

The default reward scheme now sends no direct learning update on entry, preserving eligibility until the activity outcome. Missing a safe patch by ignoring or making no move costs 0.20. Correctly ignoring a toxic patch earns zero. On a uniform stream of species, always ignoring therefore has a mean reward of −0.067 per grove visit and indiscriminate eating has a mean reward of −0.333. The penalty gives the scout and harvester an incentive to improve on avoidance while still allowing avoidance to be the safer blind policy.

The optional spotlight selects uniformly from currently ready stations when both agents are awake. The cue alternates between the agents on eligible lobby turns. The environment adds +0.25 only after a productive completion at the highlighted station. In the grove, the bonus requires a safe meal. The cue is private, and a failed or interrupted activity earns no bonus. Each normal run also probes the same frozen pair with all stations held ready and the same sequence of spotlight offers, first with both channels open, then disconnected or shuffled. A fixed station preference can match a third of these offers on average even with no use of the cue.

```sh
for scheme in legacy neutral-entry missed-harvest task-outcome; do
  python3 -m experiments.games playground --seeds 17 29 47 59 --plasticity combined --rewards "$scheme"
done
python3 -m experiments.games playground --seeds 17 29 47 59 --plasticity combined --spotlight
python3 -m experiments.games playground --seeds 17 29 47 59 --plasticity combined --spotlight --condition disconnected
python3 -m experiments.games playground --seeds 17 29 47 59 --plasticity baseline
python3 -m experiments.games playground --seeds 17 29 --station-only --plasticity combined
```

| Four-seed free play | Ready entries | Base activity return | Frozen grove / vault / bench |
| --- | ---: | ---: | --- |
| Combined plasticity, legacy rewards | 1275/2393 | +130 | 75/144 · 47/144 · 72/96 |
| Combined, neutral entry only | 1245/2450 | −42 | 84/144 · 44/144 · 60/96 |
| Combined, missed-harvest penalty only | 1256/2411 | +202 | 72/144 · 48/144 · 72/96 |
| Combined, both reward changes | 1261/2448 | −54 | 84/144 · 48/144 · 48/96 |
| Combined, both changes plus private spotlight | 1135/2556 | +159 | 72/144 · 60/144 · 72/96 |
| Combined, both changes plus spotlight, trained disconnected | 1297/2396 | −10 | 60/144 · 47/144 · 48/96 |
| Baseline plasticity, both reward changes | 1067/2697 | −95 | 84/144 · 72/144 · 48/96 |

Base activity return counts productive completions at +1 and toxic meals or failed physical attempts at −1. It excludes lobby payouts, missed-harvest charges and spotlight bonuses. This puts events from different reward schemes on a common scale. The entries and station visitation distributions still differ, so the totals include changes in what each pair chose to practice.

With both changes, combined agents ate 114 of 294 safe opportunities and 151 toxic patches in practice, compared with 38 of 114 safe opportunities and 46 toxic patches under legacy rewards. Their isolated grove probes missed all 24 safe patches across both seeds. In free-play frozen probes three of four pairs ignored every patch, and the fourth ate every patch. The penalty alone improved aggregate base activity return, while removing entry credit worsened it in this run. Neither result establishes selective foraging.

The trained spotlight pairs hit 97/384 highlighted doors with channels open and 97/384 with channels disconnected in the matched fixed-ready probes. Three pairs chose the same door on 96/96 probes each, with the selected door hitting the spotlight about one third of the time. The shuffled ablation hit 99/384. Final-pulse substitution changed none of 192 spotlight listeners' tested commitments. Higher task return with the spotlight therefore supplies no evidence of lobby messages carrying the target. Across the four normal spotlight runs, 194 productive completions earned the bonus.

For the combined task-outcome mode, reversing the earlier pulses while holding the final pulse fixed changed 12 of 12 eligible grove choices on seed 59. All of those trials were incorrect with the original pulse order and correct with the reversed order. The intervention reveals an effect of the earlier signal timing in those scenes without showing that the agents learned to exploit it. The regression suite passed 94 tests.

### Longer practice with the same partner

Four pairs trained with the standard lobby and four with the private spotlight. Each pair stayed together for 12,000 turns using combined plasticity and task-outcome rewards. The learner seeds were 17, 29, 47 and 59, all with world rules from seed 910. The grove reversed at turn 600 in every run, so extending practice did not delay that change. The same two learners and environment continued through the 1,200-, 4,800- and 12,000-turn checkpoints. Held-out evaluations used copies and compared open and disconnected channels on matched scenes.

| Lobby | Practice turns per pair | Cumulative grove / vault / bench visits | Frozen vault open / disconnected | Frozen spotlight matches open / disconnected |
| --- | ---: | --- | --- | --- |
| Standard | 1,200 | 677 · 80 · 362 | 60/144 · 48/144 | — |
| Standard | 4,800 | 3,336 · 80 · 1,338 | 36/144 · 48/144 | — |
| Standard | 12,000 | 8,631 · 81 · 3,260 | 48/144 · 48/144 | — |
| Spotlight | 1,200 | 251 · 26 · 901 | 60/144 · 48/144 | 139/384 · 139/384 |
| Spotlight | 4,800 | 1,140 · 26 · 3,817 | 48/144 · 48/144 | 139/384 · 139/384 |
| Spotlight | 12,000 | 2,915 · 28 · 9,566 | 48/144 · 48/144 | 139/384 · 139/384 |

At 12,000 turns every frozen station score was identical with the channel open and disconnected. The standard lobby scored 84/144 in the balanced grove probes and the spotlight lobby scored 96/144. Both scored 48/144 in the vault and 48/96 on the bench. The early vault advantage disappeared in both conditions. Frozen free-play lobby coordination was also unchanged at every checkpoint, with open and disconnected channels producing 215/393 ready entries in the standard lobby and 229/379 in the spotlight lobby. Substituting the last incoming token changed zero of 768 frozen lobby commitments at the final checkpoint.

Only three of 109 vault visits occurred after turn 1,200 across the eight pairs. The extra turns provided thousands of grove and bench visits, with different pairs settling on different stations. This experiment tests longer practice under the existing station-selection and exploration policy. It leaves open what the learners could acquire with equal opportunities to practice each task.

To reproduce the checkpoint comparison from the repository root:

```python
from experiments.games.playground import Config, Rules
from experiments.games.playground_report import balanced, frozen, game, performance, spotlight_probe, summary

rules = Rules.generate(910)
for spotlight in (False, True):
    config = Config(rounds=12_000, plasticity="combined", spotlight=spotlight)
    for seed in (17, 29, 47, 59):
        sim = game(seed, config, rules=rules)
        sim.run(600, reversal=False)
        for checkpoint in (1_200, 4_800, 12_000):
            sim.run(checkpoint - len(sim.history), reversal=True)
            print(spotlight, seed, checkpoint, summary("practice", sim.history))
            for mode in ("normal", "disconnected"):
                print(mode, performance(balanced(seed + 20_000, sim.agents, config, rules, mode=mode)))
                print(summary(mode, frozen(seed + 10_000, config, rules, sim.agents, mode)))
                if spotlight:
                    print(spotlight_probe(seed + 50_000, config, rules, sim.agents, mode))
```

### Equal staged practice before lobby negotiation

The following runs use development seeds 17 and 29 and fresh seeds 47 and 59, without selecting successful pairs. Each pair gets 150 activities per station in 15-activity blocks, then 1,200 free-play turns. Sleep continues across the boundary: the 450 activities take 598 clock turns under the default staggered schedule. The grove reverses halfway through free play, not halfway through the combined clock. The same separate brains and their plasticity histories persist throughout. The final held-out probes use unseen clutter; station states and rules are not novel. The isolated-station experiments above used a much larger per-station budget, so this is not an equivalent amount of practice.

```sh
python3 -m experiments.games playground --seeds 17 29 47 59 --warmup-rounds 450 --rounds 1200 --plasticity combined
python3 -m experiments.games playground --seeds 17 29 47 59 --warmup-rounds 450 --rounds 1200 --plasticity combined --spotlight --depletion-turns 24
python3 -m experiments.games playground --seeds 17 29 47 59 --warmup-rounds 450 --rounds 1200 --plasticity combined --spotlight --depletion-turns 24 --condition disconnected
python3 -m experiments.games playground --seeds 17 29 47 59 --warmup-rounds 450 --rounds 1200 --plasticity combined --spotlight --depletion-turns 24 --stranger-swap --rules-seed 910
```

| Condition | Free-play grove / vault / bench visits | Matched depleted entries | Final frozen grove / vault / bench |
| --- | --- | --- | --- |
| Staged, 12-turn depletion | 902 / 30 / 140 | 585 | 96/144 · 48/144 · 60/96 |
| Staged + spotlight, 24-turn depletion | 221 / 27 / 674 | 1,145 | 96/144 · 48/144 · 60/96 |
| Staged + spotlight, 24-turn depletion, trained disconnected | 175 / 136 / 706 | 761 | 96/144 · 48/144 · 48/96 |

No pair achieved simultaneous above-fixed-action accuracy on grove and bench (A to B) and vault (B to A). These descriptive thresholds are 24/36 for grove (always ignore), 12/24 for bench and 12/36 for vault; exceeding them is not by itself evidence of communication. In both connected conditions, seed 47 scored 24/24 at the bench after warmup and again after free play, versus 12/24 with A muted or both channels disconnected, and 24/24 with B muted. Its shuffled score was 16/24 without spotlight and 14/24 with spotlight. The other three pairs scored 12/24 at the bench. All pairs scored 24/36 at the grove by ignoring every patch, and 12/36 at the vault. No contextual polysemy candidate met the existing cross-station intervention criterion. The retained bench result supports an A-to-B convention for that seed on these probes, not a bidirectional dialect or generalisation to unseen rules.

With spotlight training, fixed-ready open-channel capture was 133/384 (seeds 17, 29, 47, 59: 37, 29, 33, 34 of 96), versus 125/384 for independently disconnected-trained pairs (35, 29, 27, 34). However, disconnecting the already-trained connected pairs also gave 133/384 on the same offers, and all four pairs always committed to the same door. Replacing the final incoming token changed 0/384 spotlight listeners' commitments in the fixed-ready connected probes and 0/384 in the disconnected-trained probes. The eight-hit difference between separately trained populations is not evidence of lobby signaling; fixed station choices and the small sample confound it.

Depleted entry produces a terminal -0.25 reward through the existing local eligibility mechanism. A regression test confirms that, when an eligible high-hit relay's stable component exceeds its newly reduced labile component, the update calls the existing contradiction mechanism. This is not a guarantee of contradiction on every depleted outcome: prediction-error updates may not be negative, and the mechanism only contradicts stable weights when they exceed labile weights. The large depleted-entry counts above show that camping remains a limitation. No special-case station-avoidance algorithm or change to the original plasticity rule was added.

For the matched-rules swap, all original pairs were independently staged and trained under rules seed 910. Pair 17 scored 24/36 at the vault and 24/24 at the bench, with 12/36 and 12/24 when disconnected; muting B reduced the vault to 12/36 and muting A reduced the bench to 12/24. It still ignored all grove patches, so it did not satisfy the all-stations precondition. None of the other pairs did either. Pair 17 with stranger B29 scored 0/36 at the vault and 24/24 at the bench both before and after 1,200 adaptation turns, versus 24/36 and 24/24 with its original partner. The original pair's immediate reunion after stranger adaptation retained both scores. Pair 29's reunion vault score fell from 24/36 to 12/36. The frozen free-play swaps sampled only the bench, and no stranger met the existing recovery criterion requiring all three activities. Thus this does not establish renegotiation between two fully bidirectional three-station dialects.

The only learning mechanisms here are the existing neural eligibility, reward updates and synaptic consolidation. The staged scheduler, scoring, ablations and token interventions are external experimental scaffolding. Useful next tests would compare longer **pre-registered**, equally budgeted staged practice against isolated practice, and investigate a general-purpose negative-feedback mechanism separately from any station-specific policy; neither should be tuned on these four seeds.

### General aversive feedback and motor competition: experimental protocol

The next comparison holds the environment, rewards, sleep, exploration and budgets fixed. It compares existing `combined` plasticity against three opt-in variants: `aversive`, `competitive`, and `aversive-competitive`. All add to the existing combined mechanisms. Aversive feedback applies a bounded direct negative update to eligible contacts on any negative reward, independently of habituation, prevents a negative outcome from causing a positive prediction-error update, and counts it as a stable-weight contradiction. Competitive feedback redistributes each eligible contact's update with the opposite sign across its other motor synapses; it does not identify a correct action. Both use local neural state and apply across effector groups, not particular stations or signals.

The planned comparison uses 1,800 staged activities (600 per station), 3,600 free-play turns, spotlight and 24-turn depletion. Development seeds are 17 and 29; seeds 71 and 83 are held out from the choice of mechanisms and budget. Run all four variants on both cohorts without selecting seeds or tuning on the held-out results. Compare the same pair's frozen held-out station performance against `mute-a`, `mute-b`, disconnected and shuffled channels; measure fixed-ready spotlight substitution and capture, depletion attempts, visits, untrained performance, and old-rule retention. Repeat training with disconnected channels and include random-policy controls. Results are descriptive, not a significance test, and longer staged practice is explicitly externally scheduled.

> **Historical, not runnable as written:** The harder-input follow-up used the
> removed `--raw-traits` option. The current CLI supplies raw traveler traits
> by default, so that old invocation does not reproduce a separate condition.
> Its results are retained as historical measurements, not current evidence.

The former follow-up compared `combined` with `aversive` using the same four
seeds and budget. The bench supplied both travelers' raw traits, not their
equality; the neural encoding represented single marks and co-present pairs.
This tested learning under harder sensory input from the start, not transfer
from the original bench or generalisation to unseen task rules.

After inspecting the first two cohorts, a separate confirmation compares only `combined` and `aversive` on playground seeds 97, 109, 127 and 131, with the same staged and free-play budgets. This is a new-seed confirmation of a selected variant, not additional blinded evidence for the other variants.

To separate reversal learning from lobby visitation, a further explicit-scheduling control will continue each aversive and combined pair after its 1,800-activity warmup with another 1,800 interleaved activities under the reversed grove rule. It will retain both agents' learning and sleep clocks, and probe both grove rules and the other stations at 300, 900 and 1,800 further activities. This measures adaptation with externally supplied equal opportunities, not spontaneous lobby negotiation or learning-to-learn transfer.

Finally, compare combined and aversive learners on seeds 17, 29, 71 and 83 for 12,000 free-play turns after warmup. Keep reversal fixed at free-play turn 1,800, and freeze copies at 3,600, 7,200 and 12,000 turns. This is a persistence follow-up, not a new held-out selection test.

An exploratory partner-swap follow-up uses aversive plasticity, the same four seeds and shared rules seed 910, with 3,600 turns for stranger adaptation. Each swapped pair contains independently trained agents. The swap starts a new simulator and sleep clock, while cloning the agents' learned weights and local plasticity state; this differs from the continuous warmup-to-free-play transition.

#### Results: four-way comparison

| Plasticity | Frozen grove / vault / bench, 4 pairs | Matched depleted / eligible lobby | Station switches | Base activity return |
| --- | --- | --- | ---: | ---: |
| Combined | 96/144 · 48/144 · 72/96 | 4053/8188 | 100 | +777 |
| Aversive | 60/144 · 96/144 · 96/96 | 1278/7880 | 968 | +1624 |
| Competitive | 84/144 · 108/144 · 84/96 | 3335/7845 | 221 | +1246 |
| Aversive + competitive | 84/144 · 72/144 · 72/96 | 1129/7840 | 915 | +1895 |

These are sums over development seeds 17 and 29 and held-out seeds 71 and 83. The free-play return is not a controlled measure of task skill: conditions visited different stations. The random-policy control visited grove/vault/bench 728/748/706 times, with 76/144 · 48/144 · 52/96 in the frozen balanced probes. Disconnected-trained controls had final vault 48/144 and bench 48/96 in all four variants; their grove results varied. Thus higher return or switching alone is not evidence of communication.

In the aversive condition, **each of the four pairs** finished with 24/36 at the vault and 24/24 at the bench. For every pair, muting B dropped vault accuracy to 12/36, and muting A dropped bench accuracy to 12/24. This supports B-to-A and A-to-B signaling on these held-out scenes. The shuffled-channel and disconnected controls are printed by the CLI. But the new-rule grove scores were 12, 24, 12 and 12 out of 36, no better than always ignoring. There were far fewer grove visits than bench visits. The variant reduces matched depleted entries but increases mismatches; it does not eliminate camping.

Immediately after warmup, the two held-out aversive pairs scored 36/36 on the old-rule grove, 24/36 and 36/36 on the vault, and 24/24 on the bench. Muting A lowered the grove and bench scores; muting B lowered the vault score. After free play, old-rule grove scores remained 36/36 for both, but the pair at seed 83 fell from 36/36 to 24/36 at the vault. The pairs had not learned the reversed grove rule. Some same-token cross-station emissions and listener-substitution effects meet the existing *candidate* polysemy heuristic, but their meaning and causal use across full conversations remain unproven.

In the selected-variant confirmation, all four new-seed aversive pairs scored 36/36 on old-rule grove and 24/24 on bench immediately after warmup; vault was 36/36, 24/36, 36/36 and 24/36. Muting A dropped grove to 12/36 and bench to 12/24 for every pair; muting B dropped vault to 12/36 for every pair. The combined baseline did not achieve above-ignore grove accuracy on these seeds. After free play, all four aversive pairs again failed to beat always ignoring on the new grove rule, and only one retained 24/24 bench accuracy. This is acquisition under staged exposure, not robust retention or spontaneous discovery across all stations.

The aversive pairs captured 127/384 fixed-ready spotlight offers, both with the trained channel intact and with it disconnected; token substitution changed 0/384 listener commitments. Independently disconnected-trained pairs captured 88/384, but different trained policies are a confound. Competitive seed 71 showed 48/96 listener substitutions changing commitment, yet capture was 30/96 both intact and disconnected. Neither observation establishes useful lobby signaling.

In the historical harder-input follow-up, both combined and aversive pairs
scored 45/96 at the frozen bench, versus 48/96 for their disconnected
ablations. The aversive seed 17 scored 36/36 on the new-rule grove, versus
12/36 disconnected, but the four-pair result does not establish reliable
raw-trait comparison or transfer.

Under the separately scheduled reversal control, all four aversive pairs reached 36/36 on the new grove rule after 1,800 additional activities (600 per station), with vault 24–36/36 and bench 24/24; disconnecting reduced these to 12/36, 12/36 and 12/24 respectively. Two reached 36/36 on the new grove by the 900-activity checkpoint; seeds 29 and 71 did so by 1,800. The prior grove rule then scored 12/36 in every pair. The frozen probes provide no distinguishing seasonal cue, so the two contradictory rules cannot both be correct for the same observation; this old-rule loss is not by itself evidence of a general catastrophic-forgetting defect. The other station conventions remained above chance. Under combined plasticity only seed 71 reached 36/36 on the new grove, and only one pair had above-chance vault accuracy after 1,800 further activities.

#### Longer free play

| Plasticity | Turns per pair | Cumulative grove / vault / bench visits | Frozen new-rule grove / vault / bench, open | Disconnected |
| --- | ---: | --- | --- | --- |
| Combined | 3,600 | 58 / 38 / 2,516 | 96/144 · 48/144 · 72/96 | 96/144 · 48/144 · 48/96 |
| Combined | 12,000 | 66 / 41 / 8,613 | 96/144 · 48/144 · 72/96 | 96/144 · 48/144 · 48/96 |
| Aversive | 3,600 | 297 / 713 / 1,910 | 60/144 · 96/144 · 96/96 | 72/144 · 48/144 · 48/96 |
| Aversive | 7,200 | 364 / 1,901 / 3,909 | 60/144 · 120/144 · 72/96 | 72/144 · 48/144 · 48/96 |
| Aversive | 12,000 | 408 / 3,681 / 6,519 | 60/144 · 96/144 · 96/96 | 84/144 · 48/144 · 48/96 |

These are the same four pairs at each checkpoint. At 12,000 turns the aversive pairs still used both channels on the vault and bench, but none exceeded the always-ignore baseline on the reversed grove. At 7,200 turns the bench result temporarily fell to 72/96, so retention was not monotonic. With the old grove rule restored for probing, the aversive pairs scored 108/144, 84/144 and 132/144 at the three checkpoints. The fixed-ready spotlight result stayed 127/384 and listener-substitution sensitivity stayed 0/384 throughout. More unguided time alone did not establish lobby signaling or reliably adapt the grove rule.

To reproduce the main and raw-input comparisons:

```sh
for mode in combined aversive competitive aversive-competitive; do
  for condition in normal disconnected; do
    python3 -m experiments.games playground --seeds 17 29 71 83 --warmup-rounds 1800 --rounds 3600 --plasticity "$mode" --spotlight --depletion-turns 24 --condition "$condition"
  done
done
python3 -m experiments.games playground --seeds 17 29 71 83 --warmup-rounds 1800 --rounds 3600 --plasticity combined --spotlight --depletion-turns 24 --condition random
for mode in combined aversive; do
  python3 -m experiments.games playground --seeds 97 109 127 131 --warmup-rounds 1800 --rounds 3600 --plasticity "$mode" --spotlight --depletion-turns 24
done
```

The balanced-reversal control can be reproduced without resetting the agents or sleep clocks:

```python
from experiments.games.playground import Config, STATIONS
from experiments.games.playground_report import balanced, game, performance

for mode in ("combined", "aversive"):
    config = Config(rounds=3600, warmup_rounds=1800, plasticity=mode,
                    spotlight=True, depletion_turns=24)
    for seed in (17, 29, 71, 83):
        sim = game(seed, config)
        sim.warmup()
        sim.world.reversed = True
        practiced = 0
        for checkpoint in (0, 300, 900, 1800):
            while practiced < checkpoint:
                station = STATIONS[(practiced // 15) % 3]
                turn = sim._step(len(sim.warmup_history) + len(sim.history), station=station)
                sim.history.append(turn)
                practiced += turn.station == station
            for season in (False, True):
                for channel in ("normal", "disconnected"):
                    result = balanced(seed + 20_000, sim.agents, config, sim.world.rules,
                                      season=season, mode=channel)
                    print(mode, seed, checkpoint, season, channel, performance(result))
```

For the long free-play checkpoints, use the same `config` and `sim.warmup()` setup, then run `sim.run(1800, reversal=False)` and, at checkpoints 3600, 7200 and 12000, run `sim.run(checkpoint - len(sim.history), reversal=True)` before the same frozen balanced probes. `spotlight_probe(seed + 50_000, config, sim.world.rules, sim.agents, "normal")` supplies the matched fixed-ready test.

#### Matched-rules stranger swap

The following pairs trained independently with the same rule seed. After 1,800 staged activities and 3,600 free-play turns, B agents were rotated to strangers for another 3,600 free-play turns. Triples below are frozen grove/vault/bench scores; denominators are 36/36/24. Grove uses the current reversed rule.

| New pair | Original matched pair | Initial strangers | Adapted strangers | Original pair reunited after stranger adaptation |
| --- | --- | --- | --- | --- |
| A17 + B29 | 24 / 36 / 24 | 24 / 12 / 12 | 24 / 36 / 24 | 24 / 24 / 24 |
| A29 + B71 | 12 / 24 / 24 | 36 / 0 / 12 | 36 / 12 / 24 | 12 / 36 / 24 |
| A71 + B83 | 24 / 36 / 12 | 24 / 12 / 12 | 24 / 24 / 24 | 24 / 36 / 12 |
| A83 + B17 | 12 / 24 / 24 | 24 / 12 / 12 | 24 / 24 / 24 | 12 / 24 / 0 |

Three adapted stranger pairs reached above-chance vault and bench simultaneously; muting B reduced their vault scores to 12/36 and muting A reduced their bench scores to 12/24. This is evidence of re-establishing useful station communication with different partners, not evidence of lobby signaling. All four improved bench relative to the initial swap, but none met the report's free-play recovery criterion; original free play did not sample every station. No matched pair met the all-three, above-baseline prerequisite at swap time, so this is not a valid test of renegotiation between two fully three-station-competent pairs. Reuniting the separately adapted original partners also degraded bench to 0/24 for pair 83; reunion results demonstrate possible interference, not universal retention.

```bash
python3 -m experiments.games playground --seeds 17 29 71 83 --rules-seed 910 --warmup-rounds 1800 --rounds 3600 --plasticity aversive --spotlight --depletion-turns 24 --stranger-swap --recovery-rounds 3600
```

### Local learning-progress experiment

The opt-in [cooperative learner](brain/cooperative.py) maintains an individual terminal-reward prediction and fast (0.2) and slow (0.02) absolute-error traces on each eligible relay. The prediction changes at rate 0.1, scaled down for eligibility below 1; absolute error is capped at 1. On a relay's first terminal outcome, both traces start at that error. The `progress` signal is `0.08 * max(0, slow - fast)` after the trace update, added only to that relay's eligible motor-credit update. It does not change the environmental reward or the existing reward predictor. `novelty` instead uses `0.08 / sqrt(terminal outcomes observed by that relay)`; `none` adds no signal. Traces update once per eligible relay per direct terminal outcome, not on witnessed credit or frozen probes. Agents do not share traces. The report's local-signal mean is an average over eligible relays and terminal outcomes, not environmental return.

The choice and outcome prediction use the existing spiking policy, but these predictors, exponential traces and credit calculations are analog fields and Python arithmetic attached to its relays. They are **not** a separately demonstrated spiking prediction circuit. This mechanism predicts reward, not arbitrary future observations or the partner's internal state. Relays can span several decisions and contexts; shared cues, delayed credit and outcome fluctuations can confound the progress estimate. A positive estimate can occur for a noisy process by chance, so this is not guaranteed noise immunity. The coefficients and reward cap are experimental, not established biological parameters.

The [choice experiment](experiments/games/curiosity.py) provides three arbitrarily labeled locations: a familiar activity always pays +1, a learnable activity pays +1 or -1 according to a binary cue and action, and a noisy activity pays an independent random +1 or -1. Location labels and the learnable action mapping are randomized from each seed. The brain receives only observations and scalar outcomes, not the location categories or correct action. Equal-exposure runs force the schedule and omit lobby decisions; free-choice runs let the brain choose a location. Both use `aversive` plasticity and no sleep. Held-out probes freeze learning and replace training clutter. The external experiment labels activities and computes accuracy only for evaluation.

```sh
# Current shared-brain protocol; it does not reproduce the archived scores below.
python3 -m experiments.games.curiosity --seeds 17 29 47 59 71 83 97 109 --episodes 1800 --transfer-rounds 300 --schedule free
python3 -m experiments.games.curiosity --seeds 17 29 47 59 71 83 97 109 --episodes 1800 --transfer-rounds 300 --schedule balanced
```

The historical results below used the menu-isolated controller and are not
reproduced by the commands above: the current runner uses `SpikingBrain` and no
longer exposes that controller or the `--legacy-brain` switch. Fresh transfer
controls use the same configured architecture, but do not reproduce an
injected brain's earlier experiences or all of its wiring.

With balanced exposure, seeds 17, 29, 47 and 59, 1,800 episodes and 300
transfer rounds, shared and legacy controllers both scored 8/8 on each
seed's learned and retained probe for all three curiosity modes. Both reached
8/8 on the new task by ten transfer trials; their fresh controls also did.
This forced schedule does not exercise choosing between locations and does
not demonstrate a curiosity or cross-task transfer benefit.

| Free-choice signal | Familiar / learnable / noisy visits, eight seeds | Same visits in final 900 episodes per seed | Held-out learnable |
| --- | --- | --- | --- |
| None | 13,735 / 493 / 172 | 7,020 / 105 / 75 | 64/64 |
| Novelty | 13,725 / 503 / 172 | 7,009 / 116 / 75 | 64/64 |
| Progress | 13,523 / 705 / 172 | 7,028 / 97 / 75 | 64/64 |

The progress increase in total learnable visits came entirely from seed 59 (561 versus 349 with no signal); in the second half, progress made fewer learnable visits overall. Familiar return is reliably +1 while learnable rewards initially depend on choices, so the resulting preference is confounded by external reward and does not establish that the agent learned what is worth learning.

With 600 forced visits per activity per seed, the progress signal averaged 0.0101 on familiar, 0.0102 on learnable and 0.0044 on noisy outcomes, averaged over seed means. The familiar predictor also improved from its initial state, so the signal did not distinguish it from the learnable activity; noisy outcomes still produced a nonzero signal. Novelty averaged about 0.0077 for each activity. These are averages of per-outcome relay signals, not comparable total rewards.

After training, a forced transfer control introduces new cue marks, a new location and an independently assigned action mapping. It compares trained agents with fresh agents given the same new-scene sequence and budget; their prior experience and exploration RNG states differ. On free-choice training, the trained agents scored 64/64 after three transfer trials versus 52/64 for fresh agents, but at five trials scored 60/64 versus 56/64; by ten trials both scored 64/64 for every signal. The no-curiosity control showed the same early trained scores. This very small, easy task and unstable early advantage do not demonstrate curiosity-induced transfer. After 300 transfer trials, old-task retention was 64/64 for none and progress, and 60/64 for novelty. The original task rules, tiny binary input and eight probes per seed limit generalisation.

#### Playground and partner follow-up

The same three signals were compared on seeds 17, 29, 47 and 59 with 450 staged activities, 1,200 free-play turns, spotlight and 24-turn depletion. The main runs use each seed's rules; the separately trained partner-swap runs use shared rules seed 910. The staged scheduler and matched-rule partner swaps are external experimental controls; the training and transfer pairs retain separate brain state. All conditions use aversive plasticity.

```sh
for signal in none novelty progress; do
  python3 -m experiments.games playground --seeds 17 29 47 59 --rules-seed 910 --warmup-rounds 450 --rounds 1200 --plasticity aversive --spotlight --depletion-turns 24 --curiosity "$signal" --stranger-swap --recovery-rounds 1200
done
```

| Signal | Grove / vault / bench visits | Frozen new-rule grove / vault / bench | Same trained pairs disconnected |
| --- | --- | --- | --- |
| None | 222 / 225 / 435 | 84/144 · 108/144 · 84/96 | 96/144 · 48/144 · 48/96 |
| Novelty | 269 / 205 / 391 | 72/144 · 60/144 · 72/96 | 72/144 · 48/144 · 48/96 |
| Progress | 177 / 192 / 543 | 72/144 · 96/144 · 96/96 | 84/144 · 48/144 · 48/96 |

Each progress-trained pair scored 24/36 on vault and 24/24 on bench; muting B dropped vault to 12/36 and muting A dropped bench to 12/24 in each pair. The grove never exceeded its 24/36 always-ignore baseline. More visits or return are not proof of exploration or skill, because the conditions visited different stations.

In the fixed-ready spotlight intervention, progress-trained pairs captured 131/384 offers both connected and disconnected. Substituting the listener's final incoming pulse changed commitment on 17/384 probes, all from seed 47, but did not improve capture; this is token sensitivity, not demonstrated useful lobby signaling. Injecting a replacement token can affect a disconnected probe, so substitution counts should not be interpreted as naturally transmitted signals.

After 1,200 stranger-adaptation turns, two progress pairs reached 24/36 vault and 24/24 bench, with mute-B and mute-A reducing those scores to 12/36 and 12/24. One no-curiosity pair and no novelty pair reached both thresholds. All stranger pairs failed the free-play recovery criterion, and their starting conventions differed, so these small samples do not establish that progress credit caused better partner adaptation. Upon immediate reunion after stranger adaptation, progress pairs scored 60/144 vault and 84/96 bench versus 72/144 and 84/96 before swapping, indicating interference in this sample. More independent seeds, matched prerequisite skills, harder transfer tasks and reward-balanced environments are needed before concluding that curiosity improves cooperation.

### Follow-up investigation: isolate prediction, coordination and communication

This investigation leaves the learner and playground unchanged. An evidence runner, `investigate_next.py`, is retained with the session artifacts rather than added as a production game. Its isolated environment asks both agents to choose a privately highlighted goal from the three entry actions. The goal is drawn uniformly, the informed agent alternates, and both exchange the same arbitrary tokens before committing. The ordinary outcome is +1 only when both choose the highlighted goal, otherwise -1. This is a **different diagnostic environment**, not a change to the playground's station incentives.

Controls expose the goal to both agents, disconnect the channel during training, shorten conversation, or use the already available motor-competition mechanism. A public-goal individual-feedback control rewards each agent's own correct commitment separately; it is deliberately not evidence of cooperation. All brains remain independent. Trials reset transient perception, have no station activities or witnessing, and optionally consolidate both brains every 16 trials. Frozen evaluation balances all six goal/informed-agent combinations with twelve unseen-clutter examples each (72 probes per pair). Evaluation copies do not update the training agents. No goal preferences, signal dictionary, shared weights or designated leader are introduced.

#### Two concrete bottlenecks

1. **The current progress predictor cannot distinguish action-conditioned predictability.** In a controlled 600-outcome relay trace, reward +1 for one motor and -1 for the other is perfectly predictable given the selected motor. Nevertheless, the shared relay predictor's mean absolute error over the final 200 outcomes was 1.0526, with zero progress signal. Independent random rewards gave error 1.0271 and mean positive progress 0.000856. Constant +1 became predictable, with error below 1e-15. These are scripted mechanism diagnostics, not learned policies. A reward predictor shared across a relay's motor contacts mixes actions; a fast-minus-slow comparison also mixes changing samples and changing policy with actual model improvement.
2. **Sparse joint success can erase or starve locally learnable choices.** With a three-way competition at the existing relative temperature floor of 0.22 times the drive spread, one dominant motor and two equally weak motors imply about 1.04% probability for either weak action. Two independent weak choices coincide with probability about 0.0108%, or 0.43 expected joint successes in 4,000 opportunities. This is an illustrative softmax calculation, not a measured frequency or a universal bound for all network states. An earlier entry contact also retains only `0.82**7 = 0.2493` eligibility after seven later decisions; the diagnostic verified this discount directly.

#### Isolated negotiation results

Development/exploratory seeds were 17, 29, 47 and 59. Scores below are jointly correct commitments over 288 balanced probes, summed over the four pairs.

| Training condition | Training trials per pair | Intact | Same trained pairs disconnected |
| --- | ---: | ---: | ---: |
| Private goal, aversive | 1,200 | 160/288 | 96/288 |
| Private goal, aversive | 12,000 | 180/288 | 96/288 |
| Private goal, aversive + progress | 12,000 | 192/288 | 96/288 |
| Public goal, joint reward, aversive | 12,000 | 192/288 | 192/288 |
| Public goal, individual reward, aversive | 3,600 | 288/288 | 288/288 |
| Public goal, joint reward, aversive + competition | 3,600 | 288/288 | 288/288 |
| Private goal, joint reward, aversive + competition | 12,000 | 96/288 | 96/288 |
| 1,200 public/individual trials, then private/joint trials | 1,200 + 12,000 | 180/288 | 96/288 |
| Private goal, one channel tick instead of three | 12,000 | 156/288 | 96/288 |
| Disconnected private-goal training, aversive | 12,000 | 90/288 when subsequently connected | 90/288 |

The progress pairs each reached 48/72, with 24/36 in each direction. Muting A reduced the A-informed direction to 12/36 for every pair; muting B reduced the B-informed direction to 12/36. Across pairs, shuffled transmission gave 110/288. Thus the unchanged brains can learn useful **partial private-goal lobby communication in this simpler environment**; they did not learn all three goals. This does not establish spotlight capture in the persistent playground or general partner understanding.

All four public/joint aversive pairs plateaued at two goals despite 12,000 trials. In seed 17, the missing goal's six goal-bearing readout pathways contributed 0.072 to each action (six contacts at the 0.012 labile floor), while learned goals contributed 3.9 to their correct action. Removing evaluation clutter did not change the final intact scores in the private conditions. The public/individual and public/competitive controls show that goal-to-action learning is possible in this representation, but changing the credit/exploration dynamics matters. Competition then failed in private negotiation, so its public-control success is not a general cooperation solution.

Public/individual warmup established all three public choices, but the informed agents later fell back to two goals under private/joint feedback. This staged condition has a larger total budget and changes both observation availability and reward attribution; it does not demonstrate that curriculum alone resolves the problem. One-tick conversation also failed to reliably improve the result. More unguided time or a larger curiosity coefficient is therefore not the best-supported next intervention.

After inspecting those results, the public-goal contrast was repeated on fresh seeds 137, 149, 157 and 163. At both 1,200 and 3,600 trials, ordinary joint-feedback aversive pairs scored 192/288, while individual-feedback and joint-feedback competitive pairs each scored 288/288. This confirms the local coordination-credit contrast on additional seeds, not private communication or transfer. In total, this pass ran 48 pair-condition runs and 412,800 training trials, excluding frozen probes and scripted diagnostics.

To reproduce the diagnostic environment, run the session's evidence runner from the repository root, with its location assigned to `RUNNER`:

```sh
PYTHONPATH=. python3 "$RUNNER" --diagnostic
PYTHONPATH=. python3 "$RUNNER" --condition private
PYTHONPATH=. python3 "$RUNNER" --condition private --curiosity progress
PYTHONPATH=. python3 "$RUNNER" --condition disconnected
PYTHONPATH=. python3 "$RUNNER" --condition public
PYTHONPATH=. python3 "$RUNNER" --condition public --feedback individual --rounds 3600
PYTHONPATH=. python3 "$RUNNER" --condition public --plasticity aversive-competitive --rounds 3600
PYTHONPATH=. python3 "$RUNNER" --condition private --plasticity aversive-competitive
PYTHONPATH=. python3 "$RUNNER" --condition private --public-warmup 1200
PYTHONPATH=. python3 "$RUNNER" --condition private --signal-ticks 1
```

The default seeds are 17, 29, 47 and 59, with 12,000 trials, three channel ticks and consolidation every 16 trials. Repeat the three public-goal commands with `--seeds 137 149 157 163 --rounds 3600` for the fresh-seed confirmation. The isolated controls change environment and feedback, not the learner's implementation.

#### Recommended next experiment, in priority order

1. **Test action-conditioned local credit and exploration before adding more curiosity.** Put reward predictions on source-to-motor contacts, or an equivalent neural action-conditioned circuit, rather than one expectation shared by all actions at a relay. Compare this alone, balanced motor exploration alone, and both against the unchanged learner. Measure actual joint discovery rates, learning curves for every goal, and retention of public-goal competence after the private transition. Do not supply correct actions, correlate agents' random streams, or use hidden partner state. Include the depletion/camping regression controls: suppressing negative updates indiscriminately could reintroduce the old problem.
2. **Validate learning progress against matched prediction problems.** Compare deterministic action-conditioned outcomes, stochastic outcomes with the same marginal reward distribution, and changes in outcome distribution without any predictor improvement. Condition error measurements on locally available action/activity, preserve independent agents, and distinguish a better predictor from easier recently sampled examples. Only after this control separates those cases should progress modulate earlier eligible decisions. Any analog critic or broadcast remains explicitly identified as neural-state bookkeeping unless an actual spiking circuit is demonstrated.
3. **Only then return to autonomous lobby negotiation.** Require both directions and all three goals on fresh seeds, plus mute/shuffle ablations, before transferring to the persistent playground. Retest old station skills, reversal, stranger swaps and harder raw inputs without tuning on evaluation scenes. Giving awake agents an optional wait/continue affordance is a reasonable later environment experiment, not evidence that a learned handshake already exists.

The evidence supports a coordination-credit bottleneck and a limitation of the current progress measurement, not a proven replacement learning rule. No new architecture, hardcoded solution or production reward change was installed during this investigation.

### Iterative local-credit interventions

The subsequent implementation pass adds opt-in, general-purpose mechanisms while preserving existing defaults:

- `--credit action` stores separate intermediate/terminal reward predictions, curiosity predictions and fast/slow error traces on each source-to-motor synapse. The same sensory relay can therefore learn different reward statistics for different motor outputs. These are local analog synaptic fields, not a separately demonstrated spiking critic or an environment rule table.
- `--exploration broad` increases the relative Gumbel temperature floor from 0.22 to 0.5 times the drive spread for every effector. It introduces neither a preferred action nor shared randomness. On a deterministic 1,000-choice diagnostic with one strong and two weak motors, weak choices increased from 22 to 205.
- `--plasticity symmetric` gives positive feedback the same unhabituated, normalized direct update budget that aversive feedback already gives negative outcomes. It retains existing prediction-error credit, habituation and consolidation. A frequent contact given 75% positive outcomes collapsed near the labile floor under aversive credit; the symmetric variant retained weight above 0.2 and still weakened under sustained negative feedback. This is a scripted plasticity control, not a cognitive benchmark result.
- `--plasticity covariance` uses signed eligibility: presynaptic relay activity tags each motor's firing minus its local exponentially averaged firing rate (rate 0.02). The average starts uniformly, updates only during learning, and stays separate for each contact. Reward-centered credit strengthens correlated firing and weakens anticorrelated contacts. This variant uses relay-centered reward prediction and accumulated eligibility but omits hit-based habituation; it rejects `--credit action`, which would remove the action/reward covariance being measured. Witnessed actions are sensory observations and receive no direct motor credit.
- `--plasticity value --credit action` calibrates labile efficacy to the contact's learned terminal return: `clip(0.12 + 0.12 * prediction, 0.012, LABILE_LIMIT)`, plus any configured local curiosity bonus. Intermediate feedback updates a separate predictor without overwriting terminal efficacy. Repeated negative feedback can still contradict stable efficacy after labile weight reaches its floor. This opt-in analog critic control did not solve negotiation by itself.
- `--exploration homeostatic` gives every motor an initially zero local inhibition bias. Learning-time firing changes it by `0.01 * (fired - 1 / motor_count)`, bounded by the group's motor count. Bias supplies inhibitory/excitatory current scaled by the group's mean incoming drive; exploration temperature uses the resulting drive spread. Sleep preserves biases, and frozen choices use them without updating them. This mechanism applies identically to all effector groups, without identifying stations, signals, partners or correct actions. Its uniform firing-rate set point is an inductive bias, not a task solution, and may interfere with naturally skewed action frequencies.

All mechanisms operate on local neural activity/state and scalar feedback. None accesses hidden goals, assigns token meanings, shares agent state or computes a task answer. The prediction/firing averages, sparse sensory encoding and synaptic update arithmetic remain analog/Python architectural mechanisms. The isolated negotiation environment and its public-goal controls remain external experimental scaffolding, not an acquired curriculum.

#### Iteration outcomes before basic training

The isolated negotiation task has 72 frozen held-out-clutter probes per pair: three goals in each direction, 12 probes per goal. The table reports every development seed, not a successful subset. All rows use joint feedback; public goals are a separate information control.

| Intervention | Trials per pair | Seed 17 | Seed 29 |
| --- | ---: | ---: | ---: |
| Aversive, action credit | 12,000 | 48/72 | 24/72 |
| Aversive, broad exploration | 12,000 | 37/72 | 24/72 |
| Aversive, action + broad | 12,000 | 42/72 | 24/72 |
| Public goals, aversive, action + broad | 12,000 | 72/72 | 72/72 |
| Symmetric | 12,000 | 48/72 | 48/72 |
| Symmetric, action | 12,000 | 48/72 | 48/72 |
| Symmetric, action + broad | 12,000 | 36/72 | 24/72 |
| Public goals, symmetric, action + broad | 12,000 | 48/72 | 48/72 |
| Covariance | 12,000 | 24/72 | 24/72 |
| Covariance + broad | 12,000 | 24/72 | 24/72 |
| Public goals, covariance | 12,000 | 24/72 | 24/72 |
| Combined, relay control | 24,000 | 24/72 | 24/72 |
| Combined, action | 24,000 | 24/72 | 24/72 |
| Combined, action + broad | 24,000 | 24/72 | 12/72 |
| Public goals, combined, action | 24,000 | 48/72 | 24/72 |
| Value, action | 12,000 | 24/72 | 24/72 |
| Value, action + broad | 12,000 | 24/72 | 24/72 |
| Public goals, value, action | 12,000 | 48/72 | 48/72 |
| Disconnected training, value, action | 12,000 | 24/72 | 24/72 |
| Aversive + homeostasis | 12,000 | 72/72 | 72/72 |
| Public goals, aversive + homeostasis | 12,000 | 72/72 | 72/72 |
| Symmetric, action + homeostasis | 12,000 | 72/72 | 48/72 |
| Value, action + homeostasis | 12,000 | 60/72 | 60/72 |

Motor homeostasis was the first intervention to establish all three private-goal conventions in both directions on both development seeds, without public warmup. At 12,000 trials, directional scores were 36/36 each; disconnecting their trained channels reduced joint performance to 24/72 each. Shuffled channels scored 27/72 and 29/72. Final-pulse substitutions changed listener commitment on 36/72 and 60/72 probes. Muting A reduced scores to 36/72 and 48/72; muting B gave 48/72 each. In multi-tick conversations, a directional mute can also affect replies and the opposite direction.

Fresh-seed confirmation, without changing parameters, scored 60/72, 72/72, 72/72 and 72/72 on seeds 47, 59, 137 and 149. Seed 47 lost one goal in A-to-B communication; its no-clutter score was also 60/72, so this was not simply held-out-clutter failure. Independently disconnected training scored 24/72 on all four seeds 17, 29, 47 and 59, with no final-pulse sensitivity. Longer 48,000-trial runs regressed to 60/72 and 48/72 on seeds 17 and 29. Thus discovery improved substantially, but indefinite retention is not established. Uniform motor homeostasis may keep perturbing useful nonuniform signal conventions; reward-modulated homeostasis is a hypothesis, not an implemented or verified fix.

The action-conditioned balanced curiosity control with symmetric plasticity scored 8/8, 4/8, 8/8 and 8/8 on learnable scenes for seeds 17, 29, 47 and 59, with the same retention scores. It did not establish a reliable exploration or transfer advantage.

Reproduce isolated controls using the previously linked session runner:

```bash
PYTHONPATH=. python3 "$RUNNER" --plasticity aversive --exploration homeostatic --seeds 17 29 47 59 137 149
PYTHONPATH=. python3 "$RUNNER" --plasticity aversive --exploration homeostatic --condition disconnected
PYTHONPATH=. python3 "$RUNNER" --plasticity aversive --exploration homeostatic --seeds 17 29 --rounds 48000
```

### Fixed basic-training curriculum

`--basic-training` implements an initial **shared-CooperativeBrain** curriculum, not a wrapper that runs unrelated game scripts and pretends their separate memories trained this pair.

1. **Public station practice:** grove, vault and bench. Each public stage alternates actors and gives each agent N action attempts with the public station observation. Rewards remain environmental outcomes. Both may emit arbitrary signals, but communication is not necessary here.
2. **Private station practice:** N attempts at each of the three stations using its existing asymmetric sensory interface and actual partner transmissions. The private bench stage uses raw traveler traits; there is no separate raw-bench stage or supplied comparison cue.
3. **Partner introduction:** N joint-choice attempts. An environmental private spotlight alternates between agents; arbitrary emissions are followed by simultaneous choices. The environment rewards selecting the highlighted door together, without telling either brain what to emit or how to interpret a partner.
4. **Free choice:** the same pair enters the normal persistent lobby, with unchanged task rewards, depletion, sleep and reversal behavior.

`BASIC_TRAINING_STAGES` defines seven stage entries: public and private
practice for each of three stations (six N-sized allocations) plus N
partner-introduction attempts, or 7N nominal stage allocations. Public stages
alternate between two agents and therefore use 2N simulator turns per station;
the current scheduler runs 10N completed curriculum turns before sleep
interruptions (6N public, 3N private and N introduction). Enabling prisoners
choice adds N three-round matches (3N played rounds). Incorrect attempts
count toward the budget. The schedule makes one fixed pass through each
supported stage, not "repeat until solved." There is no mastery gate,
adaptive station choice, hidden answer, dialect translation or shared memory.
Raw traveler traits are sensory input; no equality cue is supplied.

The curriculum preserves brain objects, synapses, predictors, motor biases and continuous sleep clocks. Fresh training pairs automatically prepare before their first free-play run when the option is enabled. Explicitly supplied adults and frozen probes do not automatically repeat preparation. Evaluation keeps untrained baselines untrained and uses held-out clutter; it does not promote a failed level to success. Reports give each stage's observed outcomes, post-training directional/channel probes and raw-bench frozen accuracy. Existing commands retain zero basic training by default.

**Scope limitation:** older foraging, dungeon, inspection, signaling and other standalone toys instantiate different controllers, including external planning/memory scaffolding. They are not yet adapters for this same learner. Running `all` does not transfer their memories into CooperativeBrain. Porting their observation/action/reward interfaces is a separate architectural project; this implementation does not claim every legacy toy is covered.

```bash
python3 -m experiments.games playground --basic-training \
  --plasticity aversive --exploration homeostatic --spotlight --depletion-turns 24 \
  --rounds 12000 --seeds 17 29 47 59
```

Matched-budget controls can replace `--basic-training 150` with
`--warmup-rounds 1500` (10N completed curriculum turns), add
`--condition disconnected`, or omit `--exploration homeostatic`. These
separate curriculum structure, transmitted communication and motor
homeostasis. A successful introductory exercise is not proof of autonomous
lobby negotiation, raw-trait reasoning, stranger understanding or learning
what is worth learning.

#### Historical basic-training evaluation

> **Historical curriculum:** The measurements below used the former schedule
> with a separate raw-bench stage and 1,650 practice attempts at `N=150`.
> Current `BASIC_TRAINING_STAGES` and its 10N turn schedule differ; the old
> scores are not results for the current curriculum. No rerun under the
> current schedule is reported here.

Each historical condition ran on development seeds 17/29 and fresh seeds
47/59 with 12,000 free-play turns, aversive plasticity, private spotlight and
depletion duration 24. The former curriculum and matched staged control each
had 1,650 practice attempts on the same uninterrupted sleep clock. Scores are
final frozen **grove / vault / coarse bench**, with denominators **36 / 36 / 24**.

| Condition | Seed 17 | Seed 29 | Seed 47 | Seed 59 |
| --- | --- | --- | --- | --- |
| Basic training + homeostasis | 36 / 36 / 24 | 36 / 36 / 24 | 36 / 24 / 24 | 36 / 36 / 24 |
| Matched 1,650-turn staged practice + homeostasis | 36 / 36 / 24 | 36 / 36 / 24 | 36 / 36 / 24 | 36 / 36 / 24 |
| Basic training, standard exploration | 12 / 36 / 24 | 24 / 36 / 24 | 12 / 24 / 24 | 12 / 24 / 12 |
| Basic training + homeostasis, disconnected training | 12 / 12 / 12 | 12 / 12 / 12 | 12 / 12 / 12 | 12 / 12 / 12 |

All four connected curriculum pairs exceeded the fixed-action baseline at all three stations simultaneously, including both station communication directions; three were perfect. Disconnected training did not. Nevertheless, the basic curriculum did **not** outperform matched staged practice on station accuracy. Exposure is implemented and useful skills can emerge over subsequent free play, but a single curriculum pass does not certify mastery.

Before free play, curriculum scores were 24/24/12, 24/12/24, 36/24/12 and 36/12/24 (the same denominators above). Thus several skills remained incomplete immediately after preparation. On seed 17, public practice achieved 245/300 grove, 263/300 vault and 290/300 coarse bench, but later private practice achieved only 76/150, 77/150 and 98/150; raw bench scored 79/150 and introductory negotiation 32/150. These lower scores were not concealed or used to extend training.

Frozen actual-world spotlight capture pooled across seeds was 178/359 for the curriculum with homeostasis, 140/373 for matched staged practice, 128/395 without homeostasis and 73/429 after disconnected training. This is descriptive, not a significance claim: trajectories and offer denominators depend on the learned policies. More controlled fixed-ready spotlight matches were 87/96, 29/96, 33/96 and 34/96 for the curriculum versus 35/96, 29/96, 42/96 and 27/96 for staged practice. The strong seed-17 improvement did not replicate cleanly on fresh seeds. Actual-world final-pulse substitutions changed listener commitment on 18/48, 22/48, 12/48 and 12/43 curriculum probes, versus 0/48 on every disconnected-trained pair. Sensitivity alone is not evidence that the signal use is useful.

An additional reporting/retention diagnostic used the same curriculum with only 1,200 free-play turns, no spotlight and seeds 17/29. Raw-bench frozen accuracy immediately after preparation was 11/24 and 14/24, and after free play was 12/24 each. **Raw relational comparison was not learned.** These shorter diagnostics are not pooled with the 12,000-turn matrix.

Before the curriculum addition, the 450-turn staged/homeostatic playground control produced final station scores 36/36/24, 36/36/24, 24/36/24 and 36/24/24 on these same seeds; frozen spotlight capture was 51/92, 43/99, 48/90 and 41/85. This confirms that homeostasis, not the new curriculum alone, contributed materially to the earlier breakthrough. Persistent station training remains external scheduling; emergent signaling remains an observed neural-policy behavior. Fresh seeds replicate learning under independently generated rules, not zero-shot transfer to unseen rules.

Computational cost for this implementation pass: 57 isolated pair-condition runs containing 841,200 training trials, plus 22 playground pair-condition runs/short diagnostics containing 273,900 practice/free-play attempts. The combined 1,115,100 count excludes frozen probes, sleep interruptions, the separate curiosity control and software tests; these are trials, not that many independent brains. Longer isolated runs exposed retention regressions, and no new stranger-swap or harder-task success is claimed. The full software suite passes 124 tests; focused curriculum tests cover per-agent exposure, stage order, private/raw input isolation, independent state, continuous sleep, frozen/adult exclusions and impossible schedules.

The next architectural question is preserving successful conventions without indefinitely forcing uniform effector use. The next curriculum question is whether gradual loss of public sensory access improves private communication at matched budgets. Neither should be answered by supplying token meanings, selecting successful seeds, adding station-specific rewards or training on evaluation scenes.

### Reward-sensitive homeostasis follow-up

The opt-in `--exploration reward-homeostatic` reuses the same learned motor biases and inhibitory currents, but changes their adaptation:

- Ordinary choices do not increase inhibition merely because a motor fired.
- At terminal feedback, each motor's activity is the largest positive local synaptic eligibility ending at that motor. Activity is normalized within its effector group, avoiding amplification from having more sensory marks.
- Negative feedback changes bias by `0.01 * min(1, -reward) * (activity_share - 1 / motor_count)`, with the existing bounds. Repeated unsuccessful firing increases inhibition; less-active alternatives gain an opportunity to compete.
- Positive feedback relaxes the active motor's positive inhibition by `0.01 * min(1, reward) * activity_share * inhibition`. It does not penalize productive frequency.
- Zero feedback does not adapt bias. In particular, correctly ignoring toxic food is not misclassified as a failure.
- Intermediate feedback retains eligibility without adapting bias. Terminal feedback clears it; sleep also clears eligibility while preserving learned biases. Witnessed actions do not themselves adapt motor bias, and frozen evaluation does not update it.

This is a general analog reward-modulated neural-state mechanism, not an external classifier of good actions. It does not identify unknown actions' true value or distinguish noise from learning opportunity by itself; existing nonzero exploration remains. It also changes adaptation timing from every decision to eligible terminal feedback. Therefore, a retention improvement cannot yet be attributed solely to reward sensitivity rather than timing/update frequency; a terminal-timing-matched unconditional control is still needed.

The initial isolated uniform-goal matrix used aversive plasticity, relay credit and the same seeds/budgets as the previous homeostatic runs. At 12,000 trials, reward-sensitive scores were **72/72, 72/72, 72/72 and 48/72** for seeds 17, 29, 47 and 59, versus **72/72, 72/72, 60/72 and 72/72** under ordinary homeostasis. This is not a uniform discovery improvement. Independently disconnected reward-sensitive training scored **24/72** on all four seeds.

The matched no-homeostasis baseline scored **48/72, 48/72, 36/72 and 48/72** at 12,000 trials.

At 48,000 trials, reward-sensitive scores were **72/72, 72/72, 72/72 and 60/72**, versus **60/72, 48/72, 60/72 and 60/72** with ordinary homeostasis. The fresh-seed controls used the same extended budget and evaluation schedule. Development seeds 17/29 retained perfect scores; fresh seed 47 improved on the control, while seed 59 remained incomplete despite recovering from 48/72 at 12,000 trials. All four reward-sensitive pairs scored 24/72 with their channels disconnected at the final checkpoint; shuffled-channel scores ranged from 24/72 to 35/72.

#### Useful repetition under skewed goal frequencies

The environment, not the learner, sampled grove/vault/bench goals in proportions **80% / 10% / 10%**. Evaluation still gave every goal 24 frozen probes across both directions. The table weights those observed goal accuracies by the training distribution; it does not train on evaluation scenes.

| Plasticity / exploration | Seed 17 | Seed 29 | Seed 47 | Seed 59 |
| --- | ---: | ---: | ---: | ---: |
| Aversive / standard | 80% | 80% | 80% | 80% |
| Aversive / ordinary homeostasis | 10% | 20% | 15% | 15% |
| Aversive / reward-sensitive homeostasis | 50% | 15% | 10% | 95% |
| Symmetric, action credit / ordinary homeostasis | 80% | 80% | 80% | 80% |
| Symmetric, action credit / reward-sensitive homeostasis | 80% | 80% | 80% | 10% |

The standard learners simply chose the frequent goal: their balanced scores were 24/72, not complete communication. Reward sensitivity improved on ordinary homeostasis in some cases but **did not reliably preserve a useful frequent choice**. The exceptional 95% seed is not grounds to recommend the mode. Symmetric credit preserved the majority habit in several cases without establishing all three conventions.

A scripted local diagnostic separated inhibitory adaptation from synaptic learning: with a frequent contact receiving 80% positive / 20% negative feedback, its late mean labile efficacy was **0.0157** with aversive plasticity, **0.5636** with symmetric plasticity and **0.1920** with value plasticity. Reward-sensitive motor inhibition was approximately **0.1691** in all three. Thus a productive contact can still lose efficacy through the separate aversive rule even when its homeostatic inhibition is modest. Fixing that local erosion with an existing symmetric rule did not solve the wider skewed coordination problem.

#### Transfer to the actual playground

The same basic-training/12,000-free-play spotlight/depletion-24 protocol, with only exploration changed, produced final frozen station scores:

| Seed | Grove / 36 | Vault / 36 | Coarse bench / 24 | Raw bench / 24 | Fixed-ready spotlight / 96 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 17 | 12 | 24 | 12 | 12 | 37 |
| 29 | 24 | 36 | 24 | 15 | 15 |
| 47 | 24 | 36 | 24 | 17 | 33 |
| 59 | 24 | 36 | 24 | 12 | 37 |

No reward-sensitive pair exceeded the always-ignore grove baseline while simultaneously mastering the other stations. These results are substantially worse than ordinary homeostasis with the same curriculum. Raw-bench scores do not establish reliable relational comparison. **Keep this variant experimental; do not replace the previous mode or claim cooperation is fixed.**

Frozen actual-world spotlight capture was **152/368**, versus **178/359** under the previous ordinary-homeostasis curriculum condition. These are policy-dependent opportunities, not a significance test. Across the four reward-sensitive training runs there were still **2,278 matched depleted-door failures** and **10,357 individual depleted attempts**: adding reward sensitivity did not eliminate wasted entry behavior.

Reproduction uses the existing archived evidence runner for isolated controls and the repository CLI for the full playground:

```bash
PYTHONPATH=. python3 "$RUNNER" --exploration reward-homeostatic --seeds 17 29 47 59
PYTHONPATH=. python3 "$RUNNER" --exploration reward-homeostatic --seeds 17 29 47 59 --rounds 48000
PYTHONPATH=. python3 "$RUNNER" --exploration reward-homeostatic --seeds 17 29 47 59 --goal-weights 8 1 1
PYTHONPATH=. python3 "$RUNNER" --exploration homeostatic --seeds 17 29 47 59 --goal-weights 8 1 1
PYTHONPATH=. python3 "$RUNNER" --exploration standard --seeds 17 29 47 59 --goal-weights 8 1 1
PYTHONPATH=. python3 "$RUNNER" --plasticity symmetric --credit action --exploration reward-homeostatic \
  --seeds 17 29 47 59 --goal-weights 8 1 1
python3 -m experiments.games playground --basic-training 150 --rounds 12000 --plasticity aversive \
  --exploration reward-homeostatic --spotlight --depletion-turns 24 --seeds 17 29 47 59
```

The follow-up adds no hidden-state access, signal meaning, preferred station, shared agent state or reward-rule change. Its positive retention result and negative transfer/skew results are different findings, not interchangeable success measures. Next controls should isolate terminal update timing, then investigate context-local reward credit and retention without supplying correct actions.

This follow-up evaluated **38 isolated pair-condition runs / 672,000 training trials**, plus **four playground runs / 54,600 practice and free-play attempts**, excluding frozen probes, interruptions and the scripted contact diagnostic. Together with the preceding pass, the documented total is **1,841,700** training trials/attempts, not independent brains. Software validation passes **127 tests**, with new cases for productive repetition, nonzero neutral-outcome inhibition preservation, delayed effector credit, underused alternatives, positive relaxation, witnessing and frozen independent pairs. The previous default-mode frozen probes remain unchanged.

### Sustained coordination, interference and shared-lattice memory

The [retention runner](experiments/games/coordination_retention.py) provides an in-repo version of the isolated three-goal task. Two independent brains train with the playground's conversation loop, alternating which one sees the goal cue. Training uses scalar feedback for joint success and consolidates every 16 trials. Each frozen checkpoint uses 72 probes balanced by goal and informed partner, with unseen clutter and matched tie-breaking. It reports joint and individual accuracy per cell, how many previously correct probes stayed correct, channel controls, historical partner swaps, and fixed-partner replay with final-token substitution. The archived task used a different runner, so comparisons in this section use the new runner on both sides.

#### Continued training in the original task

Each cell lists the joint counts out of 72 for seeds **17, 29, 47, 59** in order.

| Motor inhibition | 12,000 trials | 24,000 trials | 48,000 trials |
| --- | --- | --- | --- |
| Ordinary homeostasis | 72, 60, 72, 72 | 60, 60, 48, 72 | 48, 60, 60, 48 |
| Terminal timing, same correction on success and failure | 72, 72, 72, 72 | 72, 72, 60, 48 | 48, 72, 72, 48 |
| Reward-sensitive terminal correction | 72, 60, 72, 72 | 72, 72, 60, 72 | 72, 72, 72, 72 |
| Leaky homeostasis | 72, 72, 72, 72 | 72, 72, 72, 72 | 72, 72, 72, 72 |

`terminal-homeostatic` and `reward-homeostatic` use the same motor eligibility and both skip neutral or nonterminal feedback. The timing control applies the same rate correction to positive and negative results. Its four pairs remained below reward-sensitive homeostasis in aggregate at 48,000 trials. In `leaky-homeostatic`, a group's motor bias retains 99.5% of its previous value on each training choice before the usual firing-rate correction. On fresh seeds 173 and 181, leaky scores were **48 → 72 → 72** and **72 → 60 → 72**. Reward-sensitive scores were **72 → 60 → 72** and **72 → 72 → 48** on the same seeds. A final perfect score can follow a substantial interim loss.

Independently disconnected leaky training scored **24/72, 24/72, 24/72 and 12/72** on the four development seeds. The normally trained leaky pairs all scored 24/72 when evaluated with the channel disconnected at 48,000 trials.

Extending leaky training to 96,000 trials exposed further drift. All six pairs scored 72/72 at 48,000. Seed 59 fell to 60/72 at 72,000 and recovered by 96,000. At 96,000, seeds 17 and 181 scored 60/72 and the other four scored 72/72.

Restoring only the 12,000-trial inhibition at the 24,000-trial ordinary checkpoint recovered **60 → 72** and **48 → 72** for seeds 17 and 47. Current excitatory synapses were held fixed. The same intervention failed to recover seed 17 at 48,000 trials. In leaky seed 47, the pair scored 72/72 at both endpoints, but swapping in only the old A lowered the late pair to 60/72. These controls show both suppression of previously usable pathways and changes in compatibility between partners. Frozen replay scores separate a change in what a sender emits from a change in what a receiver does with the same stream.

#### Retention during new learning

From the first checkpoint, independent copies train for 12,000 more trials. A blocked branch gets a second room with a rotated cue–goal mapping. An interleaved branch splits the same total practice budget equally across rooms. A reversal branch changes the mapping within the original room. The two-room branches should preserve the old skill and learn the new mapping. Reversal should learn the new mapping in the old room. Both rooms use the same physical actions and signal alphabet.

- **Shared public cues:** The second room adds a single visible mark. All 16 blocked pairs across ordinary, terminal-timing, reward-sensitive and leaky inhibition lost every originally correct probe in the old room. Most reached 72/72 in the new room. Interleaving at the same total budget did poorly in both rooms.
- **Separate room marks:** Giving each room its own distinct label produced old/new scores of **0/72, 0/60, 12/72 and 12/72** for the four leaky pairs after blocked practice. Here each side of the slash is a joint count out of 72. Restoring old inhibition recovered up to 24 old probes in two seeds. Much of the loss remained.
- **More distinct public cues:** Giving the five public marks separate identities in each room raised leaky blocked scores to **72/60, 72/36, 72/72 and 48/60**. The fresh pairs reached **60/72 and 72/72**. Seed 173 had started at 48/72 in the first room and kept all 48 previously correct probes. Seed 181 kept all 72. Interleaving improved some old scores but none of these six pairs scored above 48/72 in the annex on the same total budget. The setup supplies richer perceptual differences between the rooms and keeps private goals, actions and rewards unchanged.
- **Slowing erosion of frequent contacts:** `precision-aversive` applies the existing relay rarity factor to both the extra aversive update and the reduction of stable efficacy. With leaky inhibition, the four development pairs reached 72/72 in continued original-room training. After shared-cue blocked practice, new-room scores were **0, 12, 24 and 0**. Slower erosion made adapting to the new mapping substantially harder.
- **Activity-local inhibition:** `local-homeostatic` stores inhibition on each relay-to-motor contact. Inhibitory state adapts only on active contacts. The same leaky update is applied locally and the readout averages the active inhibition. By 12,000 trials these pairs reached **24/72, 24/72, 48/72 and 36/72**. At 48,000 they scored **24/72, 36/72, 12/72 and 36/72**. Localizing this firing-rate rule impaired convention learning, leaving little learned behavior for the room-switch test to preserve.

In the shared-cue branch, restoring the early excitatory drive on receptors with no room-specific mark took the old room from **0/288** back to **288/288**, with late inhibition and room-specific excitation in place. The same intervention took the new room from **276/288** to **0/288**. The shared contacts drove conflicting actions under the two mappings and the new room's room-specific contacts could not support the acquired behavior by themselves. With more distinct cues, restoring shared excitation gave **276/288** old and **180/288** new, compared with **264/288** old and **228/288** new before the intervention.

The first interleaved protocol gave each pair 6,000 annex trials, half the blocked group's exposure to the annex. A matched-exposure control doubled interleaved practice to 24,000 trials, evenly split across the two rooms. Shared-cue scores stayed at **24/24, 12/24, 12/24 and 24/36**. Distinct public cues gave **36/48, 72/72, 60/48 and 72/36**. One pair learned both mappings perfectly with the additional exposure. The other pairs illustrate the remaining variation under the same schedule.

The full playground provides a separate transfer check. With 150 trials per basic-training stage and 12,000 subsequent free-play turns, ordinary homeostasis exceeded the fixed-action baseline at all three stations in **4/4** development pairs. Leaky homeostasis did so in **1/4**. Leaky final grove/vault/coarse-bench counts were **24/24/12, 36/36/24, 24/36/24 and 12/36/24**, with denominators 36, 36 and 24. The grove's always-ignore baseline is 24/36.

As a separate historical regression check, the scaffolded integrated sign-and-navigation experiment on seed 107 retained **12/12** old signs with use-dependent learning versus **4/12** with standard decay. Both learned **12/12** new signs and scored **32/32** on direct navigation. With use-dependent retention, the picture drove the changed goal on **12/12** probes and **0/12** after the word relay was cut. This was a different, scaffolded controller; these scores are not neural capabilities demonstrated by the current shared brain and cannot be reproduced from this branch.

#### Shared-lattice delayed readout pilot (archived circuit)

The historical signal-memory circuit (`brain/signal_memory.py`, removed from
this branch) connected a fixed recurrent ring for each input pulse to existing
sensory receptors in each agent's motor lattice. A read spike released activity
from the ring. When the recalled pulse coincided with a live sensory mark, it
could activate that pair's already-trained receptor. Existing plastic relays
and competing motor neurons determined the final choice. The evaluator copied
trained brains, wrote the final delivered pulse once, advanced empty ticks and
supplied the read spike and live context. The ring was the sole source of the
remembered pulse on the delayed path. The ring wiring, timing, and matching of
circuit inputs to the existing receptors were designed for the pilot. These
results are preserved as historical measurements, not reproducible from this
branch or evidence for the current shared brain.

- **One room:** Normal exchanges scored **288/288** before and after adding the dormant circuit. Using only the final pulse immediately scored **276/288**. At delays of 0, 12, 31 and 101 ticks, the intact circuit reproduced all 288 immediate final-pulse motor choices. Cutting recurrence preserved all choices at zero delay and dropped performance to **96/288** from 12 ticks onward. Withholding the read spike also gave **96/288**.
- **Two perceptually distinct rooms:** The same six pairs that practiced both mappings scored **768/864** with full exchanges and **756/864** with only the final pulse. Intact recurrence again reproduced every immediate final-pulse choice through 101 ticks. At 101 ticks, cutting recurrence or withholding the read spike yielded **276/864**.

These probes show that recurrent activity, current sensory input, learned motor associations and motor competition can operate on one graph per agent. Learning was frozen during the memory probes, the informed agent's choice came from the normal exchange, and the evaluator chose which pulse to write and when to read.

#### Learning through the recurrent input

An additional arm attached the same circuit before practice. The active pulse was written once per receiver's action, followed by 12 blank ticks and the read spike. At training time the encoder provides the same candidate pulse contacts for each current mark. The pulse released by the ring can fire those contacts. The existing relay eligibility and scalar reward update operate on the resulting activity. The ring uses fixed connectivity and the simulator schedules the read and consolidation.

After 12,000 trials, the four development pairs all scored **72/72** on frozen tests at 101 ticks. The two fresh pairs scored **72/72** and **48/72**. The combined score was **408/432** intact and **132/432** with the rings cut at test time. For two matched development seeds, zero-delay training also yielded **72/72** each. Training with a 12-tick gap and the rings cut produced **36/72** and **24/72** when subsequently tested with intact rings. These controls separate the ability to carry a pulse from the learned use of that pulse.

The same six pairs also trained through the delayed path in two perceptually distinct rooms. At 101 ticks, the main-room score went from **408/432** to **384/432** after 12,000 trials in the annex. The annex scored **408/432**. The two-room total was **792/864** with the rings intact and **276/864** with the rings cut at evaluation. Under the shared-cue version, the two development pairs tested dropped from **144/144** to **0/144** in the main room and reached **132/144** in the annex. Training through the recurrent path leaves the overlapping-context problem in place.

#### Contribution of synaptic consolidation

Two paired controls repeated the distinct-room delayed experiment, with sleep every 16 trials or with sleep disabled from the start. Frozen probes at 101 ticks also substituted each synapse's stable or labile component for its usual effective weight. The recurrent input and motor inhibition were left in place.

| Condition | Main room before annex practice | Both rooms after annex practice |
| --- | ---: | ---: |
| Ordinary weights after scheduled sleep | 144/144 | 276/288 |
| Stable component of the same synapses | 144/144 | 276/288 |
| Labile component of the same synapses | 72/144 | 168/288 |
| Trained with sleep disabled | 72/144 | 96/288 |

These two seeds show that the consolidated component can support the learned associations on the same graph as the delayed read. The sleep ablation tests the controller's complete sleep operation. The component ablation isolates the efficacy supplied by the consolidated synapses at evaluation. The protocol externally schedules consolidation.

```bash
python3 -m experiments.games.coordination_retention --exploration leaky-homeostatic
python3 -m experiments.games.coordination_retention --exploration terminal-homeostatic
python3 -m experiments.games.coordination_retention --exploration leaky-homeostatic \
  --checkpoints 12000 --branch-trials 12000 --room-cues distinct --seeds 17 29 47 59 173 181
python3 -m experiments.games.coordination_retention --exploration leaky-homeostatic \
  --checkpoints 12000 --branch-trials 12000 --phases blocked --diagnose-shared-contacts
python3 -m experiments.games.coordination_retention --exploration leaky-homeostatic \
  --checkpoints 12000 --branch-trials 24000 --phases interleaved --room-cues distinct
python3 -m experiments.games.coordination_retention --exploration leaky-homeostatic \
  --checkpoints 12000 48000 72000 96000 --seeds 17 29 47 59 173 181
python3 -m experiments.games.delayed_coordination
python3 -m experiments.games.delayed_coordination --annex-trials 12000
python3 -m experiments.games.delayed_coordination --train-delay 12 --seeds 17 29 47 59 173 181
python3 -m experiments.games.delayed_coordination --train-delay 12 --cut-during-training --seeds 17 29
python3 -m experiments.games.delayed_coordination --train-delay 12 --annex-trials 12000 \
  --seeds 17 29 47 59 173 181
python3 -m experiments.games.delayed_coordination --train-delay 12 --annex-trials 12000 \
  --sleep-every 16 --component-probes --delays 101 --seeds 17 29
python3 -m experiments.games playground --basic-training 150 --plasticity aversive \
  --exploration leaky-homeostatic --spotlight --depletion-turns 24 --rounds 12000 --seeds 17 29 47 59
```

Use `--sleep-every 0` for the no-sleep control. A historical software-suite
run at the time of this record passed 162 tests; that count is not a current
test result.
The historical `--legacy` mode for the integrated-brain command has been
removed.

### Learned temporal context in one lattice (archived circuit)

The [temporal-context runner](experiments/games/temporal_context.py) tests whether
the brain can select conflicting actions from two preceding event orders even
when the decision-time observation and action menu are identical. `amber` then
`cedar` is rewarded for `press-left`; `cedar` then `amber` is rewarded for
`press-right`. The brain receives the event sequence, then the same
`door:closed` and `switch:ready` query in both cases. It receives only the
environment's scalar action outcome, not a room ID or context label.

The historical `TemporalReservoir` (`brain/temporal_context.py`, removed from
this branch) added 48 `CreditRelay` neurons to the `CooperativeBrain.lattice`.
Sparse random sensory projections activated those cells; recurrent links
among them carried transient state created by recent activity. Coactive
recurrent contacts received a local Hebbian update, and outcome-modulated
motor synapses used the existing brain learning rule. The task added no
context lookup table, separate policy, saved weight set, or episodic history
buffer. `brain.sleep()` consolidated dirty synapses through the existing
sleep mechanism. The runner reset transient activity between episodes,
blocked motor firing before the query, assigned environmental reward, and
controlled when sleep occurred. The 48-cell capacity, initial random
projection, phase gate, and episode reset were fixed experimental scaffolding;
the network did not discover its own reservoir size or the event alphabet.
These results document the removed recurrent circuit and are not reproducible
from this branch or evidence for the current shared brain.

The following results describe the historical **potentiation-only** rule,
before the recurrent-plasticity follow-up below. The first four seeds
(**17, 29, 47, 59**) each learned the first mapping before
seeing the second (**96/96** probes). After 12,000 blocked trials per seed
(6,000 per sequence), returning to both sequences scored **168/192**. Three
seeds recovered both mappings on every probe; seed 59 lost the original
mapping. With recurrent activity reset immediately before the query, or with
projections into the temporal cells cut, scores fell to **96/192**. Reversing
the event order while keeping the original reward map scored **24/192**; using
the correspondingly reversed map scored **168/192**. These interventions
support a causal role for order-dependent activity in this simple task, while
showing that retention is not reliable on every seed. Frozen probes use a copy
of the learned lattice and do not update its weights.

For clutter runs, each event contains random selections from a shared pool of
16 neutral sensory marks. Evaluation uses new combinations of those same marks,
so every distractor has an established sensory relay and can affect the neural
state. This tests variation over familiar distractor features, not transfer to
previously unseen sensory symbols.

| Historical potentiation-only condition, 4 development seeds | Correct / probes | Interpretation |
| --- | ---: | --- |
| Clean sequence, sleep enabled | 168 / 192 | Both mappings survived in 3 of 4 seeds |
| Clean sequence, no scheduled sleep | 168 / 192 | No measured benefit from sleep in this task |
| Two clutter marks per event | 120 / 192 | Above the 50% fixed-action baseline, but weaker and inconsistent |
| Variable event gaps (1–5 ticks) | 96 / 192 | At the 50% context-blind fixed-action baseline |
| Clutter plus variable gaps | 96 / 192 | At the 50% context-blind fixed-action baseline |
| 10% misleading reward outcomes | 192 / 192 | Clean-sequence result tolerated these exceptions on these seeds |
| Identical history with three alternating answers | 64 / 192 | Matches 1/3 chance; absent information cannot identify the answer |

Under the historical potentiation-only rule, the six planned probes were also
exercised. After mapping A's sequence to a new action while leaving B unchanged,
all four 1,000-trial runs scored **48/48** on the revised pair. A third sequence
was first punished for every action, then absent while B received 256 positive
practice trials; after its reward mapping improved, the brain learned the new
action on **24/24** probes in all four runs while retaining B on **24/24**.
These small extension runs are promising demonstrations of revision and
re-evaluation, not broad transfer evidence.

The **50% baseline** is achieved by always selecting one of the two rewarded
actions, regardless of sequence; uniformly guessing among all three actions
would score 1/3.

The sleep pathway is inside the brain: recurrent synapses strengthened during
experience are marked dirty and the existing `CooperativeBrain.sleep()` moves
their labile efficacy toward the stable component. In this benchmark, scheduled
sleep and no sleep tied on the same four-seed aggregate, so consolidation has
not yet been shown to improve context retention here. Sleep also does not yet
compress repeated sequences into fewer cells or a more abstract representation.
Variable timing is the clearest next target: test whether a general-purpose
multi-timescale recurrent trace can make sequence identity less sensitive to
gaps, with frozen order-shuffle, reset, and pathway-cut controls retained.

#### Recurrent plasticity follow-up

The audit was correct: the temporal runner had no depression for recurrent
contacts. `ReplayNode.learn()` contains a silent-target decay, but this runner
calls `lattice.tick()` with `learning=False`; reward feedback trains motor
contacts, and `sleep()` consolidates marked links upward. The former temporal
rule therefore only potentiated coactive recurrent and sensory-to-reservoir
contacts. The 0.65 cap bounded individual weights but did not balance outgoing
weights.

The runner now offers four explicitly comparable rules: the historical
`potentiation-only` baseline; `balanced`, which locally depresses a plastic
contact when its source fires and its target does not, and slowly weakens its
stable trace after repeated contradiction; `normalized`, which applies a
source-local outgoing weight budget; and `balanced-normalized`, which combines
those mechanisms. Normalization now budgets the total expressed efficacy
`sum(max(labile, stable))`, so consolidated weights cannot silently exceed the
budget. These are general synaptic rules in the brain module; the environment
still supplies only scalar outcomes. No task or context identity is used by
plasticity.

Across the same four seeds and 12,000 blocked trials per seed, a conservative
balanced setting (`depression_rate=0.00005`, `stable_decay_rate=0.000025`)
reduced saturation without changing the measured clean or familiar-clutter
scores. It is now the default. Stronger candidates reduced saturation further
but hurt clutter performance, so they remain selectable experiments rather
than defaults.

| Rule and condition, four seeds | Correct / probes | Recurrent links at labile cap | Reading |
| --- | ---: | ---: | --- |
| Historical potentiation-only, clean | 168 / 192 | 662 / 960 | One seed lost the first mapping |
| Conservative balanced, clean | 168 / 192 | 326 / 960 | Same score, about half as many capped links |
| Conservative balanced, two familiar distractors | 120 / 192 | — | Matches historical distractor result |
| Conservative balanced, variable event gaps | 96 / 192 | — | Still at the context-blind baseline |
| Conservative balanced, 10% misleading outcomes | 192 / 192 | — | Exceptions tolerated in these seeds |
| Moderate balanced (`0.0002` / `0.0001`), clean | 192 / 192 | 284 / 960 | Better clean score, worse distractor score |
| Moderate balanced, two familiar distractors | 96 / 192 | — | At the context-blind baseline |
| Balanced + normalization, scale 2, clean | 192 / 192 | 262 / 960 | More constrained outgoing efficacy |
| Balanced + normalization, scale 2, two distractors | 96 / 192 | 68 / 960 | Less saturation, but no clutter robustness |
| Strong balanced (`0.004` / `0.002`), clean | 96 / 192 | — | Depression was too aggressive |

The conservative rule also scored **192/192** on the 1,000-trial-per-seed
mapping-revision probe. In the separate previously punished-context revisit,
it learned the improved action on **96/96** probes, but retained the other
preferred context on only **72/96** probes: seed 17 lost that mapping. This is
still a real interference failure. The variable-gap and clutter controls
remain necessary; weak depression does not solve temporal generalisation.

The local rule is deliberately simple and has a trade-off: a pre-active,
post-silent pair is treated as negative evidence at the next tick. It does not
yet distinguish a truly unhelpful connection from one whose target fires later
than that one-tick window. The next useful mechanism to investigate is a
general-purpose temporal eligibility trace, then repeat the same clean,
clutter, variable-gap, revision and retention panels. Do not increase
depression merely to lower the cap count.

```bash
python3 -m experiments.games.temporal_context --seeds 17 29 47 59 --trials 12000
python3 -m experiments.games.temporal_context --seeds 17 29 47 59 --trials 12000 --clutter 2
python3 -m experiments.games.temporal_context --seeds 17 29 47 59 --trials 12000 --variable-gap
python3 -m experiments.games.temporal_context --seeds 17 29 47 59 --trials 12000 --misleading 0.1
python3 -m experiments.games.temporal_context --seeds 17 29 47 59 --trials 12000 --no-sleep
python3 -m experiments.games.temporal_context --seeds 17 29 47 59 --trials 12000 --plasticity potentiation-only
python3 -m experiments.games.temporal_context --seeds 17 29 47 59 --trials 12000 --plasticity balanced-normalized --normalization-scale 2
```

These results establish a narrow capability: the shared spiking lattice can
use a short learned event order to distinguish otherwise identical queries in
many clean trials. They do not establish robust context abstraction, long-term
episodic memory, or learned temporal invariance.
