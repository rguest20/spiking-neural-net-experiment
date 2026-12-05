# Game experiments

Run the four Python games from the repository root. Each seed controls the simulator and the agent's sampling. `--trace` prints selected observations, choices, and consequences.

```sh
python3 -m experiments.games all --seeds 103 107 131 173
python3 -m experiments.games all --seeds 211 223 227 229
python3 -m experiments.games foraging --seeds 101 --trace
python3 -m experiments.games dungeon --seeds 17 --trace
python3 -m experiments.games adaptive-dungeon --seeds 17 --trace
```

## Shared learning code

The simulator presents sensory features, executes the agent's move, and returns its observed consequence. The agent can submit that experience to [SleepMemory](experiments/scaffolding/sleep.py). Non-neural experimental code consolidates cues and consequences into prototypes and builds a spiking readout. During play, firing and inhibition determine whether the prototype emits a remembered feature or a predicted outcome. A quiet prediction can mean that the cue failed to activate a unique prototype, or that the activated prototype lacks enough evidence for any one outcome.

[ActionMemory](experiments/scaffolding/action_memory.py) gives each action its own `SleepMemory` in games that compare consequences. Two observations with identical scenery can therefore predict different outcomes for different actions. External Python scaffolding supplies exploration, action scoring, dungeon search, and the sleep schedule. Each game starts with fresh memory; a combined run that preserves one brain's knowledge as it switches between tasks is a separate experiment.

[WakeVeto](experiments/scaffolding/wake_memory.py) records an executed action whose outcome contradicted its forecast and can suppress that action in the same context. It is a Python working-memory mechanism outside the spiking lattice. The dungeon uses the visible scene as context. Foraging uses the recalled prototype, so rain or a different site can still evoke the same veto.

## Learn from demonstrations in the existing games

```sh
python3 -m experiments.games.demonstrations all --seeds 1091 1093 1097 1103
python3 -m experiments.games.demonstrations dungeon --seeds 1091 --trace
```

All observers get zero self-practice. Tests use fresh scenery with learning frozen. Dungeon, foraging and inspection use `SleepMemory` to consolidate demonstrations in Python and use the resulting spiking circuits to recall cues or predicted transitions. The dungeon's route search and the inspection policy run in the existing Python scaffolding. The three-gate test uses synaptic updates in the motor controller. [Demonstration protocol](experiments/games/demonstrations.py)

### Compose a dungeon route from watched clips

The demonstrator shows each clip six times, then the observer calls sleep once. It records visible states, the demonstrator's actions and the resulting states. The frozen test counts only routes completed by the planner, with random fallback disallowed. There are 30 probes from each start per seed.

| Watched demonstrations | Start in hallway with red key | Start in courtyard empty-handed |
| --- | ---: | ---: |
| Six full routes, original readout thresholds | 0/120 | 0/120 |
| Six full routes, calibrated thresholds | 120/120 | 120/120 |
| Six hallway-to-vault clips, calibrated thresholds | 120/120 | 0/120 |
| Six vault clips and six separate key clips, calibrated thresholds | 120/120 | 120/120 |

The original readout sometimes predicted that opening from the hallway would yield treasure. Raising its lowest threshold from 0.65 to 6.2 on development seeds 17 and 19 reduced those false matches. The table uses four other seeds with that threshold fixed. The separately demonstrated vault clip is shown before the key clip in each round. Their visible hallway state connects the two, so the planner can combine the learned steps without a demonstration of the full route. Hallway-only viewing gives it no demonstrated transition for the missing prerequisite. The experiment holds the map and red lock fixed.

### Watch a fallible forager

The demonstrator always eats the safe species and sometimes eats toxic ones. The occasional-error condition tries each toxic patch with 25% probability. The biased condition tries one of the toxic species with 80% probability and the other with 25%. One observer records the visible consequence of each meal, while the other records the choice to eat or ignore at every patch. Both use the same 60% agreement threshold and 90 watched patches per seed. The frozen probe uses a fixed season and sites absent from the demonstrations.

| Teacher and observer | Safe eats | Toxic eats |
| --- | ---: | ---: |
| Occasional errors, observe consequences | 120/120 | 0/240 |
| Occasional errors, copy choices | 120/120 | 0/240 |
| Biased errors, observe consequences | 120/120 | 0/240 |
| Biased errors, copy choices | 120/120 | 120/240 |

The imitation readout filtered out the occasional errors. The frequent bad habit passed its agreement threshold. Seeing sickness allowed the outcome learner to avoid it.

### Learn where to inspect from watched outcomes

The key associations come from watched attempts at plaques with agreeing cues. On conflicting plaques, a demonstrator tries a randomly chosen view or attempts a key immediately. The existing planner chooses its key from what it sees. `InspectionPolicy` records the observed view and terminal outcome and estimates success minus inspection cost. The control shuffles outcomes within the same visible mount and initial planning condition, keeping the actions and success totals. [Observation interface](experiments/scaffolding/inspection.py)

Across four seeds, the demonstrator opened 308/768 conflicting plaques. On 384 frozen probes, the outcome-trained observer chose the helpful view and opened the lock on 384/384. The shuffled control opened 139/384 and selected no helpful views. The mount types and layouts were familiar, with fresh visit clutter.

### Learn which gates to avoid from rejections alone

```sh
python3 -m experiments.games.demonstrations three-gates --seeds 1091 1093 1097 1103
```

Each of three familiar cues has one accepting gate and two rejecting gates. The simulator assigns the accepting gates separately for each seed. The demonstrator always picks a rejecting gate. Each trained condition watches 72 attempts per seed and sees no successful attempt. In the outcome conditions a rejection weakens only the synapses from the active cue relay to the witnessed gate. The learner finishes sensing before its motor competition tick and makes no gate attempts during practice. Evaluation presents familiar cues with unfamiliar distractors. [Motor credit](brain/motor.py)

| Demonstrations | Correct | Chose a gate it watched fail for that cue |
| --- | ---: | ---: |
| None | 130/360 | — |
| Only one wrong gate per cue | 183/360 | 0/360 |
| Both wrong gates per cue | 360/360 | 0/360 |
| Both wrong gates per cue, actions only | 0/360 | 360/360 |

Seeing one failure repeatedly was enough to avoid that gate and left two viable alternatives. Showing both failures identified the remaining gate through elimination. This experiment tests choice among three actions with a fixed cue vocabulary and one accepting gate per cue.

## Rule-shifting foraging

[Foraging](experiments/games/foraging.py) presents a species' stable marks alongside weather and site distractors. The agent can eat or ignore the patch. Eating returns energy or sickness, and ignoring reveals no outcome for that patch. Exactly one of three species is safe at a time. The simulator changes it without an announcement and later draws sites from an unseen set.

The agent eats when it forecasts energy or when its exploration policy samples the patch. Sleep runs every four turns on the agent's clock, including across season boundaries. The runner prints correct and incorrect safe forecasts, quiet forecasts, safe and toxic eats, and a sampling-only baseline scored on the same patches. For a fitness measure with one point per safe eat and a one-point penalty per toxic eat, ignoring all patches scores zero.

The foraging half-life is 1.5 new observations per prototype. The wake veto suppresses eating after a forecast of energy is contradicted by sickness and expires at the next sleep. The risk-sensitive variant also lowers the sickness output threshold from 0.60 to 0.40 and reduces exploratory eating on a warning from 30% to 12%. If safe and toxic predictions both fire, the warning takes precedence. These policies still need to sample a patch to discover that it has become safe.

A follow-up can give the world a sensory clue that predicts rule changes and vary whether the clue is reliable. Measure the time from a reversal to the first correct safe forecast, toxic eats during relearning, and whether a familiar season can be recalled when it returns.

## Lock-and-key dungeon

[The dungeon](experiments/games/dungeon.py) contains a courtyard, hallway, garden, and vault. Red and blue keys look alike except for their color cue. The vault requires an unlocked door and a torch to retrieve its treasure. The game presents hand-built features for the room, inventory, and door, with interchangeable clutter.

Random practice supplies actual transitions, including failed moves. Each action-specific memory learns to predict the next visible state and the event returned by that action. A bounded breadth-first search calls those predictions to plan toward a treasure event. It replans after every move and falls back to a random move if the forecasts supply no path. Search uses the existing observations and forecast states. Frozen trials use unfamiliar scenery and multiple starting states, then change which key fits the lock.

The dungeon inputs include conjunctions of visible attributes, so a cue can distinguish states that differ by one detail. The dungeon uses more closely spaced firing thresholds than the other games because similar observations can produce close amounts of drive in competing prototypes.

The changed-lock probe compares frozen planning with and without a veto. The veto starts empty in each independent trial. Both search and random fallback honour it. This protects the agent from repeating a contradicted move in the same scene. If the transition model has no successful alternate route, the veto leaves the planner with exploration.

A follow-up can change room connections and teach state changes separately from incidental details such as the key a player is holding when they move. Test whether a new map can be learned without erasing the old one.

## Cooperative door

[Signaling](experiments/games/signaling.py) presents a light and clutter. A scripted partner hears one of three chirps and presses a lever. The agent observes only whether food drops. Each seed assigns chirps to levers, with one ineffective chirp. The agent scores predicted food above an unknown consequence and predicted failure below it. It occasionally tries a random chirp while learning.

The runner freezes learning before training, after initial play, immediately after the partner swaps lever assignments, and after the agent plays again. These trials measure learning and reversing an arbitrary convention through feedback from a fixed partner. A follow-up can alternate between partners with conflicting conventions and give the agent a partner identity cue.

## Shell game

[The shell game](experiments/games/shells.py) generates fresh marks and an independent prize position each round. During the peek, the brain sees the six marks on the winning cup together with a `prize_here` feature. It consolidates that single episode. Later, the agent probes each cup with the visible subset of its marks and chooses the cup if exactly one restores `prize_here`. If more than one cup does so, the agent records ambiguity and guesses. The runner counts choices based on completion and total wins separately, with seeded guessing as the control.

The tests vary how many marks are visible and whether the cups share four of their six marks. In the shared-mark test, a losing cup can elicit the prize feature when only common marks are visible. A follow-up can vary the delay and introduce several rounds of interference to test whether the brain retains the current peek.

The calibration experiment crosses the original prize-only memory with a version that stores the markings of all three cups at the peek, and compares default and finer firing thresholds on the same rounds. With only the prize cup stored, shared marks have frequency one in memory. When all cups are stored, a mark common to all three prototypes contributes about 0.356 to each and supplies no preference between them. Two distinctive marks contribute 1.90. Under the default thresholds, that drive activates only one excitatory relay. Its 0.60 pulse falls below the prototype neuron's 1.0 firing threshold. The calibrated tiers allow weaker distinctive evidence to win while common marks help drive all candidates equally.

## Initial results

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

[PlanningBrain](experiments/scaffolding/planning.py) is an external experimental controller for prediction, planning, exploration, and feedback. The dungeon exposes the current sensory features and the result of the selected move. It supplies no lock label, correct key, or route to the controller. On feedback, the controller records the observed event and successor state for that action. During wake, the most recent observation overrides the consolidated forecast for the same state and action. This memory survives scene resets and expires at sleep. The transition table and search run in Python, and the consolidated readout uses spikes.

The adaptive map adds a third key and consumes keys on successful unlocks. Either alternative can therefore lead to the same post-unlock state the brain learned in practice. Evaluation starts with a torch to keep that feature fixed across reversals. After 384 practice episodes with the red lock, each controller is evaluated on red → blue → red and red → amber → red under a 32-move limit per trial. The simulator changes the lock without a cue or a sleep call. The controls compare frozen planning, a wake veto, and a wake transition memory with random fallback. The repair policy searches for a reachable state where it can retest a failed action. It ranks states with a previously successful outcome first and otherwise favours nearby sensory matches. Repair targets come from the failed prediction, so the controller needs no rule about changing keys.

The sign experiment uses one controller to learn during navigation. It starts with signs for red and blue and later encounters a new amber sign. [CueGuide](experiments/scaffolding/cue_guidance.py) associates visible marks with the action and state that actually opened the door. A sleep cycle consolidates the signs, and the subsequent probes check both older signs and the new one. If the visible marks evoke no unique learned target, the controller can spend one move to inspect the sign. A second probe includes distinctive marks in the initial view to check whether the controller can skip inspection.

On seeds `239 241 251 257`, the repair policy opened both replacement locks before sleep (8/8). The frozen, veto, and wake-memory-only controls each won 0/8 on the changed lock. The repair policy also won 8/8 when the original lock returned. The first change took 2.5 unlock attempts on average and the return took 2.0. Both averaged 11 total moves.

The same brain opened the lock on the first attempt in all 24 learned-sign trials, including the earlier red and blue signs after learning amber. It inspected in all 12 trials that started with shared marks and skipped inspection in all 12 trials that showed distinctive marks.

## Two identical doors with different rules

```sh
python3 -m experiments.games context-doors --seeds 17 --trace
python3 -m experiments.games context-doors --seeds 401 409 419 421 431 433 439 443
```

In [Context Doors](experiments/games/context_doors.py), a sign with five arbitrary marks appears once at the start of a visit. After two to five blank corridor frames, the brain faces the same visible lock features at either door. Independent clutter accompanies the lock. There are three keys. The game permutes their roles per seed and sends only the sign features, the visible lock, and the result of trying a key. One door changes to a previously unused key after practice while visits to both doors remain interleaved.

[PlanningBrain](experiments/scaffolding/planning.py) keeps the most recent sign for the current visit and uses it in both wake transition lookup and spiking recall. It clears the sign between visits while keeping learned outcomes. This is an external Python latch holding exact sign features. The corridor presents blank frames, so the experiment measures retention with no intervening task. The test uses five firing tiers up to 3.0 so the shared lock features can drive both prototypes without saturating the competition before the remembered sign arrives.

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

## Learn which sensory marks matter

```sh
python3 -m experiments.games distractors --seeds 17 --trace
python3 -m experiments.games distractors --seeds 457 461 463 467 479 487 491 499
```

The [distractor experiments](experiments/games/distractors.py) extend the identical-door and scripted-partner tasks. Each early sign contains stable marks, a misleading group that usually agrees with the true setting, and random marks. More random marks arrive after the sign leaves view. One of those late marks is unique to the visit. All groups use the same sensory token format. During practice the misleading group agrees with the true setting on 80% of door visits and 90% of partner visits. A separate control sees agreement on every practice visit.

[ContextAttention](experiments/scaffolding/context_attention.py) compares the success rate for the same action when a mark is present or absent. It measures how much that distinction reduces squared prediction error, pooling across actions. During the first sleep, it keeps features that reach 80% of the strongest gain, requiring at least 12 observations on both sides of each split used in the score. It then consolidates the original outcomes using the selected features. The mask stays fixed for the rest of the run. The selection and wake memory are external Python code, and the filtered cues drive the spiking recall.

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

## Learn when and where to inspect

```sh
python3 -m experiments.games inspection --seeds 17 --trace
python3 -m experiments.games inspection --seeds 503 509 521 523 541 547 557 563
```

In the [inspection game](experiments/games/inspection.py), a plaque displays an engraved sign and a decal. Those marks always agree during practice with the locks. After that first sleep, some decals contradict the engraving. The brain can choose a key immediately or spend one move looking from the left, right, or rim. One view shows the engraving, one shows the decal, and the other shows both again. The helpful view depends on the plaque mount. The simulator supplies the visible mount, the offered actions and costs, each resulting view, and the final lock event.

[InspectionPolicy](experiments/scaffolding/inspection.py) learns from the terminal result. External Python code groups outcomes by the visible mount, whether spiking recall found a plan, and which inspection was chosen, including the option to go straight to the lock. It estimates the chance of opening from observed successes and chooses the option with the highest estimated success minus its cost. During practice, 30% of choices sample an option randomly. The key associations remain frozen after their initial consolidation. Spiking recall interprets the new view, while the external policy makes the inspection decision.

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

## Transfer inspection to unfamiliar layouts

```sh
python3 -m experiments.games inspection-transfer --seeds 17 --trace
python3 -m experiments.games inspection-transfer --seeds 601 607 613 617 619 631 641 643 647 653 659 661
```

[The transfer experiment](experiments/games/inspection_transfer.py) generates 30 combinations of plaque seat, bevel, and recess depth. These measurements determine the aperture position. The camera closest to that position shows the engraving. The farthest shows the decal, and the third shows both. Paint and trim vary independently across all geometries. Each seed reserves 10 entire geometry combinations, with all their paint and trim variants, for evaluation. The brain sees the sensory features and outcomes of its actions. The camera rule remains inside the simulator.

All controllers use the same consolidated key associations. The three learned controllers take randomly chosen inspection actions during practice with the 20 training geometries. At sleep, [InspectionTransfer](experiments/scaffolding/inspection_transfer.py) builds a prior over inspection outcomes using experience from similar sensory profiles. One version uses all visible features for similarity. The other uses [ContextAttention](experiments/scaffolding/context_attention.py) to select features that predict whether a given inspection helps. The prior has the weight of two observations. New feedback updates the exact mount's estimate during wake and can outweigh the prior. The prior remains fixed during held-out visits, so adaptation on one held-out mount cannot change the prior for another.

The first probe freezes feedback on the held-out mounts. The same controllers then receive feedback with a budget of four visits per mount and again at twelve total visits per mount. Evaluation freezes feedback at each checkpoint. A successful opening earns one point and an inspection costs 0.20. Each visit permits at most one inspection and one unlock attempt.

| Inspection policy | Before feedback | After 4 visits per mount | After 12 visits per mount |
| --- | ---: | ---: | ---: |
| Share using learned features | 751/960 · 0.612 | 840/960 · 0.695 | 912/960 · 0.760 |
| Share using all features | 757/960 · 0.601 | 867/960 · 0.716 | 927/960 · 0.772 |
| Exact mount only | 313/960 · 0.326 | 585/960 · 0.499 | 798/960 · 0.674 |
| Random inspection | 431/960 · 0.249 | 427/960 · 0.245 | 418/960 · 0.235 |

The table shows first-try openings and net points per visit across the twelve seeds. Before feedback, the learned filter used 816 inspections and the all-feature version used 900. That saved enough inspection cost to give the learned filter a higher net score despite six fewer openings. After local practice the all-feature version had the higher score. When recall was quiet, the feature selector kept seat observations across all seeds and bevel observations on three seeds. It discarded depth, paint, and trim. Depth affects the helpful angle through its interaction with bevel, so a marginal relevance filter can discard a useful feature. When the held-out cues agreed, all controllers opened 960/960 locks with zero inspections.

## Relational and delayed comparison games

```sh
python3 -m experiments.relational_games --seeds 17 19 23 --episodes 512 --hidden 32
python3 -m experiments.relational_games --game matching two-trait --seeds 17 19 23 --comparison-cues
python3 -m experiments.relational_games --game delayed --seeds 17 19 23 --delay 2
```

[These experiments](experiments/relational_games.py) use raw observations and scalar feedback; the hidden rules are used only to sample, reward, and score. Each game and seed starts with a fresh circuit, so transfer or retention across games is not tested. Evaluation freezes weights and includes untrained and random-action controls. The optional `--comparison-cues` supplies externally computed same/different signals to paired games as a control, not as evidence of neural comparison.

- **Matching:** choose whether a hidden trait is the same across two travelers. Practice and evaluation contain equal numbers of matches and mismatches.
- **Two-trait:** choose whether both hidden traits match. Each pool is balanced between both matching and at least one differing.
- **Reversal:** train matching, reverse the action outcomes, and restore the original rule. Before and after each phase, score the active rule on the same held-out parties; also probe the original rule. This is an unannounced reversal, not a test of retaining two independently cued rules.
- **Delayed:** show one of 12 symbols, wait for blank ticks, and show another through the same sensory cells. The environment scores same or different. Matched and mismatched trials are sampled equally during training. Evaluation holds out four identical and four unordered distinct symbol pairs; both presentation orders are absent from practice. Every symbol appears in practice.

The paired games sample balanced hidden relation rows using the Rule Crossing simulator. Practice and held-out **full traveler pairs** are disjoint, including reversed order, but individual trait values and their combinations may overlap. Swapped probes reverse held-out travelers. They do not establish transfer to new trait values or new hidden rules.

The delayed game uses a separate, fixed feed-forward spiking circuit and the existing motor reward rule. It resets between trials, not between the two observations, but has no recurrent connections. It is not the same controller used for the paired games. Its first-value sensitivity reports the number of second symbols for which changing the first symbol changes the frozen action, with exploration RNG controlled. This is an output probe, not proof of an internal memory representation. A missing motor spike counts as incorrect. Practice scores are split by class because the number of distinct practice pairs differs between classes.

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

```sh
python3 -m experiments.recurrent_memory --seeds 101 103 107 109 113 127 --episodes 2048 --delay 2
python3 -m experiments.recurrent_memory --seeds 101 103 107 109 113 127 --episodes 2048 --delay 5
```

The [recurrent experiment](experiments/recurrent_memory.py) tests whether activity from the first input can persist and support delayed matching. It uses the same delayed-game split, raw sensory cells, reward schedule, hidden and motor populations, initial sensory-to-hidden and motor weights, and trial budget for both conditions. The recurrent condition adds sparse, randomly chosen, fixed signed connections between hidden neurons. The wiring does not depend on symbol identity or the matching rule. Only motor links learn from reward; the recurrent connections do not learn. The post-training ablation temporarily zeros those links and repeats the frozen held-out probe.

For each first symbol, the activity probe records hidden spikes immediately before the second observation. The table counts symbols producing at least one hidden spike; distinct spike patterns are also reported by the command. This does not measure subthreshold potentials, nor does it prove the retained activity is used to compare inputs. Each seed has only eight held-out pairs, so these results remain exploratory.

| Blank ticks | Condition | Untrained | Random | Trained held-out | Reversed order | After recurrence ablation | First symbols with pre-second hidden spikes |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | No recurrence | 21/48 | 25/48 | 21/48 | 22/48 | not applicable | 0/72 |
| 2 | Recurrent | 21/48 | 25/48 | 23/48 | 20/48 | 23/48 | 72/72 |
| 5 | No recurrence | 21/48 | 25/48 | 18/48 | 19/48 | not applicable | 0/72 |
| 5 | Recurrent | 21/48 | 25/48 | 22/48 | 23/48 | 22/48 | 21/72 |

At two ticks, each recurrent circuit produced 12 distinct pre-second spike patterns for the 12 first symbols; the non-recurrent circuits produced one empty pattern. Activity decayed more often by five ticks. Neither condition reliably learned delayed comparison, and removing recurrence after training did not reduce the aggregate held-out score. These results support transient input-dependent activity, not successful neural comparison or a causal improvement in performance. The simultaneous-traveler games and cross-task retention were not tested by this experiment.

### Reward-modulated recurrent plasticity

```sh
python3 -m experiments.reward_recurrence --seeds 281 283 293 307 311 313 --episodes 2048 --delay 2
python3 -m experiments.reward_recurrence --seeds 281 283 293 307 311 313 --episodes 2048 --delay 5
```

The [reward-trace lattice](brain/reward_plasticity.py) tracks recent presynaptic spikes and postsynaptic spikes on existing recurrent links. Each trace decays by 0.8 per tick and is capped at one. Positive reward increases an eligible link's magnitude; negative reward decreases it, at rate 0.01, with fixed polarity and magnitude bounded by one. This is a general local co-activity rule; it does not calculate whether symbols match. Updates are applied in batches of 16 trials, including the final partial batch.

The [experiment](experiments/reward_recurrence.py) compares identical initial circuits and input schedules with fixed recurrent weights, actual reward-gated recurrent weights, and rewards shuffled across each batch before updating recurrent weights. Motor links receive actual reward online in all conditions. Each condition generates its own rewards from its own actions, so the shuffled control preserves its batch's reward counts but is not a replay of another condition's feedback. The game supplies only raw symbols and outcomes.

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

```sh
python3 -m experiments.context_adaptation --seeds 331 337 347 349 353 359 --episodes 2048 --delay 2
python3 -m experiments.context_adaptation --seeds 331 337 347 349 353 359 --episodes 2048 --delay 5
```

In the opt-in [node mechanism](brain/lattice.py), each spike adds 0.5 to that node's adaptation state. At every tick, including refractory ticks, the state decays by a factor of 0.8; values below 0.000001 are cleared. The state increases the firing threshold, temporarily changing how the node responds to subsequent drive. It depends only on the node's own spikes, not symbol identities, match labels, or game rules. Adaptation is disabled by default; activity reset clears it except for explicitly preserved nodes.

The [experiment](experiments/context_adaptation.py) applies adaptation to hidden nodes of the fixed recurrent circuit. Its fixed-threshold control has identical initial wiring and weights, the same raw input and trial schedule, and the same motor-learning budget. Feedback is an external outcome signal; only motor links learn from it. The threshold state is neural activity, not an external comparison. The ablation sets the adaptation rate to zero while running a reset, frozen held-out probe after training, then restores it. It changes inference dynamics, not the previously learned motor weights.

| Blank ticks | Condition | Untrained | Random | Held-out | Reversed order | Adaptation ablated |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | Fixed threshold | 23/48 | 25/48 | 25/48 | 25/48 | not applicable |
| 2 | Adaptive threshold | 23/48 | 25/48 | 18/48 | 20/48 | 20/48 |
| 5 | Fixed threshold | 23/48 | 25/48 | 21/48 | 21/48 | not applicable |
| 5 | Adaptive threshold | 23/48 | 25/48 | 18/48 | 18/48 | 20/48 |

At both delays, the adaptive circuits retained nonzero hidden-node adaptation for all 72 first-symbol presentations, with 12 distinct adaptation patterns per seed. This is a measurement of local state, not evidence that the network learned a comparison. The post-second hidden spikes varied with the first symbol for all 72 second-symbol probes in both conditions even before training. At two ticks, the trained action changed with the first symbol for 67/72 second-symbol probes with adaptation versus 22/72 with fixed thresholds. Despite this increased sensitivity, adaptive held-out matching was worse, and disabling adaptation after training did not lower aggregate performance. Adaptive practice scores at two ticks were 45/48 same-symbol and 166/372 different-symbol pairs.

These are exploratory results from six seeds and eight held-out unordered pairs per seed, using one adaptation setting. They do not establish that activity-dependent context generally cannot help. This experiment did not test transfer, retention across games, or relational XOR (now Level 6) with simultaneous travelers.

### Reward-modulated sensory connections

```sh
python3 -m experiments.sensory_plasticity --seeds 367 373 379 383 389 397 --episodes 2048 --delay 2
python3 -m experiments.sensory_plasticity --seeds 367 373 379 383 389 397 --episodes 2048 --delay 5
```

The [experiment](experiments/sensory_plasticity.py) tests whether fixed sensory-to-hidden connections limit delayed matching. For each seed it compares fixed sensory weights, reward-modulated weights, and rewards shuffled across each batch, both with and without the activity-dependent threshold mechanism above. Conditions start with identical sensory, recurrent, and motor weights and use the same presentation schedule and 2,048-trial budget. Each condition generates its own rewards through its actions, so feedback can differ between conditions. The shuffled control reassigns its own rewards within each batch; motor connections still receive actual rewards in every condition.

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

The [diagnostic runner](experiments/learning_diagnostics.py) instruments the existing delayed-matching experiment. It does not feed its measurements or comparisons back into the network. Training, exploration, motor learning, and reward-trace updates follow the preceding experiment. Probes reset activity between trials, freeze learning, and preserve the training random generator. The runner emits JSON lines at zero, 512, and 2,048 training trials.

```sh
python3 -m experiments.learning_diagnostics --seeds 401 409 419 421 431 433 --delay 2
python3 -m experiments.learning_diagnostics --seeds 401 409 419 421 431 433 --delay 5
python3 -m experiments.learning_diagnostics --seeds 443 449 457 461 463 467 --delay 2
python3 -m experiments.learning_diagnostics --seeds 443 449 457 461 463 467 --delay 2 --pulse-boost 64
```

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

The [experiment](experiments/three_mechanisms.py) tests three opt-in mechanisms, separately and together. All are disabled by default in the underlying APIs:

- [Reward eligibility](brain/reward_plasticity.py) can normalize the tracked incoming traces **per postsynaptic neuron** by dividing each by the larger of one and their sum. This caps total eligible credit per target without checking input identities or outcomes. The same rule applies to positive and negative rewards.
- [Motor exploration](brain/motor.py) can select a randomly ordered motor that is not refractory and add current to the existing random exploration pulse. This experiment uses an additional current of 64. The network still integrates the drive and runs motor competition; no action is selected from a game rule. If all motors are refractory, no pulse is issued. Different circuits may need different current and a selected motor is not guaranteed to fire.
- Motor feedback can include eligible inhibitory links. Positive reward reduces inhibition of the selected motor; negative reward increases it, without reversing link polarity. The experiment randomly gives one quarter of hidden sources inhibitory links to both motors. This assignment is independent of symbol identities and outcomes. Recurrent links retain their prior random signs, so this is not a Dale's-law biological model.

The preliminary six-seed run exposed that stronger pulses could still target refractory motors; the available-motor option was added before testing fresh seeds. The fixed-threshold experiment compares all eight combinations, plus fixed sensory weights and shuffled-reward controls. Conditions share initial sensory and recurrent weights, input schedules, and training budgets; inhibitory conditions deliberately change motor-link signs. Each condition generates its own rewards. Only the environment determines success. Frozen evaluation uses eight held-out unordered pairs per seed, reversed-order probes, and inhibitory-link ablation; the same symbols also appear in practice.

```sh
python3 -m experiments.three_mechanisms --seeds 523 541 547 557 563 569 --delay 2
python3 -m experiments.three_mechanisms --seeds 523 541 547 557 563 569 --delay 5
python3 -m experiments.three_mechanisms --seeds 577 587 593 599 601 607 --adaptation --delay 2 --conditions 'balance=0,explore=0,inhibit=0' 'balance=1,explore=0,inhibit=0' 'balance=0,explore=1,inhibit=0' 'balance=0,explore=0,inhibit=1' 'balance=1,explore=1,inhibit=1' fixed-sensory shuffled-combined
python3 -m experiments.three_mechanisms --seeds 577 587 593 599 601 607 --adaptation --delay 5 --conditions 'balance=0,explore=0,inhibit=0' 'balance=1,explore=0,inhibit=0' 'balance=0,explore=1,inhibit=0' 'balance=0,explore=0,inhibit=1' 'balance=1,explore=1,inhibit=1' fixed-sensory shuffled-combined
```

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

```sh
python3 -m experiments.post_outcome --seeds 601 607 613 617 --checkpoints 0 512 2048
```

The [experiment](experiments/post_outcome.py) tests a limited prerequisite for reflection: continued neural activity after an outcome. It uses the two-tick delayed-matching task with fixed recurrent connections, normalized sensory eligibility, and stronger exploration. The environment samples raw symbol pairs, evaluates the action and returns its scalar outcome. No comparisons, inferred hypotheses, correct actions, or replay are supplied to the circuit.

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

```sh
python3 -m experiments.temporal_memory --seeds 631 641 643 647 --episodes 2048 --delays 2 10
python3 -m experiments.temporal_memory --seeds 631 641 643 647 --episodes 0 --delays 2 5 10 20 40 --conditions control short
```

The runner crosses facilitation on/off with stability on/off using the same initial wiring, training schedule, and budget for each condition. Each circuit gets 2,048 trials of the original delayed-matching task, 2,048 of a reversed outcome rule, and 2,048 after the original rule returns. Conditions generate their own outcomes from their own actions. Frozen checkpoints score disjoint held-out pairs, their swapped order, and practice pairs; all symbols also appear in practice. A missing motor spike is incorrect under either rule. These are exploratory repeated probes, not a separate untouched final set.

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

The game shows a synthetic sign for one tick, waits, and gives the same go cue for either response. The sign's learned associations drive its word neuron and a fixed synapse to a three-cell ring. A spike circulates in the ring, and every phase can drive a readout neuron when the go sensor also fires. Two motor synapses start with equal weights at each readout and learn a randomly assigned response from scalar feedback. The runner presents pixels and go cues, resets activity at trial boundaries, scores motor outcomes, and observes spikes for diagnostics. It never reissues a recognized word as sensory input. [Circuit wiring](brain/recurrent_readout.py) · [Game protocol](experiments/games/delayed_report.py)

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
