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
