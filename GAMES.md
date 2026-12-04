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

The simulator presents sensory features, executes the agent's move, and returns its observed consequence. The agent can submit that experience to [SleepMemory](brain/sleep.py). On sleep, the brain consolidates the cue and consequence into a prototype. During play, firing and inhibition determine whether the prototype emits a remembered feature or a predicted outcome. A quiet prediction can mean that the cue failed to activate a unique prototype, or that the activated prototype lacks enough evidence for any one outcome.

[ActionMemory](brain/action_memory.py) gives each action its own `SleepMemory` in games that compare consequences. Two observations with identical scenery can therefore predict different outcomes for different actions. Python supplies exploration, action scoring, dungeon search, and the sleep schedule. Each game starts with fresh memory, so the experiments exercise reusable brain code on four tasks. A combined run that preserves one brain's knowledge as it switches between tasks is a separate experiment.

[WakeVeto](brain/wake_memory.py) records an executed action whose outcome contradicted its forecast and can suppress that action in the same context. It is a Python working-memory mechanism outside the spiking lattice. The dungeon uses the visible scene as context. Foraging uses the recalled prototype, so rain or a different site can still evoke the same veto.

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

[PlanningBrain](brain/planning.py) owns the prediction, planning, exploration, and feedback loop. The dungeon exposes the current sensory features and the result of the selected move. It supplies no lock label, correct key, or route to the controller. On feedback, the brain records the observed event and successor state for that action. During wake, the most recent observation overrides the consolidated forecast for the same state and action. This memory survives scene resets and expires at sleep. The consolidated transitions are still stored in the spiking action memories. The wake transition table and search currently run in Python in the brain package.

The adaptive map adds a third key and consumes keys on successful unlocks. Either alternative can therefore lead to the same post-unlock state the brain learned in practice. Evaluation starts with a torch to keep that feature fixed across reversals. After 384 practice episodes with the red lock, each controller is evaluated on red → blue → red and red → amber → red under a 32-move limit per trial. The simulator changes the lock without a cue or a sleep call. The controls compare frozen planning, a wake veto, and a wake transition memory with random fallback. The repair policy searches for a reachable state where it can retest a failed action. It ranks states with a previously successful outcome first and otherwise favours nearby sensory matches. Repair targets come from the failed prediction, so the controller needs no rule about changing keys.

The sign experiment uses one brain to learn during navigation. It starts with signs for red and blue and later encounters a new amber sign. [CueGuide](brain/cue_guidance.py) associates visible marks with the action and state that actually opened the door. A sleep cycle consolidates the signs, and the subsequent probes check both older signs and the new one. If the visible marks evoke no unique learned target, the brain can spend one move to inspect the sign. A second probe includes distinctive marks in the initial view to check whether the brain can skip inspection.

On seeds `239 241 251 257`, the repair policy opened both replacement locks before sleep (8/8). The frozen, veto, and wake-memory-only controls each won 0/8 on the changed lock. The repair policy also won 8/8 when the original lock returned. The first change took 2.5 unlock attempts on average and the return took 2.0. Both averaged 11 total moves.

The same brain opened the lock on the first attempt in all 24 learned-sign trials, including the earlier red and blue signs after learning amber. It inspected in all 12 trials that started with shared marks and skipped inspection in all 12 trials that showed distinctive marks.
