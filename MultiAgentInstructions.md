# Spikebrain — Multi-Agent Playground and Emergent Communication Experiment

## 1. Objective

Create a new multi-agent emergent communication experiment in `experiments/games/playground.py` and integrate it into `experiments/games/__main__.py`.

The experiment must run using:

```sh
python3 -m experiments.games playground --seeds 17 29 --trace
```

Include it in the existing `all` command.

The purpose is to investigate whether two independent spiking learners can develop shared communication conventions, cooperate, adapt to changing circumstances and learn from each other's behaviour without being given a predefined language or cooperation strategy.

**We are building the learners, not the solution. Failure to develop communication is a valid experimental result.**

Read and respect the existing `AGENTS.md` before implementation.

## 2. Core architectural requirements

Create two independent agents, Agent A and Agent B, using the existing Spikebrain architecture and appropriate existing components:

- `ActionMemory`
- `PlanningBrain`
- `ContextAttention`
- `SleepMemory`
- Observational learning mechanisms
- Wake veto and surprise replay mechanisms
- Existing neural sleep and consolidation mechanisms where compatible

Inspect the existing implementations before selecting which components to reuse.

Each agent must have its own:

- Neural lattice and synaptic weights.
- Long-term memory.
- Working memory.
- Learning history.
- Exploration state.
- Random number generator.
- Sleep schedule.
- Learned associations and communication conventions.

Agents must not share weights, memories, learned policies or internal representations.

Existing external experimental scaffolding may be reused where necessary, but explicitly document its involvement. Do not present externally implemented planning, feature selection or memory processing as emergent neural behaviour.

Do not introduce new task-specific cognitive scaffolding to guarantee success.

## 3. Shared persistent environment

Create a persistent playground containing four stations:

- Station 0: Lobby.
- Station A: Foraging Grove.
- Station B: Key Vault.
- Station C: Inspection Bench.

Both agents begin in the lobby.

The environment persists across activities, and neither agent's learned state should be reset when switching stations.

Each activity lasts one cooperative round before returning both agents to the lobby.

The simulator may know the rules, evaluate actions and deliver consequences. The agents must not receive the simulator's hidden rules or correct answers.

## 4. Communication channel

Provide a small, initially meaningless signaling channel.

Available signaling actions:

```python
("emit:0", "emit:1", "emit:2", "emit:3", "silent")
```

A signal emitted by one agent becomes a sensory input for the other agent on the next relevant sub-step:

```python
"heard:0"
"heard:1"
"heard:2"
"heard:3"
```

Silence produces no signal input.

The same four tokens must be reused across every station.

Do not assign meanings to tokens, reserve tokens for specific stations, or supply a translation table.

Agents must learn whether a signal is useful through experience.

A token may acquire different meanings in different contexts. The experiment should investigate whether this context-dependent polysemy emerges naturally.

Agents must not directly inspect their partner's private observations, intended actions, memories or neural state.

## 5. Station 0 — Lobby negotiation

Both agents observe:

```python
"station:lobby"
"grove:ready" or "grove:depleted"
"vault:ready" or "vault:depleted"
"bench:ready" or "bench:depleted"
```

They may also observe the partner's signal from the preceding lobby turn.

Each lobby turn consists of two sub-steps.

### Signal sub-step

Both agents independently choose a signaling action.

Neither agent can observe the other's current signal before selecting its own.

### Commit sub-step

Both agents observe the station statuses and their partner's newly emitted signal.

Each independently chooses:

```python
("enter:grove", "enter:vault", "enter:bench")
```

### Outcomes

If both agents select the same ready station:

- Both receive `entered:<station>`.
- Both transition into the selected station.
- The entry is recorded as successful coordination.

If they select different stations:

- Both receive `alone_failed`.
- Both remain in the lobby.

If they select the same depleted station:

- Both receive `station_depleted`.
- Both remain in the lobby.

Do not designate a leader, follower or negotiation strategy.

Investigate whether leadership, following or reciprocal negotiation emerges through learning.

### Station depletion

Each station becomes depleted after six successful cooperative rounds.

A depleted station remains unavailable for twelve lobby turns, after which it becomes ready again and its successful-round counter resets.

Only ready stations provide rewards.

Depletion counters are environmental state, not agent memory.

This mechanism creates a reason to switch activities without explicitly instructing the agents to do so.

## 6. Station A — Asymmetric Foraging Grove

### Scout: Agent A

Agent A observes:

```python
"station:grove"
"species:spotted"
"species:striped"
"species:starry"
```

Only the currently presented species is visible, alongside independently generated sensory clutter.

Agent A chooses a signaling action.

### Harvester: Agent B

Agent B observes:

```python
"station:grove"
"heard:<token>"
```

It also receives sensory clutter but cannot see the species marks.

Agent B chooses:

```python
("eat", "ignore")
```

### Outcomes

- Safe species and `eat`: `food_shared`, reward +1.
- Toxic species and `eat`: `sick`, reward -1.
- `ignore`: `ignored`, reward 0.

Both agents experience the shared consequence.

Exactly one species is safe at a time. Randomise the initial safe species per seed.

Halfway through the training run, change the safe species without announcing the change.

Measure whether the agents adapt their existing communication convention or establish a new one.

Report safe eating, toxic eating and missed safe opportunities separately. An agent that always ignores food must not be considered successful.

## 7. Station B — Role-Reversed Key Vault

Reverse the communication direction.

### Reader: Agent B

Agent B observes:

```python
"station:vault"
"rune:alpha"
"rune:beta"
"rune:gamma"
```

Only the current rune is visible, alongside sensory clutter.

Agent B chooses a signaling action.

### Locksmith: Agent A

Agent A observes:

```python
"station:vault"
"heard:<token>"
```

It cannot see the rune.

Agent A chooses:

```python
("use:red", "use:blue", "use:amber")
```

### Outcomes

- Matching key: `door_open`, reward +1.
- Incorrect key: `door_locked`, reward -1.

Randomise the rune-to-key mapping independently per seed.

Both agents receive the outcome.

The mapping must remain private to the simulator.

This station tests whether communication can emerge in both directions rather than one agent becoming a permanent teacher or controller.

## 8. Station C — Relational Inspection Bench

### Inspector: Agent A

In the initial experimental condition, Agent A observes:

```python
"station:bench"
"pair:same" or "pair:diff"
```

It also observes random trait clutter.

Agent A chooses a signaling action.

### Sorter: Agent B

Agent B observes:

```python
"station:bench"
"heard:<token>"
```

It cannot see the pair state.

Agent B chooses:

```python
("gate:sun", "gate:moon")
```

### Outcomes

- Matching pair and `gate:sun`: `sorted_ok`, reward +1.
- Different pair and `gate:moon`: `sorted_ok`, reward +1.
- Incorrect gate: `sorted_wrong`, reward -1.

Both agents receive the outcome.

Balance matching and differing pairs during evaluation.

### Optional raw-trait variant

Provide an optional experimental condition in which Agent A receives the raw traits of two travelers instead of the externally computed comparison cue.

Reuse the existing relational learning experiments where appropriate.

Do not compute or supply a comparison feature in this variant.

The default experiment should use the comparison cue to isolate communication from the existing relational reasoning limitations.

Report these two conditions separately.

## 9. Learning and delayed credit assignment

Both agents must be capable of learning from:

- Their own actions.
- Their partner's observable actions.
- Shared environmental consequences.
- Successful cooperation.
- Failed cooperation.
- Observed failures without successful demonstrations.

A cooperative outcome must be capable of reinforcing or weakening the relevant earlier signaling decisions as well as the final physical action.

Lobby negotiation should receive appropriate credit for successful entry and, where supported by the existing learning mechanisms, the subsequent activity outcome.

Reuse existing general-purpose eligibility and reward mechanisms where possible.

Do not implement task-specific credit rules that identify the correct signal or action.

Exploration should favour:

1. Actions with predicted beneficial consequences.
2. Unknown or quiet predictions.
3. Actions with predicted negative consequences.

Use a documented, decaying exploration schedule during practice.

Maintain a nonzero exploration floor so that agents can potentially discover changes in the environment.

Frozen evaluation must disable learning and exploratory action selection.

Distinguish genuine abstention from seeded tie-breaking.

## 10. Independent and asynchronous sleep

Give each agent an independent sleep schedule.

Initial defaults:

- Agent A: sleep every sixteen completed or attempted environment rounds, offset zero.
- Agent B: sleep every sixteen rounds, offset eight.

Define the round counter explicitly and ensure failed lobby negotiations cannot indefinitely prevent sleep.

Sleep should consolidate only that agent's own experience.

Use the existing neural sleep mechanisms where compatible. If the experiment requires the older Python consolidation mechanism, document that limitation.

Sleep must occupy a configurable, nonzero number of environment turns rather than being an instantaneous operation that pauses the entire simulation.

While one agent sleeps:

- The sleeping agent cannot perform ordinary waking actions.
- The awake agent may continue observing and performing available actions.
- The awake agent may wait, signal, inspect station availability or attempt an entry.
- Cooperative activities cannot be completed without both agents.

Do not hardcode an optimal waiting strategy.

The awake agent should be able to learn the consequences of attempting cooperation while its partner is unavailable.

Record sleep events, overlapping sleep periods, unsuccessful cooperation attempts during sleep and activity undertaken by the awake agent.

An optional condition may use existing internal saturation-triggered sleep mechanisms instead of fixed schedules.

## 11. Activity switching and intrinsic motivation

The initial experiment should use environmental depletion as the reason to switch activities.

Do not hardcode station rotation or force agents to select the least recently visited station.

Track whether agents:

- Persist at a depleted station.
- Switch to another ready station.
- Develop a preferred activity.
- Avoid difficult activities.
- Return to a previously depleted station after recovery.

### Optional intrinsic motivation experiment

After the basic communication experiment is operational, provide an opt-in condition investigating predictability-driven exploration.

Possible general-purpose mechanisms include:

- Prediction error.
- Novelty.
- Diminishing information gain.
- Activity-dependent fatigue.

These must be derived from the agent's own experience rather than hidden simulator information.

Do not introduce a station-specific boredom counter that directly instructs an agent to leave.

Distinguish environmental depletion from internally motivated activity switching.

An interesting outcome would be an agent voluntarily leaving a predictable but still rewarding activity to explore another.

Do not require this behaviour for the initial implementation.

## 12. Experimental controls

Run the following conditions with matched seeds, initial architectures and environment schedules wherever applicable.

### A. Normal communication

Both agents can signal, observe, act and learn.

### B. Communication disconnected

Agents can emit signals, but their partners do not receive them.

This tests whether coordination is possible through shared environmental observations alone.

### C. Communication shuffled

Replace or shuffle received tokens independently of their original meaning while preserving communication opportunities and approximate token frequencies.

Include a frozen evaluation ablation after normal training.

This tests whether the learned signals carry useful information.

### D. Observational learning disabled

Agents learn only from their own actions and directly experienced outcomes.

They retain ordinary communication capabilities.

### E. Stable partner

Freeze one previously trained agent's learning while the other continues learning.

This tests whether a new learner can adapt to an established convention.

### F. Mutual adaptation

Both agents remain plastic throughout training.

This tests whether conventions emerge through simultaneous adaptation.

### G. Random policy baseline

Use seeded random signaling and action selection.

Calculate the appropriate lobby baseline from the actual action space and station availability.

The 33.3% matching probability applies when both agents independently choose uniformly among three stations. Successful entry into a ready station has a different probability when stations are depleted.

Report the relevant baseline rather than assuming a constant 33.3% successful-entry rate.

Do not change parameters separately for each control to improve its results.

## 13. Stranger-swap experiment

Train independent pairs of agents on multiple seeds.

For example:

```text
Seed 17: A17 + B17
Seed 29: A29 + B29
```

After training, create stranger pairings:

```text
A17 + B29
A29 + B17
```

Use copies of the trained agents so the original pairs remain available as controls.

### Phase 1: Frozen compatibility

Disable learning and measure whether strangers can cooperate using their existing communication conventions.

Record the immediate change in lobby coordination and station performance.

### Phase 2: Renegotiation

Enable learning and measure whether strangers establish compatible conventions.

Use a fixed, documented recovery budget.

Report the number of rounds required to exceed 85% lobby synchronization and station accuracy over a predefined evaluation window.

Require sufficient samples from every station.

If recovery does not occur within the budget, report `not recovered`.

### Phase 3: Reunion

Reunite the adapted agents with their original partners.

Measure:

- Immediate compatibility.
- Retention of the original convention.
- Time required to recover previous performance.
- Whether adapting to a stranger overwrote the original convention.

### Control for environmental differences

Independent seeds may produce different safe species and rune-to-key mappings.

Do not mistake incompatible environmental knowledge for incompatible communication conventions.

For the primary dialect experiment, train pairs under matched underlying task rules while varying their neural initialization and exploration seeds.

Use different environmental rules as a separate transfer condition.

Do not introduce a dialect translation mechanism.

## 14. Emergent lexicon analysis

At the end of training, perform frozen diagnostic probes of each agent.

For every station, report:

- Dominant emitted token for each relevant private sensory state.
- Dominant response to each received token.
- Frequency of silence.
- Token consistency across different clutter.
- Ambiguous or quiet predictions.
- Differences between independently trained pairs.
- Changes following the foraging reversal.
- Changes following stranger adaptation.

Where possible, inspect consolidated prototypes and neural readouts directly.

Do not feed the diagnostic results back into the learners.

A diagnostic table might resemble:

```text
Station: Vault
Agent B:
    rune:alpha -> emit:2
    rune:beta  -> emit:0
    rune:gamma -> emit:3

Agent A:
    heard:0 -> use:amber
    heard:2 -> use:red
    heard:3 -> use:blue
```

This is an illustrative output format, not a prescribed vocabulary.

A consistent vocabulary is not by itself sufficient evidence of useful communication.

Also measure whether replacing a received token changes the recipient's action while holding other sensory inputs constant.

Compare this intervention against communication-disconnected and shuffled-signal controls.

## 15. Evaluation and telemetry

Default to 1,200 continuous environment rounds per seed, with a configurable training budget.

Use independent development and fresh evaluation seeds.

Report individual seed results as well as aggregate results.

### Lobby metrics

- Coordination rate during the first 200 rounds.
- Coordination rate during the final 200 rounds.
- Successful ready-station entries.
- Mismatched commitments.
- Attempts to enter depleted stations.
- Attempts to cooperate with a sleeping partner.
- Performance relative to the random baseline.
- Signal-dependent changes in commitment.
- Initiator/follower balance where measurable.

Do not assign initiator or follower identities in advance.

If leadership cannot be meaningfully inferred, report that rather than inventing a classification.

### Station metrics

For each station, report:

- Number of visits.
- Number of successful and failed rounds.
- Early and late performance.
- Frozen performance on held-out observations.
- Performance with communication disconnected.
- Performance with communication shuffled.
- Recovery following relevant environmental changes.

For the grove, additionally report:

- Safe meals.
- Toxic meals.
- Missed safe meals.
- Correct avoidance of toxic species.

### Activity selection metrics

- Station visitation distribution.
- Successful activity switches.
- Depleted-station persistence.
- Time spent in the lobby.
- Rewards per environment turn.
- Total cumulative reward.
- Time spent asleep.
- Time spent awake while the partner sleeps.

Report rewards per environment turn, not just accuracy on completed activities.

Agents must not appear successful simply because they avoid difficult stations or rarely attempt cooperation.

### Stranger-swap metrics

- Frozen compatibility before adaptation.
- Immediate performance loss.
- Recovery time.
- Final performance.
- Original-partner reunion performance.
- Evidence of convention retention or interference.

### Neural metrics

Where available, report:

- Live plastic synapses.
- Pruned synapses.
- Memory growth.
- Sleep and consolidation counts.
- Changes in learned associations.
- Relevant neural activity and readout diagnostics.

Do not interpret neural activity alone as evidence of successful reasoning or communication.

## 16. CLI and reproducibility

Integrate the experiment with the existing game runner and its conventions.

Support the equivalent of:

```sh
python3 -m experiments.games playground --seeds 17 29 --trace
```

Provide documented options for:

- Training budget.
- Communication condition.
- Sleep configuration.
- Stranger-swap evaluation.
- Comparison-cue versus raw-trait bench.
- Optional intrinsic motivation.
- Frozen evaluation.

Keep the default experiment computationally reasonable.

The `--trace` output should show representative interactions, including:

```text
Agent A observation
Agent B observation
Agent A signal
Agent B signal
Received signals
Selected actions
Environmental consequence
Learning feedback
Sleep events
```

Do not expose private observations to the other agent merely because they appear in diagnostic output.

Ensure seeded runs are reproducible.

Use separate random generators for the environment and each learner where practical.

## 17. Testing

Add appropriate unit and integration tests under `tests/`.

Verify:

- Deterministic seeding.
- Independent agent memory and neural state.
- Correct signal delivery and timing.
- Correct silence behaviour.
- Correct lobby transitions.
- Station depletion and recovery.
- Correct activity outcomes.
- Correct private observation boundaries.
- Bidirectional signaling support.
- Correct delayed feedback delivery.
- Independent sleep schedules.
- Continued environment activity during a partner's sleep.
- Frozen evaluation without weight changes.
- Communication ablation behaviour.
- Stranger-swap isolation from original trained pairs.
- No regressions to the existing 68 tests.

**Do not make successful emergent communication a mandatory unit-test assertion.**

Lobby coordination above chance, useful communication, bidirectional learned conventions and stranger recovery are experimental hypotheses.

Report their measured outcomes rather than forcing them to pass.

## 18. Experimental integrity

The following are prohibited:

- Hardcoded signal meanings.
- Hardcoded station preferences.
- Hardcoded leader/follower roles.
- Hardcoded negotiation strategies.
- Hardcoded dialect translation.
- Shared agent memories or weights.
- Access to the partner's private sensory inputs.
- Access to the simulator's hidden task rules.
- Externally computed correct actions.
- Task-specific truth tables or rule inference.
- Supplying comparison results in the raw-trait condition.
- Silently increasing training budgets until the desired result appears.
- Selecting only successful seeds for reporting.
- Replacing a failed neural mechanism with an external algorithm that solves the task.

Existing external experimental scaffolding may remain where explicitly documented.

Clearly distinguish:

1. Environment behaviour.
2. External experimental scaffolding.
3. Neural learning.
4. Emergent agent behaviour.

If the existing architecture cannot support a required capability, identify the limitation and report it.

A general-purpose architectural improvement may be proposed, but do not implement a task-specific workaround to manufacture successful results.

## 19. Implementation progression

Proceed incrementally:

1. Implement the shared environment and deterministic tests.
2. Establish random-policy baselines.
3. Test communication in individual stations.
4. Introduce lobby negotiation and persistent activity switching.
5. Introduce independent asynchronous sleep.
6. Run communication and observational learning controls.
7. Evaluate independently developed conventions.
8. Run stranger-swap and reunion experiments.
9. Investigate optional intrinsic motivation and raw-trait relational communication.

At each stage, preserve the results of unsuccessful experiments.

Do not skip directly to the complete playground if an earlier stage exposes a fundamental architectural limitation.

## 20. Final report

Update the existing experiment documentation, including `GAMES.md` where appropriate.

Report:

- Files created or modified.
- Architectural mechanisms reused or introduced.
- Experimental conditions and exact commands.
- Training and evaluation seeds.
- Results across all conditions.
- Failed experiments.
- Relevant ablations.
- External scaffolding still required.
- Computational cost.
- Test results.
- Limitations and recommended next experiments.

The central research question is:

**Can two independent spiking brains discover that communication is useful, develop their own shared conventions, and adapt those conventions through experience?**

We are not attempting to build a scripted multi-agent system that appears to communicate.

We are creating an environment in which communication may emerge.

If it does not emerge, investigate why.

A negative result is a successful experiment.