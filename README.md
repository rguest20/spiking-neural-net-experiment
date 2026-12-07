# A trainable pulse lattice

For a plain-language overview of the broader research project, its cooperative
spiking agents, demonstrated abilities and limitations, see
[Spikebrain research overview](RESEARCH_OVERVIEW.md).

This Python 3.10+ experiment reads a text file, routes pulses through a 3D lattice, and writes a response file. It has no third-party dependencies.

The reusable spiking model lives in `brain/`. The non-spiking routing model lives in `experiments/routing/`. Experimental non-neural orchestration, learned tables, and statistical controls live in `experiments/scaffolding/` or their respective experiments; they are not evidence of neural reasoning.

## Shared-brain experiment

`SpikingBrain` shares sensory receptors and relays across action groups on one
spiking lattice. Rule Crossing reuses one brain across its selected levels and
rules; relational games reuse one across selected games; the playground uses one
brain **per agent**. These are separate runs unless explicitly combined in the
lifetime experiment. Historical controllers remain available as controls:

```sh
python3 -m experiments.unified_brain --seeds 17 29 47 --trials 1000
python3 -m experiments.unified_brain --seeds 17 29 47 --trials 1000 --order vault-first
python3 -m experiments.unified_brain --seeds 17 29 47 --trials 1000 --plasticity aversive-competitive --trace
python3 -m experiments.unified_temporal --seeds 17 29 47 --trials 2000
python3 -m experiments.unified_lifetime --seeds 17 29 47 --relational-trials 1000
python3 -m experiments.unified_lifetime --seeds 17 29 47 --relational-trials 1000 --foraging --dungeon-episodes 256
python3 -m experiments.unified_lifetime --seeds 17 29 47 --relational-trials 1000 --relay-copies 2
python3 -m experiments.context_fixed_budget --seeds 17 29 47 --trials 512
python3 -m experiments.context_crosslink --seeds 17 29 47
python3 -m experiments.context_recurrent --seeds 17 29 47 --trials 512
python3 -m experiments.context_autapse --seeds 17 29 47 --trials 1024
python3 -m experiments.context_door_recurrence --seeds 17 29 47 --modes off full
python3 -m experiments.observation_transfer --seeds 17 29 47 59 61 67
python3 -m experiments.fixed_sensory_budget --seeds 17 29 47 --trials 512
python3 -m experiments.fixed_lifetime --seeds 17 29 47 --modes off tags transmission plasticity combined full
python3 -m experiments.fixed_lifetime --seeds 17 29 47 --modes off full --recurrent-context
python3 -m experiments.games playground --seeds 17 29 --rounds 100 --sleep-every 0
python3 -m experiments.games playground --seeds 17 29 --rounds 100 --sleep-every 0 --legacy-brain
python3 -m experiments.games foraging-shared --seeds 17 29 47
python3 -m experiments.games dungeon-shared --seeds 17 29 47
python3 -m experiments.games adaptive-dungeon-shared --seeds 17 29 47
python3 -m experiments.games inspection-shared --seeds 17 29 47
python3 -m experiments.games inspection-transfer-shared --seeds 17 29 47
python3 -m experiments.games signaling-shared --seeds 17 29 47
python3 -m experiments.games context-doors-shared --seeds 17 29 47
python3 -m experiments.games distractors-shared --seeds 17 29 47
python3 -m experiments.games shells-shared --seeds 17 29 47
python3 -m experiments.games.curiosity --seeds 17 29 47 --schedule balanced
python3 -m rule_crossing --learner spiking
python3 -m experiments.relational_games --learner spiking
```

The multi-environment experiment trains the same brain on Rule Crossing and the
playground vault, then probes retention; an isolated-brain control receives the
same task experience. The vault is directly observed in this experiment, not
solved through communication. The encoder, available action groups, and reward
are external experimental infrastructure. Historical task-specific circuits
and their reported results have not been merged into this brain. Many older
standalone tasks still use separate controllers and non-neural scaffolding;
complete unification has not yet been achieved. See
[protocol, results and remaining work](EXPERIMENTS.md#one-brain-across-environments).
Foraging, dungeon, inspection and its transfer test, signaling, delayed doors,
distractors, shell game and curiosity expose injectable shared-brain paths.
Their original prototype/veto,
planner and menu-isolated controllers remain separate controls. The new paths
do not import those controllers' knowledge. The opt-in fixed-sensory
experiment hashes raw features and pairs into a fixed receptor pool; collisions
and limited evidence prevent treating it as the default solution.
Experimental activity tags, local context modulation and learned relay
self-excitation are opt-in. The latter supports a small temporal probe but is
not yet demonstrated to improve general shared-brain learning; see the
[fixed-budget protocol and limitations](EXPERIMENTS.md#experimental-activity-tags-and-local-context).

1. Each input byte activates a node on the first face of a `4 × 16 × 16` lattice. The byte value picks the node and its file offset identifies the pulse.
2. Each routing node starts with a forward link. At each layer, a pulse can move directly forward or visit one adjacent node before moving forward. The pulse usually follows the highest-weight existing link, breaking ties randomly. During training, each routing decision has a 20% chance of trying a random neighbour instead. The originating node creates the link if it hasn't used that neighbour before. The pulse records every coordinate it visits.
3. A node on the final face emits a `0` or `1` according to its column. The effector writes the bits in input-file order.
4. The evaluator compares each emitted bit with its expected bit. A match gives the traversed links a reward of `+1`. A mismatch gives them `−1`. Each update moves the link weight toward the reward, with smaller updates for hops farther from the output. Pulses share the link weights, so learning one route can influence other routes.

## Run the experiment

```sh
printf 'The quick brown fox jumps over the lazy dog.\nTHE QUICK BROWN FOX JUMPS OVER THE LAZY DOG.\n' > train.txt
printf 'Hello, lattice!\nA quick brown fox.\n' > sample.txt

python3 -m experiments.lattice_brain run sample.txt --output baseline.txt
python3 -m experiments.lattice_brain train train.txt --model model.json --output train-output.txt
python3 -m experiments.lattice_brain run sample.txt --model model.json --output response.txt --trace trace.jsonl
```

With a fresh checkpoint and the default seed, sample accuracy goes from **29/35 (82.9%)** before training to **35/35 (100%)** afterward. The sample has a different byte sequence from the training text, and some bytes appear in both.

`response.txt` holds one bit per input byte, followed by a newline. `trace.jsonl` holds one evaluated pulse per line, including its zero-based byte offset, start-to-finish path, emitted bit, expected bit, and reward. A checkpoint saves the links that exist and their weights. `train` resumes from the checkpoint if it already exists.

The default target is `1` for an ASCII vowel and `0` for any other byte. Spaces, line endings, and each byte of a multibyte UTF-8 character get their own pulse. Pass `--targets labels.txt` to either command to score a different binary task. The label file needs one bit per input byte and may include whitespace between bits.

## Store and recall a bit

The `memory` command sends control pulses through the node at `(1, 8, 8)`. That node holds a bit between pulses. `WRITE` stores or overwrites the value, `READ` carries the stored value to an output node, and `CLEAR` empties the node. `PULSE` sends ordinary UTF-8 byte pulses through the same lattice. Those pulses can pass through the memory node without modifying it.

```sh
printf 'READ\nWRITE 1\nPULSE unrelated text\nREAD\nWRITE 0\nPULSE unrelated text\nREAD\nCLEAR\nREAD\n' > memory.txt
python3 -m experiments.lattice_brain memory memory.txt --output recall.txt --trace memory-trace.jsonl
cat recall.txt
```

The four reads print `EMPTY`, `1`, `0`, and `EMPTY`, one per line. The trace records each operation's path and each read's result. You can supply `--model model.json` to use links formed during classification training. The fixed memory location starts empty each time you invoke `memory` and holds its value for the duration of that run.

## Compare face sizes with cued recall

```sh
python3 -m experiments.memory_benchmark
python3 -m experiments.memory_benchmark --faces 16 32 64 --cues 64 --episodes 150 --trials 20 --seed 43
```

In each round, every cue writes a fresh random bit to the node where its pulse lands. The cues then read in a shuffled order. Write and read pulses use the same cue-specific routing weights. During training, exploration can create new links and feedback adjusts those weights after the round. The benchmark keeps its cue weights in memory for that run.

Exact recall counts a read only when the slot still holds that cue's write. Bit accuracy can be higher because two cues can write the same bit to a shared slot. The table also reports overwritten writes and the distinct nodes visited across training and final evaluation.

With 64 cues and the default seed, exact recall went from 25.0% before training to 59.4% on the `16 × 16` face and 84.4% on both wider faces. All three cases use four layers, the same training budget, and the same 16 entry nodes, packed in a `4 × 4` block at the corner of the original face. The one-hop-per-layer rule puts 43 output slots within reach on the original face and 76 on either wider face. The `64 × 64` run added nodes beyond that reach, so it visited the same 234 nodes as the `32 × 32` run.

## Recall an association through shared connections

```sh
python3 -m experiments.associative_lattice
python3 -m experiments.associative_lattice --repeats 8 --trace association-trace.json
python3 -m experiments.retention_benchmark
python3 -m experiments.picture_word --repeats 8
python3 -m experiments.picture_word --repeats 8 --dropout 0.25
python3 -m experiments.picture_word_benchmark
python3 -m experiments.picture_word_competition
```

The spiking experiments use a `4 × 12` lattice with horizontal, vertical, and diagonal neighbours. Nodes accumulate incoming pulses, leak charge each tick, fire at a threshold, and rest for two ticks after firing. Fixed inhibitory links subtract charge from neighbouring nodes. During training, adjacent excitatory nodes that fire together can form links. A short local eligibility trace also allows a recently active source node to link to a neighbour that fires a moment later. Under global decay, inactive plastic links weaken after every training tick. The retention experiment also compares active source decay, which weakens a link only when its source fires and its target does not.

The synthetic picture task prints training and held-out recall scores, and it tests whether picture-to-word recall tolerates a fraction of missing input cells. Its label permutation control currently follows the remapped labels on **0/9** probes. The bitmap patterns and output cells are spatially arranged, and local links cannot reach every remapped output. This is a useful limitation exposed by the control. The current score alone does not show that the network learned labels independently of the hand-designed layout.

The picture-to-word benchmark gives every pixel the same candidate word outputs. It compares training with and without a penalty for links that contribute to incorrect word spikes. It selects the penalty on validation layouts and reports exact recall, multiple outputs, and abstention on fresh patterns across all six label permutations. [Setup and results](EXPERIMENTS.md#penalizing-incorrect-word-spikes)

The competition experiment uses positively learned input associations to drive excitatory and inhibitory relays. The inhibitory relays send negative signals to competing word neurons. The benchmark compares the same circuit with the inhibitory links connected and disconnected. [Circuit and results](EXPERIMENTS.md#lateral-inhibition-at-word-outputs)

Each stimulus is a hand-assigned pair of cells. Training presents `A+B` and `B+C` in separate trials, resetting node activity between presentations. The only training state that carries over is the connections and their weights. Recall starts with the same reset and runs with learning frozen. A pattern counts as active when both cells fire in the same tick. No learned excitatory link is strong enough to trigger a cell on its own.

| Probe | First three ticks |
| --- | --- |
| A before training | A, quiet, quiet |
| A after separate A, B, B, C presentations | A, quiet, quiet |
| A after training on A+B | A, B, quiet |
| A after training on A+B and B+C | A, B, C |
| C after training on A+B and B+C | C, B, A |
| D after training on A+B and B+C | D, quiet, quiet |
| A after removing the learned B→C links | A, B, quiet |

B sits next to both A and C in this layout, making the shared route possible. The probe shows that the route through B forms from the paired presentations and carries activation during recall. The trace includes every firing cell, including inhibition and partial patterns that the table leaves out.

## Learn actions from their outcomes

```sh
python3 -m experiments.sensorimotor_corridor
python3 -m experiments.sensorimotor_detour
python3 -m experiments.selective_memory
python3 -m experiments.memory_overwrite
python3 -m experiments.integrated_brain
python3 -m experiments.integrated_brain --continuous
python3 -m experiments.games.delayed_report
python3 -m experiments.games.temporal_order
python3 -m experiments.games.plastic_timescales
python3 -m experiments.association_stress
python3 -m experiments.scale_associations
python3 -m experiments.scale_associations --wide
python3 -m experiments.scale_associations --fixed-bank
```

A beacon provides direction and distance cues in the straight corridor. In the detour, the agent senses nearby exits and sees a brief cue at the start; an external Python latch retains that cue. The spiking controller handles motor competition, exploration during training, and assigning the final reward to eligible links from earlier actions. [Corridor protocol](EXPERIMENTS.md#learn-a-sensorimotor-loop-from-delayed-reward) · [Detour results](EXPERIMENTS.md#take-a-detour-using-a-remembered-cue)

The selective memory experiment presents five brief signals and uses the final reward to learn which channel to write into a one-bit recurrent circuit. Channel selection and its learned values are non-neural experimental scaffolding; the stored bit uses the spiking circuit. The experiment changes the useful channel after training to test adaptation. [Selective memory results](EXPERIMENTS.md#learn-which-signal-to-remember)

The memory overwrite experiment adds a late cue at the junction. A reward-trained spiking gate decides whether to keep the stored bit or write the new one. Writing triggers an inhibitory pulse that interrupts the old recurrent loop. [Overwrite results](EXPERIMENTS.md#learn-when-to-overwrite-working-memory)

The integrated experiment puts sign learning, inhibition, working memory, and motor reward learning on one lattice. Signs encountered at the junction can update the remembered goal. The benchmark checks whether the same network can learn new signs while it moves and still recall earlier signs afterward. [Integration protocol and results](EXPERIMENTS.md#learn-new-signs-while-navigating)

The continuous option keeps the live lattice ticking across detours. All phases of each memory ring can drive the motor relays, and a terminal reward or penalty activates an inhibition circuit at the trial boundary. The association stress tests reverse learned pairings and grow vocabularies with overlapping pixels and genuinely held-out feature combinations. [Stress-test results](EXPERIMENTS.md#stress-test-continuous-activity-relearning-and-capacity)

The delayed-report game sends a recognized sign into working memory through a synapse. After a silent interval, the same go cue asks the brain to report either sign through its learned motor links. The game measures whether new training erases old responses and whether an intervening recognized sign disrupts recall. The detour still forwards the recognized sign from its experiment runner. [Delayed-report results and controls](GAMES.md#report-a-sign-after-a-delay)

The temporal-order game presents the same two signs in either order. A decaying synaptic trace can change what the go cue makes available to the motor circuit, and reward determines whether to report the first or last sign. [Temporal-order results and controls](GAMES.md#distinguish-the-order-of-two-signs)

The plastic-timescales game starts two traces at the same decay rate and uses reward to teach them different lifetimes. A separate recall pulse reads what happened while the original trace continues to fade. [Plastic-timescale results and controls](GAMES.md#learn-how-long-a-trace-should-last)

The scaling experiment widens the feature bank while keeping activity sparse. It compares assigned codes with an encoder that adapts its prototypes from unlabelled examples, then measures recall and relearning in the same spiking association circuit. The fixed-bank sweep holds width at 4,096 and raises the vocabulary to 3,072, tracking early and recent signs separately. [Scaling results](EXPERIMENTS.md#scale-sparse-feature-banks)

## Consolidate experiences during sleep

```sh
python3 -m experiments.sleep_generalization
python3 -m experiments.sleep_relearning
python3 -m experiments.games.neural_sleep
```

The original sleep experiments use Python scaffolding to record episodes, group them during sleep, and build a spiking readout. [Prototype sleep protocol](EXPERIMENTS.md#consolidate-repeated-experiences-during-sleep)

The neural sleep experiment uses elapsed wake ticks or near-saturation of labile synapses to trigger replay on the existing lattice. Replay strengthens the stable component of participating links, and downscaling prunes weak links. Repeated contradictory wake activity can gradually weaken stable weights. [Neural sleep results](GAMES.md#consolidate-synapses-during-neural-sleep)

## Give the brain a game

```sh
python3 -m experiments.games all --seeds 103 107 131 173
python3 -m experiments.games foraging --seeds 101 --trace
python3 -m experiments.games adaptive-dungeon --seeds 17 --trace
python3 -m experiments.games context-doors --seeds 17 --trace
python3 -m experiments.games distractors --seeds 17 --trace
python3 -m experiments.games inspection --seeds 17 --trace
python3 -m experiments.games inspection-transfer --seeds 17 --trace
python3 -m experiments.games.demonstrations all --seeds 1091 1093 1097 1103
python3 -m experiments.games.demonstrations three-gates-shared --seeds 17 29 47
```

The games test adaptation to changing food safety, planning with learned dungeon transitions, discovering a partner's signals, and finding a hidden prize by completing a partial cue. [Game mechanics, learning interfaces, and results](GAMES.md)

The demonstration runs test dungeon planning, foraging, inspection and gate
choices with zero self-practice. A fixed-size shared-brain gate observer is
available alongside the original controls.
[Observation-only results](GAMES.md#learn-from-demonstrations-in-the-existing-games)

## Learn hidden sorting rules

```sh
python3 -m rule_crossing --level 4 5 6 --trace
python3 -m rule_crossing --level 4 --roster
```

Rule Crossing gives the spiking brain single-traveler rules and a pair progression. Levels 4, 5 and 6 require travelers to share both, at least one, or exactly one of two hidden traits. The brain receives raw trait spikes and the simulator returns gate feedback. [Simulator interface, levels, and results](rule_crossing/README.md)

With `--watch`, the learner can imitate a demonstrator or learn from its visible outcomes while keeping the learner's own motors silent. [Observational learning results](rule_crossing/README.md#learn-by-watching)

The [relational games](GAMES.md#relational-and-delayed-comparison-games) separately probe one-trait matching, two-trait matching, rule reversal, and delayed matching:

```sh
python3 -m experiments.relational_games --seeds 17 19 23
python3 -m experiments.recurrent_memory --seeds 101 103 107 109 113 127 --episodes 2048
python3 -m experiments.reward_recurrence --seeds 281 283 293 307 311 313
python3 -m experiments.context_adaptation --delay 2
python3 -m experiments.sensory_plasticity --delay 2
python3 -m experiments.learning_diagnostics --delay 2
python3 -m experiments.three_mechanisms --delay 2
python3 -m experiments.post_outcome --delay 2
python3 -m experiments.temporal_memory --delays 2 10
```

The context adaptation experiment adds an opt-in, locally decaying firing-threshold adjustment
to hidden neurons and compares it with fixed thresholds. [Protocol and results](GAMES.md#activity-dependent-neuronal-context)
The sensory plasticity experiment tests reward-modulated sensory connections.
[Protocol and results](GAMES.md#reward-modulated-sensory-connections)
The diagnostics trace neural activity, reward credit, and exploration.
[Investigation](GAMES.md#investigating-delayed-matching)
Three opt-in neural mechanisms are tested separately and together.
[Protocol and results](GAMES.md#local-credit-exploration-and-inhibitory-readout)
The post-outcome experiment tests whether additional neural time and raw outcome cues help learning.
[Protocol and results](GAMES.md#post-outcome-neural-time)
The temporal memory experiment compares short-lived synaptic facilitation and slower reward-dependent stability.
[Protocol and results](GAMES.md#two-timescales-for-synaptic-memory)
