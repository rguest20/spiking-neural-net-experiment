# Experiments for learning associations in the lattice

## Goal

Give the lattice examples such as a picture paired with the word `horse`. After repeated presentations, show it the picture alone and check whether it can produce `horse` from the activity that reaches its output nodes. Start with recall of a familiar picture, then test unfamiliar pictures of horses, and finally measure what happens to that association as the lattice learns other words.

An unused connection should gradually lose influence while remaining available for relearning. Measure three outcomes independently: how quickly the lattice learns new associations, how long it recalls old ones, and how quickly it recovers an old association after a refresher.

## Starting point

- [`brain/lattice.py`](brain/lattice.py) uses local co-firing to form links. After separate `A+B` and `B+C` training, cueing `A` triggers `A → B → C`. Removing the learned `B→C` links stops `C` from firing. The hand-placed stimuli give the network a geometry in which those links can form.
- An exploratory check with 40 presentations of each pair preserved `A → B → C` when the pairs were interleaved. When all `A+B` presentations came first, cueing `A` fired only `A` by the end. The existing plasticity rule weakens inactive links by multiplying their weight by `0.95` per training tick and deletes them below `0.05`.
- [`experiments/memory_benchmark.py`](experiments/memory_benchmark.py) measures interference between writable slots. Keep it as a comparison for explicit storage. Use the spiking lattice to investigate recall through learned connections.

Reproduce the current spiking baseline with `python3 -m experiments.associative_lattice`. Its default probes cover untrained, unpaired, paired, unrelated-cue, and link-removal conditions.

### Initial retention run

Run `python3 -m experiments.retention_benchmark` to compare blocked and interleaved presentations, then present `C+D` 80 times before probing `A` and giving one `A+B` refresher. In the current run, the pruning rule forgot the `A → B → C` chain after the gap. A `0.55` positive floor retained the chain, but also activated `D`.

The active source rule preserved the chain just like the floor rules in this setup. Its key difference is that unrelated training does not decay links whose source stays inactive. This avoids global forgetting, though the cue still activates `D` through the layout’s learned chain. Use additional unrelated-pattern controls before treating preservation as selective retention.

### Synthetic picture to word probe

Run `python3 -m experiments.picture_word --repeats 8`. The task uses three hand-designed binary bitmap patterns for each label. Two variants train the lattice, and a third variant tests transfer. With active source decay, the current run recalls all six training pictures and all three held-out variants. At 25% deterministic pixel dropout, recall is 4/6 for training pictures and 1/3 for held-out variants. A label permutation control followed the supplied pairing on 0/9 probes. The feature blocks and output nodes are spatially arranged by category, and local links cannot reach every remapped target. This exposes a layout shortcut and a locality limit. It is an important failed control, not evidence of image understanding.

The picture experiment uses a local eligibility trace so picture cells can connect to a label cell that fires on the next tick. Its current trace lasts only a few ticks and links immediate neighbours. The next change should separate input and output layouts and add intermediate association nodes or controlled local path growth, then rerun the label permutation control before attempting photographs.

### Penalizing incorrect word spikes

Run `python3 -m experiments.picture_word_benchmark`. Each layout assigns four pixels to each of three categories. A labelled cue contains three pixels from its category and one from another. Every pixel can form a direct link to every word output. All six label assignments get their own fresh lattice and the same training schedule. On the training tick that presents the correct word, a wrong word that also fires triggers a weight reduction on its incoming links from the current picture cells.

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

Run `python3 -m experiments.picture_word_competition`. This version presents each image mask and its word together. It estimates a positive input weight from their co-firing frequency. During recall, each word gets excitatory and inhibitory relays with three fixed thresholds. Stronger input recruits more relays. The excitatory relays add charge to their own word neuron, and the inhibitory relays subtract charge from competing word neurons on the same tick. Silence occurs when the resulting charge stays below the firing threshold.

The comparison uses the same held-out patterns and all six label assignments. For the ambiguity control it enumerates every mask with two pixels from each of two categories. The connected and disconnected circuits use the same learned input weights and relay thresholds. The earlier penalty protocol uses its own learning rule, so the two circuit rows isolate the effect of inhibition.

| Condition | Correct word alone | Multiple words | Wrong word alone | Quiet on labelled cues | Quiet on blank cues | Quiet on tied cues |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Training penalty | 308/648 | 268/648 | 54/648 | 18/648 | 18/18 | 36/1,944 |
| Inhibition disconnected | 570/648 | 78/648 | 0/648 | 0/648 | 18/18 | 0/1,944 |
| Lateral inhibition connected | 564/648 | 0/648 | 0/648 | 84/648 | 18/18 | 1,944/1,944 |

Inhibition suppressed every multiple-word response on labelled masks and silenced six masks the disconnected circuit recalled correctly. The relay layout, inhibitory strengths, and thresholds are set by design. The excitatory evidence comes from labelled examples, and the reported experiment presents each cue in a single tick.

Co-firing and delayed potentiation now share a check for fixed links and use each target cell's inhibitory flag. Before the fix, a delayed spike raised an existing fixed weight from `0.55` to `0.65` and could forge a new plastic link into an inhibitory cell. Active-source decay still weakens a plastic link when its source fires without its target.

### Learn a sensorimotor loop from delayed reward

Run `python3 -m experiments.sensorimotor_corridor`. The agent starts in the middle of a five-cell corridor, with the goal at either end. Direction and proximity form four possible sensory states. Each state drives its own association relay, and the relay starts with equal weights to both motor cells. A move changes the agent's position and can change its next sensory state. Training explores by occasionally stimulating a motor cell. The environment returns `+1` for reaching the goal and `−1` for timing out after four decisions. That scalar updates the association-to-motor links used along the recent path, with smaller updates for earlier decisions.

| Frozen evaluation | Reached goal across five seeds |
| --- | ---: |
| Before training | 202/500 |
| After 240 training episodes per seed | 500/500 |
| After reversing the beacon signal | 0/500 |
| After 240 more episodes per seed with the reversed signal | 500/500 |

During frozen evaluation, the motor cells drive movement without exploratory stimulation. Training receives the outcome of each episode. The experiment supplies the sensory features, their fixed relay connections, the two available actions, and the reward schedule.

### Take a detour using a remembered cue

Run `python3 -m experiments.sensorimotor_detour`. A wall blocks the direct route from the start to either goal. The only open first move adds one unit of Manhattan distance to either goal. At the next junction the open exits look the same in both tasks. The environment supplies an arbitrary goal cue on the first step and local exits on every step. It returns `+1` for reaching the chosen goal within five moves or `−0.03` at timeout. All intervening feedback is zero. Symmetric `+1`/`−1` feedback initially left the agents near their untrained success rate, so the reported detour uses the smaller timeout penalty.

| Frozen condition, five seeds | Before training | After 6,000 episodes per seed |
| --- | ---: | ---: |
| Current observation only, delayed credit | 2/500 | 250/500 |
| Retains the cue, final-action credit | 2/500 | 0/500 |
| Retains the cue, delayed credit | 2/500 | 500/500 |

An external Python latch retains the cue across decisions and supplies it with the current observation to an association relay. Motor neurons compete on incoming drive, and the controller can generate an exploratory pulse during training. The selected motor pathway leaves an eligibility trace that decays between actions. The terminal reward changes the weights on these traces. The environment supplies local cues, applies each action, and returns the outcome.

The detour uses an external cue latch and a designed relay layout. It tests whether a learned policy uses the supplied retained cue and delayed credit in a fixed maze, not whether the neural circuit learned to retain the cue. A later integration experiment can train association recall, word selection, and motor policies in one lattice, then rerun each benchmark after training the others to measure interference.

### Learn which signal to remember

Run `python3 -m experiments.selective_memory`. Five binary channels appear once at the start of each detour. One channel determines the correct goal and the other four vary independently. Each channel gets an equal starting score and the same access to one bit of working memory. An external Python gate chooses a channel and adjusts its score toward the terminal outcome; that selection is not neural. The selected value travels around a three-neuron loop between decisions. Each loop corresponds to a bit value and can drive the association relays when the next exit observation arrives.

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

With joint training from scratch (`--warmup 0 --episodes 12000`), the system reached the goal on 96/160 probes. Two of five runs reliably selected the useful channel, and one of those solved all 32 probes. Single-cue motor practice made the subsequent channel-selection result reproducible across the five runs.

### Learn when to overwrite working memory

Run `python3 -m experiments.memory_overwrite`. After the first move the agent gets a late cue at the junction. One of two equally wired channels signals the current goal and the other provides a distractor. Each can carry either bit. Which channel is useful alternates across runs. The first cue fills an empty memory slot automatically. With a slot already active, the late cue drives two competing spiking pathways for keeping and writing. Each pathway has a readout and an inhibitory relay that suppresses the rival readout. A simultaneous tie leaves both readouts quiet. Terminal reward updates the eligible input synapse to the pathway that fired.

A write sends an excitatory pulse to the replacement loop and an inhibitory pulse to the other loop. The motor circuit receives 6,000 practice episodes and then runs with frozen weights while the write gate trains for 800 episodes per run. Every test condition evaluates both initial bits and both late bits. An additional check used fresh seeds `116 127 138 149 160` after the gate parameters were set.

| Frozen condition on the fresh seeds | Goal changed | Contradictory distractor | Late cue agrees |
| --- | ---: | ---: | ---: |
| Untrained gate | 0/80 | 80/80 | 160/160 |
| Trained gate | 80/80 | 80/80 | 160/160 |
| Trained gate, reset inhibition cut | 40/80 | 80/80 | 160/160 |

A spike check showed that a rewrite left only the new loop active. Removing the inhibitory links left both loops active. This experiment uses a designed keep-or-write circuit and tests a single late cue before the agent commits to a branch.

### Learn new signs while navigating

Run `python3 -m experiments.integrated_brain`. The visual association cells, competing word outputs, working-memory loops, write gate, and motor cells share one lattice. The controller schedules sensory presentations and motor decisions around the same three-tick memory cycle. A recognized sign fires a word neuron, whose outgoing synapse emits the late cue used by the memory gate. The gate can replace the original goal or retain it when the sign is a distractor.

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

`python3 -m experiments.integrated_brain --continuous` drives the motor relays from every cell in the memory ring. The live lattice is initialized once and then advances without activity resets across decisions and trials. Terminal outcomes send an inhibitory pulse to clear the ring and its motor relays, and the lattice gets six idle ticks as the environment starts the next trial. Visual and motor stimuli still arrive on a designed schedule. Checkpoint probes use copies. In the default three-seed run with use-dependent retention, old and new sign recall were each 36/36, direct navigation was 96/96, and picture-driven goal changes succeeded on 36/36 trials. Cutting just the recognized word's outgoing cue link dropped goal changes to 0/36 while the correct word neuron still fired on 36/36 trials.

`python3 -m experiments.association_stress` compares the same visual circuit under standard decay, permanent protection, and fading protection. The fading rule caps the local protection trace and multiplies it by `0.9` when the source is active and the target stays quiet. A reversal cycle presents one corrected example of each of two previously learned signs.

| Decay rule | Cycles until both reversed pairings recalled | Held-out three-pixel combinations at 4 labels | Held-out combinations at 24 labels |
| --- | ---: | ---: | ---: |
| Standard | 6 | 9/12 | 13/72 |
| Permanent protection | 263 | 9/12 | 3/72 |
| Fading protection | 12 | 10/12 | 15/72 |

For capacity, each sign uses four pixels from a shared bank of 16. Training presents three of its four possible three-pixel masks. The fourth contains a combination that was never presented during training. No two labels share the same three-pixel mask. The reported scores measure this codebook and sequential teaching schedule. At 24 labels, fading protection recalled none of the first four labels' held-out masks, even though it recalled 15/72 overall.

### Scale sparse feature banks

Run `python3 -m experiments.scale_associations`. It compares 128, 256, and 512 feature cells and probes the same circuit at 24, 48, and 96 signs. Four pools each produce one active feature. Each teaching or probe mask uses three of those four features. The two probe omissions are held out from association training.

The assigned condition gives each sign a sparse code directly. The competitive encoder fits nearest-prototype pools on noisy, unlabelled examples and adjusts only the winner in each pool. It sees the training samples for the full vocabulary before the associations are taught sequentially. Its prototypes stay frozen during association learning, and its probes use fresh noisy samples. The encoder uses distance-based competition, and the association circuit uses spiking neurons.

| Feature cells at 96 signs, three seeds | Assigned held-out | Competitive held-out | Competitive first four |
| ---: | ---: | ---: | ---: |
| 128 | 272/576 | 206/576 | 1/24 |
| 256 | 455/576 | 403/576 | 7/24 |
| 512 | 547/576 | 557/576 | 21/24 |

Across the three seeds at width 512, the competitive circuit relearned a swap between two retained early signs in 9, 9, and 17 cycles. At the two smaller widths, each competitive run had fewer than two fully recalled signs among its first four at the end of training. The swap uses the same training masks with their two labels exchanged and tests the held-out masks after each cycle.

`python3 -m experiments.scale_associations --encoders assigned --assigned-overlap 1 --permanent` caps pairwise overlap at one feature and preserves consolidation indefinitely. At width 128 this reached 576/576 at 96 signs, including all 24 early-sign probes. A swap took 240–248 cycles. This condition combines changes to both the codebook and the retention rule, so it shows the storage and relearning tradeoff for that combination.

An exploratory run at 192 signs used `python3 -m experiments.scale_associations --widths 512 1024 --sizes 96 192 --seeds 11 --encoders competitive`. Expanding from 512 to 1,024 feature cells increased held-out recall from 288/384 to 375/384 and early-sign recall from 4/8 to 8/8. The swap took 7 and 15 cycles respectively in this seed.

`python3 -m experiments.scale_associations --wide` extends the competitive encoder sweep to 384 signs across three seeds. Inputs still activate one winner per pool, and probes use three active cells. The encoder learns from the full set of unlabelled training inputs before the sequential association lessons.

| Feature cells | Held-out recall at 384 signs | Earliest four signs | Swap cycles by seed |
| ---: | ---: | ---: | --- |
| 1,024 | 1,679/2,304 | 11/24 | ineligible, 9, ineligible |
| 2,048 | 2,225/2,304 | 21/24 | 9, 12, 10 |
| 4,096 | 2,287/2,304 | 24/24 | 12, 21, 13 |

The wide runs update spiking cells, cells with residual charge or refractory state, and cells receiving drive. Fixed lateral inhibition uses shared target lists with a per-source exemption for its own word. That represents the same inhibitory connections with fewer stored entries. A 450-event check matched spikes and learned feature weights against the explicit circuit. The associative lattice at 4,096 features and 384 labels contains 6,016 neurons.

A one-seed extension used `python3 -m experiments.scale_associations --widths 4096 8192 --sizes 384 768 --seeds 44 --encoders competitive`. At 768 signs, held-out recall rose from 1,488/1,536 to 1,522/1,536. The earliest four signs scored 8/8 in both runs, and the swap took 13 and 21 cycles respectively. The largest associative lattice had 12,032 neurons.

### Fixed-bank capacity at 4,096 feature cells

Run `python3 -m experiments.scale_associations --fixed-bank`. Each seed fits one competitive encoder on the unlabelled training inputs for all 3,072 signs, freezes it, and teaches one association at a time. Checkpoint probes read the weights without updating them. The first four and most recent four signs are scored separately. The retention column counts the probes that passed after the first four lessons and still pass at the checkpoint. This separates observed forgetting from failures already present at the start.

| Signs taught | Held-out recall across three seeds | First four | Newest four |
| ---: | ---: | ---: | ---: |
| 256 | 1,471/1,536 | 24/24 | 24/24 |
| 384 | 2,138/2,304 | 23/24 | 23/24 |
| 768 | 3,910/4,608 | 17/24 | 21/24 |
| 1,536 | 6,064/9,216 | 10/24 | 24/24 |
| 3,072 | 7,484/18,432 | 1/24 | 19/24 |

The first loss on the early panel appears between the 256 and 384 checkpoints. Every probe on that panel initially passed. At 3,072 signs, none of the three runs retained two fully recalled labels from the first four, the prerequisite for the swap test. The earlier wide sweep fitted the encoder on 384 signs. The 384-sign checkpoint here uses the encoder fitted on all 3,072.

In a seed-11 control with assigned codes at the same width, fading protection first showed a loss on the early panel at the 1,024-sign checkpoint. At 3,072 signs it recalled 2,961/6,144 probes overall, 2/8 early probes, and 8/8 recent probes. Changing only the protection rule to permanent raised recall to 6,084/6,144 and retained all eight early probes, with a label swap taking 246 cycles. Reproduce with `--fixed-bank --encoders assigned --seeds 11`, adding `--permanent` for the second condition.

### Consolidate repeated experiences during sleep

Run `python3 -m experiments.sleep_generalization`. Each wake episode contains coarse locations of seven shared or distinctive landmarks, transient clutter, and a later sensory event. The four layouts share common features and differ in where three landmarks sit. Across two sleep cycles, the model groups episodes by cue overlap without access to layout labels or later events during grouping. Each sleep batch is assigned against the existing prototypes before they are updated. New groups are built in canonical cue order and require each cue to match every other member. The model updates the summaries, builds the readout, and clears the episode buffer. This is an offline consolidation rule that installs synapses in the spiking simulator. It draws on the distinction between fast episode storage and gradual integration described in [McClelland, McNaughton, and O’Reilly](https://pubmed.ncbi.nlm.nih.gov/7624455/).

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

`python3 -m experiments.sleep_relearning` compares all six orders of an ambiguous three-episode batch and tests changes over repeated sleep cycles. Sleep separates the 60% firing threshold from the evidence it retains. When a prototype receives new observations, old feature counts, event counts, and the effective observation count fade together with a default half-life of 16 new episodes for that prototype. Very weak evidence is retired.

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

Run `python3 -m experiments.intrinsic_plasticity` with `--benchmark association`, `--benchmark delayed-report`, or `--benchmark delayed-matching`. Use budgets of 32 and 128, 128 and 512, or 512 and 2048 respectively. This command reproduces the longer delayed-report run on the second group of seeds.

```sh
python3 -m experiments.intrinsic_plasticity --benchmark delayed-report \
  --budget 512 --seeds 59 61 67 \
  --treatments baseline modest greater adaptive adaptive-frozen \
  --include-fixed-infrastructure \
  --output /tmp/intrinsic-delayed-report.json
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
  --output /tmp/delayed-report-diagnostics-512.jsonl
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

Fixed variation affected action learning even when sign recognition remained intact. In the integrated navigation experiment, restoring all thresholds after training left seeds 11 and 22 at 12/32 under either fixed amplitude. A matched training control that varied just the motor thresholds reproduced 12/32 on both seeds. Varying only the eligible evidence cells scored 32/32 on both seeds. Frozen restoration also failed to recover the selective-memory and delayed-credit regressions on the failing seeds checked. The selective-memory gate still scores channel choice with its existing external reward bookkeeping, and the detour's cue latch is external scaffolding. These experiments measure the impact of intrinsic thresholds on the neural circuit within each existing protocol.

All four treatments lost the same amount on return to the main room after 4,096 trials per room. Disconnecting communication after the initial room reduced joint success to 132/432 in every treatment. Delayed coordination trained with a 12-tick gap. At a 101-tick evaluation gap, cutting recurrence reduced return performance from 312/432 to 120/432 in every treatment. In two extended immediate-coordination runs with 12,000 trials per room, baseline and adaptive each scored 144/144 after first-room acquisition, 120/144 on return, and 120/144 in the annex.

The large benchmark used 16,384 instantiated neurons and two independent seeds. All 3,072 eligible evidence neurons changed thresholds with adaptation. At the last checkpoint, every treatment recalled 3/16 probes from the earliest signs and 15/16 from the most recent signs. The adaptive run matched baseline on overall recall. Competitive sensory encoding is existing experimental scaffolding and was fitted from the same training samples in each matched run.

Across the sweep, protected sleep-time adaptation preserved the established capabilities measured here. Scores on delayed matching and temporal context showed no reliable benefit, and the large run still forgot early signs. The results support the infrastructure constraint and do not yet demonstrate useful emergent specialisation.

Run the sweep with the command below. Replace the benchmark name with `association`, `delayed-report`, `delayed-matching`, `temporal-context`, `room-and-communication`, `delayed-coordination`, `sign-retention`, `selective-memory`, `delayed-credit`, `reversal`, or `scale`. Each JSONL row records the seed, treatment, scores, elapsed time, and per-lattice counts of fixed, eligible, active, and changed neurons, as well as sleep updates and synaptic transmissions.

```sh
python3 -m experiments.intrinsic_suite sign-retention \
  --seeds 11 22 33 59 61 67 \
  --output /tmp/intrinsic-sign-retention.jsonl
```

For the motor-only training control use `sign-retention --seeds 11 22 --treatments modest --vary-only motors`, and use `--vary-only evidence` for the complementary control.

### Preserve motor effector thresholds

The motor-only training control reproduces the navigation regression while the evidence-only control preserves navigation. Motor cells are the final action interface. Several motor circuits use a construction threshold of 0.04 with a reward-plastic input weight floor of 0.04. When a floor-weight input is the only drive, a small positive shift can prevent the winning action from firing. A shift can change which actions receive credit during training even if restoring the original thresholds at evaluation has no effect on the resulting policy.

The tested circuits now hold effector thresholds at their construction values. The existing action competition and reward updates on incoming synapses still operate. Evidence neurons, recurrent computational neurons, and reward-learning relays remain eligible for intrinsic changes. The explicit motor-only control can still vary effector thresholds to reproduce the earlier failure.

The selective-memory, delayed-credit detour, and corridor fixture have no cells eligible for intrinsic threshold changes under this boundary. They still train their existing synapses and can verify behavioural compatibility. They provide no evidence for intrinsic specialisation. The updated map shows all 49 fixed cells in delayed report and the four eligible evidence cells. The older relay-only and unrestricted recordings remain selectable.

| Previously regressing frozen probe | Relay-only protection, ±2% | Relay-only protection, ±8% | Relays and effectors protected, either amplitude |
| --- | ---: | ---: | ---: |
| Integrated navigation with direct cues | 132/192 | 132/192 | 192/192 |
| Integrated navigation, learned picture changes the goal | 36/72 | 36/72 | 72/72 |
| Selective memory, reaches goal after useful channel changes | 152/192 | 160/192 | 192/192 |
| Detour with delayed credit | 550/600 | 500/600 | 600/600 |

Each regression rerun used the same six seeds and training budgets. All six eligible evidence neurons in integrated navigation retained their seeded threshold variation. Sleep-time adaptation changed two evidence thresholds per seed, matching baseline on both navigation probes.

The full verification repeated 248 matched runs across 11 benchmarks and four extended room runs. The earlier outcome totals for recall, delayed matching, temporal context, reversal, and cooperative communication were reproduced. At 16,384 cells, adaptive recall again matched baseline at 5,045/12,288. Fixed ±2% and ±8% remained slightly lower at 5,041/12,288 and 5,020/12,288. All 167 software regression tests passed.
