# Rule Crossing

Rule Crossing is an original sorting puzzle simulator. Travelers arrive at the Sun and Moon gates. A gate accepts a traveler or pair when its hidden rule permits them. Each party can pass exactly one gate. The brain sees four traits per traveler, makes one gate choice, and receives a single acceptance or rejection.

| Trait | Five variations |
| --- | --- |
| Hair | Braided, cropped, swept, tied, tousled |
| Eyes | Almond, hooded, round, square, starry |
| Feet | Bare, boots, sandals, skates, slippers |
| Clothes | Coat, overalls, poncho, tunic, vest |

```sh
python3 -m rule_crossing
python3 -m rule_crossing --level 2 --rule and --trace
python3 -m rule_crossing --level 4 5 6 --seeds 17 19 --trace
python3 -m rule_crossing --learner table --level 6 --trace
```

| Level | Rule | Information the brain must find |
| --- | --- | --- |
| 1 | Single feature | One trait must match a particular variation. |
| 2 | AND or OR | Both trait-value conditions must hold for AND, or at least one must hold for OR. |
| 3 | XOR or XNOR | Exactly one trait-value condition must hold for XOR. Both conditions must agree for XNOR. |
| 4 | Relational AND | The two travelers must share both hidden traits. |
| 5 | Relational OR | The two travelers must share at least one hidden trait. Sharing both also qualifies. |
| 6 | Relational XOR | The two travelers must share exactly one hidden trait. This was formerly Level 4. |

The simulator chooses the relevant traits and, for Levels 1–3, a target variation for each. It also chooses which gate accepts a match. The benchmark samples 128 practice parties and 64 held-out parties for Level 1 and the pair levels, and 64 practice parties and 32 held-out parties for Levels 2 and 3. It balances every truth-table row while keeping parties disjoint across the split. The smaller single-traveler two-trait benchmark leaves room for held-out examples in the rare row where both target variations match. At Levels 4–6 the split treats swapped pairs as identical. The same seed yields identical hidden traits and practice and test pairs across the three levels. For pair-level diagnostics, row `0` means that trait is shared and `1` means it differs.

## Generate a matching roster

```sh
python3 -m rule_crossing --roster
python3 -m rule_crossing --level 3 --roster --seeds 31 --reveal-rule
python3 -m rule_crossing --level 4 --roster --count 24
```

The roster contains only parties accepted by the generated rule's matching gate. Defaults are 10, 12, and 16 distinct travelers at Levels 1–3 and 20 at each pair level. Default rosters balance the truth-table rows that satisfy the rule. At Levels 4–6, 20 travelers form 10 qualifying pairs, and `--count` must be even. With multiple rules at a level the roster generator picks one from the seed unless `--rule` selects it. Use `--reveal-rule` to print the hidden rule with the roster.

## Spiking learner

The CLI uses [SpikingChoice](../brain/spiking_choice.py) by default. Each visible trait variation activates a sensory neuron. Two travelers have separate sensory channels. The spiking controller receives the current cues and a reward of +1 for acceptance or −1 for rejection. The game maps the fired motor neuron to the corresponding gate. During learning, noisy motor current supplies exploration. The lattice's standard competition chooses the motor spike.

The circuit starts with a fixed population of neurons and sparse, randomly initialised feature connections. During feedback, the signed motor prediction error propagates along the existing connection weights. A hidden neuron's recent membrane drive supplies a near-threshold eligibility factor. A recently fired source can then strengthen, weaken, or form a connection within its candidate neighbourhood. This is a voltage-surrogate learning rule implemented by the simulator. Candidate connections, neuron counts, input channels, and motor competition are part of the architecture. The learned state is in the connection weights, and the controller receives no rule labels or truth-table cases. The experiment trains online from reward.

```sh
python3 -m rule_crossing --level 1 2 3 6 --episodes 8192 --seeds 829 839 853 857 859 863 877 881
python3 -m rule_crossing --level 3 --episodes 8192 --freeze-features --seeds 829 839 853 857 859 863 877 881
python3 -m rule_crossing --level 3 --episodes 8192 --hidden 0 --seeds 829 839 853 857 859 863 877 881
python3 -m rule_crossing --level 3 --episodes 8192 --ablate-growth --seeds 829 839 853 857 859 863 877 881
python3 -m rule_crossing --level 6 --episodes 8192 --comparison-cues --seeds 829 839 853 857 859 863 877 881
```

Each seed starts with a fresh circuit for each rule. Evaluation freezes learning on parties reserved before practice. The first probe scores the untrained circuit.

| Rule, raw traits | Untrained | After 512 rewards | After 8,192 rewards |
| --- | ---: | ---: | ---: |
| Single | 284/512 | 512/512 | 512/512 |
| AND | 141/256 | 254/256 | 253/256 |
| OR | 125/256 | 251/256 | 254/256 |
| XOR | 131/256 | 230/256 | 238/256 |
| XNOR | 125/256 | 227/256 | 243/256 |
| Relational XOR | 259/512 | 238/512 | 258/512 |

Across XOR and XNOR, the plastic circuit opened 481/512 held-out parties. A frozen random hidden layer with trainable motor links opened 325/512, and a direct sensory-to-motor circuit opened 224/512. Removing only the connections formed during training from the trained circuit reduced accuracy to 398/512. Nearly all candidate links formed at least a weak connection in the XOR circuits, so the experiment shows growth and functional dependence on new links with limited structural sparsity.

The raw relational circuit opened all 1,024 presentations in the small practice pool across the eight seeds. It opened 258/512 unfamiliar pairs and 259/512 when traveler order was reversed. In the separate comparison-cue control, the encoder supplies one same-or-different cue per trait alongside the raw inputs. That circuit opened 493/512 unfamiliar pairs and 494/512 reversed pairs. Those scores measure learning to use comparison signals. Individual experiments keep their worlds fixed and assess learning and generalisation within that world.

### Compare relational AND, OR and XOR

```sh
python3 -m rule_crossing --level 4 5 6 --episodes 8192 --seeds 829 839 853 857 859 863 877 881
python3 -m rule_crossing --level 4 5 6 --episodes 8192 --seeds 829 839 853 857 859 863 877 881 --balance-gates
python3 -m rule_crossing --level 4 5 6 --episodes 8192 --seeds 829 839 853 857 859 863 877 881 --pair-practice 4096
python3 -m rule_crossing --level 4 5 6 --episodes 8192 --seeds 829 839 853 857 859 863 877 881 --comparison-cues
```

Each rule gets a fresh brain, 8,192 rewards and the same held-out pairs. The default 128-pair pool balances the four match patterns. At Levels 4 and 5 that gives one gate three times as many correct openings as the other. A policy that always chooses the majority gate scores 384/512 overall and 50% in gate-balanced accuracy, the mean of the two gates' individual recall rates. `--balance-gates` samples the correct gate uniformly during practice and leaves the held-out probes intact.

| Practice condition | Level 4 AND | Level 5 OR | Level 6 XOR |
| --- | ---: | ---: | ---: |
| Raw traits, 128 pairs | 343/512 · 53.8% | 373/512 · 57.4% | 258/512 · 50.4% |
| Raw traits, 128 pairs, gate-balanced practice | 352/512 · 53.1% | 372/512 · 57.3% | 265/512 · 51.8% |
| Raw traits, 4,096 pairs | 512/512 · 100% | 506/512 · 97.7% | 257/512 · 50.2% |
| Supplied comparison cues, 128 pairs | 510/512 · 99.2% | 509/512 · 98.8% | 493/512 · 96.3% |

The percentages are gate-balanced accuracy. With 4,096 raw pairs, reversing traveler order gave 512/512 for AND, 505/512 for OR and 262/512 for XOR. Four fresh seeds (`1021 1031 1033 1039`) with the same budget and 4,096-pair pool gave 252/256 for AND, 253/256 for OR and 136/256 for XOR. The comparison-cue control shows that the same learner can use supplied comparisons to learn XOR. The internal representation learned from raw pairs remains unmeasured.

### Train the same brain through Levels 4, 5 and 6

```sh
python3 -m rule_crossing --level 6 --episodes 32768 --pair-practice 4096 --seeds 1021 1031 1033 1039
python3 -m rule_crossing --level 6 --episodes 32768 --pair-practice 4096 --seeds 1021 1031 1033 1039 --curriculum
```

The curriculum spends 8,192 trials on AND, 8,192 on OR and 16,384 on XOR. The control spends all 32,768 trials on XOR. Both schedules use the same pair sequence, initial connections and held-out XOR pairs. The curriculum keeps its weights between levels. The simulator changes which outcomes earn reward and supplies no rule label or comparison features.

| Training schedule | Held-out XOR | Held-out XOR with traveler order reversed |
| --- | ---: | ---: |
| XOR only | 200/256 | 191/256 |
| AND, then OR, then XOR | 233/256 | 225/256 |

The curriculum helped on all four seeds. It measures transfer between rule types on the same hidden traits and traveler vocabulary. Transfer to a different set of hidden traits remains untested.

### More varied raw pair experience

```sh
python3 -m rule_crossing --level 6 --episodes 32768 --seeds 829 839 853 857
python3 -m rule_crossing --level 6 --episodes 32768 --pair-practice 4096 --seeds 829 839 853 857
python3 -m rule_crossing --level 6 --episodes 32768 --pair-practice 4096 --depth 2 --seeds 829 839 853 857
```

All three conditions see raw traits, have the same reward budget, and face the same held-out pairs. The larger pool adds new practice pairs to the original pool without changing the probe set.

| Circuit and practice pool | On held-out pairs | Held-out pairs reversed |
| --- | ---: | ---: |
| One intermediate layer, 128 practice pairs | 128/256 | 129/256 |
| One intermediate layer, 4,096 practice pairs | 192/256 | 185/256 |
| Two intermediate layers, 4,096 practice pairs | 133/256 | 138/256 |

More varied experience improved transfer for the one-layer circuit. The probes establish some transfer to unfamiliar raw pairs. They leave open whether particular intermediate neurons learned reliable comparison responses. The two-layer variant performed worse at the same trial budget. A follow-up can present the travelers sequentially through the same sensory cells and test whether recurrent activity helps the circuit compare their traits without supplied comparison cues.

## Table baseline interface

```python
from rule_crossing.table import RuleBrain
from rule_crossing.simulator import Crossing, GATES

world = Crossing(level=6, rule="relational-xor", seed=17)
practice, held_out = world.parties()
matching_gate, matching_roster = world.roster()
brain = RuleBrain(GATES, seed=17)

for trial, party in enumerate(practice, 1):
    choice = brain.choose(party)
    brain.observe(party, choice.gate, world.attempt(party, choice.gate))
    if trial % 16 == 0:
        brain.sleep()

wins = sum(world.attempt(party, brain.choose(party).gate) for party in held_out)
print(wins, len(held_out))
```

[RuleBrain](./table.py) is a non-neural experimental baseline: it searches zero-, one-, and two-input truth tables and statistically selects inputs. Its score favours smaller tables until feedback supports more inputs. For two travelers it also computes a difference bit for every trait. Sleep builds a spiking readout for the externally selected cases; results do not demonstrate neural rule discovery.

## Table baseline results

The command below measures accuracy on parties reserved from practice.

```sh
python3 -m rule_crossing --learner table --level 1 2 3 6 --seeds 761 769 773 787 797 809 811 821
```

| Level and rule | After 16 practice visits | After 32 | At final checkpoint | One-input control at final checkpoint |
| --- | ---: | ---: | ---: | ---: |
| 1 · Single | 512/512 | 512/512 | 512/512 | 512/512 |
| 2 · AND | 192/256 | 256/256 | 256/256 | 197/256 |
| 2 · OR | 192/256 | 251/256 | 256/256 | 198/256 |
| 3 · XOR | 139/256 | 256/256 | 256/256 | 117/256 |
| 3 · XNOR | 149/256 | 256/256 | 256/256 | 140/256 |
| 6 · Relational XOR | 256/512 | 512/512 | 512/512 | 253/512 |

The final checkpoint is 64 practice visits for Levels 2 and 3 and 128 for Level 1 and the pair levels. At Level 6, the two-input table control using individual traits scored 246/512. With the comparisons available, it chose the correct gate in 512/512 held-out pairs and in 512/512 when traveler order was reversed.
