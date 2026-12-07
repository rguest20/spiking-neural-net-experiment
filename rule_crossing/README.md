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

## Current shared SpikingBrain

The CLI uses [SpikingBrain](../brain/spiking_brain.py) and reuses one
organically growing lattice across selected levels and rules for each seed.
It exposes no `--learner` or `--comparison-cues` option. Pair trials encode
each traveler's raw traits and identity; same/different relations are not
precomputed sensory features. With `--watch`, demonstrated actions and
outcomes are sensory observations only. The learner's motors remain silent,
and witnessed actions receive no direct motor credit.

> **Historical results below:** The former `SpikingChoice` controller,
> separate `RuleBrain` table learner, and comparison-cue controls
> have been removed. All scores and protocol descriptions below are retained
> as archival evidence only; their commands are not runnable on this branch
> and the scores are not capabilities of the current learner.

## Archived SpikingChoice experiments

Each visible trait variation activates a sensory neuron. Two travelers have separate sensory channels. The spiking controller receives the current cues and a reward of +1 for acceptance or −1 for rejection. The game maps the fired motor neuron to the corresponding gate. During learning, noisy motor current supplies exploration. The lattice's standard competition chooses the motor spike.

The removed controller used a fixed population of neurons and sparse,
randomly initialized feature connections. Signed motor prediction error
propagated along existing connection weights; recent membrane drive supplied
a near-threshold eligibility factor for changing local contacts. This
simulator-specific voltage-surrogate learner is not the current
`SpikingBrain` architecture.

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

Each rule gets a fresh brain, 8,192 rewards and the same held-out pairs. The default 128-pair pool balances the four match patterns. At Levels 4 and 5 that gives one gate three times as many correct openings as the other. A policy that always chooses the majority gate scores 384/512 overall and 50% in gate-balanced accuracy, the mean of the two gates' individual recall rates. `--balance-gates` samples the correct gate uniformly during practice and leaves the held-out probes intact.

| Practice condition | Level 4 AND | Level 5 OR | Level 6 XOR |
| --- | ---: | ---: | ---: |
| Raw traits, 128 pairs | 343/512 · 53.8% | 373/512 · 57.4% | 258/512 · 50.4% |
| Raw traits, 128 pairs, gate-balanced practice | 352/512 · 53.1% | 372/512 · 57.3% | 265/512 · 51.8% |
| Raw traits, 4,096 pairs | 512/512 · 100% | 506/512 · 97.7% | 257/512 · 50.2% |
| Supplied comparison cues, 128 pairs | 510/512 · 99.2% | 509/512 · 98.8% | 493/512 · 96.3% |

The percentages are gate-balanced accuracy in the archived runs. With 4,096
raw pairs, reversing traveler order gave 512/512 for AND, 505/512 for OR and
262/512 for XOR. Four fresh seeds with the same budget and pair pool gave
252/256 for AND, 253/256 for OR and 136/256 for XOR. The removed
comparison-cue control supplied derived relations; the current CLI has no
such option. These archived results do not establish how the current brain
represents raw pairs.

### Train the same brain through Levels 4, 5 and 6

The curriculum spends 8,192 trials on AND, 8,192 on OR and 16,384 on XOR. The control spends all 32,768 trials on XOR. Both schedules use the same pair sequence, initial connections and held-out XOR pairs. The curriculum keeps its weights between levels. The simulator changes which outcomes earn reward and supplies no rule label or comparison features.

| Training schedule | Held-out XOR | Held-out XOR with traveler order reversed |
| --- | ---: | ---: |
| XOR only | 200/256 | 191/256 |
| AND, then OR, then XOR | 233/256 | 225/256 |

The historical curriculum improved the archived SpikingChoice score on its
four seeds. It tested rule changes on the same hidden traits and traveler
vocabulary; it did not test transfer to new hidden traits. It is not evidence
about the current `SpikingBrain` learner.

### Learn by watching

The archived observer saw raw traits and the gate the demonstrator tried.
Historical SpikingChoice directly credited that observed gate; the current
watch path instead encodes the action and outcome as sensory observations.

With `--watch expert`, the simulator demonstrates an accepted choice and the learner imitates the visible action. The learner receives no outcome signal. With `--watch explorer`, a seeded actor picks a gate randomly and the learner observes whether that attempt was accepted or rejected. With `--watch imitation-control`, the learner sees that same random actor's choices and copies them without seeing the outcomes. Omitting `--watch` runs the direct-interaction baseline. All conditions use the same practice sequence, architecture, budget and held-out pairs.

| Practice mode | Level 4 AND | Level 5 OR | Level 6 XOR after curriculum |
| --- | ---: | ---: | ---: |
| Learner acts and receives feedback | 252/256 | 253/256 | 233/256 |
| Watch an expert's actions | 252/256 | 253/256 | 230/256 |
| Watch random actions and outcomes | 252/256 | 253/256 | 223/256 |
| Copy the same random actions | 150/256 | 102/256 | 127/256 |

The random-imitation control's archived gate-balanced accuracy was 49.5%,
48.4% and 49.6%. The raw scores on AND and OR reflect differences in how
often each gate was correct. The old result was consistent with transfer to
new pairs after observed-action training, but the removed learner used direct
motor credit. The current observation-only watch path has not reproduced
that result.

#### Watch an expert who sometimes gets rejected

The demonstrator flips its correct gate choice with 25% probability. With `--watch fallible`, the learner sees the acceptance or rejection. Replace it with `--watch fallible-imitation` to show the exact same actions and hide the outcomes. Both tests use the same budgets as above and the learner makes no training attempts.

| Visible part of the demonstration | Relational AND | Relational OR | Relational XOR after curriculum |
| --- | ---: | ---: | ---: |
| Action and outcome | 252/256 | 253/256 | 229/256 |
| Action alone | 194/256 | 172/256 | 134/256 |

Across these runs the expert made 8,221 mistakes in 32,768 demonstrations for each of AND and OR, and 32,805 in 131,072 for the XOR curriculum. Reversing the held-out XOR pairs yielded 234/256 with visible outcomes and 136/256 with action-only imitation. This experiment uses spiking reward credit. The historical [watched dungeon route](../GAMES.md#compose-a-dungeon-route-from-watched-clips) used prototype readout and route-planning scaffolding that has since been removed.

#### Watch a demonstrator who always gets rejected

With `--watch dunce`, the learner sees a rejection on every demonstration. With `--watch dunce-imitation`, it copies the identical choices without seeing the rejections. No learner gate attempts occur during practice.

| Visible part of the demonstration | Relational AND | Relational OR | Relational XOR after curriculum |
| --- | ---: | ---: | ---: |
| Action and rejection | 252/256 | 253/256 | 219/256 |
| Action alone | 0/256 | 0/256 | 29/256 |

Every watched attempt was rejected, including all 131,072 attempts in the four-seed XOR curriculum. On reversed held-out XOR pairs the outcome observer scored 230/256 and the copying control scored 31/256. Because the gates are complementary, a failure supplies information about the only alternative. The [three-gate experiment](../GAMES.md#learn-which-gates-to-avoid-from-rejections-alone) also tests what happens when one observed failure leaves two possible choices.

### More varied raw pair experience

All three conditions see raw traits, have the same reward budget, and face the same held-out pairs. The larger pool adds new practice pairs to the original pool without changing the probe set.

| Circuit and practice pool | On held-out pairs | Held-out pairs reversed |
| --- | ---: | ---: |
| One intermediate layer, 128 practice pairs | 128/256 | 129/256 |
| One intermediate layer, 4,096 practice pairs | 192/256 | 185/256 |
| Two intermediate layers, 4,096 practice pairs | 133/256 | 138/256 |

In the archived circuit, more varied experience improved scores for the
one-layer condition, while the two-layer variant performed worse at the same
budget. These results came from the removed learner and are not current
transfer evidence. They did not identify whether intermediate neurons learned
comparison responses.

## Historical table baseline results

The removed non-neural baseline searched zero-, one-, and two-input truth tables
and statistically selected inputs. It also computed pairwise difference bits
and built a spiking readout of externally selected cases. These historical
results are not reproducible from this branch and do not demonstrate neural
rule discovery.

| Level and rule | After 16 practice visits | After 32 | At final checkpoint | One-input control at final checkpoint |
| --- | ---: | ---: | ---: | ---: |
| 1 · Single | 512/512 | 512/512 | 512/512 | 512/512 |
| 2 · AND | 192/256 | 256/256 | 256/256 | 197/256 |
| 2 · OR | 192/256 | 251/256 | 256/256 | 198/256 |
| 3 · XOR | 139/256 | 256/256 | 256/256 | 117/256 |
| 3 · XNOR | 149/256 | 256/256 | 256/256 | 140/256 |
| 6 · Relational XOR | 256/512 | 512/512 | 512/512 | 253/512 |

The final checkpoint is 64 practice visits for Levels 2 and 3 and 128 for Level 1 and the pair levels. At Level 6, the two-input table control using individual traits scored 246/512. With the comparisons available, it chose the correct gate in 512/512 held-out pairs and in 512/512 when traveler order was reversed.
