# Potential experiments

These are hypotheses to test against the [current failure modes](FAILURE_MODES.md). Record completed protocols, results and limitations in [EXPERIMENTS.md](EXPERIMENTS.md). Use matched experience and time budgets, frozen probes, independent seeds and causal interventions where practical. Keep interventions in the experiment harness and use ordinary observations, actions, time and outcome feedback for training.

## Working memory

1. **Learned release gate.** Start with the existing sensory hold cells and replace fixed post-action clearing in an opt-in condition with activity from plastic inhibitory circuitry. Use the same brain for delayed report and detour. Compare with fixed clearing, no clearing and a longer fixed hold. Measure cue survival across intermediate moves, stale cue carryover after reporting and frozen scores per goal. Include a detour control with a continuously visible cue to estimate the separate difficulty of route acquisition. A [prefrontal–basal ganglia gating model](https://pubmed.ncbi.nlm.nih.gov/16378516/) motivates separate control of storage and release.

   The [first release pilot](EXPERIMENTS.md#learned-working-memory-release) established a causal gate effect in two seeds on a focused single-move probe. The follow-up compared delayed and visible cues under matched TD learning to isolate the effects of multi-step credit and cue availability on detour.

   Test whether the same learned gate keeps a cue through unfamiliar numbers of intervening movements. Compare training with one move and with one to three moves, include probes beyond the hold window, and measure cue persistence and stale activity alongside frozen release lesions. If sparse terminal rewards still prevent detour acquisition, compare standard starts with uniformly sampled reachable starts during training and use the original start for both frozen evaluations.

   If memory expires during sustained keep decisions, test a subthreshold keep pulse that refreshes only cells already firing through a self-contact. Compare with a longer fixed hold and a frozen lesion to the refresh output. Match elapsed time between repeated moves and a quiet delay to isolate the effect of repeated keep pulses.

   On frozen copies, assign the keep and release spikes at the appropriate decisions to distinguish gate selection from downstream report readout. For detour, give the ordinary start more time during training and retain the original five-move frozen budget to test whether extra exploratory successes transfer to direct routes.

   If an assigned gate leaves the report readout unreliable, replace part of paired practice with a visible-card warm-up. Match the number of rewarded episodes and measure whether the simpler experience improves later performance across moves.

   If a learner acquires both detour routes with the cue visible, probe it immediately with a brief cue. Then branch the same trained brain into continued visible practice and brief-cue practice. Compare both at the standard five-move limit, with and without decision-driven refresh, to test whether route acquisition transfers to memory-guided use.

   Replicate any positive route result on fresh seeds. On successful frozen copies, silence the release output to test its contribution to behavior, and silence brief-cue hold-cell readouts to test whether the route depends on the retained cue. If visibility is still required, trace cue-cell firing and test a brief cue with release silenced to see whether preventing early release recovers the route.

   Completed tests cover [multiple moves](EXPERIMENTS.md#release-across-unfamiliar-numbers-of-moves), [the causal refresh probe](EXPERIMENTS.md#working-memory-refresh-during-decisions) and [detour credit and transfer](EXPERIMENTS.md#detour-with-matched-credit-and-cue-visibility). The remaining gap is retaining a goal cue while releasing other observations, which belongs to the selective loading and revision experiment below.

2. **Selective loading and revision.** Once release is measurable, give the brain a brief cue alongside equally wired distractors and sometimes a later conflicting cue. Compare retention of the original cue with flexible replacement across changes in cue reliability. Use balanced cue identities and reversed relevance, and lesion the gate on frozen copies.

   Compare the global gate with an independent keep-or-release competition for each active sensory hold. Let bounded context contacts form from coactive relays and teach them through the existing reward rule. In a two-card probe, randomly signal which slot is being emptied while the other still holds a card. Score both report accuracy and whether the original two hold cells actually separate. Compare with fixed hold, the global gate and frozen release lesions. Use a replacement card and standard detour as transfer checks.

   From identical frozen states, switch the empty-slot signal with the cards held fixed to distinguish contextual choice from fixed release preferences. Compare bounded gate noise with Gumbel noise so a learned preference cannot eliminate the alternative from exploration entirely.

   Test a matched-budget warm-up on delayed single-card reports. Each slot and color appears equally often. This gives the readout a chance to learn what an isolated held card means before scalar outcomes have to train the readout and the gate together.

   Replicate positive paired-signal results on fresh seeds, including with release outputs silenced. Hold out one opposite-color pair during training to test whether gating transfers to a new combination of familiar cards. Compare the better exploration rule on brief-cue detour, with and without local keep refresh.

   For replacement, ask about the retained and updated cards in separate probes from the same frozen state. Use only genuinely changed cards in the paired probe. Measure whether both answers are correct and whether both valid holds coexist while the stale cue is silent.

   Replicate visible-to-brief transfer in detour with fresh seeds. On a successful frozen brain, compare paired probes and continuous episodes, trace release of other holds, and silence only the initial goal cue's hold-cell outputs to test their contribution.

   Compare continuous detour with short and long quiet gaps between episodes to distinguish transient carryover from a policy that depends on the training snapshot. Advance time through the ordinary interface and keep the five-move limit.

   The [local release results](EXPERIMENTS.md#independent-release-of-active-working-memories) establish context-dependent selection and replacement on some trained combinations. The brief-cue detour result held on one frozen brain, with causal contributions from both the goal hold and local release. Generalization to the held-out card combination and replication on fresh detour seeds remain open.

3. **Activity-silent retention.** Test whether the existing short-term facilitation can hold information between bursts, using a neutral observation to reactivate it. Compare with rate- and time-matched persistent firing, and lesion facilitation on frozen copies. Measure recall across unfamiliar delays and distracting events. [Synaptic working-memory model](https://pubmed.ncbi.nlm.nih.gov/18339943/)

## Sensory prediction and replay

4. **Sensory and motor convergence.** Compare the current randomly connected fast pool with a fixed-budget population that receives concurrent sensory activity and efference copies. Use observed outcomes to teach local contacts. In the tone task match action/delay coverage, score before revealing the next tone, and control for current-tone carryover and outcomes predictable from action alone. Compare with the efference-copy path lesioned. [Cerebellar sensory prediction](https://www.nature.com/articles/s41467-024-48376-0)
5. **Prediction of a stalled action.** Once the predictor passes the tone controls, test whether a missing predicted observation can change subsequent choices in both dungeon and detour. Compare against reward TD shortfalls, matched exploration and a frozen sensory-prediction lesion. Score route retention as well as repeated moves.
6. **Replay fidelity before replay-assisted consolidation.** Measure whether quiet bursts reproduce learned sequence order above a control that shuffles order while preserving activity. Compare replay on/off at equal quiet time. If order survives, test whether reactivation can stabilize locally tagged contacts while preserving the waking gate against unsupported sensory associations. Measure retention after conflicting training and false recall from partial cues. [Hippocampal ripple disruption study](https://pubmed.ncbi.nlm.nih.gov/19749750/)

## Representations and retention

7. **Sparse competitive assemblies.** Compare the current pairwise growth with a small population that learns combinations of sensory and retained activity under local inhibition. Match neurons and contacts. Look for improved separation of overlapping report masks and dungeon contexts, with an assembly lesion to test whether the learned readout actually uses them. [Hippocampal pattern separation](https://pubmed.ncbi.nlm.nih.gov/17303747/) · [Cortical mixed selectivity](https://www.nature.com/articles/nature12160)
8. **Ablate and budget-match dungeon conjunctions.** Lesion shortfall-grown cells on frozen copies to test whether courtyard success still depends on them. Retrain with equal cell budgets for uniform and attention-weighted growth, then measure both courtyard retention and blue-key acquisition. Use fresh seeds alongside the original pilot.
9. **Compositional report and relational transfer.** Add a separate report probe with reusable outputs, such as independent motor choices for reporting each light. Train each output under both values, then withhold combinations and test them frozen. For relational transfer, reuse familiar raw traits in unfamiliar pairs. Keep the existing 16-action label task as a comparison.
10. **Measure lifetime interference.** Compare interleaved and blocked practice across the same environments at equal exposure. Probe acquisition and retention before switching, immediately after switching and after rest. Use matched copies to distinguish temporary activity interference from changes in learned synaptic weights. Probe context-dependent recall with an observable context cue and compare with unannounced reversals.
11. **Local structural turnover.** Limit candidate contacts per cell and compare replacing weak, repeatedly unused contacts with retiring entire sensory channels. Record peak memory, tick throughput, candidate counts, rare-cue recall and later relearning. Include a fixed-budget network with turnover disabled to isolate the effect of rewiring.

## Exploration and transfer

12. **Resample neglected actions.** Test a decaying, local action-recency or uncertainty trace that occasionally makes poorly sampled actions competitive even when reward surprise is low. Compare with action noise at a matched exploration budget. Measure the time to sample a newly safe food, cumulative cost and savings under both short seasons and stationary conditions. [Noradrenergic regulation of behavioral variability](https://pubmed.ncbi.nlm.nih.gov/25259917/)

   **Handoff: pilot complete, next mechanism open.** The opt-in motor-level
   action-recency trace and matched protocol are implemented and recorded in
   [EXPERIMENTS.md](EXPERIMENTS.md#neglected-action-resampling-with-a-decaying-motor-trace).
   It made neglected actions competitive, but did not beat the standard policy.
   At 60 days, recency and broad noise were exploration-budget matched at
   0.168 and 0.167 non-greedy choices; recency was nevertheless later and
   costlier at the first safe meal. The mechanism remains opt-in.

   The ablations show that selection itself does not use reward, prediction or
   replay, but useful persistence depends on the fast reward component. The
   short-term system is the important additional dependency: its recurrent
   synaptic dynamics weaken dominant action drives enough for recency to
   matter. Replay and prediction did not reproduce that effect. The main
   limitation is that traces live on global motor neurons, so an exploration
   pulse for `eat` is reused across every species rather than tied to the
   sensory state that generated the sampling decision. During the first
   switch, 7.33 of recency's 12.83 toxic meals per season were non-greedy.

   Continue with a **sensory-state-local action trace**: store decaying
   action-recency on the active sensory-to-motor interaction rather than only
   on the motor neuron. Keep the feature encoding generic; do not inspect
   species identity, hidden season, safety or expected reward. Compare:
   (1) current standard noise, (2) broad noise, (3) global motor recency, and
   (4) sensory-local recency. Match the measured non-greedy decision rate,
   first with short-term + fast reward as used in the pilot, then with frozen
   trace/readout ablations. Required measures are first newly safe meal,
   cumulative pre-sampling cost, safe/toxic meals after the switch, early
   first-exposure and return scores, and stationary-sequence cost. A result
   is not a success merely because safe food is sampled sooner: toxic sampling
   and stationary performance must also be reported. Reproduce the current
   baseline with the commands in the experiment record before changing the
   trace.
13. **Observation-only transfer in the integrated brain.** Repeat aligned, mismatched and no-demonstration conditions using the reward-enabled growing brain and multiple seeds. Present witnessed actions and results as observations, with no direct motor credit. Score before target practice and through matched early learning curves. If there is an advantage, test whether it survives removal of incidental shared marks and transfers to independent inspection.
14. **Active inspection on unfamiliar layouts.** Compare the learner with equal-view random and fixed-view policies on trained and held-out layouts. Alter which freely observable view is informative, while balancing key identities across views. Separately score information sought and subsequent key choice.
15. **Unfamiliar stimuli the frozen brain can register.** Alongside entirely new sensory tokens, test novel scenery assembled from channels the brain encountered in unrelated activities. Compare with explicit omission and matched familiar clutter. Record which channels actually produced spikes to distinguish tolerating a distractor from omitting it in the frozen encoder.

## Simulation time

16. **Event-driven spike timing.** Replace the synchronous tick with spikes delivered as timestamped events along synapses, with per-contact conduction delays, and decay membrane, adaptation and synaptic traces analytically between events. First make the existing tick engine skip quiet ticks by updating decaying state lazily; check that this exactly reproduces saved traces and frozen scores and measure how much idle time it saves. Then, as a separate opt-in architecture, test continuous timing with heterogeneous delays. Synchronous motor and gate competition becomes lateral inhibition, and per-tick noise and replay currents become event processes. Compare matched experience and wall-clock budgets on timing-sensitive tasks (delayed report, temporal order, sequence replay) and on tasks without a timing component, with several seeds, frozen probes and a zero-delay control. The hypothesis is that precise relative spike timing and delay diversity provide a general temporal code that synchronous ticks cannot express, not just a speed-up. [Polychronization](https://pubmed.ncbi.nlm.nih.gov/16378515/)

17. **Minimal sufficient architecture and mechanism interference.** Test whether individually useful mechanisms interfere when combined, and whether a smaller architecture can acquire and retain capability more reliably. Screen independent omissions and selected pairs, then replicate promising interactions at longer training budgets and across tasks. Match experience and network growth where practical; separate frozen lesions from independently trained brains. Measure acquisition, retention, adaptation, transfer and cost. The initial screen found noisy pairwise effects; six-seed memory controls supported sensory memory's causal contribution to delayed reporting, while a three-seed seasonal screen found reward important for safe/toxic discrimination and no consistent replay effect. These results do not establish a minimal architecture.

18. **Eligibility-tagged homeostasis and self-interleaved learning.** First measure sequential interference with long exposure and blockwise frozen probes: train A, then a conflicting B that reuses A's sensory and motor channels under a visible context, then unfamiliar C/D. Require independent A/B acquisition controls, both task orders, interleaved exposure as a positive control, and multiple seeds. Test synapse-local inertia based on existing stable credit, with separate controls for symmetric damping, LTD-biased protection, eligibility/reward capture, slow labile relaxation, and prediction-error-gated reconsolidation. The mechanism must retain earlier skills without preventing later learning or correction after a genuinely surprising error. Then test whether the brain can generate its own interleaving: let partial sensory overlap or an internal prediction error recruit a previously learned recurrent pattern, and let internal neural activity decide when to rehearse it. Do not feed the environment's task identity, request a particular memory, or supply an old action sequence. Compare against quiet-time spontaneous replay, replay ablation, and externally interleaved positive controls, while logging internally reactivated populations and skill retention. The current periodic noise-driven replay is a starting point, not evidence of similarity-triggered recall.
