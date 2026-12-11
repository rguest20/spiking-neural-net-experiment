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

19. **Cross-game stability and adaptation.** Compare symmetric inertia, temporal context and the uncertainty pause in dungeon navigation, delayed doors, signaling and seasonal foraging. Probe the old and new rules on a frozen learner after each dungeon lock switch, and test the fixed-lock wrong-key starts separately against continued mixed starts. Match seeds and observations across conditions and check early and final acquisition alongside retention before changing the reward-learning defaults.

    **Screen complete; mechanisms remain opt-in.** The follow-up separated
    global reward-EMA competence gating, outcome-timed uncertainty updates,
    and temporal-context gating of motor plasticity while preserving sharp
    readout gating. The all-mechanisms condition did not retain a familiar red
    dungeon policy after blue training. Cued foraging improved in aggregate,
    while uncued foraging and delayed-door adaptation declined. See the
    matched six-seed protocols and scores in
    [EXPERIMENTS.md](EXPERIMENTS.md#competence-gated-inertia-event-uncertainty-and-plasticity-only-context-gating).
    The dungeon probe now includes both familiar and unfamiliar observations;
    the earlier unfamiliar-only probe could not measure red retention because
    it scored zero immediately after red acquisition too.

    The next useful experiment should address selectivity rather than increase
    the protection coefficient: separate motor from critic inertia, and
    distinguish expected early failure from unexpected change using only
    recent observed outcomes. Measure whether the pause is suppressing stable
    writes during ordinary exploration. For context protection, compare the
    current `TemporalContext::gain` plasticity multiplier with a similarity
    gated update on anchored contacts and unattenuated updates on unanchored
    contacts, holding readout gating fixed. Evaluate familiar retention,
    unfamiliar generalization and adaptation together. Do not make any of
    these mechanisms default until the tradeoff replicates on fresh seeds.

    Follow up on the acquisition loss by testing motor and critic inertia separately. The first outcome-gated inertia screen preserved a little more of the old signaling mapping, but reduced revised-rule performance, and it did not restore initial dungeon acquisition. Test smaller protection ceilings and faster versus slower local outcome estimates. Match exposure to the synthetic retention and dungeon experiments. For the dungeon, independently train both locks and compare visible and hidden context cues under the same rules and budgets.

    Test synapse-local metaplasticity with temporal context and the uncertainty pause enabled together. Start each contact with zero protection. Increase protection gradually when repeated outcomes support an eligibility-tagged association. Use the direction of the reward evidence so consistent failures cannot build protection through low variance alone. Associate protection with the sensory context present when this evidence accumulates. Slow changes to the stable component, while allowing fast and labile updates at their usual rates. In the matching context, sustained contradictory outcomes should relax protection after the initial uncertainty pause. Check this explicitly on visible context switches and unannounced reversals. Compare against zero inertia and fixed inertia with the same paired gates, and score acquisition, retention and corrective learning on both the synthetic task and the dungeon. [Synaptic metaplasticity](https://pubmed.ncbi.nlm.nih.gov/15721245/)

    Compare the current mixed TD and outcome error averages with separate outcome and intermediate-transition averages. Measure pause activity at a rule switch and during steady failure. Preserve zero-valued outcomes when they carry evidence, and verify that the game supplies only its ordinary feedback. In a separate control, vary how prediction errors affect the plasticity of anchored contacts, while holding their readout fixed. Check whether sustained contradictory outcomes can release a previously useful association without erasing it after one surprising event. Compare visible rule cues, an unannounced reversal within a visible context, and a hidden regime that can be inferred only from recent outcomes. [Expected and unexpected uncertainty](https://doi.org/10.1016/j.neuron.2005.04.026)

20. **Systems-level competition after a rule switch.** The post-blue trace, replay/inhibitory screen, and follow-up stable-protection/frustration screen are recorded in [EXPERIMENTS.md](EXPERIMENTS.md#post-blue-route-trace-endogenous-replay-and-inhibitory-readout). Red recall failed even when red had been acquired: from the hallway with a blue key, the frozen policy changed from backtracking for red to repeatedly unlocking the red door; the critic stayed positive while the relative motor ranking shifted. Quiet-time endogenous replay, sensory-linked inhibition, context-protected stable motor contacts and generic frustration-driven conjunction growth did not restore red in the small matched screens. Stable protection prevented the measured west-contact stable-weight decline but blue-trained unlock drive still won. The hidden lock rule is absent from the sensory input, so there is no red-door feature for a conjunction to bind.

    Continue with a general, internally generated route-replay mechanism that can reactivate older sequence activity without receiving task identity, environment state or a requested route. Compare it against the current replay circuit and an equal quiet-time replay-disabled control. Record replayed source populations and whether reactivation includes earlier and recent activity, alongside frozen red/blue scores. For inhibition, compare the current sensory interneurons with local context-linked inhibitory competition that scales with active excitatory motor drive. Keep an associative no-inhibition control, use the same sensory/action/reward interface, and measure per-action inhibitory current to verify that inhibition changes the action ranking before claiming retention. Do not provide an explicit `No-Key` rule to the learner; all inhibitory context must emerge from ordinary sensory relay activity.
21. **State-specific failed-action working memory under sensory variation.** The explicit hash-keyed D2-like brake and one-decision failure jitter are implemented and screened in [EXPERIMENTS.md](EXPERIMENTS.md#state-specific-failed-action-brake-and-phasic-jitter). The combined setting improved initial dungeon acquisition on six seeds but did not recover red after blue. Exact receptor-set hashes failed to match because scenery changed between repeated hallway observations; brake-only also reduced red acquisition. Delayed doors were unchanged because each trial has one action and explicitly resets the transient map; uncued-foraging effects were mixed. Keep this external working-memory scaffold opt-in and do not describe it as neural working memory.

    The next screen replaced the hash with transient synaptic depression and
    enabled TD comparisons in frozen probes. Gain 3.5 recovered 12/180 Red wins
    after Blue, all from seed 29. The local brake survives changes in clutter
    and can also affect distinct states that share active contacts. Score the
    same trained checkpoint with and without the brake during evaluation to
    measure how much recovery comes from decision-time inhibition. Compare
    negative TD errors with observed negative outcomes and score repeated
    actions that receive no explicit failure. See the
    [synaptic depression screen](EXPERIMENTS.md#synaptic-failed-action-depression-with-frozen-td-comparisons).

    On twelve fresh seeds, the combined setting improved dungeon acquisition
    and recovered only 3/360 Red probes after Blue, all on seed 111. Brake only
    recovered 2/360 on seed 108. Delayed doors retained more old responses at
    the cost of revised ones, and both foraging versions lost total reward.
    The [fresh-seed screen](EXPERIMENTS.md#synaptic-brake-replication-on-fresh-seeds-and-other-games)
    also found an interaction with ordinary fast reward credit in delayed
    doors.

    Giving the brake independent synaptic storage restored delayed-door
    adaptation and partially recovered foraging. It also reduced the prior
    dungeon acquisition gain and returned post-Blue recovery to zero.
    The seed 101 and 108 courtyard traces were identical at per-contact
    ceilings of 1.5 and 4.0. Observable stall feedback changed both routes
    and led to treasure for seed 101. See the
    [independent brake screen](EXPERIMENTS.md#independent-synaptic-failure-brake-with-a-40-ceiling).

    An exact receptor comparison generated an endogenous shortfall on repeated
    inputs without stall rewards. Under random scenery it rarely fired. Brake
    alone recovered 1/360 Red probes after Blue and the combined arm recovered
    none. See the [terminal-only screen](EXPERIMENTS.md#endogenous-stall-detection-from-exact-receptor-matches).

22. **Use action-contingent sensory change for stall detection.** The matched
    factorial comparison found that a 0.78 overlap cutoff removes the earlier
    Red-after-Blue gain, while clearing stall state at trial outcomes reduces
    foraging reward. See the
    [isolated results](EXPERIMENTS.md#trial-boundary-clearing-and-a-078-sensory-overlap-threshold).
    Test a general sensorimotor mechanism that relates each chosen action to
    the next sensory change, and brakes only when repeated action-state pairs
    produce no meaningful change. Keep reward and terminal feedback as
    ordinary inputs; do not identify rooms, species, or whether an action is
    “correct” outside the neural architecture. Compare against no brake and
    receptor-overlap-only controls, and measure valid transitions, repeated
    no-op behavior, dungeon transfer and foraging reward on matched seeds.

23. **Precision-weighted, conjunctive forward models for covert lookahead.**
    The [VTE screen](EXPERIMENTS.md#action-conditioned-forward-synapses-and-covert-vte-lookahead)
    found that additive forward synapses predict action-independent features
    well. However, they cannot express state × action outcomes, and
    unpredictable scenery flattens the predicted-change term. Test three
    general changes on matched seeds:
    - Route efference copies through conjunctive feature × action cells
      grown on forward prediction error.
    - Weight each feature's contribution to the change term by a locally
      learned predictability trace. Weighting should come from the
      feature's own past prediction error, not from its name.
    - Replace the weight-readout rollout with a spike-propagated covert
      rollout through suppressed motors.

    Compare these with no-VTE, value-only and change-only arms. Lesion the
    forward population on frozen copies. Measure post-Blue Red recovery,
    repeated no-op actions, cued foraging and Signaling adaptation.

    *Partly tested (#23).* Sparse (feature, efference) conjunctions and
    error-variance precision were added as synaptic tables, not as grown
    cells. Precision separated structural features (≈0.85–1.0) from scenery
    (≈0.3–0.6), and stalled courtyard actions now predict little change.
    Dungeon acquisition fell rather than improved, and the post-Blue recovery
    was not reproduced ([results](EXPERIMENTS.md#23-conjunctive-forward-synapses-predictability-precision-and-episode-boundaries)).
    Remaining open: grown conjunctive cells, a spike-propagated rollout,
    forward-model lesions, and a covert bias scaled relative to the habit
    drive rather than by fixed gains.


24. **Habit/lookahead arbitration that keeps the policy active.** The
    [generalization tournament](EXPERIMENTS.md#generalization-tournament-and-vte-habit-arbitration)
    found that `vte_habit_attenuation` stops exploration. Scaling habitual
    drive by (1 − a) whenever the pause, shortfall or brake is active pushes
    every motor below threshold, so most training episodes end with no action.
    The trigger is active on 60–90% of early decisions. Test two general
    replacements:
    - A contrast-preserving arbitration that compresses differences in
      habitual drive around their mean, keeping total motor excitation.
    - A trigger based on surprise relative to the learner's own running
      failure rate.

    Compare at matched quiet-decision rates and against brake + jitter, the
    tournament's best general arm. Score all eight tournament metrics, not
    only dungeon retention.

    *Status:* the contrast-preserving, reliability-gated referee
    (`configs/vte_referee.toml`) is implemented. On 12 seeds it raises Red after
    Blue from 10/360 to 58/360 with no loss on the other tournament metrics
    ([results](EXPERIMENTS.md#promoted-default-and-the-reliability-gated-vte-referee)).
    It still has no quiet episodes. Still open:
    - The trigger is active on 85–91% of training decisions, because residual
      brakes are nearly always present. Test a brake-magnitude or
      running-failure-rate-relative trigger.
    - After a rule switch the forward model keeps predicting the stale outcome.
      Test faster forward-model revision on surprise, for example
      uncertainty-gated forward learning rates.
    - Compare against a learned arbitration circuit.

25. **Suppress stale covert efficacy with local failure brakes.** Discount
    predicted state change by the summed active motor brake, normalised by
    `failed_action_brake`, without changing learned forward synapses or predicted
    value. Trigger habit uncertainty only when an individual active contact has
    `failure_brake > 0.25` or stable writes are paused. Compare
    `integrated_default` and `vte_referee` on the unchanged 12-seed confirmation
    panel, with frozen Seed 29/101 hallway traces and training arbitration duty
    cycles. This tests immediate failure-sensitive arbitration, not learned
    rule inference; the existing synaptic-table forward readout remains scaffolding.

    *Tested, negative (#25).* Training arbitration duty fell to 24.6% / 18.4%
    for Seeds 29 / 101, but Red after Blue fell from the previous referee's
    58/360 to 1/360 (integrated default: 10/360). The six non-dungeon metrics
    stayed bit-identical. Individual hallway brakes were too small to engage
    the new threshold; clutter also hid the first failed unlock from the stall
    detector. See [results](EXPERIMENTS.md#25-brake-discounted-covert-change-and-thresholded-habit-uncertainty).
    Follow-ups: separate discount-only and threshold-only matched controls;
    compare a contact-count-normalised or aggregate-brake uncertainty signal;
    investigate general sensory-noise tolerance in stall detection. These are
    proposals, not changes made in this experiment.

26. **Spiking motor-conflict monitor.** Replace the individual-contact brake
    threshold with one fixed coincidence-sensitive conflict cell per action
    group. Each nonnegative post-brake drive supplies `0.60 * drive / leader`;
    threshold 1.0, no membrane retention or refractory interval. Its spike (or
    the existing stable-write pause) gates the reliability-weighted referee.
    Retain the brake discount of covert change. Compare the unchanged 12-seed
    confirmation panel and frozen Seed 29/101 hallway probes, recording spikes,
    coincidence drive, α and training duty cycles. The monitor is spiking;
    normalisation, fixed input gain and the referee remain engineered circuitry,
    not evidence of learned conflict detection or ACC equivalence.

    *Tested (#26).* Post-Blue Red recovery is 36/360 across eight seeds, versus
    10/360 for integrated default, 1/360 for the individual-contact threshold,
    and 58/360 for the original residual-brake referee. The six other metrics
    remain bit-identical, but Red acquisition drops to 270/360. Conflict spikes
    occur on every training choice in Seeds 29/101, with α active on all but
    their first choice: this monitor does not achieve selective conflict timing.
    See [results](EXPERIMENTS.md#26-spiking-motor-conflict-cell).
    Next: a matched scalar-gate control and general population-size-aware
    inhibitory competition, tested across action-group sizes. Do not infer a
    learned ACC-like capability from the fixed cell and gain.

27. **Top-two motor coincidence and quadratic efficacy suppression.** Supply
    the spiking conflict monitor with only the leader and runner-up's
    nonnegative post-brake drives, using `0.60 * (1 + runner_up / leader)`.
    Retain the zero-input guard, stable-write pause and forward-reliability
    gate. Square the remaining efficacy factor `(1 - brake_inhibition)` in
    the covert change score. Compare the unchanged 12-seed confirmation panel
    and frozen Seed 29/101 hallway probes, including conflict spikes and α
    training duty. Test six-motor clear/competing plans, permutations and ties.
    These fixed readout changes test selectivity and recovery; they do not
    establish learned conflict detection or faster forward-synapse revision.

    *Tested (#27).* Red-after-Blue recovery rises to 64/360 (eight seeds),
    versus 36/360 for #26 and 10/360 for integrated default. Red acquisition
    improves from 270 to 289/360 but remains below default's 340/360. All six
    non-dungeon metrics remain bit-identical. Combined α duty falls from
    approximately 99.998% to 95.03% / 87.09% for Seeds 29 / 101, which remains
    broad rather than selectively timed. Neither hallway trace chooses west
    or reaches treasure, despite west often leading the discounted Δs score.
    See [results](EXPERIMENTS.md#27-top-two-conflict-coincidence-and-quadratic-change-discount).
    Follow-ups: separate top-two-only and quadratic-only controls; measure
    pause-override persistence and the relative contributions of residual habit,
    predicted value and change during frozen probes. These are diagnostic
    proposals; no further controller or learning changes are implemented.

28. **Saturating conductance for the top-two conflict inputs.** Replace
    leader-normalised coincidence with `min(0.60, 0.40 * leader)` plus
    `min(0.60, 0.40 * runner_up)`, using the same nonnegative post-brake drives.
    Retain the spiking cell, stable-write pause, reliability gate and quadratic
    Δs discount. Verify silence for weak ties and one strong habit, and firing
    for two strong plans. Run the unchanged 12-seed confirmation and Seed
    29/101 duty diagnostics to test whether acquisition approaches default's
    340/360 while maintaining at least #27's 64/360 post-Blue recovery. These
    are experimental targets, not guaranteed consequences of the input law.

    *Tested, targets not met (#28).* Red acquisition rises only from #27's
    289/360 to 296/360 (default: 340/360), while Red-after-Blue recovery falls
    from 64/360 to 33/360. Blue acquisition also falls, from 254 to 246/360.
    Six non-dungeon metrics remain bit-identical. Combined α duty falls to
    81.77% / 65.18% for Seeds 29 / 101, but Blue-phase duty increases to
    90.17% / 94.10%. Both hallway monitors saturate at 1.20 on every turn.
    See [results](EXPERIMENTS.md#28-saturating-conductance-for-conflict-inputs).
    Next diagnostics could examine aggregate motor-drive scale and active
    contact counts alongside pause overrides before proposing another input
    law. No further mechanism or parameter tuning is implemented here.

29. **Amplitude × relative-margin conflict input with spike-only arbitration.**
    Test `min(1.20, 0.40 * (leader + runner_up)) * clamp(runner_up / leader, 0, 1)`,
    with zero input for `leader <= 1e-6`, and remove the stable-write-pause
    override from habit uncertainty. Retain the quadratic Δs brake discount.
    Run the unchanged twelve-seed confirmation plus Seed 29/101 duty counters.
    Predeclared acceptance: full-precision geometric mean >= 0.761, post-Blue
    Red recovery >= 64/360, and no loss on the six non-dungeon metrics relative
    to #27. Otherwise restore #27's top-two ratio gate and pause override,
    its tests, and verify Rust tests plus fresh Seed 29/101 results. The saved
    #27 geometric mean is 0.760782965 (reported rounded as 0.761); use the
    user's explicit 0.761 candidate cutoff without rounding candidate scores.

    *Tested, rejected and rolled back (#29).* The selective candidate achieves
    14/360 post-Blue recovery and geometric mean 0.626206, failing both bars;
    the six non-dungeon metrics remain unchanged. Candidate α duty is 35.42%
    / 29.68% for Seeds 29 / 101, close to conflict-spike duty, but lower duty
    does not preserve recovery. Restored #27's motor code and tests, retained
    quadratic Δs discount, rebuilt the extension and passed 103 Rust tests,
    273 Python tests and 19 recorded regression checks. Fresh Seed 29/101
    diagnostic records exactly reproduce #27, including 7/30 and 0/30 recovery
    and 95.03% / 87.09% α duty. See
    [results](EXPERIMENTS.md#29-amplitude--relative-margin-candidate-and-automatic-rollback).
    The active implementation is #27; no additional refinement is retained.

30. **Precision-gated adaptive theta-sweep control and longer-lived brakes.**
    From the merged #27 checkpoint, test read-only greedy forward sweeps up to
    six steps, using predicted assemblies at activation >= 0.45. Stop at mean
    precision < 0.60, change < 0.12, or value >= 0.35; back up discounted peak
    value with 0.95 per additional step while retaining immediate-action Δs.
    Use brake decay 0.985 and opt-in clearing of brakes on positive reward;
    existing episode boundaries already clear brakes. Keep default depth one
    and reward reset off for legacy compatibility. Run the unchanged twelve-
    seed default/referee confirmation and Seed 29/101 route/depth diagnostics.
    The synapses supply predictions and values; greedy continuation, cutoffs
    and peak backup are explicitly authorised engineered orchestration, not a
    claim of emergent spiking theta sweeps. No environment rules are consulted.

    *Tested (#30).* Recovery rises to 162/360 across all twelve seeds, versus
    #27's 64/360 and default's 10/360. Red acquisition is 341/360 and Blue
    acquisition 254/360. Geometric mean reaches 0.783415, but five non-dungeon
    metrics regress; arithmetic mean is slightly below #27. Seed 29 completes
    its hallway probe at Turn 26; Seed 101 still fails within 32 turns. α duty
    remains high at 88.78% / 94.00%. Neither diagnostic reaches the landmark
    cutoff, though the learned-chain correctness test does. See
    [results](EXPERIMENTS.md#30-precision-gated-adaptive-theta-sweep-and-longer-lived-failure-brakes).
    Retained on the experiment branch. Next: matched depth/decay/reward-reset
    ablations and prediction-calibration diagnostics before attributing gains
    to multi-step prediction or claiming preserved cross-domain performance.

31. **Isolate theta sweep depth from failure-brake decay.** Compare depth 6 /
    decay 0.90 / reward clearing off against depth 1 / decay 0.985 / reward
    clearing on, using the full twelve-seed confirmation and Seed 29/101 route
    probes. Promotion requires bit-identical performance to integrated default
    on all six non-dungeon metrics and Red-after-Blue above #27's 64/360.
    Config-only ablation; interpret the second arm as decay plus reward-clear,
    not decay alone.

    *Tested, not promoted (#31).* Depth 6 / decay 0.90 exactly preserves the
    six non-dungeon metrics but scores 51/360 Red-after-Blue, below #27's
    64/360 bar. Depth 1 / decay 0.985 scores 125/360 while reproducing #30's
    non-dungeon regressions. Both depth-6/decay-0.90 hallway probes fail within
    32 turns. `configs/vte_referee.toml` remains unchanged. See
    [results](EXPERIMENTS.md#31-isolating-theta-depth-from-slow-failure-brake-decay).
    Future work: isolate reward clearing from decay and investigate why the
    sweep score does not overcome the hallway habitual drive.

32. **Stall-modulated failure-brake decay.** Preserve the 0.985 brake decay
    on same-scene observations, with an opt-in extra transition factor so
    overlap < 0.70 moves cross-scene traces toward 0.90. Compare the full
    twelve-seed retention panel with #30 and default. Keep only if the
    geometric mean is >= 0.7834 and sequential retention/foraging recover
    toward default; otherwise restore #30 and rerun tests.

    *Tested, rolled back (#32).* Adaptive decay reached 104/360 Red-after-Blue
    and geo mean 0.756165, below #30's 162/360 and 0.783415. Sequential
    retention and cued foraging recovered partway; uncued foraging regressed
    further. Removed the candidate code/test, restored the #30 preset, rebuilt
    the release extension and passed 111 Rust and 274 Python tests. See
    [results](EXPERIMENTS.md#32-stall-modulated-failure-brake-decay).

33. **Endogenous cue-triggered pattern-completion replay.** Add an opt-in,
    refractory-limited four-tick sensory-clamped burst when consolidated active
    cue contacts coincide with conflict or prediction error. Suppress motors and
    restrict stabilization to already consolidated contacts; expose burst and
    contact counters. Compare the full twelve-seed panel with #30 and trace
    Seed 29/101 phase telemetry. Treat the stable-cue threshold as a hypothesis,
    not a target to tune until bursts occur.

    *Tested, mechanism inactive in scored protocols (#33).* The three-arm
    confirmation exactly matches #30: Red-after-Blue remains 162/360, while
    sequential retention remains 0.907389. Across sequential runs there were
    350,768 checks, 55,506 signal-positive checks, zero familiar checks and zero
    bursts. Seeds 29/101 likewise had thousands of signal checks but no familiar
    checks or bursts in Red or Blue. The focused test can trigger replay after
    explicit stable-contact setup; the full tasks do not meet the familiarity
    condition. See [results](EXPERIMENTS.md#33-endogenous-cue-triggered-pattern-completion-replay).
    Next: diagnose stable-contact visibility in active readout sources before
    changing the trigger criterion.

34. **Maximum-contact familiarity gate for cue-triggered replay.** Replace the
    mean established motor-contact strength in #33 with the maximum strength
    and test whether this lets a consolidated cue pathway trigger replay in the
    full tasks. Require that replay activity remain selective and preserve
    #30's recovery and non-dungeon metrics; report Seed 29/101 burst and α duty.

    *Tested and rejected (#34).* The maximum gate generated 2,521/2,424 bursts
    in the Seed 29/101 traces, with α active on 84.96%/79.73% of training
    steps. Full-panel Red-after-Blue fell to 47/360 and geometric mean to
    0.565105; the six non-dungeon metrics also regressed versus #30. Restored
    #33's mean gate and removed the max-specific test. See
    [results](EXPERIMENTS.md#34-cue-replay-familiarity-from-the-maximum-stable-motor-contact).
    Future investigation should measure why the mean contact is low and test
    a pathway-level neural familiarity signal without triggering on one
    isolated strong synapse.

35. **Held-out workshop switchyard transfer.** Evaluate the frozen `baseline`,
    `biological_64`, `integrated_default` and `vte_referee` TOML presets, plus
    a uniform random action control, on a deterministic four-area crafting
    switchyard. Train 1,536 episodes on ingot, 1,536 on elixir after an
    unannounced contract change, and 384 after returning to ingot. Use 12
    held-out seeds, 30 frozen probes per phase measure and log training wins,
    post-phase transfer/retention, probe solution lengths and resolved preset
    TOML. Keep this on the existing presets without parameter tuning. The
    specification names both a four-room environment and five connected
    locations (including the guild counter); implement every named location
    as an environment node and document the count discrepancy.

    *Tested (#35).* Frozen probes produced 0/360 wins on all measures for all
    four neural presets. `vte_referee` had 18/18,432 Phase A training wins,
    6/18,432 in B and 1/4,608 after return, with no probe wins. Random scored
    10/8/7/6 wins across the four probes, above the nominal zero expectation
    because each episode permits 40 moves. The regime shift is not labeled, but
    the target-associated raw material is observable after pickup, so this
    measures route/workflow transfer after that environmental cue. See
    [results](EXPERIMENTS.md#35-held-out-workshop-switchyard-transfer).
    Future work should diagnose acquisition failure and design a follow-up
    where the product change can only be inferred through outcome feedback.

36. **Endogenous controllable-subgoal dopamine.** Add an opt-in, actor-only
    TD pulse for newly appeared sensory relays that the forward model already
    predicts after the brain's own action (precision ≥ 0.70) and that are
    still rarely experienced. Compare against a matched TD-only control.

    *Tested (#36).* TD alone solved the workshop: 360/278/169/314 of 360,
    against 0/360 for `vte_referee`. Adding the pulse lowered B after B to
    194/360 and the tournament geometric mean to 0.7664, versus 0.7898 for
    TD only and 0.7834 for #30. Pulses mostly rewarded routine room
    re-entries. Precision and rarity are anti-correlated for real milestones.
    See [results](EXPERIMENTS.md#36-endogenous-controllable-subgoal-dopamine).

37. **Promote TD bootstrapping into the referee preset.** Evaluate
    `vte_referee + reward_td` (the #36 control) as a candidate default. Use
    an independent seed set, the full tournament and the workshop, plus an
    ablation that keeps TD but disables lookahead. This checks whether the
    workshop gain needs the forward model at all. Also inspect why 2/12 seeds
    still collapse in workshop phase B.

    *Tested and promoted (#37).* Pooled 24-seed geometric means:
    `vte_referee_td` 0.7891, `vte_referee` 0.7188, `td_brake_no_vte` 0.7126.
    Workshop A after A was 720/720. TD is now set in `vte_referee.toml` and
    `integrated_default.toml`. Lookahead matters only for dungeon retention
    and workshop phase-B transfer. Open questions:
    - why TD lowers signaling revision (0.974 → 0.782);
    - why phase B still collapses on 5 of 24 seeds.
    See [results](EXPERIMENTS.md#37-promoting-td-bootstrapping-into-the-referee-preset).

38. **Surprise-weighted subgoal dopamine.** If subgoal dopamine is revisited,
    gate on the *change* in precision for the transition just taken (local
    learning progress), not on absolute precision × exposure rarity. Pulses
    would then fade once a transition is mastered, rather than continuing to
    reward routine moves. Test with a matched TD-only control and phase-B
    reversal speed as the primary risk metric.

39. **Localise workshop interference at the first divergent action.** In #37,
    five of 24 referee seeds scored 30/30 on both contracts after B. Five
    others scored zero on B. The latter gathered herb in 4,755 B training
    episodes, crafted elixir in 171 and delivered it in 16.

    A diagnostic replay of referee seeds 71, 101 and 203 reproduced their
    recorded frozen A-after-A, B-after-B and A-after-B win counts. At the
    first central-hall decision carrying ore after B, seed 71 went west
    30/30 times. Swapping only ore for herb on a frozen copy with identical
    history, ambient input and decision noise changed all 30 choices to
    south. Seed 101 took the forge route north on 21/30 first choices and
    eventually delivered on all 30. The mean cosine similarity of the two
    cue patterns at this decision was 0.969 for seed 71 and 0.967 for seed
    101. Seed 203 never gathered either ingredient in its post-B probes.
    These selected cases locate behavioural failures. The cue swap affects
    every route from sensory input to action, so it cannot attribute the
    choice to temporal context alone.

    Probe both contracts from frozen copies after each training block in
    matched A→B and B→A schedules. Include single-contract controls at the
    same training budget. Record pickup, first hall choice with material,
    crafting and delivery. Compare the same ore decision before and after B,
    measuring active contacts' context gains and contributions to the
    competing motors. Use a frozen-copy intervention that sets only the
    temporal readout gain to unity to isolate its effect on choice. Track
    acquisition-time plasticity separately.

    If context selectivity limits the choice, test sparse competition among
    sensory context units. If the cue changes the choice but training has
    weakened the old cue-to-motor pathway, test protection of previously
    reinforced contacts during learning from dissimilar input. Select the
    mechanism on diagnostic seeds, then assess both acquisition and retention
    on fresh seeds with matched training and the existing tournament.

    *Tested (#38).* Four seeds received matched single-contract controls and
    both training orders. Single-contract training scored 30/30 on its trained
    route and 0/30 on the alternate route. Mixed training varied strongly by
    seed. Removing temporal anchors on paired frozen copies helped one
    reversed-order probe, from 14/30 to 30/30, and did not reliably restore
    transfer overall. Measured context gains were similar across the two
    material cues. Context gating can affect choices but does not explain the
    full deficit. See [results](EXPERIMENTS.md#38-workshop-transfer-order-and-temporal-anchor-ablation).

    A follow-up within-phase trace (#39) found that weak phases keep reaching
    the material but repeatedly choose the old route. Seed 203 chose north or
    west on 910 of 1,536 herb junctions and south only 22 times, so it crafted
    10 herbs. Seed 101, after the reverse switch, chose south or west 1,180
    times and north only 16 times, crafting 49 ores. Other seeds eventually
    changed their choices and recovered. The trace points to variable policy
    revision and sometimes pickup collapse, but does not reveal the responsible
    synaptic changes. Next, log cue-to-motor weights and learning signals over
    checkpoints before testing a general plasticity mechanism.

40. **Checkpoint cue-to-motor and reward telemetry.** Compare the recovering
    Seed 71 with stalled Seeds 101/203 at phase-switch checkpoints, and trace
    Seed 17's pickup collapse. Separate room/material relay weights,
    conjunction-cell motor drive, temporal-context attenuation, reward pause,
    global competence and TD error before proposing any plasticity change.

    *Tested (#40).* Stalled checkpoints retained a stronger old-route
    conjunction-cell drive and ended with critic value -1.0. Matching
    room/material conjunction cells grew in stalled seeds, so recruitment
    alone did not restore the route. The pause duty fell to 0.05–0.06 in the
    stalled seeds and stayed near 0.21–0.23 in recovering Seed 71 runs. TD
    errors on wrong route choices were small in both groups. Seed 17's
    storeroom critic fell to -1.0 while its holding-none→interact labile
    weight collapsed and other relay input became strongly negative. These
    observations are correlational. See
    [results](EXPERIMENTS.md#40-phase-switch-cue-to-motor-and-reward-telemetry).

41. **Local homeostatic motor competition on workshop reversal.** Compare
    standard `vte_referee_td` with `exploration = "local-homeostatic"` in both
    contract orders, log route and silent decisions, then screen the
    generalization tournament before any preset change.

    *Tested, not promoted (#41).* Phase-B wins improved by 1,178/6,144 in
    ingot→elixir and 1,478/6,144 in elixir→ingot. Seed 17's pickup collapse
    recovered, while Seed 71 developed a severe silent-action collapse in the
    reverse order. Tournament geometric mean increased 0.822→0.839, but
    signaling revision regressed 0.784→0.703 and dungeon Red-after-Blue
    regressed 0.606→0.578. See
    [results](EXPERIMENTS.md#41-local-homeostatic-motor-competition-on-workshop-reversal).

42. **Local homeostatic silence under prolonged reversal.** Trace the per-cue
    motor-inhibition vector and raw motor drives in Seed 71's elixir→ingot
    failure. Test whether local competition suppresses all active motors or
    merely the correct north route, then use a matched exploration-floor
    intervention if that diagnosis supports it. Include Seed 17 as the
    recovered control and preserve tournament checks.

    *Initial zero-sum fix tested (#42).* Centering local motor currents and
    skipping updates on silent decisions passed the unit tests, but Seed 71
    still fell to 2 wins and 50,401 silent decisions in elixir→ingot. The
    tournament geometric mean rose to 0.848, with signaling and dungeon
    retention regressions. The tonic-floor follow-up was tested in #43. It
    reduced Seed 71's silent decisions from 50,401 to 207, but did not restore
    the phase-B route (7 wins). See
    [results](EXPERIMENTS.md#42-mean-preserving-local-homeostatic-motor-inhibition).

43. **Tonic motor floor under strong inhibition.** Add a uniform excitatory
    offset to the active motor menu only when projected drive is below firing
    threshold. Preserve the relative drive differences, keep the option off by
    default, and compare local-homeostatic workshop learning and the
    generalization tournament.

    *Tested (#43).* The first projection missed active synaptic input from
    sources outside the credit-readout vector. Including all active synaptic
    input reduced Seed 71's silence from 50,401 to 3 and raised its phase-B
    wins from 2 to 830. The 12-seed tournament geometric mean improved from
    0.785 to 0.825, with lower sequential speed and signaling adaptation. See
    [results](EXPERIMENTS.md#43-tonic-motor-floor-under-strong-inhibition).

44. **Trace the last silent decisions after tonic drive.** Record each motor's
    projected input, membrane state, refractory state and tick-time spike
    rejection for the three silent decisions remaining in Seed 71's
    elixir→ingot reversal. Establish whether they share one mechanism, then
    verify zero-silence behavior on the four-seed, two-order workshop screen
    before changing the floor again.

45. **Dendritic branch allocation on prediction surprise (#69).** Give reward
    plastic synapses multiple consolidated stable compartments and use a
    brain-wide belief to select among them after negative prediction errors or
    sensory stalls. Test whether compartmental consolidation helps the learner
    retain an earlier policy through a regime switch without changing the
    one-branch control. Compare two and three branches on matched tournament
    seeds, including Foraging and acquisition safeguards.

    *Tested (#69).* Both branch counts raised Red-after-Blue retention and
    geometric mean, while reducing Foraging and Sequential speed; neither met
    the screen gate for confirmation. See
    [results](EXPERIMENTS.md#69-smart-dendritic-branches).

    **Follow-up (#70).** Begin with one active compartment and sprout a second
    only after the primary trace is consolidated above a configured threshold
    and a negative prediction error or sensory stall contradicts it. Test
    whether this delays regime switching until a policy has formed.

72. **Competence-gated coherent dendritic branches** *(tested, not promoted).* Keep #69's global,
    O(1)-per-tick regime belief, but block learning-time branch changes until
    global competence reaches a configurable threshold or another branch has
    already been recruited. Leave frozen recall free to switch toward an
    experienced branch. Compare two and three branch candidates with Foraging
    and Dungeon acquisition safeguards. Three branches improved the four-seed
    geometric mean and Red-after-Blue, but failed the Foraging and Dungeon
    acquisition gates; confirmation was not run. See
    [#72 results](EXPERIMENTS.md#72--competence-gated-coherent-dendritic-branches).

73. **Active-contact regime guard with belief-synced branch readouts** *(tested, not promoted).*
    Replace #72's "secondary branch already recruited" bypass with a local
    mastery check. A learning-time regime switch needs both global competence
    and a currently tagged motor contact with belief-weighted stable strength
    ≥ 0.20, unless the brain already mainly believes a secondary regime. The
    audit found branch consolidation and critic readout already
    belief-correct; only the cached scalars were stale, and they now re-sync
    on regime shifts. Three branches reached a 0.874 four-seed geometric mean
    and 0.775 Red-after-Blue, but Dungeon acquisition (0.842) and cued
    Foraging (97.75) failed the gates; confirmation was not run. A follow-up
    could initialise a newly recruited branch from the belief-weighted readout
    instead of zero, to test whether the persistent acquisition cost comes
    from starting branches empty. See
    [#73 results](EXPERIMENTS.md#73--belief-synced-branch-readouts-and-active-contact-regime-guard).

74. **Warm-started dendritic branch recruitment** *(tested, not promoted).*
    When a branch is first recruited, copy each plastic reward contact's
    pre-shift belief-weighted stable strength into it (opt-in
    `dendritic_warm_start`). Acquisition barely moved (0.854) and
    Red-after-Blue fell (0.692), so the gate failed. Per-panel analysis showed
    Red-after-Red at 30/30 everywhere; the loss is the Blue-phase courtyard
    start, and branches are recruited during stationary Red training.
    Follow-ups: (a) require the *same* contact's surprise to persist across
    several episodes before recruiting (a local, sustained-surprise
    criterion) to stop spurious recruitment in stationary tasks; (b) find out
    why the courtyard route that conflicts with Red does not consolidate on
    the Blue branch. See
    [#74 results](EXPERIMENTS.md#74--warm-started-dendritic-branch-recruitment).

75. **Volatility-gated dendritic regime switching** *(tested, not promoted).*
    On top of #73's guard, a learning-time regime switch also requires
    sustained outcome volatility (`stable_writes_paused` or fast-minus-slow
    surprise > 0.15). Unit tests confirm that isolated errors are blocked.
    In Dungeon, however, Red outcomes stay volatile throughout training
    (pauses on 20–40% of outcomes after mastery), so branches were still
    recruited during stationary Red training. The four-seed geo mean
    (0.874) and Red-after-Blue (0.783) were good, but acquisition (0.867)
    and Foraging (49.75 / 94.75) failed the gates. Follow-ups: (a) compare
    surprise against the contact's own learned error variance, which
    tolerates expected noise, instead of a fixed 0.15; (b) investigate the
    Blue courtyard failure directly, because it also fails in the control
    on seed 47 and may not be a branching problem. See
    [#75 results](EXPERIMENTS.md#75--volatility-gated-dendritic-regime-switching).

76. **Single-branch conjunction-cell contacts** *(tested, not promoted).*
    With `dendritic_exclude_conjunctions`, contacts from conjunction cells
    keep one scalar stable trace and do not count towards the
    recruitment guard. Cued Foraging did not recover (94.75), and
    Red-after-Blue collapsed (0.367; 0.0 on seed 47). Diagnostics showed
    that belief does not rotate across seasons in cued Foraging (one switch,
    then stays), and that the Foraging gap appears before any recruitment.
    In Dungeon, conjunction contacts were what opened the guard: without
    them Red stayed on Branch 0, but Blue never recruited a branch.
    Follow-ups: (a) isolate why a 3-branch brain whose belief is still
    pinned to Branch 0 diverges from the single-branch control on cued
    Foraging (branch-path arithmetic vs. dendritic stall handling); (b) a
    recruitment signal that compares surprise on a contact with that
    contact's own expected error. See
    [#76 results](EXPERIMENTS.md#76--single-branch-conjunction-cell-contacts-in-vol_dendritic_3).

77. **Exact Branch 0 equivalence (lazy branch allocation)** *(tested, not
    promoted).* Multi-branch brains now keep every contact on the exact
    scalar stable trace until the first real regime shift, then split
    contacts into `[stable, 0, …]`. Cued Foraging is bit-identical to the
    single-branch control until the first shift (seed 17: 380 days), and
    Doors and Signaling are identical to the control on the seeds that never
    shift. The four-seed geo mean was 0.863835, just below the control's
    0.864978. Foraging recovered (57.5 / 107.5) and Red training stayed about
    95% on Branch 0, but Red-after-Blue fell to 0.675 because Blue ends
    with its belief back on Branch 0. Follow-ups: (a) make the scalar-only
    writers (association consolidation, credit contradictions, cue replay,
    normalisation) belief-aware after engagement, so they stop editing the
    scalar trace behind the branches; (b) a recruitment signal that lets
    Blue keep a branch that Red training did not use; (c) on seed 17,
    learning after the first season-6 shift is still worse than the
    control (46 vs 86). See
    [#77 results](EXPERIMENTS.md#77--exact-branch-0-equivalence-via-lazy-dendritic-branch-allocation).

78. **Non-circular branch recruitment and belief-synced scalar writes**
    *(tested, not promoted).* During learning, regime shifts now target the
    least-used branch; frozen recall targets the most-used experienced
    branch. Scalar-only writers (association consolidation, normalisation,
    sequence learning, credit contradiction, cue replay) now write into the
    believed compartments. Blue no longer re-enters Branch 0, and cued
    Foraging improved (113.0). However, Red also leaves Branch 0 late in
    training and can never return, so Red finishes on a low-usage branch
    that Blue then overwrites. Red-after-Blue fell to 0.383 and the four-seed
    geo mean to 0.834898, so the gate failed. Follow-ups: (a) recruitment
    driven by each compartment's own prediction error, letting learning
    return to a familiar branch when its contacts predict outcomes well;
    (b) keep the belief-synced writes but restore #77's selection rule, to
    separate the two changes' effects; (c) slow belief departure from a
    branch while its usage still dominates within the current regime. See
    [#78 results](EXPERIMENTS.md#78--non-circular-branch-recruitment-and-belief-synced-scalar-writes).

79. **Content-driven dendritic branch selection** *(tested, not promoted).*
    Each compartment's consolidated preference for the chosen motor, signed
    by the outcome, decides where belief moves. Successes return belief to
    the best-fitting experienced compartment; failures re-enter a
    compartment that opposed the failed action, or recruit an unused one.
    Red now stays on Branch 0 (at least 99.5% usage), but Blue's successes
    on moves shared with Red pull Blue back onto Branch 0 (8–21 recoveries
    during Blue), and Red-after-Blue reached only 0.475.
    `content_dendritic_3` reached a geo mean of 0.865753 (above the control)
    but missed the acquisition gate (0.8875 < 0.895). Follow-ups:
    (a) discriminative fit: weight each contact by how strongly its
    compartments *disagree* across branches, so moves shared by both regimes
    carry no evidence; (b) accumulate compatibility over several decisions
    (a slow trace) before recovering, rather than acting on a single
    success; (c) allow success recovery only while the outcome stream is
    calm (not volatile), so a new regime's early successes do not drag it
    back. See
    [#79 results](EXPERIMENTS.md#79--content-driven-dendritic-branch-selection).

80. **Disagreement-only positive regime recovery** *(tested, not promoted).*
    Keep #79's content-driven failure selection and #78's belief-synced
    scalar writes. Recover after a successful action only when the dominant
    compartment's preference is non-positive and an experienced alternative
    has preference at least 0.02. Stronger agreement on a shared move must
    not pull a newly learned regime back to an older branch. The four-seed
    `content_dendritic_3` screen qualifies for confirmation: geo mean
    0.874876, acquisition 0.9000, Foraging 57.75 / 113.25. Both candidates
    have zero additional positive recoveries during Blue in the two-seed
    diagnostic, but Red's Branch-0 usage falls below 99% in three of four
    runs, and Branch 0 still gains usage during Blue through other paths.
    Twelve-seed geo mean is 0.865015, but acquisition (0.8889), Red-after-Blue
    (213/360, needing > 214/360) and cued Foraging (97.17) fail promotion.
    The Cognitive Suite retains risk avoidance but not spatial
    detour/shortcut learning; chain success is 0.322. Follow-ups:
    read-only attribution of failure/stall-driven re-entry, then a temporal
    trace of compartment disagreement tested against matched #79/#80
    controls, without tuning to confirmation seeds. See
    [#80 results](EXPERIMENTS.md#80---disagreement-only-positive-regime-recovery).

88. **Unresolved-action referee boundary audit.** Test the promoted
    `vte_stall_uncertainty` rule on held-out environment families, with
    read-only counts for stall-triggered versus leading-brake-triggered
    arbitration and matched controls that vary one trigger at a time. Measure
    whether the rule helps when actions remain unresolved and stays quiet once
    feedback arrives; do not tune on #87's confirmation seeds. The #87
    Cognitive Suite is unchanged, so this audit should measure activation
    specificity and cross-domain costs rather than claim new cognitive skill.
