//! Experience interface and motor competition: sensing, action selection,
//! TD bootstrapping and the failed-action brake.

use super::*;

fn local_homeostatic_currents(local_bias: &[f64], scale: f64, source_count: usize) -> Vec<f64> {
    let mean_bias = psum(local_bias.iter().copied()) / local_bias.len() as f64;
    let divisor = source_count.max(1) as f64;
    local_bias.iter().map(|bias| -scale * (bias - mean_bias) / divisor).collect()
}

impl Brain {
    // ----- public experience interface -------------------------------------

    pub(super) fn suppress_motors(&self, motors: &[Id]) -> Currents {
        let mut currents = Currents::new();
        for &motor in motors {
            currents.set(motor, -1.0 - self.lattice.nodes[motor].potential);
        }
        for &source in &self.lattice.spikes {
            for link in &self.lattice.nodes[source].links {
                if let Some(current) = currents.get(link.target) {
                        let weight = self.lattice.reward.as_ref()
                            .filter(|reward| reward.has_multiple_branches())
                            .map_or(link.weight, |reward| link.weight_for_belief(&reward.regime_belief));
                        currents.set(link.target, current - pmax(0.0, weight));
                }
            }
        }
        currents
    }

    /// Motor suppression used while sensing and idling (`_context_motor_gate`).
    pub fn research_motor_gate(&self) -> Currents {
        self.sensory_motor_gate()
    }

    pub(super) fn sensory_motor_gate(&self) -> Currents {
        self.suppress_motors(&self.all_motors())
    }

    /// Present encoded sensory positions as a controller does (`MotorController._sense`).
    pub fn controller_sense(&mut self, menu: usize, stimulus: Vec<Id>, learn: bool) -> Result<()> {
        self.check_menu(menu)?;
        let sensory = self.continuous();
        let continuous = self.continuous_override.get(&menu).copied().unwrap_or(sensory);
        if !continuous {
            self.lattice.reset_activity();
        }
        let acted = self.last_chosen_motor.is_some();
        let subgoal = self.subgoal_dopamine_gain > 0.0;
        if self.failed_action_enabled() || self.ignore_terminal_flag || self.dendritic_stall_enabled() {
            self.observe_sensory_stall(&stimulus, learn);
        } else if subgoal {
            self.track_receptors(&stimulus);
            self.last_chosen_motor = None;
        }
        // Read before this transition trains the forward model: the milestone must
        // already have been predictable from earlier experience.
        if subgoal && learn && acted {
            self.pending_subgoal_reward = self.controllable_subgoal_pulse();
        }
        if self.vte_lookahead && !stimulus.is_empty() {
            let features = self.observed_features(&stimulus);
            self.lattice.prediction.as_mut().unwrap().observe_features(features, learn)?;
        }
        if self.lattice.reward.as_ref().is_some_and(|reward| reward.tracks_consolidation_context()) {
            let pattern = stimulus.iter().map(|&id| self.lattice.pos(id)).collect();
            self.lattice.reward.as_mut().unwrap().observe_sensory_pattern(pattern);
        }
        if self.lattice.temporal_context.is_some() {
            let bias = self.shared_index.get(&[][..]).map(|id| &self.receptor_copies[id]);
            let pattern = stimulus.iter().filter(|id| !bias.is_some_and(|copies| copies.contains(id)))
                .map(|&id| self.lattice.pos(id)).collect();
            let tick = self.lattice.context_clock;
            self.lattice.temporal_context.as_mut().unwrap().observe(pattern, tick);
        }
        for stimulus in [stimulus, Vec::new()] {
            let currents = if sensory { self.sensory_motor_gate() } else { Currents::new() };
            self.lattice.tick(&stimulus, learn && sensory, &[], &currents)?;
        }
        Ok(())
    }

    pub fn sense(&mut self, features: &[String], menu: usize, learn: bool) -> Result<()> {
        let stimulus = self.encode(features, menu, learn)?;
        self.controller_sense(menu, stimulus, learn)
    }

    /// Encode explicit channel keys without the default feature expansion (fixed-encoder control).
    pub fn encode_keys(&mut self, keys: &[Vec<String>], menu: usize, grow: bool) -> Result<Vec<Id>> {
        self.check_menu(menu)?;
        let mut active: Vec<Id> = Vec::new();
        for key in keys {
            let index = (menu, key.clone());
            if !self.receptors.contains_key(&index) && grow {
                self.add_receptor(key.clone())?;
            }
            match self.receptors.get(&index) {
                Some(&receptor) => {
                    if !active.contains(&receptor) {
                        active.push(receptor);
                    }
                }
                None => return err(format!("no sensory channel for key {key:?}")),
            }
        }
        Ok(active.iter().flat_map(|r| self.receptor_copies[r].iter().copied()).collect())
    }

    pub fn sense_keys(&mut self, keys: &[Vec<String>], menu: usize, learn: bool) -> Result<()> {
        let stimulus = self.encode_keys(keys, menu, false)?;
        self.controller_sense(menu, stimulus, learn)
    }

    /// Decision-noise generator state, for matched probes that save and restore it.
    pub fn decision_state(&self) -> (Vec<u32>, usize) {
        self.rng.state()
    }

    pub fn set_decision_state(&mut self, words: &[u32], index: usize) -> Result<()> {
        self.rng.set_state(words, index)
    }

    pub fn choose(&mut self, features: &[String], menu: usize, learn: bool) -> Result<Option<usize>> {
        self.sense(features, menu, learn)?;
        self.motor_step(menu, learn)
    }

    pub fn advance(&mut self, ticks: i64, learn: bool) -> Result<()> {
        if ticks < 0 {
            return err("ticks must be a nonnegative integer");
        }
        let learning = learn && self.continuous();
        for _ in 0..ticks {
            let currents = self.sensory_motor_gate();
            self.lattice.tick(&[], learning, &[], &currents)?;
        }
        Ok(())
    }

    pub fn register_action_group(&mut self, size: usize) -> Result<usize> {
        if size == 0 {
            return err("an action group must contain at least one action");
        }
        let row = self.lattice.nodes.iter().filter(|n| n.alive).map(|n| n.pos.0).max().unwrap_or(0) + 1;
        let mut motors = Vec::new();
        for index in 0..size {
            let mut node = Node::new((row, index as i32), Kind::Plain, vec![]);
            node.threshold = 0.02;
            node.fixed_infrastructure = true;
            let id = self.lattice.add_node(node)?;
            self.motor_bias.insert(id, 0.0);
            motors.push(id);
        }
        self.controllers.push(motors.clone());
        let menu = self.controllers.len() - 1;
        self.allocate_conflict_cell(menu)?;
        for (key, receptor) in self.shared_receptors.clone() {
            for copy in self.receptor_copies[&receptor].clone() {
                let column = self.lattice.pos(copy).1;
                let relay = self.lattice.id((-1, column)).expect("credit relay");
                let node = &mut self.lattice.nodes[relay];
                if !node.kind.is_credit() {
                    return err("shared receptor has no credit relay");
                }
                node.neighbours.extend(motors.iter().copied());
                for &motor in &motors {
                    let jitter = self.initialization.choice(&INITIAL_JITTER);
                    let node = &mut self.lattice.nodes[relay];
                    node.forge_link(motor, 0.12 + jitter, true)?;
                    node.link_mut(motor).unwrap().prediction.activity_average = 1.0 / motors.len() as f64;
                }
            }
            self.receptors.insert((menu, key), receptor);
        }
        for position in self.interneurons.clone() {
            for &motor in &motors {
                self.lattice.nodes[position].connect_motor(motor);
            }
        }
        for position in self.memory_cells.clone() {
            self.connect_memory_motors(position, &motors)?;
        }
        for position in self.conjunction_cells.clone() {
            let node = &mut self.lattice.nodes[position];
            node.neighbours.extend(motors.iter().copied());
            for &motor in &motors {
                node.forge_link(motor, 0.12, true)?;
                node.link_mut(motor).unwrap().prediction.activity_average = 1.0 / motors.len() as f64;
            }
        }
        if self.lattice.developing {
            for &motor in &motors {
                self.lattice.register_motor(motor)?;
            }
        }
        Ok(menu)
    }

    pub fn readout_sources(&self) -> Vec<(Id, f64)> {
        let mut sources: Vec<(Id, f64)> = self.lattice.spikes.iter().map(|&id| (id, 1.0)).collect();
        if let (Some(decay), true) = (self.readout_decay, self.associative) {
            let clock = self.lattice.context_clock;
            for (id, tick) in self.lattice.last_spike.iter().enumerate() {
                let Some(tick) = tick else { continue };
                if self.lattice.spiked[id] {
                    continue;
                }
                let node = &self.lattice.nodes[id];
                if !(node.kind == Kind::Associative || node.kind.is_interneuron()) {
                    continue;
                }
                let factor = ppow(decay, (clock - tick) as f64);
                if factor >= 0.01 {
                    sources.push((id, factor));
                }
            }
        }
        sources.sort_by_key(|&(id, _)| self.lattice.nodes[id].pos);
        sources
    }

    pub fn exploration_scale(&self) -> f64 {
        if self.surprise_exploration == 0.0 || !self.lattice.developing {
            return 1.0;
        }
        let system = self.lattice.reward.as_ref().unwrap();
        let surprise = if self.surprise_volatility { system.volatility() } else { system.surprise_fast };
        1.0 + self.surprise_exploration * surprise
    }

    pub(super) fn bootstrap(&mut self) -> Result<()> {
        let mut intrinsic = 0.0;
        let active: Vec<Id> = self.association_relays.iter().copied().filter(|&r| self.lattice.spiked[r]).collect();
        if self.novelty_gain != 0.0 && !active.is_empty() {
            let mut novelty: Option<f64> = None;
            for relay in &active {
                let value = 1.0 / (1.0 + *self.exposures.get(relay).unwrap_or(&0) as f64 / 5.0);
                novelty = Some(match novelty {
                    None => value,
                    Some(best) => pmax(best, value),
                });
            }
            intrinsic = self.novelty_gain * novelty.unwrap();
        }
        for relay in active {
            *self.exposures.entry(relay).or_insert(0) += 1;
        }
        let clock = self.lattice.context_clock;
        let spikes = self.lattice.spikes.clone();
        let edges = self.decision_edges.clone();
        // Subgoal dopamine teaches the actor only; the critic keeps tracking external outcomes.
        let subgoal = std::mem::take(&mut self.pending_subgoal_reward);
        let mut system = self.lattice.reward.take().unwrap();
        let result = system.bootstrap(&mut self.lattice, clock, &spikes, intrinsic, self.novelty_value, subgoal, &edges);
        if subgoal > 0.0 && system.last_compared {
            self.subgoal_pulses_fired += 1;
            self.subgoal_reward_total += subgoal;
        }
        let shortfall = system.last_shortfall;
        let compared = system.last_compared;
        let td_error = system.last_td_error;
        self.lattice.reward = Some(system);
        result?;
        if compared {
            self.register_failed_action(0.0, td_error);
        }
        // A learning bootstrap closes the preceding decision's prediction after
        // its next sensory cue has arrived, so cue-clamped replay can use that cue.
        if self.last_decision_learning {
            self.maybe_run_cue_replay(td_error)?;
        }
        if self.frustration_growth.is_some() {
            // Shortfall statistics learn only from an actual comparison of two decision states.
            if compared && !self.decision_drive.is_empty() {
                self.grow_from_shortfall(shortfall * self.frustration_gain)?;
            }
        } else if self.frustration_gain != 0.0 && !self.decision_edges.is_empty() && shortfall > 0.0 {
            // Repeated failure of an expected consequence marks the active combination as distinct.
            if self.conjunction_growth.is_some() {
                self.grow_conjunction(-shortfall)?;
            }
        }
        if self.frustration_gain != 0.0 {
            self.lattice.reward.as_mut().unwrap().last_shortfall = 0.0;
        }
        Ok(())
    }

    fn detect_value_resolution_boundary(&mut self, previous: Option<f64>, reward_arrived: bool) {
        let current = self.lattice.reward.as_ref().and_then(|reward| reward.td_value);
        if self.ignore_terminal_flag
            && !reward_arrived
            && previous.is_some_and(|value| value > 0.40)
            && current.is_some_and(|value| value < 0.10)
        {
            self.close_endogenous_boundary();
        }
        self.reward_arrived_since_bootstrap = false;
    }

    pub fn motor_step(&mut self, menu: usize, learn: bool) -> Result<Option<usize>> {
        self.check_menu(menu)?;
        self.last_decision_learning = learn;
        self.last_conflict_spiked = false;
        if self.reward_td {
            if learn {
                let previous = self.lattice.reward.as_ref().and_then(|reward| reward.td_value);
                let reward_arrived = self.reward_arrived_since_bootstrap;
                self.bootstrap()?;
                self.detect_value_resolution_boundary(previous, reward_arrived);
            } else if self.failed_action_enabled() || self.ignore_terminal_flag {
                let mut reward = self.lattice.reward.take().unwrap();
                let previous = reward.td_value;
                let reward_arrived = self.reward_arrived_since_bootstrap;
                let error = reward.observe_td_readonly(&self.lattice, &self.lattice.spikes);
                self.lattice.reward = Some(reward);
                if let Some(error) = error {
                    self.register_failed_action(0.0, error);
                }
                self.detect_value_resolution_boundary(previous, reward_arrived);
            }
        }
        let motors = self.controllers[menu].clone();
        let mut captured: Vec<(Id, Vec<f64>)> = Vec::new();
        if learn && self.frustration_growth.is_some() {
            for &source in &self.association_relays {
                if self.lattice.spiked[source] {
                    let weights = motors.iter().map(|&m| pmax(0.0, self.lattice.effective_weight(source, m))).collect();
                    captured.push((source, weights));
                }
            }
        }
        let action = self.cooperative_motor_step(menu, learn)?;
        if action.is_some() {
            self.feedback_since_last_action = false;
        }
        if self.vte_lookahead {
            let motor = if learn { action.map(|index| motors[index]) } else { None };
            self.lattice.prediction.as_mut().unwrap().record_decision(motor);
        }
        if let Some(reward) = self.lattice.reward.as_mut().filter(|reward| reward.has_multiple_branches()) {
            reward.decision = action.map(|index| (motors[index], self.last_decision_sources.clone(), motors.clone()));
        }
        if self.failed_action_enabled() {
            self.last_chosen_motor = action.map(|index| motors[index]);
            self.last_outcome_motor = self.last_chosen_motor;
        } else if self.subgoal_dopamine_gain > 0.0 {
            self.last_chosen_motor = action.map(|index| motors[index]);
        }
        if learn && self.frustration_gain != 0.0 {
            match action {
                None => {
                    self.decision_edges.clear();
                    self.decision_drive.clear();
                }
                Some(index) => {
                    let motor = motors[index];
                    self.decision_edges = self
                        .last_decision_sources
                        .iter()
                        .filter(|&&s| self.lattice.nodes[s].link_index(motor).is_some())
                        .map(|&s| (s, motor))
                        .collect();
                    if self.frustration_growth.is_some() {
                        self.decision_drive.clear();
                        for (source, weights) in captured {
                            self.decision_drive.insert(source, weights[index]);
                        }
                    }
                }
            }
        }
        Ok(action)
    }

    pub(super) fn failed_action_enabled(&self) -> bool {
        self.failed_action_brake > 0.0 || self.failure_jitter_gain > 0.0
    }

    fn dendritic_stall_enabled(&self) -> bool {
        self.lattice.reward.as_ref().is_some_and(|reward| reward.has_multiple_branches())
    }

    /// Keep the previous and current observed receptor sets, sorted and deduplicated.
    pub(super) fn track_receptors(&mut self, stimulus: &[Id]) {
        std::mem::swap(&mut self.previous_receptors, &mut self.current_receptors);
        self.current_receptors.clear();
        self.current_receptors.extend_from_slice(stimulus);
        self.current_receptors.sort_unstable();
        self.current_receptors.dedup();
    }

    pub(super) fn observe_sensory_stall(&mut self, stimulus: &[Id], learn: bool) {
        self.track_receptors(stimulus);

        self.last_sensory_stall = false;
        self.last_sensory_overlap = None;
        let Some(motor) = self.last_chosen_motor.take() else { return };
        let overlap = Self::receptor_cosine(&self.previous_receptors, &self.current_receptors);
        self.last_sensory_overlap = Some(overlap);
        if self.ignore_terminal_flag && !self.previous_receptors.is_empty() && overlap < 0.25 {
            self.close_endogenous_boundary();
            return;
        }
        if overlap >= 0.78 {
            self.last_sensory_stall = true;
            self.apply_failure_shortfall(motor, 0.5);
            if let Some(mut reward) = self.lattice.reward.take() {
                reward.observe_regime_stall(&mut self.lattice, learn);
                self.lattice.reward = Some(reward);
            }
        }
    }

    /// Cosine similarity for two sorted, deduplicated binary receptor sets.
    pub(super) fn receptor_cosine(a: &[Id], b: &[Id]) -> f64 {
        if a.is_empty() || b.is_empty() {
            return 0.0;
        }
        let (mut i, mut j, mut shared) = (0, 0, 0);
        while i < a.len() && j < b.len() {
            match a[i].cmp(&b[j]) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => {
                    i += 1;
                    j += 1;
                    shared += 1;
                }
            }
        }
        shared as f64 / (a.len() as f64 * b.len() as f64).sqrt()
    }

    pub(super) fn register_failed_action(&mut self, reward: f64, error: f64) {
        let Some(motor) = self.last_outcome_motor else { return };
        if error < -0.05 || reward < 0.0 {
            self.apply_failure_shortfall(motor, (-error).max(-reward).clamp(0.0, 1.0));
        } else if error > 0.05 {
            self.last_failure_shortfall = 0.0;
            self.update_failure_brake(motor, None);
        }
    }

    pub(super) fn apply_failure_shortfall(&mut self, motor: Id, shortfall: f64) {
        self.last_failure_shortfall = self.last_failure_shortfall.max(shortfall);
        self.update_failure_brake(motor, Some(self.failed_action_brake * shortfall));
    }

    pub(super) fn update_failure_brake(&mut self, motor: Id, depression: Option<f64>) {
        if self.failed_action_brake > 0.0 {
            let mut system = self.lattice.reward.take().unwrap();
            system.update_failure_brake(&mut self.lattice, &self.last_decision_sources, motor, depression);
            self.lattice.reward = Some(system);
        }
    }

    pub(super) fn clear_failure_observation(&mut self) {
        self.last_chosen_motor = None;
        self.last_outcome_motor = None;
        self.previous_receptors.clear();
        self.current_receptors.clear();
        self.last_sensory_stall = false;
        self.last_sensory_overlap = None;
        self.last_failure_shortfall = 0.0;
    }

    pub(super) fn cooperative_motor_step(&mut self, menu: usize, learn: bool) -> Result<Option<usize>> {
        let motors = self.controllers[menu].clone();
        let slot: HashMap<Id, usize> = motors.iter().enumerate().map(|(i, &m)| (m, i)).collect();
        let n = motors.len();
        let mut sources: Vec<Id> = Vec::new();
        let mut drives = vec![0.0; n];
        let mut local_bias = vec![0.0; n];
        let mut lingering = vec![0.0; n];
        let arbitrating = self.vte_lookahead && self.vte_habit_attenuation > 0.0;
        let mut unbraked = vec![0.0; n];
        let mut total_brake = vec![0.0; n];
        for (source, factor) in self.readout_sources() {
            let node = &self.lattice.nodes[source];
            if !node.kind.is_credit() {
                continue;
            }
            for index in 0..node.links.len() {
                let link = &node.links[index];
                let Some(&i) = slot.get(&link.target) else { continue };
                if sources.last() != Some(&source) {
                    sources.push(source);
                }
                let drive = factor * self.lattice.effective_weight_at(source, index);
                drives[i] += drive;
                if self.vte_lookahead {
                    total_brake[i] += factor * link.failure_brake;
                }
                if arbitrating {
                    // Unbraked habit readout: the referee compresses habit, never the brake.
                    unbraked[i] += factor * self.lattice.unbraked_weight_at(source, index);
                }
                if !self.lattice.spiked[source] {
                    lingering[i] += drive;
                }
                if self.local_homeostasis {
                    local_bias[i] += link.motor_inhibition;
                }
            }
        }
        self.last_decision_sources = sources.clone();
        let habit_drives = drives.clone();
        let fold_max = |values: &[f64]| values[1..].iter().fold(values[0], |a, &b| pmax(a, b));
        let fold_min = |values: &[f64]| values[1..].iter().fold(values[0], |a, &b| pmin(a, b));
        // Referee: when competing motor plans spike the conflict monitor (or stable
        // writes pause) and the forward model is reliable, the habitual contrast is
        // compressed around its mean and the covert scores, centred and scaled to the habit
        // spread, take its place. The change sums to zero, so total motor drive is unchanged,
        // and the brake still applies on top.
        let mut referee = Vec::new();
        let mut vte_bias = Vec::new();
        let mut tick_currents = Currents::new();
        if self.vte_lookahead {
            // effective_weight_at already subtracts the failure brake. Use that
            // post-brake readout directly, rather than subtracting the brake twice.
            // Only the two strongest plans supply coincidence current; adding weak
            // alternatives must not turn a clear winner into a conflict.
            let (mut leader, mut runner_up) = (0.0_f64, 0.0_f64);
            for &drive in &habit_drives {
                let drive = drive.max(0.0);
                if drive >= leader {
                    runner_up = leader;
                    leader = drive;
                } else {
                    runner_up = runner_up.max(drive);
                }
            }
            let coincidence_drive = if leader > 1e-6 {
                0.60 * (1.0 + (runner_up / leader).clamp(0.0, 1.0))
            } else { 0.0 };
            self.last_conflict_drive = coincidence_drive;
            let conflict_spiked = tick_currents.integrate_before_tick(
                &mut self.lattice, self.conflict_cells[menu], coincidence_drive);
            self.last_conflict_spiked = conflict_spiked;
            let paused = self.lattice.reward.as_ref().is_some_and(|reward| reward.stable_writes_paused);
            let (leader_idx, _) = habit_drives.iter().enumerate()
                .fold((0, f64::NEG_INFINITY), |(best_idx, best), (idx, &drive)| {
                    if drive > best { (idx, drive) } else { (best_idx, best) }
                });
            let unresolved_recall_stall = self.vte_stall_uncertainty
                && !learn
                && !self.feedback_since_last_action
                && (self.last_sensory_stall
                    || total_brake[leader_idx] > 0.05);
            let uncertainty = if paused || conflict_spiked || unresolved_recall_stall { 1.0 } else { 0.0 };
            let reliability = if arbitrating && uncertainty > 0.0 {
                self.forward_reliability(&motors)
            } else { 0.0 };
            let alpha = if arbitrating {
                pmin(1.0, pmax(0.0, self.vte_habit_attenuation * reliability * uncertainty))
            } else { 0.0 };
            let predictions = if !arbitrating || uncertainty > 0.0 {
                self.covert_rollout(&motors, &total_brake)
            } else {
                Vec::new()
            };
            self.last_vte.clear();
            self.last_vte_sweeps.clear();
            if !arbitrating || uncertainty > 0.0 {
                self.last_vte.extend(predictions.iter().map(|p| (p.value, p.first_change, p.score)));
                self.last_vte_sweeps.extend(predictions.iter()
                    .map(|p| (p.depth, p.value_depth, p.mean_precision, p.stop_reason.to_owned())));
            }
            if arbitrating {
                self.last_habit_uncertainty = uncertainty;
                self.last_forward_reliability = reliability;
                self.last_arbiter_alpha = alpha;
                self.last_arbiter_active = alpha > 0.0;
                if alpha > 0.0 {
                    let mean_habit = psum(unbraked.iter().copied()) / n as f64;
                    let spread = pmax(fold_max(&unbraked) - fold_min(&unbraked), 0.12);
                    let scores: Vec<f64> = self.last_vte.iter().map(|&(_, _, score)| score).collect();
                    let mean_score = psum(scores.iter().copied()) / n as f64;
                    vte_bias = (0..n).map(|i| alpha * spread * (scores[i] - mean_score)).collect();
                    referee = (0..n).map(|i| vte_bias[i] - alpha * (unbraked[i] - mean_habit)).collect();
                    for i in 0..n {
                        drives[i] += referee[i];
                    }
                }
                self.last_arbiter_drives = (0..n).map(|i| (habit_drives[i], drives[i])).collect();
                // In referee mode the covert scores act only through the arbitration term.
                for (i, entry) in self.last_vte.iter_mut().enumerate() {
                    entry.2 = vte_bias.get(i).copied().unwrap_or(0.0);
                }
                vte_bias.clear();
            } else {
                vte_bias = self.last_vte.iter().map(|&(_, _, bias)| bias).collect();
                for i in 0..n {
                    drives[i] += vte_bias[i];
                }
            }
        }
        let best = fold_max(&drives);
        self.last_tied = drives.iter().filter(|&&v| isclose(v, best, 1e-9)).count() > 1;
        let mut order: Vec<usize> = (0..n).collect();
        self.rng.shuffle(&mut order);
        // currents[i] is None where the Python mapping has no entry.
        let mut currents: Option<Vec<Option<f64>>> = None;
        if self.homeostatic {
            let scale = pmax(0.12, psum(drives.iter().copied()) / n as f64);
            let mut values = vec![None; n];
            if self.local_homeostasis {
                let local_currents = local_homeostatic_currents(&local_bias, scale, sources.len());
                for &i in &order {
                    values[i] = Some(local_currents[i]);
                }
            } else {
                for &i in &order {
                    values[i] = Some(-scale * self.motor_bias[&motors[i]]);
                }
            }
            currents = Some(values);
        }
        let raw: Vec<f64> = (0..n).map(|i| currents.as_ref().and_then(|c| c[i]).unwrap_or(0.0)).collect();
        let raw_best = order.iter().map(|&i| drives[i] + raw[i]).fold(None, |acc: Option<f64>, v| Some(acc.map_or(v, |a| pmax(a, v)))).unwrap();
        let raw_winners: Vec<usize> = order.iter().copied().filter(|&i| isclose(drives[i] + raw[i], raw_best, 1e-9)).collect();
        if learn && self.action_recency {
            let scale = pmax(0.12, fold_max(&drives) - fold_min(&drives));
            let mut values: Vec<Option<f64>> = currents.clone().unwrap_or_else(|| vec![None; n]);
            for &i in &order {
                let node = &mut self.lattice.nodes[motors[i]];
                node.action_recency *= self.action_recency_decay;
                values[i] = Some(values[i].unwrap_or(0.0) + self.action_recency_gain * scale * (1.0 - node.action_recency));
            }
            currents = Some(values);
        }
        let spread = (fold_max(&drives) - fold_min(&drives)) * if self.broad_exploration { 0.5 } else { 0.22 };
        let floor = 0.32 / ppow(1.0 + self.decisions as f64 / 150.0, 0.65);
        let base_temperature = pmax(pmax(0.065, spread), floor) * self.exploration_scale();
        if learn {
            let effective: Vec<f64> = (0..n).map(|i| drives[i] + currents.as_ref().and_then(|c| c[i]).unwrap_or(0.0)).collect();
            let spread = (fold_max(&effective) - fold_min(&effective)) * if self.broad_exploration { 0.5 } else { 0.22 };
            let floor = 0.32 / ppow(1.0 + self.decisions as f64 / 150.0, 0.65);
            let temperature = pmax(pmax(0.065, spread), floor) * self.exploration_scale();
            let mut values = vec![None; n];
            for &i in &order {
                let previous = currents.as_ref().and_then(|c| c[i]).unwrap_or(0.0);
                let noise = -((-(pmax(1e-15, self.rng.random()).ln())).ln());
                values[i] = Some(previous + temperature * noise);
            }
            currents = Some(values);
            self.decisions += 1;
        }
        let failure_shortfall = std::mem::take(&mut self.last_failure_shortfall);
        if self.failure_jitter_gain > 0.0 && failure_shortfall > 0.0 {
            let jitter = base_temperature * self.failure_jitter_gain * failure_shortfall;
            let mut values = currents.unwrap_or_else(|| vec![None; n]);
            for &i in &order {
                let previous = values[i].unwrap_or(0.0);
                let noise = -((-(pmax(1e-15, self.rng.random()).ln())).ln());
                values[i] = Some(previous + jitter * noise);
            }
            currents = Some(values);
        }
        if lingering.iter().any(|&v| v != 0.0) {
            let mut values = currents.unwrap_or_else(|| vec![None; n]);
            for i in 0..n {
                values[i] = Some(values[i].unwrap_or(0.0) + lingering[i]);
            }
            currents = Some(values);
        }
        if !referee.is_empty() {
            let mut values = currents.unwrap_or_else(|| vec![None; n]);
            for i in 0..n {
                values[i] = Some(values[i].unwrap_or(0.0) + referee[i]);
            }
            currents = Some(values);
        }
        if !vte_bias.is_empty() {
            let mut values = currents.unwrap_or_else(|| vec![None; n]);
            for i in 0..n {
                values[i] = Some(values[i].unwrap_or(0.0) + vte_bias[i]);
            }
            currents = Some(values);
        }
        if let Some(values) = &currents {
            for (i, value) in values.iter().enumerate() {
                if let Some(value) = value {
                    tick_currents.set(motors[i], *value);
                }
            }
        }
        if self.tonic_motor_drive {
            // Include every active synaptic input: the lattice propagates all
            // spiking sources, while `drives` above contains only credit readout.
            let mut synaptic_drives = vec![0.0; n];
            for &source in &self.lattice.spikes {
                for index in 0..self.lattice.nodes[source].links.len() {
                    let link = &self.lattice.nodes[source].links[index];
                    if let Some(&i) = slot.get(&link.target) {
                        synaptic_drives[i] += self.lattice.effective_weight_at(source, index);
                    }
                }
            }
            // A motor in its refractory window cannot spike this tick. Base the
            // floor on the strongest available motor so it can recruit a runner-up
            // when the habitual leader is temporarily unavailable.
            let peak_net = motors.iter().enumerate()
                .filter(|(_, motor)| self.lattice.nodes[**motor].refractory == 0)
                .map(|(i, &motor)| {
                    self.lattice.nodes[motor].potential * self.lattice.nodes[motor].membrane_retention
                        + synaptic_drives[i]
                        + tick_currents.get(motor).unwrap_or(0.0)
                }).fold(f64::NEG_INFINITY, f64::max);
            if peak_net.is_finite() && peak_net < 0.03 {
                let offset = 0.03 - peak_net;
                for &motor in &motors {
                    tick_currents.add(motor, offset);
                }
            }
        }
        let inactive: Vec<Id> = self.controllers.iter().enumerate().filter(|(m, _)| *m != menu).flat_map(|(_, c)| c.iter().copied()).collect();
        if !inactive.is_empty() {
            for (target, value) in self.suppress_motors(&inactive).entries {
                tick_currents.set(target, value);
            }
        }
        let competition: Vec<Id> = order.iter().map(|&i| motors[i]).collect();
        self.lattice.tick(&[], learn && self.associative, &competition, &tick_currents)?;
        let winner = order.iter().copied().find(|&i| self.lattice.spiked[motors[i]]);
        self.last_exploratory = learn && winner.is_none_or(|w| !raw_winners.contains(&w));
        self.last_quiet = winner.is_none();
        self.expectation = match winner {
            None => 0.0,
            Some(w) => pmax(-1.0, pmin(1.0, (habit_drives[w] / sources.len().max(1) as f64 - 0.12) / 0.12)),
        };
        if learn {
            if self.action_recency {
                if let Some(w) = winner {
                    let node = &mut self.lattice.nodes[motors[w]];
                    node.action_recency = pmin(1.0, node.action_recency + 1.0 - self.action_recency_decay);
                }
            }
            if self.homeostatic && !self.terminal_homeostasis && winner.is_some() {
                let size = n as f64;
                for (i, &motor) in motors.iter().enumerate() {
                    let change = 0.01 * ((Some(i) == winner) as i32 as f64 - 1.0 / size);
                    if self.local_homeostasis {
                        for &source in &sources {
                            let link = self.lattice.nodes[source].link_mut(motor).expect("motor contact");
                            link.motor_inhibition = pmax(-size, pmin(size, 0.995 * link.motor_inhibition + change));
                        }
                    } else {
                        let bias = self.motor_bias[&motor];
                        let retained = if self.leaky_homeostasis { 0.995 * bias } else { bias };
                        self.motor_bias.insert(motor, pmax(-size, pmin(size, retained + change)));
                    }
                }
            }
            if self.habituation {
                for &source in &sources {
                    self.lattice.nodes[source].hits += 1;
                }
            }
            let tagged = self.remember(menu, &sources, winner.map(|w| motors[w]));
            self.accumulate_eligibility(tagged);
        }
        Ok(winner)
    }
}

#[cfg(test)]
mod tests {
    use super::local_homeostatic_currents;
    use crate::brain::{Brain, Config};
    use crate::node::{Kind, Node};

    #[test]
    fn one_dendritic_branch_matches_exp62_actions_topology_and_weights() {
        let mut config = Config::from_toml_str(include_str!("../../../configs/integrated_default.toml"))
            .unwrap();
        config.seed = 29;
        config.dendritic_branches = 1;
        config.endogenous_omissions_require_same_action = false;
        let mut brain = Brain::new(config).unwrap();
        let cues = [["hall".into()], ["door".into()]];
        let mut hash = 0xcbf29ce484222325_u64;
        let mut fold = |bits: u64| { hash = (hash ^ bits).wrapping_mul(0x100000001b3); };

        for trial in 0..128 {
            let action = brain.choose(&cues[(trial / 3) % cues.len()], 0, trial < 96).unwrap();
            fold(action.map_or(0, |index| index + 1) as u64);
            fold(u64::from(brain.last_sensory_stall));
            let reward = if trial % 3 != 2 { 0.0 }
                else if action == Some((trial / 32) % 2) { 1.0 }
                else { -0.5 };
            brain.feedback(reward, trial % 3 == 2).unwrap();
            fold(brain.lattice.nodes.len() as u64);
            for node in &brain.lattice.nodes {
                fold(node.links.len() as u64);
                for link in &node.links {
                    fold(link.target as u64);
                    for weight in [link.weight, link.labile, link.stable, link.fast] {
                        fold(weight.to_bits());
                    }
                }
            }
        }
        assert_eq!(hash, 0x05468e6d0d9e0891);
    }

    #[test]
    fn episode_preserves_regime_belief_while_explicit_resets_restore_branch_zero() {
        let mut config = Config::from_toml_str(include_str!("../../../configs/integrated_default.toml"))
            .unwrap();
        config.dendritic_branches = 2;
        let mut brain = Brain::new(config).unwrap();
        let reward = brain.lattice.reward.as_mut().unwrap();
        reward.regime_belief = vec![0.2, 0.8];
        reward.branch_usage = vec![12.0, 9.0];
        let learned = vec![0.6, 0.4];
        let motor = brain.controllers[0][0];
        let source = brain.lattice.add_node(Node::new((99, 99), Kind::Associative, vec![motor])).unwrap();
        brain.lattice.nodes[source].forge_link(motor, 0.5, true).unwrap();
        brain.lattice.nodes[source].link_mut(motor).unwrap().stable_branches = learned.clone();

        brain.start_episode();
        assert_eq!(brain.lattice.reward.as_ref().unwrap().regime_belief, vec![0.2, 0.8]);
        brain.reset_activity();
        let reward = brain.lattice.reward.as_ref().unwrap();
        assert_eq!(reward.regime_belief, vec![1.0, 0.0]);
        assert_eq!(reward.branch_usage, vec![12.0, 9.0]);
        brain.lattice.reset_context();
        brain.ablate_context();
        assert_eq!(brain.lattice.reward.as_ref().unwrap().regime_belief, vec![1.0, 0.0]);
        assert_eq!(brain.lattice.nodes[source].link(motor).unwrap().stable_branches, learned);
    }

    #[test]
    fn local_homeostatic_current_is_zero_sum() {
        let currents = local_homeostatic_currents(&[2.0, -1.0, 4.0, 3.0], 0.7, 5);
        assert!(currents.iter().sum::<f64>().abs() < 1e-12);
    }

    #[test]
    fn local_homeostasis_redistributes_repeated_choices_without_silence() {
        let mut config = Config::from_toml_str(include_str!("../../../configs/vte_referee_td.toml"))
            .unwrap();
        config.exploration = "local-homeostatic".into();
        let mut brain = Brain::new(config).unwrap();
        let mut counts = vec![0usize; brain.controllers[0].len()];
        let mut silent = 0;

        for _ in 0..512 {
            brain.start_episode();
            match brain.choose(&["same-cue".into()], 0, true).unwrap() {
                Some(action) => counts[action] += 1,
                None => silent += 1,
            }
            brain.feedback(1.0, true).unwrap();
        }

        assert_eq!(silent, 0);
        assert!(counts.iter().filter(|&&count| count > 0).count() > 1, "{counts:?}");
        assert!(counts.iter().max().unwrap() < &(512 * 4 / 5), "{counts:?}");
    }

    #[test]
    fn tonic_motor_drive_prevents_silence_under_strong_inhibitory_readout() {
        fn decision(tonic_motor_drive: bool) -> (Option<usize>, bool) {
            let mut config = Config::from_toml_str(include_str!("../../../configs/vte_referee_td.toml"))
                .unwrap();
            config.tonic_motor_drive = tonic_motor_drive;
            let mut brain = Brain::new(config).unwrap();
            let motors = brain.controllers[0].clone();
            brain.lattice.nodes[motors[0]].refractory = 2;
            let mut source = Node::new((99, 99), Kind::InhibitoryRelay, motors.clone());
            source.inhibitory = true;
            for (index, &motor) in motors.iter().enumerate() {
                source.connect_motor(motor);
                let link = source.link_mut(motor).unwrap();
                // One motor is slightly less inhibited, giving the menu a clear winner.
                link.weight = if index == 0 { -1.9 } else { -2.0 };
            }
            let source_id = brain.lattice.add_node(source).unwrap();
            brain.lattice.spikes = vec![source_id];
            brain.lattice.spiked[source_id] = true;
            let winner = brain.cooperative_motor_step(0, false).unwrap();
            (winner, brain.last_quiet)
        }

        let (silent_winner, silent_quiet) = decision(false);
        assert_eq!(silent_winner, None);
        assert!(silent_quiet);

        let (tonic_winner, tonic_quiet) = decision(true);
        assert_eq!(tonic_winner, Some(1));
        assert!(!tonic_quiet);
    }
}
