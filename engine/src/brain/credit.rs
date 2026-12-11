//! Reward credit: eligibility traces, outcome prediction state and feedback.

use super::*;

impl Brain {
    /// Close an internally detected event without relying on an environment flag.
    pub(super) fn close_endogenous_boundary(&mut self) {
        self.feedback_since_last_action = true;
        self.endogenous_boundaries += 1;
        self.endogenous_event_peak_value = 0.0;
        self.endogenous_consecutive_omission_streak = 0;
        self.prev_omission_motor = None;
        if let Some(mut system) = self.lattice.reward.take() {
            system.close_chain();
            system.clear_failure_brakes(&mut self.lattice);
            self.lattice.reward = Some(system);
        }
        self.clear_forward_pending();
        self.pending_subgoal_reward = 0.0;
        self.reward_arrived_since_bootstrap = false;
        self.last_outcome_motor = None;
        self.last_chosen_motor = None;
        self.previous_receptors.clear();
        self.last_sensory_stall = false;
        self.last_failure_shortfall = 0.0;
    }

    pub(super) fn remember(&mut self, menu: usize, sources: &[Id], action: Option<Id>) -> Vec<(Edge, f64)> {
        if self.reward_system {
            return Vec::new();
        }
        let mut tagged = Vec::new();
        if self.covariance {
            if let Some(action) = action {
                for &source in sources {
                    for &target in &self.controllers[menu] {
                        let Some(link) = self.lattice.nodes[source].link_mut(target) else { continue };
                        let state = &mut link.prediction;
                        let firing = (target == action) as i32 as f64;
                        tagged.push(((source, target), firing - state.activity_average));
                        state.activity_average += 0.02 * (firing - state.activity_average);
                    }
                }
                return tagged;
            }
        }
        // MotorController._remember_action on a cleared trace.
        if let Some(action) = action {
            for &source in sources {
                if let Some(link) = self.lattice.nodes[source].link(action) {
                    if link.plastic && link.weight > 0.0 {
                        tagged.push(((source, action), 1.0));
                    }
                }
            }
        }
        tagged
    }

    pub(super) fn accumulate_eligibility(&mut self, tagged: Vec<(Edge, f64)>) {
        let mut next = OrdMap::new();
        for (edge, value) in self.eligibility.iter() {
            next.insert(edge, value * 0.82);
        }
        for (edge, value) in tagged {
            let retained = if self.accumulation { next.get(&edge).unwrap_or(0.0) } else { 0.0 };
            next.insert(edge, pmax(-1.5, pmin(1.5, retained + value)));
        }
        self.eligibility = next;
    }

    pub(super) fn read_state(&self, key: StateKey) -> OutcomeState {
        match key {
            StateKey::Relay(source) => {
                let n = &self.lattice.nodes[source];
                OutcomeState {
                    intermediate_reward: n.intermediate_reward,
                    terminal_reward: n.terminal_reward,
                    curiosity_prediction: n.curiosity_prediction,
                    fast_error: n.fast_error,
                    slow_error: n.slow_error,
                    curiosity_observations: n.curiosity_observations,
                }
            }
            StateKey::Contact(source, target) => {
                let p = &self.lattice.nodes[source].link(target).unwrap().prediction;
                OutcomeState {
                    intermediate_reward: p.intermediate_reward,
                    terminal_reward: p.terminal_reward,
                    curiosity_prediction: p.curiosity_prediction,
                    fast_error: p.fast_error,
                    slow_error: p.slow_error,
                    curiosity_observations: p.curiosity_observations,
                }
            }
        }
    }

    pub(super) fn write_state(&mut self, key: StateKey, s: OutcomeState) {
        match key {
            StateKey::Relay(source) => {
                let n = &mut self.lattice.nodes[source];
                n.intermediate_reward = s.intermediate_reward;
                n.terminal_reward = s.terminal_reward;
                n.curiosity_prediction = s.curiosity_prediction;
                n.fast_error = s.fast_error;
                n.slow_error = s.slow_error;
                n.curiosity_observations = s.curiosity_observations;
            }
            StateKey::Contact(source, target) => {
                let p = &mut self.lattice.nodes[source].link_mut(target).unwrap().prediction;
                p.intermediate_reward = s.intermediate_reward;
                p.terminal_reward = s.terminal_reward;
                p.curiosity_prediction = s.curiosity_prediction;
                p.fast_error = s.fast_error;
                p.slow_error = s.slow_error;
                p.curiosity_observations = s.curiosity_observations;
            }
        }
    }

    pub(super) fn alternatives(&self, source: Id, target: Id) -> Vec<Id> {
        for controller in &self.controllers {
            if controller.contains(&target) {
                let node = &self.lattice.nodes[source];
                return controller.iter().copied().filter(|&o| o != target && node.link_index(o).is_some()).collect();
            }
        }
        Vec::new()
    }

    /// `CooperativeBrain._reward`: relay- or contact-centred reward credit.
    pub fn reward(&mut self, trace: &[(Edge, f64)], reward: f64, terminal: bool, curiosity: bool) -> Result<bool> {
        let use_curiosity = curiosity && terminal && self.curiosity != "none";
        if trace.is_empty() || (reward == 0.0 && !self.prediction_error && !use_curiosity) {
            return Ok(false);
        }
        let mut source_strengths: OrdMap<Id, f64> = OrdMap::new();
        if self.habituation || self.prediction_error || use_curiosity {
            for &((source, _), value) in trace {
                source_strengths.insert(source, pmax(source_strengths.get(&source).unwrap_or(0.0), value.abs()));
            }
        }
        let precision: HashMap<Id, f64> = if self.habituation {
            source_strengths.keys().into_iter().map(|s| (s, 1.0 / (self.lattice.nodes[s].hits.max(1) as f64).sqrt())).collect()
        } else {
            HashMap::new()
        };
        let action_credit = self.action_credit;
        let key_of = move |edge: Edge| if action_credit { StateKey::Contact(edge.0, edge.1) } else { StateKey::Relay(edge.0) };
        let mut strengths: OrdMap<StateKey, f64> = OrdMap::new();
        for &(edge, value) in trace {
            let key = key_of(edge);
            strengths.insert(key, pmax(strengths.get(&key).unwrap_or(0.0), value.abs()));
        }
        let keys = strengths.keys();
        let horizon = |s: &OutcomeState| if terminal { s.terminal_reward } else { s.intermediate_reward };
        let errors: Option<HashMap<StateKey, f64>> = if self.prediction_error {
            Some(keys.iter().map(|&k| (k, reward - horizon(&self.read_state(k)))).collect())
        } else {
            None
        };
        let mut bonuses: HashMap<StateKey, f64> = HashMap::new();
        if use_curiosity {
            let mut total = Vec::new();
            for &key in &keys {
                let strength = strengths.get(&key).unwrap();
                let mut s = self.read_state(key);
                let error = pmin(1.0, (reward - s.curiosity_prediction).abs());
                s.curiosity_prediction += 0.1 * pmin(1.0, strength) * (reward - s.curiosity_prediction);
                if s.curiosity_observations == 0 {
                    s.fast_error = error;
                    s.slow_error = error;
                } else {
                    s.fast_error += 0.2 * (error - s.fast_error);
                    s.slow_error += 0.02 * (error - s.slow_error);
                }
                s.curiosity_observations += 1;
                let signal = if self.curiosity == "novelty" {
                    1.0 / (s.curiosity_observations as f64).sqrt()
                } else {
                    pmax(0.0, s.slow_error - s.fast_error)
                };
                self.write_state(key, s);
                bonuses.insert(key, 0.08 * signal);
                total.push(0.08 * signal);
            }
            self.curiosity_total += psum(total.iter().copied()) / total.len() as f64;
            self.curiosity_outcomes += 1;
        }
        let aversive_now = self.aversive && (reward < 0.0 || self.symmetric);
        let mut totals: HashMap<Id, f64> = HashMap::new();
        let mut aversive_totals: HashMap<Id, f64> = HashMap::new();
        for &((source, target), value) in trace {
            *totals.entry(target).or_insert(0.0) += precision.get(&source).copied().unwrap_or(1.0) * pmax(1.0, value.abs());
            if aversive_now {
                let weight = if self.precision_aversive { precision[&source] } else { 1.0 };
                *aversive_totals.entry(target).or_insert(0.0) += weight * pmax(1.0, value);
            }
        }
        if let Some(errors) = &errors {
            for &key in &keys {
                let delta = errors[&key];
                let mut s = self.read_state(key);
                let change = 0.1 * pmin(1.0, strengths.get(&key).unwrap()) * delta;
                if terminal {
                    s.terminal_reward += change;
                } else {
                    s.intermediate_reward += change;
                }
                self.write_state(key, s);
            }
        }
        let mut updated = false;
        for &((source, target), value) in trace {
            let key = key_of((source, target));
            let mut delta = errors.as_ref().map_or(reward, |e| e[&key]);
            if self.aversive && reward < 0.0 {
                delta = pmin(0.0, delta);
            }
            delta += bonuses.get(&key).copied().unwrap_or(0.0);
            let mut change = 0.42 * delta * value * precision.get(&source).copied().unwrap_or(1.0) / pmax(1.0, totals[&target]);
            if aversive_now {
                let weight = if self.precision_aversive { precision[&source] } else { 1.0 };
                change += 0.42 * reward * value * weight / pmax(1.0, aversive_totals[&target]);
            }
            if self.value_plasticity {
                if !terminal {
                    continue;
                }
                let prediction = self.read_state(key).terminal_reward;
                let desired = pmax(0.012, pmin(LABILE_LIMIT, 0.12 + 0.12 * (prediction + bonuses.get(&key).copied().unwrap_or(0.0))));
                change = desired - self.lattice.nodes[source].link(target).unwrap().labile;
            }
            let modulation = self.lattice.learning_factor(source, target) * self.lattice.tag_factor(source, target);
            change *= modulation;
            if change == 0.0 {
                let link = self.lattice.nodes[source].link(target).unwrap();
                if self.value_plasticity && reward < 0.0 && link.stable > link.labile && modulation != 0.0 {
                    let contradiction = self.lattice.contradiction_factor(source, target, modulation);
                    if contradiction != 0.0 {
                        self.lattice.contradict_contact(source, target, 0.04 * contradiction);
                        self.dirty_insert((source, target));
                        updated = true;
                    }
                }
                continue;
            }
            {
                let link = self.lattice.nodes[source].link_mut(target).unwrap();
                link.labile = pmax(0.012, pmin(LABILE_LIMIT, link.labile + change));
            }
            let (stable, labile) = {
                let link = self.lattice.nodes[source].link(target).unwrap();
                (link.stable, link.labile)
            };
            if change < 0.0 && ((self.aversive && reward < 0.0) || stable > labile) {
                // More established contacts integrate contradictory experiences on a slower scale.
                let decay = if self.precision_aversive { 0.04 * precision[&source] } else { 0.04 };
                let contradiction = self.lattice.contradiction_factor(source, target, modulation);
                if contradiction != 0.0 {
                    self.lattice.contradict_contact(source, target, decay * contradiction);
                }
            } else if change > 0.0 {
                let link = self.lattice.nodes[source].link_mut(target).unwrap();
                link.contradictions = (link.contradictions - 1).max(0);
                self.lattice.reinforce_context(source, target);
            }
            self.lattice.nodes[source].link_mut(target).unwrap().refresh_weight();
            self.dirty_insert((source, target));
            updated = true;
            let alternatives = if self.competitive { self.alternatives(source, target) } else { Vec::new() };
            if !alternatives.is_empty() {
                let alternative_change = -change / alternatives.len() as f64;
                for other in alternatives {
                    let factor = self.lattice.learning_factor(source, other) * self.lattice.tag_factor(source, other);
                    let adjusted = alternative_change * self.lattice.learning_factor(source, other) * self.lattice.tag_factor(source, other);
                    {
                        let alternative = self.lattice.nodes[source].link_mut(other).unwrap();
                        alternative.labile = pmax(0.012, pmin(LABILE_LIMIT, alternative.labile + adjusted));
                    }
                    let (stable, labile) = {
                        let alternative = self.lattice.nodes[source].link(other).unwrap();
                        (alternative.stable, alternative.labile)
                    };
                    if adjusted < 0.0 && stable > labile {
                        let contradiction = self.lattice.contradiction_factor(source, other, factor);
                        if contradiction != 0.0 {
                            self.lattice.contradict_contact(source, other, 0.04 * contradiction);
                        }
                    } else if adjusted > 0.0 {
                        let alternative = self.lattice.nodes[source].link_mut(other).unwrap();
                        alternative.contradictions = (alternative.contradictions - 1).max(0);
                    }
                    self.lattice.nodes[source].link_mut(other).unwrap().refresh_weight();
                    self.dirty_insert((source, other));
                }
            }
        }
        Ok(updated)
    }

    pub(super) fn adapt_terminal_bias(&mut self, reward: f64) {
        let mut activity: HashMap<Id, f64> = HashMap::new();
        for ((_, target), value) in self.eligibility.iter() {
            let current = activity.get(&target).copied().unwrap_or(0.0);
            activity.insert(target, pmax(current, value));
        }
        let rate = if self.reward_homeostasis { 0.01 * pmin(1.0, reward.abs()) } else { 0.01 };
        for controller in self.controllers.clone() {
            let total = psum(controller.iter().map(|m| activity.get(m).copied().unwrap_or(0.0)));
            if total == 0.0 {
                continue;
            }
            let size = controller.len() as f64;
            for motor in controller {
                let share = activity.get(&motor).copied().unwrap_or(0.0) / total;
                let bias = self.motor_bias[&motor];
                let updated = if self.reward_homeostasis && reward > 0.0 {
                    bias - rate * share * pmax(0.0, bias)
                } else {
                    let change = rate * (share - 1.0 / size);
                    pmax(-size, pmin(size, bias + change))
                };
                self.motor_bias.insert(motor, updated);
            }
        }
    }

    pub fn feedback(&mut self, reward: f64, terminal: bool) -> Result<()> {
        if !reward.is_finite() {
            return err("reward must be finite");
        }
        self.feedback_since_last_action = true;
        let pre_feedback_value = if self.ignore_terminal_flag {
            self.lattice.reward.as_ref().and_then(|system| system.td_value)
        } else {
            None
        };
        if self.endogenous_peak_drop_threshold > 0.0 {
            if let Some(value) = pre_feedback_value {
                self.endogenous_event_peak_value = self.endogenous_event_peak_value.max(value);
            }
        }
        let omission_boundary = self.ignore_terminal_flag
            && reward <= 0.0
            && self.endogenous_omission_threshold > 0.0
            && pre_feedback_value.is_some_and(|value| value > self.endogenous_omission_threshold);
        let peak_drop_boundary = self.ignore_terminal_flag
            && reward <= 0.0
            && self.endogenous_peak_drop_threshold > 0.0
            && self.endogenous_event_peak_value > self.endogenous_peak_drop_threshold;
        if self.ignore_terminal_flag && self.endogenous_consecutive_omissions > 0 && reward <= 0.0 {
            if self.endogenous_omissions_require_same_action {
                if self.last_outcome_motor.is_some() && self.last_outcome_motor == self.prev_omission_motor {
                    self.endogenous_consecutive_omission_streak = self.endogenous_consecutive_omission_streak.saturating_add(1);
                } else {
                    self.endogenous_consecutive_omission_streak = 1;
                }
                self.prev_omission_motor = self.last_outcome_motor;
            } else {
                self.endogenous_consecutive_omission_streak = self.endogenous_consecutive_omission_streak.saturating_add(1);
            }
        } else {
            self.endogenous_consecutive_omission_streak = 0;
            if reward > 0.0 { self.prev_omission_motor = None; }
        }
        let consecutive_omission_boundary = self.ignore_terminal_flag
            && self.endogenous_consecutive_omissions > 0
            && self.endogenous_consecutive_omission_streak >= self.endogenous_consecutive_omissions;
        let outcome_boundary = self.ignore_terminal_flag && reward.abs() > 0.1;
        let internal_boundary = outcome_boundary || omission_boundary || peak_drop_boundary || consecutive_omission_boundary;
        if omission_boundary {
            self.endogenous_omission_boundaries += 1;
        }
        if peak_drop_boundary {
            self.endogenous_peak_drop_boundaries += 1;
        }
        if consecutive_omission_boundary {
            self.endogenous_consecutive_omission_boundaries += 1;
        }
        let effective_terminal = if self.ignore_terminal_flag { internal_boundary } else { terminal };
        if self.ignore_terminal_flag && reward != 0.0 {
            self.reward_arrived_since_bootstrap = true;
        }
        if !self.ignore_terminal_flag && (effective_terminal || reward != 0.0) {
            self.last_chosen_motor = None;
            self.previous_receptors.clear();
        }
        if !self.ignore_terminal_flag && effective_terminal {
            self.clear_forward_pending();
        }
        if self.lattice.developing && self.lattice.reward.is_some() {
            let clock = self.lattice.context_clock;
            let mut system = self.lattice.reward.take().unwrap();
            let result = system.feedback(&mut self.lattice, reward, clock, effective_terminal);
            let (learning, error, deferred) = (system.learning, system.last_prediction_error, system.last_deferred);
            self.lattice.reward = Some(system);
            self.reward_updates += result?;
            self.register_failed_action(reward, error);
            self.maybe_run_cue_replay(error)?;
            let clear_on_feedback = if self.ignore_terminal_flag { internal_boundary } else { effective_terminal || reward > 0.0 };
            if clear_on_feedback && self.failed_action_clear_on_reward {
                let mut system = self.lattice.reward.take().unwrap();
                system.clear_failure_brakes(&mut self.lattice);
                self.lattice.reward = Some(system);
            }
            if effective_terminal && self.failed_action_enabled() {
                self.last_outcome_motor = None;
                if !learning {
                    self.lattice.reward.as_mut().unwrap().td_value = None;
                }
            }
            if internal_boundary {
                self.close_endogenous_boundary();
            }
            if deferred {
                // The decision chain continues; its comparison happens at the next decision.
                return Ok(());
            }
            if self.frustration_growth.is_some() {
                self.decision_drive.clear();
            }
            if self.conjunction_growth.is_some() && learning {
                self.grow_conjunction(error)?;
            }
            return Ok(());
        }
        let trace = self.eligibility.items();
        self.reward_updates += self.reward(&trace, reward, effective_terminal, true)? as i64;
        if effective_terminal {
            if self.terminal_homeostasis && reward != 0.0 {
                self.adapt_terminal_bias(reward);
            }
            self.eligibility.clear();
        }
        if internal_boundary {
            self.close_endogenous_boundary();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brain() -> Brain {
        let mut config = Config::default();
        config.associative = true;
        config.systems = vec!["reward".into()];
        config.ignore_terminal_flag = true;
        Brain::new(config).unwrap()
    }

    #[test]
    fn peak_drop_closes_after_value_erodes_before_omission() {
        let mut brain = brain();
        brain.endogenous_peak_drop_threshold = 0.15;
        brain.lattice.reward.as_mut().unwrap().td_value = Some(0.8);
        brain.feedback(0.05, true).unwrap();
        assert_eq!(brain.endogenous_boundaries, 0);

        brain.lattice.reward.as_mut().unwrap().td_value = Some(0.12);
        brain.feedback(0.0, true).unwrap();
        assert_eq!(brain.endogenous_boundaries, 1);
        assert_eq!(brain.endogenous_peak_drop_boundaries, 1);
        assert_eq!(brain.endogenous_event_peak_value, 0.0);
    }

    #[test]
    fn consecutive_omissions_close_at_configured_streak() {
        let mut brain = brain();
        brain.endogenous_consecutive_omissions = 3;
        brain.feedback(0.0, true).unwrap();
        brain.feedback(0.0, true).unwrap();
        assert_eq!(brain.endogenous_boundaries, 0);

        brain.feedback(0.0, true).unwrap();
        assert_eq!(brain.endogenous_boundaries, 1);
        assert_eq!(brain.endogenous_consecutive_omission_boundaries, 1);
        assert_eq!(brain.endogenous_consecutive_omission_streak, 0);
    }

    fn omit_after(brain: &mut Brain, motor: Id) {
        brain.last_outcome_motor = Some(motor);
        brain.feedback(0.0, false).unwrap();
    }

    #[test]
    fn legacy_consecutive_omissions_ignore_motor_identity_when_opt_out() {
        let mut brain = brain();
        brain.endogenous_consecutive_omissions = 2;
        assert!(!brain.endogenous_omissions_require_same_action);
        let motors = brain.all_motors();
        omit_after(&mut brain, motors[0]);
        assert_eq!(brain.endogenous_consecutive_omission_streak, 1);
        omit_after(&mut brain, motors[1]);
        assert_eq!(brain.endogenous_consecutive_omission_boundaries, 1);
        assert_eq!(brain.endogenous_boundaries, 1);
    }

    #[test]
    fn same_action_omissions_close_but_alternating_actions_keep_chain_open() {
        let mut repeated = brain();
        repeated.endogenous_consecutive_omissions = 2;
        repeated.endogenous_omissions_require_same_action = true;
        let motors = repeated.all_motors();
        omit_after(&mut repeated, motors[0]);
        assert_eq!(repeated.endogenous_consecutive_omission_streak, 1);
        assert_eq!(repeated.endogenous_consecutive_omission_boundaries, 0);
        omit_after(&mut repeated, motors[0]);
        assert_eq!(repeated.endogenous_consecutive_omission_boundaries, 1);
        assert_eq!(repeated.endogenous_boundaries, 1);
        assert_eq!(repeated.endogenous_consecutive_omission_streak, 0);
        assert_eq!(repeated.prev_omission_motor, None);

        let mut alternating = brain();
        alternating.endogenous_consecutive_omissions = 2;
        alternating.endogenous_omissions_require_same_action = true;
        let motors = alternating.all_motors();
        omit_after(&mut alternating, motors[0]);
        omit_after(&mut alternating, motors[1]);
        omit_after(&mut alternating, motors[0]);
        assert_eq!(alternating.endogenous_consecutive_omission_boundaries, 0);
        assert_eq!(alternating.endogenous_boundaries, 0);
        assert_eq!(alternating.endogenous_consecutive_omission_streak, 1);
        assert_eq!(alternating.prev_omission_motor, Some(motors[0]));
    }
}

impl Brain {
    pub(super) fn maybe_run_cue_replay(&mut self, error: f64) -> Result<()> {
        if !self.cue_triggered_replay || !self.last_decision_learning { return Ok(()); }
        if let Some(prediction) = self.lattice.prediction.as_mut() {
            prediction.cue_replay_trigger_checks += 1;
        }
        let Some(prediction) = self.lattice.prediction.as_ref() else { return Ok(()) };
        let clock = self.lattice.context_clock;
        if clock - prediction.last_cue_replay_tick < self.cue_replay_cooldown { return Ok(()); }
        let motors: std::collections::HashSet<Id> = self.controllers.iter().flatten().copied().collect();
        let (stable_sum, contacts) = self.last_decision_sources.iter().fold((0.0, 0usize), |(sum, n), &source| {
            // Familiarity is the mean strength of established motor contacts; absent
            // w_stable contacts are not part of the cue's consolidated pathway.
            let links = self.lattice.nodes[source].links.iter()
                .filter(|link| motors.contains(&link.target) && link.stable > 0.0);
            let mut count = 0;
            let total = links.fold(0.0, |total, link| { count += 1; total + link.stable });
            (sum + total, n + count)
        });
        let familiarity = if contacts == 0 { 0.0 } else { stable_sum / contacts as f64 };
        let paused = self.lattice.reward.as_ref().is_some_and(|reward| reward.stable_writes_paused);
        if familiarity >= 0.15 {
            self.lattice.prediction.as_mut().unwrap().cue_replay_familiar_checks += 1;
        }
        let signal = self.last_conflict_spiked || paused || error.abs() > 0.25;
        if signal { self.lattice.prediction.as_mut().unwrap().cue_replay_signal_checks += 1; }
        if familiarity < 0.15 || !signal { return Ok(()); }
        self.run_cue_replay(clock)
    }

    fn run_cue_replay(&mut self, clock: i64) -> Result<()> {
        let stimulus = self.last_decision_sources.clone();
        let suppression = self.sensory_motor_gate();
        if let Some(prediction) = self.lattice.prediction.as_mut() {
            prediction.last_cue_replay_tick = clock;
            prediction.cue_replay_bursts += 1;
        }
        for _ in 0..self.cue_replay_ticks {
            self.lattice.tick(&stimulus, false, &[], &suppression)?;
            let fired: std::collections::HashSet<Id> = self.lattice.spikes.iter().copied().collect();
            let motors: std::collections::HashSet<Id> = self.all_motors().into_iter().collect();
            let mut stabilize = Vec::new();
            for &source in &fired {
                if !self.lattice.nodes[source].kind.is_credit() { continue; }
                let strongest_motor = self.lattice.nodes[source].links.iter()
                    .filter(|link| motors.contains(&link.target) && link.stable > 0.15)
                    .max_by(|a, b| a.stable.total_cmp(&b.stable)).map(|link| link.target);
                for link in &self.lattice.nodes[source].links {
                    if link.stable > 0.15 && (fired.contains(&link.target)
                        || strongest_motor == Some(link.target)) {
                        stabilize.push((source, link.target));
                    }
                }
            }
            for (source, target) in stabilize {
                let belief = self.lattice.regime_belief();
                let stabilization = self.cue_replay_stabilization;
                if let Some(link) = self.lattice.nodes[source].link_mut(target) {
                    link.edit_stable(&belief, |link| link.stable = (link.stable
                        + stabilization * (LABILE_LIMIT - link.stable)).min(LABILE_LIMIT));
                    link.refresh_weight();
                }
                if let Some(prediction) = self.lattice.prediction.as_mut() {
                    prediction.cue_replay_reactivated_contacts += 1;
                }
            }
            if let Some(prediction) = self.lattice.prediction.as_mut() { prediction.replay_ticks += 1; }
        }
        for motor in self.all_motors() {
            self.lattice.spiked[motor] = false;
            self.lattice.spikes.retain(|&id| id != motor);
        }
        Ok(())
    }
}
