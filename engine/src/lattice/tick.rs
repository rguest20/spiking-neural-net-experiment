//! Spiking propagation: drive accumulation, winner-take-all competition
//! and the base/associative tick loops.

use super::*;

impl Lattice {
    // ----- ticks -----------------------------------------------------------

    #[inline]
    pub(super) fn add_drive(&mut self, target: Id, value: f64) {
        if !self.has_drive[target] {
            self.has_drive[target] = true;
            self.drive[target] = 0.0;
            self.drive_list.push(target);
        }
        self.drive[target] += value;
    }

    #[inline]
    pub(super) fn get_drive(&self, id: Id) -> f64 {
        if self.has_drive[id] {
            self.drive[id]
        } else {
            0.0
        }
    }

    pub(super) fn base_competition_losers(&self, competition: &[Id], losers: &mut HashSet<Id>) {
        let mut winner: Option<Id> = None;
        let mut best = 0.0;
        for &position in competition {
            let node = &self.nodes[position];
            if node.refractory != 0 {
                continue;
            }
            let key = node.potential * node.membrane_retention + self.get_drive(position);
            if winner.is_none() || key > best {
                winner = Some(position);
                best = key;
            }
        }
        if let Some(winner) = winner {
            for &position in competition {
                if position != winner {
                    losers.insert(position);
                }
            }
        }
    }

    pub(super) fn competition_losers(&self, competition: &[Id]) -> HashSet<Id> {
        let mut losers = HashSet::new();
        self.base_competition_losers(competition, &mut losers);
        if !self.developing {
            return losers;
        }
        if !self.memory_gate.is_empty() {
            let replaying = self.prediction.as_ref().is_some_and(|p| p.replay_active);
            if !competition.is_empty() && !replaying {
                self.base_competition_losers(&self.memory_gate, &mut losers);
            } else {
                losers.extend(self.memory_gate.iter().copied());
            }
        }
        if !self.local_gate_nodes.is_empty() {
            let mut local: HashSet<Id> = self.local_gate_nodes.iter().copied().filter(|&id| self.has_drive[id]).collect();
            for &(keep, release) in &self.active_local_gates {
                local.remove(&keep);
                local.remove(&release);
                self.base_competition_losers(&[keep, release], &mut local);
            }
            losers.extend(local);
        }
        losers
    }

    pub(super) fn assigned_losers(&self, competition: &[Id]) -> HashSet<Id> {
        let mut losers = self.competition_losers(competition);
        if let Some(rule) = &self.gate_override {
            if competition.contains(&rule.move_motor) {
                losers.remove(&rule.keep);
                losers.insert(rule.release);
            } else if rule.report_motors.iter().any(|m| competition.contains(m)) {
                losers.remove(&rule.release);
                losers.insert(rule.keep);
            }
        }
        losers
    }

    /// `SpikingLattice.tick` plus the IntrinsicLattice wake counting.
    pub(super) fn base_tick(&mut self, stimulus: &[Id], learning: bool, competition: &[Id], currents: &Currents) -> Result<()> {
        self.context_clock += 1;
        let clock = self.context_clock;
        if let Some(treatment) = self.treatment.as_mut() {
            if treatment.training {
                treatment.window += 1;
                treatment.count("ticks", 1);
                for &source in &self.spikes {
                    let node = &self.nodes[source];
                    treatment.count("synaptic_transmissions", node.links.len() as i64);
                    if treatment.track_paths {
                        treatment.propagated.extend(node.links.iter().map(|l| (source, l.target)));
                    }
                }
            }
        }
        for &id in &self.drive_list {
            self.has_drive[id] = false;
        }
        self.drive_list.clear();
        for &id in stimulus {
            if !self.has_drive[id] {
                self.has_drive[id] = true;
                self.drive_list.push(id);
            }
            self.drive[id] = 1.25;
        }
        let context = self.context_mode.on;
        let mut participating: Vec<(Id, usize, f64)> = Vec::new();
        let sources = self.spikes.clone();
        for &source in &sources {
            for index in 0..self.nodes[source].links.len() {
                let weight = self.effective_weight_at(source, index);
                if let Some(log) = self.incoming_log.as_mut() {
                    log.push((source, self.nodes[source].links[index].target, self.nodes[source].links[index].weight, weight));
                }
                let link = &self.nodes[source].links[index];
                let (target, plastic) = (link.target, link.plastic);
                self.add_drive(target, weight);
                if context && plastic {
                    participating.push((source, index, self.context_sample(source, target)));
                }
            }
        }
        for &(target, current) in &currents.entries {
            self.add_drive(target, current);
        }
        let losers = self.assigned_losers(competition);
        let mut positions: Vec<Id> = self.pending_list.clone();
        for &id in &self.drive_list {
            if !self.pending[id] {
                positions.push(id);
            }
        }
        for &id in &self.spikes {
            self.spiked[id] = false;
        }
        let mut next_spikes = Vec::new();
        let mut next_pending = Vec::new();
        for id in positions {
            if !self.nodes[id].alive {
                continue;
            }
            let inhibited = losers.contains(&id);
            let drive = if inhibited { 0.0 } else { self.get_drive(id) };
            let node = &mut self.nodes[id];
            let fired = if let Some(current) = currents.integrated.iter().find(|c| c.target == id) {
                current.fired
            } else {
                node.integrate(drive, inhibited, clock)
            };
            if fired {
                next_spikes.push(id);
            }
            if node.has_pending_state() {
                next_pending.push(id);
            }
        }
        for &id in &self.pending_list {
            self.pending[id] = false;
        }
        self.sort_by_pos(&mut next_spikes);
        for &id in &next_spikes {
            self.spiked[id] = true;
        }
        self.spikes = next_spikes;
        if context {
            let (tag_generation, context_generation) = (self.tag_generation, self.context_generation);
            for (source, index, sample) in participating {
                let link = &mut self.nodes[source].links[index];
                let state = link.context.get_or_insert_with(Box::default);
                state.tag_tick = clock;
                state.tag_generation = tag_generation;
                state.sample = sample;
                state.sample_generation = context_generation;
            }
            let spikes = self.spikes.clone();
            for &id in &spikes {
                let activity = self.context_activity(id) * 0.75 + 0.25;
                let node = &mut self.nodes[id];
                node.context_activity = activity;
                node.context_tick = clock;
                node.context_generation = context_generation;
            }
            for &source in &spikes {
                for index in 0..self.nodes[source].links.len() {
                    let (target, plastic) = {
                        let link = &self.nodes[source].links[index];
                        (link.target, link.plastic)
                    };
                    if plastic && self.spiked[target] {
                        let sample = self.context_sample(source, target);
                        let state = self.nodes[source].links[index].context.get_or_insert_with(Box::default);
                        state.tag_tick = clock;
                        state.tag_generation = tag_generation;
                        state.sample = sample;
                        state.sample_generation = context_generation;
                    }
                }
            }
        }
        for &id in &next_pending {
            self.pending[id] = true;
        }
        self.pending_list = next_pending;
        if learning {
            for &id in &self.spikes {
                self.excitatory[id] = !self.nodes[id].inhibitory;
            }
            let belief = self.regime_belief();
            let mut learners: Vec<Id> = self.spikes.clone();
            learners.extend(self.eligibility_list.iter().copied().filter(|&id| !self.spiked[id]));
            for id in learners {
                if !self.nodes[id].alive {
                    continue;
                }
                let modulation: Modulation = if context {
                    let node = &self.nodes[id];
                    Some(
                        (0..node.links.len())
                            .filter(|&i| node.links[i].plastic)
                            .map(|i| (node.links[i].target, self.learning_factor_at(id, i) * self.tag_factor_at_mode(id, i)))
                            .collect(),
                    )
                } else {
                    None
                };
                let fired = self.spiked[id];
                let trace = self.eligibility[id];
                {
                    let input = LearnInput { spiked: &self.spiked, excitatory: &self.excitatory,
                                             evidence: self.evidence.as_ref(), belief: &belief };
                    self.nodes[id].learn(&input, fired, trace, &modulation)?;
                }
                if let Some(values) = &modulation {
                    if fired {
                        let targets: Vec<Id> = self.nodes[id]
                            .links
                            .iter()
                            .filter(|link| link.plastic && self.excitatory[link.target])
                            .map(|link| link.target)
                            .collect();
                        for target in targets {
                            let factor = values.iter().find(|(t, _)| *t == target).map(|(_, f)| *f).unwrap_or(1.0);
                            if factor != 0.0 {
                                self.reinforce_context(id, target);
                            }
                        }
                    }
                }
            }
            for &id in &self.spikes {
                self.excitatory[id] = false;
            }
        }
        let mut next = Vec::new();
        for &id in &self.eligibility_list {
            let value = self.eligibility[id] * 0.6;
            if value >= 0.1 && !self.spiked[id] {
                self.eligibility[id] = value;
                next.push(id);
            } else {
                self.eligibility[id] = 0.0;
            }
        }
        for &id in &self.spikes {
            self.eligibility[id] = 1.0;
            next.push(id);
        }
        self.eligibility_list = next;
        if let Some(treatment) = self.treatment.as_mut() {
            if treatment.training {
                let blank = stimulus.is_empty() && currents.is_empty();
                for &id in &self.spikes {
                    *treatment.spike_counts.entry(id).or_insert(0) += 1;
                    if blank {
                        *treatment.blank_spikes.entry(id).or_insert(0) += 1;
                    }
                }
            }
        }
        if self.intrinsic_learning {
            for &id in &self.drive_list {
                if self.drive[id] > 0.0 && self.reference_thresholds[id].is_some() {
                    if !self.has_wake[id] {
                        self.has_wake[id] = true;
                        self.wake_list.push(id);
                    }
                    self.wake[id].driven_ticks += 1;
                    self.wake[id].driven_spikes += self.spiked[id] as i64;
                }
            }
        }
        Ok(())
    }

    pub(super) fn learning_factor_at(&self, source: Id, index: usize) -> f64 {
        if self.context_mode.plasticity {
            self.context_factor_at(source, index, true)
        } else {
            1.0
        }
    }

    pub(super) fn tag_factor_at_mode(&self, source: Id, index: usize) -> f64 {
        if self.context_mode.tags {
            self.tag_factor_at(source, index)
        } else {
            1.0
        }
    }

    pub fn intrinsic_sleep(&mut self) -> i64 {
        let mut updates = 0;
        if self.intrinsic_learning {
            for &id in &self.wake_list {
                let activity = self.wake[id];
                if activity.driven_ticks < 4 {
                    continue;
                }
                let response = activity.driven_spikes as f64 / activity.driven_ticks as f64;
                if (0.25..=0.75).contains(&response) {
                    continue;
                }
                let Some(reference) = self.reference_thresholds[id] else { continue };
                let node = &mut self.nodes[id];
                let step = reference * if response > 0.75 { 0.0025 } else { -0.0025 };
                let threshold = pmax(reference * 0.9, pmin(reference * 1.1, node.threshold + step));
                updates += (threshold != node.threshold) as i64;
                node.threshold = threshold;
            }
        }
        for &id in &self.wake_list {
            self.wake[id] = WakeActivity::default();
            self.has_wake[id] = false;
        }
        self.wake_list.clear();
        updates
    }

    /// `AssociativeLattice.tick`
    pub(super) fn associative_tick(&mut self, stimulus: &[Id], learning: bool, competition: &[Id], currents: &Currents) -> Result<()> {
        self.intrinsic_learning = learning;
        if let Some(evidence) = self.evidence.as_mut() {
            let tick = self.context_clock + 1;
            evidence.tick = tick;
            for &sensor in &self.spikes {
                if let Some(&relay) = self.sensory_inputs.get(&sensor) {
                    evidence.last_input.insert(relay, tick);
                    evidence.last_any = Some(tick);
                }
            }
        }
        self.base_tick(stimulus, learning, competition, currents)?;
        let clock = self.context_clock;
        for &id in &self.spikes {
            self.last_spike[id] = Some(clock);
        }
        if learning {
            self.learning_ticks += 1;
            if self.learning_ticks % 64 == 0 {
                self.intrinsic_updates += self.intrinsic_sleep();
                let mut total = 0;
                let belief = self.regime_belief();
                for node in self.nodes.iter_mut() {
                    if node.alive && node.kind == Kind::Associative {
                        total += node.consolidate_associations(&belief);
                    }
                }
                self.association_consolidations += total;
            }
        }
        Ok(())
    }

    pub fn tick(&mut self, stimulus: &[Id], learning: bool, competition: &[Id], currents: &Currents) -> Result<()> {
        let recording = self.tick_log.is_some();
        let mut record = None;
        if recording {
            let cells = (0..self.nodes.len())
                .filter(|&id| self.nodes[id].alive)
                .map(|id| {
                    let n = &self.nodes[id];
                    let early = currents.integrated.iter().find(|c| c.target == id);
                    (id, early.map_or(n.potential, |c| c.potential),
                     early.map_or(n.refractory, |c| c.refractory), n.threshold,
                     early.map_or(n.adaptation, |c| c.adaptation), n.membrane_retention, n.adaptation_decay)
                })
                .collect();
            record = Some(TickRecord { clock: 0, previous: self.spikes.clone(), fired: Vec::new(), incoming: Vec::new(), cells, drive: Vec::new() });
            self.incoming_log = Some(Vec::new());
        }
        let result = if self.developing {
            self.developing_tick(stimulus, learning, competition, currents)
        } else if self.associative {
            self.associative_tick(stimulus, learning, competition, currents)
        } else {
            self.base_tick(stimulus, learning, competition, currents)
        };
        if let Some(mut record) = record {
            record.clock = self.context_clock;
            record.fired = self.spikes.clone();
            record.incoming = self.incoming_log.take().unwrap_or_default();
            record.drive = record.cells.iter().map(|c| self.driven(c.0).unwrap_or(0.0)).collect();
            self.tick_log.as_mut().unwrap().push(record);
        }
        result
    }
}
