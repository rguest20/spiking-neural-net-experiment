//! Developing lattice: short-term dynamics, motor/relay registration,
//! local memory gates and the developing tick loop.

use super::*;

impl Lattice {
    // ----- developing lattice ----------------------------------------------

    pub fn attach_dynamics(&mut self, edges: &[Edge]) {
        if !self.short_term {
            return;
        }
        for &edge in edges {
            if !self.dynamics.contains_key(&edge) {
                let facilitation = self.rng.choice(&[8.0, 32.0, 128.0]);
                let recovery = self.rng.choice(&[12.0, 48.0, 192.0]);
                self.dynamics.insert(edge, Dynamics::new(facilitation, recovery, 0.2));
            }
        }
    }

    pub fn register_motor(&mut self, motor: Id) -> Result<()> {
        if !self.motors.insert(motor) {
            return Ok(());
        }
        if let Some(reward) = self.reward.as_mut() {
            reward.motors.insert(motor);
        }
        if let Some(mut prediction) = self.prediction.take() {
            let edges = prediction.register_motor(self, motor);
            let node = prediction.motor_nodes.get(&motor).copied();
            self.prediction = Some(prediction);
            self.attach_dynamics(&edges?);
            if let Some(node) = node {
                if self.reward.is_some() {
                    self.register_reward_source(node)?;
                }
            }
        }
        Ok(())
    }

    pub fn register_relay(&mut self, relay: Id) -> Result<()> {
        if self.nodes[relay].kind != Kind::Associative {
            return err("a developing sensory relay must support associative learning");
        }
        let targets = self.nodes[relay].association_targets.clone();
        let mut edges: Vec<Edge> = targets.iter().map(|&t| (relay, t)).collect();
        edges.extend(targets.iter().map(|&t| (t, relay)));
        self.attach_dynamics(&edges);
        let mut feature = None;
        if let Some(mut prediction) = self.prediction.take() {
            let edges = prediction.register_relay(self, relay);
            feature = prediction.feature_node(relay);
            self.prediction = Some(prediction);
            self.attach_dynamics(&edges?);
        }
        if self.reward.is_some() {
            self.register_reward_source(relay)?;
            if let Some(feature) = feature {
                self.register_reward_source(feature)?;
            }
        }
        Ok(())
    }

    pub fn register_reward_source(&mut self, source: Id) -> Result<()> {
        let mut reward = self.reward.take().expect("reward system");
        let result = reward.register_source(self, source);
        self.reward = Some(reward);
        result
    }

    pub fn register_actor_source(&mut self, source: Id) -> Result<()> {
        let node = &self.nodes[source];
        if !node.kind.is_credit() || node.fixed_infrastructure {
            return err("actor sources must be plastic credit relays");
        }
        if node.inhibitory && !node.kind.is_interneuron() {
            return err("inhibitory actor sources must be readout interneurons");
        }
        self.reward.as_mut().expect("reward system").sources.insert(source);
        Ok(())
    }

    pub fn register_local_memory_gate(&mut self, memory: Pos) -> Result<(Id, Id)> {
        let column = memory.1;
        let mut ids = Vec::new();
        for row in [-12, -13] {
            let mut cell = Node::new((row, column), Kind::MemoryGate, vec![]);
            cell.refractory_ticks = 0;
            cell.membrane_retention = 0.0;
            ids.push(self.add_node(cell)?);
        }
        let gate = (ids[0], ids[1]);
        let memory_id = self.id(memory).expect("memory cell");
        self.local_memory_gates.insert(memory_id, gate);
        self.local_gate_inputs.insert(gate.0, HashSet::new());
        self.local_gate_nodes.insert(gate.0);
        self.local_gate_nodes.insert(gate.1);
        Ok(gate)
    }

    pub(super) fn recruit_gate_inputs(&mut self, gate: (Id, Id), nearby: &[Id]) -> Result<()> {
        for &source in nearby {
            let recruited = self.local_gate_inputs.get_mut(&gate.0).unwrap();
            if recruited.len() >= 12 {
                break;
            }
            if !recruited.insert(source) {
                continue;
            }
            let relay = &mut self.nodes[source];
            relay.neighbours.push(gate.0);
            relay.neighbours.push(gate.1);
            relay.forge_link(gate.0, 0.12, true)?;
            relay.forge_link(gate.1, 0.12, true)?;
        }
        Ok(())
    }

    pub(super) fn local_gate_currents(&mut self, learning: bool) -> (f64, f64) {
        if !learning {
            return (1.5, 1.5);
        }
        if self.gumbel_gate_noise {
            let first = -0.2 * (-(pmax(1e-15, self.gate_rng.random())).ln()).ln();
            let second = -0.2 * (-(pmax(1e-15, self.gate_rng.random())).ln()).ln();
            // A common offset preserves the competition while keeping both drives above threshold.
            let base = 1.5 - pmin(pmin(0.0, first), second);
            return (base + first, base + second);
        }
        let first = 1.5 + self.gate_rng.uniform(-0.2, 0.2);
        let second = 1.5 + self.gate_rng.uniform(-0.2, 0.2);
        (first, second)
    }

    pub fn discard_removed_contacts(&mut self, edges: &[Edge]) -> Result<()> {
        for edge in edges {
            self.dynamics.remove(edge);
            self.transmission_gains.remove(edge);
            self.reward_dirty.remove(edge);
        }
        if let Some(mut reward) = self.reward.take() {
            let result = reward.discard_removed_contacts(self, edges);
            self.reward = Some(reward);
            result?;
        }
        Ok(())
    }

    pub(super) fn developing_tick(&mut self, stimulus: &[Id], learning: bool, competition: &[Id], currents: &Currents) -> Result<()> {
        let tick = self.context_clock + 1;
        let previous = self.spikes.clone();
        self.transmission_gains.clear();
        for &source in &previous {
            for index in 0..self.nodes[source].links.len() {
                let edge = (source, self.nodes[source].links[index].target);
                if let Some(state) = self.dynamics.get_mut(&edge) {
                    let gain = state.release(tick);
                    self.transmission_gains.insert(edge, gain);
                }
            }
        }
        let mut combined = currents.clone();
        if let Some(reward) = self.reward.as_mut() {
            for (target, current) in reward.pending_currents(tick)? {
                combined.add(target, current);
            }
        }
        if let Some(prediction) = self.prediction.as_mut() {
            for (target, current) in prediction.currents(&self.nodes, tick, !stimulus.is_empty(), learning) {
                combined.add(target, current);
            }
        }
        let replaying = self.prediction.as_ref().is_some_and(|p| p.replay_active);
        let mut inactive: Vec<Id> = if replaying {
            self.motors.iter().copied().collect()
        } else {
            self.motors.iter().copied().filter(|m| !competition.contains(m)).collect()
        };
        self.sort_by_pos(&mut inactive);
        if !competition.is_empty() && !self.memory_gate.is_empty() {
            for i in 0..self.memory_gate.len() {
                let noise = if learning { self.gate_rng.uniform(-0.2, 0.2) } else { 0.0 };
                combined.set(self.memory_gate[i], 1.5 + noise);
            }
        }
        self.active_local_gates.clear();
        if !competition.is_empty() && !replaying && !self.local_memory_gates.is_empty() {
            let mut holds: Vec<Id> = previous.iter().copied().filter(|id| self.local_memory_gates.contains_key(id)).collect();
            self.sort_by_pos(&mut holds);
            self.active_local_gates = holds.iter().map(|id| self.local_memory_gates[id]).collect();
            if learning && !self.active_local_gates.is_empty() {
                // Actively firing sensory relays can form a bounded set of contextual contacts.
                let nearby: Vec<Id> = previous.iter().copied().filter(|&id| self.nodes[id].kind == Kind::Associative).collect();
                for gate in self.active_local_gates.clone() {
                    self.recruit_gate_inputs(gate, &nearby)?;
                }
            }
            for (keep, release) in self.active_local_gates.clone() {
                let (first, second) = self.local_gate_currents(learning);
                combined.set(keep, first);
                combined.set(release, second);
            }
        }
        for motor in inactive {
            let incoming = psum(previous.iter().filter_map(|&source| {
                self.nodes[source].link_index(motor).map(|i| pmax(0.0, self.effective_weight_at(source, i)))
            }));
            combined.set(motor, -1.0 - self.nodes[motor].potential - incoming);
        }
        self.associative_tick(stimulus, learning, competition, &combined)?;
        if let Some(mut prediction) = self.prediction.take() {
            let result = prediction.observe_tick(self, &previous, tick, learning);
            self.prediction = Some(prediction);
            result?;
        }
        if let Some(mut reward) = self.reward.take() {
            let result = reward.observe_tick(self, &previous, tick, learning);
            self.reward = Some(reward);
            result?;
        }
        if learning && self.learning_ticks % 64 == 0 {
            let dirty: Vec<Edge> = self.reward_dirty.drain().collect();
            for (source, target) in dirty {
                let node = &mut self.nodes[source];
                if node.link_index(target).is_none() {
                    continue;
                }
                if node.kind == Kind::Sequence && node.sequence_targets.contains(&target) {
                    continue;
                }
                if node.kind == Kind::Associative && node.association_targets.contains(&target) {
                    continue;
                }
                if node.link(target).unwrap().is_replay() && self.consolidate_reward_contact(source, target) {
                    let link = self.nodes[source].link(target).unwrap();
                    if link.soft_capture.is_some() && (link.labile - link.stable).abs() > 1e-6 {
                        self.reward_dirty.insert((source, target));
                    }
                }
            }
        }
        Ok(())
    }

    /// Research intervention: replace the current spike set.
    pub fn set_spikes(&mut self, ids: &[Id]) {
        for &id in &self.spikes {
            self.spiked[id] = false;
        }
        let mut ids = ids.to_vec();
        ids.sort_by_key(|&id| self.nodes[id].pos);
        ids.dedup();
        for &id in &ids {
            self.spiked[id] = true;
        }
        self.spikes = ids;
    }

    /// Research intervention: set a cell's recent-firing trace.
    pub fn set_trace(&mut self, id: Id, value: f64) {
        if self.eligibility[id] == 0.0 && value != 0.0 {
            self.eligibility_list.push(id);
        }
        self.eligibility[id] = value;
        if value == 0.0 {
            self.eligibility_list.retain(|&other| other != id);
        }
    }

    /// Research intervention: remove short-term synaptic dynamics.
    pub fn clear_dynamics(&mut self) {
        self.dynamics.clear();
        self.transmission_gains.clear();
    }

    /// Drive a cell received on the last tick, if it received any.
    pub fn driven(&self, id: Id) -> Option<f64> {
        if self.has_drive[id] {
            Some(self.drive[id])
        } else {
            None
        }
    }

    /// Wake-time driven ticks and spikes counted for intrinsic regulation.
    pub fn wake_counts(&self, id: Id) -> Option<(i64, i64)> {
        if self.has_wake[id] {
            Some((self.wake[id].driven_ticks, self.wake[id].driven_spikes))
        } else {
            None
        }
    }

    /// Total drive each cell received on the last tick (zero if it received none).
    pub fn last_drive(&self, id: Id) -> f64 {
        self.get_drive(id)
    }

    pub fn snapshot_spikes(&self) -> Vec<Pos> {
        self.spikes.iter().map(|&id| self.nodes[id].pos).collect()
    }
}
