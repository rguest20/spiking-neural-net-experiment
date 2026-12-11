//! Episode boundaries, explicit research interventions, sleep and
//! structural retirement.

use super::*;

impl Brain {
    /// Reseed decision noise, as `brain.rng.seed(n)` does for matched frozen probes.
    pub fn seed_decisions(&mut self, seed: i128) {
        self.rng = PyRandom::new(seed);
    }

    /// Discard credit for an interrupted experience without inventing an outcome.
    pub fn cancel_pending_credit(&mut self) {
        self.pending_subgoal_reward = 0.0;
        self.eligibility.clear();
        if let Some(system) = self.lattice.reward.as_mut() {
            system.cancel_credit();
        }
        self.decision_edges.clear();
        self.decision_drive.clear();
        self.clear_failure_observation();
        self.clear_forward_pending();
    }

    pub fn reset_activity(&mut self) {
        self.feedback_since_last_action = true;
        self.prev_omission_motor = None;
        self.pending_subgoal_reward = 0.0;
        self.lattice.reset_activity();
        if let Some(reward) = self.lattice.reward.as_mut() { reward.reset_regime_belief(); }
        self.clear_failure_observation();
        self.clear_forward_pending();
    }

    pub fn reset_action_recency(&mut self) {
        for motor in self.all_motors() {
            self.lattice.nodes[motor].action_recency = 0.0;
        }
    }

    pub fn start_episode(&mut self) {
        self.feedback_since_last_action = true;
        self.prev_omission_motor = None;
        self.pending_subgoal_reward = 0.0;
        self.reward_arrived_since_bootstrap = false;
        self.clear_failure_observation();
        self.clear_forward_pending();
        if self.failed_action_enabled() {
            let mut system = self.lattice.reward.take().unwrap();
            system.close_chain();
            system.clear_failure_brakes(&mut self.lattice);
            self.lattice.reward = Some(system);
        }
        if self.recurrent_context {
            self.lattice.reset_activity();
        }
    }

    pub fn ablate_context(&mut self) {
        self.feedback_since_last_action = true;
        self.prev_omission_motor = None;
        self.pending_subgoal_reward = 0.0;
        self.decision_drive.clear();
        self.clear_failure_observation();
        self.reset_action_recency();
        self.lattice.reset_activity();
        if let Some(reward) = self.lattice.reward.as_mut() { reward.reset_regime_belief(); }
        self.lattice.reset_context();
    }

    pub fn ablate_associations(&mut self) -> Result<()> {
        if !self.associative {
            return err("association ablation requires associative recurrence");
        }
        let mut removed = Vec::new();
        for &position in &self.association_relays {
            let node = &mut self.lattice.nodes[position];
            let targets = std::mem::take(&mut node.association_targets);
            node.links.retain(|link| !targets.contains(&link.target));
            node.neighbours.retain(|t| !targets.contains(t));
            node.association_dirty.clear();
            removed.extend(targets.into_iter().map(|t| (position, t)));
        }
        if self.lattice.developing {
            self.lattice.discard_removed_contacts(&removed)?;
        }
        self.cancel_pending_credit();
        self.ablate_context();
        Ok(())
    }

    pub fn ablate_sequences(&mut self) -> Result<()> {
        let Some(mut prediction) = self.lattice.prediction.take() else {
            return err("sequence ablation requires prediction or replay circuitry");
        };
        let removed = prediction.ablate_sequences(&mut self.lattice);
        self.lattice.prediction = Some(prediction);
        self.lattice.discard_removed_contacts(&removed)
    }

    pub fn sleep(&mut self, compact: bool, min_idle_ticks: i64, max_weight: f64, max_channels: usize) -> Result<Option<SleepReport>> {
        if compact && self.associative {
            return err("sensory retirement is not supported with associative recurrent connections");
        }
        self.sleeps += 1;
        self.eligibility.clear();
        let mut dirty = self.take_dirty();
        dirty.sort_by_key(|&(s, t)| (self.lattice.pos(s), self.lattice.pos(t)));
        for (source, target) in dirty {
            self.consolidations += self.lattice.consolidate_reward_contact(source, target) as i64;
        }
        self.lattice.reset_activity();
        if self.associative {
            let belief = self.lattice.regime_belief();
            for position in self.association_relays.clone() {
                self.consolidations += self.lattice.nodes[position].consolidate_associations(&belief);
            }
            self.lattice.intrinsic_sleep();
        }
        if !compact {
            return Ok(None);
        }
        let motors: HashSet<Id> = self.all_motors().into_iter().collect();
        let mut incoming: HashMap<Id, HashSet<Id>> = HashMap::new();
        for (source, node) in self.lattice.nodes.iter().enumerate() {
            if !node.alive {
                continue;
            }
            for &target in node.neighbours.iter().chain(node.links.iter().map(|l| &l.target)) {
                incoming.entry(target).or_default().insert(source);
            }
        }
        let mut retired = 0;
        let mut removed: HashSet<Id> = HashSet::new();
        for (key, receptor) in self.shared_receptors.clone() {
            if retired >= max_channels {
                break;
            }
            if key.is_empty() {
                continue;
            }
            let copies = self.receptor_copies[&receptor].clone();
            let relays: Vec<Id> = copies.iter().map(|&c| self.lattice.id((-1, self.lattice.pos(c).1)).unwrap()).collect();
            let positions: HashSet<Id> = copies.iter().chain(relays.iter()).copied().collect();
            if positions.iter().any(|p| incoming.get(p).is_some_and(|s| s.iter().any(|x| !positions.contains(x)))) {
                continue;
            }
            if copies.iter().zip(&relays).any(|(&c, &r)| {
                let node = &self.lattice.nodes[c];
                node.neighbours != [r] || node.links.len() != 1 || node.links[0].target != r
            }) {
                continue;
            }
            let clock = self.lattice.context_clock;
            let unsafe_relay = relays.iter().any(|&r| {
                let node = &self.lattice.nodes[r];
                node.kind != Kind::Activity
                    || node.fixed_infrastructure
                    || clock - node.last_spike_tick < min_idle_ticks
                    || node.neighbours.iter().chain(node.links.iter().map(|l| &l.target)).any(|t| !motors.contains(t) && Some(*t) != node.self_recurrence)
                    || node.links.iter().any(|l| !l.plastic || pmax(pmax(l.weight.abs(), l.labile.abs()), l.stable.abs()) > max_weight)
            });
            if unsafe_relay {
                continue;
            }
            removed.extend(positions);
            self.shared_receptors.retain(|(k, _)| *k != key);
            self.shared_index.remove(&key);
            self.receptor_copies.remove(&receptor);
            for menu in 0..self.controllers.len() {
                self.receptors.remove(&(menu, key.clone()));
            }
            retired += 1;
        }
        if !removed.is_empty() {
            self.lattice.remove_nodes(&removed);
            let map = self.lattice.compact()?;
            self.remap_cells(&map);
        }
        let remaining = self.lattice.nodes.iter().filter(|n| n.alive).count();
        Ok(Some(SleepReport { retired_channels: retired, retired_nodes: removed.len(), remaining_nodes: remaining }))
    }

    /// Renumber brain-level cell references after the lattice released retired cells.
    pub(super) fn remap_cells(&mut self, map: &[Option<Id>]) {
        let keep = |id: Id| map[id];
        let edge = |(s, t): Edge| Some((keep(s)?, keep(t)?));
        for id in &mut self.conflict_cells {
            *id = keep(*id).expect("conflict cells are fixed infrastructure");
        }
        for controller in self.controllers.iter_mut() {
            *controller = controller.iter().map(|&id| keep(id).expect("motors are never retired")).collect();
        }
        self.receptors = self.receptors.drain().filter_map(|(k, id)| keep(id).map(|id| (k, id))).collect();
        self.shared_receptors = self.shared_receptors.drain(..).filter_map(|(k, id)| keep(id).map(|id| (k, id))).collect();
        self.shared_index = self.shared_index.drain().filter_map(|(k, id)| keep(id).map(|id| (k, id))).collect();
        self.receptor_copies = self.receptor_copies.drain()
            .filter_map(|(id, copies)| keep(id).map(|id| (id, copies.iter().filter_map(|&c| keep(c)).collect())))
            .collect();
        self.motor_bias = self.motor_bias.drain().filter_map(|(id, v)| keep(id).map(|id| (id, v))).collect();
        let mut eligibility = OrdMap::new();
        for (e, v) in self.eligibility.iter() {
            if let Some(e) = edge(e) {
                eligibility.insert(e, v);
            }
        }
        self.eligibility = eligibility;
        self.dirty = self.dirty.drain().filter_map(edge).collect();
        self.decision_edges = self.decision_edges.drain(..).filter_map(edge).collect();
        let mut drive = OrdMap::new();
        for (id, v) in self.decision_drive.iter() {
            if let Some(id) = keep(id) {
                drive.insert(id, v);
            }
        }
        self.decision_drive = drive;
        self.exposures = self.exposures.drain().filter_map(|(id, v)| keep(id).map(|id| (id, v))).collect();
        for list in [&mut self.association_relays, &mut self.interneurons, &mut self.memory_cells,
                     &mut self.conjunction_cells, &mut self.last_decision_sources] {
            *list = list.iter().filter_map(|&id| keep(id)).collect();
        }
    }

    pub fn network_size(&self) -> (usize, usize) {
        let alive = self.lattice.nodes.iter().filter(|n| n.alive);
        let (mut neurons, mut synapses) = (0, 0);
        for node in alive {
            neurons += 1;
            synapses += node.links.len();
        }
        (neurons, synapses)
    }
}
