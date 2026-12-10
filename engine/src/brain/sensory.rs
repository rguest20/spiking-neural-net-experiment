//! Sensory channel growth: receptors, associative relays, interneurons,
//! working-memory cells and error-driven conjunction cells.

use super::*;

const SUBGOAL_MIN_OBSERVED: u32 = 2;
const SUBGOAL_MIN_PRECISION: f64 = 0.70;
const SUBGOAL_MAX_PULSE: f64 = 0.50;

impl Brain {
    /// A fixed, isolated coincidence monitor; allocating it consumes no random draws.
    pub(super) fn allocate_conflict_cell(&mut self, menu: usize) -> Result<()> {
        let cell = Node::new((-14, menu as i32), Kind::Conflict, vec![]);
        self.conflict_cells.push(self.lattice.add_node(cell)?);
        Ok(())
    }

    /// Controllable-subgoal salience of the observation that followed the brain's own action.
    ///
    /// Each newly appeared, non-bias sensory relay is scored by its forward-model precision
    /// (zero until it has followed `SUBGOAL_MIN_OBSERVED` learned transitions, and ignored below
    /// `SUBGOAL_MIN_PRECISION`) times its rarity `1 / (1 + exposures / 8)`. The pulse is the gain
    /// times the strongest salience, capped. Only local precision and habituation are read.
    pub(super) fn controllable_subgoal_pulse(&self) -> f64 {
        let Some(prediction) = self.lattice.prediction.as_ref() else { return 0.0 };
        let Some(model) = prediction.forward.as_ref() else { return 0.0 };
        let bias = self.shared_index.get(&[][..]).map(|id| &self.receptor_copies[id]);
        let mut strongest = 0.0;
        for &sensor in &self.current_receptors {
            if self.previous_receptors.binary_search(&sensor).is_ok() || bias.is_some_and(|copies| copies.contains(&sensor)) {
                continue;
            }
            let Some(relay) = self.lattice.id((-1, self.lattice.pos(sensor).1)) else { continue };
            let Some(feature) = prediction.feature_node(relay) else { continue };
            let precision = model.experienced_precision(feature, SUBGOAL_MIN_OBSERVED);
            if precision < SUBGOAL_MIN_PRECISION {
                continue;
            }
            let rarity = 1.0 / (1.0 + self.exposures.get(&relay).copied().unwrap_or(0) as f64 / 8.0);
            strongest = pmax(strongest, precision * rarity);
        }
        pmin(self.subgoal_dopamine_gain * strongest, SUBGOAL_MAX_PULSE)
    }

    // ----- sensory channels ------------------------------------------------

    pub(super) fn sensory_keys(&self, features: &[String]) -> Vec<Vec<String>> {
        let mut sorted = features.to_vec();
        sorted.sort();
        sorted.dedup();
        let mut keys = vec![Vec::new()];
        keys.extend(sorted.iter().map(|f| vec![f.clone()]));
        if !self.associative {
            for i in 0..sorted.len() {
                for j in i + 1..sorted.len() {
                    keys.push(vec![sorted[i].clone(), sorted[j].clone()]);
                }
            }
        }
        keys
    }

    /// Reject action-group indices that do not exist.
    pub fn check_menu(&self, menu: usize) -> Result<()> {
        if menu < self.controllers.len() {
            Ok(())
        } else {
            err(format!("action group {menu} does not exist ({} registered)", self.controllers.len()))
        }
    }

    pub fn encode(&mut self, features: &[String], menu: usize, grow: bool) -> Result<Vec<Id>> {
        self.check_menu(menu)?;
        let mut active: Vec<Id> = Vec::new();
        for key in self.sensory_keys(features) {
            let index = (menu, key);
            if !self.receptors.contains_key(&index) && grow {
                self.add_receptor(index.1.clone())?;
            }
            if let Some(&receptor) = self.receptors.get(&index) {
                if !active.contains(&receptor) {
                    active.push(receptor);
                }
            }
        }
        Ok(active.iter().flat_map(|r| self.receptor_copies[r].iter().copied()).collect())
    }

    pub fn add_receptor(&mut self, key: Vec<String>) -> Result<()> {
        if self.shared_index.contains_key(&key) {
            return Ok(());
        }
        let first = self.next_receptor_column;
        self.next_receptor_column += self.relay_copies as i32;
        let motors = self.all_motors();
        let replay_or_prediction = self.systems.iter().any(|s| s == "replay" || s == "prediction");
        let clock = self.lattice.context_clock;
        let mut sensors = Vec::new();
        for copy in 0..self.relay_copies as i32 {
            let column = first + copy;
            let relay_pos: Pos = (-1, column);
            // Ids are allocated in order: sensor, then relay.
            let sensor_id = self.lattice.nodes.len();
            let relay_id = sensor_id + 1;
            let mut sensor = Node::new((0, column), Kind::Plain, vec![relay_id]);
            sensor.fixed_infrastructure = true;
            sensor.forge_link(relay_id, 1.1, false)?;
            let mut relay = if self.associative {
                let mut relay = Node::new(relay_pos, Kind::Associative, motors.clone());
                relay.refractory_ticks = 0;
                relay.adaptation_rate = 0.05;
                relay.association_rate = if replay_or_prediction { 0.01 } else { 0.08 };
                relay
            } else if self.recurrent_context {
                let mut neighbours = motors.clone();
                neighbours.push(relay_id);
                let mut relay = Node::new(relay_pos, Kind::Activity, neighbours);
                relay.threshold = 0.5;
                relay.refractory_ticks = 0;
                relay.adaptation_rate = 0.05;
                relay.potentiation_rate = 0.1;
                relay.synaptic_retention = 1.0;
                relay.self_recurrence = Some(relay_id);
                relay.last_spike_tick = clock;
                relay
            } else {
                let mut relay = Node::new(relay_pos, Kind::Activity, motors.clone());
                relay.last_spike_tick = clock;
                relay
            };
            for controller in &self.controllers {
                for &target in controller {
                    let jitter = self.initialization.choice(&INITIAL_JITTER);
                    relay.forge_link(target, 0.12 + jitter, true)?;
                    relay.link_mut(target).unwrap().prediction.activity_average = 1.0 / controller.len() as f64;
                }
            }
            let sensor_id_actual = self.lattice.add_node(sensor)?;
            let relay_id_actual = self.lattice.add_node(relay)?;
            debug_assert_eq!((sensor_id_actual, relay_id_actual), (sensor_id, relay_id));
            sensors.push(sensor_id);
            if key.is_empty() && self.bias_credit && self.lattice.reward.is_some() {
                self.lattice.register_actor_source(relay_id)?;
            }
            if self.lattice.developing && !self.lattice.memory_gate.is_empty() && (!key.is_empty() || self.bias_credit) {
                self.connect_memory_gate_input(relay_id)?;
            }
            if self.associative && !key.is_empty() {
                if self.lattice.evidence.is_some() {
                    self.lattice.nodes[relay_id].has_evidence = true;
                    self.lattice.sensory_inputs.insert(sensor_id, relay_id);
                }
                self.connect_associative_relay(relay_id)?;
                if self.lattice.developing {
                    self.lattice.register_relay(relay_id)?;
                }
                if self.inhibitory_readout {
                    self.grow_interneuron(sensor_id, column, &motors)?;
                }
                if self.sensory_memory != 0 {
                    self.grow_memory(sensor_id, column, &motors)?;
                }
            }
        }
        let position = sensors[0];
        self.shared_receptors.push((key.clone(), position));
        self.shared_index.insert(key.clone(), position);
        self.receptor_copies.insert(position, sensors);
        for menu in 0..self.controllers.len() {
            self.receptors.insert((menu, key.clone()), position);
        }
        Ok(())
    }

    pub(super) fn connect_associative_relay(&mut self, position: Id) -> Result<()> {
        let count = self.association_relays.len();
        let peers = self.association_rng.sample(&self.association_relays, count.min(8));
        for peer in peers {
            for (source, target) in [(position, peer), (peer, position)] {
                let node = &mut self.lattice.nodes[source];
                node.neighbours.push(target);
                node.association_targets.push(target);
                node.forge_link(target, 0.0, true)?;
            }
        }
        let inhibitor_pos = (-2, (count / 8) as i32);
        let inhibitor = match self.lattice.id(inhibitor_pos) {
            Some(id) => id,
            None => {
                let mut cell = Node::new(inhibitor_pos, Kind::InhibitoryRelay, vec![]);
                cell.inhibitory = true;
                cell.refractory_ticks = 0;
                cell.adaptation_rate = 0.05;
                self.lattice.add_node(cell)?
            }
        };
        let relay = &mut self.lattice.nodes[position];
        relay.neighbours.push(inhibitor);
        relay.forge_link(inhibitor, 0.35, false)?;
        let cell = &mut self.lattice.nodes[inhibitor];
        cell.neighbours.push(position);
        cell.forge_link(position, -0.15, true)?;
        self.association_relays.push(position);
        Ok(())
    }

    pub(super) fn connect_memory_gate_input(&mut self, relay: Id) -> Result<()> {
        for gate in self.lattice.memory_gate.clone() {
            let node = &mut self.lattice.nodes[relay];
            node.neighbours.push(gate);
            node.forge_link(gate, 0.12, true)?;
        }
        Ok(())
    }

    pub(super) fn connect_memory_motors(&mut self, position: Id, motors: &[Id]) -> Result<()> {
        for &motor in motors {
            let cell = &mut self.lattice.nodes[position];
            if cell.kind == Kind::InhibitoryMemory {
                cell.connect_motor(motor);
            } else {
                cell.neighbours.push(motor);
                cell.forge_link(motor, 0.12, true)?;
            }
            if self.memory_action_reset {
                let physical = &mut self.lattice.nodes[motor];
                physical.neighbours.push(position);
                physical.forge_link(position, -2.0, false)?;
            }
        }
        Ok(())
    }

    pub(super) fn grow_interneuron(&mut self, sensor: Id, column: i32, motors: &[Id]) -> Result<()> {
        let mut cell = Node::new((-7, column), Kind::Interneuron, vec![]);
        cell.inhibitory = true;
        cell.refractory_ticks = 0;
        let position = self.lattice.add_node(cell)?;
        for &motor in motors {
            self.lattice.nodes[position].connect_motor(motor);
        }
        let node = &mut self.lattice.nodes[sensor];
        node.neighbours.push(position);
        node.forge_link(position, 1.1, false)?;
        self.lattice.register_actor_source(position)?;
        self.interneurons.push(position);
        Ok(())
    }

    pub(super) fn grow_memory(&mut self, sensor: Id, column: i32, motors: &[Id]) -> Result<()> {
        let memory_pos = (-9, column);
        let mut cells = vec![(memory_pos, Kind::Memory)];
        if self.inhibitory_readout {
            cells.push(((-10, column), Kind::InhibitoryMemory));
        }
        let mut gate: Option<(Id, Id)> = if self.lattice.memory_gate.len() == 2 {
            Some((self.lattice.memory_gate[0], self.lattice.memory_gate[1]))
        } else {
            None
        };
        let mut first = true;
        for (pos, kind) in cells {
            let mut cell = Node::new(pos, kind, vec![]);
            cell.refractory_ticks = 0;
            cell.hold_ticks = self.sensory_memory;
            if kind == Kind::InhibitoryMemory {
                cell.inhibitory = true;
            }
            let position = self.lattice.add_node(cell)?;
            if first {
                first = false;
                if self.memory_release_local {
                    gate = Some(self.lattice.register_local_memory_gate(memory_pos)?);
                }
            }
            let node = &mut self.lattice.nodes[position];
            node.neighbours.push(position);
            node.links.push(Synapse::plain(position, 0.5, false));
            let sensor_node = &mut self.lattice.nodes[sensor];
            sensor_node.neighbours.push(position);
            sensor_node.forge_link(position, 1.1, false)?;
            self.connect_memory_motors(position, motors)?;
            if kind == Kind::InhibitoryMemory {
                self.lattice.register_actor_source(position)?;
            } else {
                self.lattice.register_reward_source(position)?;
                if !self.lattice.memory_gate.is_empty() {
                    self.connect_memory_gate_input(position)?;
                }
            }
            if let Some((keep, release)) = gate {
                let node = &mut self.lattice.nodes[release];
                node.neighbours.push(position);
                // Net inhibition through the release pathway, on the same tick as fixed clearing.
                node.forge_link(position, -2.0, false)?;
                if self.memory_keep_refresh {
                    let node = &mut self.lattice.nodes[keep];
                    node.neighbours.push(position);
                    node.forge_link(position, 0.7, false)?;
                }
            }
            self.memory_cells.push(position);
        }
        Ok(())
    }

    pub(super) fn add_conjunction(&mut self, pair: (Id, Id)) -> Result<Id> {
        let mut cell = Node::new((-8, self.conjunction_cells.len() as i32), Kind::Conjunction, vec![]);
        cell.refractory_ticks = 0;
        cell.membrane_retention = 0.0;
        let position = self.lattice.add_node(cell)?;
        for controller in self.controllers.clone() {
            for &motor in &controller {
                let node = &mut self.lattice.nodes[position];
                node.neighbours.push(motor);
                node.forge_link(motor, 0.12, true)?;
                node.link_mut(motor).unwrap().prediction.activity_average = 1.0 / controller.len() as f64;
            }
        }
        for relay in [pair.0, pair.1] {
            let column = self.lattice.pos(relay).1;
            let sensor = self.lattice.id((0, column)).expect("parent sensor");
            let node = &mut self.lattice.nodes[sensor];
            node.neighbours.push(position);
            node.forge_link(position, 0.6, false)?;
        }
        self.lattice.register_reward_source(position)?;
        self.lattice.reward.as_mut().unwrap().consolidating_sources.insert(position);
        self.conjunction_growth.as_mut().unwrap().grown.insert(pair, position);
        self.conjunction_cells.push(position);
        Ok(position)
    }

    pub(super) fn grow_conjunction(&mut self, error: f64) -> Result<()> {
        let active: Vec<Id> = self.last_decision_sources.iter().copied().filter(|s| self.association_relays.contains(s)).collect();
        let growth = self.conjunction_growth.as_mut().unwrap();
        if let Some(pair) = growth.observe(&self.lattice, &active, error, None, None) {
            self.add_conjunction(pair)?;
        }
        Ok(())
    }

    pub(super) fn grow_from_shortfall(&mut self, shortfall: f64) -> Result<()> {
        let drive: Vec<(Id, f64)> = self.decision_drive.items();
        let values: HashMap<Id, f64> = drive.iter().copied().collect();
        let relative = if self.frustration_mode == "attention" {
            let mut strongest = drive[0].1;
            for &(_, v) in &drive[1..] {
                strongest = pmax(strongest, v);
            }
            if strongest == 0.0 {
                strongest = 1.0;
            }
            Some(drive.iter().map(|&(s, v)| (s, v / strongest)).collect::<HashMap<Id, f64>>())
        } else {
            None
        };
        let active: Vec<Id> = values.keys().copied().collect();
        let existing = &self.conjunction_growth.as_ref().unwrap().grown;
        let pair = self.frustration_growth.as_mut().unwrap().observe(&self.lattice, &active, shortfall, relative.as_ref(), Some(existing));
        if let Some(pair) = pair {
            let position = self.add_conjunction(pair)?;
            self.frustration_growth.as_mut().unwrap().grown.insert(pair, position);
        }
        Ok(())
    }
}
