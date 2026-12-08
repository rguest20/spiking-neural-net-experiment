//! Efference copy, temporal association and spontaneous replay (`PredictionCircuit`).

use std::collections::HashMap;

use crate::lattice::{Edge, Lattice};
use crate::node::{Id, Kind, Node, Result};
use crate::pymath::ppow;
use crate::rng::PyRandom;

#[derive(Clone)]
pub struct PredictionCircuit {
    pub rng: PyRandom,
    pub replay_enabled: bool,
    pub efference_enabled: bool,
    /// Sequence nodes in insertion order.
    pub nodes: Vec<Id>,
    pub is_node: HashMap<Id, ()>,
    /// Sensory relay to fast feature node, in insertion order.
    pub feature_nodes: Vec<(Id, Id)>,
    pub motor_nodes: HashMap<Id, Id>,
    pub motors: Vec<Id>,
    pub pre_traces: HashMap<Id, (f64, i64)>,
    pub quiet_ticks: i64,
    pub replay_remaining: i64,
    pub replay_active: bool,
    pub next_replay_tick: i64,
    pub replay_ticks: i64,
    pub replayed_edges: i64,
    pub temporal_updates: i64,
}

impl PredictionCircuit {
    pub fn new(seed: i128, replay: bool, efference: bool) -> Self {
        PredictionCircuit {
            rng: PyRandom::new(seed),
            replay_enabled: replay,
            efference_enabled: efference,
            nodes: Vec::new(),
            is_node: HashMap::new(),
            feature_nodes: Vec::new(),
            motor_nodes: HashMap::new(),
            motors: Vec::new(),
            pre_traces: HashMap::new(),
            quiet_ticks: 0,
            replay_remaining: 0,
            replay_active: false,
            next_replay_tick: 128,
            replay_ticks: 0,
            replayed_edges: 0,
            temporal_updates: 0,
        }
    }

    pub fn feature_node(&self, relay: Id) -> Option<Id> {
        self.feature_nodes.iter().find(|(r, _)| *r == relay).map(|(_, f)| *f)
    }

    fn sequence_node(pos: (i32, i32), neighbours: Vec<Id>) -> Node {
        let mut node = Node::new(pos, Kind::Sequence, neighbours);
        node.threshold = 0.75;
        node.refractory_ticks = 1;
        node.adaptation_rate = 0.1;
        node
    }

    /// Wire a new sequence node into the recurrent population; the node is already in the lattice.
    fn join(&mut self, lattice: &mut Lattice, position: Id) -> Result<Vec<Edge>> {
        let count = self.nodes.len();
        let peers = self.rng.sample(&self.nodes, count.min(8));
        let mut edges = Vec::new();
        for peer in peers {
            for (source, target) in [(position, peer), (peer, position)] {
                let owner = &mut lattice.nodes[source];
                owner.neighbours.push(target);
                owner.sequence_targets.push(target);
                owner.forge_link(target, 0.0, true)?;
                edges.push((source, target));
            }
        }
        let inhibitor_pos = (-6, (count / 8) as i32);
        let inhibitor = match lattice.id(inhibitor_pos) {
            Some(id) => id,
            None => {
                let mut cell = Node::new(inhibitor_pos, Kind::InhibitoryRelay, vec![]);
                cell.inhibitory = true;
                cell.refractory_ticks = 0;
                cell.adaptation_rate = 0.1;
                lattice.add_node(cell)?
            }
        };
        let node = &mut lattice.nodes[position];
        node.neighbours.push(inhibitor);
        node.forge_link(inhibitor, 0.35, false)?;
        let cell = &mut lattice.nodes[inhibitor];
        cell.neighbours.push(position);
        cell.forge_link(position, -0.2, true)?;
        self.nodes.push(position);
        self.is_node.insert(position, ());
        Ok(edges)
    }

    pub fn register_motor(&mut self, lattice: &mut Lattice, motor: Id) -> Result<Vec<Edge>> {
        if self.motors.contains(&motor) {
            return Ok(Vec::new());
        }
        self.motors.push(motor);
        let mut edges = Vec::new();
        for &(_, fast) in &self.feature_nodes {
            let owner = &mut lattice.nodes[fast];
            owner.neighbours.push(motor);
            owner.forge_link(motor, 0.06, true)?;
            edges.push((fast, motor));
        }
        if !self.efference_enabled {
            return Ok(edges);
        }
        let position = lattice.add_node(Self::sequence_node((-5, self.motor_nodes.len() as i32), vec![]))?;
        edges.extend(self.join(lattice, position)?);
        let physical = &mut lattice.nodes[motor];
        physical.neighbours.push(position);
        physical.forge_link(position, 1.1, false)?;
        self.motor_nodes.insert(motor, position);
        Ok(edges)
    }

    pub fn register_relay(&mut self, lattice: &mut Lattice, relay: Id) -> Result<Vec<Edge>> {
        if self.feature_node(relay).is_some() {
            return Ok(Vec::new());
        }
        let mut node = Self::sequence_node((-4, self.feature_nodes.len() as i32), self.motors.clone());
        for &motor in &self.motors {
            node.forge_link(motor, 0.06, true)?;
        }
        let position = lattice.add_node(node)?;
        let mut edges: Vec<Edge> = self.motors.iter().map(|&m| (position, m)).collect();
        edges.extend(self.join(lattice, position)?);
        let cortical = &mut lattice.nodes[relay];
        cortical.neighbours.push(position);
        cortical.forge_link(position, 0.8, false)?;
        let node = &mut lattice.nodes[position];
        node.neighbours.push(relay);
        node.forge_link(relay, 0.55, false)?;
        edges.push((relay, position));
        edges.push((position, relay));
        self.feature_nodes.push((relay, position));
        Ok(edges)
    }

    fn trace(&self, position: Id, tick: i64) -> f64 {
        let (level, written) = self.pre_traces.get(&position).copied().unwrap_or((0.0, tick));
        level * ppow(0.96, (tick - written) as f64)
    }

    pub fn currents(&mut self, nodes: &[Node], tick: i64, observed: bool, learning: bool) -> Vec<(Id, f64)> {
        self.quiet_ticks = if observed { 0 } else { self.quiet_ticks + 1 };
        self.replay_active = false;
        if observed {
            self.replay_remaining = 0;
        }
        if learning
            && self.replay_enabled
            && !self.nodes.is_empty()
            && self.quiet_ticks >= 16
            && tick >= self.next_replay_tick
            && self.replay_remaining == 0
        {
            self.replay_remaining = 6;
            self.next_replay_tick = tick + 128;
        }
        if self.replay_remaining == 0 {
            return Vec::new();
        }
        self.replay_remaining -= 1;
        self.replay_active = true;
        self.replay_ticks += 1;
        let mut currents = Vec::with_capacity(self.nodes.len());
        for &position in &self.nodes {
            let node = &nodes[position];
            let recent = node.replay_activity * ppow(0.995, (tick - node.replay_tick) as f64);
            let mut current = 0.2 + 0.6 * recent + self.rng.uniform(-0.15, 0.15);
            if self.rng.random() < 0.05 {
                current += 1.0;
            }
            currents.push((position, current));
        }
        currents
    }

    pub fn observe_tick(&mut self, lattice: &mut Lattice, previous: &[Id], tick: i64, learning: bool) -> Result<()> {
        let mut traces: HashMap<Id, f64> = self.nodes.iter().map(|&p| (p, self.trace(p, tick))).collect();
        for &position in previous {
            if self.is_node.contains_key(&position) {
                traces.insert(position, 1.0);
            }
        }
        if learning {
            for &source in &self.nodes {
                let pre = traces[&source];
                let source_fired = lattice.spiked[source];
                if pre < 0.1 && !source_fired {
                    continue;
                }
                let targets = lattice.nodes[source].sequence_targets.clone();
                for target in targets {
                    let target_fired = lattice.spiked[target];
                    let mut amount = if target_fired { 0.05 * pre } else { 0.0 };
                    if source_fired && !target_fired {
                        amount -= 0.008 * traces[&target];
                    }
                    amount *= lattice.learning_factor(source, target);
                    if amount == 0.0 {
                        continue;
                    }
                    let before = lattice.nodes[source].link(target).unwrap().weight;
                    lattice.nodes[source].potentiate(target, amount)?;
                    let after = lattice.nodes[source].link(target).unwrap().weight;
                    self.temporal_updates += (after != before) as i64;
                    if pre >= 0.1 && target_fired && after > 0.05 {
                        self.replayed_edges += self.replay_active as i64;
                    }
                }
            }
        }
        for &position in &self.nodes {
            let fired = lattice.spiked[position];
            let level = traces[&position];
            self.pre_traces.insert(position, (if fired { 1.0 } else { level }, tick));
            if fired {
                let node = &mut lattice.nodes[position];
                node.replay_activity = 1.0;
                node.replay_tick = tick;
            }
        }
        Ok(())
    }

    /// An explicit anatomical control, never an ordinary training operation.
    pub fn ablate_sequences(&mut self, lattice: &mut Lattice) -> Vec<Edge> {
        let mut removed = Vec::new();
        for &position in &self.nodes {
            let node = &mut lattice.nodes[position];
            let targets = std::mem::take(&mut node.sequence_targets);
            node.links.retain(|link| !targets.contains(&link.target));
            node.neighbours.retain(|target| !targets.contains(target));
            removed.extend(targets.into_iter().map(|t| (position, t)));
        }
        removed
    }

    pub fn reset_activity(&mut self, nodes: &mut [Node], clock: i64) {
        self.pre_traces.clear();
        for &position in &self.nodes {
            nodes[position].replay_activity = 0.0;
            nodes[position].replay_tick = clock;
        }
        self.quiet_ticks = 0;
        self.replay_remaining = 0;
        self.replay_active = false;
        self.next_replay_tick = clock + 128;
    }
}
