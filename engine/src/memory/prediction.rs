//! Efference copy, temporal association and spontaneous replay (`PredictionCircuit`).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::cell::RefCell;

use crate::lattice::{Edge, Lattice};
use crate::node::{Id, Kind, Node, Result};
use crate::math::pymath::ppow;
use crate::math::rng::PyRandom;

/// Starting squared-error estimate for a feature cell that has not yet been predicted.
pub const INITIAL_ERROR_VAR: f64 = 0.1;
/// EMA rate of each feature cell's squared prediction error.
pub const ERROR_VAR_RATE: f64 = 0.05;
/// Forward weights below this are pruned.
const PRUNE: f64 = 1e-4;
/// Targets predicted above this are corrected even when absent from the next observation.
const PREDICTED_FLOOR: f64 = 0.01;
/// Transitions at which a conjunction counts as half-experienced for reliability.
const EXPERIENCE_HALF: f64 = 8.0;

/// Non-transmitting, action-conditioned forward model. A motor's efference copy gates the
/// active fast feature cells (coincidence of feature `i` and efference `m`), and each
/// conjunction `(i, m)` learns which feature cells follow; their drives sum. When no active
/// conjunction has been experienced, the efference copy's marginal prediction is used.
/// Each feature cell also keeps a running estimate of its own squared prediction error,
/// whose inverse sets its precision.
/// Nothing here drives spikes during ordinary ticks; only the covert rollout reads it.
#[derive(Clone, Default)]
pub struct ForwardModel {
    pub rate: f64,
    /// (pre-action feature cell, efference cell) -> next feature cell -> weight.
    pub conjunctive: BTreeMap<(Id, Id), BTreeMap<Id, f64>>,
    /// Efference cell -> next feature cell -> weight, ignoring the current state.
    pub marginal: BTreeMap<Id, BTreeMap<Id, f64>>,
    /// Running mean squared prediction error per feature cell.
    pub error_var: BTreeMap<Id, f64>,
    /// Fast feature cells driven by the most recent observation.
    pub current_features: Vec<Id>,
    /// Pre-action features and efference cell of the last learning decision.
    pub prev_features: Vec<Id>,
    pub prev_efference: Option<Id>,
    pub updates: i64,
    /// Learned transitions per (pre-action feature cell, efference cell) conjunction.
    pub visits: BTreeMap<(Id, Id), u32>,
    /// Learned forward transitions in which each feature cell was actually observed next.
    pub observed: BTreeMap<Id, u32>,
}

impl ForwardModel {
    /// Predictability of a feature cell, from its own prediction-error history.
    pub fn precision(&self, feature: Id) -> f64 {
        1.0 / (1.0 + 8.0 * self.error_var.get(&feature).copied().unwrap_or(INITIAL_ERROR_VAR))
    }

    /// Precision of a feature cell once it has followed at least `min_observed` learned
    /// transitions; zero before then, so first-seen features are not yet predictable.
    pub fn experienced_precision(&self, feature: Id, min_observed: u32) -> f64 {
        if self.observed.get(&feature).copied().unwrap_or(0) < min_observed { 0.0 } else { self.precision(feature) }
    }

    /// Summed conjunctive drive onto each next feature cell, bounded to [0, 1]. When none
    /// of the active (feature, efference) conjunctions has been experienced, the efference
    /// copy's marginal prediction is used instead.
    pub fn predict(&self, features: &[Id], efference: Id) -> BTreeMap<Id, f64> {
        let known: Vec<&BTreeMap<Id, f64>> = features.iter()
            .filter_map(|&feature| self.conjunctive.get(&(feature, efference)))
            .collect();
        if known.is_empty() {
            return self.marginal.get(&efference).cloned().unwrap_or_default();
        }
        let mut drive: BTreeMap<Id, f64> = BTreeMap::new();
        for weights in known {
            for (&target, &weight) in weights {
                *drive.entry(target).or_insert(0.0) += weight;
            }
        }
        drive.values_mut().for_each(|value| *value = value.clamp(0.0, 1.0));
        drive
    }

    fn adjust(weights: &mut BTreeMap<Id, f64>, target: Id, delta: f64) -> bool {
        let before = weights.get(&target).copied().unwrap_or(0.0);
        let after = (before + delta).clamp(0.0, 1.0);
        if after < PRUNE {
            weights.remove(&target);
        } else {
            weights.insert(target, after);
        }
        after != before
    }

    /// Local delta rule on the conjunctions active before the action and on the
    /// efference copy's marginal prediction; updates each target's error variance.
    fn learn(&mut self, features: &[Id], efference: Id, actual: &BTreeSet<Id>) -> Vec<(Id, Id, f64)> {
        let rate = self.rate;
        let mut deltas = Vec::new();
        for &target in actual {
            let count = self.observed.entry(target).or_insert(0);
            *count = count.saturating_add(1);
        }
        let marginal = self.marginal.get(&efference).cloned().unwrap_or_default();
        if !features.is_empty() {
            let predicted = self.predict(features, efference);
            let targets: BTreeSet<Id> = actual.iter().copied()
                .chain(predicted.iter().filter(|(_, &y)| y > PREDICTED_FLOOR).map(|(&j, _)| j))
                .collect();
            for &feature in features {
                self.conjunctive.entry((feature, efference)).or_default();
                let visits = self.visits.entry((feature, efference)).or_insert(0);
                *visits = visits.saturating_add(1);
            }
            for target in targets {
                let error = actual.contains(&target) as i32 as f64 - predicted.get(&target).copied().unwrap_or(0.0);
                let variance = self.error_var.entry(target).or_insert(INITIAL_ERROR_VAR);
                *variance += ERROR_VAR_RATE * (error * error - *variance);
                for &feature in features {
                    let weights = self.conjunctive.get_mut(&(feature, efference)).unwrap();
                    let delta = rate * error;
                    self.updates += Self::adjust(weights, target, delta) as i64;
                    deltas.push((feature, target, delta));
                }
            }
        }
        let targets: BTreeSet<Id> = actual.iter().copied()
            .chain(marginal.iter().filter(|(_, &y)| y > PREDICTED_FLOOR).map(|(&j, _)| j))
            .collect();
        let weights = self.marginal.entry(efference).or_default();
        for target in targets {
            let error = actual.contains(&target) as i32 as f64 - marginal.get(&target).copied().unwrap_or(0.0);
            Self::adjust(weights, target, rate * error);
        }
        // Keep this signature's legacy side effects while exposing the exact local deltas
        // to the optional anatomical implementation below.
        deltas
    }

    /// How far the conjunctive prediction for `efference` from `features` can be trusted:
    /// the predicted-activation-weighted mean precision of the predicted features, scaled
    /// by the mean experience n / (n + 8) of the active conjunctions. Zero when no active
    /// conjunction has learned a transition; the motor-only marginal fallback never counts.
    pub fn reliability(&self, features: &[Id], efference: Id) -> f64 {
        if features.is_empty() {
            return 0.0;
        }
        let experience = features.iter().map(|&feature| {
            let visits = self.visits.get(&(feature, efference)).copied().unwrap_or(0) as f64;
            visits / (visits + EXPERIENCE_HALF)
        }).sum::<f64>() / features.len() as f64;
        if experience == 0.0 {
            return 0.0;
        }
        let (mass, weighted) = self.predict(features, efference).iter()
            .fold((0.0, 0.0), |(mass, weighted), (&target, &y)| (mass + y, weighted + y * self.precision(target)));
        if mass <= 0.0 { 0.0 } else { experience * weighted / mass }
    }

    /// Drop a pending transition so it is never paired with a later observation.
    pub fn clear_pending(&mut self) {
        self.prev_features.clear();
        self.prev_efference = None;
    }
}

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
    pub cue_replay_bursts: i64,
    pub cue_replay_reactivated_contacts: i64,
    pub cue_replay_trigger_checks: i64,
    pub cue_replay_familiar_checks: i64,
    pub cue_replay_signal_checks: i64,
    pub last_cue_replay_tick: i64,
    pub temporal_updates: i64,
    pub forward: Option<ForwardModel>,
    /// Use threshold-crossing propagation through feature-node dendritic currents
    /// during covert VTE rollouts instead of the arithmetic forecast readout.
    pub spiking_vte: bool,
    pub(crate) feature_indices: HashMap<Id, usize>,
    pub(crate) rollout_scratch: RefCell<RolloutScratch>,
}

#[derive(Clone, Default)]
pub(crate) struct RolloutScratch {
    /// Subthreshold dendritic membrane state, in feature_nodes order.
    pub membrane: Vec<f64>,
    /// Currents accumulated for the current covert propagation tick.
    pub current_buf: Vec<f64>,
    pub dirty_buf: Vec<usize>,
    pub dirty_mask: Vec<bool>,
    pub next_features: Vec<Id>,
    pub next_relays: Vec<Id>,
    pub current_features: Vec<Id>,
    pub best_features: Vec<Id>,
    pub active_feature_mask: Vec<bool>,
    pub active_feature_indices: Vec<usize>,
    pub baseline_dirty: Vec<usize>,
    pub baseline_membrane: Vec<f64>,
    pub best_dirty: Vec<usize>,
    pub best_membrane: Vec<f64>,
}

impl RolloutScratch {
    pub(crate) fn resize_features(&mut self, count: usize) {
        self.membrane.resize(count, 0.0);
        self.current_buf.resize(count, 0.0);
        self.dirty_mask.resize(count, false);
        self.active_feature_mask.resize(count, false);
        self.next_features.reserve(count);
        self.next_relays.reserve(count);
        self.current_features.reserve(count);
        self.best_features.reserve(count);
        self.dirty_buf.reserve(count);
        self.active_feature_indices.reserve(count);
        self.baseline_dirty.reserve(count);
        self.baseline_membrane.reserve(count);
        self.best_dirty.reserve(count);
        self.best_membrane.reserve(count);
    }

    pub(crate) fn clear_membrane(&mut self) {
        let Self { membrane, current_buf, dirty_buf, dirty_mask, .. } = self;
        for &index in dirty_buf.iter() {
            membrane[index] = 0.0;
            current_buf[index] = 0.0;
            dirty_mask[index] = false;
        }
        dirty_buf.clear();
    }

    pub(crate) fn snapshot_membrane(&mut self) {
        let Self { dirty_buf, membrane, baseline_dirty, baseline_membrane, .. } = self;
        baseline_dirty.clear();
        baseline_membrane.clear();
        for &index in dirty_buf.iter() {
            baseline_dirty.push(index);
            baseline_membrane.push(membrane[index]);
        }
    }

    pub(crate) fn restore_baseline_membrane(&mut self) {
        self.clear_membrane();
        let Self { membrane, current_buf, dirty_buf, dirty_mask, baseline_dirty, baseline_membrane, .. } = self;
        for (&index, &potential) in baseline_dirty.iter().zip(baseline_membrane.iter()) {
            membrane[index] = potential;
            current_buf[index] = 0.0;
            dirty_mask[index] = true;
            dirty_buf.push(index);
        }
    }

    pub(crate) fn snapshot_best_membrane(&mut self) {
        let Self { dirty_buf, membrane, best_dirty, best_membrane, .. } = self;
        best_dirty.clear();
        best_membrane.clear();
        for &index in dirty_buf.iter() {
            best_dirty.push(index);
            best_membrane.push(membrane[index]);
        }
    }

    pub(crate) fn restore_best_membrane(&mut self) {
        self.clear_membrane();
        let Self { membrane, current_buf, dirty_buf, dirty_mask, best_dirty, best_membrane, .. } = self;
        for (&index, &potential) in best_dirty.iter().zip(best_membrane.iter()) {
            membrane[index] = potential;
            current_buf[index] = 0.0;
            dirty_mask[index] = true;
            dirty_buf.push(index);
        }
    }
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
            cue_replay_bursts: 0,
            cue_replay_reactivated_contacts: 0,
            cue_replay_trigger_checks: 0,
            cue_replay_familiar_checks: 0,
            cue_replay_signal_checks: 0,
            last_cue_replay_tick: i64::MIN / 2,
            temporal_updates: 0,
            forward: None,
            spiking_vte: false,
            feature_indices: HashMap::new(),
            rollout_scratch: RefCell::new(RolloutScratch::default()),
        }
    }

    /// Enable action-conditioned forward synapses (requires efference copies).
    pub fn enable_forward_model(&mut self, rate: f64) {
        self.forward = Some(ForwardModel { rate, ..ForwardModel::default() });
    }

    pub fn enable_spiking_vte(&mut self) {
        self.spiking_vte = true;
    }

    /// Fast feature cells copying the given sensory relays.
    pub fn features_for_relays(&self, relays: &[Id]) -> Vec<Id> {
        let mut features: Vec<Id> = relays.iter().filter_map(|&r| self.feature_node(r)).collect();
        features.sort_unstable();
        features.dedup();
        features
    }

    /// Predicted next activation of every feature cell (in `feature_nodes` order) if
    /// `efference` fired with the given active features. Read-only.
    pub fn predict_next_features(&self, features: &[Id], efference: Id) -> Vec<f64> {
        let Some(model) = &self.forward else { return vec![0.0; self.feature_nodes.len()] };
        let drive = model.predict(features, efference);
        self.feature_nodes.iter().map(|(_, f)| drive.get(f).copied().unwrap_or(0.0)).collect()
    }

    /// Predicted active assembly for another covert step, in stable feature order.
    /// This threshold represents predicted activation, not feature relevance.
    pub fn predicted_assembly(&self, activations: &[f64]) -> Vec<Id> {
        self.feature_nodes.iter().zip(activations)
            .filter(|(_, &activation)| activation >= 0.45)
            .map(|(&(_, feature), _)| feature).collect()
    }

    /// Prediction-mass-weighted mean precision of the predicted feature cells.
    pub fn predicted_precision(&self, activations: &[f64]) -> f64 {
        let Some(model) = &self.forward else { return 0.0 };
        let (mass, weighted) = self.feature_nodes.iter().zip(activations)
            .fold((0.0, 0.0), |(mass, weighted), (&(_, feature), &activation)| {
                (mass + activation, weighted + activation * model.precision(feature))
            });
        if mass <= 0.0 { 0.0 } else { weighted / mass }
    }

    /// Present the observed feature cells. When a learning decision is pending, apply the
    /// local delta rule to the conjunctions of its pre-action features and efference cell.
    pub fn observe_features(&mut self, features: Vec<Id>, learn: bool) -> Result<()> {
        let Some(mut model) = self.forward.take() else { return Ok(()) };
        if let (true, Some(efference)) = (learn, model.prev_efference) {
            let actual: BTreeSet<Id> = features.iter().copied().collect();
            let previous = std::mem::take(&mut model.prev_features);
            model.learn(&previous, efference, &actual);
        }
        model.clear_pending();
        model.current_features = features;
        self.forward = Some(model);
        Ok(())
    }

    pub fn clear_forward_pending(&mut self) {
        if let Some(model) = self.forward.as_mut() {
            model.clear_pending();
        }
    }

    /// Snapshot the pre-action state and efference cell of a learning decision.
    pub fn record_decision(&mut self, motor: Option<Id>) {
        let efference = motor.and_then(|m| self.motor_nodes.get(&m).copied());
        if let Some(model) = self.forward.as_mut() {
            model.prev_features = model.current_features.clone();
            model.prev_efference = efference;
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
        let index = self.feature_nodes.len() - 1;
        self.feature_indices.insert(position, index);
        self.rollout_scratch.borrow_mut().resize_features(self.feature_nodes.len());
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
