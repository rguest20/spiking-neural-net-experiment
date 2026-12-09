//! The spiking lattice: propagation, competition, context, intrinsic regulation,
//! associative consolidation and the developing-lattice extensions.

use std::collections::{HashMap, HashSet};

use crate::node::{err, Evidence, Id, Kind, LearnInput, Modulation, Node, Pos, Result, SynKind, SynapticContext};
use crate::memory::prediction::PredictionCircuit;
use crate::math::pymath::{pmax, pmin, ppow, psum};
use crate::neuromodulation::reward::RewardSystem;
use crate::math::rng::PyRandom;
use crate::memory::temporal_context::TemporalContext;
use crate::circuits::treatment::{Treatment, SLEEP_INTERVAL};

mod context;
mod developing;
mod tick;

pub type Edge = (Id, Id);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ContextMode {
    pub on: bool,
    pub tags: bool,
    pub transmission: bool,
    pub plasticity: bool,
}

impl ContextMode {
    pub fn parse(mode: &str) -> Result<Self> {
        let (tags, transmission, plasticity) = match mode {
            "off" => (false, false, false),
            "tags" => (true, false, false),
            "transmission" => (false, true, false),
            "plasticity" => (false, false, true),
            "combined" => (false, true, true),
            "tags-transmission" => (true, true, false),
            "tags-plasticity" => (true, false, true),
            "full" => (true, true, true),
            _ => return err(format!("unknown context mode {mode:?}")),
        };
        Ok(ContextMode { on: mode != "off", tags, transmission, plasticity })
    }
}

/// Ordered currents, merged like the Python dictionaries that carry them.
#[derive(Default, Clone)]
pub struct Currents {
    pub entries: Vec<(Id, f64)>,
    index: HashMap<Id, usize>,
    integrated: Vec<IntegratedCurrent>,
}

/// A cell integrated early in the coming tick, so its spike can gate another
/// current in that same tick. The normal tick still performs all spike bookkeeping.
#[derive(Clone)]
struct IntegratedCurrent {
    target: Id,
    fired: bool,
    potential: f64,
    refractory: i64,
    adaptation: f64,
}

impl Currents {
    pub(crate) fn integrate_before_tick(&mut self, lattice: &mut Lattice, target: Id, drive: f64) -> bool {
        debug_assert!(self.integrated.iter().all(|c| c.target != target));
        // Early integration is only valid for an isolated monitor with no incoming
        // synapses or competition; its complete input is this current.
        let node = &mut lattice.nodes[target];
        let mut current = IntegratedCurrent {
            target, fired: false, potential: node.potential,
            refractory: node.refractory, adaptation: node.adaptation,
        };
        current.fired = node.integrate(drive, false, lattice.context_clock + 1);
        let fired = current.fired;
        self.integrated.push(current);
        self.set(target, drive);
        fired
    }

    pub fn new() -> Self {
        Self::default()
    }

    pub fn get(&self, target: Id) -> Option<f64> {
        self.index.get(&target).map(|&i| self.entries[i].1)
    }

    pub fn set(&mut self, target: Id, value: f64) {
        if let Some(&i) = self.index.get(&target) {
            self.entries[i].1 = value;
        } else {
            self.index.insert(target, self.entries.len());
            self.entries.push((target, value));
        }
    }

    /// `d[target] = d.get(target, 0.0) + value`
    pub fn add(&mut self, target: Id, value: f64) {
        let current = self.get(target).unwrap_or(0.0);
        self.set(target, current + value);
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Short-term facilitation and depletion (`SynapticDynamics`).
#[derive(Clone, Debug)]
pub struct Dynamics {
    pub facilitation_tau: f64,
    pub recovery_tau: f64,
    pub utilization: f64,
    pub facilitation: f64,
    pub resources: f64,
    pub last_tick: Option<i64>,
    pub last_gain: Option<f64>,
}

impl Dynamics {
    pub fn new(facilitation_tau: f64, recovery_tau: f64, utilization: f64) -> Self {
        Dynamics { facilitation_tau, recovery_tau, utilization, facilitation: 0.0, resources: 1.0, last_tick: None, last_gain: None }
    }

    fn state_before_release(&self, tick: i64) -> (f64, f64) {
        match self.last_tick {
            None => (self.facilitation, self.resources),
            Some(last) => {
                let elapsed = (tick - last) as f64;
                (
                    self.facilitation * (-elapsed / self.facilitation_tau).exp(),
                    1.0 - (1.0 - self.resources) * (-elapsed / self.recovery_tau).exp(),
                )
            }
        }
    }

    pub fn gain(&self, tick: i64) -> f64 {
        if self.last_tick == Some(tick) {
            if let Some(gain) = self.last_gain {
                return gain;
            }
        }
        let (mut facilitation, resources) = self.state_before_release(tick);
        facilitation += self.utilization * (1.0 - facilitation);
        facilitation * resources / self.utilization
    }

    pub fn reset_activity(&mut self, tick: i64) {
        let cached = if self.last_tick == Some(tick) { self.last_gain } else { None };
        self.facilitation = 0.0;
        self.resources = 1.0;
        self.last_tick = Some(tick);
        self.last_gain = cached;
    }

    pub fn release(&mut self, tick: i64) -> f64 {
        if self.last_tick == Some(tick) {
            if let Some(gain) = self.last_gain {
                return gain;
            }
        }
        let (facilitation, resources) = self.state_before_release(tick);
        self.facilitation = facilitation;
        self.resources = resources;
        self.facilitation += self.utilization * (1.0 - self.facilitation);
        let released = self.facilitation * self.resources;
        self.resources -= released;
        self.last_tick = Some(tick);
        let gain = released / self.utilization;
        self.last_gain = Some(gain);
        gain
    }
}

#[derive(Clone, Copy, Default)]
pub struct WakeActivity {
    pub driven_ticks: i64,
    pub driven_spikes: i64,
}

#[derive(Clone)]
pub struct Lattice {
    pub nodes: Vec<Node>,
    pub index: HashMap<Pos, Id>,
    pub context_mode: ContextMode,
    pub context_clock: i64,
    pub context_generation: i64,
    pub tag_generation: i64,
    /// Current spikes, sorted by position.
    pub spikes: Vec<Id>,
    pub spiked: Vec<bool>,
    pub excitatory: Vec<bool>,
    pub drive: Vec<f64>,
    pub has_drive: Vec<bool>,
    pub drive_list: Vec<Id>,
    pub eligibility: Vec<f64>,
    pub eligibility_list: Vec<Id>,
    pub pending: Vec<bool>,
    pub pending_list: Vec<Id>,
    // IntrinsicLattice (enabled by the associative lattice)
    pub associative: bool,
    pub intrinsic_learning: bool,
    pub reference_thresholds: Vec<Option<f64>>,
    /// Cells whose thresholds intrinsic regulation or a treatment may change.
    pub intrinsic_eligible: Vec<bool>,
    pub intrinsic_enabled: bool,
    pub intrinsic_include_fixed: bool,
    pub intrinsic_regulate: bool,
    pub treatment: Option<Treatment>,
    /// Explicit frozen-probe control assigning the learned gate's winner.
    pub gate_override: Option<GateOverride>,
    /// Read-only instrumentation: per-tick propagation records while enabled.
    pub tick_log: Option<Vec<TickRecord>>,
    incoming_log: Option<Vec<(Id, Id, f64, f64)>>,
    pub wake: Vec<WakeActivity>,
    pub wake_list: Vec<Id>,
    pub has_wake: Vec<bool>,
    // AssociativeLattice
    pub learning_ticks: i64,
    pub last_spike: Vec<Option<i64>>,
    pub evidence: Option<Evidence>,
    pub sensory_inputs: HashMap<Id, Id>,
    pub intrinsic_updates: i64,
    pub association_consolidations: i64,
    // DevelopingLattice
    pub developing: bool,
    pub short_term: bool,
    pub rng: PyRandom,
    pub dynamics: HashMap<Edge, Dynamics>,
    pub transmission_gains: HashMap<Edge, f64>,
    pub reward_dirty: HashSet<Edge>,
    pub temporal_context: Option<TemporalContext>,
    pub reward: Option<RewardSystem>,
    pub prediction: Option<PredictionCircuit>,
    pub motors: HashSet<Id>,
    pub memory_gate: Vec<Id>,
    pub gate_rng: PyRandom,
    pub gumbel_gate_noise: bool,
    pub local_memory_gates: HashMap<Id, (Id, Id)>,
    pub local_gate_inputs: HashMap<Id, HashSet<Id>>,
    pub local_gate_nodes: HashSet<Id>,
    pub active_local_gates: Vec<(Id, Id)>,
}

/// One recorded lattice tick: prior spikes, spikes fired, the contacts that carried
/// drive (raw and effective weight), cell state before the tick and drive received.
#[derive(Clone)]
pub struct TickRecord {
    pub clock: i64,
    pub previous: Vec<Id>,
    pub fired: Vec<Id>,
    pub incoming: Vec<(Id, Id, f64, f64)>,
    #[allow(clippy::type_complexity)]
    pub cells: Vec<(Id, f64, i64, f64, f64, f64, f64)>,
    pub drive: Vec<f64>,
}

#[derive(Clone)]
pub struct GateOverride {
    pub keep: Id,
    pub release: Id,
    pub move_motor: Id,
    pub report_motors: Vec<Id>,
}

pub struct DevelopingOptions {
    pub systems: Vec<String>,
    pub seed: i128,
    pub learned_memory_release: bool,
    pub gumbel_gate_noise: bool,
}

impl Lattice {
    pub fn new(context_mode: ContextMode, associative: bool) -> Self {
        Lattice {
            nodes: Vec::new(),
            index: HashMap::new(),
            context_mode,
            context_clock: 0,
            context_generation: 0,
            tag_generation: 0,
            spikes: Vec::new(),
            spiked: Vec::new(),
            excitatory: Vec::new(),
            drive: Vec::new(),
            has_drive: Vec::new(),
            drive_list: Vec::new(),
            eligibility: Vec::new(),
            eligibility_list: Vec::new(),
            pending: Vec::new(),
            pending_list: Vec::new(),
            associative,
            intrinsic_learning: associative,
            reference_thresholds: Vec::new(),
            intrinsic_eligible: Vec::new(),
            intrinsic_enabled: associative,
            intrinsic_include_fixed: false,
            intrinsic_regulate: associative,
            treatment: None,
            gate_override: None,
            tick_log: None,
            incoming_log: None,
            wake: Vec::new(),
            wake_list: Vec::new(),
            has_wake: Vec::new(),
            learning_ticks: 0,
            last_spike: Vec::new(),
            evidence: None,
            sensory_inputs: HashMap::new(),
            intrinsic_updates: 0,
            association_consolidations: 0,
            developing: false,
            short_term: false,
            rng: PyRandom::new(0),
            dynamics: HashMap::new(),
            transmission_gains: HashMap::new(),
            reward_dirty: HashSet::new(),
            temporal_context: None,
            reward: None,
            prediction: None,
            motors: HashSet::new(),
            memory_gate: Vec::new(),
            gate_rng: PyRandom::new(0),
            gumbel_gate_noise: false,
            local_memory_gates: HashMap::new(),
            local_gate_inputs: HashMap::new(),
            local_gate_nodes: HashSet::new(),
            active_local_gates: Vec::new(),
        }
    }

    /// `DevelopingLattice.__init__` on top of an associative lattice.
    pub fn make_developing(&mut self, options: DevelopingOptions, reward: Option<RewardSystem>) -> Result<()> {
        self.developing = true;
        self.short_term = options.systems.iter().any(|s| s == "short-term");
        self.rng = PyRandom::new(options.seed);
        if let Some(mut reward) = reward {
            reward.attach(self)?;
            self.reward = Some(reward);
        }
        let replay = options.systems.iter().any(|s| s == "replay");
        let efference = options.systems.iter().any(|s| s == "prediction");
        if replay || efference {
            self.prediction = Some(PredictionCircuit::new(options.seed ^ 0xFA57, replay, efference));
        }
        if options.learned_memory_release {
            for column in 0..2 {
                let mut cell = Node::new((-11, column), Kind::MemoryGate, vec![]);
                cell.refractory_ticks = 0;
                cell.membrane_retention = 0.0;
                let id = self.add_node(cell)?;
                self.memory_gate.push(id);
            }
        }
        self.gate_rng = PyRandom::new(options.seed ^ 0xBA7E);
        self.gumbel_gate_noise = options.gumbel_gate_noise;
        Ok(())
    }

    pub fn id(&self, pos: Pos) -> Option<Id> {
        self.index.get(&pos).copied()
    }

    pub fn pos(&self, id: Id) -> Pos {
        self.nodes[id].pos
    }

    pub fn add_node(&mut self, node: Node) -> Result<Id> {
        if self.index.contains_key(&node.pos) {
            return err(format!("lattice position {:?} is already occupied", node.pos));
        }
        let id = self.nodes.len();
        self.index.insert(node.pos, id);
        let pending = node.has_pending_state();
        let eligible = node.kind != Kind::Conflict && self.intrinsic_enabled
            && (self.intrinsic_include_fixed || !node.fixed_infrastructure);
        let threshold = node.threshold;
        self.nodes.push(node);
        self.spiked.push(false);
        self.excitatory.push(false);
        self.drive.push(0.0);
        self.has_drive.push(false);
        self.eligibility.push(0.0);
        self.pending.push(false);
        self.reference_thresholds.push(if eligible && self.intrinsic_regulate { Some(threshold) } else { None });
        self.intrinsic_eligible.push(eligible);
        self.wake.push(WakeActivity::default());
        self.has_wake.push(false);
        self.last_spike.push(None);
        if pending {
            self.pending[id] = true;
            self.pending_list.push(id);
        }
        if let Some(mut treatment) = self.treatment.take() {
            treatment.original.insert(id, threshold);
            self.apply_variation(&mut treatment, id);
            treatment.initial.insert(id, self.nodes[id].threshold);
            self.treatment = Some(treatment);
        }
        Ok(id)
    }

    fn apply_variation(&mut self, treatment: &mut Treatment, id: Id) {
        // Adding a fixed monitor must not shift the diversity RNG for existing
        // neurons, even in experiments that vary ordinary fixed infrastructure.
        if self.nodes[id].kind == Kind::Conflict {
            return;
        }
        if let Some(factor) = treatment.variation() {
            if self.intrinsic_eligible[id] {
                self.nodes[id].threshold *= factor;
            }
        }
    }

    /// Install a threshold treatment on a non-associative lattice (research control).
    pub fn install_treatment(&mut self, mut treatment: Treatment, regulate: bool, include_fixed: bool) -> Result<()> {
        if self.associative || self.developing {
            return err("threshold treatments apply only to non-associative lattices");
        }
        if self.treatment.is_some() {
            return err("a threshold treatment is already installed");
        }
        self.intrinsic_enabled = true;
        self.intrinsic_include_fixed = include_fixed;
        self.intrinsic_regulate = regulate;
        let mut ids: Vec<Id> = (0..self.nodes.len()).filter(|&id| self.nodes[id].alive).collect();
        self.sort_by_pos(&mut ids);
        for &id in &ids {
            let node = &self.nodes[id];
            let eligible = node.kind != Kind::Conflict && (include_fixed || !node.fixed_infrastructure);
            self.intrinsic_eligible[id] = eligible;
            self.reference_thresholds[id] = if eligible && regulate { Some(node.threshold) } else { None };
            treatment.original.insert(id, node.threshold);
        }
        for &id in &ids {
            self.apply_variation(&mut treatment, id);
        }
        for &id in &ids {
            treatment.initial.insert(id, self.nodes[id].threshold);
        }
        self.intrinsic_learning = false;
        self.treatment = Some(treatment);
        Ok(())
    }

    /// Run one sleep boundary of an installed treatment.
    pub fn treatment_sleep(&mut self) {
        let start = Treatment::timer();
        let updates = self.intrinsic_sleep();
        if let Some(treatment) = self.treatment.as_mut() {
            treatment.count("sleep_boundaries", 1);
            treatment.count("intrinsic_updates", updates);
            treatment.window = 0;
            treatment.sleep_seconds += start.elapsed().as_secs_f64();
        }
    }

    /// Begin or end a treatment training phase (`MeasuredLattice.training_phase`).
    pub fn treatment_phase(&mut self, training: bool, regulate: bool) {
        if !training && self.treatment.as_ref().is_some_and(|t| t.window != 0) {
            self.treatment_sleep();
        }
        let regulate_thresholds = self.intrinsic_regulate;
        if let Some(treatment) = self.treatment.as_mut() {
            treatment.training = training;
        }
        self.intrinsic_learning = training && regulate_thresholds && regulate;
    }

    /// Delete cells for an explicit structural retirement.
    pub fn remove_nodes(&mut self, removed: &HashSet<Id>) {
        for &id in removed {
            self.nodes[id].alive = false;
            self.nodes[id].links.clear();
            self.nodes[id].neighbours.clear();
            let pos = self.nodes[id].pos;
            self.index.remove(&pos);
            self.spiked[id] = false;
            self.pending[id] = false;
            self.eligibility[id] = 0.0;
            self.has_drive[id] = false;
            self.reference_thresholds[id] = None;
        }
        self.spikes.retain(|id| !removed.contains(id));
        self.pending_list.retain(|id| !removed.contains(id));
        self.eligibility_list.retain(|id| !removed.contains(id));
        self.drive_list.retain(|id| !removed.contains(id));
    }

    /// Release retired cells: drop them from storage and renumber the survivors in
    /// their existing order (the order a Python dict keeps after deletions).
    /// Returns the old-to-new id map. Only lattices without developing systems or
    /// associative evidence can be compacted; those hold no other cell references.
    pub fn compact(&mut self) -> Result<Vec<Option<Id>>> {
        if self.developing || self.evidence.is_some() || !self.sensory_inputs.is_empty() || !self.motors.is_empty()
            || !self.dynamics.is_empty() || self.reward.is_some() || self.prediction.is_some()
            || !self.memory_gate.is_empty() || !self.local_memory_gates.is_empty() {
            return err("only lattices without developing systems can release retired cells");
        }
        let mut map = vec![None; self.nodes.len()];
        let mut next = 0;
        for (id, node) in self.nodes.iter().enumerate() {
            if node.alive {
                map[id] = Some(next);
                next += 1;
            }
        }
        let keep = |id: Id| map[id];
        let remap_list = |list: &mut Vec<Id>| {
            *list = list.iter().filter_map(|&id| keep(id)).collect();
        };
        fn retain_alive<T>(values: &mut Vec<T>, map: &[Option<Id>]) {
            let mut index = 0;
            values.retain(|_| {
                let alive = map[index].is_some();
                index += 1;
                alive
            });
            values.shrink_to_fit();
        }
        let mut nodes = std::mem::take(&mut self.nodes);
        nodes.retain(|node| node.alive);
        for node in nodes.iter_mut() {
            remap_list(&mut node.neighbours);
            node.links.retain(|link| keep(link.target).is_some());
            for link in node.links.iter_mut() {
                link.target = keep(link.target).unwrap();
            }
            node.self_recurrence = node.self_recurrence.and_then(keep);
            remap_list(&mut node.association_targets);
            remap_list(&mut node.association_dirty);
            remap_list(&mut node.sequence_targets);
            node.target_activity = node.target_activity.iter().filter_map(|&(t, v)| keep(t).map(|t| (t, v))).collect();
        }
        nodes.shrink_to_fit();
        self.nodes = nodes;
        self.index = self.nodes.iter().enumerate().map(|(id, node)| (node.pos, id)).collect();
        retain_alive(&mut self.spiked, &map);
        retain_alive(&mut self.excitatory, &map);
        retain_alive(&mut self.drive, &map);
        retain_alive(&mut self.has_drive, &map);
        retain_alive(&mut self.eligibility, &map);
        retain_alive(&mut self.pending, &map);
        retain_alive(&mut self.reference_thresholds, &map);
        retain_alive(&mut self.intrinsic_eligible, &map);
        retain_alive(&mut self.wake, &map);
        retain_alive(&mut self.has_wake, &map);
        retain_alive(&mut self.last_spike, &map);
        remap_list(&mut self.spikes);
        remap_list(&mut self.drive_list);
        remap_list(&mut self.eligibility_list);
        remap_list(&mut self.pending_list);
        remap_list(&mut self.wake_list);
        if let Some(treatment) = self.treatment.as_mut() {
            let mut original = crate::math::ordmap::OrdMap::new();
            for (id, value) in treatment.original.iter() {
                if let Some(id) = keep(id) {
                    original.insert(id, value);
                }
            }
            treatment.original = original;
            let remap_counts = |counts: &HashMap<Id, i64>| counts.iter().filter_map(|(&id, &v)| keep(id).map(|id| (id, v))).collect();
            treatment.spike_counts = remap_counts(&treatment.spike_counts);
            treatment.blank_spikes = remap_counts(&treatment.blank_spikes);
            treatment.initial = treatment.initial.iter().filter_map(|(&id, &v)| keep(id).map(|id| (id, v))).collect();
            treatment.propagated = treatment.propagated.iter()
                .filter_map(|&(s, t)| Some((keep(s)?, keep(t)?))).collect();
        }
        if let Some(rule) = self.gate_override.as_mut() {
            match (keep(rule.keep), keep(rule.release), keep(rule.move_motor)) {
                (Some(k), Some(r), Some(m)) => {
                    rule.keep = k;
                    rule.release = r;
                    rule.move_motor = m;
                    remap_list(&mut rule.report_motors);
                }
                _ => self.gate_override = None,
            }
        }
        if let Some(log) = self.tick_log.as_mut() {
            for record in log.iter_mut() {
                remap_list(&mut record.previous);
                remap_list(&mut record.fired);
                record.incoming = record.incoming.iter().filter_map(|&(s, t, w, e)| Some((keep(s)?, keep(t)?, w, e))).collect();
                let pairs: Vec<_> = record.cells.iter().zip(&record.drive)
                    .filter_map(|(c, &d)| keep(c.0).map(|id| ((id, c.1, c.2, c.3, c.4, c.5, c.6), d))).collect();
                record.cells = pairs.iter().map(|p| p.0).collect();
                record.drive = pairs.iter().map(|p| p.1).collect();
            }
        }
        Ok(map)
    }

    pub fn sort_by_pos(&self, ids: &mut [Id]) {
        ids.sort_by_key(|&id| self.nodes[id].pos);
    }

    pub fn alive(&self, id: Id) -> bool {
        id < self.nodes.len() && self.nodes[id].alive
    }

    pub fn trace(&self, id: Id) -> f64 {
        self.eligibility[id]
    }

    // ----- activity resets -------------------------------------------------

    pub fn reset_activity(&mut self) {
        if self.treatment.as_ref().is_some_and(|t| t.sleep_on_reset && t.training && t.window >= SLEEP_INTERVAL) {
            self.treatment_sleep();
        }
        for &id in &self.spikes {
            self.spiked[id] = false;
        }
        self.spikes.clear();
        for &id in &self.drive_list {
            self.has_drive[id] = false;
        }
        self.drive_list.clear();
        for &id in &self.eligibility_list {
            self.eligibility[id] = 0.0;
        }
        self.eligibility_list.clear();
        for &id in &self.pending_list {
            let node = &mut self.nodes[id];
            node.potential = 0.0;
            node.refractory = 0;
            node.adaptation = 0.0;
            self.pending[id] = false;
        }
        self.pending_list.clear();
        if self.associative {
            for node in self.nodes.iter_mut() {
                if node.kind.is_holding() {
                    node.remaining = 0;
                }
            }
            for value in self.last_spike.iter_mut() {
                *value = None;
            }
            if let Some(evidence) = self.evidence.as_mut() {
                evidence.last_any = None;
                evidence.last_input.clear();
            }
        }
        if self.developing {
            self.transmission_gains.clear();
            let clock = self.context_clock;
            for state in self.dynamics.values_mut() {
                state.reset_activity(clock);
            }
            if let Some(prediction) = self.prediction.as_mut() {
                prediction.reset_activity(&mut self.nodes, clock);
            }
            if let Some(mut reward) = self.reward.take() {
                reward.reset_activity(self);
                self.reward = Some(reward);
            }
        }
    }

    pub fn reset_context(&mut self) {
        if let Some(context) = &mut self.temporal_context {
            *context = TemporalContext::default();
        }
        self.context_generation += 1;
    }
}
