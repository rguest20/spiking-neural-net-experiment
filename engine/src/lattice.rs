//! The spiking lattice: propagation, competition, context, intrinsic regulation,
//! associative consolidation and the developing-lattice extensions.

use std::collections::{HashMap, HashSet};

use crate::node::{err, Evidence, Id, Kind, LearnInput, Modulation, Node, Pos, Result, SynapticContext};
use crate::prediction::PredictionCircuit;
use crate::pymath::{pmax, pmin, ppow, psum};
use crate::reward::RewardSystem;
use crate::rng::PyRandom;
use crate::temporal_context::TemporalContext;
use crate::treatment::{Treatment, SLEEP_INTERVAL};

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
}

impl Currents {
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
        let eligible = self.intrinsic_enabled && (self.intrinsic_include_fixed || !node.fixed_infrastructure);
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
            let eligible = include_fixed || !node.fixed_infrastructure;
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
            let mut original = crate::ordmap::OrdMap::new();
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

    // ----- context ---------------------------------------------------------

    fn context_activity(&self, id: Id) -> f64 {
        let node = &self.nodes[id];
        if node.context_generation != self.context_generation {
            return 0.0;
        }
        node.context_activity * ppow(0.9, (self.context_clock - node.context_tick) as f64)
    }

    fn context_sample(&self, source: Id, target: Id) -> f64 {
        (self.context_activity(source) + self.context_activity(target)) / 2.0
    }

    fn tagged_context_sample(&self, source: Id, target: Id, state: &SynapticContext) -> f64 {
        let current = self.context_sample(source, target);
        if state.tag_tick < 0 || state.tag_generation != self.tag_generation || state.sample_generation != self.context_generation {
            return current;
        }
        let freshness = ppow(0.82, (self.context_clock - state.tag_tick) as f64);
        current + freshness * (state.sample - current)
    }

    fn context_factor_at(&self, source: Id, index: usize, tagged: bool) -> f64 {
        let link = &self.nodes[source].links[index];
        let Some(state) = link.context.as_deref() else { return 1.0 };
        if state.observations == 0 {
            return 1.0;
        }
        let target = link.target;
        let sample = if tagged { self.tagged_context_sample(source, target, state) } else { self.context_sample(source, target) };
        0.25 + 0.75 * pmax(0.0, 1.0 - (sample - state.preference).abs())
    }

    fn index_of(&self, source: Id, target: Id) -> usize {
        self.nodes[source].link_index(target).expect("missing synapse")
    }

    pub fn learning_factor(&self, source: Id, target: Id) -> f64 {
        if self.context_mode.plasticity {
            self.context_factor_at(source, self.index_of(source, target), true)
        } else {
            1.0
        }
    }

    pub fn tag_factor(&self, source: Id, target: Id) -> f64 {
        if !self.context_mode.tags {
            return 1.0;
        }
        self.tag_factor_at(source, self.index_of(source, target))
    }

    fn tag_factor_at(&self, source: Id, index: usize) -> f64 {
        let state = self.nodes[source].links[index].context.as_deref();
        match state {
            Some(state) if state.tag_tick >= 0 && state.tag_generation == self.tag_generation => {
                0.25 + 0.75 * ppow(0.82, (self.context_clock - state.tag_tick) as f64)
            }
            _ => 0.25,
        }
    }

    pub fn contradiction_factor(&mut self, source: Id, target: Id, modulation: f64) -> f64 {
        if modulation == 0.0 || !self.context_mode.plasticity {
            return modulation;
        }
        let index = self.index_of(source, target);
        match self.nodes[source].links[index].context.as_deref() {
            Some(state) if state.observations != 0 => {}
            _ => return modulation,
        }
        let affinity = pmax(0.05, (self.context_factor_at(source, index, true) - 0.25) / 0.75);
        let state = self.nodes[source].links[index].context.as_deref_mut().unwrap();
        state.contradiction_evidence = pmin(3.0, state.contradiction_evidence + affinity);
        if state.contradiction_evidence >= 3.0 {
            modulation * affinity
        } else {
            0.0
        }
    }

    pub fn reinforce_context(&mut self, source: Id, target: Id) {
        if !(self.context_mode.transmission || self.context_mode.plasticity) {
            return;
        }
        let index = self.index_of(source, target);
        if self.nodes[source].links[index].context.is_none() {
            self.nodes[source].links[index].context = Some(Box::default());
        }
        let state = *self.nodes[source].links[index].context.as_deref().unwrap();
        let sample = self.tagged_context_sample(source, target, &state);
        let state = self.nodes[source].links[index].context.as_deref_mut().unwrap();
        state.preference += (sample - state.preference) * if state.observations == 0 { 1.0 } else { 0.05 };
        state.observations = (state.observations + 1).min(255);
        state.contradiction_evidence *= 0.5;
    }

    /// Attenuate only the stable contribution when the current context differs.
    pub fn temporal_gain(&self, link: &crate::node::Synapse) -> f64 {
        match (&self.temporal_context, &link.temporal_anchor) {
            (Some(context), Some(anchor)) => context.gain(anchor),
            _ => 1.0,
        }
    }

    pub fn consolidate_reward_contact(&mut self, source: Id, target: Id) -> bool {
        if self.reward.as_ref().is_some_and(|reward| reward.stable_writes_paused) {
            self.reward_dirty.insert((source, target));
            return false;
        }
        let link = self.nodes[source].link(target).expect("dirty contact");
        if !link.metaplastic && link.labile <= link.stable {
            return false;
        }
        let context = self.temporal_context.as_ref()
            .filter(|context| self.motors.contains(&target) && !context.pattern.is_empty());
        let gain = self.temporal_gain(link);
        let link = self.nodes[source].link_mut(target).unwrap();
        if let Some(context) = context {
            let increase = 0.45 * gain * (link.labile - link.stable).max(0.0);
            if increase > 0.0 {
                link.temporal_anchor.get_or_insert_with(|| context.pattern.clone());
                link.stable += increase;
                link.refresh_weight();
            }
        } else {
            link.resolve_labile();
        }
        true
    }

    // ----- transmission ----------------------------------------------------

    pub fn effective_weight_at(&self, source: Id, index: usize) -> f64 {
        let link = &self.nodes[source].links[index];
        let gain = self.temporal_gain(link);
        let mut weight = link.weight;
        if gain < 1.0 {
            let magnitude = (weight.abs() - (1.0 - gain) * link.stable).max(0.0);
            weight = magnitude.copysign(weight);
        }
        if self.context_mode.transmission && link.plastic {
            weight *= self.context_factor_at(source, index, false);
        }
        if !self.developing {
            return weight;
        }
        let edge = (source, link.target);
        if let Some(reward) = self.reward.as_ref() {
            if !reward.frustration.is_empty() && reward.frustration.contains_key(&edge) {
                weight *= 1.0 - reward.suppression(edge, self.context_clock);
            }
        }
        if let Some(&gain) = self.transmission_gains.get(&edge) {
            return weight * gain;
        }
        match self.dynamics.get(&edge) {
            None => weight,
            Some(state) => weight * state.gain(self.context_clock),
        }
    }

    pub fn effective_weight(&self, source: Id, target: Id) -> f64 {
        self.effective_weight_at(source, self.index_of(source, target))
    }

    // ----- ticks -----------------------------------------------------------

    #[inline]
    fn add_drive(&mut self, target: Id, value: f64) {
        if !self.has_drive[target] {
            self.has_drive[target] = true;
            self.drive[target] = 0.0;
            self.drive_list.push(target);
        }
        self.drive[target] += value;
    }

    #[inline]
    fn get_drive(&self, id: Id) -> f64 {
        if self.has_drive[id] {
            self.drive[id]
        } else {
            0.0
        }
    }

    fn base_competition_losers(&self, competition: &[Id], losers: &mut HashSet<Id>) {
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

    fn competition_losers(&self, competition: &[Id]) -> HashSet<Id> {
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

    fn assigned_losers(&self, competition: &[Id]) -> HashSet<Id> {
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
    fn base_tick(&mut self, stimulus: &[Id], learning: bool, competition: &[Id], currents: &Currents) -> Result<()> {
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
            if node.integrate(drive, inhibited, clock) {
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
                    let input = LearnInput { spiked: &self.spiked, excitatory: &self.excitatory, evidence: self.evidence.as_ref() };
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

    fn learning_factor_at(&self, source: Id, index: usize) -> f64 {
        if self.context_mode.plasticity {
            self.context_factor_at(source, index, true)
        } else {
            1.0
        }
    }

    fn tag_factor_at_mode(&self, source: Id, index: usize) -> f64 {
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
    fn associative_tick(&mut self, stimulus: &[Id], learning: bool, competition: &[Id], currents: &Currents) -> Result<()> {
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
                for node in self.nodes.iter_mut() {
                    if node.alive && node.kind == Kind::Associative {
                        total += node.consolidate_associations();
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
                    (id, n.potential, n.refractory, n.threshold, n.adaptation, n.membrane_retention, n.adaptation_decay)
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

    fn recruit_gate_inputs(&mut self, gate: (Id, Id), nearby: &[Id]) -> Result<()> {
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

    fn local_gate_currents(&mut self, learning: bool) -> (f64, f64) {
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

    fn developing_tick(&mut self, stimulus: &[Id], learning: bool, competition: &[Id], currents: &Currents) -> Result<()> {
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
