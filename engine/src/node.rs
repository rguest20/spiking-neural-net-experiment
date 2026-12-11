//! Neurons, synapses and their local (per-cell) dynamics and plasticity.
//!
//! Python's class hierarchy is flattened into one cell type with a `Kind` tag.
//! Every rule here uses only the cell's own state, its own contacts and the
//! spike flags of its targets.

use std::sync::Arc;

use crate::memory::temporal_context::ContextPattern;

use crate::math::pymath::{pmax, pmin, ppow, psum};

pub type Pos = (i32, i32);
pub type Id = usize;

/// Sorted positions of the sensory inputs active at observation onset.
pub type SensoryPattern = Arc<[Pos]>;

#[derive(Clone, Debug, Default)]
pub struct SoftCapture {
    pub pending: Option<SensoryPattern>,
    pub consolidated: Option<SensoryPattern>,
}

pub const LABILE_LIMIT: f64 = 0.65;
pub const CONTRADICTIONS_REQUIRED: i64 = 3;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// `SpikingNode`: sensors, motors and reward cells.
    Plain,
    /// `CreditRelay` without additional behaviour.
    Credit,
    /// `ActivityRelay`: a credit relay that records its last spike tick.
    Activity,
    Associative,
    InhibitoryRelay,
    Sequence,
    Conjunction,
    Interneuron,
    Memory,
    InhibitoryMemory,
    MemoryGate,
    /// Fixed coincidence monitor for competing motor plans.
    Conflict,
}

impl Kind {
    pub fn is_credit(self) -> bool {
        !matches!(self, Kind::Plain | Kind::InhibitoryRelay | Kind::Conflict)
    }

    pub fn is_interneuron(self) -> bool {
        matches!(self, Kind::Interneuron | Kind::InhibitoryMemory)
    }

    pub fn is_holding(self) -> bool {
        matches!(self, Kind::Memory | Kind::InhibitoryMemory)
    }

    pub fn name(self) -> &'static str {
        match self {
            Kind::Plain => "node",
            Kind::Credit => "credit_relay",
            Kind::Activity => "activity_relay",
            Kind::Associative => "associative_relay",
            Kind::InhibitoryRelay => "inhibitory_relay",
            Kind::Sequence => "sequence",
            Kind::Conjunction => "conjunction",
            Kind::Interneuron => "interneuron",
            Kind::Memory => "memory",
            Kind::InhibitoryMemory => "inhibitory_memory",
            Kind::MemoryGate => "memory_gate",
            Kind::Conflict => "conflict",
        }
    }
}

/// `Synapse` (Plain), `CreditSynapse` (Credit) or `InhibitorySynapse` (Inhibitory).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SynKind {
    Plain,
    Credit,
    Inhibitory,
}

impl SynKind {
    pub fn name(self) -> &'static str {
        match self {
            SynKind::Plain => "plain",
            SynKind::Credit => "credit",
            SynKind::Inhibitory => "inhibitory",
        }
    }
}

#[derive(Clone, Copy, Default, Debug)]
pub struct ActionPrediction {
    pub intermediate_reward: f64,
    pub terminal_reward: f64,
    pub curiosity_prediction: f64,
    pub fast_error: f64,
    pub slow_error: f64,
    pub curiosity_observations: i64,
    pub activity_average: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct SynapticContext {
    pub tag_tick: i64,
    pub tag_generation: i64,
    pub sample: f64,
    pub sample_generation: i64,
    pub preference: f64,
    pub observations: i64,
    pub contradiction_evidence: f64,
}

impl Default for SynapticContext {
    fn default() -> Self {
        SynapticContext {
            tag_tick: -1,
            tag_generation: 0,
            sample: 0.0,
            sample_generation: 0,
            preference: 0.0,
            observations: 0,
            contradiction_evidence: 0.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Synapse {
    pub target: Id,
    pub kind: SynKind,
    pub weight: f64,
    pub plastic: bool,
    pub context: Option<Box<SynapticContext>>,
    pub labile: f64,
    pub stable: f64,
    /// Per-regime consolidated strengths for the opt-in dendritic branch experiment.
    /// Empty retains the historical scalar stable trace exactly.
    pub stable_branches: Vec<f64>,
    pub contradictions: i64,
    pub metaplastic: bool,
    pub capture_ready: bool,
    pub soft_capture: Option<Box<SoftCapture>>,
    pub temporal_anchor: Option<ContextPattern>,
    pub prediction: ActionPrediction,
    pub motor_inhibition: f64,
    pub fast: f64,
    /// Transient depression on a motor contact after a failed action.
    pub failure_brake: f64,
}

impl Synapse {
    pub fn stable_for_belief(&self, belief: &[f64]) -> f64 {
        if self.stable_branches.len() != belief.len() || self.stable_branches.is_empty() {
            return self.stable;
        }
        self.stable_branches.iter().zip(belief).map(|(stable, weight)| stable * weight).sum()
    }

    pub fn weight_for_belief(&self, belief: &[f64]) -> f64 {
        if self.kind == SynKind::Plain || self.stable_branches.len() != belief.len() || belief.is_empty() {
            // Unallocated contacts express the cached scalar weight exactly.
            return self.weight;
        }
        let stable = self.stable_for_belief(belief);
        let mut magnitude = pmax(0.0, pmax(self.labile, stable) + self.fast);
        if self.soft_capture.is_some() {
            magnitude = magnitude.min(LABILE_LIMIT);
        }
        if self.kind == SynKind::Inhibitory { -magnitude } else { magnitude }
    }

    /// Assign everything consolidated so far to branch 0; secondary compartments start cold.
    pub fn initialize_stable_branches(&mut self, count: usize) {
        if self.stable_branches.len() != count {
            self.stable_branches = vec![0.0; count];
            if let Some(first) = self.stable_branches.first_mut() { *first = self.stable; }
        }
    }

    /// Run a scalar edit of `stable` against the belief readout and distribute its change
    /// over the compartments in proportion to belief. Uncompartmentalised contacts are
    /// edited exactly as before.
    pub fn edit_stable(&mut self, belief: &[f64], edit: impl FnOnce(&mut Synapse)) {
        if self.stable_branches.len() != belief.len() || belief.is_empty() {
            edit(self);
            return;
        }
        let before = self.stable_for_belief(belief);
        self.stable = before;
        edit(self);
        let delta = self.stable - before;
        if delta != 0.0 {
            for (stable, weight) in self.stable_branches.iter_mut().zip(belief) {
                *stable = pmax(0.0, *stable + delta * weight);
            }
        }
        self.stable = self.stable_for_belief(belief);
        self.refresh_weight();
    }

    pub fn consolidate_branches(&mut self, belief: &[f64], gain: f64) {
        if self.stable_branches.len() != belief.len() || belief.is_empty() { return; }
        for (stable, weight) in self.stable_branches.iter_mut().zip(belief) {
            *stable += 0.45 * gain * (*weight) * pmax(0.0, self.labile - *stable);
        }
        self.stable = self.stable_for_belief(belief);
        self.refresh_weight();
    }

    pub fn resolve_labile_branches(&mut self, belief: &[f64]) {
        if self.stable_branches.len() != belief.len() || belief.is_empty() { self.resolve_labile(); return; }
        if self.metaplastic {
            if self.capture_ready {
                let before = self.stable_for_belief(belief);
                self.consolidate_branches(belief, 1.0);
                if let Some(context) = self.soft_capture.as_mut() {
                    let captured = context.pending.take();
                    if self.stable > before && context.consolidated.is_none() { context.consolidated = captured; }
                }
                self.capture_ready = false;
            } else {
                let stable = self.stable_for_belief(belief);
                self.labile += 0.1 * (stable - self.labile);
                self.refresh_weight();
            }
        } else {
            self.consolidate_branches(belief, 1.0);
        }
    }

    pub fn plain(target: Id, weight: f64, plastic: bool) -> Self {
        Synapse {
            target,
            kind: SynKind::Plain,
            weight,
            plastic,
            context: None,
            labile: 0.0,
            stable: 0.0,
            stable_branches: Vec::new(),
            contradictions: 0,
            metaplastic: false,
            capture_ready: false,
            soft_capture: None,
            temporal_anchor: None,
            prediction: ActionPrediction::default(),
            motor_inhibition: 0.0,
            fast: 0.0,
            failure_brake: 0.0,
        }
    }

    pub fn is_replay(&self) -> bool {
        self.kind != SynKind::Plain
    }

    pub fn refresh_weight(&mut self) {
        match self.kind {
            SynKind::Plain => {}
            SynKind::Credit | SynKind::Inhibitory => {
                let mut magnitude = pmax(0.0, pmax(self.labile, self.stable) + self.fast);
                if self.soft_capture.is_some() {
                    magnitude = magnitude.min(LABILE_LIMIT);
                }
                self.weight = if self.kind == SynKind::Inhibitory { -magnitude } else { magnitude };
            }
        }
    }

    pub fn consolidate(&mut self) {
        self.stable += 0.45 * pmax(0.0, self.labile - self.stable);
        self.refresh_weight();
    }

    pub fn resolve_labile(&mut self) {
        if self.metaplastic {
            if self.capture_ready {
                let before = self.stable;
                self.consolidate();
                if let Some(context) = self.soft_capture.as_mut() {
                    let captured = context.pending.take();
                    // Later co-activation cannot silently replace the context that protected the contact.
                    if self.stable > before && context.consolidated.is_none() {
                        context.consolidated = captured;
                    }
                }
                self.capture_ready = false;
            } else {
                self.labile += 0.1 * (self.stable - self.labile);
                self.refresh_weight();
            }
        } else if self.labile > self.stable {
            self.consolidate();
        }
    }

    pub fn contradict(&mut self, rate: f64) {
        self.contradictions = (self.contradictions + 1).min(CONTRADICTIONS_REQUIRED);
        if self.contradictions == CONTRADICTIONS_REQUIRED {
            self.stable *= 1.0 - rate;
            self.refresh_weight();
        }
    }

    pub fn contradict_branches(&mut self, rate: f64, belief: &[f64]) {
        self.contradictions = (self.contradictions + 1).min(CONTRADICTIONS_REQUIRED);
        if self.contradictions == CONTRADICTIONS_REQUIRED {
            if self.stable_branches.len() == belief.len() && !belief.is_empty() {
                for (stable, weight) in self.stable_branches.iter_mut().zip(belief) {
                    *stable *= 1.0 - rate * weight;
                }
            } else {
                self.stable *= 1.0 - rate;
            }
            self.refresh_weight();
        }
    }
}

#[derive(Clone, Debug)]
pub struct Node {
    pub pos: Pos,
    pub kind: Kind,
    pub alive: bool,
    pub neighbours: Vec<Id>,
    pub links: Vec<Synapse>,
    pub inhibitory: bool,
    pub potential: f64,
    pub refractory: i64,
    pub threshold: f64,
    pub refractory_ticks: i64,
    pub adaptation_rate: f64,
    pub adaptation_decay: f64,
    pub adaptation: f64,
    pub membrane_retention: f64,
    pub potentiation_rate: f64,
    pub synaptic_retention: f64,
    pub action_recency: f64,
    pub fixed_infrastructure: bool,
    pub context_activity: f64,
    pub context_tick: i64,
    pub context_generation: i64,
    // CreditRelay
    pub hits: i64,
    pub intermediate_reward: f64,
    pub terminal_reward: f64,
    pub curiosity_prediction: f64,
    pub fast_error: f64,
    pub slow_error: f64,
    pub curiosity_observations: i64,
    pub self_recurrence: Option<Id>,
    // ActivityRelay
    pub last_spike_tick: i64,
    // AssociativeRelay
    pub association_targets: Vec<Id>,
    pub association_dirty: Vec<Id>,
    pub association_rate: f64,
    pub has_evidence: bool,
    // InhibitoryRelay
    pub target_activity: Vec<(Id, f64)>,
    // SequenceNode
    pub sequence_targets: Vec<Id>,
    pub replay_activity: f64,
    pub replay_tick: i64,
    // Working memory
    pub hold_ticks: i64,
    pub remaining: i64,
}

#[derive(Debug)]
pub struct EngineError(pub String);

pub type Result<T> = std::result::Result<T, EngineError>;

pub fn err<T>(message: impl Into<String>) -> Result<T> {
    Err(EngineError(message.into()))
}

/// Read-only spike information available to local learning rules.
pub struct LearnInput<'a> {
    pub spiked: &'a [bool],
    pub excitatory: &'a [bool],
    pub evidence: Option<&'a Evidence>,
    /// Current regime belief (empty for single-branch brains).
    pub belief: &'a [f64],
}

/// Recency of each relay's own feedforward sensory input (`SensoryEvidence`).
#[derive(Clone, Debug)]
pub struct Evidence {
    pub decay: f64,
    pub window: i64,
    pub tick: i64,
    pub last_any: Option<i64>,
    pub last_input: std::collections::HashMap<Id, i64>,
}

impl Evidence {
    pub fn new() -> Self {
        Evidence {
            decay: 0.5,
            window: 2,
            tick: 0,
            last_any: None,
            last_input: Default::default(),
        }
    }

    pub fn support(&self, position: Id) -> f64 {
        match self.last_input.get(&position) {
            None => 0.0,
            Some(&last) => ppow(self.decay, (self.tick - last) as f64),
        }
    }

    pub fn observing(&self) -> bool {
        matches!(self.last_any, Some(last) if self.tick - last <= self.window)
    }
}

pub type Modulation = Option<Vec<(Id, f64)>>;

#[inline]
fn modulation_factor(modulation: &Modulation, target: Id) -> f64 {
    match modulation {
        None => 1.0,
        Some(values) => values.iter().find(|(t, _)| *t == target).map(|(_, f)| *f).unwrap_or(1.0),
    }
}

impl Node {
    pub fn new(pos: Pos, kind: Kind, neighbours: Vec<Id>) -> Self {
        Node {
            pos,
            kind,
            alive: true,
            neighbours,
            links: Vec::new(),
            inhibitory: false,
            potential: 0.0,
            refractory: 0,
            threshold: 1.0,
            refractory_ticks: if kind == Kind::Conflict { 0 } else { 2 },
            adaptation_rate: 0.0,
            adaptation_decay: 0.8,
            adaptation: 0.0,
            membrane_retention: if kind == Kind::Conflict { 0.0 } else { 0.6 },
            potentiation_rate: 0.25,
            synaptic_retention: 0.95,
            action_recency: 0.0,
            fixed_infrastructure: kind == Kind::Conflict,
            context_activity: 0.0,
            context_tick: 0,
            context_generation: 0,
            hits: 0,
            intermediate_reward: 0.0,
            terminal_reward: 0.0,
            curiosity_prediction: 0.0,
            fast_error: 0.0,
            slow_error: 0.0,
            curiosity_observations: 0,
            self_recurrence: None,
            last_spike_tick: 0,
            association_targets: Vec::new(),
            association_dirty: Vec::new(),
            association_rate: 0.08,
            has_evidence: false,
            target_activity: Vec::new(),
            sequence_targets: Vec::new(),
            replay_activity: 0.0,
            replay_tick: 0,
            hold_ticks: 12,
            remaining: 0,
        }
    }

    #[inline]
    pub fn link_index(&self, target: Id) -> Option<usize> {
        self.links.iter().position(|link| link.target == target)
    }

    #[inline]
    pub fn link(&self, target: Id) -> Option<&Synapse> {
        self.links.iter().find(|link| link.target == target)
    }

    #[inline]
    pub fn link_mut(&mut self, target: Id) -> Option<&mut Synapse> {
        self.links.iter_mut().find(|link| link.target == target)
    }

    pub fn has_pending_state(&self) -> bool {
        self.potential != 0.0 || self.refractory != 0 || self.adaptation != 0.0
    }

    pub fn mark_association_dirty(&mut self, target: Id) {
        if !self.association_dirty.contains(&target) {
            self.association_dirty.push(target);
        }
    }

    /// `forge_link` including the ReplayNode and CreditRelay overrides.
    pub fn forge_link(&mut self, target: Id, weight: f64, plastic: bool) -> Result<()> {
        let existing = self.link_index(target).is_some();
        if self.kind.is_credit() && !existing && plastic && !(0.0..=LABILE_LIMIT).contains(&weight) {
            return err("a plastic replay link needs a nonnegative weight within the labile limit");
        }
        if !self.neighbours.contains(&target) {
            return err("target is outside the node's neighbourhood");
        }
        if !existing {
            let mut link = Synapse::plain(target, weight, plastic);
            if self.kind.is_credit() && plastic {
                link.kind = SynKind::Credit;
                link.labile = weight;
            }
            self.links.push(link);
        } else if self.kind.is_credit() && plastic {
            let link = self.link_mut(target).unwrap();
            if link.kind == SynKind::Plain {
                // CreditRelay converts an existing contact; its new components start at zero.
                link.kind = SynKind::Credit;
            }
        }
        Ok(())
    }

    /// `ReadoutInterneuron.connect_motor`.
    pub fn connect_motor(&mut self, motor: Id) {
        if self.link_index(motor).is_none() {
            self.neighbours.push(motor);
            let mut link = Synapse::plain(motor, 0.0, true);
            link.kind = SynKind::Inhibitory;
            self.links.push(link);
        }
    }

    pub fn potentiate(&mut self, target: Id, amount: f64) -> Result<()> {
        self.forge_link(target, 0.0, true)?;
        let kind = self.kind;
        let link = self.link_mut(target).unwrap();
        if kind.is_credit() {
            if link.is_replay() {
                link.labile = pmax(0.0, pmin(LABILE_LIMIT, link.labile + amount));
                if amount > 0.0 {
                    link.contradictions = (link.contradictions - 1).max(0);
                }
                link.refresh_weight();
            }
        } else if link.plastic {
            link.weight = pmin(0.65, link.weight + amount);
        }
        Ok(())
    }

    /// Membrane integration; returns whether the cell spikes.
    pub fn integrate(&mut self, drive: f64, inhibited: bool, clock: i64) -> bool {
        if self.kind.is_holding() {
            if inhibited || drive < 0.0 {
                self.remaining = 0;
                self.potential = 0.0;
                return false;
            }
            if drive >= self.threshold {
                self.remaining = self.hold_ticks;
            } else if self.remaining > 0 && drive > 0.0 {
                self.remaining -= 1;
            } else {
                return false;
            }
            self.potential = 0.0;
            return true;
        }
        self.adaptation *= self.adaptation_decay;
        if self.adaptation < 1e-6 {
            self.adaptation = 0.0;
        }
        if self.refractory != 0 {
            self.refractory -= 1;
            return false;
        }
        self.potential = pmax(0.0, self.potential * self.membrane_retention + drive);
        if inhibited || self.potential < self.threshold + self.adaptation {
            return false;
        }
        self.potential = 0.0;
        self.refractory = self.refractory_ticks;
        self.adaptation += self.adaptation_rate;
        if self.kind == Kind::Activity {
            self.last_spike_tick = clock;
        }
        true
    }

    pub fn learn(&mut self, input: &LearnInput, fired: bool, trace: f64, modulation: &Modulation) -> Result<()> {
        match self.kind {
            Kind::Plain => self.learn_spiking(input, fired, trace, modulation),
            Kind::InhibitoryRelay => {
                self.learn_inhibitory(input, fired, modulation);
                Ok(())
            }
            Kind::Credit | Kind::Activity => self.learn_credit(input, fired, trace, modulation),
            Kind::Associative => self.learn_associative(input, fired, trace, modulation),
            Kind::Sequence => {
                self.learn_sequence(input.belief);
                Ok(())
            }
            Kind::Conjunction | Kind::Interneuron | Kind::Memory | Kind::InhibitoryMemory | Kind::MemoryGate | Kind::Conflict => Ok(()),
        }
    }

    fn learn_spiking(&mut self, input: &LearnInput, fired: bool, trace: f64, modulation: &Modulation) -> Result<()> {
        let mut i = 0;
        while i < self.links.len() {
            let target = self.links[i].target;
            if self.links[i].plastic && fired && !input.spiked[target] {
                let factor = modulation_factor(modulation, target);
                let link = &mut self.links[i];
                link.weight = pmax(0.0, link.weight * (1.0 - (1.0 - self.synaptic_retention) * factor));
                if link.weight < 0.05 {
                    self.links.remove(i);
                    continue;
                }
            }
            i += 1;
        }
        if self.inhibitory || (!fired && trace < 0.25) {
            return Ok(());
        }
        let neighbours = self.neighbours.clone();
        for target in neighbours {
            if input.excitatory[target] {
                let factor = modulation_factor(modulation, target);
                if factor == 0.0 {
                    continue;
                }
                if fired {
                    self.potentiate(target, self.potentiation_rate * factor)?;
                }
                if trace >= 0.25 {
                    self.potentiate(target, self.potentiation_rate * trace * factor)?;
                }
            }
        }
        Ok(())
    }

    fn learn_inhibitory(&mut self, input: &LearnInput, fired: bool, modulation: &Modulation) {
        for i in 0..self.links.len() {
            let target = self.links[i].target;
            let slot = self.target_activity.iter().position(|(t, _)| *t == target);
            let mut average = slot.map(|s| self.target_activity[s].1).unwrap_or(0.0);
            average += 0.1 * ((input.spiked[target] as i32 as f64) - average);
            match slot {
                Some(s) => self.target_activity[s].1 = average,
                None => self.target_activity.push((target, average)),
            }
            if fired && self.links[i].plastic {
                let factor = modulation_factor(modulation, target);
                let link = &mut self.links[i];
                link.weight = pmax(-4.0, pmin(-0.012, link.weight - 0.02 * (average - 0.2) * factor));
            }
        }
    }

    fn learn_credit(&mut self, input: &LearnInput, fired: bool, trace: f64, modulation: &Modulation) -> Result<()> {
        // ReplayNode.learn
        if fired {
            let retention = self.synaptic_retention;
            for link in self.links.iter_mut() {
                if link.is_replay() && !input.spiked[link.target] {
                    let factor = modulation_factor(modulation, link.target);
                    link.labile *= 1.0 - (1.0 - retention) * factor;
                    link.refresh_weight();
                }
            }
        }
        let amount = self.potentiation_rate * (fired as i32 as f64 + if trace >= 0.25 { trace } else { 0.0 });
        if !(self.inhibitory || amount == 0.0) {
            let neighbours = self.neighbours.clone();
            for target in neighbours {
                if input.excitatory[target] {
                    let factor = modulation_factor(modulation, target);
                    if factor != 0.0 {
                        self.potentiate(target, amount * factor)?;
                    }
                }
            }
        }
        // CreditRelay self-recurrence
        let Some(recurrence) = self.self_recurrence else { return Ok(()) };
        if fired || trace < 0.25 {
            return Ok(());
        }
        let factor = modulation_factor(modulation, recurrence);
        if let Some(link) = self.link_mut(recurrence) {
            if link.plastic {
                if !link.is_replay() {
                    return err("a recurrent credit link must be a replay synapse");
                }
                link.labile *= 1.0 - 0.05 * factor;
                link.refresh_weight();
            }
        }
        Ok(())
    }

    fn learn_associative(&mut self, input: &LearnInput, fired: bool, trace: f64, modulation: &Modulation) -> Result<()> {
        let evidence = if self.has_evidence { input.evidence } else { None };
        let targets = self.association_targets.clone();
        for &target in &targets {
            let factor = modulation_factor(modulation, target);
            let coactive = input.excitatory[target] && (fired || trace >= 0.25);
            let amount = self.association_rate * (fired as i32 as f64 + if trace >= 0.25 { trace } else { 0.0 }) * factor;
            let index = self.link_index(target).ok_or_else(|| EngineError("missing association".into()))?;
            if !self.links[index].is_replay() {
                return err("associative contacts must be replay synapses");
            }
            let before = self.links[index].weight;
            match evidence {
                Some(evidence) if coactive && evidence.support(target) < 0.25 => {
                    if evidence.observing() {
                        // The contact predicted activity that the target's own input did not supply.
                        let link = &mut self.links[index];
                        link.labile = pmax(0.0, link.labile - amount);
                        link.edit_stable(input.belief, |link| link.stable = pmax(0.0, link.stable - amount));
                        link.refresh_weight();
                    }
                }
                _ if coactive => self.potentiate(target, amount)?,
                _ if fired => {
                    let link = &mut self.links[index];
                    link.labile *= 1.0 - 0.01 * factor;
                    link.refresh_weight();
                }
                _ => {}
            }
            if self.links[index].weight != before {
                self.mark_association_dirty(target);
            }
        }
        let total = psum(targets.iter().map(|&t| self.link(t).unwrap().weight));
        if total > 3.0 {
            for &target in &targets {
                let link = self.link_mut(target).unwrap();
                link.labile *= 3.0 / total;
                link.edit_stable(input.belief, |link| link.stable *= 3.0 / total);
                link.refresh_weight();
                self.mark_association_dirty(target);
            }
        }
        Ok(())
    }

    fn learn_sequence(&mut self, belief: &[f64]) {
        let total = psum(self.sequence_targets.iter().map(|&t| self.link(t).unwrap().weight));
        if total > 3.0 {
            let targets = self.sequence_targets.clone();
            for target in targets {
                let link = self.link_mut(target).unwrap();
                link.labile *= 3.0 / total;
                link.edit_stable(belief, |link| link.stable *= 3.0 / total);
                link.refresh_weight();
            }
        }
    }

    /// `AssociativeRelay.consolidate_associations`.
    pub fn consolidate_associations(&mut self, belief: &[f64]) -> i64 {
        let mut updates = 0;
        let dirty = std::mem::take(&mut self.association_dirty);
        for target in dirty {
            if let Some(link) = self.link_mut(target) {
                if link.stable_branches.len() == belief.len() && !belief.is_empty() {
                    let before = link.stable_for_belief(belief);
                    if link.soft_capture.is_some() {
                        link.edit_stable(belief, |link| link.resolve_labile());
                        updates += (link.stable > before) as i64;
                        if (link.labile - link.stable).abs() > 1e-6 {
                            self.association_dirty.push(target);
                        }
                    } else if link.labile > before {
                        link.edit_stable(belief, |link| link.consolidate());
                        updates += 1;
                    }
                } else if link.soft_capture.is_some() {
                    let before = link.stable;
                    link.resolve_labile();
                    updates += (link.stable > before) as i64;
                    if (link.labile - link.stable).abs() > 1e-6 {
                        self.association_dirty.push(target);
                    }
                } else if link.labile > link.stable {
                    link.consolidate();
                    updates += 1;
                }
            }
        }
        updates
    }
}
