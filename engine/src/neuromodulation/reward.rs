//! Spike-timed reward modulation and neural outcome prediction (`NeuralRewardSystem`).

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::lattice::{Edge, Lattice};
use crate::node::{err, Id, Kind, Node, Result, SensoryPattern, SynKind, Synapse, LABILE_LIMIT};
use crate::math::ordmap::OrdMap;
use crate::math::pymath::{pmax, pmin, ppow, psum};

const FAILURE_BRAKE_LIMIT: f64 = 4.0;

const SYNAPTIC_CAPTURE_THRESHOLD: f64 = 0.5;
const SYNAPTIC_SURPRISE_THRESHOLD: f64 = 0.5;
const SYNAPTIC_LTP_GAIN: f64 = 1.1;
const SYNAPTIC_RELEASE_INERTIA: f64 = 0.1;
const CONSOLIDATION_CONTEXT_SIMILARITY: f64 = 0.85;
/// Compatibility advantage a compartment needs before content moves belief onto it.
const BRANCH_FIT_MARGIN: f64 = 0.02;
/// Belief-weighted stable strength an active motor contact needs before a learning-time regime switch.
const ACTIVE_CONTACT_MASTERY: f64 = 0.20;
/// Matches the surprise level at which uncertainty pauses stable writes.
const REGIME_VOLATILITY: f64 = 0.15;

fn sensory_cosine(first: &SensoryPattern, second: &SensoryPattern) -> f64 {
    if first.is_empty() || second.is_empty() {
        return 0.0;
    }
    let overlap = first.iter().filter(|position| second.binary_search(position).is_ok()).count();
    overlap as f64 / (first.len() as f64 * second.len() as f64).sqrt()
}

pub struct RewardOptions {
    pub decay: f64,
    pub critic_decay: f64,
    pub pairing_decay: Option<f64>,
    pub tag_capture: f64,
    pub reconsolidate: bool,
    pub dendritic_branches: usize,
    pub dendritic_competence_threshold: f64,
    /// Require sustained outcome volatility before a learning-time regime switch.
    pub dendritic_require_volatility: bool,
    /// Scale reward updates down as a contact's slowly consolidated component grows.
    pub synaptic_inertia: f64,
    pub competence_gated_inertia: bool,
    /// Use separate potentiation and depression dynamics with activity-dependent release.
    pub synaptic_asymmetry: bool,
    pub synaptic_soft_bounds: bool,
    pub synaptic_error_release: bool,
    pub uncertainty_pause: bool,
    pub event_uncertainty: bool,
    pub context_gated_plasticity: bool,
    /// Keep established motor strength from being contradicted in a mismatched temporal context.
    pub context_protected_contradiction: bool,
    pub alarm_gain: f64,
    pub fast_gain: f64,
    pub fast_volatility: bool,
    pub attention: bool,
    pub fast_consolidation: f64,
    pub td: bool,
    pub td_discount: f64,
    pub frustration_gain: f64,
    pub frustration_decay: f64,
    pub frustration_suppression: bool,
}

#[derive(Clone)]
pub struct RewardSystem {
    pub positive: Id,
    pub negative: Id,
    pub motors: HashSet<Id>,
    pub rate: f64,
    pub critic_rate: f64,
    pub decay: f64,
    pub critic_decay: f64,
    pub pairing_decay: f64,
    pub tag_capture: f64,
    pub reconsolidate: bool,
    pub regime_belief: Vec<f64>,
    pub branch_usage: Vec<f64>,
    /// Set by the first actual regime shift. Until then every contact stays on the exact
    /// scalar stable trace, so a multi-branch brain on branch 0 matches a single-branch one.
    pub branches_engaged: bool,
    /// The brain's latest decision: chosen motor, its readout sources and the menu it chose from.
    /// Recorded only for multi-branch brains, in learning and frozen recall alike.
    pub decision: Option<(Id, Vec<Id>, Vec<Id>)>,
    /// Successes that returned belief to a better-fitting experienced compartment.
    pub regime_recoveries: u64,
    pub dendritic_competence_threshold: f64,
    pub dendritic_require_volatility: bool,
    pub synaptic_inertia: f64,
    pub competence_gated_inertia: bool,
    pub synaptic_asymmetry: bool,
    pub synaptic_soft_bounds: bool,
    pub synaptic_error_release: bool,
    pub uncertainty_pause: bool,
    pub event_uncertainty: bool,
    pub context_gated_plasticity: bool,
    pub context_protected_contradiction: bool,
    pub global_competence: f64,
    pub stable_writes_paused: bool,
    pub paused_outcomes: u64,
    sensory_pattern: SensoryPattern,
    pub context_releases: u64,
    pub context_release_blocks: u64,
    pub alarm_gain: f64,
    pub alarm: f64,
    pub fast_gain: f64,
    pub fast_decay: f64,
    pub failure_fast_decay: Option<f64>,
    pub fast_volatility: bool,
    pub attention: bool,
    pub outcome_stats: HashMap<Edge, (f64, f64)>,
    pub fast_consolidation: f64,
    pub consolidating_sources: HashSet<Id>,
    pub td: bool,
    pub td_discount: f64,
    pub td_value: Option<f64>,
    pub td_pred: [f64; 2],
    pub td_traces: OrdMap<Id, f64>,
    pub last_td_error: f64,
    pub td_updates: i64,
    /// Outcomes observed within an open decision chain, credited at the next comparison.
    pub td_pending: f64,
    /// Whether the last bootstrap compared two decision states.
    pub last_compared: bool,
    /// Whether the last outcome was held for the next comparison instead of closing the chain.
    pub last_deferred: bool,
    pub frustration_gain: f64,
    pub frustration_decay: f64,
    pub frustration_suppression: bool,
    pub action_expectation: HashMap<Edge, f64>,
    pub frustration: HashMap<Edge, (f64, i64)>,
    pub last_shortfall: f64,
    pub fast_links: OrdMap<Edge, i64>,
    pub braked_links: OrdMap<Edge, i64>,
    pub surprise_fast: f64,
    pub surprise_slow: f64,
    pub prediction_decay: f64,
    pub sources: HashSet<Id>,
    pub pre: OrdMap<Id, i64>,
    pub eligibility: OrdMap<Edge, (f64, i64)>,
    pub prediction: [f64; 2],
    pub tick: i64,
    pub learning: bool,
    pub teacher: BTreeMap<i64, Vec<(Id, f64)>>,
    pub teacher_delivered: HashSet<i64>,
    pub last_prediction_error: f64,
    pub feedback_count: i64,
    pub reward_updates: i64,
    pub critic_updates: i64,
}

impl RewardSystem {
    pub fn new(options: RewardOptions) -> Self {
        let mut system = RewardSystem {
            positive: usize::MAX,
            negative: usize::MAX,
            motors: HashSet::new(),
            rate: 0.1,
            critic_rate: 0.16,
            decay: options.decay,
            critic_decay: options.critic_decay,
            pairing_decay: options.pairing_decay.unwrap_or(options.decay),
            tag_capture: options.tag_capture,
            reconsolidate: options.reconsolidate,
            regime_belief: vec![0.0; options.dendritic_branches.max(1)],
            branch_usage: vec![0.0; options.dendritic_branches.max(1)],
            branches_engaged: false,
            decision: None,
            regime_recoveries: 0,
            dendritic_competence_threshold: options.dendritic_competence_threshold,
            dendritic_require_volatility: options.dendritic_require_volatility,
            synaptic_inertia: options.synaptic_inertia,
            competence_gated_inertia: options.competence_gated_inertia,
            synaptic_asymmetry: options.synaptic_asymmetry,
            synaptic_soft_bounds: options.synaptic_soft_bounds,
            synaptic_error_release: options.synaptic_error_release,
            uncertainty_pause: options.uncertainty_pause,
            event_uncertainty: options.event_uncertainty,
            context_gated_plasticity: options.context_gated_plasticity,
            context_protected_contradiction: options.context_protected_contradiction,
            global_competence: 0.0,
            stable_writes_paused: false,
            paused_outcomes: 0,
            sensory_pattern: SensoryPattern::default(),
            context_releases: 0,
            context_release_blocks: 0,
            alarm_gain: options.alarm_gain,
            alarm: 0.0,
            fast_gain: options.fast_gain,
            fast_decay: 0.99,
            failure_fast_decay: None,
            fast_volatility: options.fast_volatility,
            attention: options.attention,
            outcome_stats: HashMap::new(),
            fast_consolidation: options.fast_consolidation,
            consolidating_sources: HashSet::new(),
            td: options.td,
            td_discount: options.td_discount,
            td_value: None,
            td_pred: [0.0, 0.0],
            td_traces: OrdMap::new(),
            last_td_error: 0.0,
            td_updates: 0,
            td_pending: 0.0,
            last_compared: false,
            last_deferred: false,
            frustration_gain: options.frustration_gain,
            frustration_decay: options.frustration_decay,
            frustration_suppression: options.frustration_suppression,
            action_expectation: HashMap::new(),
            frustration: HashMap::new(),
            last_shortfall: 0.0,
            fast_links: OrdMap::new(),
            braked_links: OrdMap::new(),
            surprise_fast: 0.0,
            surprise_slow: 0.0,
            prediction_decay: 0.8,
            sources: HashSet::new(),
            pre: OrdMap::new(),
            eligibility: OrdMap::new(),
            prediction: [0.0, 0.0],
            tick: 0,
            learning: false,
            teacher: BTreeMap::new(),
            teacher_delivered: HashSet::new(),
            last_prediction_error: 0.0,
            feedback_count: 0,
            reward_updates: 0,
            critic_updates: 0,
        };
        if !system.regime_belief.is_empty() {
            system.regime_belief[0] = 1.0;
            system.branch_usage[0] = 1.0;
        }
        system
    }

    /// Add the two innate outcome cells to the lattice.
    pub fn attach(&mut self, lattice: &mut Lattice) -> Result<()> {
        let mut ids = Vec::new();
        for column in 0..2 {
            let mut cell = Node::new((-3, column), Kind::Plain, vec![]);
            cell.threshold = 0.1;
            cell.refractory_ticks = 0;
            cell.fixed_infrastructure = true;
            cell.membrane_retention = 0.0;
            ids.push(lattice.add_node(cell)?);
        }
        self.positive = ids[0];
        self.negative = ids[1];
        Ok(())
    }

    fn cells(&self) -> [Id; 2] {
        [self.positive, self.negative]
    }

    fn is_cell(&self, id: Id) -> bool {
        id == self.positive || id == self.negative
    }

    pub fn volatility(&self) -> f64 {
        pmax(0.0, self.surprise_fast - self.surprise_slow)
    }

    pub fn has_multiple_branches(&self) -> bool {
        self.regime_belief.len() > 1
    }

    fn dominant_branch(&self) -> usize {
        self.regime_belief.iter().enumerate().max_by(|(ia, a), (ib, b)|
            a.total_cmp(b).then_with(|| ib.cmp(ia))).map(|(index, _)| index).unwrap_or(0)
    }

    /// Let the current attractor slowly recover between discrete prediction surprises.
    fn persist_regime_belief(&mut self, elapsed: i64, learning: bool) {
        if !self.has_multiple_branches() || elapsed <= 0 { return; }
        let active = self.dominant_branch();
        let retention = ppow(0.995, elapsed as f64);
        for belief in &mut self.regime_belief { *belief *= retention; }
        self.regime_belief[active] += 1.0 - psum(self.regime_belief.iter().copied());
        if learning {
            self.branch_usage[active] += elapsed as f64 * self.regime_belief[active];
        }
    }

    /// Consolidated strength of `link` in compartment `branch`; contacts not yet split hold
    /// their whole history in Branch 0.
    fn branch_stable(link: &Synapse, branch: usize, count: usize) -> f64 {
        if link.stable_branches.len() == count { link.stable_branches[branch] }
        else if branch == 0 { link.stable } else { 0.0 }
    }

    /// How well each compartment's own synaptic content agrees with the outcome of the
    /// latest decision. A compartment's preference for the chosen motor is its mean
    /// consolidated strength from the decision sources onto that motor, centred on their
    /// mean onto the menu's other motors; compatibility is that preference signed by the
    /// outcome's valence. Unrecruited compartments are neutral.
    pub fn branch_compatibility(&self, lattice: &Lattice, valence: f64) -> Vec<f64> {
        let count = self.regime_belief.len();
        let mut fit = vec![0.0; count];
        let Some((motor, sources, menu)) = &self.decision else { return fit };
        let mut chosen = vec![0.0; count];
        let mut others = vec![0.0; count];
        let (mut chosen_n, mut others_n) = (0usize, 0usize);
        for &source in sources {
            if !lattice.alive(source) { continue; }
            for &target in menu {
                let Some(index) = self.eligible(lattice, source, target) else { continue };
                let link = &lattice.nodes[source].links[index];
                // Inhibitory contacts argue against their motor.
                let sign = if link.kind == SynKind::Inhibitory { -1.0 } else { 1.0 };
                let (sums, n) = if target == *motor { (&mut chosen, &mut chosen_n) } else { (&mut others, &mut others_n) };
                *n += 1;
                for (branch, sum) in sums.iter_mut().enumerate() {
                    *sum += sign * Self::branch_stable(link, branch, count);
                }
            }
        }
        if chosen_n == 0 { return fit; }
        for branch in 0..count {
            if self.branch_usage[branch] == 0.0 { continue; }
            let alternative = if others_n == 0 { 0.0 } else { others[branch] / others_n as f64 };
            fit[branch] = valence * (chosen[branch] / chosen_n as f64 - alternative);
        }
        fit
    }

    /// Move probability off the dominant compartment after a contradicted decision. An
    /// experienced compartment whose content already opposes the failed action is
    /// re-entered; otherwise learning recruits an unused compartment, and frozen recall
    /// (restricted to experienced compartments) takes the best fit, then the most used.
    pub fn shift_regime_on_surprise(&mut self, lattice: &Lattice, magnitude: f64, learning: bool) {
        if !self.has_multiple_branches() || !magnitude.is_finite() || magnitude <= 0.0 { return; }
        let active = self.dominant_branch();
        let dominant = self.regime_belief[active];
        if dominant <= 0.5 { return; }
        let fit = self.branch_compatibility(lattice, -1.0);
        let candidates: Vec<usize> = (0..self.regime_belief.len())
            .filter(|&index| index != active && (learning || self.branch_usage[index] > 0.0)).collect();
        let by_belief = |a: usize, b: usize| self.regime_belief[a].total_cmp(&self.regime_belief[b]).then_with(|| a.cmp(&b));
        let matching = candidates.iter().copied()
            .filter(|&index| self.branch_usage[index] > 0.0 && fit[index] > BRANCH_FIT_MARGIN)
            .max_by(|&a, &b| fit[a].total_cmp(&fit[b]).then_with(|| by_belief(b, a)));
        let unused = || candidates.iter().copied().filter(|&index| self.branch_usage[index] == 0.0).min();
        let alternative = matching.or_else(|| if learning { unused() } else { None }).or_else(|| {
            candidates.iter().copied().min_by(|&a, &b| fit[b].total_cmp(&fit[a]).then_with(|| if learning {
                self.branch_usage[a].total_cmp(&self.branch_usage[b])
            } else {
                self.branch_usage[b].total_cmp(&self.branch_usage[a])
            }).then_with(|| by_belief(a, b)))
        });
        let Some(alternative) = alternative else { return };
        self.move_belief(active, alternative, magnitude, learning);
    }

    fn move_belief(&mut self, from: usize, to: usize, magnitude: f64, learning: bool) {
        let moved = pmin(self.regime_belief[from], 0.45 * magnitude);
        if moved <= 0.0 { return; }
        self.regime_belief[from] -= moved;
        self.regime_belief[to] += moved;
        if learning && self.branch_usage[to] == 0.0 {
            // Recruitment records experience without granting a usage count during recall.
            self.branch_usage[to] = moved;
        }
    }

    /// Recover only when the dominant compartment did not prefer the successful action;
    /// stronger weights on a shared move are not evidence for a different regime.
    fn recover_regime_on_success(&mut self, lattice: &mut Lattice, magnitude: f64) {
        if !self.branches_engaged || !magnitude.is_finite() || magnitude <= 0.0 { return; }
        let fit = self.branch_compatibility(lattice, 1.0);
        let active = self.dominant_branch();
        if fit[active] > 0.0 { return; }
        let best = (0..fit.len()).filter(|&index| index != active && self.branch_usage[index] > 0.0)
            .max_by(|&a, &b| fit[a].total_cmp(&fit[b]).then_with(|| b.cmp(&a)));
        let Some(best) = best else { return };
        if fit[best] < BRANCH_FIT_MARGIN { return; }
        let before = self.regime_belief.clone();
        self.move_belief(active, best, pmin(1.0, magnitude), true);
        if self.regime_belief != before {
            self.regime_recoveries += 1;
            self.sync_branch_readouts(lattice);
        }
    }

    pub fn observe_regime_stall(&mut self, lattice: &mut Lattice, learning: bool) {
        self.shift_regime_if_allowed(lattice, 0.5, learning);
    }

    /// Strongest belief-weighted consolidated strength among motor contacts still tagged
    /// by the current decision.
    fn max_active_stable(&self, lattice: &Lattice) -> f64 {
        let mut strongest: f64 = 0.0;
        for ((source, target), (value, tagged)) in self.eligibility.iter() {
            if !self.motors.contains(&target) || value * ppow(self.decay, (self.tick - tagged) as f64) < 1e-6 {
                continue;
            }
            if let Some(index) = self.eligible(lattice, source, target) {
                strongest = pmax(strongest, lattice.nodes[source].links[index].stable_for_belief(&self.regime_belief));
            }
        }
        strongest
    }

    /// Outcome surprise has risen above its slow baseline for a sustained run, not a single error.
    fn regime_volatile(&self) -> bool {
        self.stable_writes_paused || self.volatility() > REGIME_VOLATILITY
    }

    /// During learning, a new regime is recruited only once the brain is broadly competent
    /// and the contradicted decision itself rests on a consolidated contact. Optionally the
    /// outcome stream must also be volatile. Frozen recall is never gated.
    fn regime_switch_allowed(&self, lattice: &Lattice, learning: bool) -> bool {
        if !learning { return true; }
        let competent = self.dendritic_competence_threshold == 0.0
            || (self.global_competence >= self.dendritic_competence_threshold
                && (self.regime_belief[0] < 0.5 || self.max_active_stable(lattice) >= ACTIVE_CONTACT_MASTERY));
        competent && (!self.dendritic_require_volatility || self.regime_volatile())
    }

    fn shift_regime_if_allowed(&mut self, lattice: &mut Lattice, magnitude: f64, learning: bool) {
        if !self.has_multiple_branches() || !self.regime_switch_allowed(lattice, learning) { return; }
        let before = self.regime_belief.clone();
        self.shift_regime_on_surprise(lattice, magnitude, learning);
        if self.regime_belief != before {
            self.engage_branches(lattice);
            self.sync_branch_readouts(lattice);
        }
    }

    /// Whether `link` is updated through per-branch compartments.
    pub fn uses_branches(&self, link: &Synapse) -> bool {
        self.has_multiple_branches()
            && (self.branches_engaged || link.stable_branches.len() == self.regime_belief.len())
    }

    /// On the first regime shift, split every plastic reward contact into `[stable, 0, ...]`.
    pub fn engage_branches(&mut self, lattice: &mut Lattice) {
        if !self.has_multiple_branches() || self.branches_engaged { return; }
        self.branches_engaged = true;
        let count = self.regime_belief.len();
        for source in 0..lattice.nodes.len() {
            let targets: Vec<Id> = lattice.nodes[source].links.iter().map(|link| link.target).collect();
            for target in targets {
                if let Some(index) = self.eligible(lattice, source, target) {
                    lattice.nodes[source].links[index].initialize_stable_branches(count);
                }
            }
        }
    }

    /// Re-express the scalar stable/weight of tagged contacts under the current belief.
    pub fn sync_branch_readouts(&self, lattice: &mut Lattice) {
        if !self.has_multiple_branches() { return; }
        for ((source, target), _) in self.eligibility.iter() {
            if !lattice.alive(source) { continue; }
            if let Some(link) = lattice.nodes[source].link_mut(target) {
                if link.stable_branches.len() == self.regime_belief.len() {
                    link.stable = link.stable_for_belief(&self.regime_belief);
                    link.refresh_weight();
                }
            }
        }
    }

    pub fn reset_regime_belief(&mut self) {
        if self.has_multiple_branches() {
            self.regime_belief.fill(0.0);
            self.regime_belief[0] = 1.0;
        }
    }

    pub fn predicted_reward(&self) -> f64 {
        self.prediction[0] - self.prediction[1]
    }

    pub fn tracks_consolidation_context(&self) -> bool {
        self.synaptic_soft_bounds && self.synaptic_error_release
    }

    pub fn observe_sensory_pattern(&mut self, mut pattern: Vec<crate::node::Pos>) {
        pattern.sort_unstable();
        pattern.dedup();
        self.sensory_pattern = pattern.into();
    }

    pub fn reset_activity(&mut self, lattice: &mut Lattice) {
        self.sensory_pattern = SensoryPattern::default();
        self.pre.clear();
        self.eligibility.clear();
        self.prediction = [0.0, 0.0];
        self.teacher.clear();
        self.teacher_delivered.clear();
        self.alarm = 0.0;
        self.surprise_fast = 0.0;
        self.surprise_slow = 0.0;
        self.stable_writes_paused = false;
        self.close_chain();
        self.frustration.clear();
        self.last_shortfall = 0.0;
        for ((source, target), _) in self.fast_links.items() {
            if !lattice.alive(source) {
                continue;
            }
            if let Some(link) = lattice.nodes[source].link_mut(target) {
                if link.kind != SynKind::Plain {
                    link.fast = 0.0;
                    link.refresh_weight();
                }
            }
        }
        self.fast_links.clear();
        self.clear_failure_brakes(lattice);
    }

    /// End the current decision chain without crediting it.
    pub fn close_chain(&mut self) {
        self.td_value = None;
        self.td_pred = [0.0, 0.0];
        self.td_traces.clear();
        self.td_pending = 0.0;
    }

    /// Discard credit for an interrupted experience: actor tags and the open decision chain.
    pub fn cancel_credit(&mut self) {
        self.eligibility.clear();
        self.close_chain();
    }

    pub fn register_source(&mut self, lattice: &mut Lattice, source: Id) -> Result<()> {
        let node = &lattice.nodes[source];
        if !node.kind.is_credit() || node.inhibitory || node.fixed_infrastructure {
            return err("reward sources must be excitatory plastic credit relays");
        }
        if self.sources.contains(&source) {
            return Ok(());
        }
        for cell in self.cells() {
            if node.link_index(cell).is_some() || node.neighbours.contains(&cell) {
                return err("reward contacts already exist");
            }
        }
        for cell in self.cells() {
            let node = &mut lattice.nodes[source];
            node.neighbours.push(cell);
            node.forge_link(cell, 0.0, true)?;
        }
        self.sources.insert(source);
        Ok(())
    }

    pub fn discard_removed_contacts(&mut self, lattice: &mut Lattice, edges: &[Edge]) -> Result<()> {
        for &(source, target) in edges {
            if lattice.alive(source) && lattice.nodes[source].link_index(target).is_some() {
                return err("contacts must be removed from the lattice first");
            }
        }
        for &(source, target) in edges {
            self.eligibility.remove(&(source, target));
            self.braked_links.remove(&(source, target));
            lattice.reward_dirty.remove(&(source, target));
            if lattice.alive(source) {
                lattice.nodes[source].association_dirty.retain(|&t| t != target);
            }
        }
        Ok(())
    }

    pub fn pending_currents(&mut self, tick: i64) -> Result<Vec<(Id, f64)>> {
        if tick < 0 || tick <= self.tick {
            return err("pending currents require a future neural tick");
        }
        let old: Vec<i64> = self.teacher.range(..tick).map(|(&t, _)| t).collect();
        for t in old {
            self.teacher.remove(&t);
        }
        let currents = self.teacher.remove(&tick).unwrap_or_default();
        if !currents.is_empty() {
            self.teacher_delivered.insert(tick);
        }
        Ok(currents)
    }

    fn eligible(&self, lattice: &Lattice, source: Id, target: Id) -> Option<usize> {
        if !lattice.alive(source) {
            return None;
        }
        let node = &lattice.nodes[source];
        if node.kind.is_interneuron() {
            let index = node.link_index(target)?;
            let link = &node.links[index];
            if !self.motors.contains(&target)
                || link.kind != SynKind::Inhibitory
                || !link.plastic
                || ![link.labile, link.stable].iter().all(|v| v.is_finite() && *v >= 0.0)
            {
                return None;
            }
            return Some(index);
        }
        if !node.kind.is_credit() || node.inhibitory || node.fixed_infrastructure || !lattice.alive(target) {
            return None;
        }
        let target_node = &lattice.nodes[target];
        if target_node.inhibitory {
            return None;
        }
        if !self.motors.contains(&target)
            && !self.is_cell(target)
            && (!target_node.kind.is_credit() || target_node.fixed_infrastructure)
        {
            return None;
        }
        let index = node.link_index(target)?;
        let link = &node.links[index];
        if !link.is_replay()
            || !link.plastic
            || ![link.weight, link.labile, link.stable].iter().all(|v| v.is_finite() && *v >= 0.0)
        {
            return None;
        }
        Some(index)
    }

    pub fn observe_tick(&mut self, lattice: &mut Lattice, previous: &[Id], tick: i64, learning: bool) -> Result<()> {
        if tick < 0 || tick <= self.tick {
            return err("observed ticks must strictly increase");
        }
        let elapsed = (tick - self.tick) as f64;
        let teacher = self.teacher_delivered.contains(&tick);
        self.teacher_delivered.retain(|&t| t > tick);
        for (index, cell) in self.cells().into_iter().enumerate() {
            self.prediction[index] *= ppow(self.prediction_decay, elapsed);
            if lattice.spiked[cell] && !teacher {
                self.prediction[index] = 1.0;
            }
        }
        self.tick = tick;
        self.learning = learning;
        self.persist_regime_belief(elapsed as i64, learning);
        if !self.braked_links.is_empty() {
            self.decay_failure_brakes(lattice, tick);
        }
        if !learning {
            return Ok(());
        }
        if !self.fast_links.is_empty() {
            self.decay_fast(lattice, tick);
        }
        for &source in previous {
            if self.sources.contains(&source) {
                self.pre.insert(source, tick - 1);
            }
        }
        if !lattice.spikes.is_empty() {
            for (source, pre_tick) in self.pre.items() {
                let gap = (tick - pre_tick - 1).max(0) as f64;
                let strength = ppow(self.pairing_decay, gap);
                if strength < 1e-6 {
                    if ppow(self.critic_decay, gap) < 1e-6 {
                        self.pre.remove(&source);
                    }
                    continue;
                }
                if !lattice.alive(source) {
                    continue;
                }
                let targets: Vec<Id> = lattice.nodes[source].links.iter().map(|l| l.target).filter(|&t| lattice.spiked[t]).collect();
                for target in targets {
                    if teacher && self.is_cell(target) {
                        continue;
                    }
                    if self.eligible(lattice, source, target).is_none() {
                        continue;
                    }
                    let edge = (source, target);
                    let (old, old_tick) = self.eligibility.get(&edge).unwrap_or((0.0, tick));
                    let value = pmin(1.0, old * ppow(self.decay, (tick - old_tick) as f64) + strength);
                    self.eligibility.insert(edge, (value, tick));
                }
            }
        }
        for &source in &lattice.spikes {
            if self.sources.contains(&source) {
                self.pre.insert(source, tick);
            }
        }
        Ok(())
    }

    fn reliability(&self, edge: Edge) -> f64 {
        let (mean, square) = self.outcome_stats.get(&edge).copied().unwrap_or((0.0, 0.0));
        1.0 / (1.0 + 4.0 * pmax(0.0, square - mean * mean))
    }

    fn consolidate_fast(&mut self, lattice: &mut Lattice) {
        for ((source, target), _) in self.fast_links.items() {
            if !self.consolidating_sources.contains(&source) || !lattice.alive(source) {
                continue;
            }
            let Some(link) = lattice.nodes[source].link_mut(target) else { continue };
            if link.kind == SynKind::Plain || link.fast == 0.0 {
                continue;
            }
            let moved = self.fast_consolidation * link.fast;
            link.labile = pmin(LABILE_LIMIT, pmax(0.0, link.labile + moved));
            link.fast -= moved;
            link.refresh_weight();
            lattice.reward_dirty.insert((source, target));
        }
    }

    /// Distribute depression across the plastic contacts active for the last motor.
    pub fn update_failure_brake(&mut self, lattice: &mut Lattice, sources: &[Id],
                                motor: Id, depression: Option<f64>) {
        if !self.motors.contains(&motor) {
            return;
        }
        let contacts: Vec<_> = sources.iter().copied()
            .filter(|&source| lattice.alive(source) &&
                lattice.nodes[source].link(motor).is_some_and(|link| link.plastic && link.is_replay()))
            .collect();
        let share = depression.map(|total| total / contacts.len().max(1) as f64);
        for source in contacts {
            let link = lattice.nodes[source].link_mut(motor).unwrap();
            let edge = (source, motor);
            if let Some(share) = share {
                link.failure_brake = (link.failure_brake + share).min(FAILURE_BRAKE_LIMIT);
                self.braked_links.insert(edge, self.tick);
            } else {
                link.failure_brake = 0.0;
                self.braked_links.remove(&edge);
            }
        }
    }

    pub fn clear_failure_brakes(&mut self, lattice: &mut Lattice) {
        for ((source, motor), _) in self.braked_links.iter() {
            if let Some(link) = lattice.nodes[source].link_mut(motor) {
                link.failure_brake = 0.0;
            }
        }
        self.braked_links.clear();
    }

    fn decay_failure_brakes(&mut self, lattice: &mut Lattice, tick: i64) {
        let decay = self.failure_fast_decay.unwrap_or(self.fast_decay);
        for (edge, last) in self.braked_links.items() {
            let (source, motor) = edge;
            let link = if lattice.alive(source) { lattice.nodes[source].link_mut(motor) } else { None };
            let Some(link) = link else {
                self.braked_links.remove(&edge);
                continue;
            };
            link.failure_brake *= ppow(decay, (tick - last) as f64);
            if link.failure_brake < 1e-4 {
                link.failure_brake = 0.0;
                self.braked_links.remove(&edge);
            } else {
                self.braked_links.insert(edge, tick);
            }
        }
    }

    fn decay_fast(&mut self, lattice: &mut Lattice, tick: i64) {
        for (edge, last) in self.fast_links.items() {
            let (source, target) = edge;
            let link = if lattice.alive(source) { lattice.nodes[source].link_mut(target) } else { None };
            let Some(link) = link.filter(|l| l.kind != SynKind::Plain) else {
                self.fast_links.remove(&edge);
                continue;
            };
            link.fast *= ppow(self.fast_decay, (tick - last) as f64);
            if link.fast.abs() < 1e-4 {
                link.fast = 0.0;
                self.fast_links.remove(&edge);
            } else {
                self.fast_links.insert(edge, tick);
            }
            link.refresh_weight();
        }
    }

    fn soft_update(&mut self, link: &mut Synapse, change: f64, eligibility: f64,
                   prediction_error: f64, capture_reward: f64, fast_gain: Option<f64>) -> bool {
        if change.is_nan() || !eligibility.is_finite() {
            return false;
        }
        let eligibility = eligibility.clamp(0.0, 1.0);
        let branched = self.uses_branches(link);
        if branched { link.initialize_stable_branches(self.regime_belief.len()); }
        let before = (link.labile, link.stable, link.fast, link.weight);
        link.soft_capture.get_or_insert_with(Default::default);
        link.metaplastic = true;
        let stable = link.stable_for_belief(&self.regime_belief);
        let weakening = change < 0.0;
        let mut release = false;
        if weakening && stable > 0.0 && self.synaptic_error_release
            && eligibility > 0.0 && eligibility * prediction_error.abs() > SYNAPTIC_SURPRISE_THRESHOLD {
            release = link.soft_capture.as_ref().and_then(|stored| stored.consolidated.as_ref()).is_some_and(|context|
                sensory_cosine(&self.sensory_pattern, context) > CONSOLIDATION_CONTEXT_SIMILARITY);
            if release {
                self.context_releases += 1;
            } else {
                self.context_release_blocks += 1;
            }
        }
        let factor = if weakening {
            let inertia = if release { self.synaptic_inertia * SYNAPTIC_RELEASE_INERTIA }
                          else { self.synaptic_inertia };
            1.0 / (1.0 + inertia * stable.abs())
        } else {
            (1.0 - link.weight.abs() / LABILE_LIMIT).clamp(0.0, 1.0)
        };
        let delta = change.clamp(-LABILE_LIMIT, LABILE_LIMIT) * factor;
        link.labile = (link.labile + delta).clamp(0.0, LABILE_LIMIT);
        if let Some(gain) = fast_gain {
            link.fast = (link.fast + gain * delta).clamp(-LABILE_LIMIT, LABILE_LIMIT);
        }
        if release && link.labile < stable {
            // Permit an ordinary, attenuated depression step on the stable component.
            if branched {
                for (branch, belief) in link.stable_branches.iter_mut().zip(&self.regime_belief) {
                    if *belief > 0.0 {
                        *branch = (*branch + delta * belief).max(link.labile).clamp(0.0, LABILE_LIMIT);
                    }
                }
                link.stable = link.stable_for_belief(&self.regime_belief);
            } else {
                link.stable = (stable + delta).max(link.labile).clamp(0.0, LABILE_LIMIT);
            }
        }
        if delta > 0.0 && eligibility * capture_reward > SYNAPTIC_CAPTURE_THRESHOLD {
            link.capture_ready = true;
            if self.synaptic_error_release && !self.sensory_pattern.is_empty() {
                let stored = link.soft_capture.as_mut().unwrap();
                if stored.pending.is_none() { stored.pending = Some(self.sensory_pattern.clone()); }
            }
        }
        link.refresh_weight();
        link.capture_ready || before != (link.labile, link.stable, link.fast, link.weight)
    }

    fn change(&mut self, lattice: &mut Lattice, source: Id, target: Id, change: f64,
              eligibility: f64, prediction_error: f64, capture_reward: f64) -> bool {
        let Some(index) = self.eligible(lattice, source, target) else { return false };
        if change == 0.0 {
            return false;
        }
        let volatility = self.volatility();
        let fast_gain = if self.fast_gain != 0.0 && self.motors.contains(&target) {
            Some(self.fast_gain * if self.fast_volatility { pmin(1.0, 3.0 * volatility) } else { 1.0 })
        } else {
            None
        };
        let stable_gain = lattice.temporal_gain(&lattice.nodes[source].links[index]);
        let node = &mut lattice.nodes[source];
        let link = &mut node.links[index];
        let branched = self.uses_branches(link);
        if branched { link.initialize_stable_branches(self.regime_belief.len()); }
        let stable_readout = link.stable_for_belief(&self.regime_belief);
        if branched { link.stable = stable_readout; }
        let mut change = if link.kind == SynKind::Inhibitory { -change } else { change };
        if self.context_gated_plasticity && self.motors.contains(&target) {
            change *= stable_gain;
        }
        if self.synaptic_soft_bounds {
            if !self.soft_update(link, change, eligibility, prediction_error, capture_reward, fast_gain) {
                return false;
            }
            if fast_gain.is_some() && link.fast != 0.0 {
                self.fast_links.insert((source, target), self.tick);
            }
            if node.kind == Kind::Associative && node.association_targets.contains(&target) {
                node.mark_association_dirty(target);
            }
            lattice.reward_dirty.insert((source, target));
            return true;
        }
        let before = (link.labile, link.stable, link.contradictions, link.weight);
        let stable = stable_readout;
        let protect_stable = self.context_protected_contradiction
            && self.motors.contains(&target)
            && stable_gain < CONSOLIDATION_CONTEXT_SIMILARITY;
        let surprising = self.synaptic_error_release
            && eligibility * prediction_error.abs() >= SYNAPTIC_SURPRISE_THRESHOLD;
        if self.synaptic_asymmetry {
            link.metaplastic = true;
            if capture_reward > 0.0
                && eligibility * capture_reward >= SYNAPTIC_CAPTURE_THRESHOLD {
                link.capture_ready = true;
            }
            if change < 0.0 && stable > 0.0 {
                let release_scale = if surprising { SYNAPTIC_RELEASE_INERTIA } else { 1.0 };
                change /= 1.0 + self.synaptic_inertia * stable * release_scale;
            } else if change > 0.0 && stable > 0.0 {
                change *= SYNAPTIC_LTP_GAIN;
            }
        } else {
            let competence = self.global_competence.clamp(0.0, 1.0);
            let evidence = if self.competence_gated_inertia { competence } else { 1.0 };
            change /= 1.0 + self.synaptic_inertia * stable * evidence;
        }
        link.labile = pmin(LABILE_LIMIT, pmax(0.0, link.labile + change));
        if let Some(gain) = fast_gain {
            link.fast = pmax(-LABILE_LIMIT, pmin(LABILE_LIMIT, link.fast + gain * change));
            self.fast_links.insert((source, target), self.tick);
        }
        if self.synaptic_asymmetry && change < 0.0 && link.stable > link.labile {
            if surprising {
                // A repeatedly surprising, actively tagged contact can reconsolidate.
                if !protect_stable {
                    if branched {
                        link.contradict_branches(0.15, &self.regime_belief);
                        link.stable = link.stable_for_belief(&self.regime_belief);
                    } else {
                        link.contradict(0.15);
                    }
                }
            }
        } else if self.stable_writes_paused && change < 0.0 {
            // Keep transient learning active without modifying established strength.
        } else if protect_stable && change < 0.0 && link.stable > link.labile {
            // Mismatched context may update the labile trace but cannot erode stable motor strength.
        } else if !self.synaptic_asymmetry && change < 0.0 && link.stable > link.labile && self.reconsolidate {
            // A reactivated, contradicted memory becomes labile.
            if branched {
                for (branch, belief) in link.stable_branches.iter_mut().zip(&self.regime_belief) {
                    if *branch > link.labile {
                        *branch = pmax(link.labile, *branch + change * stable_gain * belief);
                    }
                }
                link.stable = link.stable_for_belief(&self.regime_belief);
            } else {
                link.stable = pmax(link.labile, link.stable + change * stable_gain);
            }
        } else if !self.synaptic_asymmetry && change < 0.0 && link.stable > link.labile {
            if branched {
                link.contradict_branches(pmin(0.04, change.abs() * stable_gain), &self.regime_belief);
                link.stable = link.stable_for_belief(&self.regime_belief);
            } else {
                link.contradict(pmin(0.04, change.abs() * stable_gain));
            }
        } else if change > 0.0 {
            link.contradictions = (link.contradictions - 1).max(0);
        }
        link.refresh_weight();
        if before == (link.labile, link.stable, link.contradictions, link.weight) {
            return false;
        }
        if node.kind == Kind::Associative && node.association_targets.contains(&target) {
            node.mark_association_dirty(target);
        }
        lattice.reward_dirty.insert((source, target));
        true
    }

    fn critic_traces(&mut self, lattice: &Lattice, tick: i64) -> OrdMap<Id, f64> {
        let mut traces = OrdMap::new();
        for (source, pre_tick) in self.pre.items() {
            let elapsed = (tick - pre_tick) as f64;
            let value = ppow(self.critic_decay, elapsed);
            if !lattice.alive(source) || (value < 1e-6 && ppow(self.pairing_decay, elapsed) < 1e-6) {
                self.pre.remove(&source);
            } else if value >= 1e-6 {
                traces.insert(source, value);
            }
        }
        traces
    }

    fn critic_error(&mut self, lattice: &mut Lattice, traces: &OrdMap<Id, f64>, target: f64, predicted: [f64; 2]) -> i64 {
        let total = pmax(1.0, psum(traces.iter().map(|(_, v)| v)));
        let mut updates = 0;
        for (source, trace) in traces.items() {
            for (index, cell) in self.cells().into_iter().enumerate() {
                let desired = pmax(0.0, if index == 0 { target } else { -target });
                let error = desired - predicted[index];
                updates += self.change(lattice, source, cell, self.critic_rate * error * trace / total,
                                       trace, error, desired) as i64;
            }
        }
        updates
    }

    fn actor_error(&mut self, lattice: &mut Lattice, error: f64, tick: i64, actor_gain: f64, outcome: Option<f64>) -> Result<i64> {
        let reward = outcome.unwrap_or(0.0);
        let mut active: Vec<(Edge, f64)> = Vec::new();
        for (edge, (value, tagged)) in self.eligibility.items() {
            let value = value * ppow(self.decay, (tick - tagged) as f64);
            if value < 1e-6 || self.eligible(lattice, edge.0, edge.1).is_none() {
                self.eligibility.remove(&edge);
                let (source, target) = edge;
                if !lattice.alive(source) || lattice.nodes[source].link_index(target).is_none() {
                    self.discard_removed_contacts(lattice, &[edge])?;
                }
                continue;
            }
            active.push((edge, value));
        }
        let weighted: Vec<(Edge, f64)> = active
            .iter()
            .map(|&(edge, value)| {
                let factor = if self.attention && self.motors.contains(&edge.1) { self.reliability(edge) } else { 1.0 };
                (edge, value * factor)
            })
            .collect();
        let mut totals: HashMap<Id, f64> = HashMap::new();
        for &((_, target), value) in &weighted {
            *totals.entry(target).or_insert(0.0) += value;
        }
        let mut updates = 0;
        for &((source, target), value) in &weighted {
            let polarity = if target == self.negative { -1.0 } else { 1.0 };
            let gain = if self.is_cell(target) { 1.0 } else { actor_gain };
            let change = gain * self.rate * error * polarity * value / pmax(1.0, totals[&target]);
            updates += self.change(lattice, source, target, change, value, error, reward) as i64;
        }
        if outcome.is_some() {
            for &(edge, _) in &active {
                if self.motors.contains(&edge.1) {
                    let (mean, square) = self.outcome_stats.get(&edge).copied().unwrap_or((0.0, 0.0));
                    self.outcome_stats.insert(edge, (mean + 0.05 * (reward - mean), square + 0.05 * (reward * reward - square)));
                }
            }
        }
        if self.fast_consolidation != 0.0 && !self.consolidating_sources.is_empty() {
            self.consolidate_fast(lattice);
        }
        let remaining = 1.0 - self.tag_capture * pmin(1.0, reward.abs());
        if remaining < 1.0 {
            // Synaptic tag capture: converting a tag into plasticity uses it up.
            for &(edge, value) in &active {
                if remaining * value < 1e-6 {
                    self.eligibility.remove(&edge);
                } else {
                    self.eligibility.insert(edge, (remaining * value, tick));
                }
            }
        }
        Ok(updates)
    }

    pub fn value_of(&self, lattice: &Lattice, sources: &[Id]) -> (f64, f64) {
        let mut drive = [0.0, 0.0];
        for &source in sources {
            if !lattice.alive(source) || !self.sources.contains(&source) {
                continue;
            }
            for (index, cell) in self.cells().into_iter().enumerate() {
                if let Some(link) = lattice.nodes[source].link(cell) {
                    let weight = if self.has_multiple_branches() {
                        link.weight_for_belief(&self.regime_belief)
                    } else { link.weight };
                    drive[index] += pmax(0.0, weight);
                }
            }
        }
        (pmin(1.0, drive[0]), pmin(1.0, drive[1]))
    }

    pub fn suppression(&self, edge: Edge, tick: i64) -> f64 {
        match self.frustration.get(&edge) {
            None => 0.0,
            Some(&(value, written)) => pmin(0.9, value * ppow(self.frustration_decay, (tick - written).max(0) as f64)),
        }
    }

    fn frustrate(&mut self, edges: &[Edge], error: f64, tick: i64) -> f64 {
        let mut shortfall: f64 = 0.0;
        for &edge in edges {
            let expected = self.action_expectation.get(&edge).copied().unwrap_or(0.0);
            let missing = pmax(0.0, expected - error);
            shortfall = pmax(shortfall, missing);
            if self.frustration_suppression {
                let mut current = self.suppression(edge, tick);
                if error >= expected {
                    current *= 0.5;
                }
                current += self.frustration_gain * missing;
                if current > 1e-4 {
                    self.frustration.insert(edge, (current, tick));
                } else {
                    self.frustration.remove(&edge);
                }
            }
            self.action_expectation.insert(edge, expected + 0.1 * (error - expected));
        }
        self.last_shortfall = shortfall;
        shortfall
    }

    /// Advance the transient value comparison without synaptic reward updates.
    pub fn observe_td_readonly(&mut self, lattice: &Lattice, sources: &[Id]) -> Option<f64> {
        let (positive, negative) = self.value_of(lattice, sources);
        let value = positive - negative;
        let error = self.td_value.replace(value).map(|previous| self.td_discount * value - previous);
        self.last_compared = error.is_some();
        if let Some(error) = error {
            self.last_td_error = error;
        }
        error
    }

    /// `actor_intrinsic` enters the TD error that teaches the actor but never the critic's target.
    pub fn bootstrap(&mut self, lattice: &mut Lattice, tick: i64, sources: &[Id], intrinsic: f64, intrinsic_value: bool,
                     actor_intrinsic: f64, decision_edges: &[Edge]) -> Result<i64> {
        self.last_compared = false;
        if !self.td || !self.learning {
            return Ok(0);
        }
        if !intrinsic.is_finite() || !actor_intrinsic.is_finite() {
            return err("intrinsic reward must be finite");
        }
        let pred = self.value_of(lattice, sources);
        let value = pred.0 - pred.1;
        let mut updates = 0;
        if let Some(previous) = self.td_value {
            let target = self.td_discount * value;
            let outcome = std::mem::take(&mut self.td_pending);
            self.last_td_error = intrinsic + actor_intrinsic + outcome + target - previous;
            self.last_compared = true;
            if self.last_td_error > 0.25 {
                self.recover_regime_on_success(lattice, self.last_td_error);
            }
            if self.uncertainty_pause && !self.event_uncertainty {
                self.observe_prediction_error(self.last_td_error);
                self.update_pause();
            }
            updates += self.actor_error(lattice, self.last_td_error, tick, 1.0, None)?;
            let traces = self.td_traces.clone();
            let critic_target = target + outcome + if intrinsic_value { intrinsic } else { 0.0 };
            updates += self.critic_error(lattice, &traces, critic_target, self.td_pred);
            self.td_updates += 1;
            if self.frustration_gain != 0.0 && !decision_edges.is_empty() {
                self.frustrate(decision_edges, self.last_td_error, tick);
            }
        }
        self.td_value = Some(value);
        self.td_pred = [pred.0, pred.1];
        self.td_traces = self.critic_traces(lattice, tick);
        self.reward_updates += updates;
        Ok(updates)
    }

    fn observe_prediction_error(&mut self, error: f64) {
        let error = error.abs();
        self.surprise_fast += 0.2 * (error - self.surprise_fast);
        self.surprise_slow += 0.02 * (error - self.surprise_slow);
    }

    fn update_pause(&mut self) {
        if self.uncertainty_pause {
            let threshold = if self.stable_writes_paused { 0.05 } else { 0.15 };
            self.stable_writes_paused = self.volatility() > threshold;
            self.paused_outcomes += u64::from(self.stable_writes_paused);
        }
    }

    /// Learn from an observed outcome.
    ///
    /// With temporal-difference learning, a non-terminal outcome inside an open
    /// decision chain is held and credited at the next comparison
    /// (`outcome + discount * V(next) - V(previous)`); a terminal outcome closes the
    /// chain with `outcome - V(previous)`, including any held outcome.
    pub fn feedback(&mut self, lattice: &mut Lattice, reward: f64, tick: i64, terminal: bool) -> Result<i64> {
        if !reward.is_finite() || !(-1.0..=1.0).contains(&reward) {
            return err("reward must be finite and in [-1, 1]");
        }
        if tick < 0 || tick < self.tick {
            return err("feedback cannot precede the last neural tick");
        }
        let elapsed = tick - self.tick;
        if elapsed != 0 {
            let factor = ppow(self.prediction_decay, elapsed as f64);
            self.prediction = [self.prediction[0] * factor, self.prediction[1] * factor];
            self.tick = tick;
        }
        self.feedback_count += 1;
        self.last_deferred = false;
        let chain_open = self.td && self.td_value.is_some();
        // Outcomes held earlier in the same transition count towards its comparison.
        let total = if chain_open { reward + self.td_pending } else { reward };
        let expected = match self.td_value {
            Some(value) if self.td => value,
            _ => self.predicted_reward(),
        };
        self.last_prediction_error = total - expected;
        if self.last_prediction_error < -0.35 {
            self.shift_regime_if_allowed(lattice, -self.last_prediction_error, self.learning);
        } else if self.learning && (total > 0.1 || self.last_prediction_error > 0.25) {
            self.recover_regime_on_success(lattice, pmax(total, self.last_prediction_error));
        }
        if !self.learning {
            return Ok(0);
        }
        if chain_open && !terminal {
            self.td_pending += reward;
            self.last_deferred = true;
            self.schedule_teacher(reward, tick);
            return Ok(0);
        }
        self.observe_prediction_error(self.last_prediction_error);
        self.global_competence += 0.02 * (reward - self.global_competence);
        if self.uncertainty_pause && self.event_uncertainty {
            self.update_pause();
        }
        let mut actor_gain = 1.0;
        if self.alarm_gain != 0.0 {
            self.alarm += 0.1 * (pmax(0.0, -self.last_prediction_error) - self.alarm);
            if self.last_prediction_error < 0.0 {
                actor_gain += self.alarm_gain * self.alarm;
            }
        }
        let mut updates = self.actor_error(lattice, self.last_prediction_error, tick, actor_gain, Some(total))?;
        let mut traces = self.critic_traces(lattice, tick);
        let mut predicted = self.prediction;
        if chain_open {
            traces = self.td_traces.clone();
            predicted = self.td_pred;
        }
        let critic_updates = self.critic_error(lattice, &traces, total, predicted);
        if self.td {
            self.close_chain();
        }
        self.critic_updates += critic_updates;
        updates += critic_updates;
        self.reward_updates += updates;
        self.schedule_teacher(reward, tick);
        Ok(updates)
    }

    /// The observed outcome reaches the reward cells as a teacher pulse on the next tick.
    fn schedule_teacher(&mut self, reward: f64, tick: i64) {
        if reward != 0.0 {
            let target = if reward > 0.0 { self.positive } else { self.negative };
            let currents = self.teacher.entry(tick + 1).or_default();
            let value = reward.abs() + 0.1;
            match currents.iter_mut().find(|(t, _)| *t == target) {
                Some(entry) => entry.1 = pmax(entry.1, value),
                None => currents.push((target, pmax(0.0, value))),
            }
        }
    }

    pub fn prediction_cells(&self) -> [f64; 2] {
        self.prediction
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::{ContextMode, Currents};

    const SOURCE: Id = 0;
    const PEER: Id = 1;
    const MOTOR: Id = 2;
    const OTHER_MOTOR: Id = 3;

    fn options(branches: usize, require_volatility: bool) -> RewardOptions {
        RewardOptions {
            decay: 0.9,
            critic_decay: 0.9,
            pairing_decay: None,
            tag_capture: 0.0,
            reconsolidate: false,
            dendritic_branches: branches,
            dendritic_competence_threshold: 0.20,
            dendritic_require_volatility: require_volatility,
            synaptic_inertia: 0.0,
            competence_gated_inertia: true,
            synaptic_asymmetry: false,
            synaptic_soft_bounds: false,
            synaptic_error_release: false,
            uncertainty_pause: false,
            event_uncertainty: true,
            context_gated_plasticity: false,
            context_protected_contradiction: false,
            alarm_gain: 0.0,
            fast_gain: 0.0,
            fast_volatility: false,
            attention: false,
            fast_consolidation: 0.0,
            td: false,
            td_discount: 0.9,
            frustration_gain: 0.0,
            frustration_decay: 0.95,
            frustration_suppression: true,
        }
    }

    fn cell(pos: (i32, i32), kind: Kind, neighbours: Vec<Id>, motor: bool) -> Node {
        let mut node = Node::new(pos, kind, neighbours);
        node.refractory_ticks = 0;
        if motor {
            node.threshold = 0.1;
            node.fixed_infrastructure = true;
        }
        node
    }

    fn step(lattice: &mut Lattice, system: &mut RewardSystem, stimulus: &[Id], currents: &[(Id, f64)]) {
        let tick = lattice.context_clock + 1;
        let previous = lattice.spikes.clone();
        let mut merged = Currents::new();
        for &(target, current) in currents {
            merged.add(target, current);
        }
        for (target, current) in system.pending_currents(tick).unwrap() {
            merged.add(target, current);
        }
        lattice.tick(stimulus, false, &[], &merged).unwrap();
        system.observe_tick(lattice, &previous, tick, true).unwrap();
    }

    /// A source→motor contact consolidated to 0.50 on Branch 0, tagged by a fresh pairing,
    /// in a broadly competent brain whose Branch 0 has already been used.
    fn circuit(branches: usize, require_volatility: bool) -> (Lattice, RewardSystem) {
        let mut lattice = Lattice::new(ContextMode::parse("off").unwrap(), false);
        let mut source = cell((-1, 0), Kind::Associative, vec![PEER, MOTOR, OTHER_MOTOR], false);
        source.association_targets = vec![PEER];
        lattice.add_node(source).unwrap();
        lattice.add_node(cell((-1, 1), Kind::Credit, vec![], false)).unwrap();
        lattice.add_node(cell((1, 0), Kind::Plain, vec![], true)).unwrap();
        lattice.add_node(cell((1, 1), Kind::Plain, vec![], true)).unwrap();
        for target in [PEER, MOTOR, OTHER_MOTOR] {
            lattice.nodes[SOURCE].forge_link(target, 0.3, true).unwrap();
        }
        let mut system = RewardSystem::new(options(branches, require_volatility));
        system.attach(&mut lattice).unwrap();
        system.motors.extend([MOTOR, OTHER_MOTOR]);
        system.register_source(&mut lattice, SOURCE).unwrap();
        system.register_source(&mut lattice, PEER).unwrap();
        system.learning = true;
        system.global_competence = 0.80;
        if branches > 1 {
            system.branch_usage[0] = 100.0;
        }
        step(&mut lattice, &mut system, &[SOURCE], &[]);
        step(&mut lattice, &mut system, &[], &[(PEER, 2.0), (OTHER_MOTOR, -2.0)]);
        assert!(system.eligibility.contains(&(SOURCE, MOTOR)));
        let contact = link_mut(&mut lattice);
        contact.stable_branches = vec![0.0; branches];
        contact.stable_branches[0] = 0.50;
        contact.stable = 0.50;
        contact.refresh_weight();
        (lattice, system)
    }

    fn contact(lattice: &Lattice) -> &Synapse {
        lattice.nodes[SOURCE].link(MOTOR).unwrap()
    }

    fn link_mut(lattice: &mut Lattice) -> &mut Synapse {
        lattice.nodes[SOURCE].link_mut(MOTOR).unwrap()
    }

    /// An outcome that falls well short of a confident positive prediction.
    fn surprise(lattice: &mut Lattice, system: &mut RewardSystem) {
        system.prediction = [1.0, 0.0];
        let tick = lattice.context_clock;
        system.feedback(lattice, 0.0, tick, true).unwrap();
        assert!(system.last_prediction_error < -0.35);
    }

    #[test]
    fn isolated_error_in_a_stationary_stream_does_not_recruit_when_volatility_is_required() {
        let (mut control_lattice, mut control) = circuit(2, false);
        surprise(&mut control_lattice, &mut control);
        assert!(control.branch_usage[1] > 0.0, "without the gate an isolated error recruits");

        let (mut lattice, mut system) = circuit(2, true);
        // A long stationary stream leaves fast and slow surprise matched.
        system.surprise_fast = 0.1;
        system.surprise_slow = 0.1;
        assert!(system.volatility() <= REGIME_VOLATILITY && !system.stable_writes_paused);
        surprise(&mut lattice, &mut system);
        assert_eq!(system.regime_belief, vec![1.0, 0.0]);
        assert!(system.branch_usage[0] >= 100.0);
        assert_eq!(system.branch_usage[1], 0.0, "Branch 1 must stay unrecruited");

        // Frozen recall is never gated by volatility.
        let (mut frozen_lattice, mut frozen) = circuit(2, true);
        frozen.branch_usage[1] = 50.0;
        frozen.learning = false;
        frozen.observe_regime_stall(&mut frozen_lattice, false);
        assert!(frozen.regime_belief[1] > 0.0);
    }

    #[test]
    fn sustained_volatility_recruits_a_cold_branch_that_then_stays_put() {
        let (mut lattice, mut system) = circuit(2, true);
        let mut errors = 0;
        while system.branch_usage[1] == 0.0 {
            surprise(&mut lattice, &mut system);
            errors += 1;
            assert!(errors < 10);
        }
        assert!(errors >= 2, "the first error alone must not recruit");
        assert!(system.volatility() > REGIME_VOLATILITY);
        assert_eq!(contact(&lattice).stable_branches[1], 0.0, "the new branch starts cold");
        while system.regime_belief[1] <= 0.5 {
            surprise(&mut lattice, &mut system);
            errors += 1;
            assert!(errors < 10);
        }

        let mut calm = 0;
        while system.volatility() > 0.05 {
            system.prediction = [0.0, 0.0];
            let tick = lattice.context_clock;
            system.feedback(&mut lattice, 0.0, tick, true).unwrap();
            calm += 1;
            assert!(calm < 100);
        }
        let settled = system.regime_belief.clone();
        surprise(&mut lattice, &mut system);
        assert_eq!(system.regime_belief, settled, "an isolated error does not undo the switch");

        let before = contact(&lattice).stable_branches.clone();
        link_mut(&mut lattice).labile = 0.5;
        lattice.reward = Some(system);
        assert!(lattice.consolidate_reward_contact(SOURCE, MOTOR));
        let after = &contact(&lattice).stable_branches;
        assert!(after[1] - before[1] > 4.0 * (after[0] - before[0]), "{before:?} -> {after:?}");
    }

    #[test]
    fn single_branch_ignores_the_volatility_requirement() {
        let run = |require_volatility: bool| {
            let (mut lattice, mut system) = circuit(1, require_volatility);
            for reward in [0.0, 0.0, 1.0, 0.0, -1.0, 0.0] {
                surprise_or_reward(&mut lattice, &mut system, reward);
            }
            system.observe_regime_stall(&mut lattice, true);
            let link = contact(&lattice);
            (
                system.regime_belief.clone(),
                system.branch_usage.clone(),
                system.prediction,
                system.volatility().to_bits(),
                link.stable.to_bits(),
                link.labile.to_bits(),
                link.weight.to_bits(),
                link.stable_branches.clone(),
            )
        };
        assert_eq!(run(false), run(true));
    }

    #[test]
    fn branch_zero_matches_the_scalar_trace_until_the_first_shift_then_splits_cold() {
        let run = |branches: usize| {
            let (mut lattice, mut system) = circuit(branches, true);
            link_mut(&mut lattice).stable_branches.clear();
            system.global_competence = 0.0;
            let mut trace = Vec::new();
            for (step, reward) in [1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 0.0, -1.0, 1.0, 1.0].into_iter().enumerate() {
                surprise_or_reward(&mut lattice, &mut system, reward);
                if step % 3 == 2 {
                    lattice.reward = Some(system);
                    lattice.consolidate_reward_contact(SOURCE, MOTOR);
                    system = lattice.reward.take().unwrap();
                }
                let link = contact(&lattice);
                assert!(link.stable_branches.is_empty(), "no compartments before a regime shift");
                assert!(!system.branches_engaged);
                trace.push((link.stable.to_bits(), link.labile.to_bits(), link.weight.to_bits(),
                            link.contradictions, system.prediction.map(f64::to_bits)));
            }
            (trace, lattice, system)
        };
        let (scalar, _, _) = run(1);
        let (branched, mut lattice, mut system) = run(3);
        assert_eq!(scalar, branched);

        let stable = contact(&lattice).stable;
        assert!(stable > 0.0);
        system.global_competence = 0.80;
        system.surprise_fast = 1.0;
        system.surprise_slow = 0.0;
        surprise(&mut lattice, &mut system);
        assert!(system.regime_belief[0] < 1.0);
        assert!(system.branches_engaged);
        let link = contact(&lattice);
        // Branch 0 inherits the scalar history (then takes its share of the surprising outcome).
        assert!(link.stable_branches[0] > 0.9 * stable && link.stable_branches[0] <= stable);
        assert_eq!(link.stable_branches[1..], [0.0, 0.0], "secondary branches start cold");
        assert_eq!(link.stable, link.stable_for_belief(&system.regime_belief));
    }

    #[test]
    fn learning_shifts_to_the_least_used_branch_instead_of_re_entering_branch_zero() {
        let mut system = RewardSystem::new(options(3, true));
        system.branch_usage = vec![79_600.0, 900.0, 0.0];
        system.regime_belief = vec![0.0, 1.0, 0.0];
        system.shift_regime_on_surprise(&Lattice::new(ContextMode::parse("off").unwrap(), false), 1.0, true);
        assert_eq!(system.regime_belief[0], 0.0, "Branch 0 is established, not an alternative");
        assert!(system.regime_belief[2] > 0.0);
        assert_eq!(system.branch_usage[0], 79_600.0);
        assert!(system.branch_usage[2] > 0.0, "the unused branch is recruited");

        // Once every alternative is used, the least-used one still wins over Branch 0.
        system.branch_usage = vec![79_600.0, 900.0, 3_900.0];
        system.regime_belief = vec![0.0, 1.0, 0.0];
        system.shift_regime_on_surprise(&Lattice::new(ContextMode::parse("off").unwrap(), false), 1.0, true);
        assert_eq!(system.regime_belief[0], 0.0);
        assert!(system.regime_belief[2] > 0.0);
    }

    #[test]
    fn frozen_recall_snaps_back_to_the_most_experienced_branch() {
        let mut system = RewardSystem::new(options(3, true));
        system.branch_usage = vec![79_600.0, 900.0, 0.0];
        system.regime_belief = vec![0.0, 1.0, 0.0];
        system.shift_regime_on_surprise(&Lattice::new(ContextMode::parse("off").unwrap(), false), 1.0, false);
        assert!(system.regime_belief[0] > 0.0, "recall returns to the established regime");
        assert_eq!(system.regime_belief[2], 0.0, "recall never wanders onto an empty branch");
        assert_eq!(system.branch_usage, vec![79_600.0, 900.0, 0.0], "recall records no usage");
    }

    #[test]
    fn scalar_edits_after_engagement_stay_in_the_believed_compartment() {
        let (mut lattice, system) = circuit(3, true);
        let belief = vec![0.0, 1.0, 0.0];
        {
            let link = link_mut(&mut lattice);
            link.stable_branches = vec![0.55, 0.20, 0.0];
            link.stable = link.stable_for_belief(&belief);
            link.contradictions = crate::node::CONTRADICTIONS_REQUIRED - 1;
        }
        lattice.reward = Some(system);
        lattice.reward.as_mut().unwrap().regime_belief = belief.clone();
        lattice.contradict_contact(SOURCE, MOTOR, 0.5);
        let link = contact(&lattice);
        assert_eq!(link.stable_branches[0], 0.55, "Branch 0 is untouched by Blue's contradiction");
        assert!(link.stable_branches[1] < 0.20);
        assert_eq!(link.stable_branches[2], 0.0);
        assert_eq!(link.stable, link.stable_for_belief(&belief));

        let mut link = contact(&lattice).clone();
        link.edit_stable(&belief, |link| link.stable += 0.1);
        assert_eq!(link.stable_branches[0], 0.55);
        assert_eq!(link.stable, link.stable_branches[1]);
        let mut scalar = contact(&lattice).clone();
        scalar.stable_branches.clear();
        let before = scalar.stable;
        scalar.edit_stable(&[], |link| link.stable += 0.1);
        assert_eq!(scalar.stable, before + 0.1, "single-branch contacts edit the scalar directly");
    }

    /// Give both motor contacts of the decision source explicit compartments and record
    /// the decision `cue -> chosen` from the menu `[MOTOR, OTHER_MOTOR]`.
    fn compartments(lattice: &mut Lattice, system: &mut RewardSystem, motor: &[f64], other: &[f64], chosen: Id) {
        for (target, branches) in [(MOTOR, motor), (OTHER_MOTOR, other)] {
            let link = lattice.nodes[SOURCE].link_mut(target).unwrap();
            link.stable_branches = branches.to_vec();
            link.stable = link.stable_for_belief(&system.regime_belief);
            link.refresh_weight();
        }
        system.branches_engaged = true;
        system.decision = Some((chosen, vec![SOURCE], vec![MOTOR, OTHER_MOTOR]));
    }

    #[test]
    fn a_shared_success_does_not_recover_to_a_stronger_matching_compartment() {
        let (mut lattice, mut system) = circuit(2, true);
        system.regime_belief = vec![0.1, 0.9];
        system.branch_usage = vec![100.0, 50.0];
        compartments(&mut lattice, &mut system, &[0.40, 0.15], &[0.0, 0.0], MOTOR);
        assert_eq!(system.branch_compatibility(&lattice, 1.0), vec![0.40, 0.15]);
        let before = system.regime_belief.clone();
        system.prediction = [0.0, 0.0];
        let tick = lattice.context_clock;
        system.feedback(&mut lattice, 1.0, tick, true).unwrap();
        assert_eq!(system.regime_belief, before);
        assert_eq!(system.regime_recoveries, 0);
    }

    #[test]
    fn success_recovers_from_a_neutral_or_opposing_branch_only_to_a_positive_match() {
        for active_preference in [0.0, -0.10] {
            for matching_preference in [0.0, 0.01, BRANCH_FIT_MARGIN, 0.40] {
                let (mut lattice, mut system) = circuit(2, true);
                system.regime_belief = vec![0.4, 0.6];
                system.branch_usage = vec![100.0, 1.0];
                compartments(&mut lattice, &mut system,
                    &[matching_preference, 0.0], &[0.0, -active_preference], MOTOR);
                let before = system.regime_belief.clone();
                system.recover_regime_on_success(&mut lattice, 1.0);
                if matching_preference >= BRANCH_FIT_MARGIN {
                    assert!(system.regime_belief[0] > system.regime_belief[1]);
                    assert_eq!(system.regime_recoveries, 1);
                } else {
                    assert_eq!(system.regime_belief, before);
                    assert_eq!(system.regime_recoveries, 0);
                }
            }
        }
    }

    #[test]
    fn a_rewarded_decision_returns_belief_to_the_compartment_that_predicted_it() {
        let (mut lattice, mut system) = circuit(2, true);
        compartments(&mut lattice, &mut system, &[0.50, 0.0], &[0.05, 0.0], MOTOR);
        // A sustained run of errors on the learned action moves a stationary regime off Branch 0.
        system.surprise_fast = 1.0;
        system.surprise_slow = 0.0;
        let mut errors = 0;
        while system.regime_belief[1] <= 0.5 {
            surprise(&mut lattice, &mut system);
            errors += 1;
            assert!(errors < 10);
        }
        assert!(system.branch_usage[1] > 0.0);
        let fit = system.branch_compatibility(&lattice, 1.0);
        assert!(fit[0] > fit[1] + BRANCH_FIT_MARGIN, "{fit:?}");

        system.prediction = [0.0, 0.0];
        let tick = lattice.context_clock;
        system.feedback(&mut lattice, 1.0, tick, true).unwrap();
        assert!(system.regime_belief[0] > system.regime_belief[1], "{:?}", system.regime_belief);
        assert_eq!(system.regime_recoveries, 1);
        assert_eq!(contact(&lattice).stable, contact(&lattice).stable_for_belief(&system.regime_belief));

        // A success that the current compartment already predicts best leaves belief alone.
        let settled = system.regime_belief.clone();
        system.prediction = [0.0, 0.0];
        system.feedback(&mut lattice, 1.0, tick, true).unwrap();
        assert_eq!(system.regime_recoveries, 1);
        assert!(system.regime_belief[0] >= settled[0]);
    }

    #[test]
    fn a_failed_action_recruits_a_cold_branch_then_re_enters_the_branch_that_opposed_it() {
        let empty = Lattice::new(ContextMode::parse("off").unwrap(), false);
        let (mut lattice, mut system) = circuit(3, true);
        // Regime A: Branch 0 learned cue -> MOTOR; now MOTOR fails.
        compartments(&mut lattice, &mut system, &[0.50, 0.0, 0.0], &[0.05, 0.0, 0.0], MOTOR);
        let fit = system.branch_compatibility(&lattice, -1.0);
        assert!(fit[0] < 0.0);
        assert_eq!(fit[1..], [0.0, 0.0], "unused compartments are neutral");
        system.shift_regime_on_surprise(&lattice, 1.0, true);
        assert!(system.regime_belief[1] > 0.0 && system.regime_belief[2] == 0.0, "{:?}", system.regime_belief);
        assert!(system.branch_usage[1] > 0.0);

        // Regime B: Branch 1 has since learned cue -> OTHER_MOTOR; now OTHER_MOTOR fails.
        system.regime_belief = vec![0.0, 1.0, 0.0];
        system.branch_usage = vec![100.0, 50.0, 0.0];
        compartments(&mut lattice, &mut system, &[0.50, 0.05, 0.0], &[0.05, 0.50, 0.0], OTHER_MOTOR);
        let fit = system.branch_compatibility(&lattice, -1.0);
        assert!(fit[0] > BRANCH_FIT_MARGIN && fit[1] < 0.0, "{fit:?}");
        let mut learning = system.clone();
        learning.shift_regime_on_surprise(&lattice, 1.0, true);
        assert!(learning.regime_belief[0] > 0.0, "learning re-enters the opposing branch");
        assert_eq!(learning.regime_belief[2], 0.0, "no cold branch while an experienced one fits");
        assert_eq!(learning.branch_usage[2], 0.0);
        let mut recall = system.clone();
        recall.shift_regime_on_surprise(&lattice, 1.0, false);
        assert!(recall.regime_belief[0] > 0.0 && recall.regime_belief[2] == 0.0);

        // Without a recorded decision, content is silent and the usage fallback applies.
        let mut silent = system.clone();
        silent.decision = None;
        silent.shift_regime_on_surprise(&empty, 1.0, true);
        assert!(silent.regime_belief[2] > 0.0, "learning recruits the unused branch");
    }

    fn surprise_or_reward(lattice: &mut Lattice, system: &mut RewardSystem, reward: f64) {
        system.prediction = [1.0, 0.0];
        let tick = lattice.context_clock;
        system.feedback(lattice, reward, tick, true).unwrap();
    }
}
