//! Contextual gating of plasticity and transmission: context samples,
//! tagging, contradiction factors and effective synaptic weights.

use super::*;

impl Lattice {
    // ----- context ---------------------------------------------------------

    pub(super) fn context_activity(&self, id: Id) -> f64 {
        let node = &self.nodes[id];
        if node.context_generation != self.context_generation {
            return 0.0;
        }
        node.context_activity * ppow(0.9, (self.context_clock - node.context_tick) as f64)
    }

    pub(super) fn context_sample(&self, source: Id, target: Id) -> f64 {
        (self.context_activity(source) + self.context_activity(target)) / 2.0
    }

    pub(super) fn tagged_context_sample(&self, source: Id, target: Id, state: &SynapticContext) -> f64 {
        let current = self.context_sample(source, target);
        if state.tag_tick < 0 || state.tag_generation != self.tag_generation || state.sample_generation != self.context_generation {
            return current;
        }
        let freshness = ppow(0.82, (self.context_clock - state.tag_tick) as f64);
        current + freshness * (state.sample - current)
    }

    pub(super) fn context_factor_at(&self, source: Id, index: usize, tagged: bool) -> f64 {
        let link = &self.nodes[source].links[index];
        let Some(state) = link.context.as_deref() else { return 1.0 };
        if state.observations == 0 {
            return 1.0;
        }
        let target = link.target;
        let sample = if tagged { self.tagged_context_sample(source, target, state) } else { self.context_sample(source, target) };
        0.25 + 0.75 * pmax(0.0, 1.0 - (sample - state.preference).abs())
    }

    pub(super) fn index_of(&self, source: Id, target: Id) -> usize {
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

    pub(super) fn tag_factor_at(&self, source: Id, index: usize) -> f64 {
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

    /// Regime belief for belief-aware edits of compartmentalised contacts (empty when single-branch).
    pub fn regime_belief(&self) -> Vec<f64> {
        self.reward.as_ref().filter(|reward| reward.has_multiple_branches())
            .map_or_else(Vec::new, |reward| reward.regime_belief.clone())
    }

    /// Contradiction of a consolidated contact, confined to the believed compartments.
    pub fn contradict_contact(&mut self, source: Id, target: Id, rate: f64) {
        let belief = self.regime_belief();
        let link = self.nodes[source].link_mut(target).expect("contradicted contact");
        link.edit_stable(&belief, |link| link.contradict(rate));
    }

    pub fn consolidate_reward_contact(&mut self, source: Id, target: Id) -> bool {
        if self.reward.as_ref().is_some_and(|reward| reward.stable_writes_paused) {
            self.reward_dirty.insert((source, target));
            return false;
        }
        let link = self.nodes[source].link(target).expect("dirty contact");
        let branch_belief = self.reward.as_ref().filter(|reward| reward.uses_branches(link))
            .map(|reward| reward.regime_belief.clone());
        let stable = branch_belief.as_ref().map_or(link.stable, |belief| link.stable_for_belief(belief));
        if !link.metaplastic && link.labile <= stable {
            return false;
        }
        let context = self.temporal_context.as_ref()
            .filter(|context| self.motors.contains(&target) && !context.pattern.is_empty());
        let gain = self.temporal_gain(link);
        let link = self.nodes[source].link_mut(target).unwrap();
        if let Some(context) = context {
            if let Some(belief) = branch_belief.as_ref() {
                link.initialize_stable_branches(belief.len());
                let before = link.stable_for_belief(belief);
                link.consolidate_branches(belief, gain);
                if link.stable > before {
                    link.temporal_anchor.get_or_insert_with(|| context.pattern.clone());
                }
            } else {
                let increase = 0.45 * gain * (link.labile - link.stable).max(0.0);
                if increase > 0.0 {
                    link.temporal_anchor.get_or_insert_with(|| context.pattern.clone());
                    link.stable += increase;
                    link.refresh_weight();
                }
            }
        } else if let Some(belief) = branch_belief.as_ref() {
            link.initialize_stable_branches(belief.len());
            link.resolve_labile_branches(belief);
        } else {
            link.resolve_labile();
        }
        true
    }

    // ----- transmission ----------------------------------------------------

    pub fn effective_weight_at(&self, source: Id, index: usize) -> f64 {
        self.transmitted_weight_at(source, index, true)
    }

    /// Transmitted weight without the transient failure brake, i.e. the learned
    /// readout the brake is subtracted from.
    pub fn unbraked_weight_at(&self, source: Id, index: usize) -> f64 {
        self.transmitted_weight_at(source, index, false)
    }

    fn transmitted_weight_at(&self, source: Id, index: usize, braked: bool) -> f64 {
        let link = &self.nodes[source].links[index];
        let gain = self.temporal_gain(link);
        let branch_belief = self.reward.as_ref().filter(|reward| reward.has_multiple_branches())
            .map(|reward| reward.regime_belief.as_slice()).unwrap_or(&[]);
        let mut weight = if branch_belief.is_empty() { link.weight } else { link.weight_for_belief(branch_belief) };
        if gain < 1.0 {
            let stable = if branch_belief.is_empty() { link.stable } else { link.stable_for_belief(branch_belief) };
            let magnitude = (weight.abs() - (1.0 - gain) * stable).max(0.0);
            weight = magnitude.copysign(weight);
        }
        if braked && link.failure_brake > 0.0 && link.plastic && self.motors.contains(&link.target) {
            // Credit contacts can deliver a signed transient brake. Inhibitory
            // contacts lose magnitude without becoming excitatory.
            weight = match link.kind {
                SynKind::Credit => weight - link.failure_brake,
                SynKind::Inhibitory => (weight + link.failure_brake).min(0.0),
                SynKind::Plain => weight,
            };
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
}
