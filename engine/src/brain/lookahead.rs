//! Covert vicarious trial and error: before motor competition, each candidate action's
//! efference cell is probed through the learned forward synapses to read out a predicted
//! next sensory assembly, scored by the critic's value and by the predicted state change.
//!
//! The rollout reads synaptic weights only. It does not spike, advance the clock,
//! touch short-term dynamics or eligibility, or change any weight.

use super::*;

impl Brain {
    /// Fast feature cells copying the relays driven by an encoded observation.
    pub(super) fn observed_features(&self, stimulus: &[Id]) -> Vec<Id> {
        let Some(prediction) = self.lattice.prediction.as_ref() else { return Vec::new() };
        let relays: Vec<Id> = stimulus.iter()
            .filter_map(|&sensor| self.lattice.id((-1, self.lattice.pos(sensor).1)))
            .collect();
        prediction.features_for_relays(&relays)
    }

    /// Per-motor (predicted value, predicted change, drive bias) from the covert rollout.
    /// Each feature is weighted by its learned predictability, so features the forward
    /// model cannot anticipate contribute little to either the change or the value.
    pub(super) fn covert_rollout(&self, motors: &[Id], total_brake: &[f64]) -> Vec<(f64, f64, f64)> {
        let (Some(prediction), Some(reward)) = (self.lattice.prediction.as_ref(), self.lattice.reward.as_ref()) else {
            return vec![(0.0, 0.0, 0.0); motors.len()];
        };
        let Some(model) = prediction.forward.as_ref() else {
            return vec![(0.0, 0.0, 0.0); motors.len()];
        };
        let current: HashSet<Id> = model.current_features.iter().copied().collect();
        let precision: Vec<f64> = prediction.feature_nodes.iter().map(|&(_, f)| model.precision(f)).collect();
        let current_norm = prediction.feature_nodes.iter().zip(&precision)
            .filter(|((_, f), _)| current.contains(f))
            .map(|(_, p)| p * p).sum::<f64>().sqrt();
        motors.iter().zip(total_brake).map(|(motor, &brake)| {
            let Some(&efference) = prediction.motor_nodes.get(motor) else { return (0.0, 0.0, 0.0) };
            let predicted = prediction.predict_next_features(&model.current_features, efference);
            let relays: Vec<Id> = prediction.feature_nodes.iter().zip(predicted.iter().zip(&precision))
                .filter(|(_, (&y, &p))| y * p >= 0.5)
                .map(|(&(relay, _), _)| relay)
                .collect();
            let (positive, negative) = reward.value_of(&self.lattice, &relays);
            let value = positive - negative;
            let norm = predicted.iter().zip(&precision).map(|(y, p)| (y * p) * (y * p)).sum::<f64>().sqrt();
            let shared: f64 = prediction.feature_nodes.iter().zip(predicted.iter().zip(&precision))
                .filter(|((_, f), _)| current.contains(f))
                .map(|(_, (y, p))| y * p * p)
                .sum();
            let cosine = if current_norm == 0.0 || norm == 0.0 { 0.0 } else { shared / (current_norm * norm) };
            // Recent local failures suppress predicted efficacy before the slower forward
            // synapses have unlearned a stale transition. The prediction and value stay intact.
            let brake_inhibition = (brake / self.failed_action_brake.max(1e-6)).clamp(0.0, 1.0);
            let change = (1.0 - cosine) * (1.0 - brake_inhibition).powi(2);
            (value, change, self.vte_value_gain * value + self.vte_change_gain * change)
        }).collect()
    }

    /// Mean forward-model reliability over the candidate motors in the current state.
    pub(super) fn forward_reliability(&self, motors: &[Id]) -> f64 {
        let Some(prediction) = self.lattice.prediction.as_ref() else { return 0.0 };
        let Some(model) = prediction.forward.as_ref() else { return 0.0 };
        if motors.is_empty() {
            return 0.0;
        }
        motors.iter().map(|motor| prediction.motor_nodes.get(motor)
            .map_or(0.0, |&efference| model.reliability(&model.current_features, efference)))
            .sum::<f64>() / motors.len() as f64
    }

    /// Read-only: each sensory relay's predicted next activation if `motor` were chosen now.
    pub fn forward_prediction(&self, motor: Id) -> Vec<(Id, f64)> {
        let Some(prediction) = self.lattice.prediction.as_ref() else { return Vec::new() };
        let (Some(model), Some(&efference)) = (prediction.forward.as_ref(), prediction.motor_nodes.get(&motor)) else {
            return Vec::new();
        };
        prediction.feature_nodes.iter().zip(prediction.predict_next_features(&model.current_features, efference))
            .map(|(&(relay, _), activation)| (relay, activation)).collect()
    }

    /// Read-only: each sensory relay's forward-model precision.
    pub fn forward_precision(&self) -> Vec<(Id, f64)> {
        let Some(prediction) = self.lattice.prediction.as_ref() else { return Vec::new() };
        let Some(model) = prediction.forward.as_ref() else { return Vec::new() };
        prediction.feature_nodes.iter().map(|&(relay, feature)| (relay, model.precision(feature))).collect()
    }

    /// Forget a decision that has not yet been followed by an observation.
    pub(super) fn clear_forward_pending(&mut self) {
        if let Some(prediction) = self.lattice.prediction.as_mut() {
            prediction.clear_forward_pending();
        }
    }
}
