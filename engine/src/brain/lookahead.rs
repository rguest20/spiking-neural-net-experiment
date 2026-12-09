//! Covert vicarious trial and error: before motor competition, each candidate action's
//! efference cell is probed through the learned forward synapses to read out a predicted
//! next sensory assembly, scored by the critic's value and by the predicted state change.
//!
//! The rollout reads synaptic weights and local prediction/brake state. It does not spike, advance the clock,
//! touch short-term dynamics or eligibility, or change any weight.

use super::*;

/// A copied, read-only covert prediction for scientific instrumentation.
#[derive(Clone, Debug)]
pub struct VtePrediction {
    pub value: f64,
    pub first_change: f64,
    pub score: f64,
    /// Attempted steps, including a final step rejected by the cutoff.
    pub depth: usize,
    pub value_depth: usize,
    pub mean_precision: f64,
    pub stop_reason: &'static str,
}

struct Forecast {
    activations: Vec<f64>,
    value: f64,
    change: f64,
    precision: f64,
}

impl Brain {
    /// Fast feature cells copying the relays driven by an encoded observation.
    pub(super) fn observed_features(&self, stimulus: &[Id]) -> Vec<Id> {
        let Some(prediction) = self.lattice.prediction.as_ref() else { return Vec::new() };
        let relays: Vec<Id> = stimulus.iter()
            .filter_map(|&sensor| self.lattice.id((-1, self.lattice.pos(sensor).1)))
            .collect();
        prediction.features_for_relays(&relays)
    }

    /// Per-motor predictions from an entirely read-only covert rollout.
    /// Each feature is weighted by its learned predictability, so features the forward
    /// model cannot anticipate contribute little to either the change or the value.
    pub(super) fn covert_rollout(&self, motors: &[Id], total_brake: &[f64]) -> Vec<VtePrediction> {
        let unavailable = || motors.iter().map(|_| VtePrediction {
            value: 0.0, first_change: 0.0, score: 0.0, depth: 0,
            value_depth: 0, mean_precision: 0.0, stop_reason: "unavailable",
        }).collect();
        let (Some(prediction), Some(reward)) = (self.lattice.prediction.as_ref(), self.lattice.reward.as_ref()) else {
            return unavailable();
        };
        let Some(model) = prediction.forward.as_ref() else {
            return unavailable();
        };
        let precision: Vec<f64> = prediction.feature_nodes.iter().map(|&(_, f)| model.precision(f)).collect();
        let forecast = |features: &[Id], efference: Id| {
            let current: HashSet<Id> = features.iter().copied().collect();
            let current_norm = prediction.feature_nodes.iter().zip(&precision)
                .filter(|((_, f), _)| current.contains(f))
                .map(|(_, p)| p * p).sum::<f64>().sqrt();
            let predicted = prediction.predict_next_features(features, efference);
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
            let mean_precision = prediction.predicted_precision(&predicted);
            Forecast { activations: predicted, value, change: 1.0 - cosine, precision: mean_precision }
        };
        motors.iter().zip(total_brake).map(|(motor, &brake)| {
            let efference = prediction.motor_nodes[motor];
            let first = forecast(&model.current_features, efference);
            // The first-action brake is evidence about the observed state only;
            // it is not an action ban in imagined future states.
            let brake_inhibition = (brake / self.failed_action_brake.max(1e-6)).clamp(0.0, 1.0);
            let first_change = first.change * (1.0 - brake_inhibition).powi(2);
            let mut result = VtePrediction {
                value: first.value, first_change,
                score: 0.0, depth: 1, value_depth: 1,
                mean_precision: first.precision, stop_reason: "max_depth",
            };
            if self.vte_max_depth > 1 {
                if first_change < 0.12 { result.stop_reason = "stall"; }
                else if first.precision < 0.60 { result.stop_reason = "precision"; }
                else if first.value >= 0.35 { result.stop_reason = "landmark"; }
                else {
                    let mut state = prediction.predicted_assembly(&first.activations);
                    for depth in 2..=self.vte_max_depth {
                        if state.is_empty() { result.stop_reason = "empty_assembly"; break; }
                        let mut best: Option<Forecast> = None;
                        // Greedy continuation, with stable menu-order ties and no RNG
                        // consumption. No environment rules or state enter this search.
                        for next_motor in motors {
                            let next = forecast(&state, prediction.motor_nodes[next_motor]);
                            if best.as_ref().is_none_or(|old| next.value + 0.25 * next.change > old.value + 0.25 * old.change) {
                                best = Some(next);
                            }
                        }
                        let next = best.unwrap();
                        result.depth = depth;
                        result.mean_precision = next.precision;
                        // Reject a blurred or stalled step before backing up its value.
                        if next.precision < 0.60 { result.stop_reason = "precision"; break; }
                        if next.change < 0.12 { result.stop_reason = "stall"; break; }
                        let discounted = 0.95_f64.powi((depth - 1) as i32) * next.value;
                        if discounted > result.value {
                            result.value = discounted;
                            result.value_depth = depth;
                        }
                        if next.value >= 0.35 { result.stop_reason = "landmark"; break; }
                        state = prediction.predicted_assembly(&next.activations);
                    }
                }
            }
            result.score = self.vte_value_gain * result.value + self.vte_change_gain * first_change;
            result
        }).collect()
    }

    /// Scientific probe of the current motor readout, without sensing, ticking,
    /// changing diagnostics, learning, or consuming decision noise.
    pub fn vte_probe(&self, menu: usize) -> Result<Vec<VtePrediction>> {
        self.check_menu(menu)?;
        let motors = &self.controllers[menu];
        let mut brakes = vec![0.0; motors.len()];
        for (source, factor) in self.readout_sources() {
            let node = &self.lattice.nodes[source];
            if !node.kind.is_credit() { continue; }
            for (i, &motor) in motors.iter().enumerate() {
                if let Some(link) = node.link(motor) { brakes[i] += factor * link.failure_brake; }
            }
        }
        Ok(self.covert_rollout(motors, &brakes))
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
