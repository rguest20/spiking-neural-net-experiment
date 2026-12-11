//! Shared helpers for engine integration tests.
#![allow(dead_code)]

use spikebrain_engine::brain::Config;

/// A validated configuration equivalent to `RustSpikingBrain(((3 actions),), 3, relay_copies=2)`.
pub fn plain_config() -> Config {
    Config {
        seed: 3, menus: vec![3], plasticity: "baseline".into(), curiosity: "none".into(), credit: "relay".into(),
        exploration: "standard".into(), context_mode: "off".into(), action_recency_gain: 1.0,
        action_recency_decay: 0.9, relay_copies: 2, recurrent_context: false, associative: false, systems: vec![],
        reward_pairing_decay: Some(0.5), reward_tag_capture: 1.0, reward_reconsolidation: true, dendritic_branches: 1, dendritic_competence_threshold: 0.0, dendritic_require_volatility: false, synaptic_inertia: 0.0,
        competence_gated_inertia: true,
        synaptic_asymmetry: false,
        synaptic_soft_bounds: false,
        synaptic_error_release: false,
        temporal_context: false,
        uncertainty_pause: false,
        context_gated_plasticity: false,
        context_protected_contradiction: false,
        failed_action_brake: 0.0,
        failed_action_decay: 0.90,
        failed_action_clear_on_reward: false,
        ignore_terminal_flag: false,
        endogenous_omission_threshold: 0.0,
        endogenous_peak_drop_threshold: 0.0,
        endogenous_consecutive_omissions: 0,
        endogenous_omissions_require_same_action: false,
        cue_triggered_replay: false, cue_replay_ticks: 4, cue_replay_cooldown: 16,
        cue_replay_stabilization: 0.002,
        failure_jitter_gain: 0.0,
        event_uncertainty: true,
        readout_decay: None,
        predictive_associations: false, inhibitory_readout: false, bias_credit: true, reward_alarm_gain: 0.0,
        surprise_exploration: 0.0, surprise_mode: "volatility".into(), reward_fast_gain: 0.0,
        reward_fast_volatility: false, conjunctions: false, reward_attention: false,
        conjunction_fast_consolidation: 0.0, sensory_memory: 0, memory_action_reset: false, reward_td: false,
        td_discount: 1.0, novelty_gain: 0.0, novelty_value: true, frustration_gain: 0.0, frustration_decay: 0.95,
        frustration_mode: "suppress".into(), learned_memory_release: false, memory_keep_refresh: false,
        memory_release_scope: "global".into(), local_gate_noise: "bounded".into(),
        vte_lookahead: false, spiking_vte: false, vte_max_depth: 1, vte_rollout_depth: 1, vte_value_gain: 0.0, vte_change_gain: 0.0, forward_model_rate: 0.15, vte_habit_attenuation: 0.0, vte_stall_uncertainty: false,
        tonic_motor_drive: false,
        subgoal_dopamine_gain: 0.0,
    }
}


pub const SYSTEMS: [&str; 4] = ["short-term", "reward", "replay", "prediction"];

/// The full developing brain with the integrated defaults and TD learning.
pub fn td_config(seed: i128) -> Config {
    let mut config = plain_config();
    config.seed = seed;
    config.relay_copies = 1;
    config.associative = true;
    config.systems = SYSTEMS.iter().map(|s| s.to_string()).collect();
    config.predictive_associations = true;
    config.inhibitory_readout = true;
    config.conjunctions = true;
    config.reward_attention = true;
    config.reward_fast_gain = 10.0;
    config.conjunction_fast_consolidation = 0.1;
    config.sensory_memory = 12;
    config.memory_action_reset = true;
    config.reward_td = true;
    config
}

pub fn features(names: &[&str]) -> Vec<String> {
    names.iter().map(|s| s.to_string()).collect()
}
