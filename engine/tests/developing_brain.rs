//! Developing-brain mechanisms that need hand-built objects or privileged state,
//! ported from the Python reference's `tests/test_developing_brain.py`.
//!
//! Brain-level tests build `Brain::new(Config { .. })` with the options that
//! `brain.engine.resolve_options` produces for the matching Python call
//! (integrated defaults whenever "reward" is enabled). The hand-built
//! prediction-circuit tests use a sparse lattice; the Python reference's dense
//! `SpikingLattice(nodes={})` mode no longer exists.

use std::collections::{HashMap, HashSet};

use spikebrain_engine::brain::{Brain, Config};
use spikebrain_engine::conjunctions::ConjunctionGrowth;
use spikebrain_engine::lattice::{ContextMode, Lattice};
use spikebrain_engine::node::{Id, Kind, Node};
use spikebrain_engine::ordmap::OrdMap;
use spikebrain_engine::prediction::PredictionCircuit;

const SYSTEMS: [&str; 4] = ["short-term", "reward", "replay", "prediction"];

fn assert_almost_equal(actual: f64, expected: f64) {
    assert!((actual - expected).abs() <= 5e-8, "{actual} != {expected} within 7 places");
}

/// `resolve_options((("left", "right"),), 17, systems=systems)`.
fn config(systems: &[&str]) -> Config {
    let reward = systems.contains(&"reward");
    let associative = !systems.is_empty();
    Config {
        seed: 17,
        menus: vec![2],
        plasticity: "baseline".into(),
        curiosity: "none".into(),
        credit: "relay".into(),
        exploration: "standard".into(),
        context_mode: "off".into(),
        action_recency_gain: 1.0,
        action_recency_decay: 0.9,
        relay_copies: 1,
        recurrent_context: false,
        associative,
        systems: systems.iter().map(|s| s.to_string()).collect(),
        reward_pairing_decay: Some(0.5),
        reward_tag_capture: 1.0,
        reward_reconsolidation: true,
        dendritic_branches: 1,
        dendritic_competence_threshold: 0.0,
        dendritic_require_volatility: false,
        synaptic_inertia: 0.0,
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
        predictive_associations: associative,
        inhibitory_readout: reward,
        bias_credit: true,
        reward_alarm_gain: 0.0,
        surprise_exploration: 0.0,
        surprise_mode: "volatility".into(),
        reward_fast_gain: if reward { 10.0 } else { 0.0 },
        reward_fast_volatility: false,
        conjunctions: reward,
        reward_attention: reward,
        conjunction_fast_consolidation: if reward { 0.1 } else { 0.0 },
        sensory_memory: if reward { 12 } else { 0 },
        memory_action_reset: reward,
        reward_td: false,
        td_discount: 1.0,
        novelty_gain: 0.0,
        novelty_value: true,
        frustration_gain: 0.0,
        frustration_decay: 0.95,
        frustration_mode: "suppress".into(),
        learned_memory_release: false,
        memory_keep_refresh: false,
        memory_release_scope: "global".into(),
        local_gate_noise: "bounded".into(),
        vte_lookahead: false, spiking_vte: false, vte_max_depth: 1, vte_rollout_depth: 1, vte_value_gain: 0.0, vte_change_gain: 0.0, forward_model_rate: 0.15, vte_habit_attenuation: 0.0, vte_stall_uncertainty: false,
        tonic_motor_drive: false,
        subgoal_dopamine_gain: 0.0,
    }
}

fn features(labels: &[&str]) -> Vec<String> {
    labels.iter().map(|label| label.to_string()).collect()
}

/// The credit relay of a grown single-feature channel (`(-1, receptor column)`).
fn relay(brain: &Brain, label: &str) -> Id {
    let receptor = brain.receptors[&(0, vec![label.to_string()])];
    let column = brain.lattice.pos(receptor).1;
    brain.lattice.id((-1, column)).unwrap()
}

fn relay_lattice(positions: &[(i32, i32)]) -> (Lattice, Vec<Id>) {
    let mut lattice = Lattice::new(ContextMode::parse("off").unwrap(), false);
    let ids = positions.iter().map(|&pos| lattice.add_node(Node::new(pos, Kind::Credit, vec![])).unwrap()).collect();
    (lattice, ids)
}

/// Make `current` the lattice's spikes of this tick (Python passes them to `observe_tick` explicitly).
fn set_current(lattice: &mut Lattice, current: &[Id]) {
    for flag in lattice.spiked.iter_mut() {
        *flag = false;
    }
    for &id in current {
        lattice.spiked[id] = true;
    }
    lattice.spikes = current.to_vec();
}

fn pair_statistics(growth: &ConjunctionGrowth) -> HashMap<(Id, Id), (f64, i64)> {
    growth.pairs.iter().map(|(&pair, statistic)| (pair, (statistic.error, statistic.count))).collect()
}

#[test]
fn reward_credit_defaults_and_legacy_comparison() {
    let brain = Brain::new(config(&SYSTEMS)).unwrap();
    let reward = brain.lattice.reward.as_ref().unwrap();
    assert_eq!((reward.pairing_decay, reward.tag_capture, reward.reconsolidate, reward.decay), (0.5, 1.0, true, 0.99));
    let legacy = Brain::new(Config {
        reward_pairing_decay: None,
        reward_tag_capture: 0.0,
        reward_reconsolidation: false,
        ..config(&SYSTEMS)
    })
    .unwrap();
    let legacy = legacy.lattice.reward.as_ref().unwrap();
    assert_eq!((legacy.pairing_decay, legacy.tag_capture, legacy.reconsolidate), (0.99, 0.0, false));
}

#[test]
fn absolute_surprise_scales_exploration_with_fast_surprise() {
    let mut brain = Brain::new(Config {
        surprise_exploration: 3.0,
        surprise_mode: "absolute".into(),
        ..config(&["reward"])
    })
    .unwrap();
    brain.lattice.reward.as_mut().unwrap().surprise_fast = 0.5;
    assert_almost_equal(brain.exploration_scale(), 2.5);
}

#[test]
fn conjunction_growth_needs_consistent_error_on_a_pair() {
    let (lattice, ids) = relay_lattice(&[(-1, 1), (-1, 2), (-1, 3)]);
    let (a, b, c) = (ids[0], ids[1], ids[2]);
    let mut growth = ConjunctionGrowth { minimum: 3, ..ConjunctionGrowth::new(0.5) };
    for _ in 0..3 {
        assert_eq!(growth.observe(&lattice, &[a, b], -1.0, None, None), None);
    }
    assert_eq!(growth.observe(&lattice, &[a, b, c], -1.0, None, None), Some((a, b)));
    let mut mixed = ConjunctionGrowth { minimum: 3, ..ConjunctionGrowth::new(0.5) };
    for error in [1.0, -1.0, 1.0, -1.0, 1.0, -1.0] {
        assert_eq!(mixed.observe(&lattice, &[a, b], error, None, None), None);
    }
}

#[test]
fn attention_shortfall_prefers_pair_with_unequal_drive() {
    let (lattice, ids) = relay_lattice(&[(-1, 1), (-1, 2), (-1, 3)]);
    let (a, b, c) = (ids[0], ids[1], ids[2]);
    let mut growth = ConjunctionGrowth { rate: 1.0, minimum: 1, ..ConjunctionGrowth::new(0.5) };
    let active: HashMap<Id, f64> = [(a, 1.0), (b, 0.9), (c, 0.25)].into_iter().collect();
    assert_eq!(growth.observe(&lattice, &[a, b, c], 1.0, Some(&active), None), Some((a, c)));
    let mut existing = OrdMap::new();
    existing.insert((a, c), a);
    assert_eq!(growth.observe(&lattice, &[a, b, c], 1.0, Some(&active), Some(&existing)), Some((b, c)));
}

#[test]
fn shortfalls_grow_conjunctions_for_the_previous_decision() {
    let mut brain = Brain::new(Config {
        reward_td: true,
        frustration_gain: 1.0,
        frustration_mode: "growth".into(),
        ..config(&["reward"])
    })
    .unwrap();
    for _ in 0..8 {
        brain.choose(&features(&["a", "b"]), 0, true).unwrap();
        // Privileged intervention: the previous decision's contacts expected a reward.
        let reward = brain.lattice.reward.as_mut().unwrap();
        for &edge in &brain.decision_edges {
            reward.action_expectation.insert(edge, 0.5);
        }
        brain.choose(&features(&["c", "d"]), 0, true).unwrap();
    }
    let parents = (relay(&brain, "a"), relay(&brain, "b"));
    let grown: HashSet<(Id, Id)> = brain.frustration_growth.as_ref().unwrap().grown.keys().into_iter().collect();
    assert_eq!(grown, HashSet::from([parents]));
    assert!(brain.lattice.reward.as_ref().unwrap().frustration.is_empty());
    assert_eq!(brain.conjunction_cells.len(), 1);
    brain.feedback(-1.0, true).unwrap();
    assert!(brain.decision_drive.is_empty());
    let before = pair_statistics(brain.frustration_growth.as_ref().unwrap());
    brain.choose(&features(&["a", "b"]), 0, false).unwrap();
    assert_eq!(pair_statistics(brain.frustration_growth.as_ref().unwrap()), before);
}

#[test]
fn rewarded_associations_are_not_consolidated_twice() {
    let mut brain = Brain::new(config(&["reward"])).unwrap();
    brain.sense(&features(&["A", "B"]), 0, true).unwrap();
    assert_eq!(brain.association_relays.len(), 2);
    let (a, b) = (brain.association_relays[0], brain.association_relays[1]);
    {
        let link = brain.lattice.nodes[a].link_mut(b).unwrap();
        link.labile = 0.5;
        link.stable = 0.0;
        link.refresh_weight();
    }
    if !brain.lattice.nodes[a].association_dirty.contains(&b) {
        brain.lattice.nodes[a].association_dirty.push(b);
    }
    brain.lattice.reward_dirty.insert((a, b));
    brain.lattice.learning_ticks = 63;
    brain.advance(1, true).unwrap();
    let link = brain.lattice.nodes[a].link(b).unwrap();
    assert_almost_equal(link.stable, 0.45 * link.labile);
    assert!(brain.lattice.reward_dirty.is_empty());
}

#[test]
fn local_directional_learning_and_sequence_lesion() {
    let (mut lattice, relays) = relay_lattice(&[(-1, 0), (-1, 1)]);
    let mut circuit = PredictionCircuit::new(17, false, false);
    circuit.register_relay(&mut lattice, relays[0]).unwrap();
    circuit.register_relay(&mut lattice, relays[1]).unwrap();
    let (a, b) = (circuit.feature_nodes[0].1, circuit.feature_nodes[1].1);
    let weight = |lattice: &Lattice, source: Id, target: Id| lattice.nodes[source].link(target).unwrap().weight;
    set_current(&mut lattice, &[a]);
    circuit.observe_tick(&mut lattice, &[], 1, true).unwrap();
    set_current(&mut lattice, &[b]);
    circuit.observe_tick(&mut lattice, &[a], 2, true).unwrap();
    assert!(weight(&lattice, a, b) > weight(&lattice, b, a));
    let before = weight(&lattice, a, b);
    circuit.observe_tick(&mut lattice, &[a], 3, false).unwrap();
    assert_eq!(weight(&lattice, a, b), before);
    circuit.ablate_sequences(&mut lattice);
    assert!(lattice.nodes[a].link(b).is_none());
    assert!(lattice.nodes[b].link(a).is_none());
}

#[test]
fn replay_interrupted_by_sensory_input_and_final_tick_counted() {
    let (mut lattice, relays) = relay_lattice(&[(-1, 0)]);
    let mut circuit = PredictionCircuit::new(17, true, false);
    circuit.register_relay(&mut lattice, relays[0]).unwrap();
    for tick in 1..128 {
        circuit.currents(&lattice.nodes, tick, false, true);
    }
    assert!(!circuit.currents(&lattice.nodes, 128, false, true).is_empty());
    assert!(circuit.replay_active);
    assert!(circuit.currents(&lattice.nodes, 129, true, true).is_empty());
    assert_eq!(circuit.replay_remaining, 0);
    circuit.replay_remaining = 1;
    circuit.currents(&lattice.nodes, 130, false, false);
    assert!(circuit.replay_active);
    assert_eq!(circuit.replay_remaining, 0);
}
