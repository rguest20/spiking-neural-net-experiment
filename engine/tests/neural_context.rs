//! Hand-built lattice and cell tests for synaptic context, associative regulation
//! and inhibitory adaptation (ported from tests/test_neural_context.py). The Rust
//! lattice is always sparse, matching the Python tests' `sparse=True` lattices.

use spikebrain_engine::brain::{Brain, Config};
use spikebrain_engine::lattice::{ContextMode, Currents, Lattice};
use spikebrain_engine::node::{Id, Kind, LearnInput, Node};

fn mode(name: &str) -> ContextMode {
    ContextMode::parse(name).unwrap()
}

fn tick(lattice: &mut Lattice, stimulus: &[Id], learning: bool) {
    lattice.tick(stimulus, learning, &[], &Currents::new()).unwrap();
}

/// A source cell with one strong contact onto a target cell.
fn contact_lattice(context: &str) -> (Lattice, Id, Id) {
    let mut lattice = Lattice::new(mode(context), false);
    let mut node = Node::new((0, 0), Kind::Plain, vec![1]);
    node.forge_link(1, 1.1, true).unwrap();
    let source = lattice.add_node(node).unwrap();
    let target = lattice.add_node(Node::new((0, 1), Kind::Plain, vec![])).unwrap();
    (lattice, source, target)
}

fn weight(lattice: &Lattice, source: Id, target: Id) -> f64 {
    lattice.nodes[source].link(target).unwrap().weight
}

/// The untagged context factor, observed through transmission of a plastic contact.
fn context_factor(lattice: &Lattice, source: Id, target: Id) -> f64 {
    assert!(lattice.context_mode.transmission);
    lattice.effective_weight(source, target) / weight(lattice, source, target)
}

fn reset_tags(lattice: &mut Lattice) {
    lattice.tag_generation += 1;
}

#[test]
fn inhibition_adapts_locally_and_preserves_polarity() {
    let (active, quiet) = (0, 1);
    let mut inhibitor = Node::new((1, 0), Kind::InhibitoryRelay, vec![active, quiet]);
    inhibitor.inhibitory = true;
    for target in [active, quiet] {
        inhibitor.forge_link(target, -0.15, true).unwrap();
    }
    let spiked = [true, false, false];
    let input = LearnInput { spiked: &spiked, excitatory: &spiked, evidence: None, belief: &[] };
    for _ in 0..100 {
        inhibitor.learn(&input, true, 1.0, &None).unwrap();
    }
    assert!(inhibitor.link(active).unwrap().weight < -0.65);
    assert!(inhibitor.link(quiet).unwrap().weight > -0.15);
    assert!(inhibitor.links.iter().all(|link| (-4.0..0.0).contains(&link.weight)));
}

#[test]
fn associative_regulation_is_internal_and_does_not_clear_activity() {
    let mut lattice = Lattice::new(mode("off"), true);
    let (first, second) = (0, 1);
    for (pos, other) in [((0, 0), second), ((0, 1), first)] {
        let mut relay = Node::new(pos, Kind::Associative, vec![other]);
        relay.association_targets = vec![other];
        relay.refractory_ticks = 0;
        relay.forge_link(other, 0.0, true).unwrap();
        lattice.add_node(relay).unwrap();
    }
    for _ in 0..64 {
        tick(&mut lattice, &[first, second], true);
    }
    assert!(!lattice.spikes.is_empty());
    assert!(lattice.intrinsic_updates > 0);
    assert!(lattice.association_consolidations > 0);
    let state = (lattice.learning_ticks, lattice.intrinsic_updates, lattice.association_consolidations);
    for _ in 0..8 {
        tick(&mut lattice, &[first, second], false);
    }
    assert_eq!(state, (lattice.learning_ticks, lattice.intrinsic_updates, lattice.association_consolidations));
}

#[test]
fn associative_scaling_includes_stable_weights_but_not_motor_contacts() {
    let targets: Vec<Id> = (0..8).collect();
    let motor: Id = 8;
    let mut neighbours = targets.clone();
    neighbours.push(motor);
    let mut relay = Node::new((2, 0), Kind::Associative, neighbours);
    relay.association_targets = targets.clone();
    for &target in &targets {
        relay.forge_link(target, 0.65, true).unwrap();
        relay.link_mut(target).unwrap().stable = 0.65;
    }
    relay.forge_link(motor, 0.6, true).unwrap();
    let quiet = [false; 10];
    let input = LearnInput { spiked: &quiet, excitatory: &quiet, evidence: None, belief: &[] };
    relay.learn(&input, false, 0.0, &None).unwrap();
    let total: f64 = targets.iter().map(|&t| relay.link(t).unwrap().weight).sum();
    assert!((total - 3.0).abs() < 1e-7);
    assert!(targets.iter().all(|&t| relay.link(t).unwrap().stable < 0.65));
    assert_eq!(relay.link(motor).unwrap().weight, 0.6);
}

#[test]
fn tick_records_local_tags_and_they_decay_without_a_scan() {
    let (mut lattice, source, target) = contact_lattice("tags");
    tick(&mut lattice, &[source], false);
    tick(&mut lattice, &[], false);
    assert!(lattice.tag_factor(source, target) > 0.25);
    let recent = lattice.tag_factor(source, target);
    for _ in 0..4 {
        tick(&mut lattice, &[], false);
    }
    assert!(lattice.tag_factor(source, target) < recent);
    reset_tags(&mut lattice);
    assert_eq!(lattice.tag_factor(source, target), 0.25);
}

#[test]
fn context_modulation_is_graded_and_context_reset_keeps_weights() {
    let (mut lattice, source, target) = contact_lattice("transmission");
    for _ in 0..10 {
        lattice.reset_activity();
        tick(&mut lattice, &[source, target], false);
    }
    lattice.reset_activity();
    tick(&mut lattice, &[source], false);
    tick(&mut lattice, &[], false);
    lattice.reinforce_context(source, target);
    let familiar = lattice.effective_weight(source, target);
    let before = weight(&lattice, source, target);
    lattice.reset_context();
    let unfamiliar = lattice.effective_weight(source, target);
    assert!(unfamiliar > 0.0);
    assert!(unfamiliar < familiar);
    assert_eq!(weight(&lattice, source, target), before);
}

#[test]
fn tags_and_transmission_can_be_ablated_independently() {
    let (mut lattice, source, target) = contact_lattice("full");
    tick(&mut lattice, &[source], false);
    tick(&mut lattice, &[], false);
    lattice.reinforce_context(source, target);
    assert!(lattice.tag_factor(source, target) > 0.25);
    let familiar = lattice.learning_factor(source, target);
    lattice.reset_context();
    assert!(lattice.tag_factor(source, target) > 0.25);
    assert!(lattice.learning_factor(source, target) < familiar);
    reset_tags(&mut lattice);
    assert_eq!(lattice.tag_factor(source, target), 0.25);
    let link = lattice.nodes[source].link(target).unwrap();
    assert_eq!(link.context.as_ref().unwrap().observations, 1);
}

#[test]
fn expired_tag_does_not_keep_stale_context_sample() {
    let (mut lattice, source, target) = contact_lattice("full");
    tick(&mut lattice, &[source, target], false);
    tick(&mut lattice, &[], false);
    lattice.reinforce_context(source, target);
    {
        let state = lattice.nodes[source].link_mut(target).unwrap().context.as_mut().unwrap();
        state.preference = 1.0;
        state.sample = 1.0;
    }
    assert!((lattice.learning_factor(source, target) - 1.0).abs() < 1e-7);
    for _ in 0..32 {
        tick(&mut lattice, &[], false);
    }
    assert!((lattice.learning_factor(source, target) - context_factor(&lattice, source, target)).abs() <= 0.01);
    lattice.reinforce_context(source, target);
    let state = lattice.nodes[source].link(target).unwrap().context.as_ref().unwrap();
    assert!(state.preference < 1.0);
}

#[test]
fn tag_age_advances_while_context_mode_is_disabled() {
    let (mut lattice, source, target) = contact_lattice("full");
    tick(&mut lattice, &[source], false);
    tick(&mut lattice, &[], false);
    let recent = lattice.tag_factor(source, target);
    lattice.context_mode = mode("off");
    for _ in 0..20 {
        tick(&mut lattice, &[], false);
    }
    lattice.context_mode = mode("full");
    assert!(lattice.tag_factor(source, target) < recent);
}

#[test]
fn simultaneous_spikes_tag_existing_links_for_local_learning() {
    let (mut lattice, source, target) = contact_lattice("tags");
    lattice.nodes[source].link_mut(target).unwrap().weight = 0.1;
    tick(&mut lattice, &[source, target], true);
    assert!(lattice.tag_factor(source, target) > 0.25);
    assert!(weight(&lattice, source, target) > 0.1);
}

fn config(context_mode: &str) -> Config {
    Config {
        seed: 17,
        menus: vec![2],
        plasticity: "baseline".into(),
        curiosity: "none".into(),
        credit: "relay".into(),
        exploration: "standard".into(),
        context_mode: context_mode.into(),
        action_recency_gain: 1.0,
        action_recency_decay: 0.9,
        relay_copies: 1,
        recurrent_context: false,
        associative: false,
        systems: vec![],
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
        predictive_associations: false,
        inhibitory_readout: false,
        bias_credit: true,
        reward_alarm_gain: 0.0,
        surprise_exploration: 0.0,
        surprise_mode: "volatility".into(),
        reward_fast_gain: 0.0,
        reward_fast_volatility: false,
        conjunctions: false,
        reward_attention: false,
        conjunction_fast_consolidation: 0.0,
        sensory_memory: 0,
        memory_action_reset: false,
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

/// A brain whose cue relay holds an established contact with an unfamiliar-context preference.
fn familiar_preference_brain() -> (Brain, Id, Id) {
    let mut brain = Brain::new(config("plasticity")).unwrap();
    brain.choose(&["cue".to_string()], 0, true).unwrap();
    brain.feedback(1.0, true).unwrap();
    let receptor = brain.receptors[&(0, vec!["cue".to_string()])];
    let relay = brain.lattice.nodes[receptor].neighbours[0];
    let motor = brain.controllers[0][0];
    let (clock, tag_generation, context_generation) =
        (brain.lattice.context_clock, brain.lattice.tag_generation, brain.lattice.context_generation);
    let link = brain.lattice.nodes[relay].link_mut(motor).unwrap();
    link.stable = 0.4;
    link.labile = 0.012;
    link.refresh_weight();
    let state = link.context.get_or_insert_with(Default::default);
    state.preference = 1.0;
    state.observations = 1;
    state.tag_tick = clock;
    state.tag_generation = tag_generation;
    state.sample_generation = context_generation;
    state.sample = 0.0;
    (brain, relay, motor)
}

#[test]
fn unfamiliar_feedback_does_not_count_as_familiar_contradiction() {
    let (mut brain, relay, motor) = familiar_preference_brain();
    for _ in 0..12 {
        brain.reward(&[((relay, motor), 1.0)], -1.0, true, false).unwrap();
    }
    let link = brain.lattice.nodes[relay].link(motor).unwrap();
    assert_eq!(link.stable, 0.4);
    assert_eq!(link.contradictions, 0);
    brain.lattice.nodes[relay].link_mut(motor).unwrap().context.as_mut().unwrap().sample = 1.0;
    for _ in 0..8 {
        brain.reward(&[((relay, motor), 1.0)], -1.0, true, false).unwrap();
    }
    assert!(brain.lattice.nodes[relay].link(motor).unwrap().stable < 0.4);
}

#[test]
fn persistent_unfamiliar_contradiction_can_eventually_revise() {
    let (mut brain, relay, motor) = familiar_preference_brain();
    for _ in 0..64 {
        brain.reward(&[((relay, motor), 1.0)], -1.0, true, false).unwrap();
    }
    assert!(brain.lattice.nodes[relay].link(motor).unwrap().stable < 0.4);
}
