//! Spike-timed reward modulation (`reward::RewardSystem`) on hand-built
//! lattices, ported from the Python reference's `tests/test_neuromodulation.py`.
//!
//! As in the Python tests, the reward system observes a plain (non-developing)
//! lattice directly: each step delivers the system's pending teacher currents,
//! ticks the lattice without lattice plasticity and lets the system observe the
//! tick. The lattice's `reward_dirty` set plays the role of the shared `dirty`
//! set. Python's constructor defaults (rate 0.1, critic_rate 0.16, decay 0.9,
//! prediction_decay 0.8, critic_decay = decay, fast_decay 0.99, td_discount 0.9,
//! frustration_decay 0.95, frustration_suppression true) are passed explicitly.

use spikebrain_engine::lattice::{ContextMode, Currents, Edge, Lattice};
use spikebrain_engine::node::{Id, Kind, Node, Synapse};
use spikebrain_engine::reward::{RewardOptions, RewardSystem};

const SOURCE: Id = 0;
const PEER: Id = 1;
const MOTOR: Id = 2;
const OTHER_MOTOR: Id = 3;
const POSITIVE: Id = 4;
const NEGATIVE: Id = 5;

fn options() -> RewardOptions {
    RewardOptions {
        decay: 0.9,
        critic_decay: 0.9,
        pairing_decay: None,
        tag_capture: 0.0,
        reconsolidate: false,
        dendritic_branches: 1,
        dendritic_competence_threshold: 0.0,
        dendritic_require_volatility: false,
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

/// Python `circuit(decay=0.99, critic_decay=0.9, pairing_decay=0.5)`.
fn short_pairing() -> RewardOptions {
    RewardOptions { decay: 0.99, critic_decay: 0.9, pairing_decay: Some(0.5), ..options() }
}

fn assert_almost_equal(actual: f64, expected: f64) {
    assert!((actual - expected).abs() <= 5e-8, "{actual} != {expected} within 7 places");
}

fn replay_cell(pos: (i32, i32), kind: Kind, neighbours: Vec<Id>) -> Node {
    let mut node = Node::new(pos, kind, neighbours);
    node.refractory_ticks = 0;
    node
}

fn motor_cell(pos: (i32, i32)) -> Node {
    let mut node = Node::new(pos, Kind::Plain, vec![]);
    node.threshold = 0.1;
    node.refractory_ticks = 0;
    node.fixed_infrastructure = true;
    node
}

fn circuit(options: RewardOptions) -> (Lattice, RewardSystem) {
    let mut lattice = Lattice::new(ContextMode::parse("off").unwrap(), false);
    let mut source = replay_cell((-1, 0), Kind::Associative, vec![PEER, MOTOR, OTHER_MOTOR]);
    source.association_targets = vec![PEER];
    assert_eq!(lattice.add_node(source).unwrap(), SOURCE);
    assert_eq!(lattice.add_node(replay_cell((-1, 1), Kind::Credit, vec![])).unwrap(), PEER);
    assert_eq!(lattice.add_node(motor_cell((1, 0))).unwrap(), MOTOR);
    assert_eq!(lattice.add_node(motor_cell((1, 1))).unwrap(), OTHER_MOTOR);
    for target in [PEER, MOTOR, OTHER_MOTOR] {
        lattice.nodes[SOURCE].forge_link(target, 0.3, true).unwrap();
    }
    let mut system = RewardSystem::new(options);
    system.attach(&mut lattice).unwrap();
    assert_eq!((system.positive, system.negative), (POSITIVE, NEGATIVE));
    assert_eq!(lattice.pos(POSITIVE), (-3, 0));
    assert_eq!(lattice.pos(NEGATIVE), (-3, 1));
    system.motors.extend([MOTOR, OTHER_MOTOR]);
    system.register_source(&mut lattice, SOURCE).unwrap();
    system.register_source(&mut lattice, PEER).unwrap();
    (lattice, system)
}

fn step(lattice: &mut Lattice, system: &mut RewardSystem, stimulus: &[Id], currents: &[(Id, f64)], learning: bool) -> Vec<Id> {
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
    system.observe_tick(lattice, &previous, tick, learning).unwrap();
    lattice.spikes.clone()
}

fn idle(lattice: &mut Lattice, system: &mut RewardSystem) -> Vec<Id> {
    step(lattice, system, &[], &[], true)
}

fn pair(lattice: &mut Lattice, system: &mut RewardSystem) -> Vec<Id> {
    step(lattice, system, &[SOURCE], &[], true);
    step(lattice, system, &[], &[(PEER, 2.0), (OTHER_MOTOR, -2.0)], true)
}

fn feedback(lattice: &mut Lattice, system: &mut RewardSystem, reward: f64) -> i64 {
    let tick = lattice.context_clock;
    system.feedback(lattice, reward, tick, true).unwrap()
}

fn link(lattice: &Lattice, source: Id, target: Id) -> &Synapse {
    lattice.nodes[source].link(target).unwrap()
}

fn link_mut(lattice: &mut Lattice, source: Id, target: Id) -> &mut Synapse {
    lattice.nodes[source].link_mut(target).unwrap()
}

fn weight(lattice: &Lattice, source: Id, target: Id) -> f64 {
    link(lattice, source, target).weight
}

fn tag(system: &RewardSystem, edge: Edge) -> Option<f64> {
    system.eligibility.get(&edge).map(|(value, _)| value)
}

const QUIET_MOTORS: [(Id, f64); 2] = [(MOTOR, -2.0), (OTHER_MOTOR, -2.0)];
const QUIET_ALL: [(Id, f64); 3] = [(MOTOR, -2.0), (OTHER_MOTOR, -2.0), (PEER, -2.0)];

#[test]
fn delayed_causal_credit_recurrent_and_motor_not_witness() {
    let (mut lattice, mut system) = circuit(options());
    let fired = pair(&mut lattice, &mut system);
    assert!(fired.contains(&MOTOR));
    assert!(fired.contains(&PEER));
    assert!(!fired.contains(&OTHER_MOTOR));
    idle(&mut lattice, &mut system);
    let before: Vec<f64> = [PEER, MOTOR, OTHER_MOTOR].iter().map(|&t| weight(&lattice, SOURCE, t)).collect();
    assert!(feedback(&mut lattice, &mut system, 1.0) > 0);
    assert!(weight(&lattice, SOURCE, PEER) > before[0]);
    assert!(weight(&lattice, SOURCE, MOTOR) > before[1]);
    assert_eq!(weight(&lattice, SOURCE, OTHER_MOTOR), before[2]);
    assert!(lattice.reward_dirty.contains(&(SOURCE, MOTOR)));
    assert!(lattice.nodes[SOURCE].association_dirty.contains(&PEER));
    assert!(system.eligibility.contains(&(SOURCE, MOTOR)));
}

#[test]
fn eligibility_decays_with_elapsed_ticks_and_survives_feedback() {
    fn credit(delay: usize) -> f64 {
        let (mut lattice, mut system) = circuit(options());
        pair(&mut lattice, &mut system);
        for _ in 0..delay {
            idle(&mut lattice, &mut system);
        }
        let old = weight(&lattice, SOURCE, MOTOR);
        feedback(&mut lattice, &mut system, 1.0);
        let first = weight(&lattice, SOURCE, MOTOR) - old;
        assert!(system.eligibility.contains(&(SOURCE, MOTOR)));
        feedback(&mut lattice, &mut system, 1.0);
        assert!(weight(&lattice, SOURCE, MOTOR) > old + first);
        first
    }

    assert!(credit(0) > credit(10));
}

#[test]
fn negative_revisions_overcome_stable_component_without_sign_flip() {
    let (mut lattice, mut system) = circuit(options());
    pair(&mut lattice, &mut system);
    let contact = link_mut(&mut lattice, SOURCE, MOTOR);
    contact.stable = 0.5;
    contact.labile = 0.3;
    contact.refresh_weight();
    for _ in 0..50 {
        feedback(&mut lattice, &mut system, -1.0);
    }
    let contact = link(&lattice, SOURCE, MOTOR);
    assert!(contact.stable < 0.5);
    assert!(contact.weight >= 0.0);
    assert_eq!(contact.weight, contact.stable.max(contact.labile));
    assert!(lattice.reward_dirty.contains(&(SOURCE, MOTOR)));
}

#[test]
fn fixed_and_inhibitory_contacts_cannot_receive_credit() {
    let (mut lattice, mut system) = circuit(options());
    let mut inhibitor = Node::new((-2, 0), Kind::Plain, vec![]);
    inhibitor.inhibitory = true;
    let inhibitor = lattice.add_node(inhibitor).unwrap();
    let mut sensor = Node::new((0, 0), Kind::Plain, vec![]);
    sensor.fixed_infrastructure = true;
    let sensor = lattice.add_node(sensor).unwrap();
    let source = &mut lattice.nodes[SOURCE];
    source.neighbours.extend([inhibitor, sensor]);
    source.forge_link(inhibitor, 0.2, true).unwrap();
    source.forge_link(sensor, 0.2, true).unwrap();
    step(&mut lattice, &mut system, &[SOURCE], &[], true);
    step(&mut lattice, &mut system, &[], &[(inhibitor, 2.0), (sensor, 2.0)], true);
    feedback(&mut lattice, &mut system, 1.0);
    assert_eq!(weight(&lattice, SOURCE, inhibitor), 0.2);
    assert_eq!(weight(&lattice, SOURCE, sensor), 0.2);
}

#[test]
fn positive_and_negative_prediction_are_firing_cells_and_learning_can_freeze() {
    for (reward, expected, opposite) in [(1.0, POSITIVE, NEGATIVE), (-1.0, NEGATIVE, POSITIVE)] {
        let (mut lattice, mut system) = circuit(options());
        for _ in 0..12 {
            step(&mut lattice, &mut system, &[SOURCE], &[], true);
            step(&mut lattice, &mut system, &[], &QUIET_MOTORS, true);
            feedback(&mut lattice, &mut system, reward);
            idle(&mut lattice, &mut system);
        }
        step(&mut lattice, &mut system, &[SOURCE], &[], false);
        let fired = step(&mut lattice, &mut system, &[], &QUIET_MOTORS, false);
        assert!(fired.contains(&expected), "reward {reward}");
        assert!(!fired.contains(&opposite), "reward {reward}");
        assert!(reward * system.predicted_reward() > 0.0);
        let components = |lattice: &Lattice| -> Vec<(f64, f64)> {
            lattice.nodes[SOURCE].links.iter().map(|l| (l.labile, l.stable)).collect()
        };
        let weights = components(&lattice);
        assert_eq!(feedback(&mut lattice, &mut system, -reward), 0);
        assert_eq!(weights, components(&lattice));
        let next = lattice.context_clock + 1;
        assert!(system.pending_currents(next).unwrap().is_empty());
    }
}

#[test]
fn teacher_spikes_do_not_become_predictions() {
    let (mut lattice, mut system) = circuit(options());
    step(&mut lattice, &mut system, &[SOURCE], &[], true);
    feedback(&mut lattice, &mut system, 1.0);
    let fired = idle(&mut lattice, &mut system);
    assert!(fired.contains(&POSITIVE));
    assert_eq!(system.predicted_reward(), 0.0);
    assert!(!system.eligibility.contains(&(SOURCE, POSITIVE)));
}

#[test]
fn reward_predictor_reverses_with_changed_outcomes() {
    let (mut lattice, mut system) = circuit(options());
    for reward in [1.0, -1.0] {
        for _ in 0..60 {
            step(&mut lattice, &mut system, &[SOURCE], &[], true);
            step(&mut lattice, &mut system, &[], &QUIET_MOTORS, true);
            feedback(&mut lattice, &mut system, reward);
            idle(&mut lattice, &mut system);
        }
        step(&mut lattice, &mut system, &[SOURCE], &[], false);
        let fired = step(&mut lattice, &mut system, &[], &QUIET_MOTORS, false);
        assert!(fired.contains(&if reward > 0.0 { POSITIVE } else { NEGATIVE }));
        assert!(reward * system.predicted_reward() > 0.0);
    }
}

#[test]
fn independent_critic_clock_discriminates_alternating_cues() {
    let mut lattice = Lattice::new(ContextMode::parse("off").unwrap(), false);
    let source = lattice.add_node(replay_cell((-1, 0), Kind::Credit, vec![])).unwrap();
    let peer = lattice.add_node(replay_cell((-1, 1), Kind::Credit, vec![])).unwrap();
    let mut system = RewardSystem::new(RewardOptions { decay: 0.99, critic_decay: 0.9, ..options() });
    system.attach(&mut lattice).unwrap();
    let (positive, negative) = (system.positive, system.negative);
    for cell in [source, peer] {
        system.register_source(&mut lattice, cell).unwrap();
    }
    for index in 0..128 {
        let (cue, reward) = if index % 2 == 0 { (source, 1.0) } else { (peer, -1.0) };
        step(&mut lattice, &mut system, &[cue], &[], true);
        for _ in 0..8 {
            idle(&mut lattice, &mut system);
        }
        feedback(&mut lattice, &mut system, reward);
        let before_teacher = system.predicted_reward();
        let teacher_fired = idle(&mut lattice, &mut system);
        assert!(teacher_fired.contains(&if reward > 0.0 { positive } else { negative }));
        assert_almost_equal(system.predicted_reward(), before_teacher * system.prediction_decay);
        for _ in 0..31 {
            idle(&mut lattice, &mut system);
        }
    }
    for (cue, expected, other) in [(source, positive, negative), (peer, negative, positive)] {
        let (mut clone, mut critic) = (lattice.clone(), system.clone());
        step(&mut clone, &mut critic, &[cue], &[], false);
        let fired = step(&mut clone, &mut critic, &[], &[], false);
        assert!(fired.contains(&expected));
        assert!(!fired.contains(&other));
        let sign = if expected == positive { 1.0 } else { -1.0 };
        assert!(sign * critic.predicted_reward() > 0.0);
    }
}

#[test]
fn fast_critic_expiry_does_not_remove_slow_actor_pretrace() {
    let (mut lattice, mut system) = circuit(RewardOptions { decay: 0.99, critic_decay: 0.9, ..options() });
    step(&mut lattice, &mut system, &[SOURCE], &[], true);
    for _ in 0..150 {
        step(&mut lattice, &mut system, &[], &QUIET_ALL, true);
    }
    feedback(&mut lattice, &mut system, 0.0);
    step(&mut lattice, &mut system, &[MOTOR], &[(PEER, -2.0), (OTHER_MOTOR, -2.0)], true);
    assert!(system.eligibility.contains(&(SOURCE, MOTOR)));
    let before = weight(&lattice, SOURCE, MOTOR);
    feedback(&mut lattice, &mut system, 1.0);
    assert!(weight(&lattice, SOURCE, MOTOR) > before);
}

#[test]
fn slow_critic_trace_survives_short_actor_pretrace() {
    let (mut lattice, mut system) = circuit(RewardOptions { decay: 0.9, critic_decay: 0.99, ..options() });
    step(&mut lattice, &mut system, &[SOURCE], &[], true);
    for _ in 0..150 {
        step(&mut lattice, &mut system, &[], &QUIET_ALL, true);
    }
    step(&mut lattice, &mut system, &[MOTOR], &[(PEER, -2.0), (OTHER_MOTOR, -2.0)], true);
    assert!(!system.eligibility.contains(&(SOURCE, MOTOR)));
    feedback(&mut lattice, &mut system, 1.0);
    assert!(weight(&lattice, SOURCE, POSITIVE) > 0.0);
}

#[test]
fn short_pairing_window_excludes_stale_presynaptic_spikes() {
    fn tagged_after_gap(pairing_decay: Option<f64>) -> f64 {
        let (mut lattice, mut system) = circuit(RewardOptions { decay: 0.99, critic_decay: 0.9, pairing_decay, ..options() });
        step(&mut lattice, &mut system, &[SOURCE], &[], true);
        for _ in 0..8 {
            step(&mut lattice, &mut system, &[], &QUIET_ALL, true);
        }
        step(&mut lattice, &mut system, &[MOTOR], &[(PEER, -2.0), (OTHER_MOTOR, -2.0)], true);
        tag(&system, (SOURCE, MOTOR)).unwrap_or(0.0)
    }

    assert!(tagged_after_gap(None) > 0.9);
    assert!(tagged_after_gap(Some(0.5)) < 0.01);
}

#[test]
fn short_pairing_keeps_long_tag_lifetime_for_delayed_outcomes() {
    let (mut lattice, mut system) = circuit(short_pairing());
    pair(&mut lattice, &mut system);
    for _ in 0..60 {
        step(&mut lattice, &mut system, &[], &QUIET_ALL, true);
    }
    let before = weight(&lattice, SOURCE, MOTOR);
    feedback(&mut lattice, &mut system, 1.0);
    assert!(weight(&lattice, SOURCE, MOTOR) > before);
    assert_eq!(weight(&lattice, SOURCE, OTHER_MOTOR), 0.3);
}

#[test]
fn outcomes_capture_tags_in_proportion_to_their_magnitude() {
    let (mut lattice, mut system) = circuit(RewardOptions { tag_capture: 1.0, ..short_pairing() });
    pair(&mut lattice, &mut system);
    let edge = (SOURCE, MOTOR);
    let initial = tag(&system, edge).unwrap();
    feedback(&mut lattice, &mut system, 0.0);
    assert_almost_equal(tag(&system, edge).unwrap(), initial);
    feedback(&mut lattice, &mut system, 0.5);
    assert_almost_equal(tag(&system, edge).unwrap(), initial / 2.0);
    let before = weight(&lattice, SOURCE, MOTOR);
    feedback(&mut lattice, &mut system, -1.0);
    assert!(weight(&lattice, SOURCE, MOTOR) < before);
    assert!(!system.eligibility.contains(&edge));
    // A consumed tag is not credited again by a later, unrelated outcome.
    let after = weight(&lattice, SOURCE, MOTOR);
    feedback(&mut lattice, &mut system, 1.0);
    assert_eq!(weight(&lattice, SOURCE, MOTOR), after);
}

#[test]
fn reconsolidation_revises_only_reactivated_consolidated_contacts() {
    fn punished(reconsolidate: bool) -> (Synapse, Synapse) {
        let (mut lattice, mut system) = circuit(RewardOptions { reconsolidate, ..short_pairing() });
        for target in [MOTOR, OTHER_MOTOR] {
            let contact = link_mut(&mut lattice, SOURCE, target);
            contact.labile = 0.1;
            contact.stable = 0.5;
            contact.refresh_weight();
        }
        pair(&mut lattice, &mut system);
        feedback(&mut lattice, &mut system, -1.0);
        (link(&lattice, SOURCE, MOTOR).clone(), link(&lattice, SOURCE, OTHER_MOTOR).clone())
    }

    let (used, unused) = punished(true);
    assert!(used.stable < 0.45);
    assert_eq!(used.weight, used.labile.max(used.stable));
    assert_eq!(unused.stable, 0.5);
    let (legacy_used, _) = punished(false);
    assert_eq!(legacy_used.stable, 0.5);
}

#[test]
fn dendritic_branches_retain_compartments_and_one_frozen_failure_switches_regime() {
    let (mut lattice, mut system) = circuit(RewardOptions {
        dendritic_branches: 2,
        reconsolidate: true,
        ..short_pairing()
    });
    system.regime_belief = vec![1.0, 0.0];
    system.branch_usage = vec![100.0, 1.0];
    {
        let contact = link_mut(&mut lattice, SOURCE, MOTOR);
        contact.labile = 0.1;
        contact.stable = 0.5;
        contact.stable_branches = vec![0.8, 0.25];
        contact.refresh_weight();
    }
    let before = link(&lattice, SOURCE, MOTOR).stable_branches.clone();
    pair(&mut lattice, &mut system);
    feedback(&mut lattice, &mut system, -1.0);
    let (branch_zero_loss, branch_one_loss, weights_before_failure) = {
        let updated = link(&lattice, SOURCE, MOTOR);
        assert!(updated.stable_branches[0] < before[0]);
        assert!(updated.stable_branches[1] < before[1]);
        let branch_zero_loss = before[0] - updated.stable_branches[0];
        let branch_one_loss = before[1] - updated.stable_branches[1];
        assert!(branch_zero_loss > branch_one_loss, "{branch_zero_loss} vs {branch_one_loss}");
        assert!(updated.stable_for_belief(&[1.0, 0.0]) > updated.stable_for_belief(&[0.0, 1.0]));
        (branch_zero_loss, branch_one_loss, (updated.labile, updated.stable_branches.clone()))
    };
    let _ = (branch_zero_loss, branch_one_loss);

    // A frozen, strongly contradicted prediction shifts belief without changing weights.
    system.regime_belief = vec![1.0, 0.0];
    system.learning = false;
    system.prediction = [1.0, 0.0];
    feedback(&mut lattice, &mut system, -1.0);
    assert_eq!(system.last_prediction_error, -2.0);
    assert!(system.regime_belief[1] > system.regime_belief[0]);
    let contact = link(&lattice, SOURCE, MOTOR);
    assert_eq!((contact.labile, contact.stable_branches.clone()), weights_before_failure);
    assert!(contact.stable_for_belief(&system.regime_belief)
        < contact.stable_for_belief(&[1.0, 0.0]));
}

#[test]
fn inhibitory_readout_obeys_dales_law_and_learns_against_punished_actions() {
    let (mut lattice, system) = circuit(RewardOptions { tag_capture: 1.0, ..short_pairing() });
    let mut interneuron = replay_cell((-7, 0), Kind::Interneuron, vec![]);
    interneuron.inhibitory = true;
    let interneuron = lattice.add_node(interneuron).unwrap();
    for motor in [MOTOR, OTHER_MOTOR] {
        lattice.nodes[interneuron].connect_motor(motor);
    }
    // `register_actor_source` is a lattice method that registers with the lattice's reward system.
    lattice.reward = Some(system);
    lattice.register_actor_source(interneuron).unwrap();
    assert!(lattice.register_actor_source(MOTOR).is_err());
    let mut system = lattice.reward.take().unwrap();
    assert!(lattice.nodes[interneuron].link(POSITIVE).is_none());
    for reward in [-1.0, -1.0, 1.0] {
        step(&mut lattice, &mut system, &[SOURCE, interneuron], &[], true);
        step(&mut lattice, &mut system, &[], &[(MOTOR, 2.0), (OTHER_MOTOR, -2.0), (PEER, -2.0)], true);
        let before = weight(&lattice, interneuron, MOTOR);
        feedback(&mut lattice, &mut system, reward);
        let after = weight(&lattice, interneuron, MOTOR);
        assert!(after <= 0.0);
        if reward < 0.0 {
            assert!(after < before);
        } else {
            assert!(after > before);
        }
    }
    assert_eq!(weight(&lattice, interneuron, OTHER_MOTOR), 0.0);
}

#[test]
fn alarm_amplifies_only_unexpected_punishment_and_is_transient() {
    fn change(alarm_gain: f64, reward: f64, alarm: f64) -> (f64, Lattice, RewardSystem) {
        let (mut lattice, mut system) = circuit(RewardOptions { alarm_gain, ..short_pairing() });
        system.alarm = alarm;
        pair(&mut lattice, &mut system);
        let before = weight(&lattice, SOURCE, MOTOR);
        feedback(&mut lattice, &mut system, reward);
        (weight(&lattice, SOURCE, MOTOR) - before, lattice, system)
    }

    let (plain, _, _) = change(0.0, -1.0, 0.0);
    let (alarmed, mut lattice, mut system) = change(2.0, -1.0, 0.5);
    assert!(alarmed < plain);
    assert!(system.alarm > 0.5);
    assert_almost_equal(change(2.0, 1.0, 0.5).0, change(0.0, 1.0, 0.0).0);
    system.reset_activity(&mut lattice);
    assert_eq!(system.alarm, 0.0);
}

#[test]
fn fast_component_follows_recent_outcomes_and_decays_only_while_learning() {
    let (mut lattice, mut system) = circuit(RewardOptions { fast_gain: 10.0, ..short_pairing() });
    let slow_before = {
        let contact = link(&lattice, SOURCE, MOTOR);
        contact.labile.max(contact.stable)
    };
    pair(&mut lattice, &mut system);
    feedback(&mut lattice, &mut system, -1.0);
    let contact = link(&lattice, SOURCE, MOTOR);
    assert!(contact.fast < 0.0);
    assert_almost_equal(contact.weight, (contact.labile.max(contact.stable) + contact.fast).max(0.0));
    assert!(contact.weight < slow_before);
    let fast = contact.fast;
    step(&mut lattice, &mut system, &[], &[], false);
    assert_eq!(link(&lattice, SOURCE, MOTOR).fast, fast);
    for _ in 0..10 {
        step(&mut lattice, &mut system, &[], &QUIET_ALL, true);
    }
    assert!(link(&lattice, SOURCE, MOTOR).fast > fast);
    assert_eq!(link(&lattice, SOURCE, PEER).fast, 0.0);
    system.reset_activity(&mut lattice);
    let contact = link(&lattice, SOURCE, MOTOR);
    assert_eq!(contact.fast, 0.0);
    assert_eq!(contact.weight, contact.labile.max(contact.stable));
}

#[test]
fn volatility_gated_fast_memory_is_quiet_without_surprise() {
    fn fast_after(volatility: f64) -> f64 {
        let (mut lattice, mut system) =
            circuit(RewardOptions { fast_gain: 10.0, fast_volatility: true, ..short_pairing() });
        system.surprise_fast = volatility;
        system.surprise_slow = 0.0;
        pair(&mut lattice, &mut system);
        feedback(&mut lattice, &mut system, -1.0);
        link(&lattice, SOURCE, MOTOR).fast
    }

    let (quiet, alarmed) = (fast_after(0.0), fast_after(1.0));
    assert!(alarmed < quiet);
    assert!(alarmed.abs() > 0.0);
}

/// The Python test read the private `_reliability` directly; the Rust
/// reliability is private, so this port checks the same property through its
/// only effect: the attention-weighted share of an outcome given to each
/// equally tagged motor contact.
#[test]
fn attention_favours_contacts_with_consistent_outcomes() {
    let (mut lattice, mut system) = circuit(RewardOptions { attention: true, ..options() });
    lattice.nodes[PEER].neighbours.push(MOTOR);
    lattice.nodes[PEER].forge_link(MOTOR, 0.3, true).unwrap();
    let (steady, conflicting) = ((SOURCE, MOTOR), (PEER, MOTOR));
    for index in 0..40 {
        let (mean, square) = system.outcome_stats.get(&steady).copied().unwrap_or((0.0, 0.0));
        system.outcome_stats.insert(steady, (mean + 0.05 * (1.0 - mean), square + 0.05 * (1.0 - square)));
        let outcome = if index % 2 == 1 { 1.0 } else { -1.0 };
        let (mean, square) = system.outcome_stats.get(&conflicting).copied().unwrap_or((0.0, 0.0));
        system.outcome_stats.insert(conflicting, (mean + 0.05 * (outcome - mean), square + 0.05 * (1.0 - square)));
    }
    step(&mut lattice, &mut system, &[SOURCE, PEER], &[], true);
    step(&mut lattice, &mut system, &[], &[(OTHER_MOTOR, -2.0)], true);
    assert_eq!(tag(&system, steady), Some(1.0));
    assert_eq!(tag(&system, conflicting), Some(1.0));
    let before = (weight(&lattice, SOURCE, MOTOR), weight(&lattice, PEER, MOTOR));
    feedback(&mut lattice, &mut system, 1.0);
    let steady_change = weight(&lattice, SOURCE, MOTOR) - before.0;
    let conflicting_change = weight(&lattice, PEER, MOTOR) - before.1;
    assert!(conflicting_change > 0.0);
    assert!(steady_change > 2.0 * conflicting_change);
    // A full tag and a unit prediction error credit `rate * reliability`.
    assert!(conflicting_change < 0.3 * system.rate);

    // A contact without outcome statistics keeps full reliability.
    let unattended = |attention: bool| {
        let (mut lattice, mut system) = circuit(RewardOptions { attention, ..options() });
        pair(&mut lattice, &mut system);
        let before = weight(&lattice, SOURCE, MOTOR);
        feedback(&mut lattice, &mut system, 1.0);
        weight(&lattice, SOURCE, MOTOR) - before
    };
    assert_eq!(unattended(true), unattended(false));
}

#[test]
fn fast_consolidation_moves_fast_memory_only_for_registered_sources() {
    let (mut lattice, mut system) =
        circuit(RewardOptions { fast_gain: 10.0, fast_consolidation: 0.5, ..short_pairing() });
    system.consolidating_sources.insert(SOURCE);
    let labile_before = link(&lattice, SOURCE, MOTOR).labile;
    pair(&mut lattice, &mut system);
    feedback(&mut lattice, &mut system, 1.0);
    let contact = link(&lattice, SOURCE, MOTOR);
    assert!(contact.fast > 0.0);
    assert!(contact.labile - labile_before > system.rate * 0.1);
}

#[test]
fn failure_brake_preserves_fast_credit_and_consolidation() {
    let (mut lattice, mut system) =
        circuit(RewardOptions { fast_gain: 10.0, fast_consolidation: 0.5, ..short_pairing() });
    system.consolidating_sources.insert(SOURCE);
    pair(&mut lattice, &mut system);
    feedback(&mut lattice, &mut system, 1.0);
    let mut control_lattice = lattice.clone();
    let mut control_system = system.clone();
    let components = |lattice: &Lattice| {
        let contact = link(lattice, SOURCE, MOTOR);
        (contact.fast, contact.labile, contact.stable, contact.weight)
    };
    let before = components(&lattice);
    assert!(before.0 > 0.0);
    system.update_failure_brake(&mut lattice, &[SOURCE], MOTOR, Some(4.0));
    assert_eq!(components(&lattice), before);
    assert_eq!(link(&lattice, SOURCE, MOTOR).failure_brake, 4.0);

    feedback(&mut lattice, &mut system, -1.0);
    feedback(&mut control_lattice, &mut control_system, -1.0);
    let learned = components(&lattice);
    assert_ne!(learned, before);
    assert_eq!(learned, components(&control_lattice));
    assert_eq!(link(&lattice, SOURCE, MOTOR).failure_brake, 4.0);

    step(&mut lattice, &mut system, &[], &[], false);
    assert_eq!(components(&lattice), learned);
    assert_almost_equal(link(&lattice, SOURCE, MOTOR).failure_brake, 4.0 * system.fast_decay);

    system.update_failure_brake(&mut lattice, &[SOURCE], MOTOR, None);
    assert_eq!(components(&lattice), learned);
    assert_eq!(link(&lattice, SOURCE, MOTOR).failure_brake, 0.0);
    assert!(system.braked_links.is_empty());
}

#[test]
fn brake_weakens_inhibitory_motor_contact_without_flipping_polarity() {
    let (mut lattice, mut system) = circuit(options());
    lattice.motors.insert(MOTOR);
    lattice.nodes[PEER].connect_motor(MOTOR);
    let contact = link_mut(&mut lattice, PEER, MOTOR);
    contact.labile = 0.3;
    contact.refresh_weight();
    assert_almost_equal(lattice.effective_weight(PEER, MOTOR), -0.3);
    system.update_failure_brake(&mut lattice, &[PEER], MOTOR, Some(0.1));
    assert_almost_equal(lattice.effective_weight(PEER, MOTOR), -0.2);
    system.update_failure_brake(&mut lattice, &[PEER], MOTOR, Some(4.0));
    assert_eq!(lattice.effective_weight(PEER, MOTOR), 0.0);
    assert_eq!(link(&lattice, PEER, MOTOR).weight, -0.3);
}

#[test]
fn td_bootstrap_chains_values_and_outcomes_close_the_chain() {
    let (mut lattice, mut system) = circuit(RewardOptions { td: true, td_discount: 1.0, ..short_pairing() });
    link_mut(&mut lattice, PEER, POSITIVE).weight = 0.6;
    step(&mut lattice, &mut system, &[SOURCE], &[], true);
    let tick = lattice.context_clock;
    system.bootstrap(&mut lattice, tick, &[SOURCE], 0.0, true, 0.0, &[]).unwrap();
    assert_eq!(system.td_value, Some(0.0));
    step(&mut lattice, &mut system, &[], &[(MOTOR, 2.0), (OTHER_MOTOR, -2.0), (PEER, -2.0)], true);
    let before = weight(&lattice, SOURCE, MOTOR);
    let tick = lattice.context_clock;
    system.bootstrap(&mut lattice, tick, &[PEER], 0.0, true, 0.0, &[]).unwrap();
    assert_almost_equal(system.last_td_error, 0.6);
    assert!(weight(&lattice, SOURCE, MOTOR) > before);
    feedback(&mut lattice, &mut system, 0.0);
    assert_almost_equal(system.last_prediction_error, -0.6);
    assert_eq!(system.td_value, None);
    system.bootstrap(&mut lattice, tick, &[PEER], 0.3, true, 0.0, &[]).unwrap();
    assert_eq!(system.td_updates, 1);
    system.reset_activity(&mut lattice);
    assert_eq!(system.td_value, None);
}

/// The Python test called the private `_frustrate` directly. Rust frustrates
/// decision contacts only through `bootstrap`; with no value sources (value 0)
/// after a priming bootstrap, the TD error equals the intrinsic reward, so
/// `frustrate(edges, error, tick)` is exercised exactly as before.
#[test]
fn frustration_suppresses_contacts_that_fall_short_of_their_expectation() {
    let (mut lattice, mut system) =
        circuit(RewardOptions { td: true, frustration_gain: 1.0, frustration_decay: 0.5, ..options() });
    let edge = (SOURCE, MOTOR);
    idle(&mut lattice, &mut system);
    system.bootstrap(&mut lattice, 0, &[], 0.0, false, 0.0, &[]).unwrap();
    let frustrate = |lattice: &mut Lattice, system: &mut RewardSystem, error: f64, tick: i64| {
        system.bootstrap(lattice, tick, &[], error, false, 0.0, &[edge]).unwrap();
        assert_eq!(system.last_td_error, error);
        system.last_shortfall
    };
    assert_eq!(frustrate(&mut lattice, &mut system, 0.0, 0), 0.0);
    assert!(!system.frustration.contains_key(&edge));
    for tick in 1..30 {
        frustrate(&mut lattice, &mut system, 1.0, tick);
    }
    let shortfall = frustrate(&mut lattice, &mut system, 0.0, 30);
    assert!(shortfall > 0.9);
    assert!(system.suppression(edge, 30) > 0.8);
    assert!(system.suppression(edge, 32) < system.suppression(edge, 30) * 0.3);
    let decayed = system.suppression(edge, 33);
    frustrate(&mut lattice, &mut system, 1.0, 33);
    assert!(system.suppression(edge, 33) < decayed);
    system.reset_activity(&mut lattice);
    assert_eq!(system.suppression(edge, 33), 0.0);
}

#[test]
fn pairing_decay_defaults_to_decay() {
    let (_, system) = circuit(RewardOptions { decay: 0.99, critic_decay: 0.99, ..options() });
    assert_eq!(system.pairing_decay, system.decay);
}

#[test]
fn dendritic_competence_gates_learning_but_not_frozen_regime_switches() {
    let (mut lattice, mut system) = circuit(RewardOptions {
        dendritic_branches: 2,
        dendritic_competence_threshold: 0.20,
        ..options()
    });
    system.learning = true;
    system.branch_usage[0] = 1.0;
    pair(&mut lattice, &mut system);
    {
        let contact = link_mut(&mut lattice, SOURCE, MOTOR);
        contact.stable = 0.4;
        contact.labile = 0.4;
        contact.stable_branches = vec![0.4, 0.0];
        contact.refresh_weight();
    }
    system.prediction = [1.0, 0.0];
    feedback(&mut lattice, &mut system, 0.0);
    assert!(system.last_prediction_error < -0.35);
    assert_eq!(system.regime_belief, vec![1.0, 0.0]);
    assert!(system.global_competence < 0.20);

    for _ in 0..12 {
        feedback(&mut lattice, &mut system, 1.0);
    }
    assert!(system.global_competence >= 0.20, "{}", system.global_competence);
    system.prediction = [1.0, 0.0];
    feedback(&mut lattice, &mut system, 0.0);
    assert!(system.last_prediction_error < -0.35);
    assert!(system.regime_belief[1] > 0.0);
    assert!(system.branch_usage[0] > 0.0, "the established regime stays recallable");
    let branch_zero_stable = link(&lattice, SOURCE, MOTOR).stable_branches[0];
    assert!(branch_zero_stable > 0.0);

    system.observe_regime_stall(&mut lattice, false);
    assert!(system.regime_belief[1] > system.regime_belief[0]);
    assert!(system.branch_usage[0] > 0.0);
    assert_eq!(link(&lattice, SOURCE, MOTOR).stable_branches[0], branch_zero_stable);
}

#[test]
fn dendritic_competence_gate_keeps_single_branch_behavior_unchanged() {
    let (mut baseline_lattice, mut baseline_system) = circuit(options());
    let (mut gated_lattice, mut gated_system) = circuit(RewardOptions {
        dendritic_competence_threshold: 0.20,
        ..options()
    });
    baseline_system.learning = true;
    gated_system.learning = true;
    baseline_system.prediction = [1.0, 0.0];
    gated_system.prediction = [1.0, 0.0];
    feedback(&mut baseline_lattice, &mut baseline_system, 0.0);
    feedback(&mut gated_lattice, &mut gated_system, 0.0);
    baseline_system.observe_regime_stall(&mut baseline_lattice, true);
    gated_system.observe_regime_stall(&mut gated_lattice, true);
    assert_eq!(baseline_system.regime_belief, vec![1.0]);
    assert_eq!(gated_system.regime_belief, vec![1.0]);
    assert_eq!(baseline_system.branch_usage.len(), 1);
    assert_eq!(format!("{:?}", baseline_lattice.nodes), format!("{:?}", gated_lattice.nodes));
    assert_eq!(baseline_system.global_competence, gated_system.global_competence);
    assert_eq!(baseline_system.last_prediction_error, gated_system.last_prediction_error);
}

#[test]
fn branch_readouts_follow_belief_and_consolidation_stays_in_its_branch() {
    let (mut lattice, mut system) = circuit(RewardOptions { dendritic_branches: 2, ..options() });
    system.branch_usage = vec![100.0, 1.0];
    pair(&mut lattice, &mut system);
    {
        let contact = link_mut(&mut lattice, SOURCE, MOTOR);
        contact.labile = 0.0;
        contact.stable = 0.55;
        contact.stable_branches = vec![0.55, 0.0];
        contact.refresh_weight();
    }

    // A strongly contradicted frozen prediction moves belief; tagged scalars follow it.
    system.learning = false;
    system.prediction = [1.0, 0.0];
    feedback(&mut lattice, &mut system, -1.0);
    assert!(system.regime_belief[1] > 0.5, "{:?}", system.regime_belief);
    let contact = link(&lattice, SOURCE, MOTOR);
    assert_almost_equal(contact.stable, contact.stable_for_belief(&system.regime_belief));
    assert_almost_equal(contact.weight, contact.stable);

    system.regime_belief = vec![0.0, 1.0];
    system.sync_branch_readouts(&mut lattice);
    let contact = link(&lattice, SOURCE, MOTOR);
    assert_eq!((contact.stable, contact.weight), (0.0, 0.0));

    link_mut(&mut lattice, SOURCE, MOTOR).labile = 0.4;
    lattice.reward = Some(system);
    assert!(lattice.consolidate_reward_contact(SOURCE, MOTOR));
    let contact = link(&lattice, SOURCE, MOTOR);
    assert_eq!(contact.stable_branches[0], 0.55);
    assert_almost_equal(contact.stable_branches[1], 0.18);
    assert_almost_equal(contact.stable, 0.18);
    assert_almost_equal(contact.weight, 0.4);
    assert!(lattice.consolidate_reward_contact(SOURCE, MOTOR));
    let contact = link(&lattice, SOURCE, MOTOR);
    assert_eq!(contact.stable_branches[0], 0.55);
    assert_almost_equal(contact.stable_branches[1], 0.18 + 0.45 * 0.22);
}

#[test]
fn fresh_contacts_do_not_recruit_a_regime_despite_high_competence() {
    let (mut lattice, mut system) = circuit(RewardOptions {
        dendritic_branches: 2,
        dendritic_competence_threshold: 0.20,
        ..options()
    });
    system.learning = true;
    system.global_competence = 0.80;
    pair(&mut lattice, &mut system);
    assert!(tag(&system, (SOURCE, MOTOR)).is_some());
    assert_eq!(link(&lattice, SOURCE, MOTOR).stable_for_belief(&system.regime_belief), 0.0);
    system.prediction = [1.0, 0.0];
    feedback(&mut lattice, &mut system, 0.0);
    assert!(system.last_prediction_error < -0.35);
    system.observe_regime_stall(&mut lattice, true);
    assert_eq!(system.regime_belief, vec![1.0, 0.0]);
    assert_eq!(system.branch_usage[1], 0.0);
    assert!(system.global_competence >= 0.20);

    {
        let contact = link_mut(&mut lattice, SOURCE, MOTOR);
        contact.stable_branches = vec![0.30, 0.0];
        contact.stable = 0.30;
        contact.refresh_weight();
    }
    system.prediction = [1.0, 0.0];
    feedback(&mut lattice, &mut system, 0.0);
    assert!(system.regime_belief[1] > 0.0);
    assert!(system.branch_usage[1] > 0.0);
}

#[test]
fn negative_replay_contact_is_not_modified() {
    let (mut lattice, mut system) = circuit(options());
    let contact = link_mut(&mut lattice, SOURCE, MOTOR);
    contact.weight = -0.3;
    contact.labile = -0.3;
    step(&mut lattice, &mut system, &[SOURCE], &[], true);
    step(&mut lattice, &mut system, &[], &[(MOTOR, 2.0)], true);
    feedback(&mut lattice, &mut system, 1.0);
    assert_eq!(weight(&lattice, SOURCE, MOTOR), -0.3);
    assert!(!system.eligibility.contains(&(SOURCE, MOTOR)));
}

#[test]
fn removed_contact_is_safe_at_tick_and_feedback() {
    let (mut lattice, mut system) = circuit(options());
    pair(&mut lattice, &mut system);
    feedback(&mut lattice, &mut system, 1.0);
    let edge = (SOURCE, PEER);
    assert!(system.eligibility.contains(&edge));
    assert!(lattice.reward_dirty.contains(&edge));
    lattice.nodes[SOURCE].links.retain(|l| l.target != PEER);
    step(&mut lattice, &mut system, &[SOURCE, PEER], &[], true);
    feedback(&mut lattice, &mut system, 1.0);
    assert!(!system.eligibility.contains(&edge));
    assert!(!lattice.reward_dirty.contains(&edge));
    assert!(!lattice.nodes[SOURCE].association_dirty.contains(&PEER));
}

#[test]
fn ablation_can_discard_shared_dirty_before_feedback_or_sleep() {
    let (mut lattice, mut system) = circuit(options());
    pair(&mut lattice, &mut system);
    feedback(&mut lattice, &mut system, 1.0);
    let edge = (SOURCE, PEER);
    assert!(system.discard_removed_contacts(&mut lattice, &[edge]).is_err());
    assert!(lattice.reward_dirty.contains(&edge));
    lattice.nodes[SOURCE].links.retain(|l| l.target != PEER);
    system.discard_removed_contacts(&mut lattice, &[edge]).unwrap();
    assert!(!system.eligibility.contains(&edge));
    assert!(!lattice.reward_dirty.contains(&edge));
    assert!(!lattice.nodes[SOURCE].association_dirty.contains(&PEER));
}

#[test]
fn explicit_activity_lesion_preserves_weights_and_counters() {
    let (mut lattice, mut system) = circuit(options());
    pair(&mut lattice, &mut system);
    step(&mut lattice, &mut system, &[POSITIVE], &[], true);
    assert!(system.predicted_reward() > 0.0);
    feedback(&mut lattice, &mut system, 1.0);
    let snapshot = |lattice: &Lattice| -> Vec<(Id, Id, f64, f64, f64, i64)> {
        lattice
            .nodes
            .iter()
            .enumerate()
            .flat_map(|(source, node)| {
                node.links.iter().map(move |l| (source, l.target, l.weight, l.labile, l.stable, l.contradictions))
            })
            .collect()
    };
    let counters = |system: &RewardSystem| {
        (system.feedback_count, system.reward_updates, system.critic_updates, system.last_prediction_error)
    };
    let weights = snapshot(&lattice);
    let before = counters(&system);
    let dirty_before = lattice.reward_dirty.clone();
    lattice.reset_activity();
    system.reset_activity(&mut lattice);
    assert_eq!(system.predicted_reward(), 0.0);
    assert!(system.eligibility.is_empty());
    let next = lattice.context_clock + 1;
    assert!(system.pending_currents(next).unwrap().is_empty());
    assert_eq!(before, counters(&system));
    assert_eq!(dirty_before, lattice.reward_dirty);
    assert_eq!(weights, snapshot(&lattice));
    step(&mut lattice, &mut system, &[MOTOR], &[], true);
    assert_eq!(feedback(&mut lattice, &mut system, 1.0), 0);
}

#[test]
fn target_normalization_limits_shared_updates() {
    let (mut lattice, mut system) = circuit(options());
    lattice.nodes[PEER].neighbours.push(MOTOR);
    lattice.nodes[PEER].forge_link(MOTOR, 0.3, true).unwrap();
    step(&mut lattice, &mut system, &[SOURCE, PEER], &[], true);
    step(&mut lattice, &mut system, &[], &[(OTHER_MOTOR, -2.0)], true);
    let total = |lattice: &Lattice| weight(lattice, SOURCE, MOTOR) + weight(lattice, PEER, MOTOR);
    let before = total(&lattice);
    feedback(&mut lattice, &mut system, 1.0);
    assert_almost_equal(total(&lattice) - before, system.rate);
}

#[test]
fn invalid_feedback_and_time_leave_weights_unchanged() {
    let (mut lattice, mut system) = circuit(options());
    pair(&mut lattice, &mut system);
    let before = weight(&lattice, SOURCE, MOTOR);
    let clock = lattice.context_clock;
    for reward in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1.01, -1.01] {
        assert!(system.feedback(&mut lattice, reward, clock, true).is_err(), "reward {reward}");
    }
    assert!(system.feedback(&mut lattice, 1.0, clock - 1, true).is_err());
    assert!(system.observe_tick(&mut lattice, &[], clock, true).is_err());
    assert_eq!(weight(&lattice, SOURCE, MOTOR), before);
}

fn soft_options(release: bool) -> RewardOptions {
    RewardOptions {
        synaptic_inertia: 512.0,
        synaptic_asymmetry: true,
        synaptic_soft_bounds: true,
        synaptic_error_release: release,
        ..options()
    }
}

#[test]
fn soft_potentiation_uses_headroom_and_capture_requires_a_strong_tag() {
    for (initial, headroom, tag) in [(0.3, 1.0 - 0.3 / 0.65, 1.0), (0.64, 1.0 - 0.64 / 0.65, 0.5)] {
        let (mut lattice, mut system) = circuit(soft_options(false));
        let contact = link_mut(&mut lattice, SOURCE, MOTOR);
        contact.labile = initial;
        contact.stable = initial;
        contact.refresh_weight();
        system.learning = true;
        system.eligibility.insert((SOURCE, MOTOR), (tag, 0));
        system.feedback(&mut lattice, 1.0, 0, true).unwrap();
        let contact = link_mut(&mut lattice, SOURCE, MOTOR);
        let expected = initial + 0.1 * tag * headroom;
        assert_almost_equal(contact.labile, expected);
        assert_eq!(contact.stable, initial);
        contact.resolve_labile();
        if tag > 0.5 {
            assert!(contact.stable > initial);
        } else {
            assert_eq!(contact.stable, initial);
            assert_almost_equal(contact.labile, expected + 0.1 * (initial - expected));
        }
    }
}

#[test]
fn soft_release_requires_both_matching_context_and_active_eligibility() {
    let (mut lattice, mut system) = circuit(soft_options(true));
    let original = vec![(0, 1), (0, 2), (0, 3)];
    let novel = vec![(0, 1), (0, 2), (0, 4)];
    system.learning = true;
    system.observe_sensory_pattern(original.clone());
    system.eligibility.insert((SOURCE, MOTOR), (1.0, 0));
    system.feedback(&mut lattice, 1.0, 0, true).unwrap();
    let contact = link_mut(&mut lattice, SOURCE, MOTOR);
    contact.resolve_labile();
    let stable = contact.stable;
    assert!(stable > 0.0);
    contact.labile = stable;
    contact.refresh_weight();

    system.observe_sensory_pattern(novel);
    system.feedback(&mut lattice, -1.0, 0, true).unwrap();
    let contact = link(&lattice, SOURCE, MOTOR);
    assert_eq!(contact.stable, stable);
    assert_almost_equal(contact.labile, stable - 0.1 / (1.0 + 512.0 * stable));
    assert_eq!(system.context_release_blocks, 1);

    system.observe_sensory_pattern(original);
    system.eligibility.insert((SOURCE, MOTOR), (0.25, 0));
    system.feedback(&mut lattice, -1.0, 0, true).unwrap();
    assert_eq!(link(&lattice, SOURCE, MOTOR).stable, stable);
    assert_eq!(system.context_releases, 0);

    system.eligibility.insert((SOURCE, MOTOR), (1.0, 0));
    system.feedback(&mut lattice, -1.0, 0, true).unwrap();
    assert!(link(&lattice, SOURCE, MOTOR).stable < stable);
    assert_eq!(system.context_releases, 1);
}

#[test]
fn soft_synaptic_weights_stay_finite_at_extreme_prediction_errors() {
    let (mut lattice, mut system) = circuit(RewardOptions {
        alarm_gain: f64::MAX,
        fast_gain: f64::MAX,
        synaptic_inertia: f64::MAX,
        ..soft_options(true)
    });
    system.learning = true;
    system.observe_sensory_pattern(vec![(0, 1)]);
    for (reward, prediction) in [(1.0, [0.0, f64::MAX]), (-1.0, [f64::MAX, 0.0])] {
        system.prediction = prediction;
        system.eligibility.insert((SOURCE, MOTOR), (1.0, 0));
        system.feedback(&mut lattice, reward, 0, true).unwrap();
        let contact = link_mut(&mut lattice, SOURCE, MOTOR);
        contact.resolve_labile();
        for value in [contact.labile, contact.stable, contact.fast, contact.weight] {
            assert!(value.is_finite());
            assert!(value.abs() <= spikebrain_engine::node::LABILE_LIMIT);
        }
    }
    for invalid_reward in [f64::MAX, f64::INFINITY, f64::NAN] {
        assert!(system.feedback(&mut lattice, invalid_reward, 0, true).is_err());
    }
}

#[test]
fn uncertainty_pause_protects_stable_reward_weights_while_labile_learning_continues() {
    let (mut lattice, mut system) = circuit(RewardOptions {
        uncertainty_pause: true,
        reconsolidate: true,
        synaptic_inertia: 512.0,
        ..short_pairing()
    });
    let contact = link_mut(&mut lattice, SOURCE, MOTOR);
    contact.stable = 0.4;
    contact.labile = 0.4;
    contact.refresh_weight();
    system.learning = true;
    system.eligibility.insert((SOURCE, MOTOR), (1.0, 0));
    system.feedback(&mut lattice, -1.0, 0, true).unwrap();
    assert!(system.stable_writes_paused);
    assert_eq!(system.paused_outcomes, 1);
    let contact = link_mut(&mut lattice, SOURCE, MOTOR);
    assert_eq!(contact.stable, 0.4);
    assert!(contact.labile < 0.4);
    contact.labile = 0.6;
    lattice.reward = Some(system);
    assert!(!lattice.consolidate_reward_contact(SOURCE, MOTOR));
    assert!(lattice.reward_dirty.contains(&(SOURCE, MOTOR)));
    assert_eq!(link(&lattice, SOURCE, MOTOR).stable, 0.4);

    let mut system = lattice.reward.take().unwrap();
    for tick in 1..=128 {
        system.feedback(&mut lattice, 0.0, tick, true).unwrap();
    }
    assert!(!system.stable_writes_paused);
    lattice.reward = Some(system);
    assert!(lattice.consolidate_reward_contact(SOURCE, MOTOR));
    assert!(link(&lattice, SOURCE, MOTOR).stable > 0.4);
}
