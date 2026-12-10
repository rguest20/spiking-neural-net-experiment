//! Transient failed-action depression on motor contacts.

mod common;

use common::{features, td_config};
use spikebrain_engine::brain::Brain;
use spikebrain_engine::node::Id;

fn relay(brain: &Brain, feature: &str) -> Id {
    let receptor = brain.receptors[&(0, vec![feature.to_owned()])];
    brain.lattice.nodes[receptor].neighbours[0]
}

fn set_weight(brain: &mut Brain, source: Id, target: Id, value: f64) {
    let link = brain.lattice.nodes[source].link_mut(target).unwrap();
    link.labile = value;
    link.stable = value;
    link.refresh_weight();
}

fn long_term_weights(brain: &Brain) -> Vec<(u64, u64)> {
    brain
        .lattice
        .nodes
        .iter()
        .flat_map(|node| &node.links)
        .map(|link| (link.labile.to_bits(), link.stable.to_bits()))
        .collect()
}

fn setup() -> Brain {
    let mut config = td_config(31);
    config.menus = vec![2];
    config.systems = vec!["reward".into()];
    config.inhibitory_readout = false;
    config.sensory_memory = 0;
    config.conjunctions = false;
    config.failed_action_brake = 3.5;
    let mut brain = Brain::new(config).unwrap();
    brain
        .encode(
            &features(&["core", "different", "clutter:a", "clutter:b"]),
            0,
            true,
        )
        .unwrap();
    let motors = brain.controllers[0].clone();
    for feature in ["core", "different"] {
        let source = relay(&brain, feature);
        set_weight(&mut brain, source, motors[0], 0.55);
        set_weight(&mut brain, source, motors[1], 0.35);
    }
    // Keep the always-active bias out of the distinct-state control.
    let bias_receptor = brain.receptors[&(0, Vec::new())];
    let bias = brain.lattice.nodes[bias_receptor].neighbours[0];
    for motor in motors {
        brain.lattice.nodes[bias].link_mut(motor).unwrap().plastic = false;
    }
    brain
}

#[test]
fn slow_failure_trace_survives_an_episode_and_boundaries_clear_only_brakes() {
    let mut brain = setup();
    brain.lattice.reward.as_mut().unwrap().failure_fast_decay = Some(0.985);
    brain.choose(&features(&["core"]), 0, false).unwrap();
    brain.feedback(-1.0, false).unwrap();
    let sum = |brain: &Brain| brain.lattice.nodes.iter().flat_map(|node| &node.links)
        .map(|link| link.failure_brake).sum::<f64>();
    let initial = sum(&brain);
    assert!(initial > 0.0);
    brain.advance(96, false).unwrap();
    assert!(sum(&brain) > initial * 0.20, "0.985 decay should retain a substantial 32-turn trace");
    let weights = long_term_weights(&brain);
    let spikes = brain.lattice.spikes.clone();
    let clock = brain.lattice.context_clock;
    brain.start_episode();
    assert_eq!(sum(&brain), 0.0);
    assert_eq!(long_term_weights(&brain), weights);
    assert_eq!(brain.lattice.spikes, spikes);
    assert_eq!(brain.lattice.context_clock, clock);
}

#[test]
fn positive_reward_reset_is_opt_in_and_clears_all_failed_plans() {
    for enabled in [false, true] {
        let mut brain = setup();
        brain.failed_action_clear_on_reward = enabled;
        brain.choose(&features(&["core"]), 0, false).unwrap();
        let mut system = brain.lattice.reward.take().unwrap();
        for motor in brain.controllers[0].clone() {
            system.update_failure_brake(&mut brain.lattice, &brain.last_decision_sources, motor, Some(1.0));
        }
        brain.lattice.reward = Some(system);
        brain.feedback(1.0, false).unwrap();
        let remaining: f64 = brain.lattice.nodes.iter().flat_map(|node| &node.links)
            .map(|link| link.failure_brake).sum();
        assert_eq!(remaining == 0.0, enabled);
    }
}

#[test]
fn terminal_outcome_clears_brakes_when_enabled_but_neutral_feedback_does_not() {
    let seed_brakes = |brain: &mut Brain| {
        let sources = brain.last_decision_sources.clone();
        let motors = brain.controllers[0].clone();
        let mut system = brain.lattice.reward.take().unwrap();
        for motor in motors {
            system.update_failure_brake(
                &mut brain.lattice,
                &sources,
                motor,
                Some(1.0),
            );
        }
        brain.lattice.reward = Some(system);
    };
    let brake_sum = |brain: &Brain| {
        brain.lattice.nodes.iter().flat_map(|node| &node.links)
            .map(|link| link.failure_brake).sum::<f64>()
    };

    let mut terminal = setup();
    terminal.failed_action_clear_on_reward = true;
    terminal.choose(&features(&["core"]), 0, false).unwrap();
    seed_brakes(&mut terminal);
    assert!(brake_sum(&terminal) > 0.0);
    terminal.feedback(-1.0, true).unwrap();
    assert_eq!(brake_sum(&terminal), 0.0);
    assert!(terminal.lattice.reward.as_ref().unwrap().braked_links.is_empty());

    let mut neutral = setup();
    neutral.failed_action_clear_on_reward = true;
    neutral.choose(&features(&["core"]), 0, false).unwrap();
    seed_brakes(&mut neutral);
    let before = brake_sum(&neutral);
    neutral.feedback(0.0, false).unwrap();
    assert_eq!(brake_sum(&neutral), before);
    assert!(!neutral.lattice.reward.as_ref().unwrap().braked_links.is_empty());

    let mut opt_out = setup();
    opt_out.choose(&features(&["core"]), 0, false).unwrap();
    seed_brakes(&mut opt_out);
    opt_out.feedback(-1.0, true).unwrap();
    assert!(brake_sum(&opt_out) > 0.0);
    assert!(!opt_out.lattice.reward.as_ref().unwrap().braked_links.is_empty());
}

#[test]
fn endogenous_segmentation_ignores_external_terminal_and_uses_outcome_or_scene_change() {
    let seed_brakes = |brain: &mut Brain| {
        let sources = brain.last_decision_sources.clone();
        let motors = brain.controllers[0].clone();
        let mut system = brain.lattice.reward.take().unwrap();
        for motor in motors {
            system.update_failure_brake(&mut brain.lattice, &sources, motor, Some(1.0));
        }
        brain.lattice.reward = Some(system);
    };
    let brake_sum = |brain: &Brain| {
        brain.lattice.nodes.iter().flat_map(|node| &node.links)
            .map(|link| link.failure_brake).sum::<f64>()
    };

    let mut ignored_terminal = setup();
    ignored_terminal.ignore_terminal_flag = true;
    ignored_terminal.choose(&features(&["core"]), 0, false).unwrap();
    seed_brakes(&mut ignored_terminal);
    let td_before = ignored_terminal.lattice.reward.as_ref().unwrap().td_value;
    assert!(td_before.is_some());
    let brakes_before = brake_sum(&ignored_terminal);
    ignored_terminal.feedback(0.0, true).unwrap();
    assert_eq!(ignored_terminal.lattice.reward.as_ref().unwrap().td_value, td_before);
    assert_eq!(brake_sum(&ignored_terminal), brakes_before);
    assert_eq!(ignored_terminal.endogenous_boundaries, 0);

    let mut outcome = setup();
    outcome.ignore_terminal_flag = true;
    outcome.choose(&features(&["core"]), 0, false).unwrap();
    seed_brakes(&mut outcome);
    outcome.feedback(-1.0, false).unwrap();
    assert_eq!(outcome.endogenous_boundaries, 1);
    assert!(outcome.lattice.reward.as_ref().unwrap().td_value.is_none());
    assert_eq!(brake_sum(&outcome), 0.0);
    assert!(outcome.lattice.reward.as_ref().unwrap().braked_links.is_empty());

    let mut discontinuity = setup();
    discontinuity.ignore_terminal_flag = true;
    discontinuity
        .encode(&features(&["extra:a", "extra:b", "extra:c", "extra:d", "extra:e", "extra:f"]), 0, true)
        .unwrap();
    discontinuity
        .choose(&features(&["core", "clutter:a", "clutter:b", "extra:a", "extra:b", "extra:c", "extra:d", "extra:e", "extra:f"]), 0, false)
        .unwrap();
    seed_brakes(&mut discontinuity);
    assert!(discontinuity.lattice.reward.as_ref().unwrap().td_value.is_some());
    discontinuity.sense(&features(&["different"]), 0, true).unwrap();
    assert_eq!(discontinuity.endogenous_boundaries, 1);
    assert!(discontinuity.lattice.reward.as_ref().unwrap().td_value.is_none());
    assert_eq!(brake_sum(&discontinuity), 0.0);
    assert!(discontinuity.lattice.reward.as_ref().unwrap().braked_links.is_empty());
}

#[test]
fn explicit_false_terminal_mode_matches_legacy_feedback_state() {
    let mut legacy = setup();
    let mut explicit = setup();
    explicit.ignore_terminal_flag = false;
    for brain in [&mut legacy, &mut explicit] {
        brain.choose(&features(&["core"]), 0, false).unwrap();
        brain.feedback(0.0, true).unwrap();
    }
    assert_eq!(legacy.lattice.context_clock, explicit.lattice.context_clock);
    assert_eq!(legacy.lattice.spikes, explicit.lattice.spikes);
    assert_eq!(long_term_weights(&legacy), long_term_weights(&explicit));
    assert_eq!(legacy.rng.state(), explicit.rng.state());
    assert_eq!(legacy.endogenous_boundaries, explicit.endogenous_boundaries);
    assert_eq!(legacy.lattice.reward.as_ref().unwrap().td_value,
               explicit.lattice.reward.as_ref().unwrap().td_value);
}

#[test]
fn endogenous_value_drop_closes_a_stale_td_chain_without_reward() {
    let mut brain = setup();
    brain.ignore_terminal_flag = true;
    brain.choose(&features(&["core"]), 0, false).unwrap();
    let sources = brain.last_decision_sources.clone();
    let motors = brain.controllers[0].clone();
    let mut system = brain.lattice.reward.take().unwrap();
    for motor in motors {
        system.update_failure_brake(&mut brain.lattice, &sources, motor, Some(1.0));
    }
    system.td_value = Some(0.5);
    brain.lattice.reward = Some(system);
    brain.lattice.spikes.clear();

    brain.motor_step(0, false).unwrap();

    assert_eq!(brain.endogenous_boundaries, 1);
    assert!(brain.lattice.reward.as_ref().unwrap().td_value.is_none());
    assert!(brain.lattice.reward.as_ref().unwrap().braked_links.is_empty());
    assert!(brain.lattice.nodes.iter().flat_map(|node| &node.links)
        .all(|link| link.failure_brake == 0.0));
}

#[test]
fn unexpected_reward_omission_closes_only_a_high_value_event() {
    let seed_brakes = |brain: &mut Brain| {
        let sources = brain.last_decision_sources.clone();
        let motor = brain.controllers[0][0];
        let mut system = brain.lattice.reward.take().unwrap();
        system.update_failure_brake(&mut brain.lattice, &sources, motor, Some(1.0));
        brain.lattice.reward = Some(system);
    };
    let brake_sum = |brain: &Brain| {
        brain.lattice.nodes.iter().flat_map(|node| &node.links)
            .map(|link| link.failure_brake).sum::<f64>()
    };

    let mut expected = setup();
    expected.ignore_terminal_flag = true;
    expected.endogenous_omission_threshold = 0.25;
    expected.choose(&features(&["core"]), 0, false).unwrap();
    seed_brakes(&mut expected);
    expected.lattice.reward.as_mut().unwrap().td_value = Some(0.5);
    assert!(brake_sum(&expected) > 0.0);
    expected.feedback(0.0, false).unwrap();
    assert_eq!(expected.endogenous_boundaries, 1);
    assert_eq!(expected.endogenous_omission_boundaries, 1);
    assert!(expected.lattice.reward.as_ref().unwrap().td_value.is_none());
    assert_eq!(brake_sum(&expected), 0.0);
    assert!(expected.last_chosen_motor.is_none());

    let mut unexpected = setup();
    unexpected.ignore_terminal_flag = true;
    unexpected.endogenous_omission_threshold = 0.25;
    unexpected.choose(&features(&["core"]), 0, false).unwrap();
    seed_brakes(&mut unexpected);
    unexpected.lattice.reward.as_mut().unwrap().td_value = Some(0.1);
    let brakes_before = brake_sum(&unexpected);
    unexpected.feedback(0.0, false).unwrap();
    assert_eq!(unexpected.endogenous_boundaries, 0);
    assert_eq!(unexpected.endogenous_omission_boundaries, 0);
    assert_eq!(unexpected.lattice.reward.as_ref().unwrap().td_value, Some(0.1));
    assert!(brake_sum(&unexpected) >= brakes_before);
}

#[test]
fn explicit_failure_shifts_action_despite_changed_clutter() {
    let mut brain = setup();
    let original = features(&["core", "clutter:a"]);
    let changed = features(&["core", "clutter:b"]);
    let distinct = features(&["different", "clutter:b"]);
    let core = relay(&brain, "core");
    let motor = brain.controllers[0][0];
    assert_eq!(brain.choose(&original, 0, false).unwrap(), Some(0));
    let before = long_term_weights(&brain);
    let mut control = brain.clone();
    assert_eq!(control.choose(&changed, 0, false).unwrap(), Some(0));

    brain.feedback(-1.0, false).unwrap();
    let mut positive_outcome = brain.clone();
    positive_outcome.feedback(1.0, false).unwrap();
    assert_eq!(
        positive_outcome.lattice.nodes[core]
            .link(motor)
            .unwrap()
            .failure_brake,
        0.0
    );

    // Check accumulation up to the per-contact limit.
    for _ in 0..4 {
        brain.feedback(-1.0, false).unwrap();
    }
    let link = brain.lattice.nodes[core].link(motor).unwrap();
    assert_eq!(link.failure_brake, 4.0);
    assert_eq!(link.fast, 0.0);
    assert!(brain.lattice.effective_weight(core, motor) < 0.0);
    assert_eq!(brain.choose(&changed, 0, false).unwrap(), Some(1));
    let remaining = brain.lattice.nodes[core].link(motor).unwrap().failure_brake;
    assert!(remaining > 0.0 && remaining < 4.0);
    assert_eq!(before, long_term_weights(&brain));

    let mut distinct_probe = brain.clone();
    assert_eq!(distinct_probe.choose(&distinct, 0, false).unwrap(), Some(0));
    for reset in [
        Brain::start_episode,
        Brain::reset_activity,
        Brain::ablate_context,
    ] {
        let mut probe = brain.clone();
        reset(&mut probe);
        assert_eq!(
            probe.lattice.nodes[core].link(motor).unwrap().failure_brake,
            0.0
        );
        assert!(probe
            .lattice
            .reward
            .as_ref()
            .unwrap()
            .braked_links
            .is_empty());
        assert_eq!(probe.choose(&changed, 0, false).unwrap(), Some(0));
    }
}

#[test]
fn frozen_td_depresses_the_previous_motor_without_reward_learning() {
    let mut brain = setup();
    let source = relay(&brain, "clutter:a");
    let positive = brain.lattice.reward.as_ref().unwrap().positive;
    set_weight(&mut brain, source, positive, 0.65);
    let before = long_term_weights(&brain);
    assert_eq!(
        brain
            .choose(&features(&["core", "clutter:a"]), 0, false)
            .unwrap(),
        Some(0)
    );
    assert_eq!(
        brain
            .choose(&features(&["core", "clutter:b"]), 0, false)
            .unwrap(),
        Some(1)
    );
    let reward = brain.lattice.reward.as_ref().unwrap();
    assert!(reward.last_compared);
    assert!(reward.last_td_error < -0.05);
    assert_eq!(reward.td_updates, 0);
    assert_eq!(reward.reward_updates, 0);
    assert_eq!(reward.critic_updates, 0);
    assert_eq!(reward.td_pred, [0.0, 0.0]);
    assert_eq!(before, long_term_weights(&brain));
    let core = relay(&brain, "core");
    let motor = brain.controllers[0][0];
    assert!(brain.lattice.nodes[core].link(motor).unwrap().failure_brake > 0.0);
}

#[test]
fn unchanged_receptors_brake_the_previous_action_in_training_and_frozen_probes() {
    for learn in [true, false] {
        let mut brain = setup();
        brain.failure_jitter_gain = 0.35;
        let cue = features(&["core", "clutter:a"]);
        let reordered = features(&["clutter:a", "core", "core"]);
        let source = relay(&brain, "core");
        let motor = brain.controllers[0][0];
        let before = long_term_weights(&brain);
        assert_eq!(brain.choose(&cue, 0, learn).unwrap(), Some(0));

        brain.sense(&reordered, 0, learn).unwrap();
        assert!(brain.last_sensory_stall);
        assert_eq!(brain.last_failure_shortfall, 0.5);
        assert_eq!(brain.last_chosen_motor, None);
        let brake = brain.lattice.nodes[source]
            .link(motor)
            .unwrap()
            .failure_brake;
        assert!(brake > 0.0);
        let mut without_jitter = brain.clone();
        without_jitter.failure_jitter_gain = 0.0;
        assert_eq!(brain.motor_step(0, learn).unwrap(), Some(1));
        without_jitter.motor_step(0, learn).unwrap();
        assert_ne!(brain.decision_state(), without_jitter.decision_state());
        assert_eq!(brain.last_failure_shortfall, 0.0);
        assert_eq!(brain.lattice.reward.as_ref().unwrap().feedback_count, 0);
        if !learn {
            assert_eq!(before, long_term_weights(&brain));
        }
    }
}

#[test]
fn rotating_clutter_brakes_only_above_the_overlap_threshold() {
    let original = features(&["core", "room", "key", "torch", "clutter:a", "noise:a"]);
    for (cue, shared, stalled) in [
        (
            features(&["core", "room", "key", "torch", "clutter:b", "noise:a"]),
            6.0,
            true,
        ),
        (
            features(&["core", "room", "key", "torch", "clutter:b", "noise:b"]),
            5.0,
            false,
        ),
    ] {
        let mut brain = setup();
        brain.encode(&original, 0, true).unwrap();
        brain.encode(&cue, 0, true).unwrap();
        assert_eq!(brain.choose(&original, 0, false).unwrap(), Some(0));
        brain.sense(&cue, 0, false).unwrap();
        // The shared encoder adds one bias receptor to both six-feature inputs.
        assert_eq!(brain.last_sensory_overlap, Some(shared / 7.0));
        assert_eq!(brain.last_sensory_stall, stalled);
        assert_eq!(brain.last_failure_shortfall, if stalled { 0.5 } else { 0.0 });
        assert_eq!(brain.motor_step(0, false).unwrap(), Some(if stalled { 1 } else { 0 }));
        assert_eq!(brain.lattice.reward.as_ref().unwrap().feedback_count, 0);
    }
}

#[test]
fn terminal_outcome_clears_pending_stall_across_repeated_observations() {
    let mut brain = setup();
    let cue = features(&["core", "clutter:a"]);

    assert_eq!(brain.choose(&cue, 0, false).unwrap(), Some(0));
    brain.feedback(0.0, true).unwrap();

    // The following trial may begin with the exact same sensory pattern. Its
    // first observation has no preceding action in that trial to suppress.
    brain.sense(&cue, 0, false).unwrap();
    assert!(!brain.last_sensory_stall);
    assert_eq!(brain.last_failure_shortfall, 0.0);
    assert_eq!(brain.last_chosen_motor, None);
}

#[test]
fn changed_receptors_with_neutral_feedback_do_not_brake() {
    let mut brain = setup();
    assert_eq!(
        brain.choose(&features(&["core"]), 0, false).unwrap(),
        Some(0)
    );
    brain.sense(&features(&["different"]), 0, false).unwrap();
    assert_eq!(brain.last_sensory_overlap, Some(0.5));
    brain.feedback(0.0, false).unwrap();
    assert!(!brain.last_sensory_stall);
    assert_eq!(brain.last_failure_shortfall, 0.0);
    assert!(brain
        .lattice
        .reward
        .as_ref()
        .unwrap()
        .braked_links
        .is_empty());
}

#[test]
fn stall_is_consumed_once_and_cleared_on_resets() {
    let mut brain = setup();
    let cue = features(&["core"]);
    brain.choose(&cue, 0, false).unwrap();
    for reset in [
        Brain::start_episode,
        Brain::reset_activity,
        Brain::ablate_context,
    ] {
        let mut probe = brain.clone();
        reset(&mut probe);
        probe.sense(&cue, 0, false).unwrap();
        assert!(!probe.last_sensory_stall);
        assert!(probe
            .lattice
            .reward
            .as_ref()
            .unwrap()
            .braked_links
            .is_empty());
    }
    brain.sense(&cue, 0, false).unwrap();
    let source = relay(&brain, "core");
    let motor = brain.controllers[0][0];
    let brake = brain.lattice.nodes[source]
        .link(motor)
        .unwrap()
        .failure_brake;
    assert!(brake > 0.0);
    brain.advance(1, false).unwrap();
    brain.sense(&cue, 0, false).unwrap();
    assert!(!brain.last_sensory_stall);
    assert!(
        brain.lattice.nodes[source]
            .link(motor)
            .unwrap()
            .failure_brake
            < brake
    );
}

#[test]
fn moderate_brake_allows_two_presses_before_displacing_a_strong_motor() {
    let mut brain = setup();
    let cue = features(&[
        "press:1", "press:2", "press:3", "press:4", "press:5", "press:6",
    ]);
    brain.encode(&cue, 0, true).unwrap();
    let motors = brain.controllers[0].clone();
    for feature in &cue {
        let source = relay(&brain, feature);
        set_weight(&mut brain, source, motors[0], 0.55);
        set_weight(&mut brain, source, motors[1], 0.20);
    }
    assert_eq!(brain.choose(&cue, 0, false).unwrap(), Some(0));
    assert!(brain.lattice.last_drive(motors[0]) > 2.5);
    assert_eq!(brain.choose(&cue, 0, false).unwrap(), Some(0));
    assert_eq!(brain.choose(&cue, 0, false).unwrap(), Some(1));
}
