//! Conjunctive action-conditioned forward synapses, predictability precision and covert
//! VTE lookahead.
//!
//! The environments are tiny worlds of one-hot rooms. The brain only receives
//! observations and outcomes; the forward model is learned from its own choices.

mod common;

use common::{features, plain_config, td_config};
use spikebrain_engine::brain::{Brain, Config};
use spikebrain_engine::circuits::treatment::Treatment;
use spikebrain_engine::node::{Id, Kind, SynKind};

fn vte_config(seed: i128) -> Config {
    let mut config = td_config(seed);
    config.menus = vec![2];
    config.systems = vec!["reward".into(), "prediction".into()];
    config.conjunctions = false;
    config.sensory_memory = 0;
    config.vte_lookahead = true;
    config.vte_value_gain = 2.0;
    config.vte_change_gain = 1.2;
    config.forward_model_rate = 0.15;
    config
}

fn spiking_config(seed: i128) -> Config {
    let mut config = vte_config(seed);
    config.spiking_vte = true;
    config.vte_value_gain = 0.0;
    config.vte_change_gain = 0.0;
    config.vte_max_depth = 6;
    config.vte_rollout_depth = 6;
    config
}

/// Forward synapses learn while exploring, but the covert bias is silenced so that
/// every state-action pair keeps being sampled; `with_gains` restores the probe gains.
fn exploring(seed: i128) -> Brain {
    let mut config = vte_config(seed);
    config.vte_value_gain = 0.0;
    config.vte_change_gain = 0.0;
    Brain::new(config).unwrap()
}

fn with_gains(mut brain: Brain) -> Brain {
    brain.vte_value_gain = 2.0;
    brain.vte_change_gain = 1.2;
    brain
}

fn state_a() -> Vec<String> {
    features(&["room:a"])
}

fn state_b() -> Vec<String> {
    features(&["room:b"])
}

fn relay(brain: &Brain, feature: &str) -> Id {
    let receptor = brain.receptors[&(0, vec![feature.to_owned()])];
    brain.lattice.nodes[receptor].neighbours[0]
}

fn fast_cell(brain: &Brain, feature: &str) -> Id {
    brain.lattice.prediction.as_ref().unwrap().feature_node(relay(brain, feature)).unwrap()
}

fn updates(brain: &Brain) -> i64 {
    brain.lattice.prediction.as_ref().unwrap().forward.as_ref().unwrap().updates
}

/// Unrewarded episodic two-state world: B is terminal; a new episode
/// starts in A without any reset of neural state.
fn explore(brain: &mut Brain, steps: usize) -> [usize; 2] {
    let mut counts = [0, 0];
    for _ in 0..steps {
        let Some(action) = brain.choose(&state_a(), 0, true).unwrap() else {
            brain.feedback(0.0, false).unwrap();
            continue;
        };
        counts[action] += 1;
        if action == 0 {
            brain.sense(&state_b(), 0, true).unwrap();
            brain.feedback(0.0, true).unwrap();
        } else {
            brain.feedback(0.0, false).unwrap();
        }
    }
    counts
}

/// Deterministic pseudo-random bits for flickering scenery (environment side only).
struct Flicker(u64);

impl Flicker {
    fn bit(&mut self) -> bool {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 63 == 1
    }
}

fn scene(room: bool, flicker: Option<&mut Flicker>) -> Vec<String> {
    let mut items = vec![if room { "room:b" } else { "room:a" }];
    if let Some(flicker) = flicker {
        if flicker.bit() {
            items.push("scenery:pebble");
        }
        if flicker.bit() {
            items.push("scenery:echo");
        }
    }
    features(&items)
}

/// Continuing unrewarded loop: action 0 flips A <-> B, action 1 stays.
fn explore_loop(brain: &mut Brain, steps: usize, mut flicker: Option<Flicker>) -> [[usize; 2]; 2] {
    let mut counts = [[0, 0], [0, 0]];
    let mut room = false;
    for _ in 0..steps {
        let action = brain.choose(&scene(room, flicker.as_mut()), 0, true).unwrap();
        brain.feedback(0.0, false).unwrap();
        if let Some(action) = action {
            counts[room as usize][action] += 1;
            room ^= action == 0;
        }
    }
    counts
}

/// Covert (value, change, bias) of each action in `state`, read from a frozen clone.
fn covert(brain: &Brain, state: &[String]) -> Vec<(f64, f64, f64)> {
    let mut probe = brain.clone();
    probe.sense(state, 0, false).unwrap();
    probe.motor_step(0, false).unwrap();
    probe.last_vte.clone()
}

/// Predicted activation of `feature`'s relay after `action`, from the brain's current features.
fn predicted(brain: &Brain, action: usize, feature: &str) -> f64 {
    let target = relay(brain, feature);
    brain.forward_prediction(brain.controllers[0][action]).into_iter()
        .find(|(r, _)| *r == target).map_or(0.0, |(_, x)| x)
}

#[test]
fn conjunctive_forward_model_learns_a_state_dependent_flip() {
    let mut brain = exploring(5);
    let counts = explore_loop(&mut brain, 400, None);
    let brain = with_gains(brain);
    assert!(counts.iter().flatten().all(|&n| n > 5), "every state-action pair must be sampled: {counts:?}");
    for (here, there) in [(state_a(), "room:b"), (state_b(), "room:a")] {
        let mut probe = brain.clone();
        probe.sense(&here, 0, false).unwrap();
        let home = if there == "room:b" { "room:a" } else { "room:b" };
        let (flip_there, flip_home) = (predicted(&probe, 0, there), predicted(&probe, 0, home));
        let (stay_there, stay_home) = (predicted(&probe, 1, there), predicted(&probe, 1, home));
        assert!(flip_there > 0.8 && flip_home < 0.2, "action 0 from {home} should predict {there}: {flip_there} {flip_home}");
        assert!(stay_home > 0.8 && stay_there < 0.2, "action 1 from {home} should predict {home}: {stay_home} {stay_there}");
        let vte = covert(&brain, &here);
        assert!(vte[0].1 > 0.8, "flip from {home} should predict change: {:?}", vte[0]);
        assert!(vte[1].1 < 0.2, "stay in {home} should predict no change: {:?}", vte[1]);
    }
}

#[test]
fn precision_suppresses_flickering_scenery() {
    let mut brain = exploring(9);
    let counts = explore_loop(&mut brain, 600, Some(Flicker(17)));
    let brain = with_gains(brain);
    assert!(counts.iter().flatten().all(|&n| n > 5), "every state-action pair must be sampled: {counts:?}");
    let precisions: Vec<(Id, f64)> = brain.forward_precision();
    let precision = |feature: &str| {
        let r = relay(&brain, feature);
        precisions.iter().find(|(relay, _)| *relay == r).unwrap().1
    };
    for room in ["room:a", "room:b"] {
        assert!(precision(room) > 0.8, "{room} is deterministic: {}", precision(room));
    }
    for noise in ["scenery:pebble", "scenery:echo"] {
        assert!(precision(noise) < 0.5, "{noise} flickers: {}", precision(noise));
    }
    let both = features(&["room:a", "scenery:pebble", "scenery:echo"]);
    for state in [state_a(), both] {
        let vte = covert(&brain, &state);
        assert!(vte[1].1 < 0.15, "staying should predict little precise change: {vte:?}");
        assert!(vte[0].1 > 0.7, "flipping should predict a precise change: {vte:?}");
    }
}

/// Two-step episodes A -> B; the decision taken in B ends the episode, and the next
/// episode starts again in A. Returns whether any B-conditioned conjunction was learned.
fn learns_across_boundary(boundary: impl Fn(&mut Brain)) -> bool {
    let mut brain = Brain::new(vte_config(13)).unwrap();
    for _ in 0..60 {
        brain.choose(&state_a(), 0, true).unwrap();
        brain.feedback(0.0, false).unwrap();
        brain.choose(&state_b(), 0, true).unwrap();
        boundary(&mut brain);
    }
    let b = fast_cell(&brain, "room:b");
    assert!(updates(&brain) > 0);
    let model = brain.lattice.prediction.as_ref().unwrap().forward.as_ref().unwrap();
    model.conjunctive.keys().any(|&(feature, _)| feature == b)
}

#[test]
fn episode_boundaries_isolate_terminal_actions() {
    assert!(!learns_across_boundary(|brain| brain.feedback(0.0, true).unwrap()),
        "terminal feedback must drop the pending transition");
    assert!(!learns_across_boundary(|brain| {
        brain.feedback(0.0, false).unwrap();
        brain.start_episode();
    }), "start_episode must drop the pending transition");
    // Without a boundary the B -> A transition is (correctly) learned, so the checks above are sensitive.
    assert!(learns_across_boundary(|brain| brain.feedback(0.0, false).unwrap()));
}

fn forward_weights(brain: &Brain) -> Vec<u64> {
    let model = brain.lattice.prediction.as_ref().unwrap().forward.as_ref().unwrap();
    model.conjunctive.values().chain(model.marginal.values()).flat_map(|w| w.values().map(|x| x.to_bits()))
        .chain(model.error_var.values().map(|x| x.to_bits())).collect()
}

fn lattice_weights(brain: &Brain) -> Vec<(u64, u64)> {
    brain.lattice.nodes.iter().flat_map(|node| &node.links)
        .map(|link| (link.labile.to_bits(), link.stable.to_bits())).collect()
}

fn trained(seed: i128) -> Brain {
    let mut brain = exploring(seed);
    let counts = explore(&mut brain, 300);
    assert!(counts[0] > 5 && counts[1] > 5, "both actions must be sampled from A: {counts:?}");
    with_gains(brain)
}

#[test]
fn covert_value_selects_the_action_leading_to_a_rewarded_state_without_mutation() {
    // Latent learning: explore without reward, then value B in isolation.
    let mut brain = trained(11);
    for _ in 0..20 {
        brain.sense(&state_b(), 0, true).unwrap();
        brain.feedback(1.0, true).unwrap();
    }
    // Isolate the value term from the state-change prior.
    brain.vte_change_gain = 0.0;
    let mut control = brain.clone();
    control.vte_lookahead = false;

    let forward = forward_weights(&brain);
    let weights = lattice_weights(&brain);
    let clock = brain.lattice.context_clock;
    brain.sense(&state_a(), 0, false).unwrap();
    // The covert readout itself spikes nothing and advances nothing.
    let sensed_clock = brain.lattice.context_clock;
    let _ = (brain.forward_prediction(brain.controllers[0][0]), brain.forward_prediction(brain.controllers[0][1]));
    assert_eq!(brain.lattice.context_clock, sensed_clock);

    let action = brain.motor_step(0, false).unwrap();
    let (value0, _, bias0) = brain.last_vte[0];
    let (value1, _, bias1) = brain.last_vte[1];
    assert!(value0 > value1, "B should be valued above A: {value0} vs {value1}");
    assert!(bias0 > bias1, "VTE bias should favour action 0: {bias0} vs {bias1}");
    assert_eq!(action, Some(0));
    assert_eq!(forward_weights(&brain), forward);
    assert_eq!(lattice_weights(&brain), weights);

    control.choose(&state_a(), 0, false).unwrap();
    assert_eq!(brain.lattice.context_clock, control.lattice.context_clock,
        "covert rollout must not add ticks to the frozen probe");
    assert!(brain.lattice.context_clock > clock);
}

#[test]
fn disabled_lookahead_keeps_trajectories_bit_identical() {
    let run = |config: Config| {
        let mut brain = Brain::new(config).unwrap();
        let mut trace = Vec::new();
        for _ in 0..120 {
            let action = brain.choose(&state_a(), 0, true).unwrap().unwrap();
            trace.push(action);
            if action == 0 {
                brain.sense(&state_b(), 0, true).unwrap();
            }
            brain.feedback(if action == 0 { 1.0 } else { 0.0 }, action == 0).unwrap();
        }
        (trace, lattice_weights(&brain), brain.lattice.context_clock)
    };
    let mut off = vte_config(7);
    off.vte_lookahead = false;
    let mut baseline = off.clone();
    baseline.vte_value_gain = 0.0;
    baseline.vte_change_gain = 0.0;
    baseline.forward_model_rate = 0.15;
    assert!(run(off) == run(baseline));
    // Gains without the switch are inert.
    let mut gains_only = vte_config(7);
    gains_only.vte_lookahead = false;
    gains_only.vte_value_gain = 9.0;
    gains_only.forward_model_rate = 0.9;
    let mut plain = vte_config(7);
    plain.vte_lookahead = false;
    assert!(run(gains_only) == run(plain));
}

/// Habit readout onto each motor of menu 0, as computed at decision time.
fn habit_drive(brain: &Brain, motor: Id) -> f64 {
    brain.readout_sources().into_iter()
        .filter(|&(source, _)| brain.lattice.nodes[source].kind.is_credit())
        .filter_map(|(source, factor)| brain.lattice.nodes[source].link_index(motor)
            .map(|index| factor * brain.lattice.effective_weight_at(source, index)))
        .sum()
}

/// Test-only intervention: raise one credit contact so `motor`'s habit readout equals `drive`.
fn impose_habit(brain: &mut Brain, motor: Id, drive: f64) {
    let (source, factor) = brain.readout_sources().into_iter()
        .find(|&(source, _)| brain.lattice.nodes[source].kind.is_credit()
            && brain.lattice.nodes[source].link(motor).is_some_and(|link| matches!(link.kind, SynKind::Credit)))
        .expect("a credit contact onto the habitual motor");
    let missing = drive - habit_drive(brain, motor);
    brain.lattice.nodes[source].link_mut(motor).unwrap().weight += missing / factor;
    assert!((habit_drive(brain, motor) - drive).abs() < 1e-9);
}

fn rewarded_b(seed: i128) -> Brain {
    let mut brain = trained(seed);
    for _ in 0..20 {
        brain.sense(&state_b(), 0, true).unwrap();
        brain.feedback(1.0, true).unwrap();
    }
    brain
}

fn mean(values: impl Iterator<Item = f64>) -> f64 {
    let values: Vec<f64> = values.collect();
    values.iter().sum::<f64>() / values.len() as f64
}

#[test]
fn referee_preserves_mean_drive_and_compresses_habit_contrast() {
    let mut brain = rewarded_b(11);
    brain.vte_habit_attenuation = 0.7;
    // Covert scores are silenced to isolate the compression; the habit is made uncertain by
    // a test intervention on the uncertainty pause.
    brain.vte_value_gain = 0.0;
    brain.vte_change_gain = 0.0;
    brain.sense(&state_a(), 0, false).unwrap();
    let motors = brain.controllers[0].clone();
    impose_habit(&mut brain, motors[1], 4.0);
    brain.lattice.reward.as_mut().unwrap().stable_writes_paused = true;
    assert_eq!(brain.motor_step(0, false).unwrap(), Some(1), "the compressed habit still leads");
    let alpha = brain.last_arbiter_alpha;
    assert!(alpha > 0.3 && alpha <= 0.7, "a trained forward model should engage the referee: {alpha}");
    assert_eq!(brain.last_habit_uncertainty, 1.0);
    let drives = &brain.last_arbiter_drives;
    let (before, after) = (mean(drives.iter().map(|d| d.0)), mean(drives.iter().map(|d| d.1)));
    assert!((before - after).abs() < 1e-9, "mean drive must be preserved: {before} vs {after}");
    assert!(after > 1.0, "motors must stay strongly driven: {drives:?}");
    let spread = |pick: fn(&(f64, f64)) -> f64| {
        let values: Vec<f64> = drives.iter().map(pick).collect();
        values.iter().cloned().fold(f64::MIN, f64::max) - values.iter().cloned().fold(f64::MAX, f64::min)
    };
    let (raw, compressed) = (spread(|d| d.0), spread(|d| d.1));
    assert!((compressed - (1.0 - alpha) * raw).abs() < 1e-9, "spread {raw} -> {compressed} at alpha {alpha}");
}

#[test]
fn recall_stall_referee_requires_unresolved_frozen_action() {
    let mut brain = rewarded_b(11);
    brain.vte_habit_attenuation = 0.7;
    brain.vte_stall_uncertainty = true;
    brain.vte_value_gain = 0.0;
    brain.vte_change_gain = 0.0;
    brain.sense(&state_a(), 0, false).unwrap();
    let motors = brain.controllers[0].clone();
    impose_habit(&mut brain, motors[0], 4.0);
    impose_habit(&mut brain, motors[1], 1.5);
    brain.lattice.reward.as_mut().unwrap().stable_writes_paused = false;
    brain.last_sensory_stall = true;
    brain.feedback_since_last_action = false;

    assert!(brain.motor_step(0, false).unwrap().is_some());
    assert!(!brain.feedback_since_last_action, "a selected action opens the unresolved window");
    assert!(!brain.last_conflict_spiked);
    assert!(!brain.lattice.reward.as_ref().unwrap().stable_writes_paused);
    assert_eq!(brain.last_habit_uncertainty, 1.0);
    assert!(brain.last_arbiter_alpha > 0.0);
    let before: Vec<f64> = brain.last_arbiter_drives.iter().map(|d| d.0).collect();
    let after: Vec<f64> = brain.last_arbiter_drives.iter().map(|d| d.1).collect();
    let spread = |values: &[f64]| values.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        - values.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(spread(&after) < spread(&before), "referee must compress the habit lead: {before:?} -> {after:?}");

    let mut resolved = rewarded_b(11);
    resolved.vte_habit_attenuation = 0.7;
    resolved.vte_stall_uncertainty = true;
    resolved.vte_value_gain = 0.0;
    resolved.vte_change_gain = 0.0;
    resolved.sense(&state_a(), 0, false).unwrap();
    let resolved_motors = resolved.controllers[0].clone();
    impose_habit(&mut resolved, resolved_motors[0], 4.0);
    impose_habit(&mut resolved, resolved_motors[1], 1.5);
    resolved.feedback_since_last_action = false;
    resolved.feedback(0.0, false).unwrap();
    assert!(resolved.feedback_since_last_action);
    resolved.last_sensory_stall = true;
    assert!(resolved.motor_step(0, false).unwrap().is_some());
    assert!(!resolved.last_conflict_spiked);
    assert_eq!(resolved.last_habit_uncertainty, 0.0, "feedback resolves the preceding action");
    assert_eq!(resolved.last_arbiter_alpha, 0.0);
}

#[test]
fn recall_stall_gate_keeps_learning_trajectory_at_exp80_digest() {
    let cues = [["hall".into()], ["door".into()]];
    for enabled in [false, true] {
        let mut config = Config::from_toml_str(include_str!("../../configs/integrated_default.toml")).unwrap();
        config.seed = 29;
        config.vte_stall_uncertainty = enabled;
        config.endogenous_omissions_require_same_action = false;
        let mut brain = Brain::new(config).unwrap();
        let mut hash = 0xcbf29ce484222325_u64;
        let mut fold = |bits: u64| { hash = (hash ^ bits).wrapping_mul(0x100000001b3); };
        let mut stalls = 0;
        let mut activations = 0;
        for trial in 0..128 {
            if trial % 12 == 0 { brain.start_episode(); }
            let action = brain.choose(&cues[(trial / 3) % cues.len()], 0, trial < 96).unwrap();
            stalls += usize::from(brain.last_sensory_stall);
            activations += usize::from(brain.last_arbiter_active);
            fold(action.map_or(0, |index| index + 1) as u64);
            fold(u64::from(brain.last_sensory_stall));
            fold(brain.last_arbiter_alpha.to_bits());
            fold(brain.last_conflict_drive.to_bits());
            fold(brain.lattice.spikes.len() as u64);
            for &spike in &brain.lattice.spikes { fold(spike as u64); }
            let outcome = if trial % 3 != 2 { 0.0 }
                else if action == Some((trial / 32) % 2) { 1.0 } else { -0.5 };
            brain.feedback(outcome, trial % 3 == 2).unwrap();
            let reward = brain.lattice.reward.as_ref().unwrap();
            for &value in &reward.regime_belief { fold(value.to_bits()); }
            fold(brain.lattice.nodes.len() as u64);
            for node in &brain.lattice.nodes {
                fold(node.potential.to_bits());
                fold(node.links.len() as u64);
                for link in &node.links {
                    fold(link.target as u64);
                    for weight in [link.weight, link.labile, link.stable, link.fast, link.failure_brake] {
                        fold(weight.to_bits());
                    }
                }
            }
        }
        let (words, index) = brain.decision_state();
        for word in words { fold(word as u64); }
        fold(index as u64);
        assert!(stalls > 0 && activations > 0);
        assert_eq!(hash, 0x625827080ed46c2a, "option={enabled}: #80 decision, weight, belief and RNG digest");
    }
}

fn brake_jitter(config: &mut Config) {
    config.failed_action_brake = 3.5;
    config.failed_action_decay = 0.90;
    config.failure_jitter_gain = 0.35;
}

#[test]
fn untrained_forward_model_keeps_the_referee_silent() {
    // Single-step trials with terminal feedback give the forward model no post-action
    // observation, so its reliability stays 0 even while failure brakes make habits uncertain.
    let run = |referee: bool| {
        let mut config = vte_config(5);
        brake_jitter(&mut config);
        config.vte_lookahead = referee;
        config.vte_habit_attenuation = if referee { 0.7 } else { 0.0 };
        let mut brain = Brain::new(config).unwrap();
        let (mut trace, mut uncertain) = (Vec::new(), 0);
        for trial in 0..200 {
            let state = if trial % 3 == 0 { state_b() } else { state_a() };
            let action = brain.choose(&state, 0, true).unwrap();
            if referee {
                assert_eq!(brain.last_arbiter_alpha, 0.0);
                assert_eq!(brain.last_forward_reliability, 0.0);
                uncertain += (brain.last_habit_uncertainty > 0.0) as usize;
            }
            trace.push(action);
            let correct = action == Some((trial % 3 == 0) as usize);
            brain.feedback(if correct { 1.0 } else { -1.0 }, true).unwrap();
        }
        (trace, lattice_weights(&brain), brain.lattice.context_clock, uncertain)
    };
    let (plain, referee) = (run(false), run(true));
    assert!(referee.3 > 0, "competing drives must have made habits uncertain at least once");
    assert!((&plain.0, &plain.1, plain.2) == (&referee.0, &referee.1, referee.2),
        "with alpha 0 the referee must match the brake + jitter brain bit for bit");
}

fn conflict_probe() -> Brain {
    let mut brain = trained(11);
    brain.failed_action_brake = 3.5;
    brain.vte_value_gain = 0.0;
    brain.vte_habit_attenuation = 0.7;
    brain.sense(&state_a(), 0, false).unwrap();
    brain.lattice.reward.as_mut().unwrap().stable_writes_paused = false;
    brain
}

#[test]
fn conflict_cell_is_silent_on_an_unambiguous_habit() {
    let mut brain = conflict_probe();
    let motors = brain.controllers[0].clone();
    impose_habit(&mut brain, motors[0], 3.5);
    impose_habit(&mut brain, motors[1], 1.0);
    let conflict = brain.conflict_cells[0];
    brain.lattice.tick_log = Some(Vec::new());
    assert_eq!(brain.motor_step(0, false).unwrap(), Some(0));
    assert!((brain.last_conflict_drive - (0.6 + 0.6 / 3.5)).abs() < 1e-12);
    assert!(!brain.lattice.spiked[conflict]);
    assert!(!brain.lattice.spikes.contains(&conflict));
    assert!(!brain.lattice.tick_log.as_ref().unwrap().last().unwrap().fired.contains(&conflict));
    assert_eq!(brain.last_arbiter_alpha, 0.0);
    assert_eq!(brain.last_habit_uncertainty, 0.0);
    assert!(brain.last_vte.is_empty(), "zero-uncertainty referee steps skip covert rollouts");
    assert!(brain.last_vte_sweeps.is_empty());
    assert_eq!(brain.last_forward_reliability, 0.0, "zero uncertainty skips reliability work too");
    let cell = &mut brain.lattice.nodes[conflict];
    for clock in 0..10 {
        assert!(!cell.integrate(0.77, false, clock), "subthreshold drive must not accumulate");
    }
}

#[test]
fn conflict_spike_engages_referee_on_braked_competing_drives() {
    let mut brain = conflict_probe();
    impose_stale_forward(&mut brain);
    let motors = brain.controllers[0].clone();
    // Frozen intervention: the stale action has a full active brake but still
    // leads 2.0 to 1.8. The sum is spread over currently active motor contacts.
    let contacts: Vec<_> = brain.readout_sources().into_iter()
        .filter(|&(source, _)| brain.lattice.nodes[source].kind.is_credit()
            && brain.lattice.nodes[source].link(motors[0]).is_some()).collect();
    for &(source, factor) in &contacts {
        brain.lattice.nodes[source].link_mut(motors[0]).unwrap().failure_brake =
            brain.failed_action_brake / (contacts.len() as f64 * factor);
    }
    impose_habit(&mut brain, motors[0], 2.0);
    impose_habit(&mut brain, motors[1], 1.8);
    let mut control = brain.clone();
    control.vte_lookahead = false;
    control.vte_habit_attenuation = 0.0;
    assert_eq!(control.motor_step(0, false).unwrap(), Some(0));
    brain.lattice.tick_log = Some(Vec::new());
    let clock = brain.lattice.context_clock;
    assert_eq!(brain.motor_step(0, false).unwrap(), Some(1));
    let conflict = brain.conflict_cells[0];
    assert!((brain.last_conflict_drive - 1.14).abs() < 1e-12, "use the brake exactly once");
    assert!(brain.lattice.spiked[conflict] && brain.lattice.spikes.contains(&conflict));
    assert_eq!(brain.last_habit_uncertainty, 1.0);
    assert!(brain.last_arbiter_alpha > 0.0);
    assert_eq!(brain.last_vte[0].1, 0.0);
    assert!(brain.last_vte[1].1 > brain.last_vte[0].1);
    assert_eq!(brain.lattice.context_clock, clock + 1, "no extra simulated tick");
    assert_eq!(brain.lattice.last_spike[conflict], Some(clock + 1));
    let log = brain.lattice.tick_log.as_ref().unwrap();
    assert_eq!(log.len(), 1);
    assert!(log[0].fired.contains(&conflict));
    assert!(!log[0].previous.contains(&conflict));
    let slot = log[0].cells.iter().position(|c| c.0 == conflict).unwrap();
    assert_eq!(log[0].cells[slot].1, 0.0, "record the membrane before early integration");
    assert!((log[0].drive[slot] - 1.14).abs() < 1e-12);
    let drives = &brain.last_arbiter_drives;
    assert!((mean(drives.iter().map(|d| d.0)) - mean(drives.iter().map(|d| d.1))).abs() < 1e-9);
}

#[test]
fn referee_requires_lookahead() {
    let mut config = vte_config(5);
    config.vte_habit_attenuation = 0.5;
    config.vte_lookahead = false;
    assert!(Brain::new(config).is_err(), "attenuation without lookahead must be rejected");
}

#[test]
fn spiking_vte_is_opt_in_and_requires_lookahead() {
    assert!(!Config::default().spiking_vte);
    let mut config = vte_config(5);
    config.vte_lookahead = false;
    config.spiking_vte = true;
    assert!(Brain::new(config).is_err());
}

#[test]
fn active_brake_discounts_stale_change_and_flips_covert_preference() {
    let mut brain = rewarded_b(11);
    brain.failed_action_brake = 3.5;
    brain.vte_value_gain = 0.0;
    brain.sense(&state_a(), 0, false).unwrap();
    let motors = brain.controllers[0].clone();
    impose_stale_forward(&mut brain);
    let forward = forward_weights(&brain);
    let contacts: Vec<_> = brain.readout_sources().into_iter()
        .filter(|&(source, _)| brain.lattice.nodes[source].kind.is_credit()
            && brain.lattice.nodes[source].link(motors[0]).is_some()).take(2).collect();
    assert_eq!(contacts.len(), 2, "suppression must sum across active contacts");
    let probe = |brake: f64| {
        let mut probe = brain.clone();
        for &(source, factor) in &contacts {
            probe.lattice.nodes[source].link_mut(motors[0]).unwrap().failure_brake =
                brake / (contacts.len() as f64 * factor);
        }
        probe.motor_step(0, false).unwrap();
        assert_eq!(forward_weights(&probe), forward, "suppression must not rewrite the stale model");
        probe.last_vte
    };
    let raw = probe(0.0);
    assert!(raw[0].0 > 0.1, "the preserved value must be nonzero: {raw:?}");
    assert!(raw[0].1 > raw[1].1 && raw[1].1 > 0.2, "stale change should lead: {raw:?}");
    for fraction in [0.0, 0.25, 0.5, 0.8, 1.0, 2.0] {
        let suppressed = probe(fraction * brain.failed_action_brake);
        assert!((suppressed[0].1 - raw[0].1 * (1.0_f64 - fraction).max(0.0).powi(2)).abs() < 1e-12);
        assert_eq!(suppressed[1], raw[1], "unbraked alternative must retain its score");
        assert_eq!(suppressed[0].0, raw[0].0, "value must not be discounted");
        if fraction >= 0.5 {
            assert!(suppressed[1].2 > suppressed[0].2, "covert preference must flip: {suppressed:?}");
        }
    }
}

#[test]
fn six_motor_conflict_depends_only_on_the_top_two_drives() {
    let mut config = vte_config(11);
    config.menus = vec![6];
    config.vte_value_gain = 0.0;
    config.vte_change_gain = 0.0;
    let mut brain = Brain::new(config).unwrap();
    // Learn transitions for all six actions before probing the referee, so a
    // silent alpha cannot be explained by zero forward-model reliability.
    for _ in 0..300 {
        let action = brain.choose(&state_a(), 0, true).unwrap();
        brain.sense(&if action == Some(0) { state_b() } else { state_a() }, 0, true).unwrap();
        brain.feedback(0.0, true).unwrap();
    }
    brain.vte_habit_attenuation = 0.7;
    brain.sense(&state_a(), 0, false).unwrap();
    brain.lattice.reward.as_mut().unwrap().stable_writes_paused = false;
    let motors = brain.controllers[0].clone();
    for (drives, expected_current, conflict) in [
        ([3.5, 0.8, 0.7, 0.6, 0.5, 0.5], 0.60 * (1.0 + 0.8 / 3.5), false),
        ([2.0, 1.8, 0.5, 0.5, 0.5, 0.5], 1.14, true),
        ([0.5, 0.7, 3.5, 0.5, 0.8, 0.6], 0.60 * (1.0 + 0.8 / 3.5), false),
        ([0.5, 0.5, 0.5, 1.8, 0.5, 2.0], 1.14, true),
        ([2.0, 0.5, 0.5, 0.5, 0.5, 2.0], 1.2, true),
        ([0.0, 0.0, 0.0, 0.0, 0.0, 3.5], 0.6, false),
    ] {
        let mut probe = brain.clone();
        for (&motor, drive) in motors.iter().zip(drives) {
            impose_habit(&mut probe, motor, drive);
        }
        probe.motor_step(0, false).unwrap();
        assert!((probe.last_conflict_drive - expected_current).abs() < 1e-12, "{drives:?}");
        assert_eq!(probe.lattice.spiked[probe.conflict_cells[0]], conflict, "{drives:?}");
        assert_eq!(probe.last_forward_reliability > 0.0, conflict,
            "only conflict-gated steps calculate forward reliability: {drives:?}");
        assert_eq!(probe.last_arbiter_alpha > 0.0, conflict, "{drives:?}");
        assert_eq!(probe.last_habit_uncertainty, if conflict { 1.0 } else { 0.0 });
    }
}

fn impose_stale_forward(brain: &mut Brain) {
    let motors = brain.controllers[0].clone();
    let a = fast_cell(brain, "room:a");
    let b = fast_cell(brain, "room:b");
    // Frozen scientific intervention: action 0 still predicts a complete transition,
    // while action 1 predicts a smaller change. No forward learning occurs in this probe.
    let prediction = brain.lattice.prediction.as_mut().unwrap();
    let model = prediction.forward.as_mut().unwrap();
    for (action, motor) in motors.iter().enumerate() {
        let efference = prediction.motor_nodes[motor];
        for &feature in &model.current_features {
            let count = model.current_features.len() as f64;
            let weights = if action == 0 { vec![(b, 1.0 / count)] }
                          else { vec![(a, 1.0 / count), (b, 1.0 / count)] };
            model.conjunctive.insert((feature, efference), weights.into_iter().collect());
        }
    }
    model.error_var.insert(a, 0.0);
    model.error_var.insert(b, 0.0);
}

#[test]
fn conflict_gating_ignores_individual_brake_thresholds_and_preserves_pause_override() {
    let brain = conflict_probe();
    let motors = brain.controllers[0].clone();
    for brake in [0.0, 0.001, 0.249, 0.25, 0.250001] {
        for paused in [false, true] {
            let mut probe = brain.clone();
            probe.lattice.reward.as_mut().unwrap().stable_writes_paused = paused;
            // Hold the post-brake drives unambiguous while varying brake size.
            for (source, _) in probe.readout_sources() {
                if probe.lattice.nodes[source].kind.is_credit() {
                    for &motor in &motors {
                        if let Some(link) = probe.lattice.nodes[source].link_mut(motor) {
                            link.failure_brake = brake;
                        }
                    }
                }
            }
            impose_habit(&mut probe, motors[0], 3.5);
            impose_habit(&mut probe, motors[1], 1.0);
            probe.motor_step(0, false).unwrap();
            let uncertain = paused;
            assert_eq!(probe.last_habit_uncertainty, if uncertain { 1.0 } else { 0.0 },
                "brake {brake}, paused {paused}");
            assert_eq!(probe.last_arbiter_alpha > 0.0, uncertain);
            if !uncertain {
                assert!(probe.last_arbiter_drives.iter().all(|&(before, after)| before == after));
            }
        }
    }
}

#[test]
fn conflict_cells_survive_group_registration_and_compaction() {
    let mut config = plain_config();
    config.menus = vec![2, 3];
    let mut brain = Brain::new(config).unwrap();
    brain.sense(&state_a(), 0, true).unwrap();
    assert_eq!(brain.register_action_group(4).unwrap(), 2);
    let old_id = brain.conflict_cells[2];
    brain.advance(60, true).unwrap();
    assert_eq!(brain.sleep(true, 20, 0.65, 100).unwrap().unwrap().retired_channels, 1);
    assert_ne!(old_id, brain.conflict_cells[2], "exercise remapping after removed cells");
    assert_eq!(brain.conflict_cells.len(), brain.controllers.len());
    for (menu, &id) in brain.conflict_cells.iter().enumerate() {
        let cell = &brain.lattice.nodes[id];
        assert_eq!(cell.pos, (-14, menu as i32));
        assert_eq!(cell.kind, Kind::Conflict);
        assert_eq!(cell.kind.name(), "conflict");
        assert!(!cell.kind.is_credit());
        assert!(cell.fixed_infrastructure && cell.alive);
        assert_eq!(cell.threshold, 1.0);
        assert_eq!(cell.membrane_retention, 0.0);
        assert_eq!(cell.refractory_ticks, 0);
        assert!(cell.links.is_empty() && cell.neighbours.is_empty());
    }
}

#[test]
fn non_vte_conflict_infrastructure_preserves_trajectories_and_reseeded_rng() {
    let mut config = vte_config(29);
    config.vte_lookahead = false;
    brake_jitter(&mut config);
    let mut brain = Brain::new(config).unwrap();
    let mut control = brain.clone();
    // Explicit structural control: remove the isolated monitors, retaining every
    // other cell and RNG state. There must be no behavioural effect.
    control.lattice.remove_nodes(&control.conflict_cells.iter().copied().collect());
    for trial in 0..120 {
        if trial == 60 {
            let (words, index) = spikebrain_engine::math::rng::PyRandom::new(101).state();
            brain.set_decision_state(&words, index).unwrap();
            control.set_decision_state(&words, index).unwrap();
        }
        let state = if trial % 3 == 0 { state_a() } else { state_b() };
        assert_eq!(brain.choose(&state, 0, true).unwrap(), control.choose(&state, 0, true).unwrap());
        assert_eq!(brain.decision_state(), control.decision_state());
        assert_eq!(brain.lattice.snapshot_spikes(), control.lattice.snapshot_spikes());
        assert!(brain.conflict_cells.iter().all(|&id| !brain.lattice.spiked[id]));
        assert_eq!(brain.last_arbiter_alpha, 0.0);
        let reward = if trial % 2 == 0 { 1.0 } else { -1.0 };
        brain.feedback(reward, true).unwrap();
        control.feedback(reward, true).unwrap();
    }
    assert_eq!(lattice_weights(&brain), lattice_weights(&control));
    assert_eq!(brain.initialization.state(), control.initialization.state());
    assert_eq!(brain.lattice.rng.state(), control.lattice.rng.state());
    assert_eq!(brain.lattice.context_clock, control.lattice.context_clock);
}

#[test]
fn zero_or_negative_motor_drives_do_not_spike_conflict_cell() {
    for drives in [[0.0, 0.0], [-1.0, -2.0]] {
        let mut brain = conflict_probe();
        let motors = brain.controllers[0].clone();
        for (&motor, drive) in motors.iter().zip(drives) {
            impose_habit(&mut brain, motor, drive);
        }
        brain.motor_step(0, false).unwrap();
        assert_eq!(brain.last_conflict_drive, 0.0);
        assert!(!brain.lattice.spiked[brain.conflict_cells[0]]);
        assert_eq!(brain.last_arbiter_alpha, 0.0);
    }
}

#[test]
fn fixed_conflict_cells_do_not_shift_threshold_treatment_rng() {
    for include_fixed in [false, true] {
        let mut brain = Brain::new(plain_config()).unwrap();
        let mut control = brain.clone();
        control.lattice.remove_nodes(&control.conflict_cells.iter().copied().collect());
        for probe in [&mut brain, &mut control] {
            probe.lattice.install_treatment(Treatment::new(17, 0.2, false, false), true, include_fixed).unwrap();
        }
        for trial in 0..12 {
            let state = features(&[&format!("feature:{trial}")]);
            assert_eq!(brain.choose(&state, 0, true).unwrap(), control.choose(&state, 0, true).unwrap());
            assert_eq!(brain.decision_state(), control.decision_state());
            assert_eq!(brain.lattice.treatment.as_ref().unwrap().rng.state(),
                       control.lattice.treatment.as_ref().unwrap().rng.state());
            for (id, node) in brain.lattice.nodes.iter().enumerate() {
                if node.kind != Kind::Conflict {
                    assert_eq!(node.threshold.to_bits(), control.lattice.nodes[id].threshold.to_bits());
                }
            }
        }
        assert_eq!(brain.lattice.nodes[brain.conflict_cells[0]].threshold, 1.0);
    }
}

#[test]
fn depth_one_keeps_the_confirmed_one_step_trace() {
    let mut brain = Brain::new(vte_config(11)).unwrap();
    let mut hash = 0xcbf29ce484222325_u64;
    let fold = |hash: &mut u64, bits: u64| *hash = (*hash ^ bits).wrapping_mul(0x100000001b3);
    for _ in 0..120 {
        let action = brain.choose(&state_a(), 0, true).unwrap();
        fold(&mut hash, action.map_or(0, |a| a + 1) as u64);
        for &(value, change, bias) in &brain.last_vte {
            for value in [value, change, bias] { fold(&mut hash, value.to_bits()); }
        }
        if action == Some(0) { brain.sense(&state_b(), 0, true).unwrap(); }
        brain.feedback(if action == Some(0) { 1.0 } else { 0.0 }, action == Some(0)).unwrap();
        fold(&mut hash, brain.lattice.context_clock as u64);
    }
    for bits in forward_weights(&brain) { fold(&mut hash, bits); }
    for (labile, stable) in lattice_weights(&brain) {
        fold(&mut hash, labile);
        fold(&mut hash, stable);
    }
    let (words, index) = brain.decision_state();
    for word in words { fold(&mut hash, word as u64); }
    fold(&mut hash, index as u64);
    // Captured from merged checkpoint f341205 before adding the theta sweep.
    assert_eq!(hash, 0x7b5160f1cf36004f);
}

fn chain_state(index: usize) -> Vec<String> { vec![format!("chain:{index}")] }

/// Experience-only latent world: action 0 advances along the chain, action 1
/// enters an unrewarded self-loop. Then value the goal in isolation, avoiding TD
/// reward propagation into intermediate states. No neural context reset is used.
fn learned_chain(goal: usize) -> Brain {
    let mut config = vte_config(23);
    config.vte_value_gain = 0.0;
    config.vte_change_gain = 0.0;
    config.reward_td = false;
    config.bias_credit = false;
    let mut brain = Brain::new(config).unwrap();
    let dead_end = goal + 1;
    for _ in 0..400 {
        brain.start_episode();
        let mut state = 0;
        for turn in 0..12 {
            let action = brain.choose(&chain_state(state), 0, true).unwrap();
            state = if state != dead_end && action == Some(0) { state + 1 } else { dead_end };
            brain.sense(&chain_state(state), 0, true).unwrap();
            let terminal = state == goal || turn == 11;
            brain.feedback(0.0, terminal).unwrap();
            if terminal { break; }
        }
    }
    brain.advance(256, true).unwrap();
    for _ in 0..80 {
        brain.sense(&chain_state(goal), 0, true).unwrap();
        brain.feedback(1.0, true).unwrap();
    }
    brain.vte_value_gain = 2.0;
    brain.vte_change_gain = 0.0;
    brain.sense(&chain_state(0), 0, false).unwrap();
    brain
}

fn learned_spiking_chain(goal: usize) -> Brain {
    let mut config = spiking_config(23);
    config.reward_td = false;
    config.bias_credit = false;
    let mut brain = Brain::new(config).unwrap();
    let dead_end = goal + 1;
    for _ in 0..400 {
        brain.start_episode();
        let mut state = 0;
        for turn in 0..12 {
            let action = brain.choose(&chain_state(state), 0, true).unwrap();
            state = if state != dead_end && action == Some(0) { state + 1 } else { dead_end };
            brain.sense(&chain_state(state), 0, true).unwrap();
            let terminal = state == goal || turn == 11;
            brain.feedback(0.0, terminal).unwrap();
            if terminal { break; }
        }
    }
    brain.advance(256, true).unwrap();
    for _ in 0..80 {
        brain.sense(&chain_state(goal), 0, true).unwrap();
        brain.feedback(1.0, true).unwrap();
    }
    brain.vte_value_gain = 2.0;
    brain.vte_change_gain = 0.0;
    brain.sense(&chain_state(0), 0, false).unwrap();
    brain
}

#[test]
fn spiking_vte_uses_dendritic_weights_without_growing_the_lattice_graph() {
    let mut brain = Brain::new(spiking_config(17)).unwrap();
    let mut control_config = spiking_config(17);
    control_config.spiking_vte = false;
    let mut control = Brain::new(control_config).unwrap();
    let counts = explore_loop(&mut brain, 400, None);
    let control_counts = explore_loop(&mut control, 400, None);
    assert!(counts.iter().flatten().all(|&n| n > 5), "all loop transitions should be experienced: {counts:?}");
    assert_eq!(counts, control_counts, "the opt-in rollout mode must not alter learning or action selection with zero VTE gains");
    let topology = |brain: &Brain| brain.lattice.nodes.iter().map(|node| (
        node.pos,
        node.neighbours.clone(),
        node.links.iter().map(|link| link.target).collect::<Vec<_>>(),
    )).collect::<Vec<_>>();
    assert_eq!(topology(&brain), topology(&control), "spiking_vte must retain the #43 lattice topology");
    assert_eq!(
        brain.lattice.prediction.as_ref().unwrap().forward.as_ref().unwrap().conjunctive,
        control.lattice.prediction.as_ref().unwrap().forward.as_ref().unwrap().conjunctive,
        "dendritic state-action weights use the existing #43 forward model",
    );
    for _ in 0..20 {
        brain.sense(&state_b(), 0, true).unwrap();
        brain.feedback(1.0, true).unwrap();
        control.sense(&state_b(), 0, true).unwrap();
        control.feedback(1.0, true).unwrap();
    }
    assert_eq!(topology(&brain), topology(&control));
    let rollout = brain.vte_probe(0).unwrap();
    assert!(rollout.iter().any(|p| p.spiking_feature_spikes > 0),
        "learned dendritic currents must produce feature spikes: {rollout:?}");
}

#[test]
fn spiking_vte_frozen_probe_preserves_state_and_selects_rewarded_downstream_trajectory() {
    let brain = learned_spiking_chain(2);
    let clock = brain.lattice.context_clock;
    let rng = brain.rng.state();
    let lattice_rng = brain.lattice.rng.state();
    let prediction_rng = brain.lattice.prediction.as_ref().unwrap().rng.state();
    let spikes = brain.lattice.spikes.clone();
    let nodes = format!("{:?}", brain.lattice.nodes);
    let rollout = brain.vte_probe(0).unwrap();
    assert!(rollout[0].spiking_feature_spikes > 0, "the chosen first action must produce a feature spike: {rollout:?}");
    assert!(rollout.iter().all(|p| p.spiking_feature_spikes > 0));
    assert!(rollout[0].score > rollout[1].score,
        "the action leading to the rewarded downstream state should score higher: {rollout:?}");
    assert_eq!(brain.lattice.context_clock, clock);
    assert_eq!(brain.rng.state(), rng);
    assert_eq!(brain.lattice.rng.state(), lattice_rng);
    assert_eq!(brain.lattice.prediction.as_ref().unwrap().rng.state(), prediction_rng);
    assert_eq!(brain.lattice.spikes, spikes);
    assert_eq!(format!("{:?}", brain.lattice.nodes), nodes, "weights and live neuronal state must be unchanged");
}

#[test]
fn adaptive_sweep_reaches_a_learned_landmark_beyond_one_step() {
    let mut brain = learned_chain(2);
    let immediate = brain.vte_probe(0).unwrap();
    assert!(immediate.iter().all(|p| p.value.abs() < 0.05), "intermediate states must not already carry goal value: {immediate:?}");
    brain.vte_max_depth = 6;
    brain.vte_rollout_depth = 6;
    let sweep = brain.vte_probe(0).unwrap();
    assert_eq!(sweep[0].depth, 2, "{sweep:?}");
    assert_eq!(sweep[0].value_depth, 2);
    assert_eq!(sweep[0].stop_reason, "landmark");
    assert!(sweep[0].value > 0.4 && sweep[1].value.abs() < 0.05, "{sweep:?}");
    assert_eq!(sweep[0].first_change.to_bits(), immediate[0].first_change.to_bits());
    for seed in 0..32 {
        let mut probe = brain.clone();
        probe.seed_decisions(seed);
        assert_eq!(probe.choose(&chain_state(0), 0, false).unwrap(), Some(0), "frozen seed {seed}");
    }
}

#[test]
fn explicit_two_step_rollout_backs_up_only_a_confident_learned_chain() {
    let mut brain = learned_chain(2);
    brain.vte_max_depth = 6;
    brain.vte_rollout_depth = 1;
    let one_step = brain.vte_probe(0).unwrap();
    assert_eq!(one_step[0].depth, 1, "depth one must retain the immediate outcome: {one_step:?}");
    assert!(one_step[0].value.abs() < 0.05);

    brain.vte_rollout_depth = 2;
    let two_step = brain.vte_probe(0).unwrap();
    assert_eq!(two_step[0].depth, 2, "the learned continuation should be evaluated: {two_step:?}");
    assert_eq!(two_step[0].value_depth, 2);
    assert!(two_step[0].value > one_step[0].value + 0.4, "{one_step:?} -> {two_step:?}");

    let goal = fast_cell(&brain, "chain:2");
    brain.lattice.prediction.as_mut().unwrap().forward.as_mut().unwrap()
        .error_var.insert(goal, 1.0);
    let uncertain = brain.vte_probe(0).unwrap();
    assert_eq!(uncertain[0].stop_reason, "precision", "{uncertain:?}");
    assert!(uncertain[0].value.abs() < 0.05, "low-precision downstream value must not be backed up: {uncertain:?}");
}

#[test]
fn uncertain_downstream_assembly_cannot_back_up_a_distant_reward() {
    let mut brain = learned_chain(3);
    brain.vte_max_depth = 6;
    brain.vte_rollout_depth = 6;
    let clean = brain.vte_probe(0).unwrap();
    assert_eq!(clean[0].depth, 3, "{clean:?}");
    assert!(clean[0].value > 0.4);
    // Explicit uncertainty ablation on the intermediate C assembly. It must
    // stop before C can serve as input to a hallucinated goal prediction.
    let c = fast_cell(&brain, "chain:2");
    brain.lattice.prediction.as_mut().unwrap().forward.as_mut().unwrap().error_var.insert(c, 1.0);
    let blurred = brain.vte_probe(0).unwrap();
    assert_eq!(blurred[0].depth, 2, "{blurred:?}");
    assert_eq!(blurred[0].stop_reason, "precision");
    assert!(blurred[0].mean_precision < 0.60);
    assert!(blurred[0].value.abs() < 0.05, "rejected steps cannot contribute peak value: {blurred:?}");
}

#[test]
fn covert_sweeps_are_read_only_and_braked_first_steps_stop_immediately() {
    let mut brain = learned_chain(2);
    brain.vte_max_depth = 6;
    brain.vte_rollout_depth = 6;
    let nodes = format!("{:?}", brain.lattice.nodes);
    let forward = forward_weights(&brain);
    let model = brain.lattice.prediction.as_ref().unwrap().forward.as_ref().unwrap().clone();
    let spikes = brain.lattice.spikes.clone();
    let clock = brain.lattice.context_clock;
    let rng = brain.decision_state();
    let diagnostic = brain.last_vte.clone();
    for _ in 0..5 { brain.vte_probe(0).unwrap(); }
    assert_eq!(format!("{:?}", brain.lattice.nodes), nodes);
    assert_eq!(forward_weights(&brain), forward);
    let after = brain.lattice.prediction.as_ref().unwrap().forward.as_ref().unwrap();
    assert_eq!(after.visits, model.visits);
    assert_eq!(after.prev_features, model.prev_features);
    assert_eq!(after.prev_efference, model.prev_efference);
    assert_eq!(after.updates, model.updates);
    assert_eq!(brain.lattice.spikes, spikes);
    assert_eq!(brain.lattice.context_clock, clock);
    assert_eq!(brain.decision_state(), rng);
    assert_eq!(brain.last_vte, diagnostic);
    assert!(brain.vte_probe(1).is_err());
    // Privileged test intervention: a full initial-state brake makes the first
    // step stall, even though its learned forward prediction still leads onward.
    brain.failed_action_brake = 3.5;
    let motor = brain.controllers[0][0];
    let (source, factor) = brain.readout_sources().into_iter()
        .find(|&(source, _)| brain.lattice.nodes[source].kind.is_credit()
            && brain.lattice.nodes[source].link(motor).is_some()).unwrap();
    brain.lattice.nodes[source].link_mut(motor).unwrap().failure_brake = 3.5 / factor;
    let braked = brain.vte_probe(0).unwrap();
    assert_eq!(braked[0].depth, 1);
    assert_eq!(braked[0].stop_reason, "stall");
    assert_eq!(braked[0].first_change, 0.0);
    assert!(braked[0].value.abs() < 0.05);
}

#[test]
fn theta_depth_is_bounded_and_one_is_the_default() {
    assert_eq!(Config::default().vte_max_depth, 1);
    assert_eq!(Config::default().vte_rollout_depth, 1);
    for depth in [0, 13, usize::MAX] {
        let mut config = vte_config(1);
        config.vte_max_depth = depth;
        assert!(Brain::new(config).is_err());
    }
    for depth in [1, 6, 12] {
        let mut config = vte_config(1);
        config.vte_max_depth = depth;
        assert!(Brain::new(config).is_ok());
    }
    for depth in [0, 13, usize::MAX] {
        let mut config = vte_config(1);
        config.vte_rollout_depth = depth;
        assert!(Brain::new(config).is_err());
    }
    for depth in [1, 2, 12] {
        let mut config = vte_config(1);
        config.vte_rollout_depth = depth;
        assert!(Brain::new(config).is_ok());
    }
}

#[test]
fn sweep_depth_bounds_a_confident_multi_state_cycle() {
    let mut brain = exploring(5);
    explore_loop(&mut brain, 400, None);
    brain.vte_max_depth = 6;
    brain.vte_rollout_depth = 6;
    brain.sense(&state_a(), 0, false).unwrap();
    let predictions = brain.vte_probe(0).unwrap();
    assert_eq!(predictions[0].depth, 6, "{predictions:?}");
    assert_eq!(predictions[0].stop_reason, "max_depth");
    assert_eq!(predictions[1].depth, 1);
    assert_eq!(predictions[1].stop_reason, "stall");
}
