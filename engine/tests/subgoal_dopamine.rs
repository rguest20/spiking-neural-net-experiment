//! Endogenous controllable-subgoal dopamine (`subgoal_dopamine_gain`).
//!
//! The environments only present observations, accept actions and return outcomes.
//! The pulse is computed by the brain from its own forward-model precision and
//! habituation of newly appeared sensory relays.

mod common;

use std::path::PathBuf;

use common::features;
use spikebrain_engine::brain::{Brain, Config};
use spikebrain_engine::node::Id;

fn preset(name: &str) -> Config {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../configs").join(format!("{name}.toml"));
    Config::from_toml_file(path).unwrap()
}

fn fold(hash: &mut u64, bits: u64) {
    *hash = (*hash ^ bits).wrapping_mul(0x100000001b3);
}

fn fold_neural_state(hash: &mut u64, brain: &Brain) {
    let lattice = &brain.lattice;
    fold(hash, lattice.context_clock as u64);
    let mut cells: Vec<_> = lattice.nodes.iter().enumerate().filter(|(_, cell)| cell.alive).collect();
    cells.sort_unstable_by_key(|(_, cell)| cell.pos);
    for (id, cell) in cells {
        fold(hash, cell.pos.0 as u64);
        fold(hash, cell.pos.1 as u64);
        fold(hash, lattice.spikes.contains(&id) as u64);
        let mut links: Vec<_> = cell.links.iter().collect();
        links.sort_unstable_by_key(|link| lattice.pos(link.target));
        fold(hash, links.len() as u64);
        for link in links {
            for value in [link.weight, link.labile, link.stable, link.fast] {
                fold(hash, value.to_bits());
            }
        }
    }
}

/// Deterministic xorshift for environment-side randomness only.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn coin(&mut self) -> bool {
        self.next() & 1 == 1
    }
}

/// A tiny three-room prerequisite chain with ambient clutter: in `hall`, action 0
/// enters `store`; in `store`, action 1 picks up `ore`; in `hall` holding ore,
/// action 2 delivers for +1. Every other action leaves the state unchanged.
fn chain_trajectory(config: Config, episodes: usize) -> (u64, Brain) {
    let mut brain = Brain::new(config).unwrap();
    let mut env = Lcg(0x9E3779B97F4A7C15);
    let mut hash = 0xcbf29ce484222325;
    for _ in 0..episodes {
        brain.start_episode();
        let (mut room, mut holding) = ("hall", "none");
        for step in 0..8 {
            let mut observation = vec![format!("room:{room}"), format!("holding:{holding}")];
            if env.coin() { observation.push("dust:mote".into()); }
            if env.coin() { observation.push("clock:tick".into()); }
            let action = brain.choose(&observation, 0, true).unwrap();
            fold(&mut hash, action.map_or(0, |a| a + 1) as u64);
            let (reward, terminal) = match (room, holding, action) {
                ("hall", "none", Some(0)) => { room = "store"; (0.0, false) }
                ("store", "none", Some(1)) => { holding = "ore"; (0.0, false) }
                ("store", _, Some(0)) => { room = "hall"; (0.0, false) }
                ("hall", "ore", Some(2)) => (1.0, true),
                _ if step == 7 => (-1.0, true),
                _ => (0.0, false),
            };
            brain.feedback(reward, terminal).unwrap();
            if terminal { break; }
        }
        fold_neural_state(&mut hash, &brain);
    }
    (hash, brain)
}

fn subgoal_config(seed: i128, gain: f64) -> Config {
    let mut config = common::td_config(seed);
    config.menus = vec![2];
    config.systems = vec!["reward".into(), "prediction".into()];
    config.conjunctions = false;
    config.sensory_memory = 0;
    config.vte_lookahead = true;
    config.subgoal_dopamine_gain = gain;
    config
}

fn relay(brain: &Brain, feature: &str) -> Id {
    let receptor = brain.receptors[&(0, vec![feature.to_owned()])];
    brain.lattice.nodes[receptor].neighbours[0]
}

fn precision(brain: &Brain, feature: &str) -> f64 {
    let relay = relay(brain, feature);
    brain.forward_precision().into_iter().find(|&(r, _)| r == relay).unwrap().1
}

/// One unrewarded episode: in A, action 0 reaches milestone M; action 1 ends the episode.
/// Returns whether M was reached.
fn milestone_episode(brain: &mut Brain) -> bool {
    brain.start_episode();
    let reached = brain.choose(&features(&["room:a"]), 0, true).unwrap() == Some(0);
    if reached {
        brain.choose(&features(&["room:m"]), 0, true).unwrap();
    }
    brain.feedback(0.0, true).unwrap();
    reached
}

#[test]
fn a_controllable_milestone_releases_actor_only_dopamine_for_the_action_that_reached_it() {
    let mut brain = Brain::new(subgoal_config(17, 0.35)).unwrap();
    let mut reached = 0;
    for _ in 0..240 {
        reached += milestone_episode(&mut brain) as usize;
    }
    assert!(reached >= 40, "the milestone must be experienced repeatedly ({reached})");
    assert!(precision(&brain, "room:m") >= 0.70, "precision {}", precision(&brain, "room:m"));
    assert!(brain.subgoal_pulses_fired > 0);
    assert!(brain.subgoal_reward_total > 0.0);

    // Continue to the next A -> 0 decision, then compare against a matched twin whose
    // subgoal dopamine is silenced just before the milestone observation.
    loop {
        brain.start_episode();
        if brain.choose(&features(&["room:a"]), 0, true).unwrap() == Some(0) { break; }
        brain.feedback(0.0, true).unwrap();
    }
    let mut control = brain.clone();
    control.subgoal_dopamine_gain = 0.0;
    let fired = brain.subgoal_pulses_fired;
    for twin in [&mut brain, &mut control] {
        twin.sense(&features(&["room:m"]), 0, true).unwrap();
    }
    let pulse = brain.pending_subgoal_reward;
    assert!(pulse > 0.0 && pulse <= 0.50, "pulse {pulse}");
    assert_eq!(control.pending_subgoal_reward, 0.0);
    for twin in [&mut brain, &mut control] {
        twin.motor_step(0, true).unwrap();
    }
    assert_eq!(brain.subgoal_pulses_fired, fired + 1);
    let td = |b: &Brain| b.lattice.reward.as_ref().unwrap().last_td_error;
    assert!((td(&brain) - td(&control) - pulse).abs() < 1e-12);

    // The actor contact from A to the chosen action gains; the critic's value of A does not.
    let (a, motor) = (relay(&brain, "room:a"), brain.controllers[0][0]);
    let weight = |b: &Brain| b.lattice.nodes[a].link(motor).unwrap().weight;
    assert!(weight(&brain) > weight(&control), "{} <= {}", weight(&brain), weight(&control));
    let value = |b: &Brain| b.lattice.reward.as_ref().unwrap().value_of(&b.lattice, &[a]);
    assert_eq!(value(&brain), value(&control));
}

#[test]
fn unpredictable_flickering_clutter_never_releases_subgoal_dopamine() {
    let mut brain = Brain::new(subgoal_config(29, 0.35)).unwrap();
    let mut env = Lcg(0xD1B54A32D192ED03);
    let mut flickers = 0;
    for step in 0..600 {
        let mut observation = features(&["room:a"]);
        if env.coin() {
            observation.push("flicker:on".into());
            flickers += 1;
        }
        brain.choose(&observation, 0, true).unwrap();
        brain.feedback(0.0, step % 50 == 49).unwrap();
    }
    assert!(flickers > 250);
    assert!(precision(&brain, "flicker:on") < 0.70, "precision {}", precision(&brain, "flicker:on"));
    assert_eq!(brain.subgoal_pulses_fired, 0);
    assert_eq!(brain.subgoal_reward_total, 0.0);
}

#[test]
fn zero_gain_presets_match_the_pre_subgoal_engine_bit_for_bit() {
    // Captured from the engine before subgoal dopamine existed.
    // #37 promoted reward_td and #43 later promoted local + tonic; pin both off
    // for the pre-promotion trajectories. dungeon_brake_3_5 retains the old
    // integrated_default configuration by name.
    let without_td = |name| {
        let mut config = preset(name);
        config.reward_td = false;
        config
    };
    let referee_before_promotions = |reward_td| {
        let mut config = preset("vte_referee_td");
        config.reward_td = reward_td;
        config.tonic_motor_drive = false;
        config
    };
    let mut subgoal_off = preset("subgoal_referee");
    subgoal_off.subgoal_dopamine_gain = 0.0;
    let cases = [("dungeon_brake_3_5", without_td("dungeon_brake_3_5"), 0xb86cc31b219e3d8a_u64),
                 ("vte_referee before tonic promotion", referee_before_promotions(false), 0xfbf1a79bcb88aba8),
                 ("vte_referee + reward_td before tonic promotion", referee_before_promotions(true), 0x88e9d3cccb8c1a2a),
                 ("subgoal_referee at zero gain", subgoal_off, 0x88e9d3cccb8c1a2a)];
    for (name, config, expected) in cases {
        let (hash, brain) = chain_trajectory(config, 24);
        assert_eq!(hash, expected, "{name}");
        assert_eq!((brain.subgoal_pulses_fired, brain.subgoal_reward_total), (0, 0.0), "{name}");
    }
    let (hash, brain) = chain_trajectory(preset("subgoal_referee"), 24);
    assert_ne!(hash, 0x88e9d3cccb8c1a2a);
    assert!(brain.subgoal_pulses_fired > 0);
}

#[test]
fn subgoal_dopamine_requires_td_prediction_and_a_forward_model() {
    assert!(Brain::new(subgoal_config(1, -0.1)).is_err());
    assert!(Brain::new(subgoal_config(1, f64::NAN)).is_err());
    let mut no_td = subgoal_config(1, 0.35);
    no_td.reward_td = false;
    assert!(Brain::new(no_td).is_err());
    let mut no_forward = subgoal_config(1, 0.35);
    no_forward.vte_lookahead = false;
    assert!(Brain::new(no_forward).is_err());
}
