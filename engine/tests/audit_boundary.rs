//! Configuration and index invariants at the engine boundary: errors, never panics or silent acceptance.

mod common;

use common::{features, plain_config, td_config};
use spikebrain_engine::brain::{Brain, Config};

fn rejects(label: &str, change: impl FnOnce(&mut Config)) {
    let mut config = plain_config();
    change(&mut config);
    assert!(Brain::new(config).is_err(), "{label} was accepted");
}

#[test]
fn invalid_configurations_are_rejected() {
    rejects("no menus", |c| c.menus = vec![]);
    rejects("an empty menu", |c| c.menus = vec![3, 0]);
    rejects("zero relay copies", |c| c.relay_copies = 0);
    rejects("unknown plasticity", |c| c.plasticity = "bogus".into());
    rejects("unknown curiosity", |c| c.curiosity = "bogus".into());
    rejects("unknown exploration", |c| c.exploration = "bogus".into());
    rejects("unknown credit", |c| c.credit = "bogus".into());
    rejects("unknown system", |c| { c.associative = true; c.systems = vec!["bogus".into()]; });
    rejects("repeated system", |c| { c.associative = true; c.systems = vec!["reward".into(), "reward".into()]; });
    rejects("systems without associative recurrence", |c| c.systems = vec!["reward".into()]);
    rejects("associative and self-recurrent", |c| { c.associative = true; c.recurrent_context = true; });
    rejects("covariance with action credit", |c| { c.plasticity = "covariance".into(); c.credit = "action".into(); });
    rejects("value with relay credit", |c| c.plasticity = "value".into());
    rejects("non-positive recency gain", |c| c.action_recency_gain = 0.0);
    rejects("recency decay of one", |c| c.action_recency_decay = 1.0);
    rejects("readout decay without associative", |c| c.readout_decay = Some(0.5));
    let without_reward = |c: &mut Config| { c.associative = true; c.systems = vec!["short-term".into()]; };
    rejects("conjunctions without reward", |c| { without_reward(c); c.conjunctions = true; });
    rejects("sensory memory without reward", |c| { without_reward(c); c.sensory_memory = 4; });
    rejects("inhibitory readout without reward", |c| { without_reward(c); c.inhibitory_readout = true; });
    rejects("TD without reward", |c| { without_reward(c); c.reward_td = true; });
    rejects("surprise exploration without reward", |c| { without_reward(c); c.surprise_exploration = 1.0; });
    rejects("novelty without TD", |c| { *c = td_config(1); c.reward_td = false; c.novelty_gain = 0.2; });
    rejects("frustration without TD", |c| { *c = td_config(1); c.reward_td = false; c.frustration_gain = 0.5; });
    rejects("growth frustration without conjunctions",
            |c| { *c = td_config(1); c.conjunctions = false; c.frustration_gain = 0.5; c.frustration_mode = "growth".into(); });
    rejects("learned release without sensory memory",
            |c| { *c = td_config(1); c.sensory_memory = 0; c.memory_action_reset = false; c.learned_memory_release = true; });
    rejects("learned release with fixed action reset", |c| { *c = td_config(1); c.learned_memory_release = true; });
    rejects("local release without a learned gate", |c| { *c = td_config(1); c.memory_release_scope = "local".into(); });
    rejects("non-finite TD discount", |c| { *c = td_config(1); c.td_discount = f64::NAN; });
    rejects("negative endogenous omission threshold", |c| c.endogenous_omission_threshold = -0.1);
    assert!(Brain::new(plain_config()).is_ok());
    assert!(Brain::new(td_config(1)).is_ok());
}

#[test]
fn invalid_menus_ticks_and_rewards_are_rejected() {
    let mut brain = Brain::new(plain_config()).unwrap();
    assert!(brain.sense(&features(&["x"]), 1, true).is_err());
    assert!(brain.choose(&features(&["x"]), 7, true).is_err());
    assert!(brain.motor_step(1, true).is_err());
    assert!(brain.register_action_group(0).is_err());
    assert!(brain.advance(-1, true).is_err());
    assert!(brain.feedback(f64::NAN, true).is_err());
    // Valid use still works after rejected calls.
    assert!(brain.choose(&features(&["x"]), 0, true).is_ok());
}
