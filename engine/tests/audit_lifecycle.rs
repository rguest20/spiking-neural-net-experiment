//! Lifecycle of temporal-difference and frustration state across outcomes, sleep and credit cancellation.

mod common;

use common::{features, td_config};
use spikebrain_engine::brain::Brain;

fn warm(brain: &mut Brain, decisions: usize) {
    for i in 0..decisions {
        let cue = [format!("f{}", i % 4), format!("g{}", i % 3)];
        brain.choose(&cue, 0, true).unwrap();
        if i % 3 == 2 {
            brain.feedback(if i % 2 == 1 { 1.0 } else { -1.0 }, true).unwrap();
        }
    }
}

fn td_value(brain: &Brain) -> Option<f64> {
    brain.lattice.reward.as_ref().unwrap().td_value
}

fn td_updates(brain: &Brain) -> i64 {
    brain.lattice.reward.as_ref().unwrap().td_updates
}

#[test]
fn non_terminal_outcome_continues_the_temporal_difference_chain() {
    let mut brain = Brain::new(td_config(3)).unwrap();
    warm(&mut brain, 30);
    brain.choose(&features(&["f1", "g1"]), 0, true).unwrap();
    let previous = td_value(&brain).expect("a learning decision opens the chain");
    brain.feedback(0.5, false).unwrap();
    assert_eq!(td_value(&brain), Some(previous), "an outcome within an episode must not close the chain");
    let updates = td_updates(&brain);
    brain.choose(&features(&["f2", "g0"]), 0, true).unwrap();
    assert_eq!(td_updates(&brain), updates + 1);
    // The next comparison includes the intermediate outcome: r + gamma * V(s') - V(s).
    let system = brain.lattice.reward.as_ref().unwrap();
    let expected = 0.5 + system.td_discount * td_value(&brain).unwrap() - previous;
    assert!((system.last_td_error - expected).abs() < 1e-12, "{} != {expected}", system.last_td_error);
}

#[test]
fn terminal_outcome_closes_the_temporal_difference_chain() {
    let mut brain = Brain::new(td_config(3)).unwrap();
    warm(&mut brain, 30);
    brain.choose(&features(&["f1", "g1"]), 0, true).unwrap();
    brain.feedback(0.5, true).unwrap();
    assert_eq!(td_value(&brain), None);
    let updates = td_updates(&brain);
    brain.choose(&features(&["f2", "g0"]), 0, true).unwrap();
    assert_eq!(td_updates(&brain), updates);
}

#[test]
fn frustration_growth_observes_only_actual_comparisons() {
    let mut config = td_config(5);
    config.frustration_gain = 1.0;
    config.frustration_mode = "growth".into();
    let mut brain = Brain::new(config).unwrap();
    warm(&mut brain, 40);
    let cue = features(&["f1", "g1", "f2"]);
    brain.choose(&cue, 0, true).unwrap();
    brain.choose(&cue, 0, true).unwrap();
    brain.sleep(false, 1000, 0.04, 8).unwrap();
    let before = brain.frustration_growth.as_ref().unwrap().pairs.clone();
    let updates = td_updates(&brain);
    brain.choose(&cue, 0, true).unwrap();
    assert_eq!(td_updates(&brain), updates, "sleep closes the chain, so no comparison is made");
    let after = &brain.frustration_growth.as_ref().unwrap().pairs;
    for (pair, statistic) in after {
        let old = before.get(pair).expect("no new pair without a comparison");
        assert_eq!((old.error, old.count), (statistic.error, statistic.count), "pair {pair:?} changed");
    }
}

#[test]
fn cancelling_pending_credit_discards_reward_tags_and_the_open_chain() {
    let mut brain = Brain::new(td_config(7)).unwrap();
    warm(&mut brain, 30);
    brain.choose(&features(&["f1", "g2"]), 0, true).unwrap();
    assert!(!brain.lattice.reward.as_ref().unwrap().eligibility.is_empty());
    brain.cancel_pending_credit();
    let system = brain.lattice.reward.as_ref().unwrap();
    assert!(system.eligibility.is_empty(), "actor tags survived cancellation");
    assert_eq!(system.td_value, None, "the decision chain survived cancellation");
    let updates = td_updates(&brain);
    brain.choose(&features(&["f0", "g0"]), 0, true).unwrap();
    assert_eq!(td_updates(&brain), updates);
}
