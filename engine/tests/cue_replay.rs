//! Endogenous cue-triggered, motor-suppressed pattern-completion replay.
mod common;

use common::{features, td_config};
use spikebrain_engine::brain::Brain;

fn configured(enabled: bool) -> Brain {
    let mut config = td_config(41);
    config.menus = vec![3];
    config.cue_triggered_replay = enabled;
    Brain::new(config).unwrap()
}

fn familiarize_last_cue(brain: &mut Brain) {
    for &source in &brain.last_decision_sources {
        for link in &mut brain.lattice.nodes[source].links {
            link.stable = 0.30;
            link.refresh_weight();
        }
    }
}

#[test]
fn familiar_conflict_replays_without_actions_or_synthetic_reward() {
    let mut brain = configured(true);
    brain.choose(&features(&["familiar"]), 0, true).unwrap();
    familiarize_last_cue(&mut brain);
    brain.lattice.reward.as_mut().unwrap().stable_writes_paused = true;
    let feedback_before = brain.lattice.reward.as_ref().unwrap().feedback_count;
    let td_before = brain.lattice.reward.as_ref().unwrap().td_updates;
    let replay_ticks_before = brain.lattice.prediction.as_ref().unwrap().replay_ticks;

    brain.feedback(0.0, false).unwrap();

    let prediction = brain.lattice.prediction.as_ref().unwrap();
    assert_eq!(prediction.cue_replay_bursts, 1);
    assert_eq!(prediction.replay_ticks - replay_ticks_before, 4);
    assert!(prediction.cue_replay_reactivated_contacts > 0);
    assert_eq!(brain.lattice.reward.as_ref().unwrap().feedback_count - feedback_before, 1);
    assert_eq!(brain.lattice.reward.as_ref().unwrap().td_updates, td_before);
    assert!(brain.controllers.iter().flatten().all(|&motor| !brain.lattice.spiked[motor]));
}

#[test]
fn novel_cues_and_frozen_probes_do_not_trigger_replay() {
    let mut novel = configured(true);
    novel.choose(&features(&["novel"]), 0, true).unwrap();
    novel.lattice.reward.as_mut().unwrap().stable_writes_paused = true;
    novel.feedback(0.0, false).unwrap();
    assert_eq!(novel.lattice.prediction.as_ref().unwrap().cue_replay_bursts, 0);

    let mut routine = configured(true);
    routine.choose(&features(&["familiar"]), 0, true).unwrap();
    familiarize_last_cue(&mut routine);
    routine.lattice.reward.as_mut().unwrap().stable_writes_paused = false;
    routine.feedback(0.0, false).unwrap();
    assert_eq!(routine.lattice.prediction.as_ref().unwrap().cue_replay_bursts, 0);

    let mut frozen = configured(true);
    frozen.choose(&features(&["familiar"]), 0, false).unwrap();
    familiarize_last_cue(&mut frozen);
    frozen.lattice.reward.as_mut().unwrap().stable_writes_paused = true;
    frozen.feedback(0.0, false).unwrap();
    assert_eq!(frozen.lattice.prediction.as_ref().unwrap().cue_replay_bursts, 0);
}

#[test]
fn disabled_replay_counter_does_not_change_control_trajectory() {
    let mut control = configured(false);
    let mut probe = configured(false);
    for i in 0..40 {
        let cue = features(&[if i % 2 == 0 { "a" } else { "b" }]);
        assert_eq!(control.choose(&cue, 0, true).unwrap(), probe.choose(&cue, 0, true).unwrap());
        control.feedback(if i % 3 == 0 { -1.0 } else { 0.0 }, false).unwrap();
        probe.feedback(if i % 3 == 0 { -1.0 } else { 0.0 }, false).unwrap();
    }
    assert_eq!(control.lattice.spikes, probe.lattice.spikes);
    assert_eq!(control.decision_state(), probe.decision_state());
    assert_eq!(control.lattice.reward.as_ref().unwrap().feedback_count,
               probe.lattice.reward.as_ref().unwrap().feedback_count);
}
