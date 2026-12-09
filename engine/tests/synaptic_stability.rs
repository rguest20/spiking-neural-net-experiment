mod common;

use spikebrain_engine::brain::Brain;
use spikebrain_engine::node::Kind;

fn fold(hash: &mut u64, bits: u64) {
    *hash = (*hash ^ bits).wrapping_mul(0x100000001b3);
}

fn fold_neural_state(hash: &mut u64, brain: &Brain) {
    let lattice = &brain.lattice;
    fold(hash, lattice.context_clock as u64);
    let mut cells: Vec<_> = lattice.nodes.iter().enumerate().filter(|(_, cell)| cell.alive).collect();
    cells.sort_unstable_by_key(|(_, cell)| cell.pos);
    for (id, cell) in cells {
        // The golden hash predates the new fixed monitors. Verify their inertness
        // separately while retaining the exact original hash for every old cell.
        if cell.kind == Kind::Conflict {
            assert!(!brain.vte_lookahead);
            assert!(!lattice.spiked[id]);
            assert!(cell.links.is_empty() && cell.neighbours.is_empty());
            assert_eq!(cell.potential, 0.0);
            continue;
        }
        fold(hash, cell.pos.0 as u64);
        fold(hash, cell.pos.1 as u64);
        fold(hash, lattice.spikes.contains(&id) as u64);
        let mut links: Vec<_> = cell.links.iter().collect();
        links.sort_unstable_by_key(|link| lattice.pos(link.target));
        fold(hash, links.len() as u64);
        for link in links {
            assert!(!link.metaplastic);
            assert!(!link.capture_ready);
            assert!(link.soft_capture.is_none());
            let (row, column) = lattice.pos(link.target);
            fold(hash, row as u64);
            fold(hash, column as u64);
            for value in [link.weight, link.labile, link.stable, link.fast] {
                fold(hash, value.to_bits());
            }
        }
    }
}

#[test]
fn symmetric_512_matches_pre_asymmetry_trajectory_bit_for_bit() {
    let mut config = common::td_config(17);
    config.menus = vec![2];
    config.reward_td = false;
    config.synaptic_inertia = 512.0;
    config.competence_gated_inertia = false;
    let mut brain = Brain::new(config).unwrap();

    // Captured from the pre-asymmetry engine. Hash actions, spike membership,
    // topology and the exact floating point bits after feedback and after idle.
    let phase_hashes = [0xe8c5576465b90c66, 0x09702202ed118676, 0xfa71fd8e802029cc];
    let mut hash = 0xcbf29ce484222325;
    for trial in 0..192 {
        let side = trial % 2;
        let phase = trial / 64 % 2;
        let observation = [format!("context:{phase}"), format!("shape:{side}"),
                           format!("background:{}", trial / 2 % 4)];
        let action = brain.choose(&observation, 0, true).unwrap();
        fold(&mut hash, action.map_or(0, |a| a + 1) as u64);
        let reward = if action == Some(side ^ phase) { 1.0 } else { -1.0 };
        brain.feedback(reward, true).unwrap();
        fold_neural_state(&mut hash, &brain);
        brain.advance(4, true).unwrap();
        fold_neural_state(&mut hash, &brain);
        if trial % 64 == 63 {
            assert_eq!(hash, phase_hashes[trial / 64]);
        }
    }
}

#[test]
fn temporal_context_reduces_stable_readout_after_a_different_observation_history() {
    let mut config = common::td_config(17);
    config.menus = vec![2];
    config.reward_td = false;
    config.synaptic_inertia = 512.0;
    config.temporal_context = true;
    let mut brain = Brain::new(config).unwrap();
    brain.sense(&["violet".into(), "square".into()], 0, true).unwrap();
    for _ in 0..96 {
        let action = brain.choose(&["amber".into(), "circle".into()], 0, true).unwrap();
        brain.feedback(if action == Some(0) { 1.0 } else { -1.0 }, true).unwrap();
        brain.advance(4, true).unwrap();
    }
    let (source, target) = brain.lattice.nodes.iter().enumerate().find_map(|(id, cell)| {
        cell.links.iter().find(|link| link.temporal_anchor.is_some() && link.stable > 0.0)
            .map(|link| (id, link.target))
    }).expect("expected a consolidated readout with a context anchor");
    let before = brain.lattice.temporal_gain(brain.lattice.nodes[source].link(target).unwrap());
    for _ in 0..96 {
        brain.sense(&["violet".into(), "square".into()], 0, false).unwrap();
        brain.advance(4, false).unwrap();
    }
    let after = brain.lattice.temporal_gain(brain.lattice.nodes[source].link(target).unwrap());
    assert!(after < before);
}
