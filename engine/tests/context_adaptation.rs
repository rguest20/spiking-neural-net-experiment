//! Spike-frequency adaptation, ported from the Python reference's
//! `tests/test_context_adaptation.py`.
//!
//! The Rust lattice is always sparse, so the former dense-versus-sparse
//! comparison is a sparse-only check of the same expected values.

use spikebrain_engine::lattice::{ContextMode, Currents, Lattice};
use spikebrain_engine::node::{Kind, Node};

fn node(adaptation_rate: f64, adaptation_decay: f64) -> Node {
    let mut node = Node::new((0, 0), Kind::Plain, vec![]);
    node.adaptation_rate = adaptation_rate;
    node.adaptation_decay = adaptation_decay;
    node
}

#[test]
fn recent_spiking_temporarily_changes_a_nodes_response() {
    let mut baseline = node(0.0, 0.8);
    baseline.refractory_ticks = 0;
    let mut adaptive = node(1.0, 0.5);
    adaptive.refractory_ticks = 0;
    assert!(baseline.integrate(1.0, false, 1));
    assert!(adaptive.integrate(1.0, false, 1));
    assert!(baseline.integrate(1.0, false, 2));
    assert!(!adaptive.integrate(1.0, false, 2));
    assert_eq!(adaptive.adaptation, 0.5);
    assert!(adaptive.integrate(1.0, false, 3));
}

#[test]
fn context_decays_while_idle_in_the_sparse_lattice() {
    let mut lattice = Lattice::new(ContextMode::parse("off").unwrap(), false);
    let cell = lattice.add_node(node(1.0, 0.5)).unwrap();
    let none = Currents::new();
    let expected = [(vec![cell], 1.0), (vec![], 0.5), (vec![], 0.25), (vec![], 0.125), (vec![], 0.0625)];
    for (stimulus, adaptation) in expected {
        lattice.tick(&stimulus, false, &[], &none).unwrap();
        assert_eq!(lattice.spikes, stimulus);
        assert_eq!(lattice.nodes[cell].adaptation, adaptation);
    }
    assert!(lattice.pending[cell]);
    assert_eq!(lattice.pending_list, vec![cell]);
    for _ in 0..20 {
        lattice.tick(&[], false, &[], &none).unwrap();
        assert!(lattice.spikes.is_empty());
    }
    assert_eq!(lattice.nodes[cell].adaptation, 0.0);
    assert!(!lattice.pending[cell]);
    assert!(lattice.pending_list.is_empty());
    lattice.tick(&[cell], false, &[], &none).unwrap();
    lattice.reset_activity();
    assert_eq!(lattice.nodes[cell].adaptation, 0.0);
    assert!(!lattice.pending[cell]);
    assert!(lattice.pending_list.is_empty());
}
