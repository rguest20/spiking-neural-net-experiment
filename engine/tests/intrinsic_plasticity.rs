//! Sleep-time threshold regulation and motor competition, ported from the
//! hand-built lattice tests in the Python reference's
//! `tests/test_intrinsic_plasticity.py` (`IntrinsicLattice` and
//! `SpikingLattice(sparse=True)`).

use spikebrain_engine::lattice::{ContextMode, Currents, Lattice};
use spikebrain_engine::node::{Kind, Node};

fn assert_almost_equal(actual: f64, expected: f64) {
    assert!((actual - expected).abs() <= 0.5e-7, "{actual} != {expected} within 7 places");
}

fn lattice() -> Lattice {
    Lattice::new(ContextMode::parse("off").unwrap(), false)
}

/// `IntrinsicLattice(..., regulate_thresholds=True)`: every non-fixed cell is regulated.
fn regulating_lattice() -> Lattice {
    let mut lattice = lattice();
    lattice.intrinsic_enabled = true;
    lattice.intrinsic_regulate = true;
    lattice.intrinsic_learning = true;
    lattice
}

#[test]
fn motor_selection_uses_each_nodes_membrane_retention() {
    let mut lattice = lattice();
    let mut weak = Node::new((0, 0), Kind::Plain, vec![]);
    weak.potential = 0.9;
    weak.membrane_retention = 0.1;
    let mut strong = Node::new((0, 1), Kind::Plain, vec![]);
    strong.potential = 0.8;
    strong.membrane_retention = 0.9;
    let weak = lattice.add_node(weak).unwrap();
    let strong = lattice.add_node(strong).unwrap();
    let mut currents = Currents::new();
    currents.set(weak, 0.5);
    currents.set(strong, 0.5);
    lattice.tick(&[], false, &[weak, strong], &currents).unwrap();
    assert_eq!(lattice.spikes, vec![strong]);
}

#[test]
fn threshold_regulation_is_local_bounded_reversible_and_freezable() {
    let mut lattice = regulating_lattice();
    let mut active = Node::new((0, 0), Kind::Plain, vec![]);
    active.refractory_ticks = 0;
    let active = lattice.add_node(active).unwrap();
    let idle = lattice.add_node(Node::new((0, 1), Kind::Plain, vec![])).unwrap();
    let none = Currents::new();
    for _ in 0..50 {
        for _ in 0..4 {
            lattice.tick(&[active], false, &[], &none).unwrap();
        }
        lattice.intrinsic_sleep();
    }
    assert_eq!(lattice.nodes[active].threshold, 1.1);
    assert_eq!(lattice.nodes[idle].threshold, 1.0);

    let mut weak_drive = Currents::new();
    weak_drive.set(active, 0.05);
    for _ in 0..4 {
        lattice.tick(&[], false, &[], &weak_drive).unwrap();
    }
    assert_eq!(lattice.intrinsic_sleep(), 1);
    assert_almost_equal(lattice.nodes[active].threshold, 1.0975);

    lattice.intrinsic_learning = false;
    for _ in 0..4 {
        lattice.tick(&[active], false, &[], &none).unwrap();
    }
    assert_eq!(lattice.intrinsic_sleep(), 0);
    assert_almost_equal(lattice.nodes[active].threshold, 1.0975);
}

#[test]
fn sleep_regulates_a_growing_lattice_without_changing_fixed_inputs() {
    let mut lattice = regulating_lattice();
    // Ids follow insertion order: the sensor is 0 and its relay is 1.
    let relay_id = 1;
    let mut input = Node::new((0, 0), Kind::Plain, vec![relay_id]);
    input.refractory_ticks = 0;
    input.fixed_infrastructure = true;
    input.forge_link(relay_id, 1.1, false).unwrap();
    let sensor = lattice.add_node(input).unwrap();
    let mut relay = Node::new((1, 0), Kind::Plain, vec![]);
    relay.refractory_ticks = 0;
    let relay = lattice.add_node(relay).unwrap();
    assert_eq!(relay, relay_id);
    let none = Currents::new();
    for _ in 0..5 {
        lattice.tick(&[sensor], false, &[], &none).unwrap();
    }
    assert_eq!(lattice.intrinsic_sleep(), 1);
    assert_eq!(lattice.nodes[sensor].threshold, 1.0);
    assert_almost_equal(lattice.nodes[relay].threshold, 1.0025);
}
