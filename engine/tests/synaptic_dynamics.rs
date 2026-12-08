//! Short-term facilitation and depletion (`lattice::Dynamics`), ported from
//! the Python reference's `tests/test_synaptic_dynamics.py`.

use spikebrain_engine::lattice::Dynamics;
use spikebrain_engine::node::Synapse;

fn assert_almost_equal(actual: f64, expected: f64, places: i32) {
    let tolerance = 0.5 * 10f64.powi(-places);
    assert!((actual - expected).abs() <= tolerance, "{actual} != {expected} within {places} places");
}

fn state(dynamics: &Dynamics) -> (f64, f64, Option<i64>) {
    (dynamics.facilitation, dynamics.resources, dynamics.last_tick)
}

#[test]
fn facilitation_increases_gain_during_a_burst() {
    let mut dynamics = Dynamics::new(1_000_000_000.0, 1_000_000_000.0, 0.2);

    assert_almost_equal(dynamics.release(0), 1.0, 7);
    assert!(dynamics.release(1) > 1.0);
    assert!(dynamics.facilitation > 0.2);
}

#[test]
fn resources_deplete_then_recover_after_elapsed_ticks() {
    let mut dynamics = Dynamics::new(0.001, 1_000.0, 0.5);

    let first_gain = dynamics.release(0);
    let burst_gain = dynamics.release(1);
    let recovered_gain = dynamics.release(10_001);

    assert_almost_equal(first_gain, 1.0, 7);
    assert!(burst_gain < first_gain);
    assert!(recovered_gain > burst_gain);
    assert_almost_equal(recovered_gain, 1.0, 3);
}

#[test]
fn decay_uses_elapsed_ticks_not_number_of_reads() {
    let mut dynamics = Dynamics::new(2.0, 4.0, 0.25);
    dynamics.release(0);

    let facilitation_before_second_release = 0.25 * (-1.0f64).exp();
    let expected_facilitation = facilitation_before_second_release + 0.25 * (1.0 - facilitation_before_second_release);
    let expected_resources = 1.0 - 0.25 * (-0.5f64).exp();

    assert_almost_equal(dynamics.release(2), expected_facilitation * expected_resources / 0.25, 7);
}

#[test]
fn same_tick_is_idempotent_and_clone_preserves_state() {
    let mut dynamics = Dynamics::new(10.0, 20.0, 0.3);
    dynamics.release(3);
    let gain = dynamics.release(7);
    let saved = state(&dynamics);

    assert_eq!(dynamics.gain(7), gain);
    assert_eq!(dynamics.release(7), gain);
    assert_eq!(state(&dynamics), saved);

    let mut clone = dynamics.clone();
    let clone_gain = clone.release(11);
    assert_eq!(state(&dynamics), saved);
    assert_eq!(dynamics.release(11), clone_gain);
    assert_eq!(dynamics.resources, clone.resources);
}

#[test]
fn gain_predicts_a_future_release_without_mutating_state() {
    let mut dynamics = Dynamics::new(3.0, 7.0, 0.4);
    dynamics.release(2);
    let saved = state(&dynamics);

    let predicted_gain = dynamics.gain(6);

    assert_eq!(state(&dynamics), saved);
    assert_almost_equal(dynamics.release(6), predicted_gain, 7);
}

#[test]
fn reset_activity_clears_a_clone_without_rewinding_its_clock() {
    let mut dynamics = Dynamics::new(3.0, 7.0, 0.4);
    dynamics.release(2);
    dynamics.release(6);
    let original_state = state(&dynamics);
    let mut clone = dynamics.clone();

    clone.reset_activity(8);

    assert_eq!(state(&clone), (0.0, 1.0, Some(8)));
    assert_eq!((clone.facilitation_tau, clone.recovery_tau, clone.utilization), (3.0, 7.0, 0.4));
    assert_eq!(clone.gain(8), 1.0);
    assert_eq!(clone.release(8), 1.0);
    assert_eq!(state(&dynamics), original_state);
    // Python also asserted `clone.release(7)` raises ValueError; the Rust
    // engine does not validate tick order (see the port notes).
}

#[test]
fn frozen_synapse_weight_is_not_overwritten_while_state_evolves() {
    let synapse = Synapse::plain(0, 0.42, false);
    let mut dynamics = Dynamics::new(10.0, 100.0, 0.5);

    dynamics.release(0);
    dynamics.release(1);

    assert!(dynamics.resources < 1.0);
    assert_eq!(synapse.weight, 0.42);
}
