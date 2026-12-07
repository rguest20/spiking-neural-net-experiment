import copy
import unittest
from math import exp

from brain.lattice import Synapse
from brain.synaptic_dynamics import SynapticDynamics


class SynapticDynamicsTest(unittest.TestCase):
    def test_facilitation_increases_gain_during_a_burst(self):
        dynamics = SynapticDynamics(
            facilitation_tau=1_000_000_000,
            recovery_tau=1_000_000_000,
            utilization=0.2,
        )

        self.assertAlmostEqual(dynamics.release(0), 1.0)
        self.assertGreater(dynamics.release(1), 1.0)
        self.assertGreater(dynamics.facilitation, 0.2)

    def test_resources_deplete_then_recover_after_elapsed_ticks(self):
        dynamics = SynapticDynamics(
            facilitation_tau=0.001,
            recovery_tau=1_000,
            utilization=0.5,
        )

        first_gain = dynamics.release(0)
        burst_gain = dynamics.release(1)
        recovered_gain = dynamics.release(10_001)

        self.assertAlmostEqual(first_gain, 1.0)
        self.assertLess(burst_gain, first_gain)
        self.assertGreater(recovered_gain, burst_gain)
        self.assertAlmostEqual(recovered_gain, 1.0, places=3)

    def test_decay_uses_elapsed_ticks_not_number_of_reads(self):
        dynamics = SynapticDynamics(
            facilitation_tau=2.0,
            recovery_tau=4.0,
            utilization=0.25,
        )
        dynamics.release(0)

        facilitation_before_second_release = 0.25 * exp(-1.0)
        expected_facilitation = (
            facilitation_before_second_release
            + 0.25 * (1.0 - facilitation_before_second_release)
        )
        expected_resources = 1.0 - 0.25 * exp(-0.5)

        self.assertAlmostEqual(
            dynamics.release(2),
            expected_facilitation * expected_resources / 0.25,
        )

    def test_same_tick_is_idempotent_and_deepcopy_preserves_state(self):
        dynamics = SynapticDynamics(10.0, 20.0, 0.3)
        dynamics.release(3)
        gain = dynamics.release(7)
        state = (dynamics.facilitation, dynamics.resources, dynamics.last_tick)

        self.assertEqual(dynamics.gain(7), gain)
        self.assertEqual(dynamics.release(7), gain)
        self.assertEqual(
            (dynamics.facilitation, dynamics.resources, dynamics.last_tick),
            state,
        )

        clone = copy.deepcopy(dynamics)
        clone_gain = clone.release(11)
        self.assertEqual(
            (dynamics.facilitation, dynamics.resources, dynamics.last_tick),
            state,
        )
        self.assertEqual(dynamics.release(11), clone_gain)
        self.assertEqual(dynamics.resources, clone.resources)

    def test_gain_predicts_a_future_release_without_mutating_state(self):
        dynamics = SynapticDynamics(3.0, 7.0, 0.4)
        dynamics.release(2)
        state = (dynamics.facilitation, dynamics.resources, dynamics.last_tick)

        predicted_gain = dynamics.gain(6)

        self.assertEqual(
            (dynamics.facilitation, dynamics.resources, dynamics.last_tick),
            state,
        )
        self.assertAlmostEqual(dynamics.release(6), predicted_gain)

    def test_reset_activity_clears_a_clone_without_rewinding_its_clock(self):
        dynamics = SynapticDynamics(3.0, 7.0, 0.4)
        dynamics.release(2)
        dynamics.release(6)
        original_state = (dynamics.facilitation, dynamics.resources, dynamics.last_tick)
        clone = copy.deepcopy(dynamics)

        clone.reset_activity(8)

        self.assertEqual(
            (clone.facilitation, clone.resources, clone.last_tick),
            (0.0, 1.0, 8),
        )
        self.assertEqual(
            (clone.facilitation_tau, clone.recovery_tau, clone.utilization),
            (3.0, 7.0, 0.4),
        )
        self.assertEqual(clone.gain(8), 1.0)
        self.assertEqual(clone.release(8), 1.0)
        self.assertEqual(
            (dynamics.facilitation, dynamics.resources, dynamics.last_tick),
            original_state,
        )
        with self.assertRaises(ValueError):
            clone.release(7)

    def test_frozen_synapse_weight_is_not_overwritten_while_state_evolves(self):
        synapse = Synapse(weight=0.42, plastic=False)
        dynamics = SynapticDynamics(10.0, 100.0, 0.5)

        dynamics.release(0)
        dynamics.release(1)

        self.assertLess(dynamics.resources, 1.0)
        self.assertEqual(synapse.weight, 0.42)

    def test_invalid_parameters_and_backwards_ticks_are_rejected(self):
        for kwargs in (
            {"facilitation_tau": 0.0},
            {"facilitation_tau": float("inf")},
            {"recovery_tau": -1.0},
            {"recovery_tau": float("nan")},
            {"utilization": 0.0},
            {"utilization": 1.01},
            {"utilization": float("nan")},
        ):
            params = {
                "facilitation_tau": 1.0,
                "recovery_tau": 1.0,
                "utilization": 0.5,
            }
            params.update(kwargs)
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SynapticDynamics(**params)

        dynamics = SynapticDynamics(1.0, 1.0, 0.5)
        dynamics.release(4)
        with self.assertRaises(ValueError):
            dynamics.release(3)
        with self.assertRaises(ValueError):
            dynamics.release(True)


if __name__ == "__main__":
    unittest.main()
