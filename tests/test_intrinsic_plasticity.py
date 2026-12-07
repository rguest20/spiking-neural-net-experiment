import unittest
from random import Random
from unittest.mock import patch

from brain import MotorController, SpikingBrain, SpikingLattice, SpikingNode
from brain.intrinsic import IntrinsicLattice
from experiments.intrinsic_plasticity import MeasuredLattice, delayed_matching, delayed_report
from experiments.relational_games import delayed_pools, shared_delayed_action


class IntrinsicPlasticityTests(unittest.TestCase):
    def test_delayed_matching_uses_shared_recurrent_brain_and_frozen_held_out_probes(self):
        calls = []

        def act(brain, pair, delay, *, learning):
            calls.append((brain, pair, delay, learning))
            return shared_delayed_action(brain, pair, delay, learning=learning)

        with patch("experiments.intrinsic_plasticity.shared_delayed_action", side_effect=act):
            scores, lattice = delayed_matching(17, 6, "adaptive")

        training = [call for call in calls if call[3]]
        evaluation = [call for call in calls if not call[3]]
        brain = training[0][0]
        self.assertEqual(len(training), 12)
        self.assertTrue(all(call[0] is brain and call[2] == 2 for call in training))
        self.assertTrue(brain.recurrent_context)
        self.assertIs(brain.lattice, lattice)
        self.assertTrue(all(controller.lattice is lattice for controller in brain.controllers.values()))
        practice, held_out = delayed_pools(17)
        self.assertTrue(all(pair in practice or pair[::-1] in practice for _, pair, _, _ in training))
        self.assertTrue(all(probe is not brain and pair in held_out and delay == 2
                            for probe, pair, delay, _ in evaluation))
        self.assertEqual(scores["initial_rule"]["correct"] + scores["before_reversal"]["correct"], len(held_out))
        self.assertEqual(scores["after_reversal"]["trials"], len(held_out))
        self.assertEqual(scores["controls"]["restored"]["trials"], len(held_out))
        self.assertTrue(all(node.activity_lattice is lattice for node in lattice.nodes.values()
                            if hasattr(node, "activity_lattice")))

    def test_delayed_matching_silent_actions_are_negative_in_both_rule_phases(self):
        rewards = []
        feedback = SpikingBrain.feedback

        def observe(brain, reward, *, terminal):
            rewards.append((reward, terminal))
            return feedback(brain, reward, terminal=terminal)

        with patch("experiments.intrinsic_plasticity.shared_delayed_action", return_value=None), \
             patch.object(SpikingBrain, "feedback", new=observe):
            scores, _ = delayed_matching(17, 2, "baseline")
        self.assertEqual(rewards, [(-1.0, True)] * 4)
        self.assertTrue(all(score["correct"] == 0 for score in scores.values()))

    def test_motor_selection_uses_each_nodes_membrane_retention(self):
        weak, strong = (0, 0), (0, 1)
        nodes = {
            weak: SpikingNode((), potential=0.9, membrane_retention=0.1),
            strong: SpikingNode((), potential=0.8, membrane_retention=0.9),
        }
        lattice = SpikingLattice(nodes=nodes, sparse=True)
        self.assertEqual(lattice.tick(competition=(weak, strong), currents={weak: 0.5, strong: 0.5}), {strong})

    def test_threshold_regulation_is_local_bounded_reversible_and_freezable(self):
        active, idle = (0, 0), (0, 1)
        nodes = {active: SpikingNode((), refractory_ticks=0), idle: SpikingNode(())}
        lattice = IntrinsicLattice(nodes, regulate_thresholds=True)
        for _ in range(50):
            for _ in range(4):
                lattice.tick({active})
            lattice.intrinsic_sleep()
        self.assertEqual(nodes[active].threshold, 1.1)
        self.assertEqual(nodes[idle].threshold, 1.0)
        for _ in range(4):
            lattice.tick(currents={active: 0.05})
        self.assertEqual(lattice.intrinsic_sleep(), 1)
        self.assertAlmostEqual(nodes[active].threshold, 1.0975)
        lattice.intrinsic_learning = False
        for _ in range(4):
            lattice.tick({active})
        self.assertEqual(lattice.intrinsic_sleep(), 0)
        self.assertAlmostEqual(nodes[active].threshold, 1.0975)

    def test_preserves_fixed_delayed_report_relays_in_both_intrinsic_treatments(self):
        for treatment in ("greater", "adaptive"):
            with self.subTest(treatment=treatment):
                scores, lattice = delayed_report(59, 128, treatment)
                fixed = {position for position, node in lattice.nodes.items() if node.fixed_infrastructure}
                self.assertTrue(fixed)
                self.assertTrue(fixed.isdisjoint(lattice.intrinsic_positions))
                for position in fixed:
                    self.assertEqual(lattice.nodes[position].threshold, lattice.original[position])
                self.assertTrue(any(lattice.nodes[position].threshold != lattice.original[position]
                                    for position in lattice.intrinsic_positions))
                score = scores["new_after_new"]
                self.assertEqual(score["correct"], score["trials"])

    def test_sleep_regulates_a_growing_lattice_without_changing_fixed_inputs(self):
        sensor, relay = (0, 0), (1, 0)
        lattice = IntrinsicLattice({}, regulate_thresholds=True)
        input_node = SpikingNode((relay,), refractory_ticks=0, fixed_infrastructure=True)
        input_node.forge_link(relay, 1.1, plastic=False)
        lattice.add_node(sensor, input_node)
        lattice.add_node(relay, SpikingNode((), refractory_ticks=0))
        for _ in range(5):
            lattice.tick({sensor})
        self.assertEqual(lattice.intrinsic_sleep(), 1)
        self.assertEqual(lattice.nodes[sensor].threshold, 1.0)
        self.assertAlmostEqual(lattice.nodes[relay].threshold, 1.0025)

    def test_motor_output_keeps_floor_weight_eligible_to_spike(self):
        source, motor = (2, 0), (3, 0)
        for treatment in ("greater", "adaptive"):
            with self.subTest(treatment=treatment):
                relay = SpikingNode((motor,))
                relay.forge_link(motor, 0.2)
                base = SpikingLattice(nodes={source: relay,
                                              motor: SpikingNode((), threshold=0.04, fixed_infrastructure=True)})
                controller = MotorController(base, (motor,), Random(22))
                lattice = controller.lattice = MeasuredLattice(controller.lattice, 22, treatment)
                link = lattice.nodes[source].links[motor]
                controller.eligibility[source, motor] = 3.0
                controller.feedback(-1)
                self.assertEqual(link.weight, 0.04)
                with lattice.training_phase():
                    for _ in range(8):
                        lattice.reset_activity()
                        self.assertEqual(lattice.tick(currents={motor: link.weight}), {motor})
                self.assertEqual(lattice.nodes[motor].threshold, 0.04)
