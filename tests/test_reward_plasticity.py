import random
import unittest
from unittest.mock import patch

from brain.lattice import SpikingNode
from brain.reward_plasticity import RewardTraceLattice
from experiments.context_adaptation import make_context_circuit
from experiments.recurrent_memory import make_circuit
from experiments.relational_games import delayed_action
from experiments.reward_recurrence import apply_batch, post_second_sensitivity
from experiments.sensory_plasticity import abstentions, make_learning_circuit, restored_score


class RewardPlasticityTest(unittest.TestCase):
    def circuit(self, weight: float) -> RewardTraceLattice:
        source, target = (0, 0), (0, 1)
        nodes = {source: SpikingNode((target,)), target: SpikingNode(())}
        nodes[source].forge_link(target, weight)
        return RewardTraceLattice(nodes, ((source, target),), rate=0.1)

    def test_paired_spikes_receive_delayed_reward_and_keep_synapse_polarity(self):
        source, target = (0, 0), (0, 1)
        for weight in (0.5, -0.5):
            with self.subTest(weight=weight):
                lattice = self.circuit(weight)
                lattice.tick({source})
                lattice.tick(currents={target: 2.0})
                trace = lattice.snapshot_reward_trace()
                self.assertGreater(trace[source, target], 0)
                lattice.apply_reward(trace, 1.0)
                link = lattice.nodes[source].links[target]
                self.assertGreater(abs(link.weight), abs(weight))
                self.assertEqual(link.weight > 0, weight > 0)
                lattice.apply_reward(trace, -1.0)
                self.assertAlmostEqual(link.weight, weight)
                lattice.reset_activity()
                self.assertEqual(lattice.snapshot_reward_trace(), {})

    def test_inactive_synapse_and_invalid_credit_do_not_change_weights(self):
        source, target = (0, 0), (0, 1)
        lattice = self.circuit(0.5)
        lattice.tick({source})
        trace = lattice.snapshot_reward_trace()
        self.assertEqual(trace, {})
        lattice.apply_reward(trace, 1.0)
        self.assertEqual(lattice.nodes[source].links[target].weight, 0.5)
        with self.assertRaises(ValueError):
            lattice.apply_reward({(source, target): 1.5}, 1.0)
        with self.assertRaises(ValueError):
            lattice.apply_reward({(source, target): 1.0}, float("nan"))
        self.assertEqual(lattice.nodes[source].links[target].weight, 0.5)

    def test_configurable_weight_bound_preserves_initial_weights_and_limits_updates(self):
        source, target = (0, 0), (0, 1)
        nodes = {source: SpikingNode((target,)), target: SpikingNode(())}
        nodes[source].forge_link(target, 1.2)
        with self.assertRaises(ValueError):
            RewardTraceLattice(nodes, ((source, target),))
        lattice = RewardTraceLattice(nodes, ((source, target),), rate=0.1, max_magnitude=1.25)
        lattice.apply_reward({(source, target): 1.0}, 1.0)
        self.assertEqual(nodes[source].links[target].weight, 1.25)
        for bound in (0.0, float("inf"), float("nan")):
            with self.subTest(bound=bound), self.assertRaises(ValueError):
                RewardTraceLattice(nodes, ((source, target),), max_magnitude=bound)

    def test_target_local_normalization_limits_shared_credit_without_cross_target_coupling(self):
        first, second, target, other = (0, 0), (0, 1), (1, 0), (1, 1)
        nodes = {
            first: SpikingNode((target, other)), second: SpikingNode((target,)),
            target: SpikingNode(()), other: SpikingNode(()),
        }
        edges = ((first, target), (second, target), (first, other))
        for source, destination in edges:
            nodes[source].forge_link(destination, 0.5)
        lattice = RewardTraceLattice(nodes, edges, rate=0.1, normalize_by_target=True)
        lattice.apply_reward({edge: 1.0 for edge in edges}, -1.0)
        self.assertAlmostEqual(nodes[first].links[target].weight, 0.45)
        self.assertAlmostEqual(nodes[second].links[target].weight, 0.45)
        self.assertAlmostEqual(nodes[first].links[other].weight, 0.4)

    def test_shuffle_preserves_rewards_but_reassigns_them_to_traces(self):
        lattice = self.circuit(0.5)
        edges = [((0, index), (1, 0)) for index in range(4)]
        batch = [({edge: 0.5}, reward) for edge, reward in zip(edges, (1.0, -1.0, 1.0, -1.0), strict=True)]
        expected = [reward for _, reward in batch]
        random.Random(3).shuffle(expected)
        with patch.object(lattice, "apply_reward") as apply:
            apply_batch(lattice, batch, "shuffled", random.Random(3))
        self.assertEqual([call.args[1] for call in apply.call_args_list], expected)
        self.assertEqual([call.args[0] for call in apply.call_args_list], [trace for trace, _ in batch])
        self.assertCountEqual(expected, [reward for _, reward in batch])
        self.assertNotEqual(expected, [reward for _, reward in batch])

    def test_tracking_alone_preserves_spiking_and_motor_learning(self):
        baseline, inputs, _ = make_circuit(1017, 16, recurrent=True)
        tracked, tracked_inputs, edges = make_circuit(1017, 16, recurrent=True)
        for source, target in edges:
            tracked.lattice.nodes[source].links[target].plastic = True
        tracked.lattice = RewardTraceLattice(tracked.lattice.nodes, edges)
        for pair in (("a", "a"), ("a", "b"), ("c", "b")) * 10:
            action = delayed_action(baseline, inputs, pair, 2, learning=True)
            self.assertEqual(action, delayed_action(tracked, tracked_inputs, pair, 2, learning=True))
            reward = 1.0 if action is not None and (action == 0) == (pair[0] == pair[1]) else -1.0
            baseline.feedback(reward)
            tracked.feedback(reward)
        for source, node in baseline.lattice.nodes.items():
            for target, link in node.links.items():
                self.assertEqual(link.weight, tracked.lattice.nodes[source].links[target].weight)
        self.assertEqual(baseline.rng.getstate(), tracked.rng.getstate())

    def test_post_second_probe_does_not_change_weights_or_random_state(self):
        controller, inputs, _ = make_circuit(1017, 8, recurrent=True)
        rng = controller.rng.getstate()
        weights = {(source, target): link.weight for source, node in controller.lattice.nodes.items()
                   for target, link in node.links.items()}
        post_second_sensitivity(controller, inputs, 2)
        self.assertEqual(controller.rng.getstate(), rng)
        self.assertEqual(weights, {(source, target): link.weight for source, node in controller.lattice.nodes.items()
                                   for target, link in node.links.items()})

    def test_sensory_tracking_preserves_fixed_circuit_and_learns_active_links(self):
        baseline, inputs = make_context_circuit(1017, 16, adaptation=True)
        tracked, tracked_inputs, lattice, edges = make_learning_circuit(1017, 16, adaptation=True)
        initial = {(source, target): lattice.nodes[source].links[target].weight for source, target in edges}
        self.assertTrue(any(weight > 1.0 for weight in initial.values()))
        for pair in (("a", "a"), ("a", "b"), ("c", "b")) * 3:
            action = delayed_action(baseline, inputs, pair, 2, learning=True)
            self.assertEqual(action, delayed_action(tracked, tracked_inputs, pair, 2, learning=True))
            reward = 1.0 if action is not None and (action == 0) == (pair[0] == pair[1]) else -1.0
            baseline.feedback(reward)
            tracked.feedback(reward)
        for source, node in baseline.lattice.nodes.items():
            for target, link in node.links.items():
                self.assertEqual(link.weight, tracked.lattice.nodes[source].links[target].weight)
        self.assertEqual(baseline.rng.getstate(), tracked.rng.getstate())

        trace = lattice.snapshot_reward_trace()
        self.assertTrue(trace)
        apply_batch(lattice, [(trace, 1.0)], "fixed", random.Random(3))
        self.assertEqual(initial, {(source, target): lattice.nodes[source].links[target].weight
                                   for source, target in edges})
        apply_batch(lattice, [(trace, 1.0)], "reward", random.Random(3))
        self.assertTrue(any(lattice.nodes[source].links[target].weight > initial[source, target]
                            for source, target in trace))
        self.assertTrue(all(lattice.nodes[source].links[target].weight == initial[source, target]
                            for source, target in edges if (source, target) not in trace))

    def test_restored_sensory_probe_restores_learned_weights_on_error(self):
        controller, inputs, lattice, edges = make_learning_circuit(1017, 8, adaptation=False)
        initial = {(source, target): lattice.nodes[source].links[target].weight for source, target in edges}
        source, target = edges[0]
        lattice.nodes[source].links[target].weight = 0.1

        def fail(*_args):
            self.assertEqual(len(_args), 5)
            self.assertEqual(lattice.nodes[source].links[target].weight, initial[source, target])
            raise RuntimeError("probe failed")

        with patch("experiments.sensory_plasticity.delayed_score", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "probe failed"):
                restored_score(controller, inputs, initial, [("a", "a")], 2, 17)
        self.assertEqual(lattice.nodes[source].links[target].weight, 0.1)
        rng = controller.rng.getstate()
        restored_score(controller, inputs, initial, [("a", "a"), ("a", "b")], 2, 17)
        self.assertEqual(lattice.nodes[source].links[target].weight, 0.1)
        self.assertEqual(controller.rng.getstate(), rng)
        abstentions(controller, inputs, [("a", "a"), ("a", "b")], 2, 17)
        self.assertEqual(lattice.nodes[source].links[target].weight, 0.1)
        self.assertEqual(controller.rng.getstate(), rng)
