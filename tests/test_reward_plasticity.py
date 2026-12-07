import unittest

from brain.lattice import SpikingNode
from brain.reward_plasticity import RewardTraceLattice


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
