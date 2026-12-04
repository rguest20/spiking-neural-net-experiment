import unittest

from brain.lattice import SpikingNode
from brain.temporal_plasticity import TemporalLattice


class TemporalPlasticityTest(unittest.TestCase):
    def circuit(self, *, gain=0.0, stability_rate=0.0):
        source, target = (0, 0), (1, 0)
        nodes = {
            source: SpikingNode((target,), refractory_ticks=0),
            target: SpikingNode((), refractory_ticks=0),
        }
        nodes[source].forge_link(target, 0.6)
        return TemporalLattice(nodes, ((source, target),), facilitation_gain=gain,
                               stability_rate=stability_rate, rate=0.01)

    def test_recent_use_temporarily_changes_spiking_without_changing_weights(self):
        source, target = (0, 0), (1, 0)
        baseline, facilitated = self.circuit(), self.circuit(gain=1.0)
        for lattice in (baseline, facilitated):
            lattice.tick({source})
            lattice.tick()
            lattice.tick()
            lattice.tick({source})
        self.assertNotIn(target, baseline.tick())
        self.assertIn(target, facilitated.tick())
        self.assertEqual(facilitated.nodes[source].links[target].weight, 0.6)
        self.assertGreater(facilitated.facilitation[source, target], 0)
        facilitated.reset_activity()
        self.assertEqual(facilitated.facilitation[source, target], 0)

    def test_stability_grows_gradually_and_slows_but_does_not_prevent_reversal(self):
        edge = ((0, 0), (1, 0))
        baseline, stable = self.circuit(), self.circuit(stability_rate=0.0005)
        for lattice in (baseline, stable):
            for _ in range(2000):
                lattice.apply_reward({edge: 1.0}, 1.0)
            self.assertEqual(lattice.nodes[edge[0]].links[edge[1]].weight, 1.0)
        self.assertAlmostEqual(stable.stability[edge], 0.9)
        stable.reset_activity()
        self.assertAlmostEqual(stable.stability[edge], 0.9)
        for _ in range(10):
            baseline.apply_reward({edge: 1.0}, -1.0)
            stable.apply_reward({edge: 1.0}, -1.0)
        ordinary = baseline.nodes[edge[0]].links[edge[1]].weight
        protected = stable.nodes[edge[0]].links[edge[1]].weight
        self.assertLess(ordinary, protected)
        self.assertLess(protected, 1.0)
        self.assertLess(stable.stability[edge], 0.9)
        for _ in range(2000):
            stable.apply_reward({edge: 1.0}, -1.0)
        self.assertEqual(stable.stability[edge], 0.0)
        self.assertEqual(stable.nodes[edge[0]].links[edge[1]].weight, 0.0)

    def test_invalid_parameters_and_structural_plasticity_are_rejected(self):
        for kwargs in ({"facilitation_gain": float("nan")}, {"facilitation_decay": 1.0},
                       {"stability_rate": -1.0}, {"max_stability": 1.0}):
            source, target = (0, 0), (1, 0)
            nodes = {source: SpikingNode((target,)), target: SpikingNode(())}
            nodes[source].forge_link(target, 0.5)
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TemporalLattice(nodes, ((source, target),), **kwargs)
        with self.assertRaises(ValueError):
            self.circuit(gain=1.0).tick(learning=True)

    def test_stability_is_local_and_leaves_an_untrained_synapse_plastic(self):
        first, second, target = (0, 0), (0, 1), (1, 0)
        nodes = {first: SpikingNode((target,)), second: SpikingNode((target,)), target: SpikingNode(())}
        edges = ((first, target), (second, target))
        for source in (first, second):
            nodes[source].forge_link(target, 0.6)
        lattice = TemporalLattice(nodes, edges, stability_rate=0.0005, rate=0.01)
        for _ in range(2000):
            lattice.apply_reward({edges[0]: 1.0}, 1.0)
        self.assertAlmostEqual(lattice.stability[edges[0]], 0.9)
        self.assertEqual(lattice.stability[edges[1]], 0.0)
        lattice.apply_reward({edge: 1.0 for edge in edges}, -1.0)
        self.assertAlmostEqual(nodes[first].links[target].weight, 0.999)
        self.assertAlmostEqual(nodes[second].links[target].weight, 0.59)
