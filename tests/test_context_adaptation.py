import unittest
from unittest.mock import patch

from brain import SpikingLattice, SpikingNode
from experiments.context_adaptation import ablated_score, make_context_circuit


class ContextAdaptationTest(unittest.TestCase):
    def test_recent_spiking_temporarily_changes_a_nodes_response(self):
        baseline = SpikingNode((), refractory_ticks=0)
        adaptive = SpikingNode((), refractory_ticks=0, adaptation_rate=1.0, adaptation_decay=0.5)
        self.assertTrue(baseline.integrate(1.0))
        self.assertTrue(adaptive.integrate(1.0))
        self.assertTrue(baseline.integrate(1.0))
        self.assertFalse(adaptive.integrate(1.0))
        self.assertEqual(adaptive.adaptation, 0.5)
        self.assertTrue(adaptive.integrate(1.0))

    def test_context_decays_while_idle_in_sparse_and_dense_lattices(self):
        cell = (0, 0)
        dense = SpikingLattice(nodes={cell: SpikingNode((), adaptation_rate=1.0, adaptation_decay=0.5)})
        sparse = SpikingLattice(nodes={cell: SpikingNode((), adaptation_rate=1.0, adaptation_decay=0.5)},
                                sparse=True)
        for stimulus in ({cell}, None, None, None, None):
            self.assertEqual(dense.tick(stimulus), sparse.tick(stimulus))
            self.assertEqual(dense.nodes[cell].adaptation, sparse.nodes[cell].adaptation)
        self.assertEqual(sparse.nodes[cell].adaptation, 0.0625)
        self.assertIn(cell, sparse.pending)
        sparse.reset_activity(preserve=frozenset({cell}))
        self.assertEqual(sparse.nodes[cell].adaptation, 0.0625)
        for _ in range(20):
            self.assertEqual(dense.tick(), sparse.tick())
            self.assertEqual(dense.nodes[cell].adaptation, sparse.nodes[cell].adaptation)
        self.assertEqual(sparse.nodes[cell].adaptation, 0.0)
        self.assertEqual(sparse.pending, set())
        sparse.tick({cell})
        sparse.reset_activity()
        self.assertEqual(sparse.nodes[cell].adaptation, 0.0)
        self.assertEqual(sparse.pending, set())

    def test_invalid_adaptation_parameters_are_rejected(self):
        for rate, decay in ((-1.0, 0.8), (float("nan"), 0.8), (1.0, 1.0), (1.0, float("nan"))):
            with self.subTest(rate=rate, decay=decay), self.assertRaises(ValueError):
                SpikingNode((), adaptation_rate=rate, adaptation_decay=decay)

    def test_ablation_restores_adaptation_rates_after_failure(self):
        controller, inputs = make_context_circuit(1017, 8, adaptation=True)
        nodes = [controller.lattice.nodes[1, index] for index in range(8)]
        rates = [node.adaptation_rate for node in nodes]
        with patch("experiments.context_adaptation.delayed_score", side_effect=RuntimeError("probe failed")):
            with self.assertRaisesRegex(RuntimeError, "probe failed"):
                ablated_score(controller, inputs, 8, [("a", "a")], 2, 17)
        self.assertEqual([node.adaptation_rate for node in nodes], rates)

        def score(*_args):
            self.assertEqual(len(_args), 5)
            self.assertTrue(all(node.adaptation_rate == 0.0 for node in nodes))
            return 1

        with patch("experiments.context_adaptation.delayed_score", side_effect=score):
            self.assertEqual(ablated_score(controller, inputs, 8, [("a", "a")], 2, 17), 1)
        self.assertEqual([node.adaptation_rate for node in nodes], rates)
