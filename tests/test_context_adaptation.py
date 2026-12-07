import unittest
from brain import SpikingLattice, SpikingNode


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
