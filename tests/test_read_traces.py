import unittest

from brain import SpikingNode
from brain.read_traces import ReadTrace, ReadTraceLattice


class ReadTraceTest(unittest.TestCase):
    def setUp(self):
        self.writer, self.reader, self.target = (0, 0), (0, 1), (1, 0)
        nodes = {
            self.writer: SpikingNode(()),
            self.reader: SpikingNode((self.target,)),
            self.target: SpikingNode((), threshold=1.1),
        }
        nodes[self.reader].forge_link(self.target, 0.8, plastic=False)
        self.trace = ReadTrace(self.writer, self.reader, self.target, decay=0.5)
        self.lattice = ReadTraceLattice(nodes, (self.trace,))

    def test_writer_leaves_a_fading_state_that_only_a_reader_can_use(self):
        self.lattice.tick({self.writer})
        self.assertEqual(self.lattice.tick({self.reader}), {self.reader})
        self.assertEqual(self.lattice.tick(), {self.target})

        self.lattice.reset_activity()
        self.lattice.tick({self.writer})
        self.assertEqual(self.lattice.tick(), set())
        self.assertEqual(self.lattice.traces[self.trace], 0.5)
        self.lattice.tick({self.reader})
        self.assertEqual(self.lattice.tick(), set())
        self.assertAlmostEqual(self.lattice.last_drive[self.target], 1.0)
        self.assertEqual(self.lattice.nodes[self.reader].links[self.target].weight, 0.8)

    def test_activity_reset_clears_traces_except_at_preserved_targets(self):
        self.lattice.tick({self.writer})
        self.lattice.tick()
        self.lattice.reset_activity(preserve=frozenset({self.target}))
        self.assertEqual(self.lattice.traces[self.trace], 0.5)
        self.lattice.reset_activity()
        self.assertEqual(self.lattice.traces[self.trace], 0.0)
        self.lattice.tick({self.reader})
        self.assertEqual(self.lattice.tick(), set())

    def test_read_synapses_keep_independent_timescales(self):
        other = (1, 1)
        nodes = self.lattice.nodes
        nodes[other] = SpikingNode((), threshold=1.1)
        nodes[self.reader].neighbours += (other,)
        nodes[self.reader].forge_link(other, 0.8, plastic=False)
        slow = ReadTrace(self.writer, self.reader, other, decay=0.9)
        lattice = ReadTraceLattice(nodes, (self.trace, slow))
        lattice.tick({self.writer})
        lattice.tick()
        lattice.tick({self.reader})
        self.assertEqual(lattice.tick(), {other})
