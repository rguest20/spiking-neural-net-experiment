import random
import unittest
from unittest.mock import patch

from brain import SpikingNode
from brain.plastic_decay import PlasticDecayLattice
from brain.read_traces import ReadTrace
from experiments.games.plastic_timescales import run


class PlasticDecayTest(unittest.TestCase):
    def test_reward_credits_only_a_trace_whose_read_was_attempted(self):
        writer, unused_writer, reader = (0, 0), (0, 1), (0, 2)
        target, unused_target = (1, 0), (1, 1)
        nodes = {position: SpikingNode(()) for position in (writer, unused_writer, target, unused_target)}
        nodes[reader] = SpikingNode((target, unused_target))
        for position in (target, unused_target):
            nodes[reader].forge_link(position, 0.4, plastic=False)
        trace = ReadTrace(writer, reader, target, 0.95)
        unused = ReadTrace(unused_writer, reader, unused_target, 0.95)
        rng = random.Random(0)
        lattice = PlasticDecayLattice(nodes, (trace, unused), rng)
        lattice.decay_learning = True

        with patch.object(rng, "choice", return_value=1):
            lattice.tick({writer})
            lattice.tick()
        active_decay = lattice.traces[trace]
        lattice.feedback(1.0)
        self.assertAlmostEqual(lattice.learned_decay(trace), 0.95)
        lattice.tick({reader})
        self.assertEqual(lattice.tick(), set())
        before = lattice.traces[trace]
        lattice.feedback(1.0)
        learned = lattice.learned_decay(trace)
        self.assertGreater(learned, 0.95)
        self.assertAlmostEqual(lattice.learned_decay(unused), 0.95)
        lattice.tick()
        self.assertAlmostEqual(lattice.traces[trace], before * active_decay)
        lattice.feedback(-1.0)
        lattice.reset_activity()
        self.assertEqual(lattice.learned_decay(trace), learned)
        self.assertEqual(lattice.traces[trace], 0.0)

    def test_deadline_probe_runs_with_frozen_evaluations(self):
        scores = run(17, 0)
        self.assertEqual(
            set(scores),
            {"untrained", "trained", "before deadline reversal", "after deadline reversal training"},
        )
        self.assertTrue(all(score.trials == 12 for score in scores.values()))
