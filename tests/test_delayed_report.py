import unittest

from brain import SpikingLattice, SpikingNode
from brain.recurrent_readout import wire_recurrent_readout
from experiments.games.delayed_report import CONTROLS, run


class RecurrentReadoutTest(unittest.TestCase):
    def test_signals_propagate_and_read_at_each_ring_phase(self):
        cue, other, read = (0, 0), (0, 1), (0, 2)
        nodes = {position: SpikingNode(()) for position in (cue, other, read)}
        memory = wire_recurrent_readout(nodes, (cue, other), read)
        lattice = SpikingLattice(nodes=nodes, sparse=True)

        for delay in (12, 13, 14):
            lattice.reset_activity()
            self.assertEqual(lattice.tick({cue}), {cue})
            self.assertEqual(lattice.tick(), {memory.rings[0][0]})
            for index in range(delay):
                self.assertEqual(lattice.tick(), {memory.rings[0][(index + 1) % 3]})
            self.assertIn(read, lattice.tick({read}))
            self.assertEqual(lattice.tick().intersection(memory.outputs), {memory.outputs[0]})

        lattice.reset_activity()
        lattice.tick({read})
        self.assertTrue(lattice.tick().isdisjoint(memory.outputs))

    def test_delayed_actions_use_the_neural_handoff_and_transient_state(self):
        scores = run(11, 128, protect_used=True, delays=(8,))
        intact = scores["New signs after new training"]
        self.assertEqual(intact.correct, intact.trials)
        self.assertEqual(intact.early, 0)
        for control in CONTROLS:
            with self.subTest(control=control):
                score = scores[control]
                self.assertEqual(score.recognized, intact.recognized)
                self.assertEqual(score.silent, score.trials)
                self.assertEqual(score.early, 0)
