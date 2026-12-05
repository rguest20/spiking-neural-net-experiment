import random
import unittest

from brain import SpikingNode
from brain.sleep_replay import ReplayNode, SleepLattice


class SleepReplayTest(unittest.TestCase):
    def make_lattice(self, *, replay=True, wake_limit=None, saturation_limit=None):
        self.cue, self.assembly, self.distractor, self.output = (0, 0), (1, 0), (1, 1), (2, 0)
        nodes = {
            self.cue: ReplayNode((self.assembly, self.distractor)),
            self.assembly: ReplayNode((self.cue, self.output), threshold=0.65, refractory_ticks=1),
            self.distractor: SpikingNode((), threshold=2.0),
            self.output: SpikingNode(()),
        }
        nodes[self.assembly].forge_link(self.output, 1.0, plastic=False)
        return SleepLattice(nodes, (self.assembly,), (self.cue,), random.Random(0),
                            wake_limit=wake_limit, saturation_limit=saturation_limit, replay=replay)

    def test_timer_waits_for_in_flight_activity(self):
        brain = self.make_lattice(wake_limit=1)
        brain.tick()
        self.assertEqual(brain.tick({self.assembly}), {self.assembly})
        self.assertEqual(brain.tick(), {self.output})
        self.assertEqual(brain.tick(), set())
        self.assertFalse(brain.sleep_counts)
        self.assertEqual(brain.tick(), set())
        self.assertEqual(brain.sleep_counts, {"timer": 1})

    def test_saturation_replays_and_prunes_the_live_graph(self):
        brain = self.make_lattice(saturation_limit=2)
        nodes = brain.nodes
        for _ in range(3):
            brain.reset_activity()
            brain.tick({self.cue, self.assembly}, learning=True)
        nodes[self.cue].forge_link(self.distractor, 0.07)
        learned = nodes[self.cue].links[self.assembly]
        fixed = nodes[self.assembly].links[self.output]
        brain.reset_activity()
        self.assertEqual(brain.tick(), set())
        self.assertEqual(brain.sleep_counts, {"saturation": 1})
        self.assertIs(brain.nodes, nodes)
        self.assertIs(nodes[self.cue].links[self.assembly], learned)
        self.assertGreater(learned.stable, 0.5)
        self.assertLess(learned.labile, 0.6)
        self.assertNotIn(self.distractor, nodes[self.cue].links)
        self.assertEqual(brain.pruned_links, 1)
        self.assertIs(nodes[self.assembly].links[self.output], fixed)
        self.assertEqual(fixed.weight, 1.0)

    def test_stable_weakening_needs_repeated_conflicts_with_a_supported_assembly(self):
        left, right, old, rival = (0, 0), (0, 1), (1, 0), (1, 1)
        nodes = {
            left: ReplayNode((old, rival)),
            right: ReplayNode((old, rival)),
            old: ReplayNode((left, right)),
            rival: ReplayNode((left, right)),
        }
        for source, target in ((left, old), (right, old), (old, left), (old, right)):
            nodes[source].forge_link(target, 0.65)
            nodes[source].links[target].stable = 0.65
        brain = SleepLattice(nodes, (old, rival), (left, right), random.Random(0))
        forward = nodes[left].links[old]
        backward = nodes[old].links[left]

        def present(*cue, learning=True):
            brain.reset_activity()
            brain.tick(set(cue), learning=learning)

        for _ in range(5):
            present(left, rival)
            present(left, right)
            present(left, right, rival, learning=False)
        self.assertEqual(forward.contradictions, 0)
        self.assertEqual(forward.stable, 0.65)
        self.assertEqual(backward.stable, 0.65)

        present(left, right, rival)
        present(left, right, rival)
        self.assertEqual(forward.stable, 0.65)
        present(left, right, old)
        present(left, right, rival)
        self.assertEqual(forward.stable, 0.65)
        present(left, right, rival)
        self.assertAlmostEqual(forward.stable, 0.65 * (1.0 - brain.stable_decay))
        self.assertAlmostEqual(backward.stable, forward.stable)
