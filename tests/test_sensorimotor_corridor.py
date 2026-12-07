import random
import unittest
from copy import deepcopy

from brain import SpikingBrain
from experiments import sensorimotor_corridor as corridor


class RecordingBrain:
    def __init__(self, actions):
        self.actions = iter(actions)
        self.observations = []
        self.feedback_signals = []
        self.episodes_started = 0

    def start_episode(self):
        self.episodes_started += 1

    def choose(self, features, menu, *, learn):
        self.observations.append((features, menu, learn))
        return next(self.actions)

    def feedback(self, reward, *, terminal):
        self.feedback_signals.append((reward, terminal))


class SensorimotorCorridorTests(unittest.TestCase):
    def test_episode_passes_observations_and_scalar_outcomes_through_shared_interface(self):
        brain = RecordingBrain((None, None, None, None))
        world = corridor.Corridor(goal=4)

        reached_goal = corridor.episode(brain, world, training=True)

        self.assertFalse(reached_goal)
        self.assertEqual(brain.episodes_started, 1)
        self.assertEqual(
            brain.observations,
            [(frozenset({"observation:2"}), corridor.ACTIONS, True)] * 4,
        )
        self.assertEqual(brain.feedback_signals, [(0, False)] * 3 + [(-1, True)])

    def test_episode_translates_available_actions_without_retaining_environment_state(self):
        brain = RecordingBrain(("right", "right"))
        world = corridor.Corridor(goal=4)

        self.assertTrue(corridor.episode(brain, world, training=False))

        self.assertEqual(
            [features for features, _, _ in brain.observations],
            [frozenset({"observation:2"}), frozenset({"observation:3"})],
        )
        self.assertEqual(brain.feedback_signals, [])

    def test_brain_factory_and_frozen_probe_use_the_shared_brain(self):
        brain = corridor.make_brain(seed=17)
        self.assertIsInstance(brain, SpikingBrain)
        self.assertIn(corridor.ACTIONS, brain.controllers)
        brain.choose({"observation:2"}, corridor.ACTIONS, learn=True)
        brain.feedback(0.0, terminal=False)
        nodes_before_probe = deepcopy(brain.lattice.nodes)
        rng_state_before_probe = brain.rng.getstate()

        score = corridor.evaluate(brain, random.Random(23))

        self.assertGreaterEqual(score, 0)
        self.assertLessEqual(score, corridor.PROBES)
        self.assertEqual(brain.lattice.nodes, nodes_before_probe)
        self.assertEqual(brain.rng.getstate(), rng_state_before_probe)


if __name__ == "__main__":
    unittest.main()
