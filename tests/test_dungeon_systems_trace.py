import unittest

from experiments.dungeon_systems_trace import train


class _ResearchStub:
    prediction = None


class _BrainStub:
    def __init__(self):
        self.research = _ResearchStub()
        self.reset_calls = 0
        self.feedbacks = []

    def start_episode(self):
        self.reset_calls += 1

    def choose(self, cue, actions, *, learn):
        return None

    def feedback(self, reward, *, terminal):
        self.feedbacks.append((reward, terminal))


class DungeonContinuousStreamTests(unittest.TestCase):
    def test_training_reset_flag_skips_episode_resets_and_default_is_unchanged(self):
        default = _BrainStub()
        explicit_default = _BrainStub()
        default_result = train(default, 17, 3, "red", None)
        explicit_result = train(explicit_default, 17, 3, "red", None,
                                no_episode_reset=False)
        self.assertEqual(default_result, explicit_result)
        self.assertEqual(default.reset_calls, 3)
        self.assertEqual(default.feedbacks, explicit_default.feedbacks)

        continuous = _BrainStub()
        train(continuous, 17, 3, "red", None, no_episode_reset=True)
        self.assertEqual(continuous.reset_calls, 0)
        self.assertEqual(len(continuous.feedbacks), 3)
        self.assertTrue(all(terminal for _, terminal in continuous.feedbacks))


if __name__ == "__main__":
    unittest.main()
