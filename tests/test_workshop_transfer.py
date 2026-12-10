import unittest

from experiments.workshop_transfer import ACTIONS, MOVE_LIMIT, WorkshopEnv, play_episode, probe


class WorkshopTransferEnvironmentTests(unittest.TestCase):
    class _BrainStub:
        def __init__(self):
            self.events = []
            self.clones = 0
            self.rng = self

        def __deepcopy__(self, memo):
            self.clones += 1
            clone = type(self)()
            clone.events = self.events
            memo[id(self)] = clone
            return clone

        def seed(self, seed):
            self.events.append(("seed", seed))

        def counters(self):
            return {"endogenous_boundaries": 0}

        def start_episode(self):
            self.events.append(("start_episode",))

        def choose(self, observation, actions, *, learn):
            self.events.append(("choose", observation, tuple(actions), learn))
            return None

        def feedback(self, reward, *, terminal):
            self.events.append(("feedback", reward, terminal))

    def solve(self, target):
        env = WorkshopEnv(17)
        env.start_episode(target, episode_id=8)
        if target == "ingot":
            actions = ("west", "interact", "east", "north", "interact", "south", "east", "deliver")
        else:
            actions = ("west", "interact", "east", "south", "interact", "north", "east", "deliver")
        rewards = []
        for action in actions:
            reward, terminal = env.step(action)
            rewards.append((reward, terminal))
        return env, actions, rewards

    def test_both_workflows_are_solvable_in_eight_moves(self):
        for target in ("ingot", "elixir"):
            with self.subTest(target=target):
                env, actions, rewards = self.solve(target)
                self.assertEqual(len(actions), 8)
                self.assertEqual(env.steps, 8)
                self.assertEqual(rewards, [(0.0, False)] * 7 + [(1.0, True)])

    def test_room_station_inventory_and_delivery_transitions(self):
        env = WorkshopEnv(29)
        env.start_episode("ingot", episode_id=1)
        self.assertIn("room:central_hall", env.observe())
        self.assertEqual(env.step("west"), (0.0, False))
        self.assertIn("station:ready", env.observe())
        self.assertEqual(env.step("interact"), (0.0, False))
        self.assertIn("holding:ore", env.observe())
        self.assertEqual(env.step("east"), (0.0, False))
        self.assertEqual(env.step("north"), (0.0, False))
        self.assertEqual(env.step("interact"), (0.0, False))
        self.assertIn("holding:ingot", env.observe())
        self.assertEqual(env.step("south"), (0.0, False))
        self.assertEqual(env.step("east"), (0.0, False))
        self.assertEqual(env.step("deliver"), (1.0, True))

        wrong = WorkshopEnv(29)
        wrong.start_episode("elixir", episode_id=1)
        for action in ("west", "interact", "east", "north", "interact", "south", "east"):
            wrong.step(action)
        self.assertEqual(wrong.step("deliver"), (-1.0, True))

    def test_timeout_is_a_negative_terminal_outcome(self):
        env = WorkshopEnv(47)
        env.start_episode("ingot", episode_id=4)
        for _ in range(MOVE_LIMIT - 1):
            self.assertEqual(env.step(None), (0.0, False))
        self.assertEqual(env.step(None), (-1.0, True))

    def test_delivery_attempt_outside_counter_is_nonterminal(self):
        env = WorkshopEnv(59)
        env.start_episode("ingot", episode_id=2)
        self.assertEqual(env.step("deliver"), (0.0, False))

    def test_observations_and_ambient_rotation_are_seed_deterministic(self):
        left, right = WorkshopEnv(101), WorkshopEnv(101)
        left.start_episode("ingot", episode_id=12)
        right.start_episode("ingot", episode_id=12)
        left_observations = [left.observe() for _ in range(6)]
        right_observations = [right.observe() for _ in range(6)]
        self.assertEqual(left_observations, right_observations)
        self.assertEqual(len([token for token in left_observations[0] if ":" in token]) - 3, 3)
        self.assertEqual(len(ACTIONS), 6)

        # Contract identity is not exposed before an observed pickup.
        ingot, elixir = WorkshopEnv(101), WorkshopEnv(101)
        ingot.start_episode("ingot", episode_id=3)
        elixir.start_episode("elixir", episode_id=3)
        self.assertEqual(ingot.observe(), elixir.observe())
        ingot.step("west")
        elixir.step("west")
        ingot.step("interact")
        elixir.step("interact")
        self.assertNotEqual(ingot.observe(), elixir.observe())

    def test_no_episode_reset_skips_brain_resets_and_default_matches_explicit_reset(self):
        default_brain = self._BrainStub()
        explicit_brain = self._BrainStub()
        default_result = play_episode(default_brain, WorkshopEnv(83), "ingot", learn=True)
        explicit_result = play_episode(explicit_brain, WorkshopEnv(83), "ingot", learn=True,
                                       reset_brain=True)
        self.assertEqual(default_result, explicit_result)
        self.assertEqual(default_brain.events, explicit_brain.events)
        self.assertEqual(sum(event[0] == "start_episode" for event in default_brain.events), 1)

        continuous_brain = self._BrainStub()
        for episode_id in range(2):
            play_episode(continuous_brain, WorkshopEnv(83), "ingot", learn=True,
                         episode_id=episode_id, reset_brain=False)
        self.assertFalse(any(event[0] == "start_episode" for event in continuous_brain.events))

    def test_uninterrupted_probe_uses_one_frozen_clone_for_all_30_trials(self):
        brain = self._BrainStub()
        result = probe(brain, 83, "ingot", episode_base=1_000_000, uninterrupted=True)
        self.assertEqual(brain.clones, 1)
        self.assertEqual(len(result["trial_accuracy"]), 30)
        self.assertEqual([item["trial"] for item in result["trial_accuracy"]], list(range(1, 31)))
        self.assertFalse(any(event[0] == "start_episode" for event in brain.events))
        self.assertEqual(sum(event[0] == "feedback" for event in brain.events), 30 * MOVE_LIMIT)


if __name__ == "__main__":
    unittest.main()
