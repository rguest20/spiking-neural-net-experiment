import unittest

from experiments.cognitive_suite import (
    CANDIDATES,
    CHAIN_ACTIONS,
    GRID_BLOCKS,
    GRID_DELTA,
    GRID_GOAL,
    GRID_ATTEMPTS,
    GRID_PROBES,
    GRID_STEP_REWARD,
    GRID_START,
    RISK_ACTIONS,
    CausalChain,
    RiskRewardTrap,
    SpatialDetour,
    grid_shortest_path,
    preset_options,
    run_causal_chain,
    _run_grid_phase,
)


class _FakeRng:
    def seed(self, _seed):
        pass


class _AlwaysActionZero:
    def __init__(self):
        self.rng = _FakeRng()
        self.feedbacks = []

    def choose(self, _observation, menu, *, learn):
        return menu[0]

    def feedback(self, reward, *, terminal):
        self.feedbacks.append((reward, terminal))


class CognitiveSuiteTests(unittest.TestCase):
    def test_production_candidates_and_continuous_vte_ablation_options(self):
        self.assertEqual(CANDIDATES, ("integrated_default", "vte_referee", "no_vte_ablation", "vte_depth_2",
                                      "vte_depth_2_cap_0.0", "vte_depth_2_cap_0.02", "vte_depth_2_cap_0.05"))
        self.assertTrue(preset_options("integrated_default")["ignore_terminal_flag"])
        ablation = preset_options("no_vte_ablation")
        self.assertTrue(ablation["ignore_terminal_flag"])
        self.assertFalse(ablation["vte_lookahead"])
        self.assertFalse(ablation["spiking_vte"])
        self.assertEqual(ablation["vte_value_gain"], 0.0)
        self.assertEqual(ablation["vte_change_gain"], 0.0)
        depth_two = preset_options("vte_depth_2")
        self.assertEqual(depth_two["vte_rollout_depth"], 2)
        self.assertEqual(preset_options("integrated_default")["vte_rollout_depth"], 2)
        self.assertEqual(preset_options("vte_depth_2_cap_0.02")["endogenous_omissions_value_cap"], 0.02)

    def test_risk_trap_has_stable_observation_and_expected_arm_returns(self):
        env = RiskRewardTrap(5)
        self.assertEqual(env.observation, frozenset({"risk-reward-context"}))
        self.assertEqual(env.step("steady", reversed_arms=False), 0.45)
        self.assertEqual(env.step("volatile", reversed_arms=True), 0.45)
        self.assertIn(env.step("steady", reversed_arms=True), (1.0, -1.2))
        self.assertEqual(RISK_ACTIONS, ("steady", "volatile"))

    def test_causal_chain_defers_outcome_until_the_third_step(self):
        env = CausalChain()
        self.assertIn("approach", env.observe())
        self.assertEqual(env.step("action0"), (0.0, False))
        self.assertIn("following-distance", env.observe())
        self.assertEqual(env.step("action1"), (0.0, False))
        self.assertIn("hazard", env.observe())
        self.assertEqual(env.step("action0"), (-1.0, True))
        self.assertEqual(CHAIN_ACTIONS, ("action0", "action1"))

    def test_grid_phases_have_eight_twelve_eight_step_optima(self):
        self.assertEqual((GRID_ATTEMPTS, GRID_PROBES, GRID_STEP_REWARD), (250, 20, 0.0))
        self.assertEqual(grid_shortest_path(GRID_BLOCKS["baseline"]), 8)
        self.assertEqual(grid_shortest_path(GRID_BLOCKS["detour"]), 12)
        self.assertEqual(grid_shortest_path(GRID_BLOCKS["shortcut"]), 8)
        self.assertNotIn(GRID_START, GRID_BLOCKS["detour"])
        self.assertNotIn(GRID_GOAL, GRID_BLOCKS["detour"])

    def test_spatial_phase_returns_frozen_probe_metrics(self):
        metrics = _run_grid_phase(_AlwaysActionZero(), 17, "baseline", attempts=2, probes=3)
        self.assertEqual(metrics["goal_rate"], 0.0)
        self.assertIsNone(metrics["mean_steps_to_goal"])
        self.assertEqual(metrics["shortcut_adoption_rate"], 0.0)

    def test_grid_observation_reports_location_and_visible_adjacent_walls(self):
        env = SpatialDetour("baseline")
        observation = env.observe()
        self.assertIn("agent:0:0", observation)
        self.assertNotIn("goal:4:4", observation)
        self.assertNotIn("spatial-grid", observation)
        self.assertIn("adjacent-cell:1:0", observation)
        self.assertEqual(len(observation), 7)
        self.assertIn("wall:south", observation)
        self.assertIn("open:east", observation)
        self.assertEqual(env.step("east"), (GRID_STEP_REWARD, False, False))

    def test_valid_move_drops_receptor_cosine_below_stall_cutoff_but_wall_bump_does_not(self):
        def cosine(left, right):
            # The engine also drives its shared baseline receptor on every input.
            left, right = left | {"<baseline>"}, right | {"<baseline>"}
            return len(left & right) / (len(left) * len(right)) ** 0.5

        worst_valid_move = 0.0
        for phase in ("baseline", "detour", "shortcut"):
            env = SpatialDetour(phase)
            for x in range(5):
                for y in range(5):
                    if (x, y) in env.blocked:
                        continue
                    env.position = (x, y)
                    before = env.observe()
                    for action, (dx, dy) in GRID_DELTA.items():
                        target = (x + dx, y + dy)
                        if (0 <= target[0] < 5 and 0 <= target[1] < 5
                                and target not in env.blocked):
                            env.position = target
                            worst_valid_move = max(worst_valid_move, cosine(before, env.observe()))
                    env.position = (x, y)
        self.assertLessEqual(worst_valid_move, 0.667)
        env = SpatialDetour("baseline")
        before = env.observe()
        env.step("south")
        self.assertEqual(cosine(before, env.observe()), 1.0)

    def test_causal_probe_execution_does_not_call_episode_reset(self):
        brain = _AlwaysActionZero()
        result = run_causal_chain(brain, 17, training_episodes=2, probe_episodes=3)
        self.assertEqual(result["step0_enter_rate"], 1.0)
        self.assertEqual(result["step1_safe_pace_rate"], 1.0)
        self.assertEqual(result["chain_success_rate"], 1.0)
        self.assertEqual(len(brain.feedbacks), 6)


if __name__ == "__main__":
    unittest.main()
