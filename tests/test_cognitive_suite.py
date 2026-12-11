import unittest

from experiments.cognitive_suite import (
    CANDIDATES,
    CHAIN_ACTIONS,
    GRID_BLOCKS,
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
        self.assertEqual(CANDIDATES, ("integrated_default", "action_streak_omissions", "recall_stall_vte", "vte_referee", "no_vte_ablation", "vte_depth_2", "dendritic_2", "dendritic_3", "comp_dendritic_2", "comp_dendritic_3", "dendritic_2_fixed", "dendritic_3_fixed", "vol_dendritic_2", "vol_dendritic_3", "content_dendritic_2", "content_dendritic_3"))
        self.assertTrue(preset_options("action_streak_omissions")["endogenous_omissions_require_same_action"])
        self.assertTrue(preset_options("integrated_default")["endogenous_omissions_require_same_action"])
        self.assertTrue(preset_options("integrated_default")["ignore_terminal_flag"])
        self.assertTrue(preset_options("recall_stall_vte")["vte_stall_uncertainty"])
        ablation = preset_options("no_vte_ablation")
        self.assertTrue(ablation["ignore_terminal_flag"])
        self.assertFalse(ablation["vte_lookahead"])
        self.assertFalse(ablation["spiking_vte"])
        self.assertEqual(ablation["vte_value_gain"], 0.0)
        self.assertEqual(ablation["vte_change_gain"], 0.0)
        depth_two = preset_options("vte_depth_2")
        self.assertEqual(depth_two["vte_rollout_depth"], 2)
        self.assertEqual(preset_options("integrated_default")["vte_rollout_depth"], 2)
        self.assertEqual(preset_options("dendritic_2")["dendritic_branches"], 2)
        self.assertEqual(preset_options("dendritic_3")["dendritic_branches"], 3)
        self.assertEqual(preset_options("comp_dendritic_2")["dendritic_competence_threshold"], 0.20)
        self.assertEqual(preset_options("comp_dendritic_3")["dendritic_branches"], 3)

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
        self.assertIn("goal:4:4", observation)
        self.assertIn("wall:south", observation)
        self.assertIn("open:east", observation)
        self.assertEqual(env.step("east"), (GRID_STEP_REWARD, False, False))

    def test_causal_probe_execution_does_not_call_episode_reset(self):
        brain = _AlwaysActionZero()
        result = run_causal_chain(brain, 17, training_episodes=2, probe_episodes=3)
        self.assertEqual(result["step0_enter_rate"], 1.0)
        self.assertEqual(result["step1_safe_pace_rate"], 1.0)
        self.assertEqual(result["chain_success_rate"], 1.0)
        self.assertEqual(len(brain.feedbacks), 6)


if __name__ == "__main__":
    unittest.main()
