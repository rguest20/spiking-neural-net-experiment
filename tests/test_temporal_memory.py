import unittest

from experiments.relational_games import delayed_action
from experiments.sensory_plasticity import make_learning_circuit
from experiments.temporal_memory import make_circuit, memory_probe, run


class TemporalMemoryTest(unittest.TestCase):
    def test_disabled_mechanisms_preserve_existing_dynamics_and_updates(self):
        baseline, inputs, base, edges = make_learning_circuit(1017, 16, adaptation=False)
        candidate, other_inputs, lattice = make_circuit(1017, 16, "control")
        base.normalize_by_target = True
        baseline.exploration_current = 64.0
        baseline.explore_available = True
        for pair in (("a", "a"), ("a", "b"), ("c", "b")) * 4:
            action = delayed_action(baseline, inputs, pair, 2, learning=True)
            self.assertEqual(action, delayed_action(candidate, other_inputs, pair, 2, learning=True))
            reward = 1.0 if action is not None and (action == 0) == (pair[0] == pair[1]) else -1.0
            trace = base.snapshot_reward_trace()
            self.assertEqual(trace, lattice.snapshot_reward_trace())
            baseline.feedback(reward)
            candidate.feedback(reward)
            base.apply_reward(trace, reward)
            lattice.apply_reward(trace, reward)
        for source, target in edges:
            self.assertEqual(base.nodes[source].links[target].weight, lattice.nodes[source].links[target].weight)
        self.assertEqual(baseline.rng.getstate(), candidate.rng.getstate())

    def test_ablation_probe_preserves_weights_stability_and_rng(self):
        controller, inputs, lattice = make_circuit(1017, 16, "both")
        initial_weights = {(source, target): lattice.nodes[source].links[target].weight
                           for source, target in lattice.edges}
        initial_stability = lattice.stability.copy()
        rng = controller.rng.getstate()
        result = memory_probe(controller, inputs, lattice, 10, 17)
        self.assertEqual(result["same_pairs"], 12)
        self.assertEqual(result["different_pairs"], 132)
        self.assertGreater(result["same_hidden_changed"], 0)
        for category in ("same", "different"):
            self.assertEqual(result[f"{category}_action_changed"],
                             result[f"{category}_action_switched"] + result[f"{category}_abstention_changed"])
        self.assertEqual(initial_weights, {(source, target): lattice.nodes[source].links[target].weight
                                           for source, target in lattice.edges})
        self.assertEqual(initial_stability, lattice.stability)
        self.assertEqual(rng, controller.rng.getstate())

    def test_reversal_runner_counts_trials_and_rejects_partial_batches(self):
        results = run(17, 16, 8, 2, "both")
        self.assertEqual([row["phase"] for row in results], ["untrained", "original", "reversed", "restored"])
        self.assertEqual(results[-1]["training"]["positive"] + results[-1]["training"]["negative"], 48)
        self.assertEqual(results[-1]["held"]["trials"], 8)
        held = results[-1]["held"]
        self.assertEqual(held["correct"] + held["reversed_rule_correct"] + held["abstentions"], held["trials"])
        self.assertEqual([row["phase"] for row in run(17, 0, 8, 2, "control")], ["untrained"])
        with self.assertRaises(ValueError):
            run(17, 17, 8, 2, "both")
