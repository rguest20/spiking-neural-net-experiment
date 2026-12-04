import random
import unittest
from unittest.mock import patch

from experiments.learning_diagnostics import DiagnosticLattice, contrast_probe, probe, probe_with_weights, run
from experiments.relational_games import delayed_action, delayed_score
from experiments.reward_recurrence import apply_batch
from experiments.sensory_plasticity import abstentions, make_learning_circuit


class LearningDiagnosticsTest(unittest.TestCase):
    def test_frozen_probe_matches_scoring_without_changing_weights_or_rng(self):
        controller, inputs, base, edges = make_learning_circuit(1017, 8, adaptation=False)
        lattice = DiagnosticLattice(base, controller.motors)
        controller.lattice = lattice
        pairs = [("a", "a"), ("a", "b"), ("c", "a")]
        weights = {(source, target): node.links[target].weight for source, node in lattice.nodes.items()
                   for target in node.links}
        rng = controller.rng.getstate()
        observed = probe(controller, lattice, inputs, pairs, 2, 31)
        self.assertEqual(observed["correct"], delayed_score(controller, inputs, pairs, 2, 31))
        self.assertEqual(observed["abstentions"], abstentions(controller, inputs, pairs, 2, 31))
        self.assertEqual(observed["trials"], len(pairs))
        self.assertEqual(controller.rng.getstate(), rng)
        self.assertEqual(weights, {(source, target): node.links[target].weight
                                   for source, node in lattice.nodes.items() for target in node.links})
        contrast = contrast_probe(controller, lattice, inputs, 2, 31)
        self.assertEqual(contrast["comparisons"], 132)
        self.assertGreater(contrast["hidden_contrasts"], 0)
        self.assertEqual(controller.rng.getstate(), rng)
        self.assertEqual(weights, {(source, target): node.links[target].weight
                                   for source, node in lattice.nodes.items() for target in node.links})
        source, target = edges[0]
        original = lattice.nodes[source].links[target].weight
        with patch("experiments.learning_diagnostics.probe", side_effect=RuntimeError("probe failed")):
            with self.assertRaisesRegex(RuntimeError, "probe failed"):
                probe_with_weights(controller, lattice, inputs, {(source, target): 0.1}, pairs, 2, 31)
        self.assertEqual(lattice.nodes[source].links[target].weight, original)

    def test_stronger_random_pulse_changes_motor_competition_without_task_input(self):
        baseline, _, original, _ = make_learning_circuit(1017, 8, adaptation=False)
        boosted, _, other, _ = make_learning_circuit(1017, 8, adaptation=False)
        normal_lattice = DiagnosticLattice(original, baseline.motors)
        boosted_lattice = DiagnosticLattice(other, boosted.motors, pulse_boost=64.0)
        first, second = baseline.motors
        self.assertEqual(normal_lattice.tick({first}, competition=baseline.motors, currents={second: 10}), {second})
        self.assertEqual(boosted_lattice.tick({first}, competition=boosted.motors, currents={second: 10}), {first})
        self.assertEqual(boosted_lattice.last_pulse, first)

    def test_silent_probes_report_missing_hidden_spikes(self):
        controller, inputs, base, edges = make_learning_circuit(1017, 8, adaptation=False)
        lattice = DiagnosticLattice(base, controller.motors)
        controller.lattice = lattice
        for source, target in edges:
            lattice.nodes[source].links[target].weight = 0.0
        observed = probe(controller, lattice, inputs, [("a", "a"), ("a", "b")], 2, 31)
        self.assertEqual(observed["abstentions"], 2)
        self.assertEqual(observed["silent_without_hidden"], 2)
        self.assertEqual(observed["second_hidden_spikes"], 0)

    def test_tracking_and_interleaved_probes_preserve_learning(self):
        original, inputs, original_lattice, _ = make_learning_circuit(1017, 8, adaptation=True)
        tracked, tracked_inputs, base, _ = make_learning_circuit(1017, 8, adaptation=True)
        lattice = DiagnosticLattice(base, tracked.motors)
        tracked.lattice = lattice
        batches = [[], []]
        rngs = [random.Random(3), random.Random(3)]
        for index, pair in enumerate((("a", "a"), ("a", "b"), ("c", "b"), ("d", "d")) * 8):
            actions = []
            for controller, cells, network, batch in (
                (original, inputs, original_lattice, batches[0]),
                (tracked, tracked_inputs, lattice, batches[1]),
            ):
                action = delayed_action(controller, cells, pair, 2, learning=True)
                actions.append(action)
                reward = 1.0 if action is not None and (action == 0) == (pair[0] == pair[1]) else -1.0
                batch.append((network.snapshot_reward_trace(), reward))
                controller.feedback(reward)
            self.assertEqual(actions[0], actions[1])
            if (index + 1) % 16 == 0:
                for network, batch, rng in zip((original_lattice, lattice), batches, rngs, strict=True):
                    apply_batch(network, batch, "reward", rng)
                    batch.clear()
                probe(tracked, lattice, tracked_inputs, [("a", "b"), ("c", "c")], 2, 31)
                contrast_probe(tracked, lattice, tracked_inputs, 2, 31)
        self.assertEqual(original.rng.getstate(), tracked.rng.getstate())
        for source, node in original_lattice.nodes.items():
            for target, link in node.links.items():
                self.assertEqual(link.weight, lattice.nodes[source].links[target].weight)

    def test_credit_breakdown_accounts_for_each_training_trial(self):
        counts = run(17, 32, 8, 2, adaptation=False, mode="reward")[-1]["training"]
        self.assertEqual(counts["positive"] + counts["negative"], 32)
        self.assertEqual(counts["same_positive"] + counts["different_positive"], counts["positive"])
        self.assertEqual(counts["same_negative"] + counts["different_negative"], counts["negative"])
        self.assertAlmostEqual(counts["same_negative_trace_mass"] + counts["different_negative_trace_mass"],
                               counts["negative_trace_mass"])
        self.assertGreater(counts["first_source_trace_mass"], 0)
        self.assertGreater(counts["second_source_trace_mass"], 0)
        self.assertGreater(counts["exploration_pulses"], 0)
        self.assertLessEqual(counts["exploration_pulses_followed"], counts["exploration_pulses"])
