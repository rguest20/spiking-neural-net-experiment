import unittest

from experiments.three_mechanisms import Condition, effective_credit_mass, make_circuit, run


class ThreeMechanismsTest(unittest.TestCase):
    def test_matched_circuits_only_change_requested_motor_polarities(self):
        baseline = Condition("baseline", False, False, False)
        combined = Condition("combined", True, True, True)
        control, control_inputs, control_lattice, edges, _ = make_circuit(1017, 16, adaptation=False,
                                                                          condition=baseline)
        candidate, inputs, lattice, candidate_edges, inhibitory = make_circuit(1017, 16, adaptation=False,
                                                                               condition=combined)
        self.assertEqual(inputs, control_inputs)
        self.assertEqual(edges, candidate_edges)
        self.assertEqual(control.rng.getstate(), candidate.rng.getstate())
        self.assertEqual(len(inhibitory), 8)
        self.assertTrue(lattice.normalize_by_target)
        self.assertFalse(control_lattice.normalize_by_target)
        for source, node in control_lattice.nodes.items():
            for target, link in node.links.items():
                weight = lattice.nodes[source].links[target].weight
                self.assertEqual(weight, -link.weight if (source, target) in inhibitory else link.weight)

    def test_credit_measure_matches_target_local_normalization(self):
        first, second, target, other = (0, 0), (0, 1), (1, 0), (1, 1)
        trace = {(first, target): 1.0, (second, target): 1.0, (first, other): 0.4}
        self.assertAlmostEqual(effective_credit_mass(trace, balanced=False), 2.4)
        self.assertAlmostEqual(effective_credit_mass(trace, balanced=True), 1.4)

    def test_combined_mechanisms_train_and_probe_inhibitory_ablation(self):
        condition = Condition("combined", True, True, True)
        result = run(17, 64, 16, 2, adaptation=False, condition=condition)
        self.assertGreater(result["exploration_pulses"], 0)
        self.assertEqual(result["exploration_followed"], result["exploration_pulses"])
        self.assertGreater(result["inhibitory_changed"], 0)
        self.assertEqual(result["held"]["trials"], 8)
        self.assertEqual(result["inhibitory_ablated"]["trials"], 8)
        self.assertEqual(result["training_positive"] + result["training_negative"], 64)
