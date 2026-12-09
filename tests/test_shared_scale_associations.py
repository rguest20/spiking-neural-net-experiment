import unittest
from experiments.shared_scale_associations import run


class SharedScaleTests(unittest.TestCase):
    def test_scale_probe_uses_fixed_shared_neurons_without_external_encoder(self):
        result = run(17, (2, 4), repeats=1)
        self.assertEqual(result["nodes"], 403)  # includes one fixed conflict monitor
        self.assertEqual(result["queries"], 32)
        self.assertEqual(result["before"]["queries"], 8)
        self.assertEqual(result["early_after_training"]["queries"], 8)
        self.assertEqual(result["checkpoints"][4]["all"]["queries"], 16)
        self.assertEqual(result["checkpoints"][4]["early"]["queries"], 8)

    def test_invalid_budget_is_rejected(self):
        for sizes, repeats in (((), 1), ((1,), 1), ((2,), 0)):
            with self.assertRaises(ValueError):
                run(17, sizes, repeats)
