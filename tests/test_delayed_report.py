import unittest
from unittest.mock import patch

from experiments.games import delayed_report, neural_sleep, plastic_timescales, temporal_order


class SharedBrainProbeTests(unittest.TestCase):
    def test_each_probe_constructs_one_shared_brain_and_keeps_frozen_controls(self):
        cases = (
            (delayed_report, lambda: delayed_report.run(11, 0, delays=(0,))),
            (temporal_order, lambda: temporal_order.run(11, 0, "first")),
            (plastic_timescales, lambda: plastic_timescales.run(11, 0)),
            (neural_sleep, lambda: neural_sleep.run(11, "wake only", 1, reversal=True)),
        )
        for module, execute in cases:
            with self.subTest(module=module.__name__):
                with patch.object(module, "_brain", wraps=module._brain) as make_brain:
                    scores = execute()
                self.assertEqual(make_brain.call_count, 1)
                self.assertTrue(scores)

    def test_delayed_report_exposes_untrained_and_frozen_protocol_controls(self):
        scores = delayed_report.run(17, 0, delays=(0,))
        self.assertEqual(
            set(scores),
            {
                "Untrained, old pictures",
                "Old pictures after first training",
                "Old pictures after new training",
                "New pictures after new training",
                "Transient context cleared",
                "No report cue",
            },
        )
        self.assertTrue(all(score.trials > 0 for score in scores.values()))


if __name__ == "__main__":
    unittest.main()
