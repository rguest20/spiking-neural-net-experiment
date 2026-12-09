import math
import unittest

from experiments import generalization_tournament as tournament


def seed_record(**changes):
    metrics = {"seq_stability_speed": 1.0, "seq_stability_retention": 1.0, "dungeon_acquisition": 0.5,
               "dungeon_retention": 0.25, "doors_adaptation": 0.6665, "signaling_adaptation": 0.625,
               "foraging_uncued": -45.0, "foraging_cued": 60.0}
    return {**metrics, **changes}


class GeneralizationTournamentTests(unittest.TestCase):
    def test_metrics_are_normalised_between_fixed_reference_points(self):
        summary = tournament.summarise("a", {1: seed_record()})
        for value in summary["normalised"].values():
            self.assertAlmostEqual(value, 1.0 if value > 0.75 else 0.5, places=3)
        clamped = tournament.summarise("b", {1: seed_record(seq_stability_speed=0.3, foraging_cued=200.0)})
        self.assertEqual(clamped["normalised"]["seq_stability_speed"], 0.0)
        self.assertEqual(clamped["normalised"]["foraging_cued"], 1.0)
        self.assertEqual((clamped["min_norm"], clamped["worst_metric"]), (0.0, "seq_stability_speed"))

    def test_geometric_mean_penalises_a_broken_task_through_its_floor(self):
        summary = tournament.summarise("a", {1: seed_record(dungeon_retention=0.0), 2: seed_record(dungeon_retention=0.0)})
        values = [max(1e-3, v) for v in summary["normalised"].values()]
        self.assertAlmostEqual(summary["geo_mean_norm"], math.prod(values) ** (1 / len(values)))
        self.assertLess(summary["geo_mean_norm"], 0.5 * summary["mean_norm"])

    def test_pareto_front_keeps_only_undominated_candidates(self):
        good = tournament.summarise("good", {1: seed_record()})
        worse = tournament.summarise("worse", {1: seed_record(dungeon_acquisition=0.4)})
        traded = tournament.summarise("traded", {1: seed_record(dungeon_acquisition=0.9, foraging_cued=0.0)})
        self.assertEqual(tournament.pareto_front([good, worse, traded]), {"good", "traded"})


if __name__ == "__main__":
    unittest.main()
