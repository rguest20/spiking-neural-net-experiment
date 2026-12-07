import unittest
from unittest.mock import patch

from brain import SpikingBrain
from experiments import integrated_brain, memory_overwrite, sensorimotor_detour
from experiments.fixed_sensory_budget import FixedSensoryBrain
from experiments.games import inspection_transfer
from experiments.games.inspection import INSPECTION_ACTIONS
from experiments.games.context_doors import KEYS
from experiments.shared_detour import run as run_detour
from experiments.shared_integrated_brain import picture, run as run_integrated


class SharedDetourAndIntegratedTests(unittest.TestCase):
    def test_detour_does_not_instantiate_external_latch(self):
        brains = []
        def make_brain(*args, **kwargs):
            brain = SpikingBrain(*args, **kwargs)
            brains.append(brain)
            return brain

        with patch("experiments.shared_detour.SpikingBrain", side_effect=make_brain):
            result = run_detour(11, 1)
        for condition, brain in zip(result["results"].values(), brains, strict=True):
            self.assertGreater(condition["nodes"], condition["initial_nodes"])
            self.assertEqual(condition["nodes"], len(brain.lattice.nodes))
            self.assertLessEqual(condition["after"], result["probe_trials"])

    def test_integrated_run_does_not_instantiate_legacy_circuits(self):
        brains = []
        def make_brain(*args, **kwargs):
            brain = SpikingBrain(*args, **kwargs)
            brains.append(brain)
            return brain

        with patch("experiments.shared_integrated_brain.SpikingBrain", side_effect=make_brain):
            result = run_integrated(11, 1, 2)
        for condition, brain in zip(result["results"].values(), brains, strict=True):
            self.assertGreater(condition["nodes"], condition["initial_nodes"])
            self.assertEqual(condition["nodes"], len(brain.lattice.nodes))
            for stage in ("before", "after_old", "after_new", "context_reset", "random"):
                self.assertEqual(set(condition[stage]), {"old_signs", "new_signs", "update", "distractor"})

    def test_inspection_transfer_grows_by_default_and_accepts_fixed_control(self):
        sample = inspection_transfer.TransferWorld.sample_visits

        def small_sample(world, *args):
            return sample(world, *args)[:4]

        brains = []
        def make_brain(*args, **kwargs):
            brain = SpikingBrain(*args, **kwargs)
            brains.append(brain)
            return brain

        fixed = FixedSensoryBrain((INSPECTION_ACTIONS, KEYS), 19, channels=12, plasticity="aversive")
        with patch.object(inspection_transfer.TransferWorld, "sample_visits", small_sample), \
             patch.object(inspection_transfer, "SpikingBrain", side_effect=make_brain):
            result = inspection_transfer.play_shared(19, False)
            control = inspection_transfer.play_shared(19, False, brain=fixed)
        self.assertEqual(len(brains), 1)
        self.assertGreater(result["nodes"], result["initial_nodes"])
        self.assertEqual(result["nodes"], len(brains[0].lattice.nodes))
        self.assertEqual(control["initial_nodes"], control["nodes"])
        self.assertEqual(control["nodes"], len(fixed.lattice.nodes))

    def test_picture_encodes_only_observed_pixels(self):
        self.assertEqual(picture({(8, 2), (8, 3)}), frozenset({"pixel:8:2", "pixel:8:3"}))

    def test_commands_dispatch_to_shared_experiments_by_default(self):
        cases = (
            (sensorimotor_detour, "experiments.shared_detour.run", ["--episodes", "1"]),
            (memory_overwrite, "experiments.shared_memory_overwrite.run",
             ["--warmup", "1", "--episodes", "1", "--seeds", "11"]),
            (integrated_brain, "experiments.shared_integrated_brain.run",
             ["--warmup", "1", "--episodes", "2", "--seeds", "11"]),
        )
        for module, target, args in cases:
            with self.subTest(module=module.__name__), \
                 patch("sys.argv", [module.__name__, *args]), \
                 patch(target, return_value={}) as shared, \
                 patch("builtins.print"):
                module.main()
                self.assertTrue(shared.called)


if __name__ == "__main__":
    unittest.main()
