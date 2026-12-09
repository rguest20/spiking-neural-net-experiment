import unittest
from copy import deepcopy
from unittest.mock import patch

from brain import RustSpikingBrain
from brain.diagnostics import snapshot
from experiments import shared_sleep
from experiments.fixed_sensory_budget import FixedSensoryBrain


class SharedSleepTests(unittest.TestCase):
    def test_shared_generalization_uses_one_fixed_lattice_without_prototypes(self):
        result = shared_sleep.run_generalization(17, episodes=2, probe_count=2)
        self.assertEqual(result["lessons"], 8)
        self.assertEqual(result["before"]["examples"], 8)
        self.assertEqual(result["random"]["detail_queries"], 48)
        for condition in ("sleep", "wake_only", "shuffled_events"):
            self.assertEqual(result["results"][condition]["nodes"], 409)  # two fixed monitors
            self.assertEqual(result["results"][condition]["after"]["examples"], 8)
            self.assertEqual(result["results"][condition]["after"]["detail_queries"], 48)

    def test_reversal_changes_outcomes_not_cues_or_example_order(self):
        with patch.object(shared_sleep, "train", wraps=shared_sleep.train) as train:
            result = shared_sleep.run_relearning(17, episodes=2, probe_count=1)
        for before, after in ((train.call_args_list[0].args[1], train.call_args_list[1].args[1]),
                              (train.call_args_list[2].args[1], train.call_args_list[3].args[1])):
            for (index, cue, event), (new_index, new_cue, revised) in zip(before, after, strict=True):
                self.assertEqual((index, cue), (new_index, new_cue))
                self.assertEqual(revised, "static" if event == "static"
                                 else shared_sleep.EVENTS[(index + 1) % len(shared_sleep.EVENTS)])
        for condition in result["results"].values():
            self.assertEqual(condition["nodes"], 409)  # two fixed monitors
            self.assertEqual(condition["after_original"]["detail_correct"],
                             condition["after_reversal"]["detail_correct"])

    def test_frozen_queries_leave_original_brain_unchanged(self):
        brain = FixedSensoryBrain(shared_sleep.MENUS, 17, channels=199, plasticity="aversive")
        self.assertIsInstance(brain, RustSpikingBrain)
        shared_sleep.train(brain, shared_sleep.samples(17, 1), sleep=True)
        before = deepcopy(brain)
        shared_sleep.score(brain, shared_sleep.probes(17, 2), 19)
        self.assertEqual(snapshot(brain), snapshot(before))
        self.assertEqual({position: repr(node) for position, node in brain.research.nodes.items()},
                         {position: repr(node) for position, node in before.research.nodes.items()})
        self.assertEqual(brain.rng.getstate(), before.rng.getstate())

    def test_budgets_must_be_positive(self):
        for run in (shared_sleep.run_generalization, shared_sleep.run_relearning):
            with self.assertRaises(ValueError):
                run(17, 0, 1)
            with self.assertRaises(ValueError):
                run(17, 1, 0)
        with self.assertRaises(ValueError):
            shared_sleep.run_lifetime(17, 1, 1, 0)

    def test_many_associations_and_foraging_share_the_fixed_lattice(self):
        result = shared_sleep.run_lifetime(17, episodes=1, probe_count=1, forage_trials=2)
        self.assertLessEqual(result["nodes"], 424)
        self.assertEqual(result["many_lessons"], 384)
        self.assertEqual(result["random"]["many"]["queries"], 1024)
        for condition in result["results"].values():
            for phase in ("before", "after_layouts", "after_many", "after_foraging"):
                self.assertEqual(condition[phase]["many"]["queries"], 1024)
                self.assertEqual(condition[phase]["layouts"]["examples"], 4)
                self.assertEqual(sum(condition[phase]["foraging"].values()), 144)
