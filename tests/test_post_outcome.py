import unittest
from unittest.mock import patch

from experiments.post_outcome import make_circuit, post_outcome, run
from experiments.relational_games import delayed_action
from experiments.reward_recurrence import apply_batch


class PostOutcomeTest(unittest.TestCase):
    def test_wait_preserves_or_updates_credit_and_cues_encode_only_outcome(self):
        snapshots = {}
        for condition, reward in (("wait-frozen", -1.0), ("wait-evolving", -1.0),
                                  ("wait-neutral", -1.0), ("wait-outcome", -1.0),
                                  ("wait-outcome", 1.0)):
            controller, inputs, lattice, cues = make_circuit(1017, 16)
            delayed_action(controller, inputs, ("a", "b"), 2, learning=True)
            before = lattice.snapshot_reward_trace()
            trace, _, after_mass = post_outcome(lattice, cues, reward, condition, 4)
            snapshots[condition, reward] = trace
            if condition == "wait-frozen":
                self.assertEqual(trace, before)
            else:
                self.assertAlmostEqual(sum(trace.values()), after_mass)
        self.assertNotEqual(snapshots["wait-frozen", -1.0], snapshots["wait-evolving", -1.0])
        self.assertNotEqual(snapshots["wait-neutral", -1.0], snapshots["wait-outcome", -1.0])
        self.assertEqual(snapshots["wait-neutral", -1.0], snapshots["wait-outcome", 1.0])

    def test_frozen_credit_wait_is_matched_to_immediate_training(self):
        immediate = run(17, (0, 32), 16, 2, 4, "immediate")
        waited = run(17, (0, 32), 16, 2, 4, "wait-frozen")
        for first, second in zip(immediate, waited, strict=True):
            for key in ("held_correct", "swapped_correct", "practice_same_correct",
                        "practice_different_correct", "positive", "negative", "abstentions"):
                self.assertEqual(first[key], second[key], key)
        self.assertEqual(waited[-1]["positive"] + waited[-1]["negative"], 32)
        self.assertEqual(waited[-1]["held_trials"], 8)

    def test_invalid_checkpoints_and_windows_are_rejected(self):
        for checkpoints in ((), (16, 0), (1,), (16, 16)):
            with self.subTest(checkpoints=checkpoints), self.assertRaises(ValueError):
                run(17, checkpoints, 16, 2, 4, "immediate")
        with self.assertRaises(ValueError):
            run(17, (0,), 16, 2, 0, "immediate")

    def test_checkpoints_do_not_change_training_and_shuffle_only_sensory_credit(self):
        with patch("experiments.post_outcome.apply_batch", wraps=apply_batch) as apply:
            with_probes = run(17, (0, 16, 32), 16, 2, 4, "wait-outcome-shuffled")[-1]
        self.assertEqual([call.args[2] for call in apply.call_args_list], ["shuffled", "shuffled"])
        without_probes = run(17, (32,), 16, 2, 4, "wait-outcome-shuffled")[-1]
        self.assertEqual(with_probes, without_probes)
