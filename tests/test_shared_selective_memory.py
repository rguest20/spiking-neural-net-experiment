import unittest
from unittest.mock import patch

from brain import SpikingBrain
from experiments.fixed_sensory_budget import FixedSensoryBrain
from experiments.shared_memory_overwrite import run as run_overwrite
from experiments.shared_selective_memory import ACTIONS, episode, probe, run


class SharedSelectiveMemoryTests(unittest.TestCase):
    def test_brain_receives_signals_only_at_the_start_and_scalar_terminal_reward(self):
        brain = FixedSensoryBrain((ACTIONS,), 17, channels=199)
        with patch.object(brain, "choose", return_value=None) as choose, \
                patch.object(brain, "feedback", wraps=brain.feedback) as feedback:
            won = episode(brain, (0, 1, None, 1, 0), 1, learn=True)
        self.assertFalse(won)
        self.assertEqual(choose.call_count, 5)
        self.assertEqual(len([mark for mark in choose.call_args_list[0].args[0]
                              if mark.startswith("signal:")]), 4)
        self.assertTrue(all(not any(mark.startswith("signal:") for mark in call.args[0])
                            for call in choose.call_args_list[1:]))
        feedback.assert_called_once_with(-0.03, terminal=True)

    def test_neural_controls_do_not_use_external_selection(self):
        brains = []
        def make_brain(*args, **kwargs):
            brain = SpikingBrain(*args, **kwargs)
            brains.append(brain)
            return brain

        with patch("experiments.shared_selective_memory.SpikingBrain", side_effect=make_brain):
            result = run(17, 0, episodes=1, warmup=0)
        self.assertEqual(result["probe_trials"], 32)
        for condition, brain in zip(result["results"].values(), brains, strict=True):
            self.assertGreater(condition["nodes"], condition["initial_nodes"])
            self.assertEqual(condition["nodes"], len(brain.lattice.nodes))
            for key in ("before", "random", "early", "learned", "flipped", "context_reset",
                        "replacement_before", "replacement_after", "original_after"):
                self.assertGreaterEqual(condition[key], 0)
                self.assertLessEqual(condition[key], 32)

    def test_invalid_budget_or_hidden_channel_is_rejected(self):
        for args in ((17, -1, 1, 0), (17, 5, 1, 0), (17, 0, 0, 0), (17, 0, 1, -1)):
            with self.assertRaises(ValueError):
                run(*args)

    def test_late_signal_is_visible_only_on_its_arrival(self):
        brain = FixedSensoryBrain((ACTIONS,), 17, channels=199)
        with patch.object(brain, "choose", return_value=None) as choose:
            episode(brain, (0, None, None, None, None), 1, learn=False,
                    late=frozenset({"signal:2:1"}))
        observations = [call.args[0] for call in choose.call_args_list]
        self.assertIn("signal:0:0", observations[0])
        self.assertIn("signal:2:1", observations[1])
        self.assertTrue(all(not any(mark.startswith("signal:") for mark in cue) for cue in observations[2:]))

    def test_memory_revision_uses_shared_lattice_without_a_gate(self):
        brains = []
        def make_brain(*args, **kwargs):
            brain = SpikingBrain(*args, **kwargs)
            brains.append(brain)
            return brain

        with patch("experiments.shared_memory_overwrite.SpikingBrain", side_effect=make_brain):
            result = run_overwrite(17, 0, warmup=1, episodes=1)
        for condition, brain in zip(result["results"].values(), brains, strict=True):
            self.assertGreater(condition["nodes"], condition["initial_nodes"])
            self.assertEqual(condition["nodes"], len(brain.lattice.nodes))
            for name in ("before", "after", "random", "context_reset"):
                self.assertEqual(set(condition[name]), {"update", "distractor", "same"})

    def test_probes_use_frozen_copies_of_dynamic_and_fixed_brains(self):
        def weights(brain):
            return {(source, target): (link.weight, getattr(link, "labile", None),
                                       getattr(link, "stable", None))
                    for source, node in brain.lattice.nodes.items() for target, link in node.links.items()}

        for brain in (SpikingBrain((ACTIONS,), 17, recurrent_context=True),
                      FixedSensoryBrain((ACTIONS,), 17, channels=12, recurrent_context=True)):
            with self.subTest(brain=type(brain).__name__):
                episode(brain, (0, None, None, None, None), 0, learn=True)
                clones = []
                def check_episode(probed, *args, **kwargs):
                    self.assertIsNot(probed, brain)
                    self.assertFalse(kwargs["learn"])
                    if not clones:
                        clones.append((probed, len(probed.lattice.nodes), weights(probed)))
                    return episode(probed, *args, **kwargs)

                initial = len(brain.lattice.nodes)
                initial_weights = weights(brain)
                with patch("experiments.shared_selective_memory.episode", side_effect=check_episode):
                    probe(brain, 0, 27)
                self.assertEqual(len(brain.lattice.nodes), initial)
                self.assertEqual(weights(brain), initial_weights)
                self.assertEqual(len(clones[0][0].lattice.nodes), clones[0][1])
                self.assertEqual(weights(clones[0][0]), clones[0][2])
