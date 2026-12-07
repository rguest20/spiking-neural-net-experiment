import unittest
from copy import deepcopy
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

from brain import SpikingBrain
from rule_crossing.neural import DEMONSTRATORS, channels, play
from rule_crossing.simulator import Crossing, GATES


class RuleCrossingNeuralTest(unittest.TestCase):
    def test_channels_encode_only_raw_traveler_traits(self):
        party = Crossing(6, "relational-xor", 17).parties()[1][0]
        encoded = channels(party)
        self.assertEqual(len(encoded), 8)
        self.assertTrue(all(cue.split(":", 1)[0] in ("0", "1") for cue in encoded))
        self.assertFalse(any(cue.startswith(("different:", "same:")) for cue in encoded))

    def test_demonstrations_present_raw_action_and_outcome_without_motor_credit(self):
        world = Crossing(4, "relational-and", 17)
        brain = SpikingBrain((GATES,), 17)
        observed = []
        choices = []
        original_sense = SpikingBrain.sense
        original_choose = SpikingBrain.choose

        def sense(learner, features, menu, *, learn):
            observed.append(features)
            return original_sense(learner, features, menu, learn=learn)

        def choose(learner, features, menu, *, learn):
            choices.append(learn)
            return original_choose(learner, features, menu, learn=learn)

        with patch.object(SpikingBrain, "sense", sense), patch.object(SpikingBrain, "choose", choose):
            lines = play(world, 17, episodes=4, demonstrator="explorer", brain=brain)

        self.assertEqual(set(DEMONSTRATORS), {"expert", "explorer", "fallible", "dunce"})
        self.assertTrue(observed)
        flattened = set().union(*observed)
        self.assertTrue(any(value.startswith("0:") for value in flattened))
        self.assertTrue(any(value.startswith("1:") for value in flattened))
        self.assertTrue(any(value.startswith("witnessed_gate=") for value in flattened))
        self.assertTrue(any(value.startswith("outcome=") for value in flattened))
        self.assertTrue(choices)
        self.assertFalse(any(choices))
        self.assertEqual(brain.reward_updates, 0)
        self.assertTrue(any(line.startswith("  Demonstrator rejections: ") for line in lines))

    def test_larger_practice_pool_keeps_held_out_pairs_separate(self):
        world = Crossing(6, "relational-xor", 17)
        practice, held_out = world.parties(pair_practice=512)
        base, base_held_out = Crossing(6, "relational-xor", 17).parties()
        self.assertEqual((len(practice), len(held_out)), (512, 64))
        self.assertEqual(held_out, base_held_out)
        self.assertLessEqual(set(base), set(practice))
        self.assertFalse({frozenset(party) for party in practice} & {frozenset(party) for party in held_out})

    def test_shared_crossing_keeps_prior_learning_and_freezes_probes(self):
        brain = SpikingBrain((("left", "right"),), 17)
        brain.choose(frozenset({"prior"}), ("left", "right"), learn=True)
        brain.feedback(1, terminal=True)
        receptor = brain.receptors[(("left", "right"), ("prior",))]
        relay, = brain.lattice.nodes[receptor].neighbours
        prior = deepcopy(brain.lattice.nodes[relay].links)
        play(Crossing(1, "single", 17), 17, episodes=0, brain=brain)
        for target, link in prior.items():
            self.assertEqual(brain.lattice.nodes[relay].links[target], link)
        self.assertIn(GATES, brain.controllers)
        self.assertEqual(brain.receptors[GATES, ("prior",)], receptor)
        before = brain.reward_updates
        lines = play(Crossing(4, "relational-and", 17), 17, episodes=4,
                     ablate_growth=True, brain=brain)
        self.assertGreater(brain.reward_updates, before)
        self.assertTrue(any("suppressing newly grown channels" in line for line in lines))

    def test_shared_demonstrations_do_not_credit_a_motor_path(self):
        brain = SpikingBrain((GATES,), 17)
        observations = []
        original_sense = SpikingBrain.sense

        def sense(learner, features, menu, *, learn):
            observations.append(features)
            return original_sense(learner, features, menu, learn=learn)

        initial_updates = brain.reward_updates
        with patch.object(SpikingBrain, "sense", sense):
            play(Crossing(4, "relational-and", 17), 17, episodes=4,
                 demonstrator="expert", brain=brain)
        self.assertTrue(any(any(value.startswith("witnessed_gate=") for value in observation)
                            for observation in observations))
        self.assertTrue(any(any(value.startswith("outcome=") for value in observation)
                            for observation in observations))
        self.assertEqual(brain.reward_updates, initial_updates)
        self.assertIn((GATES, ("outcome=accepted",)), brain.receptors)

    def test_cli_reuses_one_brain_across_levels(self):
        from rule_crossing.__main__ import main

        with patch("sys.argv", ["rule_crossing", "--level", "1", "4", "--episodes", "2"]), \
             patch("rule_crossing.__main__.neural.play", wraps=play) as calls, \
             redirect_stdout(StringIO()):
            main()
        self.assertEqual(calls.call_count, 2)
        first, second = (call.kwargs["brain"] for call in calls.call_args_list)
        self.assertIsInstance(first, SpikingBrain)
        self.assertIs(first, second)
