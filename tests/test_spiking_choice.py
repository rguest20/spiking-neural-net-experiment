import unittest
from copy import deepcopy
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

from brain import SpikingBrain
from brain.spiking_choice import SpikingChoice
from rule_crossing.neural import channels, play
from rule_crossing.simulator import Crossing, GATES


class SpikingChoiceTest(unittest.TestCase):
    def test_rejection_weakens_the_fired_gate_once(self):
        brain = SpikingChoice(("cue",), 17, hidden=0)
        node = brain.lattice.nodes[brain.inputs["cue"]]
        action = brain.act(("cue",), learning=True)
        link = node.links[brain.motors[action]]
        before = link.weight
        brain.feedback(-1)
        self.assertLess(link.weight, before)
        after = link.weight
        brain.feedback(-1)
        self.assertEqual(link.weight, after)

    def test_observed_outcome_updates_a_silent_motor_path(self):
        brain = SpikingChoice(("cue",), 17, hidden=0)
        node = brain.lattice.nodes[brain.inputs["cue"]]
        observed, other = (node.links[motor] for motor in brain.motors)
        before, other_before = observed.weight, other.weight
        rng = brain.random.getstate()

        brain.watch(("cue",), 0)
        self.assertTrue(brain.lattice.spikes.isdisjoint(brain.motors))
        self.assertTrue(all(brain.lattice.nodes[motor].refractory == 0 for motor in brain.motors))
        self.assertEqual(observed.weight, before)
        brain.feedback(-1)
        self.assertLess(observed.weight, before)
        self.assertGreater(other.weight, other_before)

        after = observed.weight
        brain.feedback(-1)
        self.assertEqual(observed.weight, after)
        brain.watch(("cue",), 0, imitate=True)
        self.assertGreater(observed.weight, after)
        self.assertTrue(brain.lattice.spikes.isdisjoint(brain.motors))
        self.assertEqual(brain.random.getstate(), rng)

    def test_watch_only_game_uses_learner_actions_only_for_evaluation(self):
        choice = SpikingChoice.act
        observed = SpikingChoice.watch
        attempts = []
        demonstrations = []

        def act(brain, cues, *, learning):
            attempts.append(learning)
            return choice(brain, cues, learning=learning)

        def watch(brain, cues, action, *, imitate=False):
            demonstrations.append(imitate)
            return observed(brain, cues, action, imitate=imitate)

        for teacher, imitate, rejections in (("expert", True, 0), ("dunce", False, 4), ("dunce-imitation", True, 4)):
            with self.subTest(teacher=teacher):
                attempts.clear()
                demonstrations.clear()
                with patch.object(SpikingChoice, "act", act), patch.object(SpikingChoice, "watch", watch):
                    lines = play(Crossing(4, "relational-and", 17), 17, episodes=4, hidden=8,
                                 plastic_features=True, comparisons=False, demonstrator=teacher)
                self.assertTrue(attempts)
                self.assertFalse(any(attempts))
                self.assertEqual(demonstrations, [imitate] * 4)
                self.assertIn(f"  Demonstrator rejections: {rejections}/4.", lines)

    def test_frozen_features_preserve_links_and_outcome_probes_are_read_only(self):
        brain = SpikingChoice(("a", "b", "c"), 17, hidden=8, plastic_features=False)
        inputs = tuple(brain.inputs.values())

        def weights(positions):
            return {(source, target): synapse.weight for source in positions
                    for target, synapse in brain.lattice.nodes[source].links.items()}

        feature_weights = weights(inputs)
        motors_before = weights((brain.biases[-1],))
        for _ in range(24):
            brain.act(("a", "b"), learning=True)
            brain.feedback(1)
        self.assertEqual(weights(inputs), feature_weights)
        after_training = weights((brain.biases[-1],))
        self.assertNotEqual(after_training, motors_before)
        rng_before = brain.random.getstate()
        brain.act(("a", "b"), learning=False)
        brain.feedback(-1)
        self.assertEqual(brain.random.getstate(), rng_before)
        self.assertEqual(weights((brain.biases[-1],)), after_training)

    def test_raw_pair_encoding_and_larger_practice_pool(self):
        world = Crossing(6, "relational-xor", 17)
        practice, held_out = world.parties(pair_practice=512)
        base, base_held_out = Crossing(6, "relational-xor", 17).parties()
        self.assertEqual((len(practice), len(held_out)), (512, 64))
        self.assertEqual(held_out, base_held_out)
        self.assertLessEqual(set(base), set(practice))
        self.assertFalse({frozenset(party) for party in practice} & {frozenset(party) for party in held_out})
        raw = channels(held_out[0], comparisons=False)
        self.assertEqual(len(raw), 8)
        self.assertFalse(any(cue.startswith("different:") for cue in raw))

    def test_shared_crossing_keeps_prior_learning_and_freezes_probes(self):
        brain = SpikingBrain((("left", "right"),), 17)
        brain.choose(frozenset({"prior"}), ("left", "right"), learn=True)
        brain.feedback(1, terminal=True)
        receptor = brain.receptors[(("left", "right"), ("prior",))]
        relay, = brain.lattice.nodes[receptor].neighbours
        prior = deepcopy(brain.lattice.nodes[relay].links)
        play(Crossing(1, "single", 17), 17, episodes=0, hidden=64,
             plastic_features=True, comparisons=False, brain=brain)
        for target, link in prior.items():
            self.assertEqual(brain.lattice.nodes[relay].links[target], link)
        self.assertIn(GATES, brain.controllers)
        self.assertEqual(brain.receptors[GATES, ("prior",)], receptor)
        before = brain.reward_updates
        lines = play(Crossing(4, "relational-and", 17), 17, episodes=4, hidden=64,
                     plastic_features=True, comparisons=False, ablate_growth=True, brain=brain)
        self.assertGreater(brain.reward_updates, before)
        self.assertTrue(any("suppressing newly grown channels" in line for line in lines))

    def test_shared_watch_credits_without_learner_training_actions(self):
        brain = SpikingBrain((GATES,), 17)
        calls = []
        choose = SpikingBrain.choose

        def record(learner, cues, menu, *, learn):
            calls.append(learn)
            return choose(learner, cues, menu, learn=learn)

        with patch.object(SpikingBrain, "choose", record):
            play(Crossing(4, "relational-and", 17), 17, episodes=4, hidden=64,
                 plastic_features=True, comparisons=False, demonstrator="expert", brain=brain)
        self.assertTrue(calls)
        self.assertFalse(any(calls))
        self.assertEqual(brain.observed_updates, 4)

    def test_cli_reuses_one_brain_across_levels(self):
        from rule_crossing.__main__ import main

        with patch("sys.argv", ["rule_crossing", "--level", "1", "4", "--episodes", "2"]), \
             patch("rule_crossing.__main__.neural.play", wraps=play) as calls, redirect_stdout(StringIO()):
            main()
        self.assertEqual(calls.call_count, 2)
        first, second = (call.kwargs["brain"] for call in calls.call_args_list)
        self.assertIsInstance(first, SpikingBrain)
        self.assertIs(first, second)
