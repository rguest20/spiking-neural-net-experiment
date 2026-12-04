import unittest

from brain.spiking_choice import SpikingChoice
from rule_crossing.neural import channels
from rule_crossing.simulator import Crossing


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
        world = Crossing(4, "relational-xor", 17)
        practice, held_out = world.parties(pair_practice=512)
        base, base_held_out = Crossing(4, "relational-xor", 17).parties()
        self.assertEqual((len(practice), len(held_out)), (512, 64))
        self.assertEqual(held_out, base_held_out)
        self.assertLessEqual(set(base), set(practice))
        self.assertFalse({frozenset(party) for party in practice} & {frozenset(party) for party in held_out})
        raw = channels(held_out[0], comparisons=False)
        self.assertEqual(len(raw), 8)
        self.assertFalse(any(cue.startswith("different:") for cue in raw))
