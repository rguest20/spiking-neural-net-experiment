import unittest
from random import Random

from brain import SpikingBrain
from brain.lattice import SpikingLattice, SpikingNode
from brain.temporal_context import TemporalReservoir
from experiments.context_fixed_budget import TEST_DETAILS, choose, frozen, new_brain, observation, train, weights


class NeuralContextTests(unittest.TestCase):
    def lattice(self, mode):
        source, target = (0, 0), (0, 1)
        node = SpikingNode((target,))
        node.forge_link(target, 1.1)
        lattice = SpikingLattice(nodes={source: node, target: SpikingNode(())}, sparse=True, context_mode=mode)
        return lattice, source, target

    def test_tick_records_local_tags_and_they_decay_without_a_scan(self):
        lattice, source, target = self.lattice("tags")
        lattice.tick({source})
        lattice.tick()
        self.assertGreater(lattice.tag_factor(source, target), 0)
        recent = lattice.tag_factor(source, target)
        for _ in range(4):
            lattice.tick()
        self.assertLess(lattice.tag_factor(source, target), recent)
        lattice.reset_tags()
        self.assertEqual(lattice.tag_factor(source, target), 0)

    def test_context_modulation_is_graded_and_context_reset_keeps_weights(self):
        lattice, source, target = self.lattice("transmission")
        for _ in range(10):
            lattice.reset_activity()
            lattice.tick({source, target})
        lattice.reset_activity()
        lattice.tick({source})
        lattice.tick()
        lattice.reinforce_context(source, target)
        familiar = lattice.effective_weight(source, target)
        weight = lattice.nodes[source].links[target].weight
        lattice.reset_context()
        unfamiliar = lattice.effective_weight(source, target)
        self.assertGreater(unfamiliar, 0)
        self.assertLess(unfamiliar, familiar)
        self.assertEqual(lattice.nodes[source].links[target].weight, weight)

    def test_tags_and_transmission_can_be_ablated_independently(self):
        lattice, source, target = self.lattice("full")
        lattice.tick({source})
        lattice.tick()
        lattice.reinforce_context(source, target)
        self.assertGreater(lattice.tag_factor(source, target), 0)
        familiar = lattice.learning_factor(source, target)
        lattice.reset_context()
        self.assertGreater(lattice.tag_factor(source, target), 0)
        self.assertLess(lattice.learning_factor(source, target), familiar)
        lattice.reset_tags()
        self.assertEqual(lattice.tag_factor(source, target), 0)
        self.assertEqual(lattice.nodes[source].links[target].context.observations, 1)

    def test_simultaneous_spikes_tag_existing_links_for_local_learning(self):
        lattice, source, target = self.lattice("tags")
        lattice.nodes[source].links[target].weight = 0.1
        lattice.tick({source, target}, learning=True)
        self.assertGreater(lattice.tag_factor(source, target), 0)
        self.assertGreater(lattice.nodes[source].links[target].weight, 0.1)

    def test_observed_actions_create_tags_without_motor_spikes(self):
        menu = ("left", "right")
        brain = SpikingBrain((menu,), 17, context_mode="full")
        self.assertTrue(brain.observe_move(frozenset({"cue"}), menu, "left", "accepted", 1, learn=True))
        self.assertTrue(brain.lattice.spikes.isdisjoint(brain.controllers[menu].motors))

    def test_positive_knowledge_can_be_revised_after_repeated_negative_feedback(self):
        menu = ("left", "right")
        brain = SpikingBrain((menu,), 17, context_mode="full")
        cue = frozenset({"cue"})
        for _ in range(20):
            brain.observe_move(cue, menu, "left", "accepted", 1, learn=True)
        brain.sleep()
        receptor = brain.receptors[menu, ("cue",)]
        relay, = brain.lattice.nodes[receptor].neighbours
        link = brain.lattice.nodes[relay].links[brain.controllers[menu].motors[0]]
        established = link.stable
        self.assertGreater(established, 0)
        for _ in range(12):
            brain.observe_move(cue, menu, "left", "rejected", -1, learn=True)
        self.assertLess(link.stable, established)

    def test_unfamiliar_feedback_does_not_count_as_familiar_contradiction(self):
        menu = ("left", "right")
        brain = SpikingBrain((menu,), 17, context_mode="plasticity")
        cue = frozenset({"cue"})
        brain.observe_move(cue, menu, "left", "accepted", 1, learn=True)
        receptor = brain.receptors[menu, ("cue",)]
        relay, = brain.lattice.nodes[receptor].neighbours
        motor = brain.controllers[menu].motors[0]
        link = brain.lattice.nodes[relay].links[motor]
        link.stable, link.labile = 0.4, 0.012
        link.refresh_weight()
        link.context.preference = 1.0
        link.context.tag_tick = brain.lattice.context_clock
        link.context.sample = 0.0
        for _ in range(12):
            brain._reward({(relay, motor): 1.0}, -1, terminal=True)
        self.assertEqual(link.stable, 0.4)
        self.assertEqual(link.contradictions, 0)
        link.context.sample = 1.0
        for _ in range(8):
            brain._reward({(relay, motor): 1.0}, -1, terminal=True)
        self.assertLess(link.stable, 0.4)

    def test_persistent_unfamiliar_contradiction_can_eventually_revise(self):
        menu = ("left", "right")
        brain = SpikingBrain((menu,), 17, context_mode="plasticity")
        brain.observe_move(frozenset({"cue"}), menu, "left", "accepted", 1, learn=True)
        receptor = brain.receptors[menu, ("cue",)]
        relay, = brain.lattice.nodes[receptor].neighbours
        motor = brain.controllers[menu].motors[0]
        link = brain.lattice.nodes[relay].links[motor]
        link.stable, link.labile = 0.4, 0.012
        link.refresh_weight()
        link.context.preference = 1.0
        link.context.tag_tick = brain.lattice.context_clock
        link.context.sample = 0.0
        for _ in range(64):
            brain._reward({(relay, motor): 1.0}, -1, terminal=True)
        self.assertLess(link.stable, 0.4)

    def test_existing_weight_without_preference_can_still_be_revised(self):
        menu = ("left", "right")
        brain = SpikingBrain((menu,), 17, context_mode="plasticity")
        brain._encode(frozenset({"cue"}), menu, grow=True)
        receptor = brain.receptors[menu, ("cue",)]
        relay, = brain.lattice.nodes[receptor].neighbours
        motor = brain.controllers[menu].motors[0]
        link = brain.lattice.nodes[relay].links[motor]
        link.stable, link.labile = 0.4, 0.012
        link.refresh_weight()
        for _ in range(4):
            brain._reward({(relay, motor): 1.0}, -1, terminal=True)
        self.assertLess(link.stable, 0.4)

    def test_recurrent_stable_weight_requires_repeated_local_contradiction(self):
        menu = ("left", "right")
        brain = SpikingBrain((menu,), 17, context_mode="plasticity")
        reservoir = TemporalReservoir.attach(brain, menu, 18)
        source = reservoir.cells[0]
        target = next(target for target in reservoir.cells if target in brain.lattice.nodes[source].links)
        link = brain.lattice.nodes[source].links[target]
        gate = brain._context_motor_gate(menu)
        brain.lattice.spikes = {source}
        reservoir._tick(brain, {target}, gate, learn=True)
        link.labile = 0.4
        link.stable = 0.3
        link.refresh_weight()
        for index in range(10):
            brain.lattice.reset_activity()
            brain.lattice.spikes = {source}
            reservoir._tick(brain, None, gate, learn=True)
            if index == 0:
                self.assertEqual(link.stable, 0.3)
        self.assertLess(link.stable, 0.3)

    def test_contextual_normalization_does_not_erase_consolidated_weights(self):
        menu = ("left", "right")
        brain = SpikingBrain((menu,), 17, context_mode="plasticity")
        reservoir = TemporalReservoir.attach(brain, menu, 18, normalize_outgoing=True,
                                             normalization_scale=0.1, depression_rate=0)
        source = reservoir.cells[0]
        node = brain.lattice.nodes[source]
        links = [node.links[target] for target in reservoir.cells if target in node.links]
        for link in links:
            link.stable = link.labile = 0.5
            link.refresh_weight()
        target = next(target for target in reservoir.cells if target in node.links)
        brain.lattice.spikes = {source}
        reservoir._tick(brain, {target}, brain._context_motor_gate(menu), learn=True)
        self.assertTrue(all(link.stable == 0.5 for link in links))

    def test_fixed_budget_and_frozen_probe_preserve_learned_state(self):
        brain = new_brain(17, "full")
        count = len(brain.lattice.nodes)
        train(brain, Random(19), "shade", (0, 1, 2, 3), 24)
        before = weights(brain)
        preferences = {
            (source, target): (link.context.preference, link.context.observations)
            for source, node in brain.lattice.nodes.items()
            for target, link in node.links.items() if link.context is not None and link.context.observations
        }
        frozen(brain, "shade", TEST_DETAILS, 20)
        choose(brain, observation(0, 1, 8), learn=False)
        self.assertEqual(len(brain.lattice.nodes), count)
        self.assertEqual(weights(brain), before)
        self.assertEqual(
            {(source, target): (link.context.preference, link.context.observations)
             for source, node in brain.lattice.nodes.items()
             for target, link in node.links.items() if link.context is not None and link.context.observations},
            preferences,
        )


if __name__ == "__main__":
    unittest.main()
