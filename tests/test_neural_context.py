import unittest
from copy import deepcopy
from random import Random
from unittest.mock import patch

from brain import SpikingBrain
from brain.associative import AssociativeLattice, AssociativeRelay, InhibitoryRelay
from brain.lattice import SpikingLattice, SpikingNode
from experiments.context_autapse import build as build_autapse, sense as sense_autapse
from experiments.context_fixed_budget import TEST_DETAILS, choose, frozen, new_brain, observation, run, train, weights
from experiments.context_recurrent import run as run_recurrent
from experiments.fixed_sensory_budget import FixedSensoryBrain
from rule_crossing.simulator import GATES


class NeuralContextTests(unittest.TestCase):
    def lattice(self, mode):
        source, target = (0, 0), (0, 1)
        node = SpikingNode((target,))
        node.forge_link(target, 1.1)
        lattice = SpikingLattice(nodes={source: node, target: SpikingNode(())}, sparse=True, context_mode=mode)
        return lattice, source, target

    def test_associative_observation_learns_recall_without_motor_credit(self):
        menu = ("left", "right")
        first = frozenset(f"a:{index}" for index in range(3))
        second = frozenset(f"b:{index}" for index in range(3))
        brain = SpikingBrain((menu,), 17, associative=True)
        brain._encode(first | second, menu, grow=True)
        initial = deepcopy(brain)
        motors = brain.controllers[menu].motors
        motor_links = {position: deepcopy({target: node.links[target] for target in motors})
                       for position, node in brain.lattice.nodes.items() if isinstance(node, AssociativeRelay)}
        for _ in range(16):
            brain.ablate_context()
            brain.sense(first | second, menu, learn=True)
            brain.advance(menu, 3, learn=True)
        brain.sleep()
        self.assertFalse(brain.eligibility)
        for position, links in motor_links.items():
            self.assertEqual(links, {target: brain.lattice.nodes[position].links[target] for target in motors})
        self.assertTrue(any(node.inhibitory for node in brain.lattice.nodes.values()))
        self.assertTrue(any(node.threshold != initial.lattice.nodes[position].threshold
                            for position, node in brain.lattice.nodes.items()))
        cut = deepcopy(brain)
        cut.ablate_associations()

        def recall(probe):
            probe.ablate_context()
            probe.sense(first, menu, learn=False)
            spikes = set(probe.lattice.spikes)
            for _ in range(6):
                probe.advance(menu, 1, learn=False)
                spikes.update(probe.lattice.spikes)
            return {feature for feature in second
                    if probe.lattice.nodes[probe.receptors[menu, (feature,)]].neighbours[0] in spikes}

        self.assertFalse(recall(initial))
        self.assertEqual(recall(deepcopy(brain)), second)
        self.assertFalse(recall(cut))
        cut.sense(first | second, menu, learn=True)
        cut.advance(menu, 3, learn=True)
        cut.sleep()

    def test_associative_frozen_activity_preserves_learning_state(self):
        menu = ("left", "right")
        brain = SpikingBrain((menu,), 17, associative=True, context_mode="full")
        cue = frozenset({"a", "b", "c"})
        brain.sense(cue, menu, learn=True)
        brain.sleep()
        nodes = deepcopy(brain.lattice.nodes)
        counters = deepcopy(brain.lattice.wake_activity)
        brain.ablate_context()
        brain.choose(cue | {"unseen"}, menu, learn=False)
        brain.advance(menu, 8, learn=False)
        self.assertEqual(nodes.keys(), brain.lattice.nodes.keys())
        self.assertEqual(counters, brain.lattice.wake_activity)
        self.assertFalse(brain.eligibility)
        for position, before in nodes.items():
            after = brain.lattice.nodes[position]
            self.assertEqual(before.threshold, after.threshold)
            self.assertEqual({target: link.weight for target, link in before.links.items()},
                             {target: link.weight for target, link in after.links.items()})
            if isinstance(before, InhibitoryRelay):
                self.assertEqual(before.target_activity, after.target_activity)

    def test_associative_sensing_and_terminal_feedback_do_not_reset_thought_state(self):
        menu = ("left", "right")
        brain = SpikingBrain((menu,), 17, associative=True, context_mode="full")
        with patch.object(brain.lattice, "reset_activity", wraps=brain.lattice.reset_activity) as reset:
            brain.sense(frozenset({"a", "b"}), menu, learn=True)
            brain.choose(frozenset({"b", "c"}), menu, learn=True)
            spikes = brain.lattice.spikes.copy()
            traces = brain.lattice.eligibility.copy()
            activity = {
                position: (node.potential, node.refractory, node.adaptation, node.context_activity,
                           node.context_tick, node.context_generation)
                for position, node in brain.lattice.nodes.items()
            }
            brain.feedback(1.0, terminal=True)
            reset.assert_not_called()
        self.assertEqual(spikes, brain.lattice.spikes)
        self.assertEqual(traces, brain.lattice.eligibility)
        self.assertEqual(activity, {
            position: (node.potential, node.refractory, node.adaptation, node.context_activity,
                       node.context_tick, node.context_generation)
            for position, node in brain.lattice.nodes.items()
        })
        self.assertFalse(brain.eligibility)

    def test_associative_effectors_and_episode_boundaries_remain_shared(self):
        first, second = ("left", "right"), ("x", "y")
        brain = SpikingBrain((first,), 17, associative=True)
        cue = frozenset({"a", "b", "c"})
        brain.sense(cue, first, learn=True)
        brain.advance(first, 3, learn=True)
        brain.ablate_context()
        self.assertFalse(brain.lattice.spikes)
        brain.register_action_group(second)
        brain.choose(cue, second, learn=True)
        self.assertTrue(brain.lattice.spikes.isdisjoint(brain.controllers[first].motors))
        for position in brain._association_relays:
            self.assertTrue(set(brain.controllers[second].motors) <= brain.lattice.nodes[position].links.keys())
        with self.assertRaises(ValueError):
            brain.sleep(compact=True)
        for options in ({"associative": 1}, {"associative": True, "recurrent_context": True}):
            with self.assertRaises(ValueError):
                SpikingBrain((first,), 17, **options)

    def test_inhibition_adapts_locally_and_preserves_polarity(self):
        active, quiet = (0, 0), (0, 1)
        inhibitor = InhibitoryRelay((active, quiet), inhibitory=True)
        for target in inhibitor.neighbours:
            inhibitor.forge_link(target, -0.15)
        for _ in range(100):
            inhibitor.learn({active}, {active}, True, 1.0)
        self.assertLess(inhibitor.links[active].weight, -0.65)
        self.assertGreater(inhibitor.links[quiet].weight, -0.15)
        self.assertTrue(all(-4.0 <= link.weight < 0 for link in inhibitor.links.values()))

    def test_associative_regulation_is_internal_and_does_not_clear_activity(self):
        first, second = (0, 0), (0, 1)
        nodes = {
            first: AssociativeRelay((second,), association_targets=(second,), refractory_ticks=0),
            second: AssociativeRelay((first,), association_targets=(first,), refractory_ticks=0),
        }
        for source, target in ((first, second), (second, first)):
            nodes[source].forge_link(target, 0.0)
        lattice = AssociativeLattice(nodes=nodes)
        for _ in range(64):
            fired = lattice.tick({first, second}, learning=True)
        self.assertEqual(fired, lattice.spikes)
        self.assertTrue(fired)
        self.assertGreater(lattice.intrinsic_updates, 0)
        self.assertGreater(lattice.association_consolidations, 0)
        state = (lattice.learning_ticks, lattice.intrinsic_updates, lattice.association_consolidations)
        for _ in range(8):
            lattice.tick({first, second}, learning=False)
        self.assertEqual(state, (lattice.learning_ticks, lattice.intrinsic_updates,
                                 lattice.association_consolidations))

    def test_associative_scaling_includes_stable_weights_but_not_motor_contacts(self):
        targets = tuple((0, index) for index in range(8))
        motor = (1, 0)
        relay = AssociativeRelay((*targets, motor), association_targets=targets)
        for target in targets:
            relay.forge_link(target, 0.65)
            relay.links[target].stable = 0.65
        relay.forge_link(motor, 0.6)
        relay.learn(set(), set(), False, 0.0)
        self.assertAlmostEqual(sum(relay.links[target].weight for target in targets), 3.0)
        self.assertTrue(all(relay.links[target].stable < 0.65 for target in targets))
        self.assertEqual(relay.links[motor].weight, 0.6)

    def test_continuous_temporal_control_reaches_temporal_probes(self):
        observed = []

        def probe(brain, seed, *, reset_before_query=False):
            observed.append(brain.controllers[GATES].continuous)
            return 0

        with patch("experiments.context_fixed_budget.temporal_probe", side_effect=probe):
            result = run(17, "off", 1, "sequential", continuous_temporal=True)
        self.assertEqual(observed, [True, True, True])
        self.assertTrue(result["continuous_temporal"])

    def test_fixed_budget_probe_supports_new_recurrent_links(self):
        result = run(17, "off", 2, "sequential", recurrent_context=True)
        self.assertTrue(result["recurrent_context"])
        self.assertEqual(result["nodes"], 424)
        self.assertGreater(result["changed_after_a"], 0)

    def test_local_recurrence_control_learns_on_existing_nodes(self):
        result = run_recurrent(17, "off", 8, 0.25)["results"]
        self.assertEqual(result["local"]["nodes"], result["no_recurrence"]["nodes"])
        self.assertEqual(result["no_recurrence"]["relay_links"], 0)
        self.assertGreater(result["local"]["relay_links"], 0)
        self.assertEqual(result["local"]["reset"]["trials"], 32)
        with self.assertRaises(ValueError):
            run_recurrent(17, "off", 8, float("nan"))

    def test_shorter_refractory_control_avoids_the_observed_quiet_queries(self):
        baseline = run_recurrent(17, "off", 512, 0.1)["results"]["local"]
        shorter = run_recurrent(17, "off", 512, 0.1, relay_refractory=0)["results"]["local"]
        self.assertEqual(baseline["after"]["quiet"], 32)
        self.assertEqual(shorter["after"]["quiet"], 0)
        self.assertEqual(shorter["nodes"], baseline["nodes"])
        with self.assertRaises(ValueError):
            run_recurrent(17, "off", 8, 0.25, relay_refractory=-1)

    def test_learned_self_link_sustains_activity_and_can_be_ablated(self):
        brain, _ = build_autapse(17, "off", recurrent=True)
        cue = frozenset({"shade:0"})
        receptor = brain.receptors[GATES, ("shade:0",)]
        relay, = brain.lattice.nodes[receptor].neighbours
        for _ in range(8):
            brain.lattice.reset_activity()
            sense_autapse(brain, cue, learn=True)
        self.assertIn(relay, brain.lattice.nodes[relay].links)
        intact = deepcopy(brain)
        cut = deepcopy(brain)
        del cut.lattice.nodes[relay].links[relay]
        for probe in (intact, cut):
            probe.lattice.reset_activity()
            sense_autapse(probe, cue, learn=False)
            probe.lattice.tick(currents=probe._context_motor_gate(GATES))
        self.assertIn(relay, intact.lattice.spikes)
        self.assertNotIn(relay, cut.lattice.spikes)
        self.assertIn(relay, brain.lattice.nodes[relay].links)

    def test_recurrent_lifecycle_learns_and_locally_revises_without_extra_cells(self):
        menu = ("left", "right")
        brain = SpikingBrain((menu,), 17, recurrent_context=True)
        brain.choose(frozenset({"cue"}), menu, learn=True)
        brain.feedback(1, terminal=True)
        receptor = brain.receptors[menu, ("cue",)]
        relay, = brain.lattice.nodes[receptor].neighbours
        link = brain.lattice.nodes[relay].links[relay]
        nodes = len(brain.lattice.nodes)
        before = link.labile
        brain.lattice.spikes = {relay}
        brain.lattice.eligibility[relay] = 1.0
        brain.lattice.tick(learning=True, currents={relay: -100.0})
        self.assertLess(link.labile, before)
        self.assertEqual(len(brain.lattice.nodes), nodes)

        probe = deepcopy(brain)
        original_nodes = deepcopy(brain.lattice.nodes)
        with patch.object(brain, "_suppress_motors", side_effect=AssertionError("used original brain")):
            probe.choose(frozenset({"cue"}), menu, learn=False)
        self.assertEqual(brain.lattice.nodes, original_nodes)

    def test_recurrent_sensing_suppresses_all_motors_during_observation(self):
        first, second = ("a", "b"), ("x", "y")
        brain = SpikingBrain((first, second), 17, recurrent_context=True)
        motors = set(brain.controllers[first].motors + brain.controllers[second].motors)
        tick = brain.lattice.tick
        spikes = []

        def capture(*args, **kwargs):
            result = tick(*args, **kwargs)
            spikes.append(result)
            return result

        with patch.object(brain.lattice, "tick", side_effect=capture):
            brain.sense(frozenset({"cue"}), first, learn=True)
        self.assertTrue(all(active.isdisjoint(motors) for active in spikes))
        receptor = brain.receptors[first, ("cue",)]
        relay, = brain.lattice.nodes[receptor].neighbours
        self.assertIn(relay, brain.lattice.nodes[relay].links)

    def test_registered_effectors_use_recurrent_sensing(self):
        first, second = ("a", "b"), ("x", "y")
        brain = SpikingBrain((first,), 17, recurrent_context=True)
        brain.register_action_group(second)
        brain.choose(frozenset({"cue"}), second, learn=True)
        receptor = brain.receptors[second, ("cue",)]
        relay, = brain.lattice.nodes[receptor].neighbours
        self.assertIn(relay, brain.lattice.nodes[relay].links)
        self.assertTrue(brain.controllers[second].continuous)

    def test_fixed_sensory_channels_are_shared_and_do_not_grow_for_new_input(self):
        first, second = ("a", "b"), ("x", "y")
        brain = FixedSensoryBrain((first, second), 17, channels=4)
        nodes = len(brain.lattice.nodes)
        cue = frozenset({"new-a", "new-b"})
        self.assertEqual(brain._encode(cue, first, grow=True), brain._encode(cue, second, grow=False))
        brain.choose(cue, first, learn=True)
        brain.feedback(1, terminal=True)
        brain.choose(frozenset({"later", "novel"}), second, learn=True)
        brain.feedback(-1, terminal=True)
        self.assertEqual(len(brain.lattice.nodes), nodes)
        with self.assertRaises(ValueError):
            FixedSensoryBrain((first,), 17, channels=0)

    def test_tick_records_local_tags_and_they_decay_without_a_scan(self):
        lattice, source, target = self.lattice("tags")
        lattice.tick({source})
        lattice.tick()
        self.assertGreater(lattice.tag_factor(source, target), 0.25)
        recent = lattice.tag_factor(source, target)
        for _ in range(4):
            lattice.tick()
        self.assertLess(lattice.tag_factor(source, target), recent)
        lattice.reset_tags()
        self.assertEqual(lattice.tag_factor(source, target), 0.25)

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
        self.assertGreater(lattice.tag_factor(source, target), 0.25)
        familiar = lattice.learning_factor(source, target)
        lattice.reset_context()
        self.assertGreater(lattice.tag_factor(source, target), 0.25)
        self.assertLess(lattice.learning_factor(source, target), familiar)
        lattice.reset_tags()
        self.assertEqual(lattice.tag_factor(source, target), 0.25)
        self.assertEqual(lattice.nodes[source].links[target].context.observations, 1)

    def test_expired_tag_does_not_keep_stale_context_sample(self):
        lattice, source, target = self.lattice("full")
        lattice.tick({source, target})
        lattice.tick()
        lattice.reinforce_context(source, target)
        state = lattice.nodes[source].links[target].context
        state.preference = state.sample = 1.0
        self.assertAlmostEqual(lattice.learning_factor(source, target), 1.0)
        for _ in range(32):
            lattice.tick()
        self.assertAlmostEqual(lattice.learning_factor(source, target),
                               lattice.context_factor(source, target), delta=0.01)
        lattice.reinforce_context(source, target)
        self.assertLess(state.preference, 1.0)

    def test_tag_age_advances_while_context_mode_is_disabled(self):
        lattice, source, target = self.lattice("full")
        lattice.tick({source})
        lattice.tick()
        recent = lattice.tag_factor(source, target)
        lattice.context_mode = "off"
        for _ in range(20):
            lattice.tick()
        lattice.context_mode = "full"
        self.assertLess(lattice.tag_factor(source, target), recent)

    def test_untagged_eligible_contact_can_still_learn(self):
        menu = ("left", "right")
        brain = SpikingBrain((menu,), 17, context_mode="tags")
        brain._encode(frozenset({"cue"}), menu, grow=True)
        receptor = brain.receptors[menu, ("cue",)]
        relay, = brain.lattice.nodes[receptor].neighbours
        motor = brain.controllers[menu].motors[0]
        link = brain.lattice.nodes[relay].links[motor]
        before = link.labile
        brain._reward({(relay, motor): 1.0}, 1, terminal=True)
        self.assertGreater(link.labile, before)

    def test_simultaneous_spikes_tag_existing_links_for_local_learning(self):
        lattice, source, target = self.lattice("tags")
        lattice.nodes[source].links[target].weight = 0.1
        lattice.tick({source, target}, learning=True)
        self.assertGreater(lattice.tag_factor(source, target), 0.25)
        self.assertGreater(lattice.nodes[source].links[target].weight, 0.1)

    def test_sensory_observation_does_not_directly_credit_a_motor(self):
        menu = ("left", "right")
        brain = SpikingBrain((menu,), 17, context_mode="full")
        brain.sense(frozenset({"cue", "saw:left", "result:accepted"}), menu, learn=True)
        self.assertFalse(brain.eligibility)
        self.assertTrue(brain.lattice.spikes.isdisjoint(brain.controllers[menu].motors))

    def test_positive_knowledge_can_be_revised_after_repeated_negative_feedback(self):
        menu = ("left",)
        brain = SpikingBrain((menu,), 17, context_mode="full")
        cue = frozenset({"cue"})
        for _ in range(20):
            brain.choose(cue, menu, learn=True)
            brain.feedback(1, terminal=True)
        brain.sleep()
        receptor = brain.receptors[menu, ("cue",)]
        relay, = brain.lattice.nodes[receptor].neighbours
        link = brain.lattice.nodes[relay].links[brain.controllers[menu].motors[0]]
        established = link.stable
        self.assertGreater(established, 0)
        for _ in range(12):
            brain.choose(cue, menu, learn=True)
            brain.feedback(-1, terminal=True)
        self.assertLess(link.stable, established)

    def test_unfamiliar_feedback_does_not_count_as_familiar_contradiction(self):
        menu = ("left", "right")
        brain = SpikingBrain((menu,), 17, context_mode="plasticity")
        cue = frozenset({"cue"})
        brain.choose(cue, menu, learn=True)
        brain.feedback(1, terminal=True)
        receptor = brain.receptors[menu, ("cue",)]
        relay, = brain.lattice.nodes[receptor].neighbours
        motor = brain.controllers[menu].motors[0]
        link = brain.lattice.nodes[relay].links[motor]
        link.stable, link.labile = 0.4, 0.012
        link.refresh_weight()
        link.context.preference = 1.0
        link.context.observations = 1
        link.context.tag_tick = brain.lattice.context_clock
        link.context.tag_generation = brain.lattice.tag_generation
        link.context.sample_generation = brain.lattice.context_generation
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
        brain.choose(frozenset({"cue"}), menu, learn=True)
        brain.feedback(1, terminal=True)
        receptor = brain.receptors[menu, ("cue",)]
        relay, = brain.lattice.nodes[receptor].neighbours
        motor = brain.controllers[menu].motors[0]
        link = brain.lattice.nodes[relay].links[motor]
        link.stable, link.labile = 0.4, 0.012
        link.refresh_weight()
        link.context.preference = 1.0
        link.context.observations = 1
        link.context.tag_tick = brain.lattice.context_clock
        link.context.tag_generation = brain.lattice.tag_generation
        link.context.sample_generation = brain.lattice.context_generation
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
