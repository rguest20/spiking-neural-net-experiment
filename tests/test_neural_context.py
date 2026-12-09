"""Brain-level context tests. Hand-built lattice and cell tests live in engine/tests/neural_context.rs."""

import unittest
from copy import deepcopy
from random import Random
from unittest.mock import patch

from brain import create_brain
from experiments.context_autapse import build as build_autapse, sense as sense_autapse
from experiments.context_fixed_budget import TEST_DETAILS, choose, frozen, new_brain, observation, run, train, weights
from experiments.context_recurrent import run as run_recurrent
from experiments.fixed_sensory_budget import FixedSensoryBrain
from rule_crossing.simulator import GATES


def node_states(brain):
    return {position: repr(node) for position, node in brain.research.nodes.items()}


class NeuralContextTests(unittest.TestCase):
    def test_associative_observation_learns_recall_without_motor_credit(self):
        menu = ("left", "right")
        first = frozenset(f"a:{index}" for index in range(3))
        second = frozenset(f"b:{index}" for index in range(3))
        brain = create_brain((menu,), 17, associative=True)
        research = brain.research
        research.encode(first | second, menu, grow=True)
        initial = deepcopy(brain)
        motors = research.motors(menu)
        motor_links = {position: {target: repr(node.links[target]) for target in motors}
                       for position, node in research.nodes.items() if node.kind == "associative_relay"}
        self.assertTrue(motor_links)
        for _ in range(16):
            brain.ablate_context()
            brain.sense(first | second, menu, learn=True)
            brain.advance(menu, 3, learn=True)
        brain.sleep()
        self.assertFalse(research.state.eligibility)
        for position, links in motor_links.items():
            node = research.nodes[position]
            self.assertEqual(links, {target: repr(node.links[target]) for target in motors})
        self.assertTrue(any(node.inhibitory for node in research.nodes.values()))
        initial_nodes = initial.research.nodes
        self.assertTrue(any(node.threshold != initial_nodes[position].threshold
                            for position, node in research.nodes.items() if position in initial_nodes))
        cut = deepcopy(brain)
        cut.ablate_associations()

        def recall(probe):
            probe.ablate_context()
            probe.sense(first, menu, learn=False)
            spikes = set(probe.research.spikes)
            for _ in range(6):
                probe.advance(menu, 1, learn=False)
                spikes.update(probe.research.spikes)
            return {feature for feature in second
                    if probe.research.nodes[probe.research.receptor(menu, (feature,))].neighbours[0] in spikes}

        self.assertFalse(recall(initial))
        self.assertEqual(recall(deepcopy(brain)), second)
        self.assertFalse(recall(cut))
        cut.sense(first | second, menu, learn=True)
        cut.advance(menu, 3, learn=True)
        cut.sleep()

    def test_associative_frozen_activity_preserves_learning_state(self):
        menu = ("left", "right")
        brain = create_brain((menu,), 17, associative=True, context_mode="full")
        research = brain.research
        cue = frozenset({"a", "b", "c"})
        brain.sense(cue, menu, learn=True)
        brain.sleep()
        nodes = dict(research.nodes.items())
        counters = research.lattice.wake_activity
        brain.ablate_context()
        brain.choose(cue | {"unseen"}, menu, learn=False)
        brain.advance(menu, 8, learn=False)
        self.assertEqual(set(nodes), set(research.nodes))
        self.assertEqual(counters, research.lattice.wake_activity)
        self.assertFalse(research.state.eligibility)
        for position, before in nodes.items():
            after = research.nodes[position]
            self.assertEqual(before.threshold, after.threshold)
            self.assertEqual({target: link.weight for target, link in before.links.items()},
                             {target: link.weight for target, link in after.links.items()})
            if before.kind == "inhibitory_relay":
                self.assertEqual(before.target_activity, after.target_activity)

    def test_associative_sensing_and_terminal_feedback_do_not_reset_thought_state(self):
        menu = ("left", "right")
        brain = create_brain((menu,), 17, associative=True, context_mode="full")
        research = brain.research

        def activity():
            return {
                position: (node.potential, node.refractory, node.adaptation, node.context_activity,
                           node.context_tick, node.context_generation)
                for position, node in research.nodes.items()
            }

        brain.sense(frozenset({"a", "b"}), menu, learn=True)
        brain.choose(frozenset({"b", "c"}), menu, learn=True)
        spikes = research.spikes
        traces = research.lattice.eligibility
        state = activity()
        generations = (research.lattice.context_generation, research.lattice.tag_generation)
        self.assertTrue(spikes)
        brain.feedback(1.0, terminal=True)
        self.assertEqual(spikes, research.spikes)
        self.assertEqual(traces, research.lattice.eligibility)
        self.assertEqual(state, activity())
        self.assertEqual(generations, (research.lattice.context_generation, research.lattice.tag_generation))
        self.assertFalse(research.state.eligibility)

    def test_associative_effectors_and_episode_boundaries_remain_shared(self):
        first, second = ("left", "right"), ("x", "y")
        brain = create_brain((first,), 17, associative=True)
        research = brain.research
        cue = frozenset({"a", "b", "c"})
        brain.sense(cue, first, learn=True)
        brain.advance(first, 3, learn=True)
        brain.ablate_context()
        self.assertFalse(research.spikes)
        brain.register_action_group(second)
        brain.choose(cue, second, learn=True)
        self.assertTrue(research.spikes.isdisjoint(research.motors(first)))
        self.assertTrue(research.state.association_relays)
        for position in research.state.association_relays:
            self.assertTrue(set(research.motors(second)) <= research.nodes[position].links.keys())
        with self.assertRaises(ValueError):
            brain.sleep(compact=True)
        for options in ({"associative": 1}, {"associative": True, "recurrent_context": True}):
            with self.assertRaises(ValueError):
                create_brain((first,), 17, **options)

    def test_continuous_temporal_control_reaches_temporal_probes(self):
        observed = []

        def probe(brain, seed, *, reset_before_query=False):
            observed.append(brain.research.state.continuous[0])
            return 0

        with patch("experiments.context_fixed_budget.temporal_probe", side_effect=probe):
            result = run(17, "off", 1, "sequential", continuous_temporal=True)
        self.assertEqual(observed, [True, True, True])
        self.assertTrue(result["continuous_temporal"])

    def test_fixed_budget_probe_supports_new_recurrent_links(self):
        result = run(17, "off", 2, "sequential", recurrent_context=True)
        self.assertTrue(result["recurrent_context"])
        self.assertEqual(result["nodes"], 425)  # includes one fixed conflict monitor
        self.assertGreater(result["changed_after_a"], 0)

    def test_local_recurrence_control_learns_on_existing_nodes(self):
        result = run_recurrent(17, "off", 8, 0.25)["results"]
        self.assertEqual(result["local"]["nodes"], result["no_recurrence"]["nodes"])
        self.assertEqual(result["no_recurrence"]["relay_links"], 0)
        self.assertGreater(result["local"]["relay_links"], 0)
        self.assertEqual(result["local"]["reset"]["trials"], 32)
        with self.assertRaises(ValueError):
            run_recurrent(17, "off", 8, float("nan"))
        with self.assertRaises(ValueError):
            run_recurrent(17, "off", 8, 0.25, relay_refractory=-1)

    def test_shorter_refractory_control_avoids_the_observed_quiet_queries(self):
        baseline = run_recurrent(17, "off", 512, 0.1)["results"]["local"]
        shorter = run_recurrent(17, "off", 512, 0.1, relay_refractory=0)["results"]["local"]
        self.assertEqual(baseline["after"]["quiet"], 32)
        self.assertEqual(shorter["after"]["quiet"], 0)
        self.assertEqual(shorter["nodes"], baseline["nodes"])

    def test_learned_self_link_sustains_activity_and_can_be_ablated(self):
        brain, _ = build_autapse(17, "off", recurrent=True)
        research = brain.research
        cue = frozenset({"shade:0"})
        receptor = research.receptor(GATES, ("shade:0",))
        relay, = research.nodes[receptor].neighbours
        for _ in range(8):
            research.reset_activity()
            sense_autapse(brain, cue, learn=True)
        self.assertIn(relay, research.nodes[relay].links)
        intact = deepcopy(brain)
        cut = deepcopy(brain)
        self.assertTrue(cut.research.remove_link(relay, relay))
        for probe in (intact, cut):
            probe.research.reset_activity()
            sense_autapse(probe, cue, learn=False)
            probe.research.tick(currents=probe.research.motor_gate())
        self.assertIn(relay, intact.research.spikes)
        self.assertNotIn(relay, cut.research.spikes)
        self.assertIn(relay, research.nodes[relay].links)

    def test_recurrent_lifecycle_learns_and_locally_revises_without_extra_cells(self):
        menu = ("left", "right")
        brain = create_brain((menu,), 17, recurrent_context=True)
        research = brain.research
        brain.choose(frozenset({"cue"}), menu, learn=True)
        brain.feedback(1, terminal=True)
        receptor = research.receptor(menu, ("cue",))
        relay, = research.nodes[receptor].neighbours
        nodes = len(research.nodes)
        before = research.link(relay, relay).labile
        research.set_lattice(spikes=[relay], traces={relay: 1.0})
        research.tick(learn=True, currents={relay: -100.0})
        self.assertLess(research.link(relay, relay).labile, before)
        self.assertEqual(len(research.nodes), nodes)

        probe = deepcopy(brain)
        original_nodes = node_states(brain)
        original_noise = brain.rng.getstate()
        probe.choose(frozenset({"cue"}), menu, learn=False)
        self.assertEqual(node_states(brain), original_nodes)
        self.assertEqual(brain.rng.getstate(), original_noise)

    def test_recurrent_sensing_suppresses_all_motors_during_observation(self):
        first, second = ("a", "b"), ("x", "y")
        brain = create_brain((first, second), 17, recurrent_context=True)
        research = brain.research
        motors = set(research.motors(first) + research.motors(second))
        brain.sense(frozenset({"cue"}), first, learn=True)
        # Firing traces persist for several ticks, so a motor spike on any sensing tick would leave one.
        traces = research.lattice.eligibility
        self.assertTrue(traces)
        self.assertTrue(motors.isdisjoint(position for position, value in traces.items() if value))
        self.assertTrue(research.spikes.isdisjoint(motors))
        receptor = research.receptor(first, ("cue",))
        relay, = research.nodes[receptor].neighbours
        self.assertIn(relay, research.nodes[relay].links)

    def test_registered_effectors_use_recurrent_sensing(self):
        first, second = ("a", "b"), ("x", "y")
        brain = create_brain((first,), 17, recurrent_context=True)
        research = brain.research
        brain.register_action_group(second)
        brain.choose(frozenset({"cue"}), second, learn=True)
        receptor = research.receptor(second, ("cue",))
        relay, = research.nodes[receptor].neighbours
        self.assertIn(relay, research.nodes[relay].links)
        self.assertTrue(research.state.continuous[1])

    def test_fixed_sensory_channels_are_shared_and_do_not_grow_for_new_input(self):
        first, second = ("a", "b"), ("x", "y")
        brain = FixedSensoryBrain((first, second), 17, channels=4)
        research = brain.research
        nodes = len(research.nodes)
        cue = frozenset({"new-a", "new-b"})
        self.assertEqual(research.encode(cue, first, grow=True), research.encode(cue, second, grow=False))
        brain.choose(cue, first, learn=True)
        brain.feedback(1, terminal=True)
        brain.choose(frozenset({"later", "novel"}), second, learn=True)
        brain.feedback(-1, terminal=True)
        self.assertEqual(len(research.nodes), nodes)
        with self.assertRaises(ValueError):
            FixedSensoryBrain((first,), 17, channels=0)

    def test_untagged_eligible_contact_can_still_learn(self):
        menu = ("left", "right")
        brain = create_brain((menu,), 17, context_mode="tags")
        research = brain.research
        research.encode(frozenset({"cue"}), menu, grow=True)
        receptor = research.receptor(menu, ("cue",))
        relay, = research.nodes[receptor].neighbours
        motor = research.motors(menu)[0]
        before = research.link(relay, motor).labile
        research.reward_credit({(relay, motor): 1.0}, 1, terminal=True)
        self.assertGreater(research.link(relay, motor).labile, before)

    def test_sensory_observation_does_not_directly_credit_a_motor(self):
        menu = ("left", "right")
        brain = create_brain((menu,), 17, context_mode="full")
        brain.sense(frozenset({"cue", "saw:left", "result:accepted"}), menu, learn=True)
        self.assertFalse(brain.research.state.eligibility)
        self.assertTrue(brain.research.spikes.isdisjoint(brain.research.motors(menu)))

    def test_positive_knowledge_can_be_revised_after_repeated_negative_feedback(self):
        menu = ("left",)
        brain = create_brain((menu,), 17, context_mode="full")
        research = brain.research
        cue = frozenset({"cue"})
        for _ in range(20):
            brain.choose(cue, menu, learn=True)
            brain.feedback(1, terminal=True)
        brain.sleep()
        receptor = research.receptor(menu, ("cue",))
        relay, = research.nodes[receptor].neighbours
        motor = research.motors(menu)[0]
        established = research.link(relay, motor).stable
        self.assertGreater(established, 0)
        for _ in range(12):
            brain.choose(cue, menu, learn=True)
            brain.feedback(-1, terminal=True)
        self.assertLess(research.link(relay, motor).stable, established)

    def test_existing_weight_without_preference_can_still_be_revised(self):
        menu = ("left", "right")
        brain = create_brain((menu,), 17, context_mode="plasticity")
        research = brain.research
        research.encode(frozenset({"cue"}), menu, grow=True)
        receptor = research.receptor(menu, ("cue",))
        relay, = research.nodes[receptor].neighbours
        motor = research.motors(menu)[0]
        research.set_link(relay, motor, stable=0.4, labile=0.012, refresh=True)
        for _ in range(4):
            research.reward_credit({(relay, motor): 1.0}, -1, terminal=True)
        self.assertLess(research.link(relay, motor).stable, 0.4)

    def test_fixed_budget_and_frozen_probe_preserve_learned_state(self):
        brain = new_brain(17, "full")
        research = brain.research
        count = len(research.nodes)
        train(brain, Random(19), "shade", (0, 1, 2, 3), 24)
        before = weights(brain)

        def preferences():
            return {
                (source, target): (link.context.preference, link.context.observations)
                for source, node in research.nodes.items()
                for target, link in node.links.items() if link.context is not None and link.context.observations
            }

        learned = preferences()
        self.assertTrue(learned)
        frozen(brain, "shade", TEST_DETAILS, 20)
        choose(brain, observation(0, 1, 8), learn=False)
        self.assertEqual(len(research.nodes), count)
        self.assertEqual(weights(brain), before)
        self.assertEqual(preferences(), learned)


if __name__ == "__main__":
    unittest.main()
