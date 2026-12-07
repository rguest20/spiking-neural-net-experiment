"""Focused controls for experimental organic sleep retirement."""

from copy import deepcopy
from typing import Any
import unittest

from brain.spiking_brain import SpikingBrain
from experiments.organic_sleep_audit import ACTIONS, frozen, run, structure


class OrganicSleepAuditTests(unittest.TestCase):
    def test_growth_shares_channels_and_frozen_unknowns_do_not_allocate(self):
        other = ("wait", "move")
        brain = SpikingBrain((ACTIONS, other), 3)
        initial = len(brain.lattice.nodes)
        brain.sense(frozenset(("a", "b")), ACTIONS, learn=True)
        grown = len(brain.lattice.nodes)
        self.assertGreater(grown, initial)
        brain.sense(frozenset(("a", "b")), other, learn=True)
        self.assertEqual(len(brain.lattice.nodes), grown)
        before = deepcopy(brain._shared_receptors)
        frozen(brain, [(frozenset(("unseen",)), "left")], 7)
        self.assertEqual(brain._shared_receptors, before)
        self.assertEqual(len(brain.lattice.nodes), grown)

    def test_dormant_connected_learning_is_not_declared_removable(self):
        brain = SpikingBrain((ACTIONS,), 5)
        cue = frozenset(("old",))
        for _ in range(30):
            action = brain.choose(cue, ACTIONS, learn=True)
            brain.feedback(1.0 if action == "left" else -1.0, terminal=True)
        self.assertIsNone(brain.sleep())
        report = structure(brain)
        self.assertGreater(report["stable_relays"], 0)
        self.assertEqual(report["membrane_quiescent_relays"], report["relays"])
        self.assertEqual(report["connected_relays"], report["relays"])
        self.assertEqual(report["isolated_noninterface_upper_bound"], 0)
        links = {position: deepcopy(node.links) for position, node in brain.lattice.nodes.items()}
        brain.sleep()
        self.assertEqual(links, {position: node.links for position, node in brain.lattice.nodes.items()})
        brain.sense(frozenset(("new",)), ACTIONS, learn=True)
        self.assertGreater(len(brain.lattice.nodes), report["nodes"])
        self.assertIn(("old",), brain._shared_receptors)

    def test_sleep_clears_sparse_pending_without_erasing_context(self):
        brain = SpikingBrain((ACTIONS,), 2, recurrent_context=True, context_mode="transmission")
        brain.sense(frozenset(("context",)), ACTIONS, learn=True)
        brain.sleep()
        report = structure(brain)
        self.assertEqual(brain.lattice.pending, set())
        self.assertEqual(report["membrane_quiescent_relays"], report["relays"])
        self.assertGreater(report["context_active_relays"], 0)
        self.assertEqual(report["isolated_noninterface_upper_bound"], 0)

    def test_matched_audit_measures_retirement_and_regrowth(self):
        report = run(1, lessons=40, novelty=3, probes=12)
        self.assertGreater(report["after_learning"]["nodes"], report["initial"]["nodes"])
        self.assertGreater(report["after_novelty"]["nodes"], report["after_learning"]["nodes"])
        self.assertEqual(report["after_novelty"]["nodes"], report["after_control_sleep"]["nodes"])
        self.assertGreater(report["compacted_nodes"], 0)
        self.assertEqual(report["after_sleep"]["nodes"] + report["compacted_nodes"],
                         report["after_control_sleep"]["nodes"])
        self.assertGreater(report["after_reexposure"]["nodes"], report["after_sleep"]["nodes"])
        self.assertTrue(report["compaction_implemented"])


class SleepRetirementTests(unittest.TestCase):
    def make_brain(self, *, copies=1):
        brain = SpikingBrain((ACTIONS, ("wait", "move")), 3, relay_copies=copies)
        for feature in ("a", "b", "c"):
            brain.sense(frozenset((feature,)), ACTIONS, learn=True)
        return brain

    def weaken(self, brain, feature):
        receptor = brain._shared_receptors[feature,]
        positions = set(brain._receptor_copies[receptor])
        for copy in tuple(positions):
            relay = (-1, copy[1])
            positions.add(relay)
            for link in brain.lattice.nodes[relay].links.values():
                link.labile = link.stable = 0.02
                link.refresh_weight()
        return positions

    def test_default_preserves_weak_old_channels_and_recency_is_local(self):
        brain = self.make_brain()
        positions = self.weaken(brain, "a")
        brain.advance(ACTIONS, 20, learn=False)
        brain.sleep()
        self.assertTrue(positions <= brain.lattice.nodes.keys())
        brain.sense(frozenset(("a",)), ACTIONS, learn=False)
        self.assertEqual(brain.sleep(compact=True, min_idle_ticks=3)["retired_nodes"], 0)
        brain.advance(ACTIONS, 3, learn=False)
        self.assertEqual(brain.sleep(compact=True, min_idle_ticks=3)["retired_nodes"], len(positions))

    def test_bounded_retirement_cleans_aliases_and_regrows_without_collisions(self):
        brain = self.make_brain(copies=2)
        removed = self.weaken(brain, "a")
        self.weaken(brain, "b")
        preserved = set(brain.lattice.nodes) - removed
        brain.advance(ACTIONS, 20, learn=False)
        motor = brain.controllers[ACTIONS].motors[0]
        source = next(position for position in removed if position[0] == -1)
        brain.eligibility[source, motor] = 1.0
        brain.dirty.add((source, motor))
        for controller in brain.controllers.values():
            controller.eligibility[source, controller.motors[0]] = 1.0
        survivor = (-1, brain._shared_receptors["c",][1])
        brain.controllers[ACTIONS].eligibility[survivor, motor] = 0.5
        brain.lattice.global_learners.add(source)
        brain.lattice.global_learners.add(survivor)
        clock = brain.lattice.context_clock
        bias = brain.motor_bias.copy()
        result = brain.sleep(compact=True, min_idle_ticks=10, max_channels=1)
        self.assertEqual(result["retired_channels"], 1)
        self.assertEqual(set(brain.lattice.nodes), preserved)
        self.assertNotIn(("a",), brain._shared_receptors)
        self.assertIn(("b",), brain._shared_receptors)
        self.assertIn((), brain._shared_receptors)
        for menu in brain.controllers:
            self.assertNotIn((menu, ("a",)), brain.receptors)
        self.assertFalse(brain.eligibility or brain.dirty)
        self.assertNotIn(source, brain.lattice.global_learners)
        self.assertIn(survivor, brain.lattice.global_learners)
        self.assertEqual(brain.lattice.context_clock, clock)
        self.assertEqual(brain.motor_bias, bias)
        self.assertFalse(removed & (brain.lattice.spikes | brain.lattice.pending
                                    | brain.lattice.eligibility.keys() | brain.lattice.last_drive.keys()))
        self.assertFalse(removed & set(brain._receptor_copies))
        for controller in brain.controllers.values():
            self.assertFalse(any(removed.intersection(edge) for edge in controller.eligibility))
        self.assertEqual(brain.controllers[ACTIONS].eligibility[survivor, motor], 0.5)
        brain.choose(frozenset(("a",)), ACTIONS, learn=False)
        self.assertEqual(set(brain.lattice.nodes), preserved)
        brain.choose(frozenset(("a",)), ACTIONS, learn=True)
        self.assertTrue(preserved <= brain.lattice.nodes.keys())
        self.assertFalse(removed & brain.lattice.nodes.keys())
        self.assertIn(("a",), brain._shared_receptors)
        brain.feedback(1.0, terminal=True)
        brain.register_action_group(("rest", "run", "hide"))
        brain.choose(frozenset(("a", "new")), ("rest", "run", "hide"), learn=True)
        brain.feedback(-1.0, terminal=True)
        brain.sleep()

    def test_strong_copy_or_external_connection_prevents_retirement(self):
        brain = self.make_brain(copies=2)
        removed = self.weaken(brain, "a")
        copy = brain._receptor_copies[brain._shared_receptors["a",]][-1]
        link = next(iter(brain.lattice.nodes[-1, copy[1]].links.values()))
        link.stable = 0.5
        link.refresh_weight()
        brain.advance(ACTIONS, 20, learn=False)
        self.assertEqual(brain.sleep(compact=True, min_idle_ticks=10)["retired_nodes"], 0)
        self.weaken(brain, "a")
        motor = brain.controllers[ACTIONS].motors[0]
        brain.lattice.nodes[motor].neighbours += (copy,)
        brain.lattice.nodes[motor].forge_link(copy, 0.1)
        self.assertEqual(brain.sleep(compact=True, min_idle_ticks=10)["retired_nodes"], 0)
        self.assertTrue(removed <= brain.lattice.nodes.keys())

    def test_activity_clock_follows_deepcopy_and_recurrent_spikes(self):
        brain = SpikingBrain((ACTIONS,), 2, recurrent_context=True)
        brain.sense(frozenset(("a",)), ACTIONS, learn=True)
        clone = deepcopy(brain)
        relay = clone.lattice.nodes[-1, clone._shared_receptors["a",][1]]
        self.assertIs(relay.activity_lattice, clone.lattice)
        relay.potentiate(relay.self_recurrence, 0.65)
        clone.advance(ACTIONS, 10, learn=False)
        self.assertGreater(relay.last_spike_tick, brain.lattice.context_clock)
        self.assertEqual(clone.sleep(compact=True, min_idle_ticks=3)["retired_nodes"], 0)

    def test_invalid_policy_does_not_sleep_or_change_the_lattice(self):
        brain = self.make_brain()
        nodes = set(brain.lattice.nodes)
        invalid: tuple[dict[str, Any], ...] = (
            {"compact": 1}, {"min_idle_ticks": 0}, {"max_channels": True},
            {"max_weight": float("nan")}, {"max_weight": -0.1},
            {"max_weight": None}, {"max_weight": "0.04"}, {"max_weight": []},
            {"max_weight": 0.04j}, {"max_weight": float("inf")}, {"max_weight": 10**400},
        )
        for options in invalid:
            with self.subTest(options=options), self.assertRaises(ValueError):
                brain.sleep(**options)
        self.assertEqual(brain.sleeps, 0)
        self.assertEqual(set(brain.lattice.nodes), nodes)

    def test_custom_encoder_is_not_retired_without_a_regrowth_contract(self):
        class CustomEncoder(SpikingBrain):
            def _encode(self, features, menu, *, grow):
                return super()._encode(features, menu, grow=grow)

        brain = CustomEncoder((ACTIONS,), 1)
        with self.assertRaisesRegex(ValueError, "regrowing"):
            brain.sleep(compact=True)
        self.assertEqual(brain.sleeps, 0)
        brain.sleep()

    def test_fixed_pool_subclass_keeps_normal_sleep_but_rejects_retirement(self):
        from experiments.fixed_sensory_budget import FixedSensoryBrain

        brain = FixedSensoryBrain((ACTIONS,), 1, channels=3)
        self.assertIsNone(brain.sleep())
        with self.assertRaisesRegex(ValueError, "regrowing"):
            brain.sleep(compact=True)
        brain.choose(frozenset(("arbitrary",)), ACTIONS, learn=True)


if __name__ == "__main__":
    unittest.main()
