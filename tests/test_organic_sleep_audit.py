"""Focused controls for experimental organic sleep retirement."""

from copy import deepcopy
from typing import Any
import unittest

from brain import RustSpikingBrain, create_brain
from experiments.organic_sleep_audit import ACTIONS, frozen, run, structure


def channels(brain):
    """Shared sensory channels: key -> sensor position."""
    return dict(brain.research.channels())


def link_state(brain):
    return {position: {target: (link.kind, link.plastic, link.weight, link.labile, link.stable, link.fast,
                                link.contradictions)
                       for target, link in node.links.items()}
            for position, node in brain.research.nodes.items()}


class OrganicSleepAuditTests(unittest.TestCase):
    def test_growth_shares_channels_and_frozen_unknowns_do_not_allocate(self):
        other = ("wait", "move")
        brain = create_brain((ACTIONS, other), 3)
        initial = len(brain.research.nodes)
        brain.sense(frozenset(("a", "b")), ACTIONS, learn=True)
        grown = len(brain.research.nodes)
        self.assertGreater(grown, initial)
        brain.sense(frozenset(("a", "b")), other, learn=True)
        self.assertEqual(len(brain.research.nodes), grown)
        before = brain.research.channels()
        frozen(brain, [(frozenset(("unseen",)), "left")], 7)
        self.assertEqual(brain.research.channels(), before)
        self.assertEqual(len(brain.research.nodes), grown)

    def test_dormant_connected_learning_is_not_declared_removable(self):
        brain = create_brain((ACTIONS,), 5)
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
        links = link_state(brain)
        brain.sleep()
        self.assertEqual(links, link_state(brain))
        brain.sense(frozenset(("new",)), ACTIONS, learn=True)
        self.assertGreater(len(brain.research.nodes), report["nodes"])
        self.assertIn(("old",), channels(brain))

    def test_sleep_clears_sparse_pending_without_erasing_context(self):
        brain = create_brain((ACTIONS,), 2, recurrent_context=True, context_mode="transmission")
        brain.sense(frozenset(("context",)), ACTIONS, learn=True)
        brain.sleep()
        report = structure(brain)
        self.assertEqual(set(brain.research.lattice.pending), set())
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
        brain = create_brain((ACTIONS, ("wait", "move")), 3, relay_copies=copies)
        for feature in ("a", "b", "c"):
            brain.sense(frozenset((feature,)), ACTIONS, learn=True)
        return brain

    def weaken(self, brain, feature):
        receptor = channels(brain)[feature,]
        positions = set(brain.research.state.receptor_copies[receptor])
        for copy in tuple(positions):
            relay = (-1, copy[1])
            positions.add(relay)
            for target in brain.research.nodes[relay].links:
                brain.research.set_link(relay, target, labile=0.02, stable=0.02, refresh=True)
        return positions

    def test_default_preserves_weak_old_channels_and_recency_is_local(self):
        brain = self.make_brain()
        positions = self.weaken(brain, "a")
        brain.advance(ACTIONS, 20, learn=False)
        brain.sleep()
        self.assertTrue(positions <= brain.research.nodes.keys())
        brain.sense(frozenset(("a",)), ACTIONS, learn=False)
        self.assertEqual(brain.sleep(compact=True, min_idle_ticks=3)["retired_nodes"], 0)
        brain.advance(ACTIONS, 3, learn=False)
        self.assertEqual(brain.sleep(compact=True, min_idle_ticks=3)["retired_nodes"], len(positions))

    def test_bounded_retirement_cleans_aliases_and_regrows_without_collisions(self):
        brain = self.make_brain(copies=2)
        removed = self.weaken(brain, "a")
        self.weaken(brain, "b")
        research = brain.research
        preserved = set(research.nodes) - removed
        brain.advance(ACTIONS, 20, learn=False)
        motor = research.motors(ACTIONS)[0]
        source = next(position for position in removed if position[0] == -1)
        # Explicit intervention: plant pending credit on a contact that is about to be retired.
        research.set_eligibility({(source, motor): 1.0})
        research.mark_dirty(source, motor)
        clock = research.clock
        bias = research.state.motor_bias
        result = brain.sleep(compact=True, min_idle_ticks=10, max_channels=1)
        self.assertEqual(result["retired_channels"], 1)
        self.assertEqual(set(research.nodes), preserved)
        self.assertNotIn(("a",), channels(brain))
        self.assertIn(("b",), channels(brain))
        self.assertIn((), channels(brain))
        for menu in brain.menus:
            self.assertIsNone(research.receptor(menu, ("a",)))
        state = research.state
        self.assertFalse(state.eligibility or state.dirty)
        self.assertEqual(research.clock, clock)
        self.assertEqual(state.motor_bias, bias)
        lattice = research.lattice
        self.assertFalse(removed & (research.spikes | set(lattice.pending)
                                    | lattice.eligibility.keys() | lattice.last_drive.keys()))
        self.assertFalse(removed & set(state.receptor_copies))
        brain.choose(frozenset(("a",)), ACTIONS, learn=False)
        self.assertEqual(set(research.nodes), preserved)
        brain.choose(frozenset(("a",)), ACTIONS, learn=True)
        self.assertTrue(preserved <= research.nodes.keys())
        self.assertFalse(removed & research.nodes.keys())
        self.assertIn(("a",), channels(brain))
        brain.feedback(1.0, terminal=True)
        brain.register_action_group(("rest", "run", "hide"))
        brain.choose(frozenset(("a", "new")), ("rest", "run", "hide"), learn=True)
        brain.feedback(-1.0, terminal=True)
        brain.sleep()

    def test_strong_copy_or_external_connection_prevents_retirement(self):
        brain = self.make_brain(copies=2)
        removed = self.weaken(brain, "a")
        research = brain.research
        copy = research.state.receptor_copies[channels(brain)["a",]][-1]
        relay = (-1, copy[1])
        target = next(iter(research.nodes[relay].links))
        research.set_link(relay, target, stable=0.5, refresh=True)
        brain.advance(ACTIONS, 20, learn=False)
        self.assertEqual(brain.sleep(compact=True, min_idle_ticks=10)["retired_nodes"], 0)
        self.weaken(brain, "a")
        motor = research.motors(ACTIONS)[0]
        research.add_link(motor, copy, 0.1)
        self.assertEqual(brain.sleep(compact=True, min_idle_ticks=10)["retired_nodes"], 0)
        self.assertTrue(removed <= research.nodes.keys())

    def test_activity_clock_follows_deepcopy_and_recurrent_spikes(self):
        brain = create_brain((ACTIONS,), 2, recurrent_context=True)
        brain.sense(frozenset(("a",)), ACTIONS, learn=True)
        clone = deepcopy(brain)
        position = (-1, channels(clone)["a",][1])
        recurrence = clone.research.nodes[position].self_recurrence
        if clone.research.link(position, recurrence) is None:
            clone.research.add_link(position, recurrence, 0.0)
        link = clone.research.link(position, recurrence)
        if link.plastic:
            clone.research.set_link(position, recurrence, weight=min(0.65, link.weight + 0.65))
        clone.advance(ACTIONS, 10, learn=False)
        self.assertGreater(clone.research.nodes[position].last_spike_tick, brain.research.clock)
        self.assertEqual(clone.sleep(compact=True, min_idle_ticks=3)["retired_nodes"], 0)

    def test_invalid_policy_does_not_sleep_or_change_the_lattice(self):
        brain = self.make_brain()
        nodes = set(brain.research.nodes)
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
        self.assertEqual(set(brain.research.nodes), nodes)

    def test_custom_encoder_is_not_retired_without_a_regrowth_contract(self):
        class CustomEncoder(RustSpikingBrain):
            def _channel_keys(self, features):
                return super()._channel_keys(features)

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
