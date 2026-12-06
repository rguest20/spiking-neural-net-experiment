from random import Random
from unittest import TestCase

from brain.cooperative import CooperativeBrain, CreditRelay
from brain.temporal_context import TemporalReservoir
from experiments.games.temporal_context import (
    HISTORIES, MENU, QUERY, evaluate, present_event, run,
)


class TemporalContextTests(TestCase):
    def make_brain(self, **plasticity):
        brain = CooperativeBrain((MENU,), 17, plasticity="aversive", exploration="leaky-homeostatic")
        reservoir = TemporalReservoir.attach(brain, MENU, 17 ^ 0x314159, **plasticity)
        return brain, reservoir

    def run_history(self, brain, reservoir, history, *, learn):
        reservoir.reset_activity(brain)
        for feature in HISTORIES[history]:
            present_event(brain, reservoir, feature, Random(17), 0, 2, 0, learn=learn)
        reservoir.present(brain, MENU, QUERY, gap=0, learn=learn)
        brain.motor_step(MENU, learn=False)
        return tuple(brain.lattice.last_drive.get(motor, 0.0) for motor in brain.controllers[MENU].motors)

    def test_ordered_events_create_distinct_activity_on_the_same_lattice(self):
        brain, reservoir = self.make_brain()
        first = self.run_history(brain, reservoir, "amber-first", learn=True)
        second = self.run_history(brain, reservoir, "cedar-first", learn=True)
        self.assertNotEqual(first, second)
        self.assertTrue(set(reservoir.cells).issubset(brain.lattice.nodes))
        self.assertTrue(all(isinstance(brain.lattice.nodes[position], CreditRelay) for position in reservoir.cells))
        self.assertFalse(hasattr(reservoir, "history"))

    def test_repeated_temporal_coactivity_learns_and_sleep_consolidates_shared_edges(self):
        brain, reservoir = self.make_brain()
        for _ in range(20):
            self.run_history(brain, reservoir, "amber-first", learn=True)
        recurrent_edges = [(source, target) for source, target in brain.dirty
                           if source in reservoir.cells and target in reservoir.cells]
        self.assertTrue(recurrent_edges)
        source, target = recurrent_edges[0]
        link = brain.lattice.nodes[source].links[target]
        before = link.stable
        brain.sleep()
        self.assertGreater(link.stable, before)

    def test_pre_only_activity_depresses_labile_and_repeated_contradiction_weakens_stable(self):
        brain, reservoir = self.make_brain()
        source = reservoir.cells[0]
        node = brain.lattice.nodes[source]
        target = next(target for target in reservoir.cells if target in node.links)
        link = node.links[target]
        link.labile = 0.4
        link.stable = 0.3
        link.refresh_weight()
        motor_gate = {motor: -100.0 for motor in brain.controllers[MENU].motors}

        for _ in range(3):
            brain.lattice.reset_activity()
            brain.lattice.spikes = {source}
            fired = reservoir._tick(brain, None, motor_gate, learn=True)
            self.assertNotIn(target, fired)

        self.assertLess(link.labile, 0.4)
        self.assertLess(link.stable, 0.3)
        self.assertEqual(link.contradictions, 3)

        brain.lattice.reset_activity()
        brain.lattice.spikes = {source}
        labile = link.labile
        reservoir._tick(brain, {target}, motor_gate, learn=True)
        self.assertGreater(link.labile, labile)
        self.assertEqual(link.contradictions, 2)

    def test_outgoing_normalization_keeps_a_local_weight_budget_and_competition(self):
        brain, reservoir = self.make_brain(normalize_outgoing=True, depression_rate=0, stable_decay_rate=0)
        source = reservoir.cells[0]
        node = brain.lattice.nodes[source]
        targets = [target for target in reservoir.cells if target in node.links]
        target = targets[0]
        before = {item: node.links[item].labile for item in targets}
        brain.lattice.spikes = {source}
        motor_gate = {motor: -100.0 for motor in brain.controllers[MENU].motors}

        reservoir._tick(brain, {target}, motor_gate, learn=True)

        budget = reservoir.recurrent_fanout * reservoir.recurrent_weight
        self.assertLessEqual(sum(node.links[item].labile for item in targets), budget + 1e-9)
        self.assertGreater(node.links[target].labile, before[target])
        self.assertTrue(any(node.links[item].labile < before[item] for item in targets if item != target))

    def test_outgoing_normalization_also_budgets_consolidated_weight(self):
        brain, reservoir = self.make_brain(normalize_outgoing=True, depression_rate=1e-6, stable_decay_rate=0)
        source = reservoir.cells[0]
        node = brain.lattice.nodes[source]
        targets = [target for target in reservoir.cells if target in node.links]
        for target in targets:
            node.links[target].labile = 0.1
            node.links[target].stable = 0.5
            node.links[target].refresh_weight()
        brain.lattice.spikes = {source}
        motor_gate = {motor: -100.0 for motor in brain.controllers[MENU].motors}

        reservoir._tick(brain, set(), motor_gate, learn=True)

        effective_total = sum(max(node.links[target].labile, node.links[target].stable)
                              for target in targets)
        budget = reservoir.recurrent_fanout * reservoir.recurrent_weight
        self.assertLessEqual(effective_total, budget + 1e-9)
        self.assertTrue(all(node.links[target].stable < 0.5 for target in targets))

    def test_frozen_recall_does_not_modify_the_trained_lattice(self):
        brain, reservoir = self.make_brain()
        for _ in range(32):
            self.run_history(brain, reservoir, "amber-first", learn=True)
        weights = {(source, target): link.weight for source, node in brain.lattice.nodes.items()
                   for target, link in node.links.items()}
        dirty = brain.dirty.copy()
        rng_state = brain.rng.getstate()
        evaluate(brain, reservoir, 101, trials=6, histories=("amber-first",))
        self.assertEqual(weights, {(source, target): link.weight for source, node in brain.lattice.nodes.items()
                                   for target, link in node.links.items()})
        self.assertEqual(brain.dirty, dirty)
        self.assertEqual(brain.rng.getstate(), rng_state)

    def test_sequence_context_controls_and_revision_progression(self):
        result = run(17, trials=1000, clutter=0, variable_gap=False, misleading=0,
                     plasticity="potentiation-only")
        scores = result["scores"]
        self.assertEqual(result["first_context_before_second"]["correct"], 24)
        self.assertEqual(scores["normal_return"]["correct"], 48)
        self.assertLessEqual(scores["reset_recurrent_state"]["correct"], 24)
        self.assertLessEqual(scores["recurrent_path_cut"]["correct"], 24)
        self.assertEqual(scores["reversed_order_under_reversed_rule"]["correct"], 48)
        self.assertEqual(scores["indistinguishable_context"]["correct"], 16)
        self.assertEqual(result["within_sequence_rule_revision"]["correct"], 48)
        revisited = result["revisit_after_reward_improvement"]
        self.assertEqual(revisited["before_improvement"]["correct"], 0)
        self.assertEqual(revisited["after_improvement"]["correct"], 24)
        self.assertEqual(revisited["preferred_context_after_return"]["correct"], 24)
