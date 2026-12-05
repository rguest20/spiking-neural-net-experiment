import unittest
from collections import Counter
from itertools import product

from rule_crossing.simulator import Crossing, GATES, LEVELS, PAIR_LEVELS, VARIATIONS
from rule_crossing.table import RuleBrain


class RuleCrossingTest(unittest.TestCase):
    def test_rosters_contain_distinct_matching_travelers(self):
        self.assertEqual(tuple(VARIATIONS), ("hair", "eyes", "feet", "clothes"))
        self.assertTrue(all(len(set(values)) == 5 for values in VARIATIONS.values()))
        for level, rules in LEVELS.items():
            for rule in rules:
                with self.subTest(level=level, rule=rule):
                    world = Crossing(level, rule, 17)
                    gate, parties = world.roster()
                    travelers = [traveler for party in parties for traveler in party]
                    count = (10, 12, 16, 20, 20, 20)[level - 1]
                    self.assertEqual(len(travelers), count)
                    self.assertEqual(len(set(travelers)), count)
                    self.assertTrue(all(len(party) == (2 if level in PAIR_LEVELS else 1) for party in parties))
                    self.assertTrue(all(world.attempt(party, gate) for party in parties))
                    rows = Counter(map(world.case, parties))
                    self.assertEqual(len(rows), {"single": 1, "and": 1, "or": 3,
                                                 "relational-and": 1, "relational-or": 3}.get(rule, 2))
                    self.assertLessEqual(max(rows.values()) - min(rows.values()), 1)
                    for traveler in travelers:
                        self.assertEqual(tuple(trait for trait, _ in traveler), tuple(VARIATIONS))
                        for trait, value in traveler:
                            self.assertIn(value, VARIATIONS[trait])

    def test_roster_size_constraints(self):
        for level in PAIR_LEVELS:
            with self.subTest(level=level):
                world = Crossing(level, LEVELS[level][0], 23)
                gate, parties = world.roster(34)
                self.assertEqual(len(parties), 17)
                self.assertTrue(all(world.attempt(party, gate) for party in parties))
                with self.assertRaises(ValueError):
                    world.roster(11)
        with self.assertRaises(ValueError):
            Crossing(2, "and", 23).roster(26)

    def test_levels_cover_disjoint_and_balanced_truth_table_rows(self):
        matching_rows = {
            "single": {(True,)},
            "and": {(True, True)},
            "or": {(True, False), (False, True), (True, True)},
            "xor": {(True, False), (False, True)},
            "xnor": {(False, False), (True, True)},
            "relational-and": {(False, False)},
            "relational-or": {(False, False), (False, True), (True, False)},
            "relational-xor": {(True, False), (False, True)},
        }
        for level, rules in LEVELS.items():
            for rule in rules:
                with self.subTest(level=level, rule=rule):
                    world = Crossing(level, rule, 17)
                    practice, held_out = world.parties()
                    counts = (128, 64) if level == 1 or level in PAIR_LEVELS else (64, 32)
                    self.assertEqual((len(practice), len(held_out)), counts)
                    practice_parties = {frozenset(party) for party in practice}
                    held_out_parties = {frozenset(party) for party in held_out}
                    self.assertFalse(practice_parties & held_out_parties)
                    bits = 1 if level == 1 else 2
                    cases = tuple(product((False, True), repeat=bits))
                    self.assertEqual(Counter(map(world.case, practice)), dict.fromkeys(cases, counts[0] // len(cases)))
                    self.assertEqual(Counter(map(world.case, held_out)), dict.fromkeys(cases, counts[1] // len(cases)))
                    reference = next(party for party in held_out if world.case(party) in matching_rows[rule])
                    match_uses_sun = world.attempt(reference, GATES[0])
                    for party in held_out:
                        expected_sun = (world.case(party) in matching_rows[rule]) == match_uses_sun
                        self.assertEqual(world.attempt(party, GATES[0]), expected_sun)
                        self.assertEqual(world.attempt(party, GATES[1]), not expected_sun)
                        if level in PAIR_LEVELS:
                            self.assertEqual(world.attempt(party, GATES[0]), world.attempt(party[::-1], GATES[0]))

    def test_pair_levels_use_matching_training_and_probe_splits(self):
        baseline = Crossing(6, "relational-xor", 17).parties(pair_practice=512)
        for level in (4, 5):
            with self.subTest(level=level):
                self.assertEqual(Crossing(level, LEVELS[level][0], 17).parties(pair_practice=512), baseline)

    def test_rule_brain_recalls_both_gates_from_one_gates_feedback(self):
        for level, rules in LEVELS.items():
            for rule in rules:
                with self.subTest(level=level, rule=rule):
                    world = Crossing(level, rule, 17)
                    practice, held_out = world.parties()
                    brain = RuleBrain(GATES, 17)
                    for party in practice:
                        brain.observe(party, GATES[0], world.attempt(party, GATES[0]))
                    brain.sleep()
                    self.assertEqual(len(brain.inputs), 1 if level == 1 else 2)
                    if level in PAIR_LEVELS:
                        self.assertTrue(all(name.startswith("pair differs:") for name in brain.inputs))
                    recalled = set()
                    for party in held_out:
                        decision = brain.choose(party)
                        self.assertTrue(decision.recalled)
                        self.assertTrue(world.attempt(party, decision.gate))
                        recalled.add(decision.gate)
                    self.assertEqual(recalled, set(GATES))
