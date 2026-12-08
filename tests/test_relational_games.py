import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

from brain import RustSpikingBrain, create_brain
from experiments.relational_games import (
    SYMBOLS, delayed_pools, paired_pools, paired_score, relation, shared_delayed_action,
)
from rule_crossing.simulator import Crossing, GATES


class RelationalGamesTest(unittest.TestCase):
    def test_paired_games_balance_outcomes_and_hold_out_unordered_parties(self):
        for game in ("matching", "two-trait", "reversal"):
            world = Crossing(6, "relational-xor", 17)
            practice, held_out = paired_pools(world, game)
            for pool in (practice, held_out):
                self.assertEqual(sum(relation(world, party, game) for party in pool), len(pool) // 2)
            self.assertFalse({frozenset(party) for party in practice} & {frozenset(party) for party in held_out})
            for party in held_out:
                row = world.case(party)
                expected = not any(row) if game == "two-trait" else not row[0]
                self.assertEqual(relation(world, party, game), expected)
                self.assertEqual(relation(world, party[::-1], game), expected)

    def test_reversal_changes_outcomes_without_changing_the_frozen_brain(self):
        world = Crossing(6, "relational-xor", 17)
        _, held_out = paired_pools(world, "reversal")
        brain = create_brain((GATES,), 17)
        original = paired_score(brain, world, held_out, "reversal")
        reversed_rule = paired_score(brain, world, held_out, "reversal", reverse_rule=True)
        self.assertEqual(original + reversed_rule, len(held_out))

    def test_delayed_pairs_hold_out_both_orders_and_cover_every_symbol(self):
        practice, held_out = delayed_pools(17)
        self.assertFalse({frozenset(pair) for pair in practice} & {frozenset(pair) for pair in held_out})
        self.assertEqual({value for pair in practice for value in pair}, set(SYMBOLS))
        self.assertEqual(len(held_out), 8)
        self.assertEqual(sum(first == second for first, second in held_out), len(held_out) // 2)

    def test_shared_delayed_observations_are_raw_and_keep_one_lattice(self):
        brain = create_brain((GATES,), 17, recurrent_context=True)
        cells = set(brain.research.nodes)
        with patch.object(brain, "sense", wraps=brain.sense) as sense, \
             patch.object(brain, "advance", wraps=brain.advance) as advance, \
             patch.object(brain, "choose", wraps=brain.choose) as decide:
            shared_delayed_action(brain, ("a", "b"), 2, learning=True)
        self.assertLessEqual(cells, set(brain.research.nodes))
        self.assertEqual(sense.call_args.args[0], frozenset({"symbol:a"}))
        self.assertEqual(advance.call_args.args[1], 2)
        self.assertEqual(decide.call_args.args[0], frozenset({"symbol:b"}))

    def test_no_action_is_not_scored_as_a_correct_different_response(self):
        brain = create_brain((GATES,), 17)
        world = Crossing(6, "relational-xor", 17)
        _, held_out = paired_pools(world, "matching")
        with patch.object(RustSpikingBrain, "choose", return_value=None):
            self.assertEqual(paired_score(brain, world, held_out, "matching"), 0)

    def test_seeded_frozen_paired_probe_is_independent_of_training_rng(self):
        brain = create_brain((GATES,), 17)
        world = Crossing(6, "relational-xor", 17)
        _, held_out = paired_pools(world, "matching")
        before = paired_score(brain, world, held_out, "matching", probe_seed=51)
        brain.rng.seed(999)
        state = brain.rng.getstate()
        self.assertEqual(before, paired_score(brain, world, held_out, "matching", probe_seed=51))
        self.assertEqual(brain.rng.getstate(), state)

    def test_cli_reuses_brain_for_paired_and_delayed_games(self):
        from experiments.relational_games import main, run_delayed, run_paired

        with patch("sys.argv", ["relational_games", "--game", "matching", "delayed", "--seeds", "17",
                                "--episodes", "2"]), \
             patch("experiments.relational_games.run_paired", wraps=run_paired) as paired, \
             patch("experiments.relational_games.run_delayed", wraps=run_delayed) as delayed, \
             redirect_stdout(StringIO()):
            main()
        self.assertIs(paired.call_args.kwargs["brain"], delayed.call_args.kwargs["brain"])
