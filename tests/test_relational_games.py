import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

from brain import SpikingBrain
from brain.spiking_choice import SpikingChoice
from brain.temporal_context import TemporalReservoir
from experiments.relational_games import (
    SYMBOLS, delayed_action, delayed_controller, delayed_pools, delayed_score, paired_pools, paired_score, relation,
    shared_delayed_action,
)
from experiments.recurrent_memory import ablated_score, activity_probe, make_circuit
from rule_crossing.neural import vocabulary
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
        brain = SpikingChoice(vocabulary(2, comparisons=False), 17, hidden=0)
        original = paired_score(brain, world, held_out, "reversal")
        reversed_rule = paired_score(brain, world, held_out, "reversal", reverse_rule=True)
        self.assertEqual(original + reversed_rule, len(held_out))

    def test_delayed_pairs_hold_out_both_orders_and_cover_every_symbol(self):
        practice, held_out = delayed_pools(17)
        self.assertFalse({frozenset(pair) for pair in practice} & {frozenset(pair) for pair in held_out})
        self.assertEqual({value for pair in practice for value in pair}, set(SYMBOLS))
        self.assertEqual(len(held_out), 8)
        self.assertEqual(sum(first == second for first, second in held_out), len(held_out) // 2)

    def test_delayed_values_use_same_sensory_cells_and_probes_freeze_learning(self):
        controller, inputs = delayed_controller(17, 8)
        weights = {(source, target): link.weight for source, node in controller.lattice.nodes.items()
                   for target, link in node.links.items()}
        rng_state = controller.rng.getstate()
        with patch.object(controller.lattice, "tick", wraps=controller.lattice.tick) as tick:
            delayed_action(controller, inputs, ("a", "b"), 2, learning=False)
            self.assertEqual(tick.call_args_list[0].args[0], {inputs["a"]})
            self.assertEqual(tick.call_args_list[1].args, ())
            self.assertEqual(tick.call_args_list[2].args, ())
            self.assertEqual(tick.call_args_list[3].args[0], {inputs["b"]})
        controller.rng.setstate(rng_state)
        delayed_score(controller, inputs, [("a", "a"), ("a", "b")], 2, 31)
        self.assertEqual(controller.rng.getstate(), rng_state)
        self.assertEqual(weights, {(source, target): link.weight for source, node in controller.lattice.nodes.items()
                                   for target, link in node.links.items()})

    def test_recurrence_adds_fixed_links_without_changing_other_weights(self):
        baseline, inputs, _ = make_circuit(1017, 32, recurrent=False)
        recurrent, recurrent_inputs, edges = make_circuit(1017, 32, recurrent=True)
        self.assertEqual(inputs, recurrent_inputs)
        self.assertEqual(baseline.rng.getstate(), recurrent.rng.getstate())
        self.assertTrue(edges)
        for source, node in baseline.lattice.nodes.items():
            for target, link in node.links.items():
                self.assertEqual(link.weight, recurrent.lattice.nodes[source].links[target].weight)
        for source, target in edges:
            self.assertFalse(recurrent.lattice.nodes[source].links[target].plastic)
        self.assertEqual(activity_probe(baseline, inputs, 2)[0], 0)
        active, patterns = activity_probe(recurrent, recurrent_inputs, 2)
        self.assertGreater(active, 0)
        self.assertGreater(patterns, 1)

    def test_recurrence_ablation_restores_weights_after_failure(self):
        controller, inputs, edges = make_circuit(1017, 8, recurrent=True)
        self.assertTrue(edges)
        weights = {(source, target): controller.lattice.nodes[source].links[target].weight
                   for source, target in edges}
        with patch("experiments.recurrent_memory.delayed_score", side_effect=RuntimeError("probe failed")):
            with self.assertRaisesRegex(RuntimeError, "probe failed"):
                ablated_score(controller, inputs, edges, [("a", "a")], 2, 17)
        self.assertEqual(weights, {(source, target): controller.lattice.nodes[source].links[target].weight
                                   for source, target in edges})

    def test_recurrent_condition_rejects_a_circuit_without_recurrent_links(self):
        with self.assertRaisesRegex(ValueError, "no recurrent links"):
            make_circuit(17, 1, recurrent=True)

    def test_shared_delayed_observations_are_raw_and_keep_one_lattice(self):
        brain = SpikingBrain((GATES,), 17)
        reservoir = TemporalReservoir.attach(brain, GATES, 18)
        lattice = brain.lattice
        with patch.object(TemporalReservoir, "present", autospec=True,
                          side_effect=TemporalReservoir.present) as present:
            shared_delayed_action(brain, reservoir, ("a", "b"), 2, learning=True)
        self.assertIs(brain.lattice, lattice)
        self.assertEqual(present.call_args_list[0].args[3], frozenset({"symbol:a"}))
        self.assertEqual(present.call_args_list[0].kwargs["gap"], 2)
        self.assertEqual(present.call_args_list[1].args[3], frozenset({"symbol:b"}))

    def test_no_action_is_not_scored_as_a_correct_different_response(self):
        brain = SpikingBrain((GATES,), 17)
        world = Crossing(6, "relational-xor", 17)
        _, held_out = paired_pools(world, "matching")
        with patch.object(SpikingBrain, "choose", return_value=None):
            self.assertEqual(paired_score(brain, world, held_out, "matching"), 0)

    def test_seeded_frozen_paired_probe_is_independent_of_training_rng(self):
        brain = SpikingBrain((GATES,), 17)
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
