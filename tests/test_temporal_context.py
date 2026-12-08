from random import Random
from unittest import TestCase
from unittest.mock import patch

from brain import create_brain
from brain.diagnostics import snapshot
from experiments.games.temporal_context import HISTORIES, MENU, QUERY, choose, evaluate, run


class TemporalContextTests(TestCase):
    def test_history_is_presented_to_the_shared_brain_in_order(self):
        brain = create_brain((MENU,), 17, recurrent_context=True)
        cells = set(brain.research.nodes)
        with patch.object(brain, "sense", wraps=brain.sense) as sense, \
             patch.object(brain, "advance", wraps=brain.advance) as advance, \
             patch.object(brain, "choose", wraps=brain.choose) as decide:
            choose(brain, Random(17), history="amber-first", target=MENU[0],
                   learn=True, clutter=0, variable_gap=False)
        self.assertEqual([call.args[0] for call in sense.call_args_list],
                         [frozenset({event}) for event in HISTORIES["amber-first"]])
        self.assertEqual([call.args[1] for call in advance.call_args_list], [2, 2])
        self.assertEqual(decide.call_args.args[0], QUERY)
        self.assertLessEqual(cells, set(brain.research.nodes))

    def test_repeated_known_history_does_not_create_a_context_circuit(self):
        brain = create_brain((MENU,), 17, recurrent_context=True)
        for history in HISTORIES:
            choose(brain, Random(17), history=history, target=MENU[0],
                   learn=True, clutter=0, variable_gap=False)
        nodes = set(brain.research.nodes)
        for _ in range(4):
            choose(brain, Random(17), history="amber-first", target=MENU[0],
                   learn=True, clutter=0, variable_gap=False)
        self.assertEqual(set(brain.research.nodes), nodes)

    def test_frozen_probes_do_not_modify_the_training_brain(self):
        brain = create_brain((MENU,), 17, recurrent_context=True)
        choose(brain, Random(17), history="amber-first", target=MENU[0],
               learn=True, clutter=0, variable_gap=False)
        nodes = snapshot(brain)
        state = brain.rng.getstate()
        evaluate(brain, 101, trials=6, histories=("amber-first",), reset_before_query=True)
        self.assertEqual(snapshot(brain), nodes)
        self.assertEqual(brain.rng.getstate(), state)

    def test_sequence_control_reports_frozen_trials_without_asserting_success(self):
        result = run(17, trials=4, clutter=0, variable_gap=False, misleading=0, extensions=False)
        for name, score in result["scores"].items():
            with self.subTest(control=name):
                self.assertEqual(score["trials"], 48)
                self.assertLessEqual(score["correct"], score["trials"])
