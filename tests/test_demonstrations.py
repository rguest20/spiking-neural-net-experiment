import unittest
from copy import deepcopy
from unittest.mock import patch

from experiments.games.demonstrations import (
    COURTYARD, DUNGEON_DEMOS, GATE_ACTIONS, GET_KEY, HALLWAY, OPEN_VAULT, PROBES,
    dungeon_observer, dungeon_probe, play_three_gates_shared,
)
from experiments.fixed_sensory_budget import FixedSensoryBrain
from experiments.observation_transfer import run as observation_transfer
from experiments.scaffolding.planning import PlanningBrain


class DungeonDemonstrationTest(unittest.TestCase):
    def test_watched_clips_compose_without_any_observer_practice(self):
        with patch.object(PlanningBrain, "decide", side_effect=AssertionError("observer acted during practice")):
            observer = dungeon_observer(17, DUNGEON_DEMOS["Separate key and vault clips"])
        score, path = dungeon_probe(observer, COURTYARD, 17)
        self.assertEqual(score["treasure"], PROBES)
        self.assertEqual(score["key_then_treasure"], PROBES)
        self.assertEqual(path, GET_KEY + OPEN_VAULT)

    def test_observing_only_the_suffix_leaves_the_key_prerequisite_unlearned(self):
        observer = dungeon_observer(17, DUNGEON_DEMOS["Hallway only"])
        hallway, _ = dungeon_probe(observer, HALLWAY, 17)
        courtyard, _ = dungeon_probe(observer, COURTYARD, 17)
        self.assertEqual(hallway["treasure"], PROBES)
        self.assertEqual(courtyard["treasure"], 0)
        self.assertEqual(courtyard["no_plan"], PROBES)

    def test_shared_observer_reuses_lattice_without_self_practice(self):
        prior = ("earlier:left", "earlier:right")
        brain = FixedSensoryBrain((prior, GATE_ACTIONS), 17, channels=199, plasticity="aversive")
        action = brain.choose(frozenset({"earlier cue"}), prior, learn=True)
        brain.feedback(1, terminal=True)
        brain.sleep()
        receptor = next(iter(brain._encode(frozenset({"earlier cue"}), prior, grow=False)
                             - {brain.receptors[prior, ()]}))
        relay, = brain.lattice.nodes[receptor].neighbours
        motor = brain.controllers[prior].motors[prior.index(action)]
        before = deepcopy(brain.lattice.nodes[relay].links[motor])
        lattice = brain.lattice
        with patch.object(brain, "observe_move", wraps=brain.observe_move) as observe:
            result = play_three_gates_shared(19, brain=brain, coverage=2, repeats=3)
        self.assertIs(brain.lattice, lattice)
        self.assertEqual(result["nodes_before"], result["nodes_after"])
        self.assertEqual(result["lessons"], 9)
        self.assertEqual(observe.call_count, 9)
        self.assertTrue(all(call.args[3:] == ("rejected", -1.0) for call in observe.call_args_list))
        self.assertEqual(brain.lattice.nodes[relay].links[motor], before)
        self.assertEqual(result["after"]["trials"], 3 * PROBES)

    def test_shared_demonstration_validates_coverage_and_compares_random(self):
        result = play_three_gates_shared(17, coverage=0, repeats=1)
        self.assertEqual(result["before"], result["after"])
        self.assertEqual(result["random"]["trials"], 3 * PROBES)
        with self.assertRaises(ValueError):
            play_three_gates_shared(17, coverage=3)

    def test_observed_outcomes_transfer_without_target_practice(self):
        result = observation_transfer(17, target_repeats=8)
        self.assertEqual(result["target_probe_trials"], 64)
        self.assertEqual(result["target_trials"], 64)
        self.assertEqual({value["nodes"] for value in result["results"].values()}, {403})
        aligned = result["results"]["aligned"]["target"][0]
        mismatch = result["results"]["mismatched"]["target"][0]
        ablated = result["results"]["aligned"]["shared_marks_removed"]
        self.assertGreater(aligned["agreeing"] + aligned["conflicting"],
                           mismatch["agreeing"] + mismatch["conflicting"])
        self.assertGreater(aligned["agreeing"] + aligned["conflicting"],
                           ablated["agreeing"] + ablated["conflicting"])
