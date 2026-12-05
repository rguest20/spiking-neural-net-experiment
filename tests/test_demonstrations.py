import unittest
from unittest.mock import patch

from experiments.games.demonstrations import (
    COURTYARD, DUNGEON_DEMOS, GET_KEY, HALLWAY, OPEN_VAULT, PROBES, dungeon_observer, dungeon_probe,
)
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
