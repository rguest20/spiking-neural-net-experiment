"""Experimental action-specific memories for predicting consequences and choosing moves."""

import random
from collections.abc import Callable

from .sleep import SleepMemory


class ActionMemory:
    """Keep the action fixed while generalizing across sensory cues."""

    def __init__(self, actions: tuple[str, ...], *, memory_factory: Callable[[], SleepMemory] = SleepMemory):
        self.memories = {action: memory_factory() for action in actions}
        self._forecasts: dict[tuple[str, frozenset[str]], str | None] = {}

    def observe(self, features: frozenset[str], action: str, outcome: str):
        self.memories[action].observe(features, outcome)

    def sleep(self):
        for memory in self.memories.values():
            memory.sleep()
        self._forecasts.clear()

    def predict(self, features: frozenset[str], action: str) -> str | None:
        memory = self.memories[action]
        cue = frozenset(feature for feature in features if feature in memory.feature_cells)
        key = action, cue
        if key not in self._forecasts:
            events = memory.recall(cue).prediction
            self._forecasts[key] = next(iter(events)) if len(events) == 1 else None
        return self._forecasts[key]

    def choose(self, features: frozenset[str], values: dict[str, float], rng: random.Random) -> str:
        def score(action: str) -> float:
            prediction = self.predict(features, action)
            return values.get(prediction, 0.0) if prediction is not None else 0.0

        actions = list(self.memories)
        rng.shuffle(actions)
        return max(actions, key=score)
