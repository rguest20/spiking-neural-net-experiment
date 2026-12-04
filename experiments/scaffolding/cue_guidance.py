"""Experimental recall of a useful action and its preconditions from a visible cue."""

import json

from .sleep import SleepMemory


class CueGuide:
    def __init__(self, consequence: str, inspection: str):
        self.consequence = consequence
        self.inspection = inspection
        self.memory = SleepMemory(thresholds=(0.75, 1.05, 1.3, 1.55, 1.8, 2.1, 2.4, 2.7))
        self.reset()

    def reset(self):
        self.features: frozenset[str] = frozenset()
        self.finished = False
        self.target: tuple[frozenset[str], str] | None = None

    def read(self, features: frozenset[str]):
        if self.finished or not features or features == self.features:
            return
        self.features = features
        events = self.memory.recall(features).prediction
        self.target = None
        if len(events) == 1:
            state, action = json.loads(next(iter(events)))
            self.target = frozenset(state), action

    def observe(self, state: frozenset[str], action: str, event: str, *, learn: bool):
        if event == self.consequence:
            if learn and self.features and not self.finished:
                self.memory.observe(self.features, json.dumps((sorted(state), action)))
            self.finished = True
        elif self.target == (state, action):
            self.finished = True

    def sleep(self):
        self.memory.sleep()
        self.reset()
