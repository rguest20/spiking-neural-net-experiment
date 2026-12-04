"""Plan from consolidated transitions and update a model during wakefulness."""

import json
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Literal

from .action_memory import ActionMemory
from .cue_guidance import CueGuide
from .wake_memory import WakeVeto


Mode = Literal["random", "frozen", "veto", "wake", "repair"]


@dataclass(frozen=True)
class Observation:
    state: frozenset[str]
    extra: frozenset[str] = frozenset()
    sign: frozenset[str] = frozenset()
    can_inspect: bool = False


@dataclass(frozen=True)
class Transition:
    state: frozenset[str]
    event: str

    def encode(self) -> str:
        return json.dumps((self.event, sorted(self.state)), separators=(",", ":"))

    @classmethod
    def decode(cls, forecast: str):
        event, state = json.loads(forecast)
        return cls(frozenset(state), event)


@dataclass(frozen=True)
class Decision:
    action: str
    source: str
    forecast: Transition | None = None


@dataclass
class Repair:
    action: str
    wanted: str
    rejected: str
    origin: frozenset[str]
    tested: set[frozenset[str]] = field(default_factory=set)


class PlanningBrain:
    """Keep fast observations separate from the consolidated action memories."""

    def __init__(
        self, memory: ActionMemory, goal: str, seed: int, *, mode: Mode = "repair", guide: CueGuide | None = None,
    ):
        self.memory = memory
        self.actions = tuple(memory.memories)
        self.goal = goal
        self.mode = mode
        self.guide = guide
        self.random = random.Random(seed)
        self._decoded: dict[str, Transition] = {}
        self._wake: dict[tuple[frozenset[str], str], Transition] = {}
        self._seen_events: set[tuple[frozenset[str], str, str]] = set()
        self.start_episode()

    def start_episode(self):
        """Reset episode-local search, retaining observations across episodes until sleep."""
        self._veto = WakeVeto()
        self._repair: Repair | None = None
        self.repeat_errors = 0
        if self.guide is not None:
            self.guide.reset()

    def sleep(self):
        self.memory.sleep()
        if self.guide is not None:
            self.guide.sleep()
        self._decoded.clear()
        self._wake.clear()
        self._seen_events.clear()
        self.start_episode()

    def _consolidated(self, observation: Observation, action: str) -> Transition | None:
        result = self.memory.predict(observation.state | observation.extra, action)
        if result is None:
            return None
        if result not in self._decoded:
            self._decoded[result] = Transition.decode(result)
        return self._decoded[result]

    def predict(self, observation: Observation, action: str) -> Transition | None:
        return self._wake.get((observation.state, action)) or self._consolidated(observation, action)

    def _blocked(self, state: frozenset[str], action: str) -> bool:
        return self.mode == "veto" and self._veto.blocks(state, action)

    def _search(self, observation: Observation) -> tuple[str, str] | None:
        frontier = deque([(observation, ())])
        seen = {observation.state}
        trials = []
        repair = self._repair
        target = self.guide.target if self.guide is not None and not self.guide.finished else None
        ordinary_plan = None
        while frontier:
            current, path = frontier.popleft()
            state = current.state
            if len(path) == 8:
                continue
            if target is not None and state == target[0]:
                return (path[0] if path else target[1]), "cue"
            if repair is not None and state not in repair.tested:
                forecast = self.predict(current, repair.action)
                if forecast is None or forecast.event == repair.rejected:
                    stored = self._consolidated(current, repair.action)
                    familiar = (state, repair.action, repair.wanted) in self._seen_events
                    familiar = familiar or (stored is not None and stored.event == repair.wanted)
                    score = (not familiar, len(state ^ repair.origin), len(path))
                    trials.append((score, (*path, repair.action)))

            for action in self.actions:
                if self._blocked(state, action):
                    continue
                forecast = self.predict(current, action)
                if forecast is None:
                    continue
                if forecast.event == self.goal:
                    first = path[0] if path else action
                    if target is None:
                        return first, "planned"
                    if ordinary_plan is None:
                        ordinary_plan = first, "planned"
                if forecast.state not in seen:
                    seen.add(forecast.state)
                    frontier.append((Observation(forecast.state), (*path, action)))
        if ordinary_plan is not None:
            return ordinary_plan
        if trials:
            _, path = min(trials, key=lambda trial: trial[0])
            return path[0], "repair"
        return None

    def decide(self, observation: Observation, *, practice: bool = False) -> Decision | None:
        if practice or self.mode == "random":
            return Decision(self.random.choice(self.actions), "random")
        if self.guide is not None:
            self.guide.read(observation.sign)
            if observation.can_inspect and not self.guide.finished and self.guide.target is None:
                return Decision(self.guide.inspection, "inspect")
        planned = self._search(observation)
        if planned is None:
            available = tuple(action for action in self.actions if not self._blocked(observation.state, action))
            if not available:
                return None
            planned = self.random.choice(available), "random"
        action, source = planned
        return Decision(action, source, self.predict(observation, action))

    def observe(
        self, before: Observation, decision: Decision, actual: Transition, *,
        consolidate: bool = False, learn_cue: bool = False,
    ):
        if self.guide is not None:
            self.guide.observe(before.state, decision.action, actual.event, learn=learn_cue)
            if decision.action == self.guide.inspection:
                return
        if consolidate:
            self.memory.observe(before.state | before.extra, decision.action, actual.encode())
        state, action = before.state, decision.action
        forecast = decision.forecast
        if forecast is not None and forecast != actual:
            self.repeat_errors += self._veto.blocks(state, action)
            self._veto.observe(state, action, forecast.encode(), actual.encode())

        if self.mode in ("wake", "repair"):
            self._wake[state, action] = actual
            self._seen_events.add((state, action, actual.event))

        if self.mode == "repair":
            repair = self._repair
            if repair is not None and action == repair.action:
                repair.tested.add(state)
                if actual.event == repair.wanted:
                    self._repair = None
            elif (repair is None and decision.source == "planned" and forecast is not None
                  and forecast.state != state and actual.state == state and forecast.event != actual.event):
                self._repair = Repair(action, forecast.event, actual.event, state, {state})
