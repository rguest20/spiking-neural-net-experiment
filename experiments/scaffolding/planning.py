"""Experimental planning from consolidated transitions and wake observations."""

import json
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Literal

from .action_memory import ActionMemory
from .context_attention import ContextAttention
from .cue_guidance import CueGuide
from .inspection import Inspection, InspectionPolicy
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
        retain_context: bool = False, surprise_replays: int = 0,
        accumulate_context: bool = False, attention: ContextAttention | None = None,
        inspection: InspectionPolicy | None = None,
    ):
        if surprise_replays < 0:
            raise ValueError("surprise replay count must be nonnegative")
        self.memory = memory
        self.actions = tuple(memory.memories)
        self.goal = goal
        self.mode = mode
        self.guide = guide
        self.retain_context = retain_context
        self.accumulate_context = accumulate_context
        self.attention = attention
        self.inspection = inspection
        self.surprise_replays = surprise_replays
        self.random = random.Random(seed)
        self._decoded: dict[str, Transition] = {}
        self._wake: dict[tuple[frozenset[str], frozenset[str], str], Transition] = {}
        self._seen_events: set[tuple[frozenset[str], frozenset[str], str, str]] = set()
        self._surprises: dict[tuple[frozenset[str], frozenset[str], str], Transition] = {}
        self._attention_episodes: list[tuple[frozenset[str], frozenset[str], str, str]] = []
        self.start_episode()

    def start_episode(self):
        """Reset episode-local search, retaining observations across episodes until sleep."""
        self._veto = WakeVeto()
        self._repair: Repair | None = None
        self._raw_context: frozenset[str] = frozenset()
        self._context: frozenset[str] = frozenset()
        self.repeat_errors = 0
        if self.guide is not None:
            self.guide.reset()
        if self.inspection is not None:
            self.inspection.reset()

    def sense_context(self, features: frozenset[str]):
        """Retain a context cue or accumulate successive observations."""
        if self.retain_context and features:
            self._raw_context = self._raw_context | features if self.accumulate_context else features
            self._context = self.attention.project(self._raw_context) if self.attention else self._raw_context

    def sleep(self):
        """Replay recent prediction errors before consolidating and clearing wake state."""
        if self.attention is not None and self.attention.features is None:
            self.attention.fit()
            for features, context, action, outcome in self._attention_episodes:
                self.memory.observe(features | self.attention.project(context), action, outcome)
            self._attention_episodes.clear()
        for (context, state, action), actual in self._surprises.items():
            if self.attention is not None:
                context = self.attention.project(context)
            outcome = actual.encode()
            for _ in range(self.surprise_replays):
                self.memory.observe(context | state, action, outcome)
        self.memory.sleep()
        if self.guide is not None:
            self.guide.sleep()
        if self.inspection is not None:
            self.inspection.consolidate()
        self._decoded.clear()
        self._wake.clear()
        self._seen_events.clear()
        self._surprises.clear()
        self.start_episode()

    def _consolidated(self, observation: Observation, action: str) -> Transition | None:
        result = self.memory.predict(observation.state | observation.extra | self._context, action)
        if result is None:
            return None
        if result not in self._decoded:
            self._decoded[result] = Transition.decode(result)
        return self._decoded[result]

    def predict(self, observation: Observation, action: str) -> Transition | None:
        return self._wake.get((self._context, observation.state, action)) or self._consolidated(observation, action)

    def _blocked(self, state: frozenset[str], action: str) -> bool:
        return self.mode == "veto" and self._veto.blocks((self._context, state), action)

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
                    familiar = (self._context, state, repair.action, repair.wanted) in self._seen_events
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

    def decide(
        self, observation: Observation, *, practice: bool = False,
        inspections: tuple[Inspection, ...] = (), learn_inspection: bool = False,
    ) -> Decision | None:
        if practice or self.mode == "random":
            return Decision(self.random.choice(self.actions), "random")
        if self.guide is not None:
            self.guide.read(observation.sign)
            if observation.can_inspect and not self.guide.finished and self.guide.target is None:
                return Decision(self.guide.inspection, "inspect")
        planned = self._search(observation)
        if self.inspection is not None and inspections:
            inspection = self.inspection.choose(observation.extra, planned is not None, inspections, self.random,
                                                learning=learn_inspection)
            if inspection is not None:
                return Decision(inspection.action, "inspect")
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
        if self.inspection is not None:
            if decision.source == "inspect":
                return
            self.inspection.feedback(actual.event == self.goal)
        if self.guide is not None:
            self.guide.observe(before.state, decision.action, actual.event, learn=learn_cue)
            if decision.action == self.guide.inspection:
                return
        if consolidate:
            features = before.state | before.extra
            if self.attention is not None and self.attention.features is None:
                self.attention.observe(self._raw_context, decision.action, actual.event == self.goal)
                self._attention_episodes.append((features, self._raw_context, decision.action, actual.encode()))
            else:
                self.memory.observe(features | self._context, decision.action, actual.encode())
        state, action = before.state, decision.action
        context = self._context, state
        forecast = decision.forecast
        if forecast is not None and forecast != actual:
            self.repeat_errors += self._veto.blocks(context, action)
            self._veto.observe(context, action, forecast.encode(), actual.encode())

        if self.mode in ("wake", "repair"):
            key = (*context, action)
            self._wake[key] = actual
            self._seen_events.add((self._context, state, action, actual.event))
            if self.surprise_replays and consolidate and forecast is not None and forecast != actual:
                self._surprises[key] = actual

        if self.mode == "repair":
            repair = self._repair
            if repair is not None and action == repair.action:
                repair.tested.add(state)
                if actual.event == repair.wanted:
                    self._repair = None
            elif (repair is None and decision.source == "planned" and forecast is not None
                  and forecast.state != state and actual.state == state and forecast.event != actual.event):
                self._repair = Repair(action, forecast.event, actual.event, state, {state})
