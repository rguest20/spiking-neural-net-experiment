"""Learn which sensory marks to retain while other marks change or mislead."""

import random
from dataclasses import dataclass

from experiments.scaffolding.action_memory import ActionMemory
from experiments.scaffolding.context_attention import ContextAttention
from experiments.scaffolding.planning import Observation, PlanningBrain, Transition
from experiments.scaffolding.sleep import SleepMemory

from .context_doors import DOOR, KEYS, OPEN
from .signaling import CHIRPS


THRESHOLDS = (1.7, 2.0, 2.3, 2.6, 3.0, 3.4, 3.8, 4.2, 4.6, 5.0)


@dataclass(frozen=True)
class Visit:
    setting: int
    sign: frozenset[str]
    interference: frozenset[str]


@dataclass(frozen=True)
class Task:
    name: str
    actions: tuple[str, ...]
    state: frozenset[str]
    success: Transition
    failure_event: str
    revised_indices: tuple[int, int]
    shortcut_agreement: float
    attempts: int = 1


TASKS = (
    Task("Context doors", KEYS, DOOR, Transition(OPEN, "opened"), "locked", (2, 1), 0.8, attempts=3),
    Task("Partner signals", CHIRPS, frozenset({"speaker", "partner", "waiting"}),
         Transition(frozenset({"speaker", "partner", "food"}), "food_dropped"), "nothing", (1, 0), 0.9),
)


class SensoryWorld:
    def __init__(self, seed: str):
        self.random = random.Random(seed)
        marks = self.random.sample(range(1000), 20)
        self.signal = tuple(frozenset(f"mark:{mark}" for mark in marks[i:i + 4]) for i in (0, 4))
        self.shortcut = tuple(frozenset(f"mark:{mark}" for mark in marks[i:i + 4]) for i in (8, 12))
        self.noise = tuple(f"mark:{mark}" for mark in marks[16:])
        self._visit_count = 0

    def visits(self, per_setting: int, *, agreement: float) -> list[Visit]:
        pairings = [(setting, setting if index < round(per_setting * agreement) else 1 - setting)
                    for setting in (0, 1) for index in range(per_setting)]
        self.random.shuffle(pairings)
        visits = []
        for setting, proxy in pairings:
            self._visit_count += 1
            sign = self.signal[setting] | self.shortcut[proxy] | {self.random.choice(self.noise[:2])}
            interference = frozenset({self.random.choice(self.noise[2:]), f"mark:{1000 + self._visit_count}"})
            visits.append(Visit(setting, sign, interference))
        return visits


def play(
    brain: PlanningBrain, task: Task, visit: Visit, winning_action: str, *,
    practice: bool = False, feedback: bool = False,
) -> tuple[str, bool, bool]:
    brain.start_episode()
    brain.sense_context(visit.sign)
    brain.sense_context(visit.interference)
    observation = Observation(task.state)
    first_action = ""
    planned = False
    for _ in range(task.attempts if feedback and not practice else 1):
        decision = brain.decide(observation, practice=practice)
        if decision is None:
            break
        if not first_action:
            first_action = decision.action
            planned = decision.source == "planned"
        outcome = task.success if decision.action == winning_action else Transition(task.state, task.failure_event)
        if feedback:
            brain.observe(observation, decision, outcome, consolidate=True)
        if outcome == task.success:
            break
    return first_action, first_action == winning_action, planned


def run(seed: int, trace: bool) -> list[str]:
    lines = []
    for task in TASKS:
        world = SensoryWorld(f"{task.name}:{seed}")
        pairings = world.random.sample(task.actions, 3)
        original = pairings[0], pairings[1]
        left, right = task.revised_indices
        revised = pairings[left], pairings[right]
        training = world.visits(240, agreement=task.shortcut_agreement)
        aligned_training = world.visits(240, agreement=1)
        familiar = world.visits(48, agreement=task.shortcut_agreement)
        flipped = world.visits(48, agreement=0)
        changed = world.visits(32, agreement=0)
        retained = world.visits(48, agreement=0)

        def score(brain: PlanningBrain, visits: list[Visit], rule: tuple[str, str]) -> tuple[int, int]:
            hits = plans = 0
            for visit in visits:
                _, hit, planned = play(brain, task, visit, rule[visit.setting])
                hits += hit
                plans += planned
            return hits, plans

        lines.append(task.name)
        for label, select, aliases in (
            ("Retain every mark", False, False),
            ("Learn which marks predict outcomes", True, False),
            ("Learn when the shortcut was always correct in practice", True, True),
        ):
            attention = ContextAttention() if select else None
            memory = ActionMemory(task.actions, memory_factory=lambda: SleepMemory(half_life=4, thresholds=THRESHOLDS))
            brain = PlanningBrain(memory, task.success.event, seed + 1000, mode="wake", retain_context=True,
                                  accumulate_context=True, attention=attention, surprise_replays=12)
            for visit in aligned_training if aliases else training:
                play(brain, task, visit, original[visit.setting], practice=True, feedback=True)
            brain.sleep()
            typical, _ = score(brain, familiar, original)
            misleading, plans = score(brain, flipped, original)
            first_tries = [0, 0]
            for index, visit in enumerate(changed):
                choice, hit, _ = play(brain, task, visit, revised[visit.setting], feedback=True)
                first_tries[visit.setting] += hit
                if trace and select and not aliases and index < 8:
                    lines.append(f"  Rule change, setting {visit.setting + 1}: {choice} → "
                                 f"{task.success.event if hit else task.failure_event} on the first attempt")
            brain.sleep()
            after_sleep, _ = score(brain, retained, revised)
            lines.append(f"  {label}.")
            if attention is not None:
                assert attention.features is not None
                useful_count = len(attention.features & frozenset.union(*world.signal))
                shortcut_count = len(attention.features & frozenset.union(*world.shortcut))
                noise_count = len(attention.features) - useful_count - shortcut_count
                lines.append(f"    Retained {useful_count}/8 useful, {shortcut_count}/8 shortcut, {noise_count} noise marks.")
            lines.append(f"    Familiar mix {typical}/96. Reversed shortcut {misleading}/96 ({plans} planned). "
                         f"After rule change before sleep {first_tries[0]}/32 and {first_tries[1]}/32. "
                         f"After sleep {after_sleep}/96.")
    return lines
