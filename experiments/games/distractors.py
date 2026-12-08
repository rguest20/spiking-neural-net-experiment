"""Learn which sensory marks to retain while other marks change or mislead."""

import random
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass

from brain import RustSpikingBrain, create_brain
from .context_doors import DOOR, KEYS
from .signaling import CHIRPS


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
    revised_indices: tuple[int, int]
    shortcut_agreement: float


TASKS = (
    Task("Context doors", KEYS, DOOR, (2, 1), 0.8),
    Task("Partner signals", CHIRPS, frozenset({"speaker", "partner", "waiting"}),
         (1, 0), 0.9),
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


def shared_visit(brain: RustSpikingBrain, task: Task, visit: Visit, winning_action: str, *, learn: bool,
                 random_policy: random.Random | None = None) -> tuple[bool, bool]:
    brain.start_episode()
    for features in (visit.sign, visit.interference):
        brain.sense(features, task.actions, learn=learn)
    action = (random_policy.choice(task.actions) if random_policy is not None
              else brain.choose(task.state, task.actions, learn=learn))
    success = action == winning_action
    if learn:
        brain.feedback(1.0 if success else -1.0, terminal=True)
    return success, action is None


def frozen_shared(brain: RustSpikingBrain, task: Task, visits: list[Visit], rules: tuple[str, str], seed: int,
                  *, random_policy: bool = False) -> Counter[str]:
    probe = deepcopy(brain)
    probe.rng.seed(seed)
    policy = random.Random(seed + 1000) if random_policy else None
    stats: Counter[str] = Counter()
    for visit in visits:
        success, quiet = shared_visit(probe, task, visit, rules[visit.setting], learn=False, random_policy=policy)
        stats["trials"] += 1
        stats["success"] += success
        stats["quiet"] += quiet
    return stats


def play_shared(seed: int, trace: bool, *, brain: RustSpikingBrain | None = None, repetitions: int = 120) -> dict:
    """Train two delayed tasks without an external feature selector or context buffer."""
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    if brain is None:
        brain = create_brain((KEYS, CHIRPS), seed + 1000, plasticity="aversive")
    for task in TASKS:
        brain.register_action_group(task.actions)
    reports = {}
    events = []
    first_probe = None
    for task in TASKS:
        world = SensoryWorld(f"{task.name}:{seed}")
        pairings = world.random.sample(task.actions, 3)
        original = pairings[0], pairings[1]
        left, right = task.revised_indices
        revised = pairings[left], pairings[right]
        training = world.visits(repetitions, agreement=task.shortcut_agreement)
        familiar = world.visits(24, agreement=task.shortcut_agreement)
        misleading = world.visits(24, agreement=0)
        changed = world.visits(max(1, repetitions // 4), agreement=0)
        retained = world.visits(24, agreement=0)
        before = frozen_shared(brain, task, familiar, original, seed + 2000)
        random_baseline = frozen_shared(brain, task, familiar, original, seed + 2000, random_policy=True)
        counts = []
        for phase, (visits, rules) in enumerate(((training, original), (changed, revised))):
            stats: Counter[str] = Counter()
            for index, visit in enumerate(visits):
                success, quiet = shared_visit(brain, task, visit, rules[visit.setting], learn=True)
                stats["trials"] += 1
                stats["success"] += success
                stats["quiet"] += quiet
                if trace and index < 3:
                    events.append(f"{task.name}, phase {phase + 1}: "
                                  f"{'success' if success else 'failure'}{' (quiet)' if quiet else ''}")
                if (index + 1) % 16 == 0:
                    brain.sleep()
            counts.append(stats)
            if phase == 0:
                typical = frozen_shared(brain, task, familiar, original, seed + 2000)
                flipped = frozen_shared(brain, task, misleading, original, seed + 2000)
        reports[task.name] = {
            "before": before, "random": random_baseline, "training": counts,
            "familiar": typical, "misleading": flipped,
            "revised": frozen_shared(brain, task, retained, revised, seed + 2000),
            "original": frozen_shared(brain, task, retained, original, seed + 2000),
        }
        if first_probe is None:
            first_probe = task, retained, revised
    if first_probe is None:
        raise RuntimeError("no distractor tasks are configured")
    first_task, first_visits, first_rules = first_probe
    return {"tasks": reports, "first_after_second": frozen_shared(
        brain, first_task, first_visits, first_rules, seed + 2000), "events": events}


def run_shared(seed: int, trace: bool) -> list[str]:
    result = play_shared(seed, trace)
    lines = ["Shared neural delayed distractor tasks.",
             *result["events"]]
    for name, report in result["tasks"].items():
        lines.append(f"{name}: {report}")
    lines.append(f"First task after second: {dict(result['first_after_second'])}.")
    return lines
