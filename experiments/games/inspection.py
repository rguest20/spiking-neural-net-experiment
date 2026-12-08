"""Learn whether and where to look when two apparent clues disagree."""

import random
from collections import Counter
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass

from brain import RustSpikingBrain, create_brain
from .context_doors import DOOR, KEYS
from .diagnostics import decision_trace


VIEWS = ("look-left", "look-right", "look-rim")
INSPECTION_ACTIONS = (*VIEWS, *KEYS)
FRAMES = ("frame:arch", "frame:bracket")
INSPECTION_COST = 0.20


@dataclass(frozen=True)
class Visit:
    door: int
    frame: int
    conflicting: bool
    clutter: str
    jammed: bool = False




class PlaqueWorld:
    def __init__(self, seed: int):
        self.random = random.Random(seed)
        marks = self.random.sample(range(1000), 16)
        groups = tuple(frozenset(f"mark:{value}" for value in marks[offset:offset + 4])
                       for offset in (0, 4, 8, 12))
        self.sigil = groups[:2]
        self.decal = groups[2:]
        self.keys = self.random.sample(KEYS, 2)
        views = tuple(self.random.sample(VIEWS, len(VIEWS)))
        self.layouts: Sequence[tuple[str, ...]] = (views, views[1:] + views[:1])
        self._visits = 0

    def visits(self, repetitions: int, conflicts: tuple[bool, ...], *, jam_rate: float = 0.0) -> list[Visit]:
        configurations = [(door, frame, conflict) for door in range(2) for frame in range(2)
                          for conflict in conflicts for _ in range(repetitions)]
        self.random.shuffle(configurations)
        visits = []
        for door, frame, conflicting in configurations:
            jammed = jam_rate > 0 and self.random.random() < jam_rate
            visits.append(self._visit(door, frame, conflicting, jammed))
        return visits

    def _visit(self, door: int, frame: int, conflicting: bool, jammed: bool = False) -> Visit:
        self._visits += 1
        return Visit(door, frame, conflicting, f"fleck:{self._visits}", jammed)

    def view(self, visit: Visit, inspection: str | None = None) -> frozenset[str]:
        decal = self.decal[1 - visit.door if visit.conflicting else visit.door]
        useful, misleading, unchanged = self.layouts[visit.frame]
        if inspection == useful:
            marks = self.sigil[visit.door]
        elif inspection == misleading:
            marks = decal
        else:
            if inspection is not None and inspection != unchanged:
                raise ValueError(f"unknown view {inspection!r}")
            marks = self.sigil[visit.door] | decal
        return marks | {visit.clutter}

    def remount_arch(self):
        useful, misleading, unchanged = self.layouts[0]
        self.layouts = ((misleading, useful, unchanged), self.layouts[1])

    def scenery(self, visit: Visit) -> frozenset[str]:
        return frozenset({FRAMES[visit.frame]})


def shared_visit(world: PlaqueWorld, brain: RustSpikingBrain, visit: Visit, *, learn: bool,
                 random_policy: random.Random | None = None,
                 ablate_sigil: bool = False, steps: list[dict] | None = None) -> tuple[bool, bool, bool]:
    cue = DOOR | world.scenery(visit) | world.view(visit)
    if ablate_sigil:
        cue = cue.difference(world.sigil[visit.door])
    action = (random_policy.choice(INSPECTION_ACTIONS) if random_policy is not None
              else brain.choose(cue, INSPECTION_ACTIONS, learn=learn))
    if steps is not None:
        steps.append(decision_trace(brain, INSPECTION_ACTIONS, cue, action,
                                    random_policy=random_policy is not None))
    inspected = action in VIEWS
    if inspected:
        cue = DOOR | world.scenery(visit) | world.view(visit, action)
        if ablate_sigil:
            cue = cue.difference(world.sigil[visit.door])
        action = (random_policy.choice(KEYS) if random_policy is not None
                  else brain.choose(cue, KEYS, learn=learn))
        if steps is not None:
            steps.append(decision_trace(brain, KEYS, cue, action, random_policy=random_policy is not None))
    opened = action == world.keys[visit.door] and not visit.jammed
    if learn:
        brain.feedback((1.0 if opened else -1.0) - (INSPECTION_COST if inspected else 0.0), terminal=True)
    return opened, inspected, action is None


def frozen_shared(world: PlaqueWorld, brain: RustSpikingBrain, visits: list[Visit], seed: int,
                  *, random_policy: bool = False, ablate_sigil: bool = False,
                  diagnostics: Callable[[dict], None] | None = None) -> Counter[str]:
    probe = deepcopy(brain)
    probe.rng.seed(seed)
    policy = random.Random(seed + 1000) if random_policy else None
    stats: Counter[str] = Counter()
    for index, visit in enumerate(visits):
        steps = [] if diagnostics is not None else None
        opened, inspected, quiet = shared_visit(world, probe, visit, learn=False, random_policy=policy,
                                                ablate_sigil=ablate_sigil, steps=steps)
        label = "conflicting" if visit.conflicting else "agreeing"
        stats[f"{label}_trials"] += 1
        stats[f"{label}_opened"] += opened
        stats["inspections"] += inspected
        stats["quiet"] += quiet
        if diagnostics is not None:
            diagnostics({"visit": index, "conflicting": visit.conflicting, "jammed": visit.jammed,
                         "event": "quiet" if quiet else "opened" if opened else "locked",
                         "steps": steps})
    return stats


def play_shared(seed: int, trace: bool, *, brain: RustSpikingBrain | None = None,
                key_repetitions: int = 12, inspection_repetitions: int = 24) -> dict:
    """Learn inspection and key choices from visible scenes and terminal outcomes."""
    if key_repetitions < 1 or inspection_repetitions < 1:
        raise ValueError("practice repetitions must be positive")
    world = PlaqueWorld(seed)
    training = world.visits(key_repetitions, (False,)) + world.visits(inspection_repetitions, (False, True))
    probes = world.visits(8, (False, True))
    if brain is None:
        brain = create_brain((INSPECTION_ACTIONS, KEYS), seed + 1000, plasticity="aversive")
    brain.register_action_group(INSPECTION_ACTIONS)
    brain.register_action_group(KEYS)
    before = frozen_shared(world, brain, probes, seed + 2000)
    random_baseline = frozen_shared(world, brain, probes, seed + 2000, random_policy=True)
    stats: Counter[str] = Counter()
    events = []
    for index, visit in enumerate(training):
        opened, inspected, quiet = shared_visit(world, brain, visit, learn=True)
        stats["opened"] += opened
        stats["inspections"] += inspected
        stats["quiet"] += quiet
        if trace and index < 12:
            events.append(f"Visit {index + 1}: {'inspected' if inspected else 'direct'}, "
                          f"{'opened' if opened else 'not opened'}{' (quiet)' if quiet else ''}")
        if (index + 1) % 16 == 0:
            brain.sleep()
    after = frozen_shared(world, brain, probes, seed + 2000)
    world.remount_arch()
    remounted = frozen_shared(world, brain, probes, seed + 2000)
    return {"training": stats, "training_trials": len(training), "before": before,
            "random": random_baseline, "after": after, "remounted": remounted, "events": events}


def run_shared(seed: int, trace: bool) -> list[str]:
    result = play_shared(seed, trace)
    return ["Shared neural inspection.",
            *result["events"], f"Training ({result['training_trials']} visits): {dict(result['training'])}.",
            f"Frozen before {dict(result['before'])}; after {dict(result['after'])}; "
            f"remounted {dict(result['remounted'])}; random {dict(result['random'])}."]
