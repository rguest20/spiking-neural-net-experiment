"""Learn whether and where to look when two apparent clues disagree."""

import random
from collections.abc import Sequence
from dataclasses import dataclass

from experiments.scaffolding.action_memory import ActionMemory
from experiments.scaffolding.inspection import Inspection, InspectionPolicy
from experiments.scaffolding.planning import Observation, PlanningBrain, Transition
from experiments.scaffolding.sleep import SleepMemory

from .context_doors import DOOR, KEYS, OPEN
from .distractors import THRESHOLDS


VIEWS = ("look-left", "look-right", "look-rim")
FRAMES = ("frame:arch", "frame:bracket")
OPENED = Transition(OPEN, "opened")
LOCKED = Transition(DOOR, "locked")
INSPECTION_COST = 0.20


@dataclass(frozen=True)
class Visit:
    door: int
    frame: int
    conflicting: bool
    clutter: str
    jammed: bool = False


@dataclass(frozen=True)
class Move:
    key: str
    opened: bool
    inspection: str | None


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


def play(
    world: PlaqueWorld, brain: PlanningBrain, visit: Visit, *, practice: bool = False, learning: bool = False,
    inspections: tuple[Inspection, ...] = (),
) -> Move:
    brain.start_episode()
    brain.sense_context(world.view(visit))
    observation = Observation(DOOR, world.scenery(visit))
    decision = brain.decide(observation, practice=practice, inspections=inspections, learn_inspection=learning)
    assert decision is not None
    inspection = None
    if decision.source == "inspect":
        inspection = decision.action
        brain.sense_context(world.view(visit, inspection))
        decision = brain.decide(observation)
        assert decision is not None
    opened = decision.action == world.keys[visit.door] and not visit.jammed
    if practice or learning:
        brain.observe(observation, decision, OPENED if opened else LOCKED, consolidate=practice)
    return Move(decision.action, opened, inspection)


def run(seed: int, trace: bool) -> list[str]:
    world = PlaqueWorld(seed)
    key_practice = world.visits(72, (False,))
    inspection_practice = world.visits(128, (False, True))
    probes = world.visits(24, (False, True))
    options = tuple(Inspection(view, INSPECTION_COST) for view in VIEWS)
    expensive = tuple(Inspection(view, 0.85) for view in VIEWS)

    memory = ActionMemory(KEYS, memory_factory=lambda: SleepMemory(thresholds=THRESHOLDS))
    brain = PlanningBrain(memory, "opened", seed + 1000, mode="frozen", retain_context=True)
    for visit in key_practice:
        play(world, brain, visit, practice=True)
    brain.sleep()

    learned_policy = InspectionPolicy()
    learned = PlanningBrain(memory, "opened", seed + 2000, mode="frozen", retain_context=True,
                            inspection=learned_policy)
    recent = PlanningBrain(memory, "opened", seed + 2000, mode="frozen", retain_context=True,
                           inspection=InspectionPolicy(recheck=False))
    cumulative = PlanningBrain(memory, "opened", seed + 2000, mode="frozen", retain_context=True,
                               inspection=InspectionPolicy(history=None, recheck=False))
    for controller in (learned, recent, cumulative):
        for visit in inspection_practice:
            play(world, controller, visit, learning=True, inspections=options)

    random_look = PlanningBrain(memory, "opened", seed + 2000, mode="frozen", retain_context=True,
                                inspection=InspectionPolicy(mode="random"))
    lines = []
    for label, controller, offered in (
        ("Learned inspection", learned, options),
        ("Random view when recall is quiet", random_look, options),
        ("Immediate choice", brain, options),
        ("Learned inspection, high cost", learned, expensive),
    ):
        clear_wins = conflict_wins = clear_looks = conflict_looks = good_looks = 0
        for index, visit in enumerate(probes):
            move = play(world, controller, visit, inspections=offered)
            looked = move.inspection is not None
            if visit.conflicting:
                conflict_wins += move.opened
                conflict_looks += looked
                good_looks += move.inspection == world.layouts[visit.frame][0]
            else:
                clear_wins += move.opened
                clear_looks += looked
            if trace and label == "Learned inspection" and index < 12:
                view = move.inspection or "direct"
                cue = "conflict" if visit.conflicting else "agree"
                result = "open" if move.opened else "locked"
                lines.append(f"{FRAMES[visit.frame]}, marks {cue} → {view} → {move.key} ({result})")
        cost = offered[0].cost
        score = clear_wins + conflict_wins - cost * (clear_looks + conflict_looks)
        lines.append(f"{label}. Agreeing cues {clear_wins}/96 with {clear_looks} inspections. "
                     f"Conflicting cues {conflict_wins}/96 with {conflict_looks} inspections ({good_looks} useful). "
                     f"Score {score:.2f}.")

    world.remount_arch()
    shift_probe = world.visits(24, (True,))
    shift_practice = world.visits(24, (True,))
    retention = world.visits(24, (True,))

    def wins_by_frame(controller: PlanningBrain, visits: list[Visit]) -> tuple[int, int]:
        wins = [0, 0]
        for visit in visits:
            wins[visit.frame] += play(world, controller, visit, inspections=options).opened
        return wins[0], wins[1]

    for label, controller in (
        ("Recent outcomes and targeted rechecks", learned),
        ("Recent inspection outcomes", recent),
        ("All inspection outcomes", cumulative),
    ):
        before = wins_by_frame(controller, shift_probe)
        for visit in shift_practice:
            play(world, controller, visit, inspections=options, learning=True)
        after = wins_by_frame(controller, retention)
        lines.append(f"{label}. Remounted / unchanged with conflicting cues. "
                     f"Immediately {before[0]}/48 and {before[1]}/48; "
                     f"after 48 practice visits per mount {after[0]}/48 and {after[1]}/48.")

    jammed_practice = world.visits(48, (True,), jam_rate=0.10)
    prior_rechecks = learned_policy.rechecks
    prior_revisions = learned_policy.revisions
    for visit in jammed_practice:
        play(world, learned, visit, inspections=options, learning=True)
    after_jams = wins_by_frame(learned, world.visits(24, (True,)))
    lines.append(f"Unreliable lock feedback. {sum(visit.jammed for visit in jammed_practice)}/192 jammed visits, "
                 f"{learned_policy.rechecks - prior_rechecks} rechecks, "
                 f"{learned_policy.revisions - prior_revisions} confirmed revisions. "
                 f"Clean probes afterward {after_jams[0]}/48 and {after_jams[1]}/48.")
    return lines
