"""Test inspection transfer to combinations of geometry unseen during practice."""

from dataclasses import dataclass
from itertools import product

from brain import SpikingBrain
from experiments.fixed_sensory_budget import FixedSensoryBrain
from experiments.scaffolding.action_memory import ActionMemory
from experiments.scaffolding.inspection import Inspection, InspectionPolicy
from experiments.scaffolding.inspection_transfer import InspectionTransfer
from experiments.scaffolding.planning import PlanningBrain
from experiments.scaffolding.sleep import SleepMemory

from .context_doors import KEYS
from .distractors import THRESHOLDS
from .inspection import (
    INSPECTION_ACTIONS, INSPECTION_COST, VIEWS, PlaqueWorld, Visit, frozen_shared, play, shared_visit,
)


VIEW_POSITIONS = dict(zip(VIEWS, (-4, 4, 0), strict=True))


@dataclass(frozen=True)
class Mount:
    seat: int
    bevel: int
    depth: int
    paint: int
    trim: int

    def features(self) -> frozenset[str]:
        return frozenset({f"seat:{self.seat}", f"bevel:{self.bevel}", f"depth:{self.depth}",
                          f"paint:{self.paint}", f"trim:{self.trim}"})

    def views(self) -> tuple[str, str, str]:
        aperture = 2 * self.seat + self.bevel * self.depth
        closest, middle, farthest = sorted(
            VIEWS, key=lambda view: (abs(VIEW_POSITIONS[view] - aperture), view != "look-rim"),
        )
        return closest, farthest, middle


class TransferWorld(PlaqueWorld):
    def __init__(self, seed: int):
        super().__init__(seed)
        self.mounts: list[Mount] = []
        self.practice_mounts: list[int] = []
        self.holdout_mounts: list[int] = []
        layouts = []
        for seat, bevel, depth in product(range(-2, 3), range(-1, 2), (1, 2)):
            split = self.holdout_mounts if (seat + bevel + depth) % 3 == seed % 3 else self.practice_mounts
            for paint, trim in product(range(2), repeat=2):
                mount = Mount(seat, bevel, depth, paint, trim)
                split.append(len(self.mounts))
                self.mounts.append(mount)
                layouts.append(mount.views())
        self.layouts = layouts

    def scenery(self, visit: Visit) -> frozenset[str]:
        return self.mounts[visit.frame].features()

    def sample_visits(self, mounts: list[int], repetitions: int, conflicts: tuple[bool, ...]) -> list[Visit]:
        scenes = [(door, frame, conflict) for door, frame, conflict in product((0, 1), mounts, conflicts)
                  for _ in range(repetitions)]
        self.random.shuffle(scenes)
        return [self._visit(door, frame, conflict) for door, frame, conflict in scenes]


def play_shared(seed: int, trace: bool, *, brain: SpikingBrain | None = None,
                repetitions: int = 1) -> dict:
    """Explore inspection using raw mount observations and terminal outcomes."""
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    world = TransferWorld(seed)
    practice = world.sample_visits(world.practice_mounts, repetitions, (False, True))
    blind = world.sample_visits(world.holdout_mounts, 1, (False, True))
    rehearsal = world.sample_visits(world.holdout_mounts, repetitions, (False, True))
    after_rehearsal = world.sample_visits(world.holdout_mounts, 1, (False, True))
    retained = world.sample_visits(world.practice_mounts, 1, (False, True))
    if brain is None:
        brain = FixedSensoryBrain((INSPECTION_ACTIONS, KEYS), seed + 1000, channels=206, plasticity="aversive")
    brain.register_action_group(INSPECTION_ACTIONS)
    brain.register_action_group(KEYS)
    before = frozen_shared(world, brain, blind, seed + 2000)
    random_baseline = frozen_shared(world, brain, blind, seed + 2000, random_policy=True)
    events = []
    counts = []
    total = 0
    for phase, visits in enumerate((practice, rehearsal)):
        wins = looks = quiet = 0
        for index, visit in enumerate(visits):
            opened, inspected, silent = shared_visit(world, brain, visit, learn=True)
            wins += opened
            looks += inspected
            quiet += silent
            total += 1
            if trace and index < 6:
                events.append(f"Phase {phase + 1}: {'inspected' if inspected else 'direct'} -> "
                              f"{'opened' if opened else 'not opened'}")
            if total % 16 == 0:
                brain.sleep()
        counts.append({"trials": len(visits), "opened": wins, "inspections": looks, "quiet": quiet})
        if phase == 0:
            unfamiliar = frozen_shared(world, brain, blind, seed + 2000)
    return {"before": before, "random": random_baseline, "training": counts,
            "unfamiliar": unfamiliar, "after_rehearsal": frozen_shared(world, brain, after_rehearsal, seed + 2000),
            "retained": frozen_shared(world, brain, retained, seed + 2000),
            "nodes": len(brain.lattice.nodes), "events": events}


def run_shared(seed: int, trace: bool) -> list[str]:
    result = play_shared(seed, trace)
    return ["Fixed-sensory shared inspection transfer; the original planner is a separate control.",
            *result["events"], f"Training: {result['training']}; nodes: {result['nodes']}.",
            f"Frozen before {dict(result['before'])}; unfamiliar {dict(result['unfamiliar'])}; "
            f"after rehearsal {dict(result['after_rehearsal'])}; retained {dict(result['retained'])}; "
            f"random {dict(result['random'])}."]


def run(seed: int, trace: bool) -> list[str]:
    world = TransferWorld(seed)
    calibration = world.sample_visits(world.practice_mounts, 2, (False,))
    practice = world.sample_visits(world.practice_mounts, 12, (False, True))
    blind = world.sample_visits(world.holdout_mounts, 1, (True,))
    short_rehearsal = world.sample_visits(world.holdout_mounts, 2, (True,))
    early_probe = world.sample_visits(world.holdout_mounts, 1, (True,))
    more_rehearsal = world.sample_visits(world.holdout_mounts, 4, (True,))
    late_probe = world.sample_visits(world.holdout_mounts, 1, (True,))
    retained = world.sample_visits(world.practice_mounts, 1, (True,))
    agreeing = world.sample_visits(world.holdout_mounts, 1, (False,))
    options = tuple(Inspection(view, INSPECTION_COST) for view in VIEWS)

    memory = ActionMemory(KEYS, memory_factory=lambda: SleepMemory(similarity=0.46, thresholds=THRESHOLDS))
    calibration_brain = PlanningBrain(memory, "opened", seed + 1000, mode="frozen", retain_context=True)
    for visit in calibration:
        play(world, calibration_brain, visit, practice=True)
    calibration_brain.sleep()

    lines = [f"Geometry combinations in practice {len(world.practice_mounts) // 4}; "
             f"held out {len(world.holdout_mounts) // 4}. Each has four paint and trim combinations."]

    def probe(brain: PlanningBrain, visits: list[Visit], *, trace_moves: bool = False) -> str:
        wins = looks = 0
        for index, visit in enumerate(visits):
            move = play(world, brain, visit, inspections=options)
            wins += move.opened
            looks += move.inspection is not None
            if trace_moves and index < 8:
                mount = world.mounts[visit.frame]
                view = move.inspection or "direct"
                result = "open" if move.opened else "locked"
                lines.append(f"  Seat {mount.seat}, bevel {mount.bevel}, recess depth {mount.depth}, "
                             f"paint {mount.paint}, trim {mount.trim} → {view} → {result}")
        score = (wins - INSPECTION_COST * looks) / len(visits)
        return f"{wins}/{len(visits)} opened, {looks} inspected, net {score:.3f} per visit"

    for name, policy in (
        ("Share using learned features", InspectionPolicy(exploration=1, transfer=InspectionTransfer())),
        ("Share using all features", InspectionPolicy(exploration=1, transfer=InspectionTransfer(learn_relevance=False))),
        ("Exact mount only", InspectionPolicy(exploration=1)),
        ("Random inspection", InspectionPolicy(mode="random")),
    ):
        brain = PlanningBrain(memory, "opened", seed + 2000, mode="frozen", retain_context=True, inspection=policy)
        lines.append(name)
        if policy.mode != "random":
            for visit in practice:
                play(world, brain, visit, inspections=options, learning=True)
            brain.sleep()
            policy.exploration = 0.30
        if policy.transfer is not None and policy.transfer.learn_relevance:
            used = policy.transfer.features.get(False, frozenset())
            families = sorted({feature.split(":", 1)[0] for feature in used})
            lines.append(f"  Learned cue families when recall is quiet: {', '.join(families)}.")

        lines.append(f"  Before feedback: {probe(brain, blind, trace_moves=trace and name == 'Share using learned features')}.")
        for visits, count, check in ((short_rehearsal, 4, early_probe), (more_rehearsal, 12, late_probe)):
            for visit in visits:
                play(world, brain, visit, inspections=options, learning=True)
            lines.append(f"  After {count} practice visits per mount: {probe(brain, check)}.")
        lines.append(f"  Familiar mounts at the end: {probe(brain, retained)}.")
        lines.append(f"  New mounts with agreeing cues: {probe(brain, agreeing)}.")
    return lines
