"""Learn whether and where to look when two apparent clues disagree."""

import random
from collections import Counter
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass

from brain import SpikingBrain
from experiments.scaffolding.action_memory import ActionMemory
from experiments.scaffolding.inspection import Inspection, InspectionPolicy
from experiments.scaffolding.planning import Observation, PlanningBrain, Transition
from experiments.scaffolding.sleep import SleepMemory

from .context_doors import DOOR, KEYS, OPEN
from .distractors import THRESHOLDS


VIEWS = ("look-left", "look-right", "look-rim")
INSPECTION_ACTIONS = (*VIEWS, *KEYS)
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


def shared_visit(world: PlaqueWorld, brain: SpikingBrain, visit: Visit, *, learn: bool,
                 random_policy: random.Random | None = None) -> tuple[bool, bool, bool]:
    cue = DOOR | world.scenery(visit) | world.view(visit)
    action = (random_policy.choice(INSPECTION_ACTIONS) if random_policy is not None
              else brain.choose(cue, INSPECTION_ACTIONS, learn=learn))
    inspected = action in VIEWS
    if inspected:
        cue = DOOR | world.scenery(visit) | world.view(visit, action)
        action = (random_policy.choice(KEYS) if random_policy is not None
                  else brain.choose(cue, KEYS, learn=learn))
    opened = action == world.keys[visit.door] and not visit.jammed
    if learn:
        brain.feedback((1.0 if opened else -1.0) - (INSPECTION_COST if inspected else 0.0), terminal=True)
    return opened, inspected, action is None


def frozen_shared(world: PlaqueWorld, brain: SpikingBrain, visits: list[Visit], seed: int,
                  *, random_policy: bool = False) -> Counter[str]:
    probe = deepcopy(brain)
    probe.rng.seed(seed)
    policy = random.Random(seed + 1000) if random_policy else None
    stats: Counter[str] = Counter()
    for visit in visits:
        opened, inspected, quiet = shared_visit(world, probe, visit, learn=False, random_policy=policy)
        label = "conflicting" if visit.conflicting else "agreeing"
        stats[f"{label}_trials"] += 1
        stats[f"{label}_opened"] += opened
        stats["inspections"] += inspected
        stats["quiet"] += quiet
    return stats


def play_shared(seed: int, trace: bool, *, brain: SpikingBrain | None = None,
                key_repetitions: int = 12, inspection_repetitions: int = 24) -> dict:
    """Learn inspection and key choices from visible scenes and terminal outcomes."""
    if key_repetitions < 1 or inspection_repetitions < 1:
        raise ValueError("practice repetitions must be positive")
    world = PlaqueWorld(seed)
    training = world.visits(key_repetitions, (False,)) + world.visits(inspection_repetitions, (False, True))
    probes = world.visits(8, (False, True))
    if brain is None:
        brain = SpikingBrain((INSPECTION_ACTIONS, KEYS), seed + 1000, plasticity="aversive")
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
    return ["Shared neural inspection; the original planner and inspection policy are separate controls.",
            *result["events"], f"Training ({result['training_trials']} visits): {dict(result['training'])}.",
            f"Frozen before {dict(result['before'])}; after {dict(result['after'])}; "
            f"remounted {dict(result['remounted'])}; random {dict(result['random'])}."]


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
