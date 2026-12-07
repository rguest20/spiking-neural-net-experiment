"""Evaluate the existing game scaffolding after observation-only practice."""

import argparse
import random
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass, replace

from brain import MotorController, SpikingBrain, SpikingLattice, SpikingNode
from experiments.fixed_lifetime import CHANNELS
from experiments.fixed_sensory_budget import FixedSensoryBrain
from experiments.scaffolding.action_memory import ActionMemory
from experiments.scaffolding.inspection import Inspection, InspectionPolicy
from experiments.scaffolding.planning import Observation, PlanningBrain, Transition
from experiments.scaffolding.sleep import SleepMemory
from . import dungeon, foraging, inspection


COURTYARD = dungeon.Scene()
HALLWAY = dungeon.Scene("hallway", "red")
GET_KEY = ("take", "east")
OPEN_VAULT = ("take", "unlock", "east", "open")
DUNGEON_DEMOS = {
    "Full route": ((COURTYARD, GET_KEY + OPEN_VAULT),),
    "Hallway only": ((HALLWAY, OPEN_VAULT),),
    "Separate key and vault clips": ((HALLWAY, OPEN_VAULT), (COURTYARD, GET_KEY)),
}
DEMONSTRATIONS = 6
PROBES = 30
WATCHED_ROUTE_THRESHOLDS = tuple(6.2 + 0.2 * tier for tier in range(22))
GATE_CUES = ((0, 0), (0, 1), (0, 2))
GATE_DISTRACTORS = tuple((0, index) for index in range(3, 9))
GATE_ACTIONS = tuple(f"gate:{index}" for index in range(len(GATE_CUES)))


def dungeon_observer(
    seed: int, clips: tuple[tuple[dungeon.Scene, tuple[str, ...]], ...],
    *, thresholds: tuple[float, ...] = WATCHED_ROUTE_THRESHOLDS,
) -> PlanningBrain:
    memory = ActionMemory(dungeon.ACTIONS, memory_factory=lambda: SleepMemory(thresholds=thresholds))
    scenery = random.Random(seed)
    for _ in range(DEMONSTRATIONS):
        for start, actions in clips:
            scene = start
            for action in actions:
                cue = dungeon.observe(scene, scenery, unfamiliar=False)
                scene, event = dungeon.step(scene, action, "red")
                memory.observe(cue.state | cue.extra, action, Transition(scene.features(), event).encode())
    observer = PlanningBrain(memory, "treasure", seed + 1000, mode="frozen")
    observer.sleep()
    return observer


def dungeon_probe(
    observer: PlanningBrain, start: dungeon.Scene, seed: int,
) -> tuple[Counter[str], tuple[str, ...]]:
    scenery = random.Random(seed + 2000)
    scores: Counter[str] = Counter()
    sample: tuple[str, ...] = ()
    for trial in range(PROBES):
        observer.start_episode()
        scene = start
        path = []
        key_taken = False
        for _ in range(10):
            cue = dungeon.observe(scene, scenery, unfamiliar=True)
            decision = observer.decide(cue)
            if decision is None or decision.source != "planned":
                scores["no_plan"] += 1
                break
            path.append(decision.action)
            scene, event = dungeon.step(scene, decision.action, "red")
            key_taken |= event == "key_taken"
            if event == "treasure":
                scores["treasure"] += 1
                scores["key_then_treasure"] += key_taken
                break
        if trial == 0:
            sample = tuple(path)
    return scores, sample


def run_dungeon(seed: int, trace: bool) -> list[str]:
    lines = ["Zero self-practice episodes. Each clip repeated six times, then sleep."]
    conditions = [(label, clips, WATCHED_ROUTE_THRESHOLDS) for label, clips in DUNGEON_DEMOS.items()]
    conditions.insert(0, ("Full route, original thresholds", DUNGEON_DEMOS["Full route"],
                          dungeon.TRANSITION_THRESHOLDS))
    for label, clips, thresholds in conditions:
        observer = dungeon_observer(seed, clips, thresholds=thresholds)
        hallway, short = dungeon_probe(observer, HALLWAY, seed)
        courtyard, long = dungeon_probe(observer, COURTYARD, seed)
        lines.append(f"{label}: hallway with key {hallway['treasure']}/{PROBES}; "
                     f"courtyard empty-handed {courtyard['treasure']}/{PROBES}; "
                     f"key pickup followed by treasure {courtyard['key_then_treasure']}/{PROBES}.")
        if trace:
            for name, path in (("Hallway", short), ("Courtyard", long)):
                lines.append(f"  {name} plan: " + (" → ".join(path) if path else "no plan"))
    return lines


def patch_cue(species: int, rng: random.Random, *, unfamiliar: bool) -> frozenset[str]:
    return foraging.SPECIES[species] | {
        f"weather:{rng.randrange(6)}", f"site:{rng.randrange(8) + 8 * unfamiliar}",
    }


def run_foraging(seed: int, trace: bool) -> list[str]:
    safe = seed % len(foraging.SPECIES)
    tempting = (safe + 1) % len(foraging.SPECIES)
    lines = ["Zero self-practice patches. The season stays fixed while the observer is tested."]
    for biased in (False, True):
        scenery = random.Random(seed)
        actor = random.Random(seed + 1000)
        order = [species for species in range(len(foraging.SPECIES)) for _ in range(PROBES)]
        scenery.shuffle(order)
        outcome_memory = SleepMemory(similarity=0.42)
        action_memory = SleepMemory(similarity=0.42)
        toxic = meals = 0
        for species in order:
            cue = patch_cue(species, scenery, unfamiliar=False)
            error_rate = 0.8 if biased and species == tempting else 0.25
            eats = species == safe or actor.random() < error_rate
            action_memory.observe(cue, "eat" if eats else "ignore")
            if eats:
                outcome_memory.observe(cue, "energy_up" if species == safe else "sick")
                meals += 1
                toxic += species != safe
        outcome_memory.sleep()
        action_memory.sleep()
        label = "Biased demonstrator" if biased else "Occasionally mistaken demonstrator"
        lines.append(f"{label}: {toxic} toxic meals out of {meals} demonstrations of eating.")
        probe_rng = random.Random(seed + 2000)
        probes = [(species, patch_cue(species, probe_rng, unfamiliar=True)) for species in order]
        for name, memory, signal in (("Observe outcomes", outcome_memory, "energy_up"),
                                     ("Copy demonstrated actions", action_memory, "eat")):
            stats: Counter[str] = Counter()
            for species, cue in probes:
                prediction = memory.recall(cue).prediction
                if prediction == {signal}:
                    stats["safe" if species == safe else "toxic"] += 1
                stats["quiet"] += not prediction
            lines.append(f"  {name}: {stats['safe']}/{PROBES} safe eats, "
                         f"{stats['toxic']}/{2 * PROBES} toxic eats, {stats['quiet']} quiet forecasts.")
            if trace:
                sample = next(cue for species, cue in probes if species == tempting)
                lines.append(f"    Forecast on the tempting species: {sorted(memory.recall(sample).prediction)}.")
    return lines


@dataclass(frozen=True)
class WatchedInspection:
    scenery: frozenset[str]
    planned: bool
    view: str | None
    opened: bool


def inspection_demonstrations(
    world: inspection.PlaqueWorld, guide: PlanningBrain, rng: random.Random,
) -> list[WatchedInspection]:
    samples = []
    views = (None, *inspection.VIEWS)
    for visit in world.visits(48, (True,)):
        guide.start_episode()
        guide.sense_context(world.view(visit))
        before = Observation(inspection.DOOR, world.scenery(visit))
        direct = guide.decide(before)
        assert direct is not None
        view = rng.choice(views)
        decision = direct
        if view is not None:
            guide.sense_context(world.view(visit, view))
            decision = guide.decide(before)
            assert decision is not None
        samples.append(WatchedInspection(before.extra, direct.source == "planned", view,
                                         decision.action == world.keys[visit.door]))
    return samples


def shuffle_inspection_outcomes(samples: list[WatchedInspection], rng: random.Random) -> list[WatchedInspection]:
    groups: dict[tuple[frozenset[str], bool], list[int]] = defaultdict(list)
    for index, sample in enumerate(samples):
        groups[sample.scenery, sample.planned].append(index)
    shuffled = samples.copy()
    for indexes in groups.values():
        outcomes = [samples[index].opened for index in indexes]
        rng.shuffle(outcomes)
        for index, opened in zip(indexes, outcomes, strict=True):
            shuffled[index] = replace(samples[index], opened=opened)
    return shuffled


def run_inspection(seed: int, trace: bool) -> list[str]:
    world = inspection.PlaqueWorld(seed)
    memory = ActionMemory(inspection.KEYS, memory_factory=lambda: SleepMemory(thresholds=inspection.THRESHOLDS))
    for visit in world.visits(16, (False,)):
        cue = inspection.DOOR | world.scenery(visit) | world.view(visit)
        for key in inspection.KEYS:
            outcome = inspection.OPENED if key == world.keys[visit.door] else inspection.LOCKED
            memory.observe(cue, key, outcome.encode())
    memory.sleep()
    guide = PlanningBrain(memory, "opened", seed + 1000, mode="frozen", retain_context=True)
    samples = inspection_demonstrations(world, guide, random.Random(seed + 2000))
    shuffled = shuffle_inspection_outcomes(samples, random.Random(seed + 3000))
    probes = world.visits(24, (True,))
    options = tuple(Inspection(view, inspection.INSPECTION_COST) for view in inspection.VIEWS)
    lines = [f"Zero self-practice visits. The demonstrator opened {sum(sample.opened for sample in samples)}/"
             f"{len(samples)} conflicting plaques."]
    for label, observations in (("Observed inspection outcomes", samples), ("Shuffled outcomes", shuffled)):
        policy = InspectionPolicy(history=None, recheck=False)
        for sample in observations:
            policy.observe_demonstration(sample.scenery, sample.planned, sample.view, sample.opened)
        observer = PlanningBrain(memory, "opened", seed + 4000, mode="frozen", retain_context=True, inspection=policy)
        opened = looked = useful = 0
        for index, visit in enumerate(probes):
            move = inspection.play(world, observer, visit, inspections=options)
            opened += move.opened
            looked += move.inspection is not None
            useful += move.inspection == world.layouts[visit.frame][0]
            if trace and index < 2:
                lines.append(f"  {label}: {inspection.FRAMES[visit.frame]} → {move.inspection or 'direct'} "
                             f"→ {'opened' if move.opened else 'locked'}.")
        net = opened - inspection.INSPECTION_COST * looked
        lines.append(f"{label}: {opened}/{len(probes)} opened, {useful}/{len(probes)} helpful views, "
                     f"{looked} inspections, net score {net:.1f}.")
    return lines


def three_gate_observer(seed: int) -> MotorController:
    relays = tuple((1, index) for index in range(len(GATE_CUES)))
    motors = tuple((2, index) for index in range(len(GATE_CUES)))
    nodes = {motor: SpikingNode((), threshold=0.04) for motor in motors}
    for cue, relay in zip(GATE_CUES, relays, strict=True):
        nodes[cue] = SpikingNode((relay,))
        nodes[cue].forge_link(relay, 1.0, plastic=False)
        nodes[relay] = SpikingNode(motors)
        for motor in motors:
            nodes[relay].forge_link(motor, 0.3)
    for distractor in GATE_DISTRACTORS:
        nodes[distractor] = SpikingNode(relays)
        for relay in relays:
            nodes[distractor].forge_link(relay, 0.1, plastic=False)
    return MotorController(SpikingLattice(nodes=nodes, sparse=True), motors, random.Random(seed))


def run_three_gates(seed: int, trace: bool) -> list[str]:
    world = random.Random(seed)
    gates = list(range(len(GATE_CUES)))
    winners = world.sample(gates, len(gates))
    failures = [world.sample([gate for gate in gates if gate != winner], 2) for winner in winners]
    lessons = [(index, attempt, world.choice(GATE_DISTRACTORS[:3]))
               for attempt in range(24) for index in range(len(GATE_CUES))]
    probes = [(index, world.choice(GATE_DISTRACTORS[3:]))
              for index in range(len(GATE_CUES)) for _ in range(PROBES)]
    lines = [f"Three choices per cue. {len(lessons)} failed demonstrations per trained condition."]
    for label, coverage, imitate in (
        ("Untrained", 0, False),
        ("Watch one wrong gate per cue", 1, False),
        ("Watch both wrong gates per cue", 2, False),
        ("Imitate both wrong gates", 2, True),
    ):
        brain = three_gate_observer(seed + 1000)
        if coverage:
            for cue, attempt, distractor in lessons:
                action = failures[cue][attempt % coverage]
                accepted = action == winners[cue]
                brain.reset()
                brain.watch({GATE_CUES[cue], distractor}, action)
                brain.feedback(1.0 if imitate or accepted else -1.0)
        correct = repeated_failure = 0
        for cue, distractor in probes:
            brain.reset()
            action = brain.act({GATE_CUES[cue], distractor}, learning=False)
            correct += action == winners[cue]
            repeated_failure += action in failures[cue][:coverage]
        if trace and coverage:
            for index, rejected in enumerate(failures):
                gates_shown = ", ".join(str(gate + 1) for gate in rejected[:coverage])
                lines.append(f"  Cue {index + 1} demonstrated rejections at {gates_shown}.")
        lines.append(f"{label}: {correct}/{len(probes)} correct, "
                     f"{repeated_failure}/{len(probes)} choices repeated a witnessed failure.")
    return lines


def play_three_gates_shared(seed: int, *, brain: SpikingBrain | None = None,
                            coverage: int = 2, imitate: bool = False, repeats: int = 24,
                            trace: bool = False) -> dict:
    """Observe failed attempts using the existing shared-brain credit interface."""
    if coverage not in (0, 1, 2) or repeats < 1:
        raise ValueError("coverage must be 0, 1 or 2 and repeats must be positive")
    world = random.Random(seed)
    gates = list(range(len(GATE_CUES)))
    winners = world.sample(gates, len(gates))
    failures = [world.sample([gate for gate in gates if gate != winner], 2) for winner in winners]
    lessons = [(index, attempt, world.choice(GATE_DISTRACTORS[:3]))
               for attempt in range(repeats) for index in range(len(GATE_CUES))]
    probes = [(index, world.choice(GATE_DISTRACTORS[3:]))
              for index in range(len(GATE_CUES)) for _ in range(PROBES)]
    if brain is None:
        brain = FixedSensoryBrain((GATE_ACTIONS,), seed + 1000, channels=CHANNELS, plasticity="aversive")
    brain.register_action_group(GATE_ACTIONS)

    def cue(index, distractor):
        return frozenset((f"cue:{index}", f"mark:{distractor[1]}"))

    def frozen(*, random_policy=False):
        probe = deepcopy(brain)
        probe.rng.seed(seed + 2000)
        policy = random.Random(seed + 3000)
        stats = Counter()
        for index, distractor in probes:
            action = (policy.choice(GATE_ACTIONS) if random_policy
                      else probe.choose(cue(index, distractor), GATE_ACTIONS, learn=False))
            stats["trials"] += 1
            stats["correct"] += action == GATE_ACTIONS[winners[index]]
            stats["witnessed_failure"] += action in {
                GATE_ACTIONS[gate] for gate in failures[index][:coverage]
            }
            stats["quiet"] += action is None
        return stats

    before = frozen()
    random_baseline = frozen(random_policy=True)
    nodes = len(brain.lattice.nodes)
    events = []
    if coverage:
        for index, (category, attempt, distractor) in enumerate(lessons):
            gate = failures[category][attempt % coverage]
            brain.observe_move(cue(category, distractor), GATE_ACTIONS, GATE_ACTIONS[gate], "rejected",
                               1.0 if imitate else -1.0, learn=True)
            if trace and index < 3:
                events.append(f"Observed cue {category}, {GATE_ACTIONS[gate]} rejected.")
            if (index + 1) % 16 == 0:
                brain.sleep()
        brain.sleep()
    return {"before": before, "after": frozen(), "random": random_baseline,
            "lessons": len(lessons) if coverage else 0, "nodes_before": nodes,
            "nodes_after": len(brain.lattice.nodes), "events": events}


def run_three_gates_shared(seed: int, trace: bool) -> list[str]:
    lines = ["Shared neural observer; imitation is an externally supervised control."]
    for label, coverage, imitate in (
        ("Untrained", 0, False),
        ("Watch one wrong gate per cue", 1, False),
        ("Watch both wrong gates per cue", 2, False),
        ("Imitate both wrong gates", 2, True),
    ):
        result = play_three_gates_shared(seed, coverage=coverage, imitate=imitate, trace=trace)
        lines.extend(result["events"])
        lines.append(f"{label}: {dict(result['after'])}; before {dict(result['before'])}; "
                     f"random {dict(result['random'])}; nodes {result['nodes_after']}.")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    games = {"dungeon": run_dungeon, "foraging": run_foraging, "inspection": run_inspection,
             "three-gates": run_three_gates, "three-gates-shared": run_three_gates_shared}
    parser.add_argument("game", choices=(*games, "all"))
    parser.add_argument("--seeds", type=int, nargs="+", default=(17,))
    parser.add_argument("--trace", action="store_true", help="show one planned route or forecast")
    args = parser.parse_args()
    selected = games if args.game == "all" else {args.game: games[args.game]}
    for name, run in selected.items():
        for seed in args.seeds:
            print(f"\n{name} · seed {seed}", flush=True)
            print("\n".join(run(seed, args.trace)), flush=True)


if __name__ == "__main__":
    main()
