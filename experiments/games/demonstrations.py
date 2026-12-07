"""Evaluate shared neural learning after observation-only practice."""

import argparse
import random
from collections import Counter
from collections.abc import Callable
from copy import deepcopy

from brain import SpikingBrain
from . import dungeon, foraging, inspection
from .diagnostics import decision_trace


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
GATE_CUES = ((0, 0), (0, 1), (0, 2))
GATE_DISTRACTORS = tuple((0, index) for index in range(3, 9))
GATE_ACTIONS = tuple(f"gate:{index}" for index in range(len(GATE_CUES)))


def frozen_dungeon_shared(brain: SpikingBrain, start: dungeon.Scene, seed: int,
                          *, random_policy: bool = False, diagnostics: Callable[[dict], None] | None = None) -> Counter[str]:
    probe = deepcopy(brain)
    probe.rng.seed(seed + 1000)
    scenery, policy = random.Random(seed + 2000), random.Random(seed + 3000)
    stats: Counter[str] = Counter()
    for episode in range(PROBES):
        scene = start
        key_taken = False
        steps = [] if diagnostics is not None else None
        result = "timeout"
        for _ in range(10):
            cue = dungeon.shared_observation(scene, scenery, unfamiliar=True)
            action = policy.choice(dungeon.ACTIONS) if random_policy else probe.choose(cue, dungeon.ACTIONS, learn=False)
            if action is None:
                stats["quiet"] += 1
                result = "quiet"
                if steps is not None:
                    steps.append({**decision_trace(probe, dungeon.ACTIONS, cue, action,
                                                   random_policy=random_policy), "event": "quiet"})
                break
            scene, event = dungeon.step(scene, action, "red")
            if steps is not None:
                steps.append({**decision_trace(probe, dungeon.ACTIONS, cue, action,
                                               random_policy=random_policy), "event": event})
            key_taken |= event == "key_taken"
            if event == "treasure":
                stats["treasure"] += 1
                stats["key_then_treasure"] += key_taken
                result = "treasure"
                break
        if result == "timeout":
            stats["timeout"] += 1
        if diagnostics is not None:
            diagnostics({"episode": episode, "result": result, "steps": steps})
    stats["trials"] = PROBES
    return stats


def _action_observation(cue, action: str):
    return cue | {f"observed_action:{action}"}


def _outcome_observation(cue, action: str, outcome: str):
    return _action_observation(cue, action) | {f"observed_outcome:{outcome}"}


def play_dungeon_observation_shared(seed: int, clips: tuple[tuple[dungeon.Scene, tuple[str, ...]], ...],
                                    *, brain: SpikingBrain | None = None, repeats: int = DEMONSTRATIONS,
                                    trace: bool = False, diagnostics: Callable[[dict], None] | None = None) -> dict:
    """Present watched action and outcome observations without motor credit."""
    if repeats < 1:
        raise ValueError("repeats must be positive")
    if brain is None:
        brain = SpikingBrain((dungeon.ACTIONS,), seed + 1000, plasticity="aversive", recurrent_context=True)
    brain.register_action_group(dungeon.ACTIONS)
    nodes = len(brain.lattice.nodes)
    before = {name: frozen_dungeon_shared(brain, start, seed) for name, start in
              (("courtyard", COURTYARD), ("hallway", HALLWAY))}
    random_baseline = {name: frozen_dungeon_shared(brain, start, seed, random_policy=True) for name, start in
                       (("courtyard", COURTYARD), ("hallway", HALLWAY))}
    scenery = random.Random(seed)
    observed = successes = 0
    events = []
    for repetition in range(repeats):
        for clip, (start, actions) in enumerate(clips):
            scene = start
            event = ""
            steps = [] if diagnostics is not None else None
            for action in actions:
                cue = dungeon.shared_observation(scene, scenery, unfamiliar=False)
                action_observation = _action_observation(cue, action)
                brain.sense(action_observation, dungeon.ACTIONS, learn=True)
                scene, event = dungeon.step(scene, action, "red")
                outcome_observation = _outcome_observation(cue, action, event)
                brain.sense(outcome_observation, dungeon.ACTIONS, learn=True)
                observed += 1
                if steps is not None:
                    steps.append({"observation": sorted(cue), "action": action, "event": event,
                                  "action_sensation": sorted(action_observation),
                                  "outcome_sensation": sorted(outcome_observation)})
                if trace and len(events) < 6:
                    events.append(f"Observed {action} -> {event}.")
                if event == "treasure":
                    break
            successes += event == "treasure"
            if diagnostics is not None:
                diagnostics({"repetition": repetition, "clip": clip, "terminal_outcome": event,
                             "steps": steps, "sensory_observations": 2 * len(steps)})
        brain.sleep()
    after = {name: frozen_dungeon_shared(brain, start, seed) for name, start in
             (("courtyard", COURTYARD), ("hallway", HALLWAY))}
    return {"before": before, "random": random_baseline, "after": after,
            "observed_actions": observed, "successful_clips": successes,
            "nodes_before": nodes, "nodes_after": len(brain.lattice.nodes), "events": events}


def run_dungeon_shared(seed: int, trace: bool) -> list[str]:
    lines = ["Shared neural observer; watched action clips are external demonstrations, not neural planning."]
    for name, clips in DUNGEON_DEMOS.items():
        result = play_dungeon_observation_shared(seed, clips, trace=trace)
        lines.extend(result["events"])
        lines.append(f"{name}: frozen {dict(result['after']['courtyard'])} courtyard, "
                     f"{dict(result['after']['hallway'])} hallway; "
                     f"untrained {dict(result['before']['courtyard'])}, "
                     f"random {dict(result['random']['courtyard'])}; "
                     f"{result['observed_actions']} watched actions, {result['successful_clips']} successful clips.")
    return lines


def patch_cue(species: int, rng: random.Random, *, unfamiliar: bool) -> frozenset[str]:
    return foraging.SPECIES[species] | {
        f"weather:{rng.randrange(6)}", f"site:{rng.randrange(8) + 8 * unfamiliar}",
    }


def play_foraging_observation_shared(seed: int, *, biased: bool = False,
                                     brain: SpikingBrain | None = None, repeats: int = PROBES,
                                     trace: bool = False) -> dict:
    """Present a forager's actions and visible outcomes without motor credit."""
    if repeats < 1:
        raise ValueError("repeats must be positive")
    if brain is None:
        brain = SpikingBrain((foraging.FORAGE_ACTIONS,), seed + 1000, plasticity="aversive", recurrent_context=True)
    brain.register_action_group(foraging.FORAGE_ACTIONS)
    nodes = len(brain.lattice.nodes)
    safe = seed % len(foraging.SPECIES)
    tempting = (safe + 1) % len(foraging.SPECIES)
    before = foraging.frozen_shared(brain, safe, seed + 2000)
    random_baseline = foraging.frozen_shared(brain, safe, seed + 2000, random_policy=True)
    scenery, actor = random.Random(seed), random.Random(seed + 1000)
    order = [species for species in range(len(foraging.SPECIES)) for _ in range(repeats)]
    scenery.shuffle(order)
    meals = toxic = 0
    events = []
    for index, species in enumerate(order, 1):
        cue = patch_cue(species, scenery, unfamiliar=False)
        error_rate = 0.8 if biased and species == tempting else 0.25
        eats = species == safe or actor.random() < error_rate
        action = "eat" if eats else "ignore"
        event = ("energy_up" if species == safe else "sick") if eats else "ignored"
        meals += eats
        toxic += eats and species != safe
        if trace and len(events) < 3:
            events.append(f"Observed {sorted(cue)} -> {action} -> {event}.")
        action_observation = _action_observation(cue, action)
        brain.sense(action_observation, foraging.FORAGE_ACTIONS, learn=True)
        brain.sense(_outcome_observation(cue, action, event), foraging.FORAGE_ACTIONS, learn=True)
        if index % 16 == 0:
            brain.sleep()
    brain.sleep()
    return {"before": before, "after": foraging.frozen_shared(brain, safe, seed + 2000),
            "random": random_baseline, "demonstrations": len(order), "meals": meals, "toxic_meals": toxic,
            "nodes_before": nodes, "nodes_after": len(brain.lattice.nodes), "events": events}


def run_foraging_shared(seed: int, trace: bool) -> list[str]:
    lines = ["Shared neural observer; externally scheduled actions and outcomes are sensory experience."]
    for biased in (False, True):
        result = play_foraging_observation_shared(seed, biased=biased, trace=trace)
        lines.extend(result["events"])
        lines.append(f"{'Biased demonstrator' if biased else 'Occasional errors'}: "
                     f"frozen {dict(result['after'])}, before {dict(result['before'])}, "
                     f"random {dict(result['random'])}; "
                     f"{result['toxic_meals']}/{result['meals']} watched meals were toxic.")
    return lines


def play_inspection_observation_shared(seed: int, *, brain: SpikingBrain | None = None,
                                       repetitions: int = 12, trace: bool = False) -> dict:
    """Observe exploratory inspections and their terminal environmental outcomes."""
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    world = inspection.PlaqueWorld(seed)
    training = world.visits(repetitions, (False, True))
    probes = world.visits(8, (False, True))
    if brain is None:
        brain = SpikingBrain((inspection.INSPECTION_ACTIONS, inspection.KEYS), seed + 1000,
                             plasticity="aversive", recurrent_context=True)
    brain.register_action_group(inspection.INSPECTION_ACTIONS)
    brain.register_action_group(inspection.KEYS)
    nodes = len(brain.lattice.nodes)
    before = inspection.frozen_shared(world, brain, probes, seed + 2000)
    random_baseline = inspection.frozen_shared(world, brain, probes, seed + 2000, random_policy=True)
    actor = random.Random(seed + 1000)
    events = []
    opened = looked = 0
    for visit_index, visit in enumerate(training, 1):
        cue = inspection.DOOR | world.scenery(visit) | world.view(visit)
        action = actor.choice(inspection.INSPECTION_ACTIONS)
        actions = [(cue, inspection.INSPECTION_ACTIONS, action)]
        inspected = action in inspection.VIEWS
        if inspected:
            cue = inspection.DOOR | world.scenery(visit) | world.view(visit, action)
            action = actor.choice(inspection.KEYS)
            actions.append((cue, inspection.KEYS, action))
        success = action == world.keys[visit.door] and not visit.jammed
        outcome = "opened" if success else "locked"
        opened += success
        looked += inspected
        for action_cue, menu, observed_action in actions:
            brain.sense(_action_observation(action_cue, observed_action), menu, learn=True)
        action_cue, menu, observed_action = actions[-1]
        brain.sense(_outcome_observation(action_cue, observed_action, outcome), menu, learn=True)
        if len(events) < 3 and trace:
            events.append(f"Observed {' then '.join(item[2] for item in actions)} -> {outcome}.")
        if visit_index % 16 == 0:
            brain.sleep()
    brain.sleep()
    after = inspection.frozen_shared(world, brain, probes, seed + 2000)
    no_sigil = inspection.frozen_shared(world, brain, probes, seed + 2000, ablate_sigil=True)
    world.remount_arch()
    remounted = inspection.frozen_shared(world, brain, probes, seed + 2000)
    return {"before": before, "after": after, "no_sigil": no_sigil, "remounted": remounted,
            "random": random_baseline, "demonstrations": len(training),
            "opened": opened, "looked": looked, "events": events,
            "nodes_before": nodes, "nodes_after": len(brain.lattice.nodes)}


def run_inspection_shared(seed: int, trace: bool) -> list[str]:
    result = play_inspection_observation_shared(seed, trace=trace)
    return ["Shared neural observer; the demonstrator chooses views and keys at random.", *result["events"],
            f"Observed {result['demonstrations']} visits: {result['opened']} opened, {result['looked']} inspected.",
            f"Frozen before {dict(result['before'])}; after {dict(result['after'])}; "
            f"no sigil {dict(result['no_sigil'])}; remounted {dict(result['remounted'])}; "
            f"random {dict(result['random'])}; nodes {result['nodes_after']}."]


def play_three_gates_shared(seed: int, *, brain: SpikingBrain | None = None,
                            coverage: int = 2, repeats: int = 24,
                            trace: bool = False) -> dict:
    """Present externally scheduled failed attempts as sensory observations."""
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
        brain = SpikingBrain((GATE_ACTIONS,), seed + 1000, plasticity="aversive", recurrent_context=True)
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
            observation = cue(category, distractor)
            action = GATE_ACTIONS[gate]
            brain.sense(_action_observation(observation, action), GATE_ACTIONS, learn=True)
            brain.sense(_outcome_observation(observation, action, "rejected"), GATE_ACTIONS, learn=True)
            if trace and index < 3:
                events.append(f"Observed cue {category}, {GATE_ACTIONS[gate]} rejected.")
            if (index + 1) % 16 == 0:
                brain.sleep()
        brain.sleep()
    return {"before": before, "after": frozen(), "random": random_baseline,
            "lessons": len(lessons) if coverage else 0, "nodes_before": nodes,
            "nodes_after": len(brain.lattice.nodes), "events": events}


def run_three_gates_shared(seed: int, trace: bool) -> list[str]:
    lines = ["Shared neural observer; failed attempts are sensory experience without motor credit."]
    for label, coverage in (
        ("Untrained", 0),
        ("Watch one wrong gate per cue", 1),
        ("Watch both wrong gates per cue", 2),
    ):
        result = play_three_gates_shared(seed, coverage=coverage, trace=trace)
        lines.extend(result["events"])
        lines.append(f"{label}: {dict(result['after'])}; before {dict(result['before'])}; "
                     f"random {dict(result['random'])}; nodes {result['nodes_after']}.")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    games = {
        "dungeon": run_dungeon_shared, "dungeon-shared": run_dungeon_shared,
        "foraging": run_foraging_shared, "foraging-shared": run_foraging_shared,
        "inspection": run_inspection_shared, "inspection-shared": run_inspection_shared,
        "three-gates": run_three_gates_shared, "three-gates-shared": run_three_gates_shared,
    }
    parser.add_argument("game", choices=(*games, "all"))
    parser.add_argument("--seeds", type=int, nargs="+", default=(17,))
    parser.add_argument("--trace", action="store_true", help="show one planned route or forecast")
    args = parser.parse_args()
    selected = ({name: run for name, run in games.items() if not name.endswith("-shared")}
                if args.game == "all" else {args.game: games[args.game]})
    for name, run in selected.items():
        for seed in args.seeds:
            print(f"\n{name} · seed {seed}", flush=True)
            print("\n".join(run(seed, args.trace)), flush=True)


if __name__ == "__main__":
    main()
