"""Find a fresh prize by completing the remembered pattern of its cup."""

import random
from collections import Counter
from copy import deepcopy

from brain import SpikingBrain
from experiments.scaffolding.sleep import SleepMemory


CALIBRATED_THRESHOLDS = (0.75, 1.05, 1.30, 1.55, 1.80, 2.05, 2.30, 2.55, 2.80)
READOUTS = (
    ("Prize cup only, default tiers", False, False),
    ("Prize cup only, calibrated tiers", False, True),
    ("All cups, default tiers", True, False),
    ("All cups, calibrated tiers", True, True),
)
CUPS = ("cup:0", "cup:1", "cup:2")
CONDITIONS = ((3, 0), (2, 0), (3, 4), (2, 4))


def scene(world: random.Random, visible_count: int, shared_count: int):
    unique_count = 6 - shared_count
    marks = [f"mark:{mark}" for mark in world.sample(range(60), shared_count + 3 * unique_count)]
    shared = frozenset(marks[:shared_count])
    patterns = [shared | frozenset(marks[offset:offset + unique_count])
                for offset in range(shared_count, len(marks), unique_count)]
    prize = world.randrange(3)
    partials = [frozenset(world.sample(sorted(pattern), visible_count)) | {f"clutter:{world.randrange(10)}"}
                for pattern in patterns]
    return patterns, partials, prize


def shared_round(brain: SpikingBrain, world: random.Random, visible_count: int, shared_count: int, *,
                 learn: bool, random_policy: random.Random | None = None) -> tuple[bool, bool]:
    if brain.recurrent_context:
        brain.lattice.reset_activity()
    patterns, partials, prize = scene(world, visible_count, shared_count)
    peek = patterns[prize] | {"prize_here"}
    brain.controllers[CUPS]._sense(brain._encode(peek, CUPS, grow=learn), learning=learn)
    cue = frozenset(f"slot:{slot}:{mark}" for slot, partial in enumerate(partials) for mark in partial)
    action = random_policy.choice(CUPS) if random_policy is not None else brain.choose(cue, CUPS, learn=learn)
    won = action == CUPS[prize]
    if learn:
        brain.feedback(1.0 if won else -1.0, terminal=True)
    return won, action is None


def frozen_shared(brain: SpikingBrain, seed: int, *, rounds: int = 20,
                  random_policy: bool = False) -> dict[tuple[int, int], Counter[str]]:
    if rounds < 1:
        raise ValueError("rounds must be positive")
    probe = deepcopy(brain)
    probe.rng.seed(seed)
    world = random.Random(seed + 1000)
    policy = random.Random(seed + 2000) if random_policy else None
    results = {}
    for visible, shared in CONDITIONS:
        stats: Counter[str] = Counter()
        for _ in range(rounds):
            won, quiet = shared_round(probe, world, visible, shared, learn=False, random_policy=policy)
            stats["wins"] += won
            stats["quiet"] += quiet
            stats["trials"] += 1
        results[visible, shared] = stats
    return results


def play_shared(seed: int, trace: bool, *, brain: SpikingBrain | None = None, rounds: int = 20) -> dict:
    """Train on peek and cup observations without an external matching operation."""
    if rounds < 1:
        raise ValueError("rounds must be positive")
    if brain is None:
        brain = SpikingBrain((CUPS,), seed + 1000, plasticity="aversive")
    brain.register_action_group(CUPS)
    before = frozen_shared(brain, seed + 3000)
    random_baseline = frozen_shared(brain, seed + 3000, random_policy=True)
    world = random.Random(seed)
    training = {}
    events = []
    count = 0
    for visible, shared in CONDITIONS:
        stats: Counter[str] = Counter()
        for index in range(rounds):
            won, quiet = shared_round(brain, world, visible, shared, learn=True)
            stats["wins"] += won
            stats["quiet"] += quiet
            stats["trials"] += 1
            count += 1
            if trace and index < 2:
                events.append(f"{visible} visible, {shared} shared: "
                              f"{'prize' if won else 'no prize'}{' (quiet)' if quiet else ''}")
            if count % 16 == 0:
                brain.sleep()
        training[visible, shared] = stats
    return {"before": before, "random": random_baseline, "training": training,
            "after": frozen_shared(brain, seed + 3000), "events": events}


def run_shared(seed: int, trace: bool) -> list[str]:
    result = play_shared(seed, trace)
    lines = ["Shared neural shell game; prototype pattern completion is a separate control.", *result["events"]]
    for condition in CONDITIONS:
        lines.append(f"{condition[0]} visible, {condition[1]} shared: "
                     f"training {dict(result['training'][condition])}; "
                     f"frozen before {dict(result['before'][condition])}, "
                     f"after {dict(result['after'][condition])}, random {dict(result['random'][condition])}.")
    return lines


def run(seed: int, trace: bool) -> list[str]:
    world = random.Random(seed)
    policy = random.Random(seed + 1000)
    lines = []
    for visible_count, shared_count in CONDITIONS:
        scores: dict[str, Counter[str]] = {name: Counter() for name, _, _ in READOUTS}
        random_wins = 0
        for turn in range(60):
            # Every round has new markings and an independently drawn prize location.
            patterns, partials, prize = scene(world, visible_count, shared_count)
            guess = policy.randrange(3)
            random_wins += guess == prize
            for name, all_cups, calibrated in READOUTS:
                memory = SleepMemory(thresholds=CALIBRATED_THRESHOLDS) if calibrated else SleepMemory()
                memory.observe(patterns[prize] | {"prize_here"}, "prize_seen")
                if all_cups:
                    for slot, pattern in enumerate(patterns):
                        if slot != prize:
                            memory.observe(pattern, "empty_cup")
                memory.sleep()

                candidates = [slot for slot, partial in enumerate(partials)
                              if "prize_here" in memory.recall(partial).completion]
                direct = len(candidates) == 1
                choice = candidates[0] if direct else guess
                score = scores[name]
                score["direct"] += direct
                score["wrong_direct"] += direct and choice != prize
                score["silent"] += not candidates
                score["ambiguous"] += len(candidates) > 1
                score["wins"] += choice == prize
                if trace and turn < 2:
                    lines.append(f"{visible_count} visible, {shared_count} shared, {name} "
                                 f"→ recall {candidates} → choose {choice} → prize at {prize}")
        lines.append(f"{visible_count}/6 marks visible, {shared_count} shared among cups. "
                     f"Random choice: {random_wins}/60 prizes.")
        for name, score in scores.items():
            lines.append(f"  {name}: {score['wins']}/60 prizes, {score['direct']}/60 direct "
                         f"({score['wrong_direct']} wrong), {score['ambiguous']} ambiguous, {score['silent']} quiet.")
    return lines
