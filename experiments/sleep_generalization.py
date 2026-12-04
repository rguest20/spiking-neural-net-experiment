"""Consolidate variable face-like layouts and predict their later sensory events."""

import argparse
import json
import random
from collections import Counter
from itertools import combinations

from .scaffolding.sleep import SleepMemory


Landmark = tuple[str, int, int]
FEATURES: tuple[Landmark, ...] = (("eye", -8, -8), ("eye", 8, -8), ("nose", 0, 0), ("mouth", 0, 8))
LAYOUTS = ((0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0))
EVENTS = ("bell", "chime", "click", "whistle")
SEEDS = (11, 22, 33)


def layout(index: int) -> tuple[Landmark, ...]:
    parts = (("brow", -16), ("cheek", 0), ("chin", 16))
    distinctive = tuple((part, 8 if side else -8, height) for (part, height), side in zip(parts, LAYOUTS[index], strict=True))
    return (*FEATURES, *distinctive)


def encode(landmarks: tuple[Landmark, ...]) -> frozenset[str]:
    return frozenset(f"{part}@{(x + 4) // 8},{(y + 4) // 8}" for part, x, y in landmarks)


def example(
    index: int, rng: random.Random, *, probe: bool, occluded: bool = False, displaced: bool = False,
) -> frozenset[str]:
    shift = rng.choice((-2, 2)) if probe else rng.randint(-1, 1)
    points = [(part, x + shift + rng.randint(-1, 1), y + rng.randint(-1, 1)) for part, x, y in layout(index)]
    if occluded:
        points.pop(rng.randrange(len(FEATURES), len(points)))
    if displaced:
        index = rng.randrange(len(FEATURES), len(points))
        part, x, y = points[index]
        points[index] = (part, x + (8 if x > 0 else -8), y)
    for _ in range(2):
        points.append(("glint", 8 * rng.randint(-4, 4), 8 * rng.randint(-4, 4)))
    return encode(tuple(points))


def train(seed: int, episodes: int):
    rng = random.Random(seed)
    order = list(range(len(LAYOUTS))) * episodes
    rng.shuffle(order)
    wake = [(example(index, rng, probe=False), EVENTS[index] if rng.random() > 0.2 else "static")
            for index in order]
    broken_order = [following for _, following in wake]
    rng.shuffle(broken_order)
    consolidated, shuffled = SleepMemory(), SleepMemory()
    midpoint = len(wake) // 2
    for index, (cue, following) in enumerate(wake, start=1):
        consolidated.observe(cue, following)
        shuffled.observe(cue, broken_order[index - 1])
        if index in (midpoint, len(wake)):
            consolidated.sleep()
            shuffled.sleep()
    return consolidated, shuffled, wake


def run(seed: int, episodes: int, probes: int) -> Counter[str]:
    memory, shuffled, wake = train(seed, episodes)
    rng = random.Random(seed + 400)
    counts: Counter[str] = Counter(
        wake_episodes=len(wake), wake_features=sum(len(cue) for cue, _ in wake),
        prototypes=len(memory.prototypes), prototype_features=sum(len(pattern.features) for pattern in memory.prototypes),
    )
    wake_payload = [(sorted(cue), following) for cue, following in wake]
    sleep_payload = [(pattern.observations, pattern.support, pattern.features, pattern.following)
                     for pattern in memory.prototypes]
    counts["wake_bytes"] = len(json.dumps(wake_payload, separators=(",", ":")).encode())
    counts["sleep_bytes"] = len(json.dumps(sleep_payload, separators=(",", ":")).encode())
    expected = [encode(layout(index)) for index in range(len(LAYOUTS))]
    matches = [memory.recall(cue).prototypes for cue in expected]
    counts["separation"] = sum(len(left) == len(right) == 1 and left.isdisjoint(right)
                               for left, right in combinations(matches, 2))
    counts["ambiguous_quiet"] = not memory.recall(encode(FEATURES)).prototypes
    for index, target in enumerate(expected):
        for _ in range(probes):
            cue = example(index, rng, probe=True)
            masked = example(index, rng, probe=True, occluded=True)
            moved = example(index, rng, probe=True, displaced=True)
            complete = memory.recall(cue)
            partial = memory.recall(masked)
            counts["abstraction"] += (len(matches[index]) == 1 and complete.prototypes == matches[index]
                                      and complete.completion == target)
            counts["displaced"] += memory.recall(moved).completion == target
            counts["completion"] += partial.completion == target
            counts["prediction"] += partial.prediction == {EVENTS[index]}
            counts["shuffled_prediction"] += shuffled.recall(masked).prediction == {EVENTS[index]}

            nearest, later = max(wake, key=lambda item: len(masked & item[0]) / len(masked | item[0]))
            counts["wake_hidden_recovered"] += (target - masked) <= nearest
            counts["wake_extra_features"] += bool(nearest - target)
            counts["sleep_hidden_recovered"] += (target - masked) <= partial.completion
            counts["sleep_extra_features"] += bool(partial.completion - target)
            counts["wake_prediction"] += later == EVENTS[index]
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=24, help="wake examples per layout")
    parser.add_argument("--probes", type=int, default=12, help="held-out examples per layout and seed")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    if min(args.episodes, args.probes) < 1:
        parser.error("episodes and probes must be positive")

    totals: Counter[str] = Counter()
    for seed in args.seeds:
        totals.update(run(seed, args.episodes, args.probes))
    total = len(args.seeds) * len(LAYOUTS) * args.probes
    pairs = len(list(combinations(LAYOUTS, 2))) * len(args.seeds)
    print(f"Stored wake episodes reduced from {totals['wake_episodes']} to {totals['prototypes']} prototypes.")
    print(f"Stored feature entries reduced from {totals['wake_features']} to {totals['prototype_features']}.")
    print(f"Serialized episode/summary payload: {totals['wake_bytes']} → {totals['sleep_bytes']} bytes.")
    print(f"Look-alike pairs separated: {totals['separation']}/{pairs}.")
    print(f"No match on shared landmarks alone: {totals['ambiguous_quiet']}/{len(args.seeds)}.")
    print(f"Held-out variants evoked the expected prototype: {totals['abstraction']}/{total}.")
    print(f"Expected layout recalled despite a displaced landmark: {totals['displaced']}/{total}.")
    print(f"Partial cues reconstructed the exact stable layout: {totals['completion']}/{total}.")
    print(f"Later events shuffled across wake episodes, correct predictions: {totals['shuffled_prediction']}/{total}.")
    print("\n| Recall from partial cue | Nearest wake episode | Consolidated circuit |")
    print("| --- | ---: | ---: |")
    for name, field in (("Hidden parts recovered", "hidden_recovered"), ("Extra features emitted", "extra_features"),
                        ("Correct later event", "prediction")):
        consolid = totals["sleep_" + field] if field != "prediction" else totals[field]
        print(f"| {name} | {totals['wake_' + field]}/{total} | {consolid}/{total} |")


if __name__ == "__main__":
    main()
