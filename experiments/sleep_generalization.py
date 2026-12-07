"""Consolidate variable face-like layouts and predict their later sensory events."""

import argparse
import json
import random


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=24, help="wake examples per layout")
    parser.add_argument("--probes", type=int, default=12, help="held-out examples per layout and seed")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    if min(args.episodes, args.probes) < 1:
        parser.error("episodes and probes must be positive")

    from .shared_sleep import run_generalization

    for seed in args.seeds:
        print(json.dumps(run_generalization(seed, args.episodes, args.probes)), flush=True)


if __name__ == "__main__":
    main()
