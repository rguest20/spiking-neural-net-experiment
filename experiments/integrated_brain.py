"""Learn new visual signs on a detour while retaining old signs and motor skills."""

import argparse
import json
from itertools import combinations


OLD = (0, 3)
NEW = (1, 2)
FEATURES = ((0, 1, 2), (0, 3, 4), (5, 6, 7), (5, 8, 9))
PIXELS = tuple((8, col) for col in range(12))
MASKS = tuple(tuple({PIXELS[first], PIXELS[second]} for first, second in combinations(features, 2))
              for features in FEATURES)
SEEDS = (11, 22, 33)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=120, help="episodes teaching new signs while moving")
    parser.add_argument("--warmup", type=int, default=8000, help="initial motor practice episodes")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    if args.episodes < 2 or args.warmup < 1:
        parser.error("episodes must be at least two and warmup must be positive")

    from .shared_integrated_brain import run

    for seed in args.seeds:
        print(json.dumps(run(seed, args.warmup, args.episodes)), flush=True)


if __name__ == "__main__":
    main()
