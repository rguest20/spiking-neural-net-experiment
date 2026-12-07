"""Scale raw sensory associations on a fixed shared spiking lattice."""

import argparse
import json
import random

RAW_WIDTH = 24
OMISSIONS = (0, 1, 0, 1, 2, 3)
TRAINING_MASKS = 4
SEEDS = (11, 22, 33)


def raw_examples(count: int, rng: random.Random):
    examples = []
    for _ in range(count):
        prototype = tuple(rng.uniform(-1.0, 1.0) for _ in range(RAW_WIDTH))
        examples.append([tuple(value + rng.gauss(0, 0.12) for value in prototype) for _ in OMISSIONS])
    return examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=(24, 48, 96))
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--repeats", type=int, default=8)
    args = parser.parse_args()
    if min(args.sizes) < 2 or args.repeats < 1:
        parser.error("sizes must be at least two and repeats positive")
    from .shared_scale_associations import run

    for seed in args.seeds:
        print(json.dumps(run(seed, tuple(args.sizes), args.repeats)), flush=True)


if __name__ == "__main__":
    main()
