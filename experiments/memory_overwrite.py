"""Learn to revise a brief cue using a shared spiking brain."""

import argparse
import json

from .sensorimotor_detour import SEEDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=6000, help="single-signal practice episodes")
    parser.add_argument("--episodes", type=int, default=800, help="episodes with late cues per run")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    if min(args.warmup, args.episodes) < 1:
        parser.error("warmup and episodes must be positive")
    from .shared_memory_overwrite import run

    for index, seed in enumerate(args.seeds):
        print(json.dumps(run(seed, index % 2, args.warmup, args.episodes)), flush=True)


if __name__ == "__main__":
    main()
