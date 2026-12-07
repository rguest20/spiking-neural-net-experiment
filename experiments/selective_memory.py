"""Learn which brief signal matters using a shared spiking brain."""

import argparse
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=2500, help="episodes per rule")
    parser.add_argument("--warmup", type=int, default=6000, help="single-signal practice episodes")
    parser.add_argument("--seeds", type=int, nargs="+", default=(11, 22, 33))
    parser.add_argument("--channels", type=int, nargs="+", choices=range(5), default=tuple(range(5)))
    args = parser.parse_args()
    if args.episodes < 1 or args.warmup < 0:
        parser.error("episodes must be positive and warmup must be non-negative")
    from .shared_selective_memory import run

    for seed in args.seeds:
        for channel in args.channels:
            print(json.dumps(run(seed, channel, args.episodes, args.warmup)), flush=True)


if __name__ == "__main__":
    main()
