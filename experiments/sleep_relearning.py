"""Probe sleep consolidation and relearning on a shared spiking lattice."""

import argparse
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=(11, 22, 33))
    parser.add_argument("--episodes", type=int, default=24, help="experiences per layout and phase")
    parser.add_argument("--probes", type=int, default=12, help="held-out examples per layout")
    parser.add_argument("--lifetime", action="store_true",
                        help="train layouts, 32 associations and foraging in one fixed lattice")
    parser.add_argument("--foraging-trials", type=int, help="foraging trials in the lifetime probe (default 96)")
    args = parser.parse_args()
    if min(args.episodes, args.probes) < 1:
        parser.error("episodes and probes must be positive")
    if args.foraging_trials is not None and (not args.lifetime or args.foraging_trials < 1):
        parser.error("--foraging-trials requires --lifetime and a positive budget")
    from .shared_sleep import run_lifetime, run_relearning

    for seed in args.seeds:
        result = (run_lifetime(seed, args.episodes, args.probes, args.foraging_trials or 96)
                  if args.lifetime else run_relearning(seed, args.episodes, args.probes))
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
