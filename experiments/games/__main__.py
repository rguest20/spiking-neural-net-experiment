"""Run a seeded brain game and optionally watch individual decisions."""

import argparse

from . import context_doors, distractors, dungeon, foraging, inspection, inspection_transfer, shells, signaling


GAMES = {
    "foraging": foraging.run,
    "dungeon": dungeon.run,
    "adaptive-dungeon": dungeon.run_adaptive,
    "context-doors": context_doors.run,
    "distractors": distractors.run,
    "inspection": inspection.run,
    "inspection-transfer": inspection_transfer.run,
    "signaling": signaling.run,
    "shells": shells.run,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", choices=(*GAMES, "all"))
    parser.add_argument("--seeds", type=int, nargs="+", default=(17,))
    parser.add_argument("--trace", action="store_true", help="print a sample of observations and moves")
    args = parser.parse_args()
    games = GAMES if args.game == "all" else {args.game: GAMES[args.game]}
    for name, play in games.items():
        for seed in args.seeds:
            print(f"\n{name} · seed {seed}", flush=True)
            print("\n".join(play(seed, args.trace)), flush=True)


if __name__ == "__main__":
    main()
