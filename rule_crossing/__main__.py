"""Run the original hidden-rule gate puzzles with the lattice brain."""

import argparse
import random

from brain import create_brain
from . import neural
from .simulator import Crossing, GATES, LEVELS, PAIR_LEVELS


def show_roster(level: int, rule: str, seed: int, count: int | None, *, reveal_rule: bool):
    world = Crossing(level, rule, seed)
    gate, parties = world.roster(count)
    travelers = sum(len(party) for party in parties)
    print(f"\nLevel {level} · seed {seed} · {travelers} travelers accepted by {gate}")
    if reveal_rule:
        print(f"  {world.describe_rule()}")
    for index, party in enumerate(parties, 1):
        print(f"  {index}. {world.describe_party(party)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=int, nargs="+", choices=tuple(LEVELS), help="run the selected levels")
    parser.add_argument("--rule", choices=tuple(rule for group in LEVELS.values() for rule in group))
    parser.add_argument("--seeds", type=int, nargs="+", default=(17,))
    parser.add_argument("--trace", action="store_true", help="show the first eight game interactions")
    parser.add_argument("--roster", action="store_true", help="generate travelers that fit a hidden rule")
    parser.add_argument("--count", type=int, help="number of travelers in the roster")
    parser.add_argument("--reveal-rule", action="store_true", help="show the roster's hidden rule")
    parser.add_argument("--episodes", type=int, default=4096, help="training trials or watched demonstrations")
    parser.add_argument("--pair-practice", type=int, help="use a larger pool of distinct practice pairs at Levels 4–6")
    parser.add_argument("--balance-gates", action="store_true",
                        help="balance environmental gate outcomes in the practice sample")
    parser.add_argument("--curriculum", action="store_true",
                        help="spend one quarter of practice each on Levels 4 and 5, then train Level 6")
    parser.add_argument("--watch",
                        choices=neural.DEMONSTRATORS,
                        help="observe a demonstrator's visible gate choice and environmental outcome")
    parser.add_argument("--ablate-growth", action="store_true", help="test again after removing newly formed links")
    args = parser.parse_args()
    if not args.roster and (args.count is not None or args.reveal_rule):
        parser.error("--count and --reveal-rule require --roster")
    if args.episodes < 0:
        parser.error("--episodes must be nonnegative")
    default_levels = tuple(LEVELS)
    if args.curriculum:
        default_levels = (6,)
    elif args.roster and args.rule is None:
        default_levels = (1,)
    levels = tuple(dict.fromkeys(args.level)) if args.level is not None else default_levels
    tasks = [(level, rule) for level in levels for rule in LEVELS[level] if args.rule in (None, rule)]
    if not tasks:
        parser.error("--rule must belong to the selected level")
    if args.pair_practice is not None and (args.roster or any(level not in PAIR_LEVELS for level, _ in tasks)):
        parser.error("--pair-practice requires Levels 4–6")
    if args.balance_gates and args.roster:
        parser.error("--balance-gates requires practice")
    if args.curriculum and (args.roster or any(level != 6 for level, _ in tasks)):
        parser.error("--curriculum requires Level 6")
    if args.watch is not None and args.roster:
        parser.error("--watch requires practice")
    for seed in args.seeds:
        if args.roster:
            level, rule = random.Random(seed).choice(tasks)
            try:
                show_roster(level, rule, seed, args.count, reveal_rule=args.reveal_rule)
            except ValueError as error:
                parser.error(str(error))
        else:
            brain = create_brain((GATES,), seed + 1000)
            for level, kind in tasks:
                print(f"\nLevel {level} · {kind.upper()} · seed {seed}", flush=True)
                world = Crossing(level, kind, seed)
                curriculum = None
                if args.curriculum:
                    curriculum = Crossing(4, LEVELS[4][0], seed), Crossing(5, LEVELS[5][0], seed)
                try:
                    lines = neural.play(world, seed, episodes=args.episodes,
                                        pair_practice=args.pair_practice, trace=args.trace,
                                        ablate_growth=args.ablate_growth, balance_gates=args.balance_gates,
                                        curriculum=curriculum, demonstrator=args.watch, brain=brain)
                except ValueError as error:
                    parser.error(str(error))
                print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
