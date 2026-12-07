"""Run the original hidden-rule gate puzzles with the lattice brain."""

import argparse
import random
from collections import Counter

from brain import SpikingBrain
from . import neural
from .simulator import Crossing, GATES, LEVELS, PAIR_LEVELS
from .table import RuleBrain
from .types import Party


CHECKPOINTS = (8, 16, 32, 64, 128)


def show_roster(level: int, rule: str, seed: int, count: int | None, *, reveal_rule: bool):
    world = Crossing(level, rule, seed)
    gate, parties = world.roster(count)
    travelers = sum(len(party) for party in parties)
    print(f"\nLevel {level} · seed {seed} · {travelers} travelers accepted by {gate}")
    if reveal_rule:
        print(f"  {world.describe_rule()}")
    for index, party in enumerate(parties, 1):
        print(f"  {index}. {world.describe_party(party)}")


def score(world: Crossing, brain: RuleBrain, parties: list[Party]) -> tuple[Counter[tuple[bool, ...]], int]:
    correct: Counter[tuple[bool, ...]] = Counter()
    recalled = 0
    for party in parties:
        decision = brain.choose(party)
        correct[world.case(party)] += world.attempt(party, decision.gate)
        recalled += decision.recalled
    return correct, recalled


def play(level: int, kind: str, seed: int, *, trace: bool):
    world = Crossing(level, kind, seed)
    practice, held_out = world.parties()
    brain = RuleBrain(GATES, seed + 1000)
    marginal = RuleBrain(GATES, seed + 1000, max_inputs=1)
    raw_only = RuleBrain(GATES, seed + 1000, compare_pairs=False) if world.paired else None
    players = (brain, marginal) if raw_only is None else (brain, marginal, raw_only)
    print(f"\nLevel {level} · {kind.upper()} · seed {seed}", flush=True)

    curve = []
    for number, party in enumerate(practice, 1):
        for player in players:
            decision = player.choose(party)
            accepted = world.attempt(party, decision.gate)
            player.observe(party, decision.gate, accepted)
            if trace and player is brain and number <= 8:
                print(f"  {world.describe_party(party)} → {decision.gate} → {'accepted' if accepted else 'rejected'}")
        if number in CHECKPOINTS or number == len(practice):
            for player in players:
                player.sleep()
            hits, recalled = score(world, brain, held_out)
            curve.append(f"{number}: {hits.total()}/{len(held_out)} ({recalled} recalled)")

    baseline, baseline_recalled = score(world, marginal, held_out)
    coverage = Counter(world.case(party) for party in held_out)
    rows = ", ".join(f"{''.join(str(int(value)) for value in row)} {hits[row]}/{total}"
                     for row, total in sorted(coverage.items()))
    print(f"  Held-out openings after each practice budget: {' · '.join(curve)}")
    print(f"  Final truth-table rows: {rows}")
    print(f"  One-input control: {baseline.total()}/{len(held_out)} ({baseline_recalled} recalled)")
    if raw_only is not None:
        raw_hits, raw_recalled = score(world, raw_only, held_out)
        swapped_hits, _ = score(world, brain, [party[::-1] for party in held_out])
        print(f"  Two individual inputs without comparisons: {raw_hits.total()}/{len(held_out)} "
              f"({raw_recalled} recalled)")
        print(f"  Held-out travelers presented in reverse order: {swapped_hits.total()}/{len(held_out)}")
    print(f"  Learned inputs: {', '.join(brain.inputs) or 'none'}")
    print(f"  World rule: {world.describe_rule()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=int, nargs="+", choices=tuple(LEVELS), help="run the selected levels")
    parser.add_argument("--rule", choices=tuple(rule for group in LEVELS.values() for rule in group))
    parser.add_argument("--seeds", type=int, nargs="+", default=(17,))
    parser.add_argument("--trace", action="store_true", help="show the first eight game interactions")
    parser.add_argument("--roster", action="store_true", help="generate travelers that fit a hidden rule")
    parser.add_argument("--count", type=int, help="number of travelers in the roster")
    parser.add_argument("--reveal-rule", action="store_true", help="show the roster's hidden rule")
    parser.add_argument("--learner", choices=("unified", "spiking", "table"), default="unified",
                        help="shared brain (default), legacy spiking control, or external table control")
    parser.add_argument("--episodes", type=int, default=4096, help="training trials or watched demonstrations")
    parser.add_argument("--hidden", type=int, default=64, help="intermediate neurons in the spiking learner")
    parser.add_argument("--depth", type=int, choices=(1, 2), default=1, help="number of intermediate layers")
    parser.add_argument("--pair-practice", type=int, help="use a larger pool of distinct practice pairs at Levels 4–6")
    parser.add_argument("--balance-gates", action="store_true",
                        help="sample the correct gate uniformly during spiking practice")
    parser.add_argument("--curriculum", action="store_true",
                        help="spend one quarter of the rewards each on Levels 4 and 5, then train Level 6")
    parser.add_argument("--watch",
                        choices=neural.DEMONSTRATORS,
                        help="learn from demonstrations, including an actor that always fails")
    parser.add_argument("--freeze-features", action="store_true", help="keep initial sensory-to-hidden weights")
    parser.add_argument("--comparison-cues", action="store_true", help="supply same/different spikes for pairs")
    parser.add_argument("--ablate-growth", action="store_true", help="test again after removing newly formed links")
    args = parser.parse_args()
    if not args.roster and (args.count is not None or args.reveal_rule):
        parser.error("--count and --reveal-rule require --roster")
    if args.episodes < 0 or args.hidden < 0:
        parser.error("--episodes and --hidden must be nonnegative")
    default_levels = tuple(LEVELS)
    if args.curriculum:
        default_levels = (6,)
    elif args.roster and args.rule is None:
        default_levels = (1,)
    levels = tuple(dict.fromkeys(args.level)) if args.level is not None else default_levels
    tasks = [(level, rule) for level in levels for rule in LEVELS[level] if args.rule in (None, rule)]
    if not tasks:
        parser.error("--rule must belong to the selected level")
    if args.pair_practice is not None and (args.roster or args.learner == "table"
                                           or any(level not in PAIR_LEVELS for level, _ in tasks)):
        parser.error("--pair-practice requires a spiking learner and Levels 4–6")
    if args.balance_gates and (args.roster or args.learner == "table"):
        parser.error("--balance-gates requires spiking practice")
    if args.curriculum and (args.roster or args.learner == "table"
                            or any(level != 6 for level, _ in tasks)):
        parser.error("--curriculum requires the spiking learner and Level 6")
    if args.watch is not None and (args.roster or args.learner == "table"):
        parser.error("--watch requires spiking practice")
    if not args.roster and args.learner == "unified" and (
        args.freeze_features or args.hidden != 64 or args.depth != 1
    ):
        parser.error("--freeze-features, --hidden and --depth are legacy controls; use --learner spiking")
    for seed in args.seeds:
        if args.roster:
            level, rule = random.Random(seed).choice(tasks)
            try:
                show_roster(level, rule, seed, args.count, reveal_rule=args.reveal_rule)
            except ValueError as error:
                parser.error(str(error))
        else:
            brain = SpikingBrain((GATES,), seed + 1000) if args.learner == "unified" else None
            for level, kind in tasks:
                if args.learner == "table":
                    play(level, kind, seed, trace=args.trace)
                else:
                    print(f"\nLevel {level} · {kind.upper()} · seed {seed}", flush=True)
                    world = Crossing(level, kind, seed)
                    curriculum = None
                    if args.curriculum:
                        curriculum = Crossing(4, LEVELS[4][0], seed), Crossing(5, LEVELS[5][0], seed)
                    try:
                        lines = neural.play(world, seed, episodes=args.episodes, hidden=args.hidden,
                                            plastic_features=not args.freeze_features, comparisons=args.comparison_cues,
                                            pair_practice=args.pair_practice, depth=args.depth, trace=args.trace,
                                            ablate_growth=args.ablate_growth, balance_gates=args.balance_gates,
                                            curriculum=curriculum, demonstrator=args.watch, brain=brain)
                    except ValueError as error:
                        parser.error(str(error))
                    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
