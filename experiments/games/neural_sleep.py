"""Probe reward learning and retention with scheduled shared-brain sleep."""

import argparse
import random
from collections import Counter
from copy import deepcopy

from brain import RustSpikingBrain, create_brain


MENU = ("press-left", "press-right")
QUERY = frozenset({"cue:report"})
OLD = ("amber", "cedar")
NEW = ("birch", "elm")
PICTURES = {
    "amber": frozenset({"shape:round", "mark:striped"}),
    "cedar": frozenset({"shape:angular", "mark:dotted"}),
    "birch": frozenset({"shape:round", "mark:dotted"}),
    "elm": frozenset({"shape:angular", "mark:striped"}),
}
CONDITIONS = {"wake only": None, "sleep every 8 trials": 8, "sleep every 32 trials": 32}


def _brain(seed: int) -> RustSpikingBrain:
    return create_brain((MENU,), seed, plasticity="aversive", exploration="leaky-homeostatic",
                        recurrent_context=True)


def _choose(brain: RustSpikingBrain, picture: str, *, learn: bool) -> str | None:
    brain.start_episode()
    return brain.choose(PICTURES[picture] | QUERY, MENU, learn=learn)


def _evaluate(brain: RustSpikingBrain, pictures: tuple[str, ...], mapping: dict[str, str], seed: int) -> int:
    frozen = deepcopy(brain)
    frozen.rng.seed(seed)
    return sum(_choose(frozen, picture, learn=False) == mapping[picture] for picture in pictures)


def _practice(
    brain: RustSpikingBrain, pictures: tuple[str, ...], mapping: dict[str, str], rng: random.Random,
    trials: int, sleep_interval: int | None,
) -> None:
    examples = list(pictures)
    for index in range(trials):
        if index % len(examples) == 0:
            rng.shuffle(examples)
        picture = examples[index % len(examples)]
        action = _choose(brain, picture, learn=True)
        brain.feedback(1.0 if action == mapping[picture] else -1.0, terminal=True)
        if sleep_interval is not None and (index + 1) % sleep_interval == 0:
            brain.sleep()


def run(
    seed: int, condition: str, rounds: int, *, reversal: bool = False,
) -> Counter[str]:
    if condition not in CONDITIONS or rounds < 1:
        raise ValueError("unknown sleep condition or nonpositive training rounds")
    brain = _brain(seed)
    rng = random.Random(seed + 1000)
    left, right = rng.choice(MENU), rng.choice(MENU)
    old_mapping = {OLD[0]: left, OLD[1]: MENU[1 - MENU.index(left)]}
    new_mapping = {NEW[0]: right, NEW[1]: MENU[1 - MENU.index(right)]}
    sleep_interval = CONDITIONS[condition]
    _practice(brain, OLD, old_mapping, rng, rounds * len(OLD), sleep_interval)
    old_before = _evaluate(brain, OLD, old_mapping, seed + 2000)
    _practice(brain, NEW, new_mapping, rng, rounds * len(NEW), sleep_interval)
    scores = Counter(old_before=old_before,
                     old_after_new=_evaluate(brain, OLD, old_mapping, seed + 2000),
                     new_after_new=_evaluate(brain, NEW, new_mapping, seed + 2000),
                     sleeps=brain.sleeps)
    if reversal:
        reversed_mapping = {OLD[0]: old_mapping[OLD[1]], OLD[1]: old_mapping[OLD[0]]}
        _practice(brain, OLD, reversed_mapping, rng, rounds * len(OLD), sleep_interval)
        scores["old_after_reversal"] = _evaluate(brain, OLD, reversed_mapping, seed + 3000)
        scores["new_after_reversal"] = _evaluate(brain, NEW, new_mapping, seed + 3000)
        _practice(brain, OLD, old_mapping, rng, rounds * len(OLD), sleep_interval)
        scores["old_after_restore"] = _evaluate(brain, OLD, old_mapping, seed + 4000)
        scores["new_after_restore"] = _evaluate(brain, NEW, new_mapping, seed + 4000)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=(11, 22, 33))
    parser.add_argument("--rounds", type=int, default=24)
    parser.add_argument("--conditions", nargs="+", choices=tuple(CONDITIONS), default=tuple(CONDITIONS))
    parser.add_argument("--reversal", action="store_true", help="probe correction and restoration of old outcomes")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("training rounds must be positive")
    denominator = len(args.seeds) * len(OLD)
    print("| Condition | Old before | Old after new | New after new | Sleep calls |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for condition in args.conditions:
        scores = Counter()
        for seed in args.seeds:
            scores.update(run(seed, condition, args.rounds, reversal=args.reversal))
        print(f"| {condition} | {scores['old_before']}/{denominator} "
              f"| {scores['old_after_new']}/{denominator} | {scores['new_after_new']}/{denominator} "
              f"| {scores['sleeps']} |")
        if args.reversal:
            print(f"  frozen reversal: old corrected {scores['old_after_reversal']}/{denominator}, "
                  f"new retained {scores['new_after_reversal']}/{denominator}; "
                  f"old restored {scores['old_after_restore']}/{denominator}, "
                  f"new retained {scores['new_after_restore']}/{denominator}")


if __name__ == "__main__":
    main()
