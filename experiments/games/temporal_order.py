"""Probe reward learning of event order and delayed action selection."""

import argparse
import random
from copy import deepcopy
from dataclasses import dataclass
from itertools import product

from brain import RustSpikingBrain, create_brain


MENU = ("report-left", "report-right")
QUERY = frozenset({"cue:report"})
EVENTS = ("amber", "birch", "cedar", "elm")
PRACTICE = (("amber", "cedar"), ("birch", "elm"))
HELD_OUT = (("amber", "elm"), ("birch", "cedar"))
TRAIN_GAPS = (1, 3, 5)
TRAIN_DELAYS = (2, 6, 12)
PROBE_GAPS = (1, 4)
PROBE_DELAYS = (4, 12, 32, 64)


@dataclass
class Score:
    correct: int = 0
    trials: int = 0
    silent: int = 0
    order_changes: int = 0


def _brain(seed: int) -> RustSpikingBrain:
    return create_brain((MENU,), seed, plasticity="aversive", exploration="leaky-homeostatic",
                        recurrent_context=True)


def _present(
    brain: RustSpikingBrain, first: str, last: str, gap: int, delay: int, *, learn: bool,
    clear_context: bool = False,
) -> str | None:
    brain.start_episode()
    brain.sense(frozenset({f"event:{first}"}), MENU, learn=learn)
    brain.advance(MENU, gap, learn=learn)
    brain.sense(frozenset({f"event:{last}"}), MENU, learn=learn)
    brain.advance(MENU, delay, learn=learn)
    if clear_context:
        brain.ablate_context()
    return brain.choose(QUERY, MENU, learn=learn)


def _target(order: tuple[str, str], mapping: dict[str, str], rule: str) -> str:
    return mapping[order[0] if rule == "first" else order[1]]


def _evaluate(
    brain: RustSpikingBrain, pairs: tuple[tuple[str, str], ...], mapping: dict[str, str],
    rule: str, seed: int, *, clear_context: bool = False,
) -> Score:
    frozen = deepcopy(brain)
    frozen.rng.seed(seed)
    score = Score()
    for pair, gap, delay in product(pairs, PROBE_GAPS, PROBE_DELAYS):
        order = pair
        swapped = pair[::-1]
        rng_state = frozen.rng.getstate()
        action = _present(frozen, *order, gap, delay, learn=False, clear_context=clear_context)
        frozen.rng.setstate(rng_state)
        reverse_action = _present(frozen, *swapped, gap, delay, learn=False, clear_context=clear_context)
        score.trials += 2
        score.correct += action == _target(order, mapping, rule)
        score.correct += reverse_action == _target(swapped, mapping, rule)
        score.silent += action is None or reverse_action is None
        score.order_changes += action is not None and reverse_action is not None and action != reverse_action
    return score


def run(seed: int, episodes: int, rule: str) -> dict[str, Score]:
    if episodes < 0 or rule not in ("first", "last"):
        raise ValueError("episodes must be nonnegative and rule must be 'first' or 'last'")
    brain = _brain(seed)
    schedule = random.Random(seed + 1000)
    labels = list(EVENTS)
    schedule.shuffle(labels)
    mapping = {label: MENU[index % len(MENU)] for index, label in enumerate(labels)}
    scores = {"Untrained held-out orders": _evaluate(brain, HELD_OUT, mapping, rule, seed + 2000)}
    lessons = list(product((*PRACTICE, *(pair[::-1] for pair in PRACTICE)), TRAIN_GAPS, TRAIN_DELAYS))
    for index in range(episodes):
        if index % len(lessons) == 0:
            schedule.shuffle(lessons)
        pair, gap, delay = lessons[index % len(lessons)]
        action = _present(brain, *pair, gap, delay, learn=True)
        brain.feedback(1.0 if action == _target(pair, mapping, rule) else -1.0, terminal=True)
    scores["Trained held-out orders"] = _evaluate(brain, HELD_OUT, mapping, rule, seed + 2000)
    scores["Frozen after context reset"] = _evaluate(
        brain, HELD_OUT, mapping, rule, seed + 2000, clear_context=True,
    )
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=(11, 22, 33))
    parser.add_argument("--episodes", type=int, default=2048)
    parser.add_argument("--rules", nargs="+", choices=("first", "last"), default=("first", "last"))
    args = parser.parse_args()
    if args.episodes < 0:
        parser.error("episodes must be nonnegative")
    for rule in args.rules:
        totals: dict[str, Score] = {}
        for seed in args.seeds:
            for name, score in run(seed, args.episodes, rule).items():
                total = totals.setdefault(name, Score())
                total.correct += score.correct
                total.trials += score.trials
                total.silent += score.silent
                total.order_changes += score.order_changes
        print(f"\nReport the {rule} event")
        print("| Frozen probe | Correct action | Changed action on reversal | Silent |")
        print("| --- | ---: | ---: | ---: |")
        for name, score in totals.items():
            print(f"| {name} | {score.correct}/{score.trials} | "
                  f"{score.order_changes}/{score.trials // 2} | {score.silent}/{score.trials} |")


if __name__ == "__main__":
    main()
