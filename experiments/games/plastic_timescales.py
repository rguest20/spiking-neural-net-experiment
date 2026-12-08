"""Probe whether reward learning can distinguish different environmental deadlines."""

import argparse
import random
from copy import deepcopy
from dataclasses import dataclass
from itertools import product

from brain import RustSpikingBrain, create_brain


MENU = ("report-fresh", "report-expired")
CUES = ("signal:amber", "signal:cedar")
QUERY = frozenset({"cue:report"})
DEADLINES = (8, 64)
TRAIN_DELAYS = (3, 5, 8, 10, 12, 13, 16, 20, 24, 32, 40, 48, 52, 56, 64, 66, 72, 80, 96, 100, 120)
HELD_OUT_DELAYS = ((4, 6, 7, 9, 11, 14), (28, 46, 60, 68, 76, 108))


@dataclass(frozen=True)
class Probe:
    correct: tuple[int, int]
    trials: int
    refreshed: int


def _brain(seed: int) -> RustSpikingBrain:
    return create_brain((MENU,), seed, plasticity="aversive", exploration="leaky-homeostatic",
                        recurrent_context=True)


def _report(brain: RustSpikingBrain, cue: str, delay: int, *, learn: bool, refresh: bool = False) -> str | None:
    brain.start_episode()
    brain.sense(frozenset({cue}), MENU, learn=learn)
    brain.advance(MENU, delay, learn=learn)
    if refresh:
        brain.sense(frozenset({cue}), MENU, learn=learn)
    return brain.choose(QUERY, MENU, learn=learn)


def _evaluate(
    brain: RustSpikingBrain, cue_lanes: tuple[int, int], deadlines: tuple[int, int], seed: int,
) -> Probe:
    frozen = deepcopy(brain)
    frozen.rng.seed(seed)
    correct = []
    refreshed = 0
    for lane, delays in enumerate(HELD_OUT_DELAYS):
        hits = 0
        for delay in delays:
            action = _report(frozen, CUES[cue_lanes[lane]], delay, learn=False)
            target = MENU[0] if delay <= deadlines[lane] else MENU[1]
            hits += action == target
            if target == MENU[1]:
                repeated = _report(frozen, CUES[cue_lanes[lane]], delay, learn=False, refresh=True)
                refreshed += repeated == MENU[0]
        correct.append(hits)
    return Probe(tuple(correct), sum(map(len, HELD_OUT_DELAYS)), refreshed)


def _practice(
    brain: RustSpikingBrain, cue_lanes: tuple[int, int], deadlines: tuple[int, int],
    lesson: tuple[int, int],
) -> None:
    lane, delay = lesson
    action = _report(brain, CUES[cue_lanes[lane]], delay, learn=True)
    target = MENU[0] if delay <= deadlines[lane] else MENU[1]
    brain.feedback(1.0 if action == target else -1.0, terminal=True)


def run(seed: int, episodes: int) -> dict[str, Probe]:
    if episodes < 0:
        raise ValueError("episodes must be nonnegative")
    rng = random.Random(seed + 3000)
    first_lane = rng.randrange(len(CUES))
    cue_lanes = (first_lane, 1 - first_lane)
    brain = _brain(seed)
    lessons = list(product(range(len(cue_lanes)), TRAIN_DELAYS))
    baseline = _evaluate(brain, cue_lanes, DEADLINES, seed + 4000)
    for _ in range(episodes):
        if _ % len(lessons) == 0:
            rng.shuffle(lessons)
        _practice(brain, cue_lanes, DEADLINES, lessons[_ % len(lessons)])
    trained = _evaluate(brain, cue_lanes, DEADLINES, seed + 4000)
    reversed_deadlines = DEADLINES[::-1]
    before_reversal = _evaluate(brain, cue_lanes, reversed_deadlines, seed + 4000)
    reversal_lessons = list(product(range(len(cue_lanes)), TRAIN_DELAYS))
    for index in range(episodes):
        if index % len(reversal_lessons) == 0:
            rng.shuffle(reversal_lessons)
        _practice(brain, cue_lanes, reversed_deadlines, reversal_lessons[index % len(reversal_lessons)])
    retrained = _evaluate(brain, cue_lanes, reversed_deadlines, seed + 4000)
    return {
        "untrained": baseline,
        "trained": trained,
        "before deadline reversal": before_reversal,
        "after deadline reversal training": retrained,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=(11, 22, 33))
    parser.add_argument("--episodes", type=int, default=6144)
    args = parser.parse_args()
    if args.episodes < 0:
        parser.error("episodes must be nonnegative")
    totals: dict[str, list[int]] = {}
    refreshed: dict[str, int] = {}
    for seed in args.seeds:
        for name, probe in run(seed, args.episodes).items():
            counts = totals.setdefault(name, [0, 0])
            counts[0] += probe.correct[0]
            counts[1] += probe.correct[1]
            refreshed[name] = refreshed.get(name, 0) + probe.refreshed
    print("| Frozen evaluation | First cue lane | Second cue lane | Refreshed expired responses |")
    print("| --- | ---: | ---: | ---: |")
    for name, (first_lane, second_lane) in totals.items():
        print(f"| {name} | {first_lane}/{6 * len(args.seeds)} | {second_lane}/{6 * len(args.seeds)} "
              f"| {refreshed[name]}/{6 * len(args.seeds)} |")


if __name__ == "__main__":
    main()
