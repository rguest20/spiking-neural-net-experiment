"""Probe whether reward learning supports reporting an observed picture after a delay."""

import argparse
import random
from copy import deepcopy
from dataclasses import dataclass
from itertools import product

from brain import RustSpikingBrain, create_brain


MENU = ("report-left", "report-right")
QUERY = frozenset({"cue:report"})
OLD = ("amber", "cedar")
NEW = ("birch", "elm")
PICTURES = {
    "amber": frozenset({"shape:round", "mark:striped"}),
    "cedar": frozenset({"shape:angular", "mark:dotted"}),
    "birch": frozenset({"shape:round", "mark:dotted"}),
    "elm": frozenset({"shape:angular", "mark:striped"}),
}
TRAIN_DELAYS = (0, 1, 2, 4)
PROBE_DELAYS = (8, 16, 42)


@dataclass
class Score:
    trials: int = 0
    correct: int = 0
    silent: int = 0


def _brain(seed: int) -> RustSpikingBrain:
    return create_brain((MENU,), seed, plasticity="aversive", exploration="leaky-homeostatic",
                        recurrent_context=True)


def _trial(brain: RustSpikingBrain, picture: str, delay: int, *, learn: bool,
           clear_context: bool = False, go: bool = True) -> str | None:
    brain.start_episode()
    brain.sense(PICTURES[picture], MENU, learn=learn)
    brain.advance(MENU, delay, learn=learn)
    if clear_context:
        brain.ablate_context()
    if not go:
        brain.advance(MENU, 1, learn=False)
        return None
    return brain.choose(QUERY, MENU, learn=learn)


def _reward(brain: RustSpikingBrain, action: str | None, target: str) -> float:
    reward = 1.0 if action == target else -1.0
    brain.feedback(reward, terminal=True)
    return reward


def _score(
    brain: RustSpikingBrain, mapping: dict[str, str], pictures: tuple[str, ...], seed: int,
    delays: tuple[int, ...], *, clear_context: bool = False, go: bool = True,
) -> Score:
    frozen = deepcopy(brain)
    frozen.rng.seed(seed)
    score = Score()
    for picture, delay in product(pictures, delays):
        action = _trial(frozen, picture, delay, learn=False, clear_context=clear_context, go=go)
        score.trials += 1
        score.correct += action == mapping[picture]
        score.silent += action is None
    return score


def run(seed: int, episodes: int, *, delays: tuple[int, ...] = PROBE_DELAYS) -> dict[str, Score]:
    if episodes < 0 or not delays or min(delays) < 0:
        raise ValueError("episodes and evaluation delays must be nonnegative")
    brain = _brain(seed)
    schedule = random.Random(seed + 1000)
    mapping = {picture: schedule.choice(MENU) for picture in OLD}
    mapping.update({picture: schedule.choice(MENU) for picture in NEW})
    scores = {
        "Untrained, old pictures": _score(brain, mapping, OLD, seed + 2000, delays),
    }

    def practice(pictures: tuple[str, ...]) -> None:
        lessons = list(product(pictures, TRAIN_DELAYS))
        for index in range(episodes):
            if index % len(lessons) == 0:
                schedule.shuffle(lessons)
            picture, delay = lessons[index % len(lessons)]
            action = _trial(brain, picture, delay, learn=True)
            _reward(brain, action, mapping[picture])

    practice(OLD)
    scores["Old pictures after first training"] = _score(brain, mapping, OLD, seed + 2000, delays)
    practice(NEW)
    scores["Old pictures after new training"] = _score(brain, mapping, OLD, seed + 2000, delays)
    scores["New pictures after new training"] = _score(brain, mapping, NEW, seed + 2000, delays)
    scores["Transient context cleared"] = _score(
        brain, mapping, NEW, seed + 2000, delays, clear_context=True,
    )
    scores["No report cue"] = _score(brain, mapping, NEW, seed + 2000, delays, go=False)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=(11, 22, 33))
    parser.add_argument("--episodes", type=int, default=128, help="reward trials per training block")
    parser.add_argument("--delays", type=int, nargs="+", default=PROBE_DELAYS)
    args = parser.parse_args()
    if args.episodes < 0 or not args.delays or min(args.delays) < 0:
        parser.error("episodes and evaluation delays must be nonnegative")
    totals: dict[str, Score] = {}
    for seed in args.seeds:
        for name, score in run(seed, args.episodes, delays=tuple(args.delays)).items():
            total = totals.setdefault(name, Score())
            total.trials += score.trials
            total.correct += score.correct
            total.silent += score.silent
    print("| Frozen probe | Correct action | Silent at report |")
    print("| --- | ---: | ---: |")
    for name, score in totals.items():
        print(f"| {name} | {score.correct}/{score.trials} | {score.silent}/{score.trials} |")


if __name__ == "__main__":
    main()
