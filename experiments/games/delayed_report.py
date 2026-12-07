"""Learn to report a briefly seen picture after a delay and a common go cue."""

import argparse
import random
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations, product
from typing import Literal

from brain import MotorController, SpikingLattice, SpikingNode
from brain.associations import SpikingAssociations
from brain.lattice import Position
from brain.recurrent_readout import RecurrentReadout, wire_recurrent_readout


OLD, NEW = (0, 1), (2, 3)
PIXELS = tuple((0, index) for index in range(14))
FEATURES = ((0, 1, 2), (3, 4, 5), (0, 6, 7), (3, 8, 9))
WORDS = tuple((1, index) for index in range(len(FEATURES)))
PORTS = tuple((5, index) for index in range(len(FEATURES)))
MOTORS = ((6, 0), (6, 1))
GO = (0, len(PIXELS))
MASKS = tuple(tuple(frozenset(PIXELS[pixel] for pixel in pair) for pair in combinations(features, 2))
              for features in FEATURES)
TRAIN_DELAYS, PROBE_DELAYS = (0, 1, 2, 4), (8, 16, 42)
Control = Literal["intact", "handoff cut", "recurrence cut", "memory cleared", "no go"]
CONTROLS: tuple[Control, ...] = ("handoff cut", "recurrence cut", "memory cleared", "no go")


@dataclass(frozen=True)
class Trial:
    action: int | None
    words: frozenset[Position]
    later_words: frozenset[Position]
    early_motor: bool


@dataclass
class Score:
    trials: int = 0
    correct: int = 0
    recognized: int = 0
    other_recognized: int = 0
    silent: int = 0
    early: int = 0
    order_pairs: int = 0
    order_changes: int = 0


def make_brain(seed: int, *, protect_used: bool) -> tuple[MotorController, SpikingAssociations, RecurrentReadout]:
    signs = SpikingAssociations(PIXELS, WORDS, PORTS, protect_used=protect_used)
    nodes = signs.nodes
    nodes[GO] = SpikingNode((), fixed_infrastructure=True)
    for motor in MOTORS:
        nodes[motor] = SpikingNode((), threshold=0.04, fixed_infrastructure=True)
    memory = wire_recurrent_readout(nodes, PORTS, GO)
    for output in memory.outputs:
        nodes[output].neighbours = MOTORS
        for motor in MOTORS:
            nodes[output].forge_link(motor, 0.20)
    controller = MotorController(SpikingLattice(nodes=nodes, sparse=True), MOTORS, random.Random(seed),
                                 continuous=True)
    return controller, signs, memory


def present(
    controller: MotorController, picture: frozenset[Position], delay: int, *,
    learning: bool = False, distractor: frozenset[Position] = frozenset(),
    clear: frozenset[Position] = frozenset(), go: bool = True,
) -> Trial:
    controller.reset()
    lattice = controller.lattice
    seen = lattice.tick(set(picture))
    for _ in range(5):
        seen.update(lattice.tick())
    words = frozenset(seen.intersection(WORDS))
    later = set()
    for tick in range(delay):
        later.update(lattice.tick(set(distractor) if tick == 0 and distractor else None))
    if clear:
        lattice.reset_activity(preserve=frozenset(lattice.nodes.keys() - clear))
    action = controller.act({GO} if go else set(), learning=learning)
    return Trial(action, words, frozenset(later.intersection(WORDS)), bool((seen | later).intersection(MOTORS)))


def teach_signs(
    lattice: SpikingLattice, signs: SpikingAssociations, group: tuple[int, int],
):
    for _ in range(16):
        for label, mask in product(group, (1, 2)):
            signs.teach(lattice, set(MASKS[label][mask]), label, preserve=frozenset())


def train_actions(
    controller: MotorController, actions: tuple[int, ...],
    group: tuple[int, int], schedule: random.Random, episodes: int,
):
    lessons = list(product(group, (1, 2), TRAIN_DELAYS))
    for index in range(episodes):
        if index % len(lessons) == 0:
            schedule.shuffle(lessons)
        label, mask, delay = lessons[index % len(lessons)]
        trial = present(controller, MASKS[label][mask], delay, learning=True)
        controller.feedback(1.0 if trial.action == actions[label] else -1.0)


def probe(
    controller: MotorController, memory: RecurrentReadout, actions: tuple[int, ...],
    group: tuple[int, int], seed: int, *, control: Control = "intact",
    competing_sign: bool = False, delays: tuple[int, ...] = PROBE_DELAYS,
    observe_trial: Callable[[SpikingLattice, int, int, Position, Trial], None] | None = None,
) -> Score:
    brain = deepcopy(controller)
    brain.rng = random.Random(seed)
    nodes = brain.lattice.nodes
    if control == "handoff cut":
        for source, ring in zip(PORTS, memory.rings, strict=True):
            del nodes[source].links[ring[0]]
    if control == "recurrence cut":
        for ring in memory.rings:
            for index, cell in enumerate(ring):
                del nodes[cell].links[ring[(index + 1) % len(ring)]]
    clear = (frozenset(cell for ring in memory.rings for cell in ring) | frozenset(memory.outputs)
             if control == "memory cleared" else frozenset())

    scores = Score()
    for delay, clutter in product(delays, PIXELS[10:]):
        rng_state = brain.rng.getstate()
        observed_actions = []
        for label, other in (group, group[::-1]):
            picture = MASKS[label][0] | {clutter}
            if competing_sign:
                # Reverse the same two pictures with the motor tie-breaking randomness matched.
                brain.rng.setstate(rng_state)
                distractor = MASKS[other][0] | {clutter}
            else:
                distractor = frozenset({PIXELS[FEATURES[other][0]]})
            trial = present(brain, picture, delay, distractor=distractor, clear=clear, go=control != "no go")
            if observe_trial is not None:
                observe_trial(brain.lattice, label, delay, clutter, trial)
            observed_actions.append(trial.action)
            scores.trials += 1
            scores.correct += trial.action == actions[label]
            scores.recognized += trial.words == {WORDS[label]}
            scores.other_recognized += WORDS[other] in trial.later_words
            scores.silent += trial.action is None
            scores.early += trial.early_motor
        if competing_sign:
            scores.order_pairs += 1
            scores.order_changes += observed_actions[0] != observed_actions[1]
    return scores


def run(
    seed: int, episodes: int, *, protect_used: bool, delays: tuple[int, ...] = PROBE_DELAYS,
) -> dict[str, Score]:
    controller, signs, memory = make_brain(seed, protect_used=protect_used)
    schedule = random.Random(seed + 1000)
    left, right = schedule.randrange(2), schedule.randrange(2)
    actions = (left, 1 - left, right, 1 - right)
    probe_seed = seed + 2000
    scores = {"Untrained, old signs": probe(controller, memory, actions, OLD, probe_seed, delays=delays)}
    teach_signs(controller.lattice, signs, OLD)
    scores["Old signs before motor training"] = probe(controller, memory, actions, OLD, probe_seed, delays=delays)
    train_actions(controller, actions, OLD, schedule, episodes)
    scores["Old signs after first training block"] = probe(controller, memory, actions, OLD, probe_seed, delays=delays)
    teach_signs(controller.lattice, signs, NEW)
    train_actions(controller, actions, NEW, schedule, episodes)
    scores["Old signs after new training"] = probe(controller, memory, actions, OLD, probe_seed, delays=delays)
    scores["New signs after new training"] = probe(controller, memory, actions, NEW, probe_seed, delays=delays)
    for control in CONTROLS:
        scores[control] = probe(controller, memory, actions, NEW, probe_seed, control=control, delays=delays)
    scores["Competing recognized sign"] = probe(controller, memory, actions, NEW, probe_seed,
                                               competing_sign=True, delays=delays)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=(11, 22, 33))
    parser.add_argument("--episodes", type=int, default=128, help="reward trials per training block")
    parser.add_argument("--delays", type=int, nargs="+", default=PROBE_DELAYS, help="blank ticks at evaluation")
    args = parser.parse_args()
    if args.episodes <= 0 or min(args.delays) < 6:
        parser.error("episodes must be positive and each evaluation delay must be at least six ticks")
    for protect_used in (False, True):
        print("\nUse-dependent retention" if protect_used else "\nStandard active-source decay")
        totals: dict[str, Score] = {}
        for seed in args.seeds:
            for name, score in run(seed, args.episodes, protect_used=protect_used,
                                   delays=tuple(args.delays)).items():
                total = totals.setdefault(name, Score())
                total.trials += score.trials
                total.correct += score.correct
                total.recognized += score.recognized
                total.other_recognized += score.other_recognized
                total.silent += score.silent
                total.early += score.early
                total.order_pairs += score.order_pairs
                total.order_changes += score.order_changes
        print("| Frozen probe | Correct action | Correct word | Distractor word | Silent at report | Early motor |")
        print("| --- | ---: | ---: | ---: | ---: | ---: |")
        for name, score in totals.items():
            print(f"| {name} | {score.correct}/{score.trials} | {score.recognized}/{score.trials} "
                  f"| {score.other_recognized}/{score.trials} | {score.silent}/{score.trials} "
                  f"| {score.early}/{score.trials} |")
        competition = totals["Competing recognized sign"]
        print(f"Motor action changed after swapping sign order: {competition.order_changes}/{competition.order_pairs}")


if __name__ == "__main__":
    main()
