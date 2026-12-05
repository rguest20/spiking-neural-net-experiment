"""Test whether decaying synaptic state lets the lattice learn which sign came first."""

import argparse
import random
from copy import deepcopy
from dataclasses import dataclass
from itertools import product
from statistics import mean
from typing import Literal

from brain import MotorController, SpikingNode
from brain.lattice import Position
from brain.read_traces import ReadTrace, ReadTraceLattice
from .delayed_report import (
    GO, MASKS, MOTORS, NEW, OLD, PIXELS, PORTS, make_brain, probe, teach_signs, train_actions,
)


Rule = Literal["first", "last"]
Pair = tuple[int, int]
Picture = frozenset[Position]
TRAIN_GAPS, TRAIN_DELAYS = (6, 10, 16), (7, 12, 20)
PROBE_GAPS, PROBE_DELAYS = (7, 13, 19), (8, 18, 33, 64, 112)


@dataclass
class Score:
    correct: int = 0
    trials: int = 0
    silent: int = 0
    action_changes: int = 0
    drive_changes: int = 0


@dataclass(frozen=True)
class Result:
    single_before: int
    single_after: int
    before: dict[int, Score]
    after: dict[int, Score]
    equalized: dict[int, Score]


def add_read_traces(controller: MotorController, *, enabled: bool, decays: tuple[float, ...]):
    nodes = controller.lattice.nodes
    read = nodes[GO]
    traces = []
    row = 1 + max(position[0] for position in nodes)
    for writer_index, writer in enumerate(PORTS):
        for bank, decay in enumerate(decays):
            for tier in range(1, 11):
                target = (row + writer_index, bank * 10 + tier)
                node = nodes[target] = SpikingNode(MOTORS, threshold=1.0 + 0.8 ** tier)
                read.neighbours += (target,)
                read.forge_link(target, 1.0, plastic=False)
                traces.append(ReadTrace(writer, GO, target, decay))
                for motor in MOTORS:
                    node.forge_link(motor, 0.20)
    controller.lattice = ReadTraceLattice(nodes, tuple(traces) if enabled else ())


def present(
    controller: MotorController, first: Picture, last: Picture, gap: int, delay: int, *,
    learning: bool = False, equalize: bool = False,
) -> int | None:
    controller.reset()
    lattice = controller.lattice
    lattice.tick(set(first))
    for _ in range(gap - 1):
        lattice.tick()
    lattice.tick(set(last))
    for _ in range(delay - 1):
        lattice.tick()
    if equalize:
        # Diagnostic only. Preserve total facilitation while removing differences in trace strength.
        for decay in {trace.decay for trace in lattice.traces}:
            active = [trace for trace, level in lattice.traces.items() if level and trace.decay == decay]
            if active:
                shared = mean(lattice.traces[trace] for trace in active)
                for trace in active:
                    lattice.traces[trace] = shared
    return controller.act({GO}, learning=learning)


def train_order(
    controller: MotorController, practice: tuple[Pair, Pair], actions: tuple[int, ...],
    rule: Rule, rng: random.Random, episodes: int, *, interleave: bool,
):
    orders = (*practice, *(pair[::-1] for pair in practice))
    lessons = list(product(orders, TRAIN_GAPS, TRAIN_DELAYS, (1, 2), (1, 2)))
    for index in range(episodes):
        offset = index % len(lessons)
        if not offset:
            rng.shuffle(lessons)
        (first, last), gap, delay, first_mask, last_mask = lessons[offset]
        action = present(controller, MASKS[first][first_mask], MASKS[last][last_mask], gap, delay, learning=True)
        target = actions[first if rule == "first" else last]
        controller.feedback(1.0 if action == target else -1.0)
        if interleave:
            # Match the timing of the paired trial and omit one of the signs.
            keep_first = bool(rng.getrandbits(1))
            first_picture = MASKS[first][first_mask] if keep_first else frozenset()
            last_picture = frozenset() if keep_first else MASKS[last][last_mask]
            action = present(controller, first_picture, last_picture, gap, delay, learning=True)
            controller.feedback(1.0 if action == actions[first if keep_first else last] else -1.0)


def score_order(
    controller: MotorController, held_out: tuple[Pair, Pair], actions: tuple[int, ...],
    rule: Rule, seed: int, *, equalize: bool = False,
) -> dict[int, Score]:
    brain = deepcopy(controller)
    brain.rng = random.Random(seed)
    scores = {delay: Score() for delay in PROBE_DELAYS}
    for (first, last), gap, delay, clutter in product(held_out, PROBE_GAPS, PROBE_DELAYS, PIXELS[10:]):
        first_picture, last_picture = (MASKS[label][0] | {clutter} for label in (first, last))
        saved_rng = brain.rng.getstate()
        action = present(brain, first_picture, last_picture, gap, delay, equalize=equalize)
        drive = tuple(brain.lattice.last_drive.get(motor, 0.0) for motor in MOTORS)
        brain.rng.setstate(saved_rng)
        swapped = present(brain, last_picture, first_picture, gap, delay, equalize=equalize)
        swapped_drive = tuple(brain.lattice.last_drive.get(motor, 0.0) for motor in MOTORS)
        target = actions[first if rule == "first" else last]
        score = scores[delay]
        score.trials += 2
        score.correct += (action == target) + (swapped == 1 - target)
        score.silent += (action is None) + (swapped is None)
        score.action_changes += action is not None and swapped is not None and action != swapped
        score.drive_changes += any(abs(a - b) > 1e-9 for a, b in zip(drive, swapped_drive, strict=True))
    return scores


def run(
    seed: int, episodes: int, rule: Rule, *, traces: bool,
    interleave: bool = False, sequence_rate: float = 0.12, warmup_traces: bool = False,
    trace_decays: tuple[float, ...] = (0.97,),
) -> Result:
    schedule = random.Random(seed + 1000)
    labels = list(OLD + NEW)
    schedule.shuffle(labels)
    a, b, c, d = labels
    actions = tuple(int(label in (b, d)) for label in range(len(labels)))
    practice, held_out = ((a, b), (c, d)), ((a, d), (c, b))
    controller, signs, memory = make_brain(seed, protect_used=True)
    controller.exploration_current = 16.0 if len(trace_decays) == 1 else 24.0 * len(trace_decays)
    if warmup_traces:
        add_read_traces(controller, enabled=traces, decays=trace_decays)
    for group in (OLD, NEW):
        teach_signs(controller.lattice, signs, group)
        train_actions(controller, actions, group, schedule, 128)
    if not warmup_traces:
        add_read_traces(controller, enabled=traces, decays=trace_decays)

    def single_report() -> int:
        return sum(probe(controller, memory, actions, group, seed + 2000).correct for group in (OLD, NEW))

    single_before = single_report()
    before = score_order(controller, held_out, actions, rule, seed + 2000)
    controller.rate = sequence_rate
    train_order(controller, practice, actions, rule, schedule, episodes, interleave=interleave)
    after = score_order(controller, held_out, actions, rule, seed + 2000)
    equalized = score_order(controller, held_out, actions, rule, seed + 2000, equalize=True) if traces else {}
    return Result(single_before, single_report(), before, after, equalized)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=(11, 22, 33))
    parser.add_argument("--episodes", type=int, default=2048)
    parser.add_argument("--rules", nargs="+", choices=("first", "last"), default=("first", "last"))
    parser.add_argument("--sequence-rate", type=float, default=0.12)
    parser.add_argument("--trace-decay", type=float, nargs="+", default=(0.97,))
    parser.add_argument("--interleave", action="store_true", help="follow each paired trial with a single sign")
    parser.add_argument("--warmup-traces", action="store_true", help="enable the read traces during single-sign warm-up")
    args = parser.parse_args()
    if args.episodes < 0 or not 0 <= args.sequence_rate <= 1 or any(not 0 <= d < 1 for d in args.trace_decay):
        parser.error("episodes must be nonnegative, sequence rate in [0, 1], and trace decay in [0, 1)")
    for rule, traces in product(args.rules, (False, True)):
        summaries = [run(seed, args.episodes, rule, traces=traces, interleave=args.interleave,
                         sequence_rate=args.sequence_rate, warmup_traces=args.warmup_traces,
                         trace_decays=tuple(args.trace_decay))
                     for seed in args.seeds]
        print(f"\nReport the {rule} sign | Synaptic traces {'on' if traces else 'off'}")
        print("Delay  Before training  After training  Different action  Different drive  Silent  Equalized")
        for delay in PROBE_DELAYS:
            before = [row.before[delay] for row in summaries]
            after = [row.after[delay] for row in summaries]
            trials = sum(score.trials for score in after)
            correct_before = sum(score.correct for score in before)
            correct_after = sum(score.correct for score in after)
            actions_changed = sum(score.action_changes for score in after)
            drive_changed = sum(score.drive_changes for score in after)
            silent = sum(score.silent for score in after)
            equalized = f"{sum(row.equalized[delay].correct for row in summaries)}/{trials}" if traces else "—"
            print(f"{delay:5}  {correct_before:4}/{trials:<11}  {correct_after:4}/{trials:<10}  "
                  f"{actions_changed:4}/{trials // 2:<11}  {drive_changed:4}/{trials // 2:<10}  "
                  f"{silent:4}  {equalized}")
        print(f"Single signs before → after: {sum(row.single_before for row in summaries)} → "
              f"{sum(row.single_after for row in summaries)} / {48 * len(args.seeds)}")


if __name__ == "__main__":
    main()
