"""Compare lateral inhibition with the picture-to-word penalty benchmark."""

import argparse
import random
from collections import Counter

from brain.competition import build_competition
from brain.lattice import Position

from .picture_word import LABELS
from .picture_word_benchmark import (
    LABEL_ORDERS, PIXELS, TEST_SEEDS, active_words, evaluate, patterns, picture_lattice, score, select_penalty,
)


WORD_CELLS = {word: next(iter(cells)) for word, cells in LABELS.items()}
THRESHOLDS = (0.9, 1.35, 1.95)


def learn_evidence(
    examples: list[tuple[int, set[Position]]], labels: tuple[str, ...], seed: int, repeats: int,
) -> dict[Position, dict[Position, float]]:
    """Estimate each pixel's co-firing frequency for the presented word."""
    lattice = picture_lattice(retention_floor=0.04)
    presentations: Counter[Position] = Counter()
    order = examples.copy()
    rng = random.Random(seed)
    for _ in range(repeats):
        rng.shuffle(order)
        for category, picture in order:
            output = WORD_CELLS[labels[category]]
            lattice.reset_activity()
            lattice.tick(picture | {output}, learning=True)
            presentations[output] += 1

    return {
        pixel: {
            output: synapse.reinforcements / presentations[output]
            for output, synapse in lattice.nodes[pixel].links.items()
            if output in presentations
        }
        for pixel in PIXELS
    }


def compare_circuits(repeats: int):
    results: dict[bool, Counter[str]] = {False: Counter(), True: Counter()}
    controls: dict[bool, Counter[str]] = {False: Counter(), True: Counter()}
    outputs = tuple(WORD_CELLS.values())
    for seed in TEST_SEEDS:
        training, _, held_out, tied = patterns(seed, exhaustive_ties=True)
        for order in LABEL_ORDERS:
            evidence = learn_evidence(training, order, seed, repeats)
            for inhibition in (False, True):
                lattice = build_competition(evidence, outputs, THRESHOLDS, inhibition=inhibition)
                results[inhibition].update(score(lattice, held_out, order))
                control = controls[inhibition]
                control["blank_quiet"] += not active_words(lattice, set())
                control["blank_total"] += 1
                control["tied_quiet"] += sum(not active_words(lattice, cue) for cue in tied)
                control["tied_total"] += len(tied)
    return results, controls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=8, help="training passes over each picture")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")

    chosen, _ = select_penalty(args.repeats)
    penalty_scores, _, penalty_controls = evaluate(
        TEST_SEEDS, args.repeats, chosen, validation=False, exhaustive_ties=True,
    )
    scores, controls = compare_circuits(args.repeats)
    print(f"Test layouts {TEST_SEEDS}, all six label assignments, relay thresholds {THRESHOLDS}.")
    print("\n| Condition | Correct word alone | Multiple words | Wrong word alone | Quiet | Blank quiet | Tied quiet |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, counts, control in (
        (f"Training penalty {chosen:.2f}", penalty_scores, penalty_controls),
        ("Same positive evidence, inhibition disconnected", scores[False], controls[False]),
        ("Same positive evidence, lateral inhibition", scores[True], controls[True]),
    ):
        total = sum(counts.values())
        cells = " | ".join(f"{counts[key]}/{total}" for key in ("exact", "multiple", "wrong", "quiet"))
        print(f"| {name} | {cells} | {control['blank_quiet']}/{control['blank_total']} | "
              f"{control['tied_quiet']}/{control['tied_total']} |")


if __name__ == "__main__":
    main()
