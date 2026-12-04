"""Measure whether penalizing incorrect spikes improves picture-to-word recall."""

import argparse
import random
from collections import Counter
from itertools import combinations, permutations

from brain import SpikingLattice
from brain.lattice import Position

from .picture_word import LABELS, classify


PENALTIES = (0.0, 0.15, 0.30, 0.40, 0.65)
VALIDATION_SEEDS = (10, 11, 12)
TEST_SEEDS = (20, 21, 22)
OUTPUT_CELLS = set().union(*LABELS.values())
LABEL_ORDERS = tuple(permutations(LABELS))
PIXELS_PER_CATEGORY = 4
PIXELS = tuple((1, column) for column in range(PIXELS_PER_CATEGORY * len(LABELS)))


def patterns(seed: int, *, exhaustive_ties: bool = False):
    """Split distinct masks within each class and vary where its pixels sit."""
    rng = random.Random(seed)
    pixels = list(PIXELS)
    rng.shuffle(pixels)
    groups = [pixels[start:start + PIXELS_PER_CATEGORY] for start in range(0, len(pixels), PIXELS_PER_CATEGORY)]
    train, validation, test = [], [], []
    for category, group in enumerate(groups):
        background = sorted(set(pixels) - set(group))
        masks = [set(core) | {noise} for core in combinations(group, 3) for noise in background]
        rng.shuffle(masks)
        train.extend((category, mask) for mask in masks[:12])
        validation.extend((category, mask) for mask in masks[12:20])
        test.extend((category, mask) for mask in masks[20:])

    # Tied cues have the same number of active pixels as a labelled mask.
    if exhaustive_ties:
        tied = [set(first + second) for left, right in combinations(groups, 2)
                for first in combinations(left, 2) for second in combinations(right, 2)]
    else:
        tied = [set(rng.sample(left, 2) + rng.sample(right, 2)) for left, right in combinations(groups, 2)]
    return train, validation, test, tied


def picture_lattice(*, retention_floor: float = 0.0) -> SpikingLattice:
    lattice = SpikingLattice(retention_floor=retention_floor)
    for pixel in PIXELS:
        node = lattice.nodes[pixel]
        # Give every input the same candidate outputs before training forms links.
        node.neighbours = tuple(sorted(set(node.neighbours) | OUTPUT_CELLS))
    return lattice


def train_model(
    examples: list[tuple[int, set[Position]]], labels: tuple[str, ...],
    seed: int, repeats: int, penalty: float,
) -> SpikingLattice:
    lattice = picture_lattice()
    rng = random.Random(seed)
    order = examples.copy()
    for _ in range(repeats):
        rng.shuffle(order)
        for category, picture in order:
            expected = LABELS[labels[category]]
            lattice.reset_activity()
            lattice.tick(picture, learning=True)
            fired = lattice.tick(expected, learning=True)
            if penalty:
                for output in (fired & OUTPUT_CELLS) - expected:
                    for pixel in picture:
                        node = lattice.nodes[pixel]
                        synapse = node.links.get(output)
                        if synapse is not None and synapse.plastic:
                            synapse.weight = max(node.retention_floor, synapse.weight - penalty)
    return lattice


def active_words(lattice: SpikingLattice, picture: set[Position]) -> set[str]:
    _, counts = classify(lattice, picture)
    return {word for word, count in counts.items() if count}


def score(lattice: SpikingLattice, examples: list[tuple[int, set[Position]]], labels: tuple[str, ...]):
    results: Counter[str] = Counter()
    for category, picture in examples:
        words = active_words(lattice, picture)
        if words == {labels[category]}:
            results["exact"] += 1
        elif len(words) > 1:
            results["multiple"] += 1
        elif words:
            results["wrong"] += 1
        else:
            results["quiet"] += 1
    return results


def evaluate(
    seeds: tuple[int, ...], repeats: int, penalty: float, *, validation: bool, exhaustive_ties: bool = False,
):
    results: Counter[str] = Counter()
    by_order: dict[tuple[str, ...], Counter[str]] = {order: Counter() for order in LABEL_ORDERS}
    controls: Counter[str] = Counter()
    for seed in seeds:
        training, tuning, held_out, tied = patterns(seed, exhaustive_ties=exhaustive_ties)
        for order in LABEL_ORDERS:
            lattice = train_model(training, order, seed, repeats, penalty)
            counts = score(lattice, tuning if validation else held_out, order)
            by_order[order].update(counts)
            results.update(counts)
            if not validation:
                controls["blank_quiet"] += not active_words(lattice, set())
                controls["blank_total"] += 1
                controls["tied_quiet"] += sum(not active_words(lattice, mask) for mask in tied)
                controls["tied_total"] += len(tied)
    return results, by_order, controls


def select_penalty(repeats: int):
    validation = {
        penalty: evaluate(VALIDATION_SEEDS, repeats, penalty, validation=True)[0]
        for penalty in PENALTIES
    }
    chosen = max(PENALTIES, key=lambda penalty: (
        validation[penalty]["exact"], -validation[penalty]["multiple"], -penalty,
    ))
    return chosen, validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=8, help="training passes over each mask")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")

    chosen, validation = select_penalty(args.repeats)
    print(f"Validation layouts {VALIDATION_SEEDS}, test layouts {TEST_SEEDS}. Selected penalty {chosen:.2f}.")
    print("\n| Stage | Penalty | Correct word alone | Multiple words | Wrong word alone | Quiet |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")

    def print_score(stage: str, penalty: float, counts: Counter[str]):
        total = sum(counts.values())
        cells = " | ".join(f"{counts[key]}/{total}" for key in ("exact", "multiple", "wrong", "quiet"))
        print(f"| {stage} | {penalty:.2f} | {cells} |")

    for penalty, counts in validation.items():
        print_score("Validation", penalty, counts)
    comparisons = {}
    for penalty in dict.fromkeys((0.0, chosen)):
        counts, by_order, controls = evaluate(TEST_SEEDS, args.repeats, penalty, validation=False)
        print_score("Test", penalty, counts)
        comparisons[penalty] = by_order, controls

    print("\n| Penalty | Quiet on blank cues | Quiet on tied cues |")
    print("| ---: | ---: | ---: |")
    for penalty, (_, controls) in comparisons.items():
        print(f"| {penalty:.2f} | {controls['blank_quiet']}/{controls['blank_total']} | "
              f"{controls['tied_quiet']}/{controls['tied_total']} |")

    print("\n| Label permutation | " + " | ".join(f"Exact with {penalty:.2f}" for penalty in comparisons) + " |")
    print("| --- |" + " ---: |" * len(comparisons))
    for order in LABEL_ORDERS:
        scores = [by_order[order] for by_order, _ in comparisons.values()]
        exact = " | ".join(f"{counts['exact']}/{sum(counts.values())}" for counts in scores)
        print(f"| {', '.join(order)} | {exact} |")


if __name__ == "__main__":
    main()
