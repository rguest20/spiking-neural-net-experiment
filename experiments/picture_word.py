"""Learn small synthetic picture-to-word associations through co-firing."""

import argparse
import random

from brain import SpikingLattice


LABELS = {"horse": {(2, 1)}, "dog": {(2, 5)}, "car": {(2, 9)}}
PICTURES = {
    "horse": [
        {(1, 0), (1, 1), (1, 2), (1, 3)},
        {(1, 0), (1, 1), (1, 2), (1, 4)},
        {(1, 0), (1, 1), (1, 3), (1, 4)},
    ],
    "dog": [
        {(1, 4), (1, 5), (1, 6), (1, 7)},
        {(1, 4), (1, 5), (1, 6), (1, 8)},
        {(1, 4), (1, 5), (1, 7), (1, 8)},
    ],
    "car": [
        {(1, 8), (1, 9), (1, 10), (1, 11)},
        {(1, 8), (1, 9), (1, 10), (1, 6)},
        {(1, 8), (1, 9), (1, 11), (1, 6)},
    ],
}


def classify(lattice: SpikingLattice, picture: set[tuple[int, int]]) -> tuple[str, dict[str, int]]:
    trace = lattice.probe(picture)
    counts = {label: sum(target <= spikes for spikes in trace) for label, target in LABELS.items()}
    winner = max(counts, key=counts.get)
    return (winner if counts[winner] else "abstain"), counts


def run(repeats: int, dropout: float, permutation: tuple[str, ...] = ("horse", "dog", "car")):
    lattice = SpikingLattice()
    for _ in range(repeats):
        for label, pictures in PICTURES.items():
            for picture in pictures[:2]:
                lattice.reset_activity()
                lattice.tick(picture, learning=True)
                lattice.tick(LABELS[permutation[list(PICTURES).index(label)]], learning=True)

    scores = {}
    rng = random.Random(42)
    for label, pictures in PICTURES.items():
        scores[label] = [
            classify(lattice, {cell for cell in picture if rng.random() >= dropout})[0]
            for picture in pictures
        ]
    return scores, lattice


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.0, help="fraction of picture cells omitted during recall")
    args = parser.parse_args()
    if args.repeats < 1 or not 0 <= args.dropout < 1:
        parser.error("repeats must be positive and dropout must be in [0, 1)")
    scores, _ = run(args.repeats, args.dropout)
    print(f"Recall with {args.dropout:.0%} pixel dropout")
    seen_correct = sum(scores[label][index] == label for label in scores for index in range(2))
    heldout_correct = sum(scores[label][2] == label for label in scores)
    print(f"Training-picture recall: {seen_correct}/6 ({seen_correct / 6:.1%})")
    print(f"Held-out variant recall: {heldout_correct}/3 ({heldout_correct / 3:.1%})")
    print("| Picture label | Predictions |")
    print("| --- | --- |")
    for label, predictions in scores.items():
        print(f"| {label} | {', '.join(predictions)} |")
    permutation = ("dog", "car", "horse")
    permuted, _ = run(args.repeats, 0.0, permutation)
    permutation_accuracy = sum(
        prediction == permutation[list(PICTURES).index(label)]
        for label, predictions in permuted.items() for prediction in predictions
    )
    print(f"Permuted pairings followed: {permutation_accuracy}/9 ({permutation_accuracy / 9:.1%})")


if __name__ == "__main__":
    main()
