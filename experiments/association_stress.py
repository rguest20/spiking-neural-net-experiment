"""Measure reversal learning and interference in the integrated visual circuit."""

import argparse
import random
from itertools import combinations

from brain.associations import SpikingAssociations
from brain.lattice import Position, SpikingLattice


RULES = (("Standard", False, None), ("Permanent protection", True, None), ("Fading protection", True, 0.9))
SEEDS = (11, 22, 33)
EMPTY: frozenset[Position] = frozenset()


def make_circuit(pixels: tuple[Position, ...], count: int, protect: bool, decay: float | None, *, sparse: bool = False):
    words = tuple((1, index) for index in range(count))
    outputs = tuple((2, index) for index in range(count))
    circuit = SpikingAssociations(
        pixels, words, outputs, protect_used=protect, protection_decay=decay, compact_inhibition=sparse,
    )
    return SpikingLattice(nodes=circuit.nodes, sparse=sparse), circuit, outputs


def reversal():
    pixels = tuple((0, index) for index in range(4))
    pictures = (set(pixels[:2]), set(pixels[2:]))
    print("| Rule | First reversal with both new words correct | Old link after 25 reversals |")
    print("| --- | ---: | ---: |")
    for name, protect, decay in RULES:
        lattice, circuit, outputs = make_circuit(pixels, 2, protect, decay)
        for _ in range(20):
            for word, picture in enumerate(pictures):
                circuit.teach(lattice, picture, word, preserve=EMPTY)
        old_link = lattice.nodes[pixels[0]].links[circuit.evidence[0]]
        first = None
        early_weight = 0.0
        for cycle in range(1, 401):
            for old_word, picture in enumerate(pictures):
                circuit.teach(lattice, picture, 1 - old_word, preserve=EMPTY)
            if cycle == 25:
                early_weight = old_link.weight
            if first is None and all(
                circuit.read(lattice, picture, preserve=EMPTY) == {circuit.words[1 - word], outputs[1 - word]}
                for word, picture in enumerate(pictures)
            ):
                first = cycle
        print(f"| {name} | {first if first is not None else '>400'} | {early_weight:.3f} |")


def codebook(pixels: tuple[Position, ...], count: int, seed: int):
    patterns = list(combinations(pixels, 4))
    rng = random.Random(seed)
    rng.shuffle(patterns)
    codes: list[list[frozenset[Position]]] = []
    claimed: set[frozenset[Position]] = set()
    for pattern in patterns:
        variants = [frozenset(subset) for subset in combinations(pattern, 3)]
        if claimed.isdisjoint(variants):
            claimed.update(variants)
            rng.shuffle(variants)
            codes.append(variants)
            if len(codes) == count:
                return codes
    raise ValueError(f"could not form {count} labels with distinct three-pixel variants")


def capacity(sizes: tuple[int, ...], repeats: int):
    pixels = tuple((0, index) for index in range(16))
    count = max(sizes)
    print("\n| Rule | Vocabulary | Practised masks | Held-out combinations | First four labels, held-out |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for name, protect, decay in RULES:
        totals = {size: [0, 0, 0] for size in sizes}
        for seed in SEEDS:
            codes = codebook(pixels, count, seed)
            lattice, circuit, outputs = make_circuit(pixels, count, protect, decay)
            for index, variants in enumerate(codes):
                for _ in range(repeats):
                    for mask in variants[:3]:
                        circuit.teach(lattice, set(mask), index, preserve=EMPTY)
                size = index + 1
                if size in totals:
                    for label, tests in enumerate(codes[:size]):
                        expected = {circuit.words[label], outputs[label]}
                        for variant, mask in enumerate(tests):
                            correct = circuit.read(lattice, set(mask), preserve=EMPTY) == expected
                            totals[size][variant == 3] += correct
                            if label < 4 and variant == 3:
                                totals[size][2] += correct
        for size in sorted(totals):
            practised, held_out, early = totals[size]
            total = size * len(SEEDS)
            print(f"| {name} | {size} | {practised}/{3 * total} | {held_out}/{total} | "
                  f"{early}/{min(4, size) * len(SEEDS)} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=(4, 8, 16, 24))
    parser.add_argument("--repeats", type=int, default=8)
    args = parser.parse_args()
    if min(*args.sizes, args.repeats) < 1:
        parser.error("sizes and repeats must be positive")
    reversal()
    try:
        capacity(tuple(args.sizes), args.repeats)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
