"""Scale sparse feature pools and compare assigned and competitive encodings."""

import argparse
import random
import sys
from contextlib import nullcontext
from itertools import combinations
from statistics import mean
from typing import NamedTuple

from brain.lattice import Position
from .scaffolding.encoding import CompetitiveEncoder

from .association_stress import EMPTY, SEEDS, make_circuit


RAW_WIDTH = 24
POOLS = 4
REVERSAL_LIMIT = 400
OMISSIONS = (0, 1, 0, 1, 2, 3)
TRAINING_MASKS = 4
Mask = set[Position]
FIXED_BANK_CHECKPOINTS = (4, 128, 256, 384, 512, 640, 768, 1024, 1536, 2048, 3072)


class Checkpoint(NamedTuple):
    correct: int
    earliest: int
    recent: int
    retained: int
    initially_correct: int
    rival_overlap: float
    trained_cells: float


def assigned_signatures(width: int, count: int, rng: random.Random, overlap: int):
    pool_size = width // POOLS
    codes: list[tuple[int, ...]] = []
    occupied: set[tuple[int, ...]] = set()
    for _ in range(1000 * count):
        code = tuple(index * pool_size + rng.randrange(pool_size) for index in range(POOLS))
        subsets = set(combinations(code, overlap + 1))
        if occupied.isdisjoint(subsets):
            codes.append(code)
            occupied.update(subsets)
            if len(codes) == count:
                return codes
    raise ValueError(f"could not pack {count} assigned patterns into width {width} with overlap {overlap}")


def raw_examples(count: int, rng: random.Random):
    examples = []
    for _ in range(count):
        prototype = tuple(rng.uniform(-1.0, 1.0) for _ in range(RAW_WIDTH))
        examples.append([tuple(value + rng.gauss(0, 0.12) for value in prototype) for _ in OMISSIONS])
    return examples


def omit_feature(signature: tuple[int, ...], omit: int) -> Mask:
    return {(0, feature) for index, feature in enumerate(signature) if index != omit}


def representations(width: int, count: int, seed: int, method: str, overlap: int):
    if method == "assigned":
        signatures = assigned_signatures(width, count, random.Random(seed), overlap)
        return [[omit_feature(signature, omit) for omit in OMISSIONS] for signature in signatures]

    samples = raw_examples(count, random.Random(seed))
    encoder = CompetitiveEncoder(width, pools=POOLS)
    encoder.fit([sample for sign in samples for sample in sign[:TRAINING_MASKS]], random.Random(seed + 1000))
    return [[omit_feature(encoder.encode(sample), omit) for sample, omit in zip(sign, OMISSIONS, strict=True)]
            for sign in samples]


def run(width: int, sizes: tuple[int, ...], seed: int, method: str, overlap: int, repeats: int, permanent: bool,
        *, lattice_setup=None):
    count = max(sizes)
    codes = representations(width, count, seed, method, overlap)
    pixels = tuple((0, index) for index in range(width))
    lattice, circuit, outputs = make_circuit(pixels, count, True, None if permanent else 0.9, sparse=True)
    if lattice_setup is not None:
        lattice = lattice_setup(lattice)
    training = lattice.training_phase if lattice_setup is not None else nullcontext

    def correct(mask: Mask, word: int) -> bool:
        return circuit.read(lattice, mask, preserve=EMPTY) == {circuit.words[word], outputs[word]}

    readings: dict[int, Checkpoint] = {}
    early_size = min(4, count)
    baseline: set[tuple[int, int]] = set()
    for word, variants in enumerate(codes):
        with training():
            for _ in range(repeats):
                for mask in variants[:TRAINING_MASKS]:
                    circuit.teach(lattice, mask, word, preserve=EMPTY, settle=False)
        size = word + 1
        if size not in sizes and size != early_size:
            continue
        scores = [tuple(correct(mask, label) for mask in probes[TRAINING_MASKS:])
                  for label, probes in enumerate(codes[:size])]
        if size == early_size:
            baseline = {(label, index) for label, hits in enumerate(scores) for index, hit in enumerate(hits) if hit}
        if size not in sizes:
            continue
        shared = mean(len(left[TRAINING_MASKS] & right[TRAINING_MASKS])
                      for left, right in combinations(codes[:size], 2))
        support = mean(len(mask & set().union(*probes[:TRAINING_MASKS]))
                       for probes in codes[:size] for mask in probes[TRAINING_MASKS:])
        readings[size] = Checkpoint(
            correct=sum(map(sum, scores)), earliest=sum(map(sum, scores[:4])), recent=sum(map(sum, scores[-4:])),
            retained=sum(scores[label][index] for label, index in baseline), initially_correct=len(baseline),
            rival_overlap=shared, trained_cells=support,
        )

    pair = [word for word in range(min(4, count))
            if all(correct(mask, word) for mask in codes[word][TRAINING_MASKS:])][:2]
    reversal = None
    if len(pair) == 2:
        reversal = REVERSAL_LIMIT + 1
        for cycle in range(1, REVERSAL_LIMIT + 1):
            with training():
                for old, new in zip(pair, reversed(pair)):
                    for mask in codes[old][:TRAINING_MASKS]:
                        circuit.teach(lattice, mask, new, preserve=EMPTY, settle=False)
            if all(correct(mask, new) for old, new in zip(pair, reversed(pair))
                   for mask in codes[old][TRAINING_MASKS:]):
                reversal = cycle
                break
    return readings, reversal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    presets = parser.add_mutually_exclusive_group()
    presets.add_argument("--wide", action="store_true", help="sweep up to 4,096 feature cells and 384 signs")
    presets.add_argument("--fixed-bank", action="store_true", help="hold 4,096 feature cells and train up to 3,072 signs")
    parser.add_argument("--widths", type=int, nargs="+")
    parser.add_argument("--sizes", type=int, nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--encoders", nargs="+", choices=("assigned", "competitive"))
    parser.add_argument("--assigned-overlap", type=int, choices=(1, 2), default=2)
    parser.add_argument("--permanent", action="store_true", help="keep consolidation history through inactivity")
    args = parser.parse_args()
    if args.fixed_bank:
        widths, sizes, encoders = (4096,), FIXED_BANK_CHECKPOINTS, ("competitive",)
    elif args.wide:
        widths, sizes, encoders = (1024, 2048, 4096), (192, 384), ("competitive",)
    else:
        widths, sizes, encoders = (128, 256, 512), (24, 48, 96), ("assigned", "competitive")
    args.widths = args.widths or widths
    args.sizes = args.sizes or sizes
    args.encoders = args.encoders or encoders
    if any(width < POOLS or width % POOLS for width in args.widths) or min(args.sizes) < 2 or args.repeats < 1:
        parser.error("widths must be positive multiples of four, sizes at least two, and repeats positive")

    print(f"{len(args.seeds)} seeds, {args.repeats} repeats, {'permanent' if args.permanent else 'fading'} protection.")
    print("| Encoder | Feature cells | Vocabulary | Held-out recall | First four | Newest four | Initially correct still correct | Rival overlap | Trained cells per probe | Swap cycles by seed |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for method in dict.fromkeys(args.encoders):
        for width in dict.fromkeys(args.widths):
            runs = []
            try:
                for seed in args.seeds:
                    if args.fixed_bank:
                        print(f"Running {method} seed {seed} at width {width}.", file=sys.stderr, flush=True)
                    runs.append(run(width, tuple(args.sizes), seed, method,
                                    args.assigned_overlap, args.repeats, args.permanent))
            except ValueError as error:
                parser.error(str(error))
            for size in sorted(set(args.sizes)):
                rows = [readings[size] for readings, _ in runs]
                count = sum(row.correct for row in rows)
                early = sum(row.earliest for row in rows)
                recent = sum(row.recent for row in rows)
                retained = sum(row.retained for row in rows)
                initially_correct = sum(row.initially_correct for row in rows)
                retention = f"{retained}/{initially_correct}" if initially_correct else "—"
                shared = mean(row.rival_overlap for row in rows)
                support = mean(row.trained_cells for row in rows)
                swap = ", ".join("ineligible" if cycles is None else f">{REVERSAL_LIMIT}"
                                 if cycles > REVERSAL_LIMIT else str(cycles) for _, cycles in runs)
                total = 2 * size * len(runs)
                early_total = 2 * min(4, size) * len(runs)
                print(f"| {method} | {width} | {size} | {count}/{total} | {early}/{early_total} | "
                      f"{recent}/{early_total} | {retention} | {shared:.3f} | {support:.3f} | "
                      f"{swap if size == max(args.sizes) else '—'} |", flush=True)


if __name__ == "__main__":
    main()
