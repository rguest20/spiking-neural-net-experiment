"""Test autonomous sleep and replay on sequential, overlapping sign lessons."""

import argparse
import random
from collections import Counter
from copy import deepcopy
from itertools import product

from brain.associations import SpikingAssociations
from brain.sleep_replay import DEFAULT_STABLE_DECAY, ReplayNode, ReplaySynapse, SleepLattice
from .delayed_report import MASKS, NEW, OLD, PIXELS, PORTS, WORDS


CONDITIONS = {
    "wake only": (None, None, True),
    "timer": (48, None, True),
    "saturation": (None, 10, True),
    "both": (48, 10, True),
    "timer without replay": (48, None, False),
    "saturation without replay": (None, 10, False),
}
EMPTY = frozenset()


def make_brain(
    seed: int, condition: str, *, stable_decay: float = DEFAULT_STABLE_DECAY,
    homeostatic_topology: bool = False,
) -> tuple[SleepLattice, SpikingAssociations]:
    wake_limit, saturation_limit, replay = CONDITIONS[condition]
    signs = SpikingAssociations(PIXELS, WORDS, PORTS, protect_used=False)
    for cell in PIXELS:
        signs.nodes[cell] = ReplayNode(signs.evidence)
    for cell in signs.evidence:
        node = signs.nodes[cell]
        signs.nodes[cell] = ReplayNode((*node.neighbours, *PIXELS), links=node.links, refractory_ticks=1)
    brain = SleepLattice(signs.nodes, signs.evidence, PIXELS, random.Random(seed),
                         wake_limit=wake_limit, saturation_limit=saturation_limit, replay=replay,
                         stable_decay=stable_decay, homeostatic_topology=homeostatic_topology,
                         topology_seed=seed ^ 0x6A09E667)
    return brain, signs


def teach(
    brain: SleepLattice, signs: SpikingAssociations, group: tuple[int, int],
    rng: random.Random, rounds: int, *, targets: tuple[int, int] | None = None,
):
    examples = list(product(zip(group, targets or group, strict=True), (1, 2)))
    for round_index in range(rounds):
        rng.shuffle(examples)
        for (label, target), mask in examples:
            brain.reset_activity()
            picture = set(MASKS[label][mask])
            if round_index < len(PIXELS[10:]):
                picture.add(PIXELS[10 + round_index])
            signs.teach(brain, picture, target, preserve=EMPTY, continuous=True)


def score(
    brain: SleepLattice, signs: SpikingAssociations, group: tuple[int, int],
    *, targets: tuple[int, int] | None = None, stable_only: bool = False,
) -> int:
    probe = deepcopy(brain)
    probe.sleep_enabled = False
    if stable_only:
        for node in probe.replay_nodes:
            for link in node.links.values():
                if isinstance(link, ReplaySynapse):
                    link.labile = 0.0
                    link.refresh_weight()
    return sum(signs.read(probe, set(MASKS[label][0]) | {clutter}, preserve=EMPTY)
               == {WORDS[target], PORTS[target]}
               for (label, target), clutter in product(zip(group, targets or group, strict=True), PIXELS[10:]))


def mixed_reversal_probe(
    brain: SleepLattice, signs: SpikingAssociations, rng: random.Random, rounds: int,
) -> Counter[str]:
    teach(brain, signs, NEW, rng, rounds)
    before = score(brain, signs, OLD)
    other_before = score(brain, signs, NEW)
    swapped = OLD[::-1]
    for label, target in zip(OLD, swapped, strict=True):
        brain.reset_activity()
        signs.teach(brain, set(MASKS[label][1]), target, preserve=EMPTY, continuous=True)
    single = score(brain, signs, OLD)
    teach(brain, signs, OLD, rng, rounds, targets=swapped)
    corrected = score(brain, signs, OLD, targets=swapped)
    corrected_stable = score(brain, signs, OLD, targets=swapped, stable_only=True)
    other_corrected = score(brain, signs, NEW)
    teach(brain, signs, OLD, rng, rounds)
    return Counter(old_before=before, other_before=other_before, single=single, corrected=corrected,
                   corrected_stable=corrected_stable, other_corrected=other_corrected, restored=score(brain, signs, OLD),
                   other_restored=score(brain, signs, NEW))


def run(
    seed: int, condition: str, rounds: int, *, reversal: bool = False, mixed_reversal: bool = False,
    stable_decay: float = DEFAULT_STABLE_DECAY, homeostatic_topology: bool = False,
) -> Counter[str]:
    brain, signs = make_brain(seed, condition, stable_decay=stable_decay,
                              homeostatic_topology=homeostatic_topology)
    rng = random.Random(seed + 1000)
    teach(brain, signs, OLD, rng, rounds)
    if mixed_reversal:
        return mixed_reversal_probe(brain, signs, rng, rounds)
    before = score(brain, signs, OLD)
    if reversal:
        teach(brain, signs, OLD, rng, rounds, targets=OLD[::-1])
        return Counter(old_before=before, corrected=score(brain, signs, OLD, targets=OLD[::-1]),
                       original=score(brain, signs, OLD))
    teach(brain, signs, NEW, rng, rounds)
    plastic_links = [link for node in brain.nodes.values() for link in node.links.values()
                     if isinstance(link, ReplaySynapse)]
    stable = sum(link.stable >= 0.5 for link in plastic_links)
    return Counter(old_before=before, old_after=score(brain, signs, OLD), new_after=score(brain, signs, NEW),
                   stable_links=stable, live_links=len(plastic_links), pruned=brain.pruned_links, **brain.sleep_counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=(11, 22, 33))
    parser.add_argument("--rounds", type=int, default=24)
    parser.add_argument("--conditions", nargs="+", choices=tuple(CONDITIONS), default=tuple(CONDITIONS))
    parser.add_argument("--stable-decay", type=float, default=DEFAULT_STABLE_DECAY,
                        help="stable weight lost per qualifying contradiction, zero disables weakening")
    parser.add_argument("--homeostatic-topology", action="store_true",
                        help="compare local sleep-time grid growth and contraction")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--reversal", action="store_true", help="swap the labels of the old signs")
    modes.add_argument("--mixed-reversal", action="store_true",
                       help="swap and restore the old labels while testing retention of overlapping new signs")
    args = parser.parse_args()
    if args.rounds < 1 or not 0 <= args.stable_decay < 1:
        parser.error("teaching rounds must be positive and stable decay must be in [0, 1)")
    count = len(args.seeds) * len(OLD) * len(PIXELS[10:])
    if args.mixed_reversal:
        columns = ("old_before", "other_before", "single", "corrected", "corrected_stable",
                   "other_corrected", "restored", "other_restored")
        print("| Condition | Old before | Other before | Old after one correction | Correct after swap "
              "| Correct after swap, stable only | Other after swap | Correct after restoring | Other after restoring |")
        print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    elif args.reversal:
        print("| Condition | Correct before swap | Correct after swap | Original label after swap |")
        print("| --- | ---: | ---: | ---: |")
    else:
        print("| Condition | Old before | Old after | New after | Timer sleeps | Saturation sleeps "
              "| Stable links | Live plastic links | Prune events |")
        print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for condition in args.conditions:
        scores = Counter()
        for seed in args.seeds:
            scores.update(run(seed, condition, args.rounds, reversal=args.reversal,
                              mixed_reversal=args.mixed_reversal, stable_decay=args.stable_decay,
                              homeostatic_topology=args.homeostatic_topology))
        if args.mixed_reversal:
            print(f"| {condition} | " + " | ".join(f"{scores[column]}/{count}" for column in columns) + " |")
        elif args.reversal:
            print(f"| {condition} | {scores['old_before']}/{count} | {scores['corrected']}/{count} | "
                  f"{scores['original']}/{count} |")
        else:
            print(f"| {condition} | {scores['old_before']}/{count} | {scores['old_after']}/{count} | "
                  f"{scores['new_after']}/{count} | {scores['timer']} | {scores['saturation']} | "
                  f"{scores['stable_links']} | {scores['live_links']} | {scores['pruned']} |")


if __name__ == "__main__":
    main()
