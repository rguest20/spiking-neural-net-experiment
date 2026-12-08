"""Probe associative cross-linking through generic local relay connectivity."""

import argparse
from copy import deepcopy
from itertools import product

from brain.options import CONTEXT_MODES
from experiments.context_fixed_budget import new_brain


def build(seed, mode):
    brain = new_brain(seed, mode)
    research = brain.research
    relays = sorted(position for position in research.nodes if position[0] == -1)
    # Explicit construction control: give each relay generic local relay contacts.
    for index, source in enumerate(relays):
        neighbours = tuple(relays[other] for other in range(max(0, index - 3), min(len(relays), index + 4))
                           if other != index)
        research.set_node(source, neighbours=[*research.nodes[source].neighbours, *neighbours])
    return brain, tuple(frozenset(relays[index:index + 2]) for index in range(0, 8, 2))


def train(brain, patterns, experiences, repeats, *, idle_ticks=0):
    for _ in range(repeats):
        for indices in experiences:
            brain.research.reset_activity()
            brain.research.reset_context()
            stimulus = set().union(*(patterns[index] for index in indices))
            brain.research.tick(stimulus, learn=True)
            for _ in range(idle_ticks):
                brain.research.tick()


def probe(brain, pattern, groups):
    copy = deepcopy(brain)
    copy.research.reset_activity()
    copy.research.reset_context()
    copy.research.tick(set(pattern))
    result = set()
    for _ in range(5):
        result.update(copy.research.tick())
    return tuple(index for index, group in enumerate(groups) if group <= result)


def run(seed, mode, repeats):
    brain, patterns = build(seed, mode)
    unpaired = deepcopy(brain)
    first_pair = deepcopy(brain)
    paired = deepcopy(brain)
    train(unpaired, patterns, ((0,), (1,), (1,), (2,)), repeats)
    train(first_pair, patterns, ((0, 1),), repeats, idle_ticks=3)
    train(paired, patterns, ((0, 1), (1, 2)), repeats, idle_ticks=1)
    cut = deepcopy(paired)
    for source in patterns[1]:
        for target in patterns[2]:
            cut.research.remove_link(source, target)
    return {
        "seed": seed, "mode": mode, "nodes": len(brain.research.nodes),
        "untrained_A": probe(brain, patterns[0], patterns),
        "unpaired_A": probe(unpaired, patterns[0], patterns),
        "AB_only_A": probe(first_pair, patterns[0], patterns),
        "AB_BC_A": probe(paired, patterns[0], patterns),
        "AB_BC_C": probe(paired, patterns[2], patterns),
        "AB_BC_D": probe(paired, patterns[3], patterns),
        "BC_cut_A": probe(cut, patterns[0], patterns),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=(17, 29, 47))
    parser.add_argument("--modes", nargs="+", choices=CONTEXT_MODES,
                        default=("off", "tags", "transmission", "plasticity", "combined", "full"))
    parser.add_argument("--repeats", type=int, default=8)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    for seed, mode in product(args.seeds, args.modes):
        print(run(seed, mode, args.repeats))


if __name__ == "__main__":
    main()
