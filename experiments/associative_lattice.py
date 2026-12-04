"""Run the basic A+B, B+C associative recall demonstration."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

from brain import ROWS, COLUMNS, SpikingLattice

STIMULI = {name: {(1, col), (2, col)} for col, name in enumerate("ABCD", start=1)}


def train(lattice: SpikingLattice, experiences: tuple[str, ...], repeats: int):
    for _ in range(repeats):
        for experience in experiences:
            lattice.reset_activity()
            lattice.tick(set().union(*(STIMULI[name] for name in experience)), learning=True)


def experiment(repeats: int):
    untrained = SpikingLattice()
    unpaired = SpikingLattice()
    train(unpaired, ("A", "B", "B", "C"), repeats)
    first_pair = SpikingLattice()
    train(first_pair, ("AB",), repeats)
    paired = SpikingLattice()
    train(paired, ("AB", "BC"), repeats)

    cut = deepcopy(paired)
    for source in STIMULI["B"]:
        for target in STIMULI["C"]:
            cut.nodes[source].links.pop(target, None)

    return [
        ("Untrained, cue A", untrained.probe(STIMULI["A"])),
        ("Unpaired training, cue A", unpaired.probe(STIMULI["A"])),
        ("A+B training, cue A", first_pair.probe(STIMULI["A"])),
        ("A+B and B+C training, cue A", paired.probe(STIMULI["A"])),
        ("A+B and B+C training, cue C", paired.probe(STIMULI["C"])),
        ("A+B and B+C training, unrelated cue D", paired.probe(STIMULI["D"])),
        ("A+B and B+C training, one cell of A", paired.probe({min(STIMULI["A"])})),
        ("B→C links removed, cue A", cut.probe(STIMULI["A"])),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=8, help="presentations of each training experience")
    parser.add_argument("--trace", type=Path, help="optional JSON file of every spike in each probe")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")

    results = experiment(args.repeats)
    print("| Probe | Full patterns firing at ticks 0, 1, 2, 3, 4, 5 |")
    print("| --- | --- |")
    for name, trace in results:
        activity = ["+".join(name for name, cells in STIMULI.items() if cells <= spikes) or "–" for spikes in trace]
        print(f"| {name} | {', '.join(activity)} |")
    if args.trace:
        data = {
            "shape": [ROWS, COLUMNS],
            "stimuli": {name: sorted(cells) for name, cells in STIMULI.items()},
            "probes": {name: [sorted(tick) for tick in trace] for name, trace in results},
        }
        try:
            args.trace.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        except OSError as error:
            parser.error(str(error))


if __name__ == "__main__":
    main()
