"""Compare forgetting rules that act on inactive links or active, unsuccessful links."""

import argparse

from brain import SpikingLattice

from .associative_lattice import STIMULI, train


def active_patterns(lattice: SpikingLattice, cue: str) -> list[str]:
    trace = lattice.probe(STIMULI[cue])
    return [
        "+".join(name for name, cells in STIMULI.items() if cells <= spikes)
        for spikes in trace
        if any(cells <= spikes for cells in STIMULI.values())
    ]


def run(repeats: int, gap: int, refresh: int):
    schedules = {
        "blocked": ["AB"] * repeats + ["BC"] * repeats,
        "interleaved": [pair for _ in range(repeats) for pair in ("AB", "BC")],
    }
    results = []
    for schedule_name, schedule in schedules.items():
        rules = (("global-prune", 0.0, False, 0.01, True),
                 ("active-source", 0.0, False, 0.01, False),
                 ("active-source-floor", 0.04, False, 0.01, False),
                 ("active-source-protected", 0.0, True, 0.007, False))
        for rule_name, floor, protect_used, protection_rate, global_decay in rules:
            lattice = SpikingLattice(retention_floor=floor, protect_used=protect_used,
                                     protection_rate=protection_rate, global_decay=global_decay)
            train(lattice, tuple(schedule), 1)
            before_gap = active_patterns(lattice, "A")
            train(lattice, tuple("CD" for _ in range(gap)), 1)
            after_gap = active_patterns(lattice, "A")
            train(lattice, tuple("AB" for _ in range(refresh)), 1)
            after_refresh = active_patterns(lattice, "A")
            links = sum(len(node.links) for node in lattice.nodes.values())
            results.append((schedule_name, rule_name, before_gap, after_gap, after_refresh, links))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=40)
    parser.add_argument("--gap", type=int, default=80)
    parser.add_argument("--refresh", type=int, default=1)
    args = parser.parse_args()
    if min(args.repeats, args.gap, args.refresh) < 1:
        parser.error("repeats, gap, and refresh must be positive")
    print("| Schedule | Rule | Before gap | After unrelated training | After refresher | Links |")
    print("| --- | --- | --- | --- | --- | ---: |")
    for schedule, rule, before, after, refreshed, links in run(args.repeats, args.gap, args.refresh):
        show = lambda patterns: " → ".join(patterns) if patterns else "quiet"
        print(f"| {schedule} | {rule} | {show(before)} | {show(after)} | {show(refreshed)} | {links} |")


if __name__ == "__main__":
    main()
