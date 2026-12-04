"""Test whether overlapping experiences produce associative recall in a spiking lattice."""

import argparse
import json
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path


Position = tuple[int, int]
ROWS, COLUMNS = 4, 12
STIMULI = {name: {(1, col), (2, col)} for col, name in enumerate("ABCD", start=1)}


@dataclass
class Synapse:
    weight: float
    plastic: bool = True
    reinforcements: int = 0
    protection: float = 0.0


@dataclass(frozen=True)
class InhibitoryFanout:
    """Shared representation of equal fixed connections to all but one target."""

    targets: tuple[Position, ...]
    exempt: Position
    weight: float


@dataclass
class SpikingNode:
    neighbours: tuple[Position, ...]
    inhibitory: bool = False
    retention_floor: float = 0.0
    protect_used: bool = False
    protection_rate: float = 0.01
    protection_decay: float | None = None
    global_decay: bool = False
    links: dict[Position, Synapse] = field(default_factory=dict)
    potential: float = 0.0
    refractory: int = 0
    threshold: float = 1.0
    refractory_ticks: int = 2
    fanout: InhibitoryFanout | None = None

    def forge_link(self, target: Position, weight: float, *, plastic: bool = True):
        if target not in self.neighbours:
            raise ValueError(f"{target} is outside the node's neighbourhood")
        self.links.setdefault(target, Synapse(weight, plastic))

    def integrate(self, drive: float, *, inhibited: bool = False) -> bool:
        if self.refractory:
            self.refractory -= 1
            return False
        self.potential = max(0.0, self.potential * 0.6 + drive)
        if inhibited or self.potential < self.threshold:
            return False
        self.potential = 0.0
        self.refractory = self.refractory_ticks
        return True

    def learn(self, spikes: set[Position], excitatory_spikes: set[Position], fired: bool, trace: float):
        for target, synapse in list(self.links.items()):
            if synapse.plastic and (self.global_decay or fired) and target not in spikes:
                decay = 0.95
                if self.protect_used:
                    protection = synapse.reinforcements
                    if self.protection_decay is not None:
                        synapse.protection *= self.protection_decay
                        protection = synapse.protection
                    decay += min(0.049, protection * self.protection_rate)
                synapse.weight = max(self.retention_floor, synapse.weight * decay)
                if self.retention_floor == 0 and synapse.weight < 0.05:
                    del self.links[target]
        if self.inhibitory or (not fired and trace < 0.25):
            return
        for target in self.neighbours:
            if target in excitatory_spikes:
                if fired:
                    self.potentiate(target, 0.25)
                if trace >= 0.25:
                    self.potentiate(target, 0.25 * trace)

    def potentiate(self, target: Position, amount: float):
        self.forge_link(target, 0.0)
        synapse = self.links[target]
        if synapse.plastic:
            synapse.weight = min(0.65, synapse.weight + amount)
            synapse.reinforcements += 1
            if self.protect_used and self.protection_decay is not None and self.protection_rate > 0:
                synapse.protection = min(0.049 / self.protection_rate, synapse.protection + 1.0)


class SpikingLattice:
    def __init__(
        self, retention_floor: float = 0.0, protect_used: bool = False,
        protection_rate: float = 0.01, global_decay: bool = False,
        *, nodes: dict[Position, SpikingNode] | None = None, sparse: bool = False,
    ):
        if not 0 <= retention_floor < 0.65:
            raise ValueError("retention floor must be between 0 and 0.65")
        self.spikes: set[Position] = set()
        self.eligibility: dict[Position, float] = {}
        self.pending: set[Position] | None = set() if sparse else None
        self.global_learners: set[Position] = set()
        if nodes is not None:
            self.nodes = nodes
            if self.pending is not None:
                self.pending.update(position for position, node in nodes.items() if node.potential or node.refractory)
                self.global_learners.update(position for position, node in nodes.items() if node.global_decay)
            return
        self.nodes: dict[Position, SpikingNode] = {}
        for row in range(ROWS):
            for col in range(COLUMNS):
                neighbours = tuple(
                    (r, c)
                    for r in range(max(0, row - 1), min(ROWS, row + 2))
                    for c in range(max(0, col - 1), min(COLUMNS, col + 2))
                    if (r, c) != (row, col)
                )
                self.nodes[row, col] = SpikingNode(
                    neighbours, inhibitory=row == 0, retention_floor=retention_floor,
                    protect_used=protect_used, protection_rate=protection_rate,
                    global_decay=global_decay,
                )
        if sparse and global_decay:
            self.global_learners.update(self.nodes)

        for position, node in self.nodes.items():
            if node.inhibitory:
                for target in node.neighbours:
                    if not self.nodes[target].inhibitory:
                        node.forge_link(target, -0.35, plastic=False)
                        self.nodes[target].forge_link(position, 0.55, plastic=False)

    def reset_activity(self, *, preserve: frozenset[Position] = frozenset()):
        self.spikes.intersection_update(preserve)
        self.eligibility.clear()
        positions = self.nodes if self.pending is None else self.pending
        for position in positions:
            if position not in preserve:
                node = self.nodes[position]
                node.potential = 0.0
                node.refractory = 0
        if self.pending is not None:
            self.pending.intersection_update(preserve)

    def tick(
        self, stimulus: set[Position] | None = None, *, learning: bool = False,
        competition: tuple[Position, ...] = (),
    ) -> set[Position]:
        drive = dict.fromkeys(stimulus or (), 1.25)
        for source in sorted(self.spikes):
            node = self.nodes[source]
            for target, synapse in node.links.items():
                drive[target] = drive.get(target, 0.0) + synapse.weight
            fanout = node.fanout
            if fanout is not None:
                for target in fanout.targets:
                    if target != fanout.exempt:
                        drive[target] = drive.get(target, 0.0) + fanout.weight
        available = (position for position in competition if not self.nodes[position].refractory)
        winner = max(
            available, key=lambda position: self.nodes[position].potential * 0.6 + drive.get(position, 0.0),
            default=None,
        )
        losers = set(competition) - {winner} if winner is not None else set()
        positions = self.nodes if self.pending is None else (self.pending | drive.keys()) & self.nodes.keys()
        next_spikes: set[Position] = set()
        next_pending: set[Position] = set()
        for position in positions:
            node = self.nodes[position]
            inhibited = position in losers
            if node.integrate(0.0 if inhibited else drive.get(position, 0.0), inhibited=inhibited):
                next_spikes.add(position)
            if self.pending is not None and (node.potential or node.refractory):
                next_pending.add(position)
        self.spikes = next_spikes
        if self.pending is not None:
            self.pending = next_pending
        if learning:
            excitatory_spikes = {position for position in self.spikes if not self.nodes[position].inhibitory}
            learners = self.nodes if self.pending is None else self.spikes | self.eligibility.keys() | self.global_learners
            for position in learners:
                node = self.nodes[position]
                node.learn(self.spikes, excitatory_spikes, position in self.spikes, self.eligibility.get(position, 0.0))
        self.eligibility = {position: value * 0.6 for position, value in self.eligibility.items() if value * 0.6 >= 0.1}
        for position in self.spikes:
            self.eligibility[position] = 1.0
        return self.spikes.copy()

    def train(self, experiences: tuple[str, ...], repeats: int):
        for _ in range(repeats):
            for experience in experiences:
                self.reset_activity()
                self.tick(set().union(*(STIMULI[name] for name in experience)), learning=True)

    def probe(self, stimulus: set[Position], ticks: int = 6) -> list[set[Position]]:
        self.reset_activity()
        return [self.tick(stimulus)] + [self.tick() for _ in range(ticks - 1)]


def experiment(repeats: int):
    untrained = SpikingLattice()
    unpaired = SpikingLattice()
    unpaired.train(("A", "B", "B", "C"), repeats)
    first_pair = SpikingLattice()
    first_pair.train(("AB",), repeats)
    paired = SpikingLattice()
    paired.train(("AB", "BC"), repeats)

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
