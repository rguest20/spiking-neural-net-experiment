"""Spiking nodes, synapses, and lattice activity propagation."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite


Position = tuple[int, ...]
ROWS, COLUMNS = 4, 12


@dataclass
class Synapse:
    weight: float
    plastic: bool = True
    reinforcements: int = 0
    protection: float = 0.0
    last_update_sign: int = 0
    conflict_trace: float = 0.0

    def observe_update(self, change: float):
        """Retain a local trace when plastic updates repeatedly reverse direction."""
        if not self.plastic or not change:
            return
        sign = 1 if change > 0 else -1
        if self.last_update_sign and sign != self.last_update_sign:
            self.conflict_trace = min(1.0, self.conflict_trace * 0.8 + 0.35)
        else:
            self.conflict_trace *= 0.9
        self.last_update_sign = sign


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
    adaptation_rate: float = 0.0
    adaptation_decay: float = 0.8
    adaptation: float = field(default=0.0, init=False)
    prediction_error_trace: float = 0.0
    topology_parent: Position | None = None
    topology_dimension: int = 2
    topology_neighbours: tuple[Position, ...] = ()

    def __post_init__(self):
        if not isfinite(self.adaptation_rate) or self.adaptation_rate < 0:
            raise ValueError("adaptation rate must be finite and nonnegative")
        if not 0 <= self.adaptation_decay < 1:
            raise ValueError("adaptation decay must be in [0, 1)")

    def forge_link(self, target: Position, weight: float, *, plastic: bool = True):
        if target not in self.neighbours and target not in self.topology_neighbours:
            raise ValueError(f"{target} is outside the node's neighbourhood")
        self.links.setdefault(target, Synapse(weight, plastic))

    def integrate(self, drive: float, *, inhibited: bool = False) -> bool:
        self.adaptation *= self.adaptation_decay
        if self.adaptation < 1e-6:
            self.adaptation = 0.0
        if self.refractory:
            self.refractory -= 1
            return False
        self.potential = max(0.0, self.potential * 0.6 + drive)
        if inhibited or self.potential < self.threshold + self.adaptation:
            return False
        self.potential = 0.0
        self.refractory = self.refractory_ticks
        self.adaptation += self.adaptation_rate
        return True

    def learn(self, spikes: set[Position], excitatory_spikes: set[Position], fired: bool, trace: float):
        for target, synapse in list(self.links.items()):
            if synapse.plastic and (self.global_decay or fired) and target not in spikes:
                old_weight = synapse.weight
                decay = 0.95
                if self.protect_used:
                    protection = synapse.reinforcements
                    if self.protection_decay is not None:
                        synapse.protection *= self.protection_decay
                        protection = synapse.protection
                    decay += min(0.049, protection * self.protection_rate)
                synapse.weight = max(self.retention_floor, synapse.weight * decay)
                synapse.observe_update(synapse.weight - old_weight)
                if self.retention_floor == 0 and synapse.weight < 0.05:
                    del self.links[target]
        if self.inhibitory or (not fired and trace < 0.25):
            return
        for target in dict.fromkeys((*self.neighbours, *self.topology_neighbours)):
            if target in excitatory_spikes:
                if fired:
                    self.potentiate(target, 0.25)
                if trace >= 0.25:
                    self.potentiate(target, 0.25 * trace)

    def potentiate(self, target: Position, amount: float):
        self.forge_link(target, 0.0)
        synapse = self.links[target]
        if synapse.plastic:
            previous = synapse.weight
            synapse.weight = min(0.65, synapse.weight + amount)
            synapse.observe_update(synapse.weight - previous)
            synapse.reinforcements += 1
            if self.protect_used and self.protection_decay is not None and self.protection_rate > 0:
                synapse.protection = min(0.049 / self.protection_rate, synapse.protection + 1.0)


class SpikingLattice:
    def __init__(
        self, retention_floor: float = 0.0, protect_used: bool = False,
        protection_rate: float = 0.01, global_decay: bool = False,
        *, nodes: dict[Position, SpikingNode] | None = None, sparse: bool = False,
        homeostatic_topology: bool = False, topology_seed: int = 0,
    ):
        if not 0 <= retention_floor < 0.65:
            raise ValueError("retention floor must be between 0 and 0.65")
        self.spikes: set[Position] = set()
        self.last_drive: dict[Position, float] = {}
        self.eligibility: dict[Position, float] = {}
        self.pending: set[Position] | None = set() if sparse else None
        self.global_learners: set[Position] = set()
        self.topology = None
        if nodes is not None:
            self.nodes = nodes
            if self.pending is not None:
                self.pending.update(position for position, node in nodes.items()
                                    if node.potential or node.refractory or node.adaptation)
                self.global_learners.update(position for position, node in nodes.items() if node.global_decay)
            if homeostatic_topology:
                self.enable_homeostatic_topology(seed=topology_seed)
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

        if homeostatic_topology:
            self.enable_homeostatic_topology(seed=topology_seed)

    def enable_homeostatic_topology(self, **settings):
        """Enable the experimental sleep-time topology on this live lattice."""
        from .topology import HomeostaticTopology

        if self.topology is None:
            self.topology = HomeostaticTopology(self, **settings)
        elif settings:
            raise ValueError("topology settings can only be supplied when first enabled")
        return self.topology

    def sleep_topology(self):
        """Run the topology's unsupervised sleep update when it is enabled."""
        if self.topology is not None:
            self.topology.sleep()

    def record_prediction_error(self, position: Position, error: float):
        if self.topology is None:
            return
        node = self.nodes.get(position)
        if node is not None:
            value = min(1.0, abs(error))
            node.prediction_error_trace = 0.8 * node.prediction_error_trace + 0.2 * value

    def reset_activity(self, *, preserve: frozenset[Position] = frozenset()):
        self.spikes.intersection_update(preserve)
        self.last_drive.clear()
        self.eligibility.clear()
        positions = self.nodes if self.pending is None else self.pending
        for position in positions:
            if position not in preserve:
                node = self.nodes[position]
                node.potential = 0.0
                node.refractory = 0
                node.adaptation = 0.0
        if self.pending is not None:
            self.pending.intersection_update(preserve)

    def tick(
        self, stimulus: set[Position] | None = None, *, learning: bool = False,
        competition: tuple[Position, ...] = (),
        currents: Mapping[Position, float] | None = None,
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
        if currents:
            for target, current in currents.items():
                drive[target] = drive.get(target, 0.0) + current
        self.last_drive = drive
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
            if self.pending is not None and (node.potential or node.refractory or node.adaptation):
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

    def probe(self, stimulus: set[Position], ticks: int = 6) -> list[set[Position]]:
        self.reset_activity()
        return [self.tick(stimulus)] + [self.tick() for _ in range(ticks - 1)]
