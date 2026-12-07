"""A reward-trained spiking gate that keeps or rewrites recurrent memory."""

import random

from .lattice import Position, SpikingLattice, SpikingNode


EVIDENCE = ((1, 0), (1, 1))
CHOICES = ((3, 0), (3, 1))
KEEP, WRITE = range(2)


class SynapticWriteGate:
    def __init__(
        self, channels: tuple[tuple[Position, Position], ...], rings: tuple[tuple[Position, ...], ...],
        *, exploration: float = 0.25, rate: float = 0.02, lattice: SpikingLattice | None = None,
        continuous: bool = False,
    ):
        if continuous and lattice is None:
            raise ValueError("continuous write gates require a shared lattice")
        self.channels = channels
        self.rings = rings
        self.cells = frozenset(cell for ring in rings for cell in ring)
        self.exploration = exploration
        self.rate = rate
        self.ingress = tuple(((6, 2 * bit), (6, 2 * bit + 1)) for bit in range(len(rings)))
        self.terminal = (6, 2 * len(rings))
        self.shared = lattice is not None
        self.continuous = continuous
        first_row = 0 if lattice is None else 1 + max(6, max(row for row, _ in lattice.nodes))
        self.features = tuple((first_row, index) for index in range(len(channels)))
        self.evidence = tuple((first_row + row, column) for row, column in EVIDENCE)
        self.choices = tuple((first_row + row, column) for row, column in CHOICES)
        self.eligibility: set[tuple[Position, Position]] = set()
        nodes = {choice: SpikingNode((), fixed_infrastructure=True) for choice in self.choices}
        for feature in self.features:
            nodes[feature] = SpikingNode(self.evidence, refractory_ticks=0, fixed_infrastructure=True)
            for candidate in self.evidence:
                nodes[feature].forge_link(candidate, 0.60)

        for index, candidate in enumerate(self.evidence):
            excitatory = (first_row + 2, 2 * index)
            inhibitory = (first_row + 2, 2 * index + 1)
            nodes[candidate] = SpikingNode((excitatory, inhibitory), threshold=1.2)
            for relay in (excitatory, inhibitory):
                nodes[candidate].forge_link(relay, 1.0, plastic=False)
            own, rival = self.choices[index], self.choices[1 - index]
            nodes[excitatory] = SpikingNode((own,), fixed_infrastructure=True)
            nodes[excitatory].forge_link(own, 1.0, plastic=False)
            nodes[inhibitory] = SpikingNode((rival,), inhibitory=True, fixed_infrastructure=True)
            nodes[inhibitory].forge_link(rival, -1.25, plastic=False)
        self.gate_cells = frozenset(nodes)
        if lattice is None:
            self.circuit = SpikingLattice(nodes=nodes)
        else:
            lattice.nodes.update(nodes)
            self.circuit = lattice

    def connect(self, lattice: SpikingLattice):
        terminal_targets: set[Position] = set()
        for bit, (excite, inhibit) in enumerate(self.ingress):
            own, other = self.rings[bit], self.rings[1 - bit]
            lattice.nodes[excite] = SpikingNode((own[0],), fixed_infrastructure=True)
            lattice.nodes[excite].forge_link(own[0], 1.25, plastic=False)
            retiring = other
            if self.continuous:
                retiring += tuple(sorted(lattice.nodes[other[0]].links.keys() - self.cells))
                terminal_targets.update(retiring)
            lattice.nodes[inhibit] = SpikingNode(retiring, inhibitory=True, fixed_infrastructure=True)
            for cell in retiring:
                lattice.nodes[inhibit].forge_link(cell, -1.25, plastic=False)
        if self.continuous:
            terminal = lattice.nodes[self.terminal] = SpikingNode(
                tuple(sorted(terminal_targets)), inhibitory=True, fixed_infrastructure=True,
            )
            for cell in terminal.neighbours:
                terminal.forge_link(cell, -1.25, plastic=False)

    def reset(self):
        self.eligibility.clear()
        if not self.continuous:
            self.clear_activity()

    def clear_activity(self):
        self.circuit.reset_activity(preserve=frozenset(self.circuit.nodes.keys() - self.gate_cells))

    def decide(self, feature: Position, rng: random.Random, *, learning: bool) -> int | None:
        if not self.continuous:
            self.clear_activity()
        stimulus = {feature}
        if learning and rng.random() < self.exploration:
            stimulus.add(rng.choice(self.evidence))
        for tick in range(10):
            spikes = self.circuit.tick(stimulus)
            winners = spikes.intersection(self.choices)
            if len(winners) == 1:
                self.finish_decision(tick + 1)
                return self.choices.index(winners.pop())
            stimulus = {feature}
        self.finish_decision(10)
        return None

    def finish_decision(self, ticks: int):
        if self.shared and not self.continuous:
            # Round to a full cycle so the existing memory bit stays in phase with the motor clock.
            self.clear_activity()
            for _ in range(-ticks % len(self.rings[0])):
                self.circuit.tick()

    def prepare(
        self, lattice: SpikingLattice, sensory: set[Position], rng: random.Random, *, learning: bool,
    ) -> set[Position]:
        offers = [(feature, bit) for channel, feature in zip(self.channels, self.features, strict=True)
                  for bit, sensor in enumerate(channel) if sensor in sensory]
        if len(offers) != 1:
            return set()
        feature, bit = offers[0]
        if lattice.spikes.isdisjoint(self.cells):
            choice = WRITE
        else:
            choice = self.decide(feature, rng, learning=learning)
            if learning and choice is not None:
                self.eligibility.add((feature, self.evidence[choice]))

        if choice == WRITE and (not self.continuous or lattice.spikes.isdisjoint(self.rings[bit])):
            # Deliver the write and reset spikes together at the next lattice tick.
            lattice.spikes.update(self.ingress[bit])
        return set()

    def feedback(self, reward: float):
        if not reward:
            return
        target = 0.85 if reward > 0 else 0.45
        for source, candidate in self.eligibility:
            synapse = self.circuit.nodes[source].links[candidate]
            synapse.weight += self.rate * (target - synapse.weight)
        self.eligibility.clear()
        if self.continuous:
            self.circuit.spikes.add(self.terminal)
