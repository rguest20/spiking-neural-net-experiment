"""Use reward to select a sensory channel for a recurrent memory slot."""

import random

from brain.lattice import Position, SpikingLattice, SpikingNode


class RecurrentMemory:
    def __init__(
        self, channels: tuple[tuple[Position, Position], ...], rings: tuple[tuple[Position, ...], ...],
        *, exploration: float = 0.25, rate: float = 0.08,
    ):
        self.channels = channels
        self.rings = rings
        self.cells = frozenset(cell for ring in rings for cell in ring)
        self.exploration = exploration
        self.rate = rate
        self.values = dict.fromkeys(channels, 0.0)
        self.selected_channel: tuple[Position, Position] | None = None
        self.reward_channel: tuple[Position, Position] | None = None

    def wire(
        self, nodes: dict[Position, SpikingNode], readouts: tuple[tuple[Position, ...], ...],
        *, all_phases: bool = False,
    ):
        for ring, targets in zip(self.rings, readouts, strict=True):
            for index, cell in enumerate(ring):
                successor = ring[(index + 1) % len(ring)]
                outgoing = targets if index == 0 or all_phases else ()
                node = nodes[cell] = SpikingNode((successor, *outgoing), fixed_infrastructure=True)
                node.forge_link(successor, 1.0, plastic=False)
                for target in outgoing:
                    node.forge_link(target, 0.55 if all_phases else 0.6, plastic=False)

    def reset(self):
        self.selected_channel = None
        self.reward_channel = None

    def write(self, sensory: set[Position], rng: random.Random, *, learning: bool) -> set[Position]:
        if self.selected_channel is not None:
            return set()
        available = [(channel, value) for channel in self.channels
                     for value, cell in enumerate(channel) if cell in sensory]
        if not available:
            return set()
        rng.shuffle(available)
        if learning and rng.random() < self.exploration:
            channel, value = available[0]
        else:
            channel, value = max(available, key=lambda pair: self.values[pair[0]])
        self.selected_channel = channel
        if learning:
            self.reward_channel = channel
        return {self.rings[value][0]}

    def prepare(
        self, lattice: SpikingLattice, sensory: set[Position], rng: random.Random, *, learning: bool,
    ) -> set[Position]:
        return self.write(sensory, rng, learning=learning)

    def feedback(self, reward: float):
        if self.reward_channel is not None and reward:
            channel = self.reward_channel
            self.values[channel] += self.rate * (reward - self.values[channel])
            self.reward_channel = None
