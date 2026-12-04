"""Motor competition, exploration, and eligibility for environmental rewards."""

import random

from .lattice import Position, SpikingLattice
from .memory_gate import SynapticWriteGate
from .working_memory import RecurrentMemory


class MotorController:
    def __init__(
        self, lattice: SpikingLattice, motors: tuple[Position, ...], rng: random.Random,
        *, exploration: float = 0.25, discount: float = 0.8, rate: float = 0.12,
        memory_cues: frozenset[Position] = frozenset(),
        memory: RecurrentMemory | SynapticWriteGate | None = None,
        continuous: bool = False,
    ):
        self.lattice = lattice
        self.motors = motors
        self.rng = rng
        self.exploration = exploration
        self.discount = discount
        self.rate = rate
        self.memory_cues = memory_cues
        self.memory = memory
        self.continuous = continuous
        self.context: set[Position] = set()
        self.eligibility: dict[tuple[Position, Position], float] = {}

    def reset(self):
        self.context.clear()
        self.eligibility.clear()
        self.lattice.reset_activity()
        if self.memory is not None:
            self.memory.reset()

    def act(self, sensory: set[Position], *, learning: bool) -> int | None:
        cue = sensory & self.memory_cues
        if cue:
            self.context = cue
        inputs = sensory | self.context
        if not self.continuous:
            self.lattice.reset_activity(preserve=self.memory.cells if self.memory is not None else frozenset())
        if self.memory is not None:
            inputs.update(self.memory.prepare(self.lattice, sensory, self.rng, learning=learning))
        self.lattice.tick(inputs)
        sources = self.lattice.tick()

        order = list(self.motors)
        self.rng.shuffle(order)
        pulse = {order[0]} if learning and self.rng.random() < self.exploration else None
        fired = self.lattice.tick(pulse, competition=tuple(order))
        action = next((position for position in order if position in fired), None)

        if learning and self.rate:
            self.eligibility = {
                edge: value * self.discount for edge, value in self.eligibility.items() if value * self.discount
            }
            if action is not None:
                for source in sorted(sources):
                    link = self.lattice.nodes[source].links.get(action)
                    if link is not None and link.plastic and link.weight > 0:
                        edge = source, action
                        self.eligibility[edge] = self.eligibility.get(edge, 0.0) + 1.0

        return self.motors.index(action) if action is not None else None

    def feedback(self, reward: float):
        if reward == 0:
            return
        if self.memory is not None:
            self.memory.feedback(reward)
        for (source, target), trace in self.eligibility.items():
            node = self.lattice.nodes[source]
            link = node.links[target]
            change = self.rate * reward * trace
            link.weight = min(1.0, max(0.04, node.retention_floor, link.weight + change))
        self.eligibility.clear()
