"""Motor competition, exploration, and eligibility for environmental rewards."""

import random
from collections.abc import Callable, Mapping
from math import isfinite
from typing import Protocol

from .lattice import Position, SpikingLattice


class MemoryInterface(Protocol):
    cells: frozenset[Position]

    def reset(self) -> None: ...

    def prepare(
        self, lattice: SpikingLattice, sensory: set[Position], rng: random.Random, *, learning: bool,
    ) -> set[Position]: ...

    def feedback(self, reward: float) -> None: ...


class MotorController:
    def __init__(
        self, lattice: SpikingLattice, motors: tuple[Position, ...], rng: random.Random,
        *, exploration: float = 0.25, discount: float = 0.8, rate: float = 0.12,
        memory: MemoryInterface | None = None,
        continuous: bool = False, exploration_current: float = 0.0, learn_inhibitory: bool = False,
        explore_available: bool = False,
    ):
        if not isfinite(exploration_current) or exploration_current < 0:
            raise ValueError("exploration current must be finite and nonnegative")
        self.lattice = lattice
        self.motors = motors
        self.rng = rng
        self.exploration = exploration
        self.discount = discount
        self.rate = rate
        self.memory = memory
        self.continuous = continuous
        self.exploration_current = exploration_current
        self.learn_inhibitory = learn_inhibitory
        self.explore_available = explore_available
        self.sensory_learning = False
        self.sensory_currents: Callable[[], Mapping[Position, float]] | None = None
        self.eligibility: dict[tuple[Position, Position], float] = {}

    def reset(self):
        self.eligibility.clear()
        self.lattice.reset_activity()
        if self.memory is not None:
            self.memory.reset()

    def _sense(self, sensory: set[Position], *, learning: bool) -> set[Position]:
        inputs = sensory.copy()
        if not self.continuous:
            self.lattice.reset_activity(preserve=self.memory.cells if self.memory is not None else frozenset())
        if self.memory is not None:
            inputs.update(self.memory.prepare(self.lattice, sensory, self.rng, learning=learning))
        for stimulus in (inputs, None):
            currents = self.sensory_currents() if self.sensory_currents is not None else None
            fired = self.lattice.tick(stimulus, learning=learning and self.sensory_learning, currents=currents)
        return fired

    def _remember_action(self, sources: set[Position], action: Position | None):
        if not self.rate:
            return
        self.eligibility = {
            edge: value * self.discount for edge, value in self.eligibility.items() if value * self.discount
        }
        if action is not None:
            for source in sorted(sources):
                link = self.lattice.nodes[source].links.get(action)
                if (link is not None and link.plastic
                        and (link.weight > 0 or (self.learn_inhibitory and link.weight < 0))):
                    edge = source, action
                    self.eligibility[edge] = self.eligibility.get(edge, 0.0) + 1.0

    def watch(self, sensory: set[Position], demonstrated_action: int, *, learning: bool = False):
        """Tag a demonstrated effector during sensing, before the motor competition tick."""
        if not isinstance(demonstrated_action, int) or not 0 <= demonstrated_action < len(self.motors):
            raise ValueError("demonstrated action must identify an effector")
        sources = self._sense(sensory, learning=learning)
        self._remember_action(sources, self.motors[demonstrated_action])

    def act(self, sensory: set[Position], *, learning: bool) -> int | None:
        sources = self._sense(sensory, learning=learning)
        order = list(self.motors)
        self.rng.shuffle(order)
        target = None
        if learning and self.rng.random() < self.exploration:
            if self.explore_available:
                target = next((motor for motor in order if not self.lattice.nodes[motor].refractory), None)
            else:
                target = order[0]
        pulse = {target} if target is not None else None
        if target is not None and self.exploration_current:
            fired = self.lattice.tick(pulse, competition=tuple(order),
                                      currents={target: self.exploration_current})
        else:
            fired = self.lattice.tick(pulse, competition=tuple(order))
        action = next((position for position in order if position in fired), None)

        if learning:
            self._remember_action(sources, action)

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
            if self.learn_inhibitory and link.weight < 0:
                floor = max(0.04, node.retention_floor)
                link.weight = max(-1.0, min(-floor, link.weight + change))
            else:
                link.weight = min(1.0, max(0.04, node.retention_floor, link.weight + change))
        self.eligibility.clear()
