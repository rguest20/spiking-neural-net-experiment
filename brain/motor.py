"""Motor sensing and action eligibility for a group of effectors."""

from collections.abc import Callable, Mapping

from .lattice import Position, SpikingLattice


class MotorController:
    def __init__(self, lattice: SpikingLattice, motors: tuple[Position, ...], *,
                 discount: float = 0.8, rate: float = 0.12):
        self.lattice = lattice
        self.motors = motors
        self.discount = discount
        self.rate = rate
        self.continuous = False
        self.sensory_learning = False
        self.sensory_currents: Callable[[], Mapping[Position, float]] | None = None
        self.eligibility: dict[tuple[Position, Position], float] = {}

    def _sense(self, sensory: set[Position], *, learning: bool) -> set[Position]:
        if not self.continuous:
            self.lattice.reset_activity()
        for stimulus in (sensory, None):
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
                if link is not None and link.plastic and link.weight > 0:
                    edge = source, action
                    self.eligibility[edge] = self.eligibility.get(edge, 0.0) + 1.0
