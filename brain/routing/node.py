"""Node state and local links for the byte-routing lattice."""

from dataclasses import dataclass, field

from ..types import Coordinate


@dataclass
class Node:
    position: Coordinate
    effector: int | None = None
    neighbours: tuple[Coordinate, ...] = ()
    outgoing: dict[Coordinate, float] = field(default_factory=dict)
    memory: int | None = None

    def forge_link(self, neighbour: "Node"):
        if neighbour.position not in self.neighbours:
            raise ValueError(f"{neighbour.position} is not a routing neighbour of {self.position}")
        self.outgoing.setdefault(neighbour.position, 0.0)
