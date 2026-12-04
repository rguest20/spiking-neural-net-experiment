"""A pulse and the route it takes through the lattice."""

from dataclasses import dataclass

from ..types import Coordinate


@dataclass
class Pulse:
    offset: int
    byte: int
    path: list[Coordinate]
    output: int
