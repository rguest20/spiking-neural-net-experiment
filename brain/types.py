"""Shared coordinate and learned-route types."""

from typing import TypeAlias

Coordinate: TypeAlias = tuple[int, int, int]
RouteWeights: TypeAlias = dict[tuple[Coordinate, Coordinate], float]
