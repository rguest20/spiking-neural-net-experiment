"""Coordinate and learned-route types for the routing experiment."""

from typing import TypeAlias

Coordinate: TypeAlias = tuple[int, int, int]
RouteWeights: TypeAlias = dict[tuple[Coordinate, Coordinate], float]
