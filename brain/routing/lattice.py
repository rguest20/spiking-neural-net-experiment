"""Routing lattice implementation used by the text-file experiment."""

import json
import math
import random
from pathlib import Path

from ..types import Coordinate, RouteWeights
from .node import Node
from .pulse import Pulse


SHAPE = (4, 16, 16)
MEMORY_POSITION = (1, 8, 8)


class Lattice:
    def __init__(self, face_size: int = SHAPE[1]):
        if face_size < SHAPE[1]:
            raise ValueError(f"face size must be at least {SHAPE[1]}")
        self.face_size = face_size
        self.nodes: dict[Coordinate, Node] = {}
        depth = SHAPE[0]
        for layer in range(depth):
            for row in range(face_size):
                for column in range(face_size):
                    position = (layer, row, column)
                    if layer == depth - 1:
                        self.nodes[position] = Node(position, column % 2)
                        continue

                    forward = (layer + 1, row, column)
                    neighbours = [forward]
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = row + dr, column + dc
                        if 0 <= nr < face_size and 0 <= nc < face_size:
                            neighbours.append((layer, nr, nc))
                    self.nodes[position] = Node(position, neighbours=tuple(neighbours))

        for node in self.nodes.values():
            if node.neighbours:
                node.forge_link(self.nodes[node.neighbours[0]])

    def route(self, offset: int, byte: int, rng: random.Random, exploration: float) -> Pulse:
        row, column = divmod(byte, SHAPE[2])
        path, effector = self.propagate(self.nodes[0, row, column], rng, exploration)
        return Pulse(offset, byte, path, effector)

    def propagate(
        self, node: Node, rng: random.Random, exploration: float = 0.0,
        route_weights: RouteWeights | None = None,
    ) -> tuple[list[Coordinate], int]:
        path = [node.position]
        while node.effector is None:
            if exploration and rng.random() < exploration:
                destination = rng.choice(node.neighbours)
                node.forge_link(self.nodes[destination])
            else:
                weights = node.outgoing
                if route_weights is not None:
                    weights = {p: route_weights.get((node.position, p), 0.0) for p in weights}
                best = max(weights.values())
                destination = rng.choice([p for p, weight in weights.items() if weight == best])

            path.append(destination)
            if destination[0] == node.position[0]:
                layer, row, column = destination
                destination = (layer + 1, row, column)
                path.append(destination)
            node = self.nodes[destination]
        return path, node.effector

    def route_memory(self, operation: str, bit: int | None, rng: random.Random):
        _, row, column = MEMORY_POSITION
        entry = self.nodes[0, row, column]
        memory = self.nodes[entry.neighbours[0]]
        if operation in ("WRITE", "CLEAR"):
            memory.memory = bit
        payload = memory.memory
        path, _ = self.propagate(memory, rng)
        return [entry.position, *path], payload

    def reinforce(self, pulse: Pulse, reward: int):
        self.reinforce_path(pulse.path, reward)

    def reinforce_path(self, path: list[Coordinate], reward: int, route_weights: RouteWeights | None = None):
        credit = 0.25
        for index in range(len(path) - 2, -1, -1):
            start, end = path[index:index + 2]
            if route_weights is None:
                outgoing = self.nodes[start].outgoing
                outgoing[end] += credit * (reward - outgoing[end])
            else:
                edge = (start, end)
                weight = route_weights.get(edge, 0.0)
                route_weights[edge] = weight + credit * (reward - weight)
            credit *= 0.85

    def save(self, path: Path):
        weights = [
            [node.position, end, weight]
            for node in self.nodes.values()
            for end, weight in node.outgoing.items()
        ]
        checkpoint = {"version": 2, "face_size": self.face_size, "weights": weights}
        path.write_text(json.dumps(checkpoint) + "\n", encoding="utf-8")

    def load(self, path: Path):
        checkpoint = json.loads(path.read_text(encoding="utf-8"))
        try:
            version = checkpoint["version"]
            if version not in (1, 2):
                raise ValueError("unsupported checkpoint version")
            if checkpoint.get("face_size", SHAPE[1]) != self.face_size:
                raise ValueError("checkpoint face size does not match the lattice")
            if version == 1:
                for node in self.nodes.values():
                    for neighbour in node.neighbours:
                        node.forge_link(self.nodes[neighbour])
            for start, end, weight in checkpoint["weights"]:
                node = self.nodes[tuple(start)]
                destination = self.nodes[tuple(end)]
                if not math.isfinite(weight) or abs(weight) > 1:
                    raise ValueError("invalid link weight")
                node.forge_link(destination)
                node.outgoing[destination.position] = weight
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid model {path}: {error}") from error
