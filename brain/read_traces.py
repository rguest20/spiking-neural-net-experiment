"""Decaying synaptic facilitation written and read by separate spikes."""

from collections.abc import Mapping
from dataclasses import dataclass

from .lattice import Position, SpikingLattice, SpikingNode


@dataclass(frozen=True)
class ReadTrace:
    writer: Position
    reader: Position
    target: Position
    decay: float


class ReadTraceLattice(SpikingLattice):
    """A writer spike temporarily facilitates transmission on a read synapse."""

    def __init__(self, nodes: dict[Position, SpikingNode], traces: tuple[ReadTrace, ...]):
        seen = set()
        for trace in traces:
            if not 0 <= trace.decay < 1:
                raise ValueError("read trace decay must be in [0, 1)")
            reader = nodes.get(trace.reader)
            synapse = None if reader is None else reader.links.get(trace.target)
            if trace.writer not in nodes or trace.target not in nodes or synapse is None or synapse.plastic:
                raise ValueError("a read trace needs a writer and a fixed read synapse")
            edge = trace.reader, trace.target
            if edge in seen:
                raise ValueError("a read synapse can have only one trace")
            seen.add(edge)
        super().__init__(nodes=nodes, sparse=True)
        self.traces = dict.fromkeys(traces, 0.0)

    def reset_activity(self, *, preserve: frozenset[Position] = frozenset()):
        super().reset_activity(preserve=preserve)
        for trace in self.traces:
            if trace.target not in preserve:
                self.traces[trace] = 0.0

    def _retain(self, trace: ReadTrace, level: float) -> float:
        return level * trace.decay

    def tick(
        self, stimulus: set[Position] | None = None, *, learning: bool = False,
        competition: tuple[Position, ...] = (),
        currents: Mapping[Position, float] | None = None,
    ) -> set[Position]:
        drive = dict(currents or {})
        for trace, level in self.traces.items():
            if trace.writer in self.spikes:
                level = 1.0
            if trace.reader in self.spikes and level:
                weight = self.nodes[trace.reader].links[trace.target].weight
                drive[trace.target] = drive.get(trace.target, 0.0) + weight * level
            self.traces[trace] = self._retain(trace, level)
        return super().tick(stimulus, learning=learning, competition=competition, currents=drive)
