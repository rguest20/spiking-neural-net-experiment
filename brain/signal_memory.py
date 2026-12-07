"""Carry one channel pulse across idle ticks on the decision lattice."""

from dataclasses import dataclass

from .lattice import Position, SpikingLattice, SpikingNode
from .recurrent_readout import RecurrentReadout, wire_recurrent_readout


@dataclass(frozen=True)
class SignalMemory:
    writers: dict[str, Position]
    go: Position
    contexts: dict[str, Position]
    recurrence: RecurrentReadout
    outputs: dict[str, Position]

    def write(self, lattice: SpikingLattice, pulse: str | None):
        lattice.tick({self.writers[pulse]} if pulse in self.writers else None)

    def read(self, lattice: SpikingLattice, cues: frozenset[str], sensory: set[Position], *, enabled=True):
        lattice.tick({self.go} if enabled else None)
        lattice.tick({self.contexts[cue] for cue in cues if cue in self.contexts})
        lattice.tick(sensory)
        lattice.tick()

    def connect_receptor(self, lattice: SpikingLattice, key: tuple[str, ...], receptor: Position):
        matching = tuple(mark for mark in key if mark in self.outputs)
        if len(matching) != 1:
            return
        pulse, = matching
        nodes = lattice.nodes
        output = self.outputs[pulse]
        if receptor in nodes[output].links:
            return
        if len(key) == 1:
            _connect(nodes, output, receptor, 1.1)
            return
        other, = (mark for mark in key if mark != pulse)
        if other not in self.contexts:
            row, read_column = self.go
            self.contexts[other] = (row, read_column + 1 + len(self.contexts))
            lattice.add_node(self.contexts[other], SpikingNode((), fixed_infrastructure=True))
        # The recalled pulse and the live context must coincide at the receptor.
        _connect(nodes, output, receptor, 0.55)
        _connect(nodes, self.contexts[other], receptor, 0.55)


def _connect(nodes, source, target, weight):
    node = nodes[source]
    node.neighbours += (target,)
    node.forge_link(target, weight, plastic=False)


def wire_signal_memory(
    lattice: SpikingLattice, pulses: tuple[str, ...], receptors: dict[tuple[str, ...], Position],
) -> SignalMemory:
    """Connect fixed memory readouts to the existing sensory neurons for each pulse."""
    if not pulses or len(set(pulses)) != len(pulses):
        raise ValueError("memory pulses must be distinct and nonempty")
    if any(len(key) > 2 or target not in lattice.nodes for key, target in receptors.items()):
        raise ValueError("expected existing singleton or paired sensory receptors")
    nodes = lattice.nodes
    row = max(position[0] for position in nodes) + 1
    writers = {pulse: (row, i) for i, pulse in enumerate(pulses)}
    go = (row, len(pulses))
    for position in (*writers.values(), go):
        nodes[position] = SpikingNode((), fixed_infrastructure=True)
    recurrence = wire_recurrent_readout(nodes, tuple(writers.values()), go)
    outputs = dict(zip(pulses, recurrence.outputs, strict=True))
    memory = SignalMemory(writers, go, {}, recurrence, outputs)
    for key, receptor in receptors.items():
        memory.connect_receptor(lattice, key, receptor)
    return memory
