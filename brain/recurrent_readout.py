"""Recurrent spike storage with a shared read signal."""

from dataclasses import dataclass

from .lattice import Position, SpikingNode


@dataclass(frozen=True)
class RecurrentReadout:
    rings: tuple[tuple[Position, ...], ...]
    outputs: tuple[Position, ...]


def wire_recurrent_readout(
    nodes: dict[Position, SpikingNode], inputs: tuple[Position, ...], read_signal: Position,
) -> RecurrentReadout:
    """Route each input to a recurrent ring that can drive its output on a read spike."""
    if not inputs or len(set(inputs)) != len(inputs) or read_signal in inputs:
        raise ValueError("memory inputs and the read signal must be distinct")
    if any(position not in nodes for position in (*inputs, read_signal)):
        raise ValueError("memory inputs and the read signal must already exist")

    first_row = 1 + max(row for row, _ in nodes)
    rings = tuple(tuple((first_row + phase, index) for phase in range(3))
                  for index in range(len(inputs)))
    outputs = tuple((first_row + 3, index) for index in range(len(inputs)))
    read_node = nodes[read_signal]
    read_node.neighbours += outputs

    for source, ring, output in zip(inputs, rings, outputs, strict=True):
        nodes[output] = SpikingNode((), threshold=1.65, fixed_infrastructure=True)
        input_node = nodes[source]
        input_node.neighbours += (ring[0],)
        input_node.forge_link(ring[0], 1.0, plastic=False)
        read_node.forge_link(output, 1.1, plastic=False)
        for index, cell in enumerate(ring):
            successor = ring[(index + 1) % len(ring)]
            node = nodes[cell] = SpikingNode((successor, output), fixed_infrastructure=True)
            node.forge_link(successor, 1.0, plastic=False)
            # Even sustained ring activity stays below the output's firing threshold.
            node.forge_link(output, 0.6, plastic=False)

    return RecurrentReadout(rings, outputs)
