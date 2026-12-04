"""Turn learned evidence into word spikes through lateral inhibition."""

from .lattice import Position, SpikingLattice, SpikingNode


def build_competition(
    evidence: dict[Position, dict[Position, float]],
    outputs: tuple[Position, ...],
    thresholds: tuple[float, ...],
    *, inhibition: bool,
) -> SpikingLattice:
    """Drive excitatory and inhibitory relays from the same learned inputs."""
    nodes = {output: SpikingNode(()) for output in outputs}
    first_relay_row = 1 + max(row for row, _ in (*evidence, *outputs))
    relays: dict[Position, Position] = {}
    for offset, output in enumerate(outputs):
        for tier, threshold in enumerate(thresholds):
            column = offset * len(thresholds) + tier
            excitatory = (first_relay_row, column)
            inhibitory = (first_relay_row + 1, column)
            rivals = tuple(other for other in outputs if inhibition and other != output)
            nodes[excitatory] = SpikingNode((output,), threshold=threshold)
            nodes[excitatory].forge_link(output, 0.6, plastic=False)
            nodes[inhibitory] = SpikingNode(rivals, inhibitory=True, threshold=threshold)
            for rival in rivals:
                nodes[inhibitory].forge_link(rival, -0.6, plastic=False)
            relays[excitatory] = output
            relays[inhibitory] = output

    for source, weights in evidence.items():
        nodes[source] = SpikingNode(tuple(relays))
        for relay, output in relays.items():
            weight = weights.get(output, 0.0)
            if weight:
                nodes[source].forge_link(relay, weight, plastic=False)
    return SpikingLattice(nodes=nodes)
