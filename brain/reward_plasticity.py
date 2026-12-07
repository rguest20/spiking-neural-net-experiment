"""Reward-modulated eligibility for existing spiking synapses."""

from collections.abc import Mapping
from math import isfinite

from .lattice import Position, SpikingLattice, SpikingNode


Edge = tuple[Position, Position]


class RewardTraceLattice(SpikingLattice):
    """Track local pre/post activity and apply delayed scalar feedback."""

    def __init__(
        self, nodes: dict[Position, SpikingNode], edges: tuple[Edge, ...], *,
        rate: float = 0.01, decay: float = 0.8, max_magnitude: float = 1.0,
        normalize_by_target: bool = False,
    ):
        if not edges or len(set(edges)) != len(edges):
            raise ValueError("reward eligibility needs distinct existing synapses")
        if not isfinite(rate) or rate <= 0 or not 0 <= decay <= 1 or not isfinite(max_magnitude) or max_magnitude <= 0:
            raise ValueError("rate and maximum magnitude must be finite and positive; decay must be in [0, 1]")
        for source, target in edges:
            if source not in nodes or target not in nodes or target not in nodes[source].links:
                raise ValueError("reward eligibility needs existing synapses")
            link = nodes[source].links[target]
            if not link.plastic or not isfinite(link.weight) or not 0 < abs(link.weight) <= max_magnitude:
                raise ValueError("reward eligibility needs plastic synapses with nonzero weights within the bound")
        super().__init__(nodes=nodes, sparse=True)
        self.edges = edges
        self.rate = rate
        self.decay = decay
        self.max_magnitude = max_magnitude
        self.normalize_by_target = normalize_by_target
        self.polarity = {(source, target): 1 if nodes[source].links[target].weight > 0 else -1
                         for source, target in edges}
        self.pre_trace = dict.fromkeys((source for source, _ in edges), 0.0)
        self.reward_trace = dict.fromkeys(edges, 0.0)

    def reset_activity(self, *, preserve: frozenset[Position] = frozenset()):
        super().reset_activity(preserve=preserve)
        self.pre_trace = dict.fromkeys(self.pre_trace, 0.0)
        self.reward_trace = dict.fromkeys(self.reward_trace, 0.0)

    def tick(
        self, stimulus: set[Position] | None = None, *, learning: bool = False,
        competition: tuple[Position, ...] = (),
        currents: Mapping[Position, float] | None = None,
    ) -> set[Position]:
        previous = self.spikes.copy()
        fired = super().tick(stimulus, learning=learning, competition=competition, currents=currents)
        for source, value in self.pre_trace.items():
            self.pre_trace[source] = 1.0 if source in previous else value * self.decay
        for (source, target), value in self.reward_trace.items():
            self.reward_trace[source, target] = min(
                1.0, value * self.decay + (self.pre_trace[source] if target in fired else 0.0),
            )
        return fired

    def snapshot_reward_trace(self) -> dict[Edge, float]:
        return {edge: trace for edge, trace in self.reward_trace.items() if trace > 0}

    def _apply_reward_update(self, edge: Edge, change: float):
        source, target = edge
        link = self.nodes[source].links[target]
        previous = link.weight
        magnitude = min(self.max_magnitude, max(0.0, abs(link.weight) + change))
        link.weight = self.polarity[edge] * magnitude
        link.observe_update(link.weight - previous)

    def apply_reward(self, trace: Mapping[Edge, float], reward: float):
        if not -1 <= reward <= 1:
            raise ValueError("reward must be in [-1, 1]")
        if any(edge not in self.polarity or not 0 <= eligibility <= 1 for edge, eligibility in trace.items()):
            raise ValueError("eligibility must identify tracked synapses and be in [0, 1]")
        totals: dict[Position, float] = {}
        if self.normalize_by_target:
            for (_, target), eligibility in trace.items():
                totals[target] = totals.get(target, 0.0) + eligibility
        for (source, target), eligibility in trace.items():
            if self.normalize_by_target:
                eligibility /= max(1.0, totals[target])
            self._apply_reward_update((source, target), self.rate * reward * eligibility)
