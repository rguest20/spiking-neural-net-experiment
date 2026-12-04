"""Local short-lived facilitation and slower reward-dependent stability."""

from collections.abc import Mapping
from math import isfinite

from .lattice import Position, SpikingNode
from .reward_plasticity import Edge, RewardTraceLattice


class TemporalLattice(RewardTraceLattice):
    def __init__(
        self, nodes: dict[Position, SpikingNode], edges: tuple[Edge, ...], *,
        facilitation_gain: float = 0.0, facilitation_decay: float = 0.95,
        stability_rate: float = 0.0, max_stability: float = 0.9,
        rate: float = 0.01, decay: float = 0.8, max_magnitude: float = 1.0,
        normalize_by_target: bool = False,
    ):
        if (not isfinite(facilitation_gain) or facilitation_gain < 0
                or not 0 <= facilitation_decay < 1
                or not isfinite(stability_rate) or stability_rate < 0
                or not 0 <= max_stability < 1):
            raise ValueError("invalid facilitation or stability parameters")
        super().__init__(nodes, edges, rate=rate, decay=decay, max_magnitude=max_magnitude,
                         normalize_by_target=normalize_by_target)
        self.facilitation_gain = facilitation_gain
        self.facilitation_decay = facilitation_decay
        self.stability_rate = stability_rate
        self.max_stability = max_stability
        self.facilitation = dict.fromkeys(edges, 0.0)
        self.stability = dict.fromkeys(edges, 0.0)
        self.outgoing: dict[Position, list[Edge]] = {}
        for edge in edges:
            self.outgoing.setdefault(edge[0], []).append(edge)

    def reset_activity(self, *, preserve: frozenset[Position] = frozenset()):
        super().reset_activity(preserve=preserve)
        self.facilitation = dict.fromkeys(self.facilitation, 0.0)

    def tick(
        self, stimulus: set[Position] | None = None, *, learning: bool = False,
        competition: tuple[Position, ...] = (),
        currents: Mapping[Position, float] | None = None,
    ) -> set[Position]:
        if learning:
            raise ValueError("temporal plasticity requires fixed tracked connections")
        previous = self.spikes.copy()
        extra = dict(currents or {})
        if self.facilitation_gain:
            for source in previous:
                for edge in self.outgoing.get(source, ()):
                    target = edge[1]
                    weight = self.nodes[source].links[target].weight
                    extra[target] = extra.get(target, 0.0) + weight * self.facilitation_gain * self.facilitation[edge]
        fired = super().tick(stimulus, learning=learning, competition=competition, currents=extra)
        for edge, value in self.facilitation.items():
            self.facilitation[edge] = min(1.0, value * self.facilitation_decay + (edge[0] in previous))
        return fired

    def _apply_reward_update(self, edge: Edge, change: float):
        super()._apply_reward_update(edge, change * (1.0 - self.stability[edge]))

    def apply_reward(self, trace: Mapping[Edge, float], reward: float):
        super().apply_reward(trace, reward)
        if self.stability_rate:
            for edge, eligibility in trace.items():
                change = self.stability_rate * reward * eligibility
                self.stability[edge] = min(self.max_stability, max(0.0, self.stability[edge] + change))
