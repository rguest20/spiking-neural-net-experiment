"""Labile and stable synaptic components for the shared lattice."""

from collections.abc import Mapping
from dataclasses import dataclass

from .lattice import Position, SpikingNode, Synapse


LABILE_LIMIT = 0.65
CONTRADICTIONS_REQUIRED = 3


@dataclass
class ReplaySynapse(Synapse):
    labile: float = 0.0
    stable: float = 0.0
    contradictions: int = 0

    def refresh_weight(self):
        self.weight = max(self.labile, self.stable)

    def consolidate(self):
        self.stable += 0.45 * max(0.0, self.labile - self.stable)
        self.refresh_weight()

    def contradict(self, rate: float):
        self.contradictions = min(CONTRADICTIONS_REQUIRED, self.contradictions + 1)
        if self.contradictions == CONTRADICTIONS_REQUIRED:
            self.stable *= 1.0 - rate
            self.refresh_weight()


class ReplayNode(SpikingNode):
    """Learn a fast component during wake and retain a slow component across interference."""

    def forge_link(self, target: Position, weight: float, *, plastic: bool = True):
        existing = target in self.links
        if not existing and plastic and not 0 <= weight <= LABILE_LIMIT:
            raise ValueError("a plastic replay link needs a nonnegative weight within the labile limit")
        super().forge_link(target, weight, plastic=plastic)
        if not existing and plastic:
            self.links[target] = ReplaySynapse(weight, labile=weight)

    def potentiate(self, target: Position, amount: float):
        self.forge_link(target, 0.0)
        synapse = self.links[target]
        if isinstance(synapse, ReplaySynapse):
            synapse.labile = max(0.0, min(LABILE_LIMIT, synapse.labile + amount))
            if amount > 0:
                synapse.contradictions = max(0, synapse.contradictions - 1)
            synapse.refresh_weight()

    def learn(self, spikes: set[Position], excitatory_spikes: set[Position], fired: bool, trace: float,
              *, modulation: Mapping[Position, float] | None = None):
        if fired:
            for target, synapse in self.links.items():
                if isinstance(synapse, ReplaySynapse) and target not in spikes:
                    factor = modulation.get(target, 1.0) if modulation is not None else 1.0
                    synapse.labile *= 1 - (1 - self.synaptic_retention) * factor
                    synapse.refresh_weight()
        amount = self.potentiation_rate * (fired + (trace if trace >= 0.25 else 0.0))
        if self.inhibitory or not amount:
            return
        for target in self.neighbours:
            if target in excitatory_spikes:
                factor = modulation.get(target, 1.0) if modulation is not None else 1.0
                if factor:
                    self.potentiate(target, amount * factor)
