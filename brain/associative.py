"""Task-neutral recurrent association and local excitability regulation."""

from collections.abc import Mapping
from dataclasses import dataclass, field

from .cooperative import CreditRelay
from .intrinsic import IntrinsicLattice
from .lattice import Position, SpikingNode
from .sleep_replay import ReplaySynapse


@dataclass
class SensoryEvidence:
    """Recency of each relay's own feedforward sensory input, shared by a lattice.

    A relay is supported while its input is recent; an observation is ongoing
    while any sensory input arrived within ``window`` ticks.
    """

    decay: float = 0.5
    window: int = 2
    tick: int = 0
    last_any: int | None = None
    last_input: dict[Position, int] = field(default_factory=dict)

    def support(self, position: Position) -> float:
        last = self.last_input.get(position)
        return 0.0 if last is None else self.decay ** (self.tick - last)

    @property
    def observing(self) -> bool:
        return self.last_any is not None and self.tick - self.last_any <= self.window


@dataclass
class AssociativeRelay(CreditRelay):
    association_targets: tuple[Position, ...] = ()
    association_dirty: set[Position] = field(default_factory=set)
    association_rate: float = 0.08
    evidence: SensoryEvidence | None = field(default=None, repr=False, compare=False)

    def _association_link(self, target: Position) -> ReplaySynapse:
        link = self.links[target]
        if not isinstance(link, ReplaySynapse):
            raise TypeError("associative contacts must be replay synapses")
        return link

    def learn(self, spikes: set[Position], excitatory_spikes: set[Position], fired: bool, trace: float,
              *, modulation: Mapping[Position, float] | None = None):
        # Sensory coactivity teaches recurrent contacts, never the motor readout.
        evidence = self.evidence
        for target in self.association_targets:
            link = self._association_link(target)
            before = link.weight
            factor = modulation.get(target, 1.0) if modulation is not None else 1.0
            coactive = target in excitatory_spikes and (fired or trace >= 0.25)
            amount = self.association_rate * (fired + (trace if trace >= 0.25 else 0.0)) * factor
            if coactive and evidence is not None and evidence.support(target) < 0.25:
                if evidence.observing:
                    # The contact predicted activity that the target's own input did not supply.
                    link.labile = max(0.0, link.labile - amount)
                    link.stable = max(0.0, link.stable - amount)
                    link.refresh_weight()
            elif coactive:
                self.potentiate(target, amount)
            elif fired:
                link.labile *= 1 - 0.01 * factor
                link.refresh_weight()
            if link.weight != before:
                self.association_dirty.add(target)
        total = sum(self.links[target].weight for target in self.association_targets)
        if total > 3.0:
            # Local synaptic scaling applies to both timescales, including established contacts.
            for target in self.association_targets:
                link = self._association_link(target)
                link.labile *= 3.0 / total
                link.stable *= 3.0 / total
                link.refresh_weight()
                self.association_dirty.add(target)

    def consolidate_associations(self) -> int:
        updates = 0
        for target in sorted(self.association_dirty):
            link = self._association_link(target)
            if link.labile > link.stable:
                link.consolidate()
                updates += 1
        self.association_dirty.clear()
        return updates


@dataclass
class InhibitoryRelay(SpikingNode):
    """Adjust inhibitory efficacy using the activity of its local targets."""

    target_activity: dict[Position, float] = field(default_factory=dict)

    def learn(self, spikes: set[Position], excitatory_spikes: set[Position], fired: bool, trace: float,
              *, modulation: Mapping[Position, float] | None = None):
        for target, link in self.links.items():
            average = self.target_activity.get(target, 0.0)
            average += 0.1 * (float(target in spikes) - average)
            self.target_activity[target] = average
            if fired and link.plastic:
                factor = modulation.get(target, 1.0) if modulation is not None else 1.0
                link.weight = max(-4.0, min(-0.012, link.weight - 0.02 * (average - 0.2) * factor))


class AssociativeLattice(IntrinsicLattice):
    def __init__(self, *, nodes, sparse=True, context_mode="off"):
        super().__init__(nodes, regulate_thresholds=True, sparse=sparse, context_mode=context_mode)
        self.learning_ticks = 0
        self.last_spike_ticks: dict[Position, int] = {}
        # Shared with relays only when evidence-gated association is enabled.
        self.evidence: SensoryEvidence | None = None
        self.sensory_inputs: dict[Position, Position] = {}
        self.intrinsic_updates = 0
        self.association_consolidations = 0

    def reset_activity(self, *, preserve=frozenset()):
        super().reset_activity(preserve=preserve)
        for position, node in self.nodes.items():
            if position not in preserve and hasattr(node, "remaining"):
                node.remaining = 0
        self.last_spike_ticks = {position: tick for position, tick in self.last_spike_ticks.items()
                                 if position in preserve}
        if self.evidence is not None:
            self.evidence.last_any = None
            self.evidence.last_input = {position: tick for position, tick in self.evidence.last_input.items()
                                        if position in preserve}

    def tick(self, stimulus=None, *, learning=False, competition=(), currents=None):
        self.intrinsic_learning = learning
        if self.evidence is not None:
            # A relay receives feedforward input on the tick after its sensor spikes.
            tick = self.context_clock + 1
            self.evidence.tick = tick
            for sensor in self.spikes & self.sensory_inputs.keys():
                self.evidence.last_input[self.sensory_inputs[sensor]] = tick
                self.evidence.last_any = tick
        spikes = super().tick(stimulus, learning=learning, competition=competition, currents=currents)
        for position in spikes:
            self.last_spike_ticks[position] = self.context_clock
        if learning:
            self.learning_ticks += 1
            if self.learning_ticks % 64 == 0:
                self.intrinsic_updates += self.intrinsic_sleep()
                for node in self.nodes.values():
                    if isinstance(node, AssociativeRelay):
                        self.association_consolidations += node.consolidate_associations()
        return spikes
