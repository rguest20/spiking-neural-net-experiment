"""A sparse recurrent context circuit embedded in a cooperative decision lattice."""

from dataclasses import dataclass
from math import isfinite
from random import Random

from .cooperative import CooperativeBrain, CreditRelay
from .lattice import CONTEXT_PLASTICITY_MODES, Position

DEFAULT_DEPRESSION_RATE = 0.00005
DEFAULT_STABLE_DECAY_RATE = 0.000025


@dataclass(frozen=True)
class TemporalReservoir:
    """Learned recurrent paths whose momentary activity is part of the brain state."""

    cells: tuple[Position, ...]
    rng: Random
    input_fanout: int
    recurrent_fanout: int
    input_weight: float
    recurrent_weight: float
    depression_rate: float
    stable_decay_rate: float
    normalize_outgoing: bool
    normalization_scale: float

    @classmethod
    def attach(
        cls, brain: CooperativeBrain, menu: tuple[str, ...], seed: int, *,
        cells: int = 48, input_fanout: int = 8, recurrent_fanout: int = 5,
        input_weight: float = 0.55, recurrent_weight: float = 0.28,
        depression_rate: float = DEFAULT_DEPRESSION_RATE,
        stable_decay_rate: float = DEFAULT_STABLE_DECAY_RATE,
        normalize_outgoing: bool = False, normalization_scale: float = 1.0,
    ):
        if cells < 4 or input_fanout < 1 or recurrent_fanout < 1:
            raise ValueError("the reservoir needs at least four cells and positive fanout")
        if (not isfinite(depression_rate) or depression_rate < 0 or not 0 <= stable_decay_rate < 1
                or not isfinite(normalization_scale) or normalization_scale <= 0):
            raise ValueError("plasticity rates must be finite and nonnegative; stable decay must be below one")
        row = max(position[0] for position in brain.lattice.nodes) + 1
        positions = tuple((row, index) for index in range(cells))
        for position in positions:
            recurrent = tuple(target for target in positions if target != position)
            relay = CreditRelay((*brain.controllers[menu].motors, *recurrent))
            for motor in brain.controllers[menu].motors:
                relay.forge_link(motor, 0.12 + brain.initialization.choice((-0.002, 0.0, 0.002)))
            relay.threshold = 0.6
            relay.adaptation_rate = 0.25
            relay.adaptation_decay = 0.9
            brain.lattice.nodes[position] = relay
        rng = Random(seed)
        reservoir = cls(positions, rng, input_fanout, recurrent_fanout, input_weight, recurrent_weight,
                        depression_rate, stable_decay_rate, normalize_outgoing, normalization_scale)
        for source in positions:
            targets = rng.sample([position for position in positions if position != source],
                                 min(recurrent_fanout, cells - 1))
            relay = brain.lattice.nodes[source]
            for target in targets:
                relay.forge_link(target, recurrent_weight)
        return reservoir

    def connect_inputs(self, brain: CooperativeBrain, sensory: set[Position], *, learn: bool):
        """Give each new sensory relay a random projection into the shared reservoir."""
        if not learn:
            return
        for receptor in sensory:
            sensor = brain.lattice.nodes[receptor]
            relay_position, = sensor.neighbours
            relay = brain.lattice.nodes[relay_position]
            existing = [target for target in relay.neighbours if target in self.cells]
            missing = self.input_fanout - len(existing)
            if missing <= 0:
                continue
            candidates = [target for target in self.cells if target not in existing]
            targets = self.rng.sample(candidates, min(missing, len(candidates)))
            for target in targets:
                relay.neighbours += (target,)
                relay.forge_link(target, self.input_weight)

    def _tick(self, brain, stimulus, motor_gate, *, learn):
        previous = brain.lattice.spikes.copy()
        fired = brain.lattice.tick(stimulus, currents=motor_gate)
        if learn:
            # Coactivity potentiates; repeated pre-only activity depresses the labile and stable traces.
            updated_sources = set()
            for source in previous:
                node = brain.lattice.nodes[source]
                if not isinstance(node, CreditRelay):
                    continue
                for target, link in node.links.items():
                    if target not in self.cells or not link.plastic:
                        continue
                    factor = brain.lattice.learning_factor(source, target) * brain.lattice.tag_factor(source, target)
                    if target in fired:
                        node.potentiate(target, 0.012 * factor)
                        if factor:
                            brain.lattice.reinforce_context(source, target)
                    elif self.depression_rate:
                        link.labile = max(0.0, link.labile - self.depression_rate * factor)
                        contradiction = brain.lattice.contradiction_factor(source, target, factor)
                        if contradiction:
                            link.contradict(self.stable_decay_rate * contradiction)
                        link.refresh_weight()
                    else:
                        continue
                    brain.dirty.add((source, target))
                    updated_sources.add(source)
            if self.normalize_outgoing:
                for source in updated_sources:
                    node = brain.lattice.nodes[source]
                    budget = self.normalization_scale * (
                        self.recurrent_fanout * self.recurrent_weight if source in self.cells
                        else self.input_fanout * self.input_weight
                    )
                    links = [(target, link) for target, link in node.links.items()
                             if target in self.cells and link.plastic]
                    # Normalize the expressed outgoing efficacy, not only its fast trace.
                    # Otherwise consolidated (stable) weight can exceed the budget
                    # indefinitely while the labile trace appears to be in range.
                    total = sum(max(link.labile, link.stable) for _, link in links)
                    if total > budget:
                        if brain.lattice.context_mode in CONTEXT_PLASTICITY_MODES:
                            stable = sum(link.stable for _, link in links)
                            excess = sum(max(0.0, link.labile - link.stable) for _, link in links)
                            scale = max(0.0, max(budget, stable) - stable) / excess if excess else 1.0
                            for target, link in links:
                                if link.labile > link.stable:
                                    link.labile = link.stable + (link.labile - link.stable) * scale
                                    link.refresh_weight()
                                    brain.dirty.add((source, target))
                        else:
                            scale = budget / total
                            for target, link in links:
                                link.labile *= scale
                                link.stable *= scale
                                link.refresh_weight()
                                brain.dirty.add((source, target))
        return fired

    def present(
        self, brain: CooperativeBrain, menu: tuple[str, ...], features: frozenset[str], *,
        gap: int = 2, learn: bool = True,
    ):
        if gap < 0:
            raise ValueError("inter-event gap must be nonnegative")
        sensory = brain._encode(features, menu, grow=learn)
        self.connect_inputs(brain, sensory, learn=learn)
        self._tick(brain, sensory, brain._context_motor_gate(menu), learn=learn)
        for _ in range(gap + 1):
            self._tick(brain, None, brain._context_motor_gate(menu), learn=learn)

    def reset_activity(self, brain: CooperativeBrain):
        """Clear transient neural state at an episode boundary, retaining every synapse."""
        brain.lattice.reset_activity()
        brain.eligibility.clear()
        brain.reset_perception()

    def disconnect_recurrence(self, brain: CooperativeBrain):
        """Cut all context projections on this copy while preserving direct sensory paths."""
        for node in brain.lattice.nodes.values():
            if not isinstance(node, CreditRelay):
                continue
            for target in tuple(node.links):
                if target in self.cells:
                    del node.links[target]
            node.neighbours = tuple(target for target in node.neighbours if target not in self.cells)
