"""Neural efference copy, temporal associations and spontaneous replay."""

from collections.abc import Mapping
from dataclasses import dataclass
from random import Random

from .associative import InhibitoryRelay
from .cooperative import CreditRelay
from .lattice import Position, SpikingLattice
from .sleep_replay import ReplaySynapse


@dataclass
class SequenceNode(CreditRelay):
    sequence_targets: tuple[Position, ...] = ()
    replay_activity: float = 0.0
    replay_tick: int = 0

    def learn(self, spikes: set[Position], excitatory_spikes: set[Position], fired: bool, trace: float,
              *, modulation: Mapping[Position, float] | None = None):
        # Temporal updates run after propagation; this rule only regulates local efficacy.
        total = sum(self.links[target].weight for target in self.sequence_targets)
        if total > 3.0:
            for target in self.sequence_targets:
                link = self.links[target]
                if not isinstance(link, ReplaySynapse):
                    raise TypeError("sequence contacts must be replay synapses")
                link.labile *= 3.0 / total
                link.stable *= 3.0 / total
                link.refresh_weight()


class PredictionCircuit:
    """A fast recurrent population connected to the slower sensory population.

    Only actual motor spikes drive efference copies. Temporal connectivity is
    learned from neural firing, not supplied action consequences or episodes.
    """

    def __init__(self, lattice: SpikingLattice, seed: int, *, replay: bool, efference: bool = True):
        self.lattice = lattice
        self.rng = Random(seed)
        self.replay_enabled = replay
        self.efference_enabled = efference
        self.nodes: dict[Position, SequenceNode] = {}
        self.feature_nodes: dict[Position, Position] = {}
        self.motor_nodes: dict[Position, Position] = {}
        self.motors: list[Position] = []
        self.pre_traces: dict[Position, tuple[float, int]] = {}
        self.quiet_ticks = 0
        self.replay_remaining = 0
        self.replay_active = False
        self.next_replay_tick = 128
        self.replay_ticks = 0
        self.replayed_edges = 0
        self.temporal_updates = 0

    def _join(self, position: Position, node: SequenceNode) -> tuple[tuple[Position, Position], ...]:
        peers = self.rng.sample(tuple(self.nodes), min(8, len(self.nodes)))
        self.lattice.add_node(position, node)
        edges = []
        for peer in peers:
            for source, target in ((position, peer), (peer, position)):
                owner = node if source == position else self.nodes[source]
                owner.neighbours += (target,)
                owner.sequence_targets += (target,)
                owner.forge_link(target, 0.0)
                edges.append((source, target))
        inhibitor_position = (-6, len(self.nodes) // 8)
        if inhibitor_position not in self.lattice.nodes:
            self.lattice.add_node(inhibitor_position, InhibitoryRelay(
                (), inhibitory=True, refractory_ticks=0, adaptation_rate=0.1,
            ))
        inhibitor = self.lattice.nodes[inhibitor_position]
        node.neighbours += (inhibitor_position,)
        node.forge_link(inhibitor_position, 0.35, plastic=False)
        inhibitor.neighbours += (position,)
        inhibitor.forge_link(position, -0.2)
        self.nodes[position] = node
        return tuple(edges)

    def register_motor(self, motor: Position) -> tuple[tuple[Position, Position], ...]:
        if motor in self.motors:
            return ()
        self.motors.append(motor)
        edges = []
        for fast in self.feature_nodes.values():
            owner = self.nodes[fast]
            owner.neighbours += (motor,)
            owner.forge_link(motor, 0.06)
            edges.append((fast, motor))
        if not self.efference_enabled:
            return tuple(edges)
        position = (-5, len(self.motor_nodes))
        node = SequenceNode((), threshold=0.75, refractory_ticks=1, adaptation_rate=0.1)
        edges.extend(self._join(position, node))
        physical = self.lattice.nodes[motor]
        physical.neighbours += (position,)
        physical.forge_link(position, 1.1, plastic=False)
        self.motor_nodes[motor] = position
        return tuple(edges)

    def register_relay(self, relay: Position) -> tuple[tuple[Position, Position], ...]:
        if relay in self.feature_nodes:
            return ()
        position = (-4, len(self.feature_nodes))
        node = SequenceNode(tuple(self.motors), threshold=0.75,
                            refractory_ticks=1, adaptation_rate=0.1)
        for motor in self.motors:
            node.forge_link(motor, 0.06)
        edges = [(position, motor) for motor in self.motors]
        edges.extend(self._join(position, node))
        cortical = self.lattice.nodes[relay]
        cortical.neighbours += (position,)
        cortical.forge_link(position, 0.8, plastic=False)
        node.neighbours += (relay,)
        node.forge_link(relay, 0.55, plastic=False)
        edges.extend(((relay, position), (position, relay)))
        self.feature_nodes[relay] = position
        return tuple(edges)

    def _trace(self, position: Position, tick: int) -> float:
        level, written = self.pre_traces.get(position, (0.0, tick))
        return level * 0.96 ** (tick - written)

    def currents(self, tick: int, *, observed: bool, learning: bool) -> dict[Position, float]:
        self.quiet_ticks = 0 if observed else self.quiet_ticks + 1
        self.replay_active = False
        if observed:
            self.replay_remaining = 0
        if (learning and self.replay_enabled and self.nodes and self.quiet_ticks >= 16
                and tick >= self.next_replay_tick and not self.replay_remaining):
            self.replay_remaining = 6
            self.next_replay_tick = tick + 128
        if not self.replay_remaining:
            return {}
        self.replay_remaining -= 1
        self.replay_active = True
        self.replay_ticks += 1
        currents = {}
        for position, node in self.nodes.items():
            recent_activity = node.replay_activity * 0.995 ** (tick - node.replay_tick)
            current = 0.2 + 0.6 * recent_activity + self.rng.uniform(-0.15, 0.15)
            if self.rng.random() < 0.05:
                current += 1.0
            currents[position] = current
        return currents

    def observe_tick(self, previous: set[Position], fired: set[Position], tick: int, *, learning: bool):
        traces = {position: self._trace(position, tick) for position in self.nodes}
        for position in previous & self.nodes.keys():
            traces[position] = 1.0
        if learning:
            for source, node in self.nodes.items():
                pre = traces[source]
                if pre < 0.1 and source not in fired:
                    continue
                for target in node.sequence_targets:
                    amount = 0.05 * pre if target in fired else 0.0
                    if source in fired and target not in fired:
                        amount -= 0.008 * traces[target]
                    amount *= self.lattice.learning_factor(source, target)
                    if not amount:
                        continue
                    before = node.links[target].weight
                    node.potentiate(target, amount)
                    self.temporal_updates += node.links[target].weight != before
                    if pre >= 0.1 and target in fired and node.links[target].weight > 0.05:
                        self.replayed_edges += self.replay_active
        for position, level in traces.items():
            self.pre_traces[position] = (1.0 if position in fired else level, tick)
            if position in fired:
                self.nodes[position].replay_activity = 1.0
                self.nodes[position].replay_tick = tick

    def ablate_sequences(self):
        """An explicit anatomical control, never an ordinary training operation."""
        for node in self.nodes.values():
            targets = set(node.sequence_targets)
            for target in targets:
                del node.links[target]
            node.neighbours = tuple(target for target in node.neighbours if target not in targets)
            node.sequence_targets = ()

    def reset_activity(self):
        """Clear transient physiology only for an explicit scientific intervention."""
        self.pre_traces.clear()
        for node in self.nodes.values():
            node.replay_activity = 0.0
            node.replay_tick = self.lattice.context_clock
        self.quiet_ticks = 0
        self.replay_remaining = 0
        self.replay_active = False
        self.next_replay_tick = self.lattice.context_clock + 128
