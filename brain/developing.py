"""Composition of general neural mechanisms on the shared associative lattice."""

from random import Random

from .associative import AssociativeLattice, AssociativeRelay
from .lattice import Position
from .neuromodulation import NeuralRewardSystem
from .prediction import PredictionCircuit, SequenceNode
from .sleep_replay import ReplaySynapse
from .synaptic_dynamics import SynapticDynamics


SYSTEMS = ("short-term", "reward", "replay", "prediction")
# SpikingBrain options that each earned their place in matched experiments
# (see EXPERIMENTS.md). They are the defaults whenever "reward" is enabled;
# PREVIOUS_DEFAULTS switches them all off to reproduce earlier results.
INTEGRATED_OPTIONS = {
    "inhibitory_readout": True,
    "conjunctions": True,
    "reward_attention": True,
    "reward_fast_gain": 10.0,
    "conjunction_fast_consolidation": 0.1,
    "sensory_memory": 12,
    "memory_action_reset": True,
}
PREVIOUS_DEFAULTS = {
    "inhibitory_readout": False,
    "conjunctions": False,
    "reward_attention": False,
    "reward_fast_gain": 0.0,
    "conjunction_fast_consolidation": 0.0,
    "sensory_memory": 0,
    "memory_action_reset": False,
}


class DevelopingLattice(AssociativeLattice):
    def __init__(self, *, nodes, systems: tuple[str, ...], seed: int, context_mode="off",
                 reward_pairing_decay: float | None = None, reward_tag_capture: float = 0.0,
                 reward_reconsolidation: bool = False, reward_alarm_gain: float = 0.0,
                 reward_fast_gain: float = 0.0, reward_fast_volatility: bool = False,
                 reward_attention: bool = False, reward_fast_consolidation: float = 0.0,
                 reward_td: bool = False, reward_td_discount: float = 1.0,
                 reward_frustration_gain: float = 0.0, reward_frustration_decay: float = 0.95,
                 reward_frustration_suppression: bool = True):
        super().__init__(nodes=nodes, context_mode=context_mode)
        self.systems = systems
        self.rng = Random(seed)
        self.dynamics: dict[tuple[Position, Position], SynapticDynamics] = {}
        self._transmission_gains: dict[tuple[Position, Position], float] = {}
        self.reward_dirty: set[tuple[Position, Position]] = set()
        self.reward_system = (
            NeuralRewardSystem(self, dirty=self.reward_dirty, decay=0.99, critic_decay=0.9,
                               pairing_decay=reward_pairing_decay, tag_capture=reward_tag_capture,
                               reconsolidate=reward_reconsolidation, alarm_gain=reward_alarm_gain,
                               fast_gain=reward_fast_gain, fast_volatility=reward_fast_volatility,
                               attention=reward_attention, fast_consolidation=reward_fast_consolidation,
                               td=reward_td, td_discount=reward_td_discount,
                               frustration_gain=reward_frustration_gain,
                               frustration_decay=reward_frustration_decay,
                               frustration_suppression=reward_frustration_suppression)
            if "reward" in systems else None
        )
        self.prediction = (PredictionCircuit(self, seed ^ 0xFA57, replay="replay" in systems,
                                            efference="prediction" in systems)
                           if "replay" in systems or "prediction" in systems else None)
        self.motors: set[Position] = set()

    def _attach_dynamics(self, edges):
        if "short-term" not in self.systems:
            return
        for edge in edges:
            if edge not in self.dynamics:
                self.dynamics[edge] = SynapticDynamics(
                    facilitation_tau=self.rng.choice((8.0, 32.0, 128.0)),
                    recovery_tau=self.rng.choice((12.0, 48.0, 192.0)),
                    utilization=0.2,
                )

    def register_motor(self, position: Position):
        if position in self.motors:
            return
        self.motors.add(position)
        if self.reward_system is not None:
            self.reward_system.register_motor(position)
        if self.prediction is not None:
            self._attach_dynamics(self.prediction.register_motor(position))
            if self.reward_system is not None and position in self.prediction.motor_nodes:
                self.reward_system.register_source(self.prediction.motor_nodes[position])

    def register_relay(self, position: Position):
        node = self.nodes[position]
        if not isinstance(node, AssociativeRelay):
            raise TypeError("a developing sensory relay must support associative learning")
        edges = [(position, target) for target in node.association_targets]
        edges.extend((target, position) for target in node.association_targets)
        self._attach_dynamics(edges)
        if self.prediction is not None:
            self._attach_dynamics(self.prediction.register_relay(position))
        if self.reward_system is not None:
            self.reward_system.register_source(position)
            if self.prediction is not None:
                self.reward_system.register_source(self.prediction.feature_nodes[position])

    def effective_weight(self, source: Position, target: Position) -> float:
        weight = super().effective_weight(source, target)
        edge = source, target
        if self.reward_system is not None and self.reward_system.frustration and edge in self.reward_system.frustration:
            weight *= 1.0 - self.reward_system.suppression(edge, self.context_clock)
        if edge in self._transmission_gains:
            return weight * self._transmission_gains[edge]
        state = self.dynamics.get(edge)
        return weight if state is None else weight * state.gain(self.context_clock)

    def discard_removed_contacts(self, edges):
        for edge in edges:
            self.dynamics.pop(edge, None)
            self._transmission_gains.pop(edge, None)
        self.reward_dirty.difference_update(edges)
        if self.reward_system is not None:
            self.reward_system.discard_removed_contacts(edges)

    def reset_activity(self, *, preserve=frozenset()):
        super().reset_activity(preserve=preserve)
        self._transmission_gains.clear()
        for state in self.dynamics.values():
            state.reset_activity(self.context_clock)
        if self.prediction is not None:
            self.prediction.reset_activity()
        if self.reward_system is not None:
            self.reward_system.reset_activity()

    def tick(self, stimulus=None, *, learning=False, competition=(), currents=None):
        tick = self.context_clock + 1
        previous = self.spikes.copy()
        self._transmission_gains = {}
        for source in previous:
            for target in self.nodes[source].links:
                edge = source, target
                state = self.dynamics.get(edge)
                if state is not None:
                    self._transmission_gains[edge] = state.release(tick)
        combined = dict(currents or {})
        if self.reward_system is not None:
            for target, current in self.reward_system.pending_currents(tick).items():
                combined[target] = combined.get(target, 0.0) + current
        if self.prediction is not None:
            for target, current in self.prediction.currents(
                    tick, observed=bool(stimulus), learning=learning).items():
                combined[target] = combined.get(target, 0.0) + current
        inactive = self.motors - set(competition)
        if self.prediction is not None and self.prediction.replay_active:
            inactive = self.motors
        for motor in inactive:
            incoming = sum(max(0.0, self.effective_weight(source, motor)) for source in previous
                           if motor in self.nodes[source].links)
            combined[motor] = -1.0 - self.nodes[motor].potential - incoming
        fired = super().tick(stimulus, learning=learning, competition=competition, currents=combined)
        if self.prediction is not None:
            self.prediction.observe_tick(previous, fired, tick, learning=learning)
        if self.reward_system is not None:
            self.reward_system.observe_tick(previous, fired, tick, learning)
        if learning and self.learning_ticks % 64 == 0:
            for source, target in tuple(self.reward_dirty):
                node = self.nodes[source]
                if target not in node.links:
                    continue
                if isinstance(node, SequenceNode) and target in node.sequence_targets:
                    continue
                if isinstance(node, AssociativeRelay) and target in node.association_targets:
                    continue
                link = node.links[target]
                if isinstance(link, ReplaySynapse) and link.labile > link.stable:
                    link.consolidate()
            self.reward_dirty.clear()
        return fired
