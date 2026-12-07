"""Learn to select one of two spiking effectors from actions and their outcomes."""

import random
from collections.abc import Iterable
from dataclasses import dataclass
from math import exp, log

from .lattice import Position, SpikingLattice, SpikingNode


@dataclass(frozen=True)
class FeatureTrace:
    sources: tuple[Position, ...]
    margins: dict[Position, float]


@dataclass(frozen=True)
class ChoiceTrace:
    features: tuple[FeatureTrace, ...]
    motor_sources: tuple[Position, ...]
    action: int
    other_probability: float


class SpikingChoice:
    """A sparse, initially uncommitted layer with reward-gated plasticity."""

    def __init__(
        self, channels: Iterable[str], seed: int, *, hidden: int = 64, depth: int = 1, plastic_features: bool = True,
        motor_rate: float = 0.055, feature_rate: float = 0.18,
    ):
        if hidden < 0 or depth < 1:
            raise ValueError("hidden population must be nonnegative and depth must be positive")
        self.random = random.Random(seed)
        self.inputs = {name: (0, index) for index, name in enumerate(channels)}
        self.layers = tuple(tuple((row, col) for col in range(hidden)) for row in range(1, depth + 1)) if hidden else ()
        self.biases = ((0, len(self.inputs)), *((row, hidden) for row in range(1, len(self.layers) + 1)))
        self.motors = ((len(self.layers) + 1, 0), (len(self.layers) + 1, 1))
        self.plastic_features = plastic_features
        self.motor_rate = motor_rate
        self.feature_rate = feature_rate
        self.temperature = 0.7
        self._trace: ChoiceTrace | None = None

        nodes = {motor: SpikingNode(()) for motor in self.motors}
        populations = (tuple(self.inputs.values()), *self.layers)
        self.feature_sources = tuple(source for population in populations[:-1] for source in population)
        for row, population in enumerate(populations):
            targets = self.layers[row] if row < len(self.layers) else self.motors
            bias = self.biases[row]
            for source in (*population, bias):
                node = nodes[source] = SpikingNode(targets)
                if row < len(self.layers):
                    self._wire_features(node, bias=source == bias, scale=0.36 if row == 0 else 0.18)
                else:
                    self._wire_motor(node)
        self.lattice = SpikingLattice(nodes=nodes, sparse=True)
        self.initial_feature_links = self.feature_links

    def _wire_features(self, node: SpikingNode, *, bias: bool, scale: float):
        for target in node.neighbours:
            if bias:
                node.forge_link(target, self.random.uniform(0.65, 1.35), plastic=self.plastic_features)
            elif self.random.random() < 0.35:
                node.forge_link(target, self.random.gauss(0, scale), plastic=self.plastic_features)

    def _wire_motor(self, node: SpikingNode):
        weight = self.random.uniform(-0.06, 0.06)
        node.forge_link(self.motors[0], weight)
        node.forge_link(self.motors[1], -weight)

    @property
    def feature_links(self) -> int:
        return sum(len(self.lattice.nodes[source].links) for source in self.feature_sources)

    @property
    def strong_feature_links(self) -> int:
        return sum(abs(link.weight) >= 0.15 for source in self.feature_sources
                   for link in self.lattice.nodes[source].links.values())

    def _sense(self, channels: Iterable[str], *, learning: bool) -> tuple[tuple[FeatureTrace, ...], set[Position]]:
        self.lattice.reset_activity()
        self._trace = None
        sensory = {self.inputs[name] for name in channels}
        traces = []
        fired = self.lattice.tick(sensory | {self.biases[0]})
        for features, bias in zip(self.layers, self.biases[1:], strict=True):
            sources = fired
            fired = self.lattice.tick({bias})
            if learning and self.plastic_features:
                margins = {feature: self.lattice.last_drive.get(feature, 0.0) - 1.0 for feature in features}
                traces.append(FeatureTrace(tuple(sorted(sources)), margins))
        return tuple(traces), fired

    def _remember_choice(
        self, traces: tuple[FeatureTrace, ...], fired: set[Position], action: int, difference: float,
    ):
        other_probability = 1.0 / (1.0 + exp(min(60, max(-60, difference / self.temperature))))
        self._trace = ChoiceTrace(traces, tuple(sorted(fired)), action, other_probability)

    def watch(self, channels: Iterable[str], demonstrated_action: int, *, imitate: bool = False):
        """Mark a witnessed action for feedback, or copy it without an external outcome."""
        if not isinstance(demonstrated_action, int) or demonstrated_action not in (0, 1):
            raise ValueError("demonstrated action must be 0 or 1")
        traces, fired = self._sense(channels, learning=True)
        observed, other = self.motors[demonstrated_action], self.motors[1 - demonstrated_action]
        nodes = self.lattice.nodes
        # Use the same afferent drive as the motor competition would see.
        difference = sum(nodes[source].links[observed].weight - nodes[source].links[other].weight
                         for source in sorted(fired))
        self._remember_choice(traces, fired, demonstrated_action, difference)
        if imitate:
            self.feedback(1.0)

    def act(self, channels: Iterable[str], *, learning: bool) -> int:
        traces, fired = self._sense(channels, learning=learning)
        order = list(self.motors)
        noise = dict.fromkeys(self.motors, 0.0)
        if learning:
            self.random.shuffle(order)
            for motor in self.motors:
                noise[motor] = -self.temperature * log(-log(max(self.random.random(), 1e-12)))
        spikes = self.lattice.tick(competition=tuple(order), currents={motor: 10.0 + noise[motor] for motor in order})
        winner = next(motor for motor in order if motor in spikes)
        action = self.motors.index(winner)
        if learning:
            loser = self.motors[1 - action]
            drive = self.lattice.last_drive
            difference = (drive[winner] - noise[winner]) - (drive[loser] - noise[loser])
            self._remember_choice(traces, fired, action, difference)
        return action

    def feedback(self, reward: float):
        if self._trace is None:
            return
        trace = self._trace
        self._trace = None
        # Successful and rejected choices correct the signed motor prediction in opposite directions.
        surprise = trace.other_probability if reward > 0 else 1.0 - trace.other_probability
        credit = reward * surprise * (1 if trace.action == 0 else -1)
        nodes = self.lattice.nodes
        left, right = self.motors
        self._update_features(trace.features, {left: credit, right: -credit})
        for source in trace.motor_sources:
            links = nodes[source].links
            previous = links[left].weight
            previous_other = links[right].weight
            weight = max(-2.0, min(2.0, links[left].weight + self.motor_rate * credit))
            links[left].weight = weight
            links[right].weight = -weight
            links[left].observe_update(weight - previous)
            links[right].observe_update(-weight - previous_other)

    def _update_features(self, traces: tuple[FeatureTrace, ...], signal: dict[Position, float]):
        nodes = self.lattice.nodes
        updates = []
        for trace in reversed(traces):
            layer_credit: dict[Position, float] = {}
            for feature, margin in trace.margins.items():
                if abs(margin) >= 0.8:
                    continue
                encoded = sum(nodes[feature].links[target].weight * value
                              for target, value in signal.items() if target in nodes[feature].links)
                slope = 1.0 - abs(margin) / 0.8
                layer_credit[feature] = max(-2.0, min(2.0, encoded * slope))
            updates.append((trace.sources, layer_credit))
            signal = layer_credit

        for sources, credit in updates:
            for feature, value in credit.items():
                change = self.feature_rate * value
                if abs(change) < 0.001:
                    continue
                for source in sources:
                    node = nodes[source]
                    node.forge_link(feature, 0.0)
                    link = node.links[feature]
                    previous = link.weight
                    link.weight = max(-2.0, min(2.0, link.weight + change))
                    link.observe_update(link.weight - previous)
