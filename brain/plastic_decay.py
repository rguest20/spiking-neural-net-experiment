"""Reward-modulated plasticity of synaptic trace decay."""

import random
from dataclasses import dataclass
from math import exp, isfinite, log

from .lattice import Position, SpikingNode
from .read_traces import ReadTrace, ReadTraceLattice


def _log_time_constant(decay: float) -> float:
    return -log(-log(decay))


@dataclass
class _DecayState:
    log_time_constant: float
    active_decay: float
    baseline: float = 0.0
    perturbation: int = 0
    eligibility: int = 0


class PlasticDecayLattice(ReadTraceLattice):
    """Explore a local decay rate on write and credit it when a read is attempted."""

    def __init__(
        self, nodes: dict[Position, SpikingNode], traces: tuple[ReadTrace, ...], rng: random.Random, *,
        learning_rate: float = 0.035, exploration: float = 0.12, baseline_rate: float = 0.05,
        minimum_decay: float = 0.70, maximum_decay: float = 0.997,
    ):
        if not 0 < minimum_decay < maximum_decay < 1:
            raise ValueError("decay bounds must increase within (0, 1)")
        if any(not minimum_decay <= trace.decay <= maximum_decay for trace in traces):
            raise ValueError("initial trace decay must lie within the learning bounds")
        if (not isfinite(learning_rate) or learning_rate <= 0 or not isfinite(exploration)
                or exploration <= 0 or not 0 < baseline_rate <= 1):
            raise ValueError("decay learning rates and exploration must be finite and positive")
        super().__init__(nodes, traces)
        self.rng = rng
        self.learning_rate = learning_rate
        self.exploration = exploration
        self.baseline_rate = baseline_rate
        self.minimum = _log_time_constant(minimum_decay)
        self.maximum = _log_time_constant(maximum_decay)
        self.decay_learning = False
        self._states = {trace: _DecayState(_log_time_constant(trace.decay), trace.decay) for trace in traces}

    def reset_activity(self, *, preserve: frozenset[Position] = frozenset()):
        super().reset_activity(preserve=preserve)
        for trace, state in self._states.items():
            if trace.target not in preserve:
                state.perturbation = 0
                state.eligibility = 0

    def learned_decay(self, trace: ReadTrace) -> float:
        return exp(-exp(-self._states[trace].log_time_constant))

    def _retain(self, trace: ReadTrace, level: float) -> float:
        state = self._states[trace]
        if trace.writer in self.spikes:
            state.perturbation = self.rng.choice((-1, 1)) if self.decay_learning else 0
            parameter = state.log_time_constant + self.exploration * state.perturbation
            bounded = min(self.maximum, max(self.minimum, parameter))
            state.active_decay = exp(-exp(-bounded))
        elif self.decay_learning and trace.reader in self.spikes and state.perturbation:
            # An attempted read can teach the decay rule even when no output spikes.
            state.eligibility = state.perturbation
        return level * state.active_decay

    def feedback(self, reward: float):
        if not -1 <= reward <= 1:
            raise ValueError("reward must be in [-1, 1]")
        if not self.decay_learning:
            return
        for state in self._states.values():
            if state.eligibility:
                surprise = reward - state.baseline
                change = self.learning_rate * surprise * state.eligibility
                parameter = state.log_time_constant + change
                state.log_time_constant = min(self.maximum, max(self.minimum, parameter))
                state.baseline += self.baseline_rate * surprise
                state.eligibility = 0
