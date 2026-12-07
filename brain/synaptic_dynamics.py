"""Short-term facilitation and resource depletion for an individual synapse."""

from dataclasses import dataclass, field
from math import exp, isfinite


@dataclass
class SynapticDynamics:
    """Local, tick-based short-term synaptic dynamics.

    ``release`` returns the transmission gain relative to the synapse's baseline
    weight. Facilitation and available resources persist between calls; long-term
    synaptic weights are deliberately outside this class.
    """

    facilitation_tau: float
    recovery_tau: float
    utilization: float
    facilitation: float = field(default=0.0, init=False)
    resources: float = field(default=1.0, init=False)
    last_tick: int | None = field(default=None, init=False)
    _last_gain: float | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self):
        for name, value in (
            ("facilitation_tau", self.facilitation_tau),
            ("recovery_tau", self.recovery_tau),
        ):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and positive")
        if (isinstance(self.utilization, bool)
                or not isinstance(self.utilization, (int, float))
                or not isfinite(self.utilization)
                or not 0 < self.utilization <= 1):
            raise ValueError("utilization must be finite and in (0, 1]")

    def _validate_tick(self, tick: int) -> None:
        if isinstance(tick, bool) or not isinstance(tick, int):
            raise ValueError("tick must be an integer")
        if self.last_tick is not None:
            if tick < self.last_tick:
                raise ValueError("tick cannot move backwards")

    def _state_before_release(self, tick: int) -> tuple[float, float]:
        """Return decayed facilitation and recovered resources without mutation."""
        if self.last_tick is None:
            return self.facilitation, self.resources
        elapsed = tick - self.last_tick
        return (
            self.facilitation * exp(-elapsed / self.facilitation_tau),
            1.0 - (1.0 - self.resources) * exp(-elapsed / self.recovery_tau),
        )

    def gain(self, tick: int) -> float:
        """Return the prospective release gain without changing synaptic state."""
        self._validate_tick(tick)
        if self.last_tick == tick and self._last_gain is not None:
            return self._last_gain
        facilitation, resources = self._state_before_release(tick)
        facilitation += self.utilization * (1.0 - facilitation)
        return facilitation * resources / self.utilization

    def reset_activity(self, tick: int) -> None:
        """Clear transient physiology at ``tick`` without rewinding the clock."""
        self._validate_tick(tick)
        cached_gain = self._last_gain if self.last_tick == tick else None
        self.facilitation = 0.0
        self.resources = 1.0
        self.last_tick = tick
        self._last_gain = cached_gain

    def release(self, tick: int) -> float:
        """Return one release's gain, evolving state by elapsed integer ticks.

        Calling this repeatedly for the same tick returns the cached gain without
        consuming resources a second time. A tick earlier than the previous
        release is rejected.
        """
        self._validate_tick(tick)
        if self.last_tick is not None:
            if tick == self.last_tick and self._last_gain is not None:
                return self._last_gain
        facilitation, resources = self._state_before_release(tick)
        self.facilitation = facilitation
        self.resources = resources

        self.facilitation += self.utilization * (1.0 - self.facilitation)
        amount_released = self.facilitation * self.resources
        self.resources -= amount_released
        self.last_tick = tick
        self._last_gain = amount_released / self.utilization
        return self._last_gain
