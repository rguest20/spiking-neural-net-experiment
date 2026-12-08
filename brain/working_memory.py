"""Sensory working memory: persistent cells that hold observed evidence.

A memory cell starts holding only when its own sensor fires, so it stores what
was actually observed rather than what recurrent completion inferred. It then
keeps firing for a cell-intrinsic hold window, like plateau-potential
persistent firing, unless it is inhibited. Its readout learns only through
neuromodulated credit. An inhibitory partner holds evidence *against*
actions in the same way. Optional action-triggered inhibition lets carrying
out an action clear the memory.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from .cooperative import CreditRelay
from .inhibitory_readout import ReadoutInterneuron
from .lattice import Position


class _Holding:
    hold_ticks: int
    remaining: int

    def integrate(self, drive: float, *, inhibited: bool = False) -> bool:
        if inhibited or drive < 0:
            self.remaining = 0
            self.potential = 0.0
            return False
        if drive >= self.threshold:
            self.remaining = self.hold_ticks
        elif self.remaining > 0 and drive > 0:
            self.remaining -= 1
        else:
            return False
        self.potential = 0.0
        return True

    def learn(self, spikes: set[Position], excitatory_spikes: set[Position], fired: bool, trace: float,
              *, modulation: Mapping[Position, float] | None = None):
        return


@dataclass
class MemoryCell(_Holding, CreditRelay):
    hold_ticks: int = 12
    remaining: int = 0


@dataclass
class InhibitoryMemoryCell(_Holding, ReadoutInterneuron):
    hold_ticks: int = 12
    remaining: int = 0


class MemoryGateCell(CreditRelay):
    """Compete via reward-plastic inputs and preserve the fixed release output."""

    def learn(self, spikes: set[Position], excitatory_spikes: set[Position], fired: bool, trace: float,
              *, modulation: Mapping[Position, float] | None = None):
        return
