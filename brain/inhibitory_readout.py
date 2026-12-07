"""Learned feedforward inhibition from sensory channels onto motor readout.

Each experienced sensory channel can grow an inhibitory interneuron driven by
the same sensor as its excitatory relay (feedforward inhibition). Its motor
contacts obey Dale's law: they are never excitatory. They start silent and
change only through neuromodulated three-factor credit, so a feature can learn
evidence *against* an action. No feature meaning or task rule is supplied.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from .cooperative import CreditRelay, CreditSynapse
from .lattice import Position


@dataclass
class InhibitorySynapse(CreditSynapse):
    """Labile and stable components hold the inhibitory magnitude."""

    def refresh_weight(self):
        self.weight = -max(0.0, max(self.labile, self.stable) + self.fast)


@dataclass
class ReadoutInterneuron(CreditRelay):
    """A feedforward inhibitory cell whose readout learns only from credit."""

    def learn(self, spikes: set[Position], excitatory_spikes: set[Position], fired: bool, trace: float,
              *, modulation: Mapping[Position, float] | None = None):
        return

    def connect_motor(self, motor: Position):
        if motor not in self.links:
            self.neighbours += (motor,)
            self.links[motor] = InhibitorySynapse(0.0, labile=0.0)
