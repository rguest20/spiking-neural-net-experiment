"""Error-driven growth of conjunction (coincidence-detecting) cells.

A single-feature readout cannot express rules whose meaning depends on a
combination of features, such as "red is safe only when the light is dim".
When a pair of co-active sensory channels keeps arriving with a large,
consistent prediction error, the brain grows a cell that fires only when both
channels' sensors fire together. The cell gets neutral plastic readout and
learns only through neuromodulated credit. Nothing is preallocated and no
feature meaning is used; the pair statistic is a supplied structural-plasticity
rule built from local co-activity and the broadcast prediction error.
"""

from collections.abc import Container, Iterable, Mapping
from dataclasses import dataclass, field

from .cooperative import CreditRelay
from .lattice import Position


@dataclass
class ConjunctionCell(CreditRelay):
    """Fires when both parent sensors fire on the same tick; no unmodulated Hebbian learning."""

    parents: tuple[Position, Position] = field(default=((0, 0), (0, 0)))

    def learn(self, spikes: set[Position], excitatory_spikes: set[Position], fired: bool, trace: float,
              *, modulation: Mapping[Position, float] | None = None):
        return


@dataclass
class PairStatistic:
    error: float = 0.0
    count: int = 0


class ConjunctionGrowth:
    """Track signed prediction error per co-active pair and nominate one pair to grow."""

    def __init__(self, *, rate: float = 0.2, threshold: float = 0.5, minimum: int = 8):
        self.rate = rate
        self.threshold = threshold
        self.minimum = minimum
        self.pairs: dict[tuple[Position, Position], PairStatistic] = {}
        self.grown: dict[tuple[Position, Position], Position] = {}

    def observe(self, active: Iterable[Position], error: float, *,
                relative_drive: Mapping[Position, float] | None = None,
                existing: Container[tuple[Position, Position]] = ()) -> tuple[Position, Position] | None:
        best, best_error = None, 0.0
        active = sorted(active)
        for index, first in enumerate(active):
            for second in active[index + 1:]:
                pair = first, second
                if pair in self.grown or pair in existing:
                    continue
                statistic = self.pairs.setdefault(pair, PairStatistic())
                signal = error
                if relative_drive is not None:
                    # Prefer a weakly represented feature alongside a stronger contributor.
                    signal *= abs(relative_drive[first] - relative_drive[second])
                statistic.error += self.rate * (signal - statistic.error)
                statistic.count += 1
                if (statistic.count >= self.minimum and abs(statistic.error) >= self.threshold
                        and abs(statistic.error) > best_error):
                    best, best_error = pair, abs(statistic.error)
        return best
