"""Opt-in, sleep-time regulation of excitability from local wake activity."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass

from .lattice import Position, SpikingLattice, SpikingNode


@dataclass
class WakeActivity:
    driven_ticks: int = 0
    driven_spikes: int = 0


class IntrinsicLattice(SpikingLattice):
    """Count responses to positive local drive and adjust thresholds during sleep."""

    def __init__(
        self, nodes: dict[Position, SpikingNode], *, regulate_thresholds: bool = False, sparse: bool = True,
        include_fixed_infrastructure: bool = False, context_mode: str = "off",
    ):
        super().__init__(nodes=nodes, sparse=sparse, context_mode=context_mode)
        self.include_fixed_infrastructure = include_fixed_infrastructure
        self.regulate_thresholds = regulate_thresholds
        self.intrinsic_positions = {
            position for position, node in nodes.items() if include_fixed_infrastructure or not node.fixed_infrastructure
        }
        self.intrinsic_learning = regulate_thresholds
        self.reference_thresholds = (
            {position: nodes[position].threshold for position in self.intrinsic_positions} if regulate_thresholds else {}
        )
        self.wake_activity: defaultdict[Position, WakeActivity] = defaultdict(WakeActivity)

    def add_node(self, position: Position, node: SpikingNode):
        super().add_node(position, node)
        if self.include_fixed_infrastructure or not node.fixed_infrastructure:
            self.intrinsic_positions.add(position)
            if self.regulate_thresholds:
                self.reference_thresholds[position] = node.threshold

    def tick(
        self, stimulus: set[Position] | None = None, *, learning: bool = False,
        competition: tuple[Position, ...] = (), currents: Mapping[Position, float] | None = None,
    ) -> set[Position]:
        spikes = super().tick(stimulus, learning=learning, competition=competition, currents=currents)
        if self.intrinsic_learning:
            for position, drive in self.last_drive.items():
                if drive > 0 and position in self.reference_thresholds:
                    activity = self.wake_activity[position]
                    activity.driven_ticks += 1
                    activity.driven_spikes += position in spikes
        return spikes

    def intrinsic_sleep(self) -> int:
        """Apply a bounded step outside a broad response band and clear wake counters."""
        updates = 0
        if self.intrinsic_learning:
            for position, activity in self.wake_activity.items():
                if activity.driven_ticks < 4:
                    continue
                # A band allows different response rates without pulling every cell to a single target.
                response = activity.driven_spikes / activity.driven_ticks
                if 0.25 <= response <= 0.75:
                    continue
                node = self.nodes[position]
                reference = self.reference_thresholds[position]
                step = reference * (0.0025 if response > 0.75 else -0.0025)
                threshold = max(reference * 0.9, min(reference * 1.1, node.threshold + step))
                updates += threshold != node.threshold
                node.threshold = threshold
        self.wake_activity.clear()
        return updates
