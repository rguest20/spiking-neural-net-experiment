"""Replay and consolidate labile synapses on the live lattice."""

import random
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass

from .lattice import Position, SpikingLattice, SpikingNode, Synapse


LABILE_LIMIT = 0.65
CONTRADICTIONS_REQUIRED = 3
CONTRADICTION_DRIVE_FRACTION = 0.8
DEFAULT_STABLE_DECAY = 0.025


@dataclass
class ReplaySynapse(Synapse):
    labile: float = 0.0
    stable: float = 0.0
    contradictions: int = 0

    def refresh_weight(self):
        self.weight = max(self.labile, self.stable)

    def consolidate(self):
        self.stable += 0.45 * max(0.0, self.labile - self.stable)
        self.refresh_weight()

    def contradict(self, rate: float):
        self.contradictions = min(CONTRADICTIONS_REQUIRED, self.contradictions + 1)
        if self.contradictions == CONTRADICTIONS_REQUIRED:
            self.stable *= 1.0 - rate
            self.refresh_weight()


class ReplayNode(SpikingNode):
    """Learn a fast component during wake and retain a slow component across interference."""

    def forge_link(self, target: Position, weight: float, *, plastic: bool = True):
        existing = target in self.links
        if not existing and plastic and not 0 <= weight <= LABILE_LIMIT:
            raise ValueError("a plastic replay link needs a nonnegative weight within the labile limit")
        super().forge_link(target, weight, plastic=plastic)
        if not existing and plastic:
            self.links[target] = ReplaySynapse(weight, labile=weight)

    def potentiate(self, target: Position, amount: float):
        self.forge_link(target, 0.0)
        synapse = self.links[target]
        if isinstance(synapse, ReplaySynapse):
            previous = synapse.labile
            synapse.labile = max(0.0, min(LABILE_LIMIT, synapse.labile + amount))
            synapse.observe_update(synapse.labile - previous)
            if amount > 0:
                synapse.contradictions = max(0, synapse.contradictions - 1)
            synapse.refresh_weight()

    def learn(self, spikes: set[Position], excitatory_spikes: set[Position], fired: bool, trace: float):
        if fired:
            for target, synapse in self.links.items():
                if isinstance(synapse, ReplaySynapse) and target not in spikes:
                    old_labile = synapse.labile
                    synapse.labile *= 0.95
                    synapse.observe_update(synapse.labile - old_labile)
                    synapse.refresh_weight()
        amount = 0.25 * (fired + (trace if trace >= 0.25 else 0.0))
        if self.inhibitory or not amount:
            return
        for target in self.neighbours:
            if target in excitatory_spikes:
                self.potentiate(target, amount)


class SleepLattice(SpikingLattice):
    """Start a bounded sleep phase at a quiet boundary when pressure or time is high."""

    def __init__(
        self, nodes: dict[Position, SpikingNode], replay_cells: tuple[Position, ...],
        primed_cells: tuple[Position, ...], rng: random.Random, *, wake_limit: int | None = None,
        saturation_limit: int | None = None, replay_count: int = 16, replay: bool = True,
        stable_decay: float = DEFAULT_STABLE_DECAY,
        homeostatic_topology: bool = False,
        topology_seed: int = 0,
    ):
        if (not replay_cells or set(replay_cells) & set(primed_cells)
                or any(position not in nodes for position in (*replay_cells, *primed_cells))):
            raise ValueError("sleep needs existing, separate replay and priming regions")
        if replay_count < 1 or any(limit is not None and limit < 1 for limit in (wake_limit, saturation_limit)):
            raise ValueError("sleep limits and replay count must be positive")
        if not 0 <= stable_decay < 1:
            raise ValueError("stable decay must be in [0, 1)")
        super().__init__(nodes=nodes, sparse=True,
                         homeostatic_topology=homeostatic_topology,
                         topology_seed=topology_seed)
        self.replay_cells = replay_cells
        self.replay_region = frozenset(replay_cells)
        self.priming = dict.fromkeys(primed_cells, 0.45)
        self.rng = rng
        self.wake_limit = wake_limit
        self.saturation_limit = saturation_limit
        self.replay_count = replay_count
        self.replay = replay
        self.stable_decay = stable_decay
        self.sleep_enabled = True
        self.wake_ticks = 0
        self.sleep_counts: Counter[str] = Counter()
        self.pruned_links = 0
        self.replay_nodes = tuple(node for node in nodes.values() if isinstance(node, ReplayNode))

    def _sleep_reason(self) -> str | None:
        if self.saturation_limit is not None:
            saturated = sum(isinstance(synapse, ReplaySynapse) and synapse.labile >= 0.6
                            for node in self.replay_nodes for synapse in node.links.values())
            if saturated >= self.saturation_limit:
                return "saturation"
        if self.wake_limit is not None and self.wake_ticks >= self.wake_limit:
            return "timer"
        return None

    def _consolidate(self, previous: set[Position], fired: set[Position]):
        for source in previous:
            for target, synapse in self.nodes[source].links.items():
                if target in fired and isinstance(synapse, ReplaySynapse):
                    synapse.consolidate()

    def _weaken_contradicted_links(self, fired: set[Position]):
        active_assemblies = self.replay_region & fired
        if len(active_assemblies) != 1:
            return
        silent_assemblies = self.replay_region - active_assemblies
        inputs: dict[Position, list[tuple[Position, ReplaySynapse]]] = defaultdict(list)
        for source in fired - self.replay_region:
            for target, link in self.nodes[source].links.items():
                if target in silent_assemblies and isinstance(link, ReplaySynapse) and link.stable:
                    inputs[target].append((source, link))

        for target, active_links in inputs.items():
            node = self.nodes[target]
            stable_drive = sum(link.stable for _, link in active_links)
            # A silent assembly needs near-threshold support from the cue to count as a contradiction.
            if stable_drive >= CONTRADICTION_DRIVE_FRACTION * node.threshold:
                for source, link in active_links:
                    link.contradict(self.stable_decay)
                    reverse = node.links.get(source)
                    if isinstance(reverse, ReplaySynapse):
                        reverse.contradict(self.stable_decay)

    def _sleep(self, reason: str):
        if self.replay:
            for _ in range(self.replay_count):
                self.reset_activity()
                # A background pulse starts an assembly. Learned links determine the replay.
                start = super().tick({self.rng.choice(self.replay_cells)})
                recalled = super().tick(currents=self.priming)
                completed = super().tick(competition=self.replay_cells)
                self._consolidate(start, recalled)
                self._consolidate(recalled, completed)
        for node in self.replay_nodes:
            for target, synapse in list(node.links.items()):
                if isinstance(synapse, ReplaySynapse):
                    synapse.labile *= 0.6
                    synapse.refresh_weight()
                    if synapse.weight < 0.05:
                        del node.links[target]
                        self.pruned_links += 1
        self.sleep_topology()
        self.replay_nodes = tuple(node for node in self.nodes.values() if isinstance(node, ReplayNode))
        self.reset_activity()
        self.wake_ticks = 0
        self.sleep_counts[reason] += 1

    def tick(
        self, stimulus: set[Position] | None = None, *, learning: bool = False,
        competition: tuple[Position, ...] = (),
        currents: Mapping[Position, float] | None = None,
    ) -> set[Position]:
        if self.sleep_enabled and not (stimulus or currents or competition or self.spikes):
            reason = self._sleep_reason()
            if reason is not None:
                self._sleep(reason)
        self.wake_ticks += 1
        fired = super().tick(stimulus, learning=learning, competition=competition, currents=currents)
        if learning and self.stable_decay:
            self._weaken_contradicted_links(fired)
        return fired
