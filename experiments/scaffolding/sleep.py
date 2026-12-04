"""Consolidate wake episodes into sparse prototypes with spiking recall."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite

from brain.competition import build_competition
from brain.lattice import Position, SpikingLattice, SpikingNode


@dataclass
class Prototype:
    observations: int = 0
    support: float = 0.0
    features: dict[str, float] = field(default_factory=dict)
    following: dict[str, float] = field(default_factory=dict)

    def consolidate(
        self, cues: list[frozenset[str]], events: dict[frozenset[str], Counter[str]],
        *, half_life: float, agreement: float,
    ):
        features: Counter[str] = Counter()
        following: Counter[str] = Counter()
        for cue in cues:
            event_counts = events[cue]
            count = sum(event_counts.values())
            following.update(event_counts)
            for feature in cue:
                features[feature] += count
        count = sum(following.values())
        retention = 2 ** (-count / half_life)
        self.observations += count
        self.support = self.support * retention + count
        floor = min(1.5, agreement * self.support)
        self.features = self.merge_evidence(self.features, features, retention, floor)
        self.following = self.merge_evidence(self.following, following, retention, floor)

    @staticmethod
    def merge_evidence(previous: dict[str, float], incoming: Counter[str], retention: float, floor: float):
        evidence = {name: count * retention for name, count in previous.items()}
        for name, count in incoming.items():
            evidence[name] = evidence.get(name, 0.0) + count
        return {name: count for name, count in evidence.items() if count >= floor}


@dataclass(frozen=True)
class Recall:
    prototypes: frozenset[int] = frozenset()
    completion: frozenset[str] = frozenset()
    prediction: frozenset[str] = frozenset()


class SleepMemory:
    """Buffer episodes while awake and install their summary connections during sleep."""

    def __init__(
        self, *, similarity: float = 0.60, agreement: float = 0.60,
        thresholds: tuple[float, ...] = (1.7, 2.0, 2.3, 2.6), half_life: float = 16.0,
        event_thresholds: Mapping[str, float] | None = None,
    ):
        if not 0 < similarity <= 1 or not 0.5 < agreement <= 1:
            raise ValueError("similarity must be in (0, 1] and agreement in (0.5, 1]")
        if not thresholds or not all(value > 0 for value in thresholds):
            raise ValueError("the readout needs positive firing thresholds")
        if not isfinite(half_life) or half_life <= 0:
            raise ValueError("the evidence half-life must be finite and positive")
        if event_thresholds is not None and not all(0 < value <= 1 for value in event_thresholds.values()):
            raise ValueError("event firing thresholds must be in (0, 1]")
        self.similarity = similarity
        self.agreement = agreement
        self.thresholds = thresholds
        self.half_life = half_life
        self.event_thresholds = dict(event_thresholds or {})
        self.pending: list[tuple[frozenset[str], str]] = []
        self.prototypes: list[Prototype] = []
        self.lattice: SpikingLattice | None = None
        self.feature_cells: dict[str, Position] = {}
        self.completion_cells: dict[Position, str] = {}
        self.prediction_cells: dict[Position, str] = {}

    def observe(self, features: frozenset[str], following: str):
        if not features or not following:
            raise ValueError("wake episodes need a cue and a later event")
        self.pending.append((features, following))

    def core(self, prototype: Prototype) -> set[str]:
        return {name for name, count in prototype.features.items() if count >= self.agreement * prototype.support}

    @staticmethod
    def overlap(left: frozenset[str], right: set[str] | frozenset[str]) -> float:
        return len(left & right) / len(left | right)

    def assign(self, cues: list[frozenset[str]]) -> list[list[frozenset[str]]]:
        prior_cores = [self.core(pattern) or set(pattern.features) for pattern in self.prototypes]
        assigned: list[list[frozenset[str]]] = [[] for _ in prior_cores]
        novel: list[list[frozenset[str]]] = []
        for cue in cues:
            overlaps = [self.overlap(cue, core) for core in prior_cores]
            best = max(overlaps, default=0.0)
            if best >= self.similarity and overlaps.count(best) == 1:
                assigned[overlaps.index(best)].append(cue)
                continue
            # A new cluster accepts a cue only if it matches every member's original features.
            cluster = next((group for group in novel if all(self.overlap(cue, other) >= self.similarity
                                                           for other in group)), None)
            if cluster is None:
                novel.append([cue])
            else:
                cluster.append(cue)
        return assigned + novel

    def sleep(self):
        if not self.pending:
            return
        events: dict[frozenset[str], Counter[str]] = {}
        for cue, following in self.pending:
            events.setdefault(cue, Counter())[following] += 1
        assignments = self.assign(sorted(events, key=lambda cue: tuple(sorted(cue))))
        self.prototypes.extend(Prototype() for _ in range(len(assignments) - len(self.prototypes)))
        for pattern, cues in zip(self.prototypes, assignments, strict=True):
            if cues:
                pattern.consolidate(cues, events, half_life=self.half_life, agreement=self.agreement)
        self._build_readout()
        self.pending.clear()

    def _build_readout(self):
        cores = [self.core(pattern) for pattern in self.prototypes]
        frequency = Counter(feature for core in cores for feature in core)
        self.feature_cells = {feature: (0, index) for index, feature in enumerate(sorted(frequency))}
        outputs = tuple((1, index) for index in range(len(cores)))
        weights: dict[Position, dict[Position, float]] = {cell: {} for cell in self.feature_cells.values()}
        for pattern, core, output in zip(self.prototypes, cores, outputs, strict=True):
            for feature in core:
                reliability = pattern.features[feature] / pattern.support
                gain = min(0.95, 3.2 / frequency[feature] ** 2)
                weights[self.feature_cells[feature]][output] = reliability * gain
        self.lattice = build_competition(weights, outputs, self.thresholds, inhibition=True)

        feature_outputs = {feature: (4, index) for index, feature in enumerate(sorted(frequency))}
        events = sorted({name for pattern in self.prototypes for name in pattern.following})
        event_outputs = {event: (5, index) for index, event in enumerate(events)}
        self.completion_cells = {cell: feature for feature, cell in feature_outputs.items()}
        self.prediction_cells = {cell: event for event, cell in event_outputs.items()}
        for cell in feature_outputs.values():
            self.lattice.nodes[cell] = SpikingNode((), threshold=self.agreement)
        for event, cell in event_outputs.items():
            self.lattice.nodes[cell] = SpikingNode((), threshold=self.event_thresholds.get(event, self.agreement))

        for pattern, core, output in zip(self.prototypes, cores, outputs, strict=True):
            links = {feature_outputs[feature]: pattern.features[feature] / pattern.support for feature in core}
            links.update({event_outputs[name]: count / pattern.support for name, count in pattern.following.items()})
            node = self.lattice.nodes[output]
            node.neighbours = tuple(links)
            for target, weight in links.items():
                node.forge_link(target, weight, plastic=False)

    def recall(self, features: frozenset[str]) -> Recall:
        if self.lattice is None:
            return Recall()
        stimulus = {self.feature_cells[feature] for feature in features if feature in self.feature_cells}
        trace = self.lattice.probe(stimulus)
        fired = set().union(*trace)
        matches = frozenset(index for row, index in fired if row == 1)
        if len(matches) != 1:
            return Recall(prototypes=matches)
        return Recall(
            prototypes=matches,
            completion=frozenset(self.completion_cells[cell] for cell in fired & self.completion_cells.keys()),
            prediction=frozenset(self.prediction_cells[cell] for cell in fired & self.prediction_cells.keys()),
        )
