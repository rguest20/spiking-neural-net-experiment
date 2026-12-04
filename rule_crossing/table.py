"""Choose sensory inputs whose joint values predict complementary gate outcomes."""

import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from math import lgamma, log

from experiments.scaffolding.sleep import SleepMemory

from .types import Party


Features = dict[str, bool]


@dataclass(frozen=True)
class GateChoice:
    gate: str
    recalled: bool


class RuleBrain:
    """Learn a small truth table from feedback and recall its choices through spikes."""

    def __init__(self, gates: tuple[str, str], seed: int, *, max_inputs: int = 2, compare_pairs: bool = True):
        if len(gates) != 2 or gates[0] == gates[1] or not 0 <= max_inputs <= 2:
            raise ValueError("rule learning requires two distinct gates and a budget of zero to two inputs")
        self.gates = gates
        self.random = random.Random(seed)
        self.max_inputs = max_inputs
        self.compare_pairs = compare_pairs
        self.inputs: tuple[str, ...] = ()
        self._examples: list[tuple[Features, bool]] = []
        self._readout = SleepMemory(similarity=1.0, thresholds=(0.60, 0.85))

    def encode(self, party: Party) -> Features:
        features = {f"traveler {number}:{name}={value}": True
                    for number, traveler in enumerate(party, 1) for name, value in traveler}
        if self.compare_pairs and len(party) == 2:
            left, right = map(dict, party)
            features.update({f"pair differs:{name}": left[name] != right[name] for name in left.keys() & right.keys()})
        return features

    @staticmethod
    def _case(features: Features, inputs: tuple[str, ...]) -> tuple[bool, ...]:
        return tuple(features.get(name, False) for name in inputs)

    @staticmethod
    def _cue(case: tuple[bool, ...]) -> frozenset[str]:
        return frozenset({"case:" + "".join("1" if bit else "0" for bit in case)})

    def observe(self, party: Party, gate: str, accepted: bool):
        if gate not in self.gates:
            raise ValueError(f"unknown gate {gate!r}")
        first_gate_accepts = (gate == self.gates[0]) == accepted
        self._examples.append((self.encode(party), first_gate_accepts))

    def sleep(self):
        if not self._examples:
            return
        candidates = sorted(set().union(*(features.keys() for features, _ in self._examples)))
        best_score = float("-inf")
        gates = {True: self.gates[0], False: self.gates[1]}
        readout_cases: dict[tuple[bool, ...], Counter[bool]] = {}
        for size in range(min(self.max_inputs, len(candidates)) + 1):
            for inputs in combinations(candidates, size):
                counts: dict[tuple[bool, ...], Counter[bool]] = defaultdict(Counter)
                for features, first_gate in self._examples:
                    counts[self._case(features, inputs)][first_gate] += 1
                # Integrate each row's Bernoulli likelihood under a uniform prior.
                score = sum(lgamma(row[True] + 1) + lgamma(row[False] + 1) - lgamma(sum(row.values()) + 2)
                            for row in counts.values())
                score -= size * log(max(2, len(candidates)))
                if score > best_score:
                    best_score, self.inputs, readout_cases = score, inputs, counts

        self._readout = SleepMemory(similarity=1.0, thresholds=(0.60, 0.85))
        for case, row in readout_cases.items():
            for first_gate, count in row.items():
                for _ in range(count):
                    self._readout.observe(self._cue(case), gates[first_gate])
        self._readout.sleep()

    def predict(self, party: Party) -> str | None:
        cue = self._cue(self._case(self.encode(party), self.inputs))
        events = self._readout.recall(cue).prediction
        return next(iter(events)) if len(events) == 1 else None

    def choose(self, party: Party) -> GateChoice:
        prediction = self.predict(party)
        if prediction is None:
            return GateChoice(self.random.choice(self.gates), False)
        return GateChoice(prediction, True)
