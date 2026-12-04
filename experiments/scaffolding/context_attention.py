"""Experimentally select sensory marks by their ability to predict action outcomes."""

from collections import Counter, defaultdict


class ContextAttention:
    """Fit a feature mask once from exploratory actions and their feedback."""

    def __init__(self, *, minimum_support: int = 12, relative_gain: float = 0.8):
        if minimum_support < 1 or not 0 < relative_gain <= 1:
            raise ValueError("minimum support must be positive and relative gain must be in (0, 1]")
        self.minimum_support = minimum_support
        self.relative_gain = relative_gain
        self.features: frozenset[str] | None = None
        self._outcomes: dict[str, Counter[bool]] = defaultdict(Counter)
        self._marks: dict[str, dict[str, Counter[bool]]] = defaultdict(lambda: defaultdict(Counter))

    def observe(self, features: frozenset[str], action: str, success: bool):
        if self.features is not None:
            return
        self._outcomes[action][success] += 1
        for feature in features:
            self._marks[action][feature][success] += 1

    def fit(self):
        if self.features is not None:
            return
        gains: Counter[str] = Counter()
        total = sum(sum(outcomes.values()) for outcomes in self._outcomes.values())
        if not total:
            return
        for action, outcomes in self._outcomes.items():
            count = sum(outcomes.values())
            for feature, outcomes_with_mark in self._marks[action].items():
                present = sum(outcomes_with_mark.values())
                absent = count - present
                if min(present, absent) < self.minimum_support:
                    continue
                rate_with = outcomes_with_mark[True] / present
                rate_without = (outcomes[True] - outcomes_with_mark[True]) / absent
                # Reduction in squared outcome error from splitting this action's trials by feature.
                gains[feature] += present * absent / count * (rate_with - rate_without) ** 2 / total
        best = max(gains.values(), default=0.0)
        self.features = frozenset(
            feature for feature, gain in gains.items() if gain > 0 and gain >= self.relative_gain * best
        )
        self._outcomes.clear()
        self._marks.clear()

    def project(self, features: frozenset[str]) -> frozenset[str]:
        return features if self.features is None else features & self.features
