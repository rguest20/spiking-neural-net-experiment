"""Experimentally transfer inspection outcomes between similar sensory profiles."""

from collections import Counter, defaultdict
from collections.abc import Collection, Mapping

from .context_attention import ContextAttention


class InspectionTransfer:
    """Build a small prior from learned neighbours after exploratory practice."""

    def __init__(self, *, learn_relevance: bool = True):
        self.learn_relevance = learn_relevance
        self.features: dict[bool, frozenset[str]] = {}
        self._profiles: dict[tuple[bool, str | None], dict[frozenset[str], Counter[bool]]] = {}
        self._cache: dict[tuple[frozenset[str], bool, str | None], float | None] = {}

    def fit(self, outcomes: Mapping[tuple[frozenset[str], bool, str | None], Collection[bool]]):
        self._profiles = {}
        self._cache.clear()
        for planned in (False, True):
            attention = ContextAttention(relative_gain=0.25)
            if self.learn_relevance:
                for (context, had_plan, action), samples in outcomes.items():
                    if had_plan == planned:
                        for success in samples:
                            attention.observe(context, action or "", success)
                attention.fit()
            if attention.features is not None:
                self.features[planned] = attention.features
            else:
                self.features.pop(planned, None)

        for (context, planned, action), samples in outcomes.items():
            cue = self._project(context, planned)
            profiles = self._profiles.setdefault((planned, action), defaultdict(Counter))
            profiles[cue].update(samples)

    def _project(self, context: frozenset[str], planned: bool) -> frozenset[str]:
        return context & self.features[planned] if planned in self.features else context

    def prior(self, context: frozenset[str], planned: bool, action: str | None) -> float | None:
        cue = self._project(context, planned)
        key = cue, planned, action
        if key not in self._cache:
            nearest = Counter()
            best = 0.0
            for other, counts in self._profiles.get((planned, action), {}).items():
                if not cue & other:
                    continue
                similarity = len(cue & other) / len(cue | other)
                if similarity > best:
                    best = similarity
                    nearest = counts.copy()
                elif similarity == best:
                    nearest.update(counts)
            self._cache[key] = (nearest[True] + 1) / (nearest.total() + 2) if nearest else None
        return self._cache[key]
