"""Experimentally learn when a further sensory observation is worth its cost."""

import random
from collections import defaultdict, deque
from dataclasses import dataclass
from itertools import islice
from typing import Literal

from .inspection_transfer import InspectionTransfer


InspectionMode = Literal["learned", "random"]
InspectionContext = tuple[frozenset[str], bool]
InspectionKey = tuple[frozenset[str], bool, str | None]


@dataclass(frozen=True)
class Inspection:
    action: str
    cost: float


@dataclass
class InspectionReview:
    incumbent: InspectionKey
    previous: dict[InspectionKey, deque[bool]]


class InspectionPolicy:
    """Estimate terminal success with and without each available inspection."""

    def __init__(
        self, *, mode: InspectionMode = "learned", exploration: float = 0.30,
        history: int | None = 24, recheck: bool = True, transfer: InspectionTransfer | None = None,
    ):
        if not 0 <= exploration <= 1:
            raise ValueError("inspection exploration must be in [0, 1]")
        if history is not None and history < 1:
            raise ValueError("inspection history must be positive")
        self.mode = mode
        self.exploration = exploration
        self.recheck = recheck
        self.transfer = transfer
        self.rechecks = 0
        self.revisions = 0
        self._outcomes: dict[InspectionKey, deque[bool]] = defaultdict(lambda: deque(maxlen=history))
        self._reviews: dict[InspectionContext, InspectionReview] = {}
        self.reset()

    def reset(self):
        self._pending: InspectionKey | None = None

    def consolidate(self):
        if self.transfer is not None:
            # An unfinished review keeps its previous estimates until feedback confirms a change.
            outcomes = {key: samples for key, samples in self._outcomes.items() if key[:2] not in self._reviews}
            for review in self._reviews.values():
                outcomes.update(review.previous)
            self.transfer.fit(outcomes)

    def choose(
        self, context: frozenset[str], planned: bool, options: tuple[Inspection, ...],
        rng: random.Random, *, learning: bool,
    ) -> Inspection | None:
        if self.mode == "random":
            return None if planned else rng.choice(options)

        scope = context, planned
        offers: dict[str | None, Inspection | None] = {None: None}
        offers.update((option.action, option) for option in options)
        review = self._reviews.get(scope)

        def utility(option: Inspection | None) -> float:
            action = None if option is None else option.action
            cost = 0.0 if option is None else option.cost
            source = review.previous if review is not None and not learning else self._outcomes
            outcomes = source.get((*scope, action), ())
            prior = self.transfer.prior(context, planned, action) if self.transfer is not None else None
            probability = (sum(outcomes) + (1 if prior is None else 2 * prior)) / (len(outcomes) + 2)
            return probability - cost

        untested = []
        if learning and review is not None:
            for action, option in offers.items():
                if len(self._outcomes.get((*scope, action), ())) < 3:
                    untested.append(option)
            if not untested:
                self._finish_review(scope, review, tuple(offers))
        if untested:
            selected = rng.choice(untested)
        elif learning and rng.random() < self.exploration:
            selected = rng.choice(tuple(offers.values()))
        else:
            selected = max(offers.values(), key=utility)
        if learning:
            self._pending = context, planned, None if selected is None else selected.action
        return selected

    def feedback(self, success: bool):
        if self._pending is None:
            return
        self._record(self._pending, success)
        self.reset()

    def observe_demonstration(self, context: frozenset[str], planned: bool, action: str | None, success: bool):
        """Record a witnessed inspection and its outcome without making a choice."""
        self._record((context, planned, action), success)

    def _record(self, key: InspectionKey, success: bool):
        scope = key[:2]
        previous = self._outcomes[key]
        # The last two outcomes are the start of the streak, so assess reliability before them.
        should_review = (
            self.recheck and scope not in self._reviews and not success and len(previous) >= 8
            and not any(islice(reversed(previous), 2))
            and (sum(previous) + 1) / len(previous) >= 0.8
        )
        previous.append(success)
        if should_review:
            candidates = [candidate for candidate in self._outcomes if candidate[:2] == scope]
            saved = {candidate: self._outcomes.pop(candidate) for candidate in candidates}
            self._reviews[scope] = InspectionReview(key, saved)
            self.rechecks += 1

    def _finish_review(
        self, scope: InspectionContext, review: InspectionReview, actions: tuple[str | None, ...],
    ):
        del self._reviews[scope]
        still_works = any(self._outcomes.get(review.incumbent, ()))
        alternative_works = any(sum(self._outcomes[(*scope, action)]) >= 2 for action in actions)
        if not still_works and alternative_works:
            self.revisions += 1
            return
        for key, outcomes in review.previous.items():
            outcomes.extend(self._outcomes.get(key, ()))
            self._outcomes[key] = outcomes
