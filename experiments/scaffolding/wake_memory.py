"""Experimentally keep contradictory outcomes available until consolidation."""

from collections.abc import Hashable


class WakeVeto:
    """Suppress a predicted transition for the current wake cycle."""

    def __init__(self):
        self._failed: set[tuple[Hashable, str]] = set()

    def blocks(self, context: Hashable, action: str) -> bool:
        return (context, action) in self._failed

    def observe(self, context: Hashable, action: str, predicted: str | None, actual: str):
        if predicted is not None and predicted != actual:
            self._failed.add((context, action))

    def reset(self):
        self._failed.clear()
