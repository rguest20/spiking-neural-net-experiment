"""Types for travelers presented by the Rule Crossing environment."""

from typing import TypeAlias

Traveler: TypeAlias = tuple[tuple[str, str], ...]
Party: TypeAlias = tuple[Traveler, ...]
