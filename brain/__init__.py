"""Reusable lattice models.

``create_brain`` is the default way to build a brain. It uses the Rust engine
when the ``spikebrain_engine`` extension is built and otherwise falls back to
the Python reference. ``engine="python"`` or ``SPIKEBRAIN_ENGINE=python``
selects the reference explicitly; ``SpikingBrain`` is the Python reference
class, kept for parity checks and for studies that inspect reference internals.
"""

import os

from .engine import RustSpikingBrain, available as rust_available
from .lattice import COLUMNS, ROWS, SpikingLattice, SpikingNode, Synapse
from .motor import MotorController
from .spiking_brain import SpikingBrain

ENGINES = ("rust", "python")


def default_engine() -> str:
    requested = os.environ.get("SPIKEBRAIN_ENGINE", "").strip().lower()
    if requested:
        if requested not in ENGINES:
            raise ValueError(f"SPIKEBRAIN_ENGINE must be one of {ENGINES}")
        return requested
    return "rust" if rust_available() else "python"


def create_brain(menus, seed, *, engine: str | None = None, **options):
    """Build a shared spiking brain on the selected engine (Rust by default)."""
    engine = default_engine() if engine is None else engine
    if engine == "rust":
        return RustSpikingBrain(menus, seed, **options)
    if engine == "python":
        return SpikingBrain(menus, seed, **options)
    raise ValueError(f"engine must be one of {ENGINES}")


__all__ = [
    "COLUMNS", "ROWS", "SpikingLattice", "SpikingNode", "Synapse", "MotorController", "SpikingBrain",
    "RustSpikingBrain", "create_brain", "default_engine", "rust_available",
]
