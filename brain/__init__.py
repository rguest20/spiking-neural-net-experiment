"""The Spikebrain shared spiking brain.

Neural state and learning live in the Rust engine (``engine/``, module
``spikebrain_engine``). Python environments talk to a brain only through
observations, action groups, elapsed time and outcomes. ``brain.research``
holds read-only instrumentation and explicit scientific interventions, and
``brain.diagnostics`` holds engine-neutral read-only helpers.
"""

from .engine import RustSpikingBrain, available as rust_available

ENGINES = ("rust",)


def create_brain(menus, seed, *, engine: str = "rust", **options) -> RustSpikingBrain:
    """Build a shared spiking brain."""
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}")
    return RustSpikingBrain(menus, seed, **options)


__all__ = ["RustSpikingBrain", "create_brain", "rust_available"]
