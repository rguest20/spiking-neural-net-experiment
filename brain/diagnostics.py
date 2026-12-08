"""Read-only diagnostic helpers.

A snapshot is scientific instrumentation. It copies neural state into plain
Python values; changing a snapshot never changes the brain. Ordinary
environment interactions should not depend on it.
"""


def snapshot(brain) -> dict:
    """Copy nodes, synapses, credit traces and counters into plain Python values."""
    return brain.snapshot()


def size(brain) -> tuple[int, int]:
    """Neuron and synapse counts without copying full state."""
    return brain.network_size()


def last_motor_drive(brain, menu) -> dict:
    """Drive each action's motor received on the last tick."""
    return brain.last_motor_drive(menu)
