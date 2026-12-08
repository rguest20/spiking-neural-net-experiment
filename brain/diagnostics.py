"""Read-only diagnostic snapshots shared by the Python reference and the Rust engine.

A snapshot is scientific instrumentation. It copies neural state into plain
Python values; changing a snapshot never changes the brain. Ordinary
environment interactions should not depend on it.
"""

from .associative import AssociativeRelay, InhibitoryRelay
from .conjunctions import ConjunctionCell
from .cooperative import CreditRelay, CreditSynapse
from .inhibitory_readout import InhibitorySynapse, ReadoutInterneuron
from .prediction import SequenceNode
from .working_memory import InhibitoryMemoryCell, MemoryCell, MemoryGateCell


def _node_kind(node) -> str:
    # Order matters: more specific classes first.
    for cls, name in (
        (InhibitoryMemoryCell, "inhibitory_memory"), (MemoryCell, "memory"),
        (MemoryGateCell, "memory_gate"), (ReadoutInterneuron, "interneuron"),
        (ConjunctionCell, "conjunction"), (SequenceNode, "sequence"),
        (AssociativeRelay, "associative_relay"), (InhibitoryRelay, "inhibitory_relay"),
    ):
        if isinstance(node, cls):
            return name
    if type(node).__name__ == "ActivityRelay":
        return "activity_relay"
    if isinstance(node, CreditRelay):
        return "credit_relay"
    return "node"


def _link_kind(link) -> str:
    if isinstance(link, InhibitorySynapse):
        return "inhibitory"
    if isinstance(link, CreditSynapse):
        return "credit"
    return "plain"


def python_snapshot(brain) -> dict:
    """Copy the observable neural state of a Python reference brain."""
    lattice = brain.lattice
    nodes = {}
    links = {}
    for position, node in lattice.nodes.items():
        nodes[position] = {
            "kind": _node_kind(node), "inhibitory": node.inhibitory,
            "threshold": node.threshold, "potential": node.potential,
            "refractory": node.refractory, "adaptation": node.adaptation,
            "action_recency": node.action_recency,
        }
        for target, link in node.links.items():
            links[position, target] = {
                "kind": _link_kind(link), "plastic": link.plastic, "weight": link.weight,
                "labile": getattr(link, "labile", 0.0), "stable": getattr(link, "stable", 0.0),
                "fast": getattr(link, "fast", 0.0), "contradictions": getattr(link, "contradictions", 0),
            }
    reward = getattr(lattice, "reward_system", None)
    prediction = getattr(lattice, "prediction", None)
    return {
        "engine": "python",
        "clock": lattice.context_clock,
        "spikes": sorted(lattice.spikes),
        "nodes": nodes,
        "links": links,
        "eligibility": dict(brain.eligibility),
        "motor_bias": dict(brain.motor_bias),
        "counters": {
            "decisions": brain.decisions, "sleeps": brain.sleeps,
            "consolidations": brain.consolidations, "reward_updates": brain.reward_updates,
            "curiosity_total": brain.curiosity_total, "curiosity_outcomes": brain.curiosity_outcomes,
            "replay_ticks": prediction.replay_ticks if prediction is not None else 0,
            "temporal_updates": prediction.temporal_updates if prediction is not None else 0,
            "reward_feedback_count": reward.feedback_count if reward is not None else 0,
            "predicted_reward": reward.predicted_reward if reward is not None else 0.0,
        },
    }


def snapshot(brain) -> dict:
    """Return a read-only snapshot for either engine."""
    native = getattr(brain, "snapshot", None)
    if callable(native):
        return native()
    return python_snapshot(brain)


def size(brain) -> tuple[int, int]:
    """Neuron and synapse counts without copying full state."""
    native = getattr(brain, "network_size", None)
    if callable(native):
        return native()
    return len(brain.lattice.nodes), sum(len(node.links) for node in brain.lattice.nodes.values())


def last_motor_drive(brain, menu) -> dict:
    """Drive each action's motor received on the last tick, for either engine."""
    native = getattr(brain, "last_motor_drive", None)
    if callable(native):
        return native(menu)
    motors = brain.controllers[menu].motors
    return {action: brain.lattice.last_drive.get(motor, 0.0) for action, motor in zip(menu, motors)}


def context_mode(brain) -> str:
    mode = getattr(brain, "context_mode", None)
    return mode if isinstance(mode, str) else brain.lattice.context_mode
