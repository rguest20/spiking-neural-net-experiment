"""Observational traces for frozen shared-brain decisions."""

from brain import RustSpikingBrain
from brain.diagnostics import last_motor_drive


def decision_trace(brain: RustSpikingBrain, menu: tuple[str, ...], cue: frozenset[str],
                   action: str | None, *, random_policy: bool) -> dict:
    record = {"observation": sorted(cue), "action": action}
    if not random_policy:
        record["net_motor_drive"] = last_motor_drive(brain, menu)
        record["relay_drive_tied"] = brain.last_tied
    return record
