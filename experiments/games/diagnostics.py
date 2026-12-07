"""Observational traces for frozen shared-brain decisions."""

from brain import SpikingBrain


def decision_trace(brain: SpikingBrain, menu: tuple[str, ...], cue: frozenset[str],
                   action: str | None, *, random_policy: bool) -> dict:
    record = {"observation": sorted(cue), "action": action}
    if not random_policy:
        motors = brain.controllers[menu].motors
        record["net_motor_drive"] = {
            name: brain.lattice.last_drive.get(motor, 0.0)
            for name, motor in zip(menu, motors, strict=True)
        }
        record["relay_drive_tied"] = brain.last_tied
    return record
