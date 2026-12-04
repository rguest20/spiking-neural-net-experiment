"""Discover an arbitrary convention with a scripted partner."""

import random

from experiments.scaffolding.action_memory import ActionMemory
from experiments.scaffolding.sleep import SleepMemory


CHIRPS = ("chirp_1", "chirp_2", "chirp_3")
LIGHTS = ("amber", "blue")


def run(seed: int, trace: bool) -> list[str]:
    world = random.Random(seed)
    policy = random.Random(seed + 1000)
    brain = ActionMemory(CHIRPS, memory_factory=lambda: SleepMemory(similarity=0.42, half_life=5))
    mapping = dict(zip(world.sample(CHIRPS, 3), (*LIGHTS, "none"), strict=True))
    lines = []

    def turn(index: int, phase: str, *, learning: bool) -> bool:
        light = world.choice(LIGHTS)
        cue = frozenset({f"light:{light}", f"hue:{light}", f"reflection:{light}",
                         f"clutter:{world.randrange(8) + 8 * (not learning)}", f"room_noise:{world.randrange(8)}"})
        if learning and policy.random() < 0.30:
            chirp = policy.choice(CHIRPS)
        else:
            chirp = brain.choose(cue, {"food_dropped": 1.0, "nothing": -1.0}, policy)
        result = "food_dropped" if mapping[chirp] == light else "nothing"
        if trace and index < 6:
            lines.append(f"{phase}: {light} light → {chirp} → {result}")
        if learning:
            brain.observe(cue, chirp, result)
            if index % 12 == 11:
                brain.sleep()
        return result == "food_dropped"

    def frozen(phase: str) -> int:
        return sum(turn(index, phase, learning=False) for index in range(60))

    before = frozen("Before practice")
    for index in range(144):
        turn(index, "Practice", learning=True)
    trained = frozen("After practice")
    mapping = {chirp: LIGHTS[1 - LIGHTS.index(lever)] if lever in LIGHTS else lever for chirp, lever in mapping.items()}
    reversed_partner = frozen("Partner switched")
    for index in range(144):
        turn(index, "Practice with new partner convention", learning=True)
    adapted = frozen("After further practice")
    lines.append(f"Frozen trials with fresh clutter: {before}/60 before training, {trained}/60 trained, "
                 f"{reversed_partner}/60 after the partner switched levers, {adapted}/60 after further play.")
    return lines
