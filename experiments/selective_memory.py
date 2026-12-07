"""Learn which of five brief signals is worth keeping during the detour."""

import argparse
import random
from copy import deepcopy
from itertools import product

from brain import MotorController, SpikingLattice, SpikingNode
from .scaffolding.working_memory import RecurrentMemory

from .sensorimotor_detour import MOTOR, SEEDS, Detour


CHANNELS = tuple(((0, 2 * index), (0, 2 * index + 1)) for index in range(5))
RINGS = tuple(tuple((4 + value, phase) for phase in range(3)) for value in range(2))
PATTERNS = tuple(product(range(2), repeat=len(CHANNELS)))


def make_brain(rng: random.Random, *, continuous: bool = False) -> MotorController:
    nodes = {motor: SpikingNode((), threshold=0.04, fixed_infrastructure=True) for motor in MOTOR}
    readouts = ([], [])
    for exits in range(16):
        sensor = (1, exits)
        relays = ((2, 2 * exits), (2, 2 * exits + 1))
        nodes[sensor] = SpikingNode(relays, fixed_infrastructure=True)
        for bit, relay in enumerate(relays):
            readouts[bit].append(relay)
            nodes[relay] = SpikingNode(MOTOR, threshold=1.5, fixed_infrastructure=True)
            nodes[sensor].forge_link(relay, 1.0, plastic=False)
            for motor in MOTOR:
                nodes[relay].forge_link(motor, 0.20)

    memory = RecurrentMemory(CHANNELS, RINGS)
    memory.wire(nodes, tuple(tuple(targets) for targets in readouts), all_phases=continuous)
    return MotorController(
        SpikingLattice(nodes=nodes), MOTOR, rng, exploration=0.4, discount=0.9, rate=0.08, memory=memory,
        continuous=continuous,
    )


def episode(brain: MotorController, signals: tuple[int | None, ...], goal: int, *, learning: bool) -> bool:
    world = Detour(goal)
    brain.reset()
    while True:
        sensory = {world.exit_sensor()}
        if world.steps == 0:
            sensory.update(channel[value] for channel, value in zip(CHANNELS, signals, strict=True) if value is not None)
        action = brain.act(sensory, learning=learning)
        reward = world.step(action)
        brain.feedback(reward)
        if reward:
            return reward > 0


def probe(brain: MotorController, relevant: int, seed: int, *, flip_cue: bool = False) -> tuple[int, int]:
    saved_rng = brain.rng
    brain.rng = random.Random(seed)
    success = selected = 0
    try:
        for signals in PATTERNS:
            goal = signals[relevant]
            shown = tuple(value ^ (flip_cue and index == relevant) for index, value in enumerate(signals))
            success += episode(brain, shown, goal, learning=False)
            selected += brain.memory.selected_channel == CHANNELS[relevant]
    finally:
        brain.rng = saved_rng
    return success, selected


def warm_up(brain: MotorController, rng: random.Random, episodes: int):
    """Learn the motor task with one visible channel, varied between episodes."""
    for _ in range(episodes):
        goal = rng.randrange(2)
        channel = rng.randrange(len(CHANNELS))
        signals = tuple(goal if index == channel else None for index in range(len(CHANNELS)))
        episode(brain, signals, goal, learning=True)
    brain.memory.values = dict.fromkeys(CHANNELS, 0.0)
    brain.rate = 0.0
    brain.exploration = 0.0


def train_gate(brain: MotorController, rng: random.Random, relevant: int, episodes: int):
    for _ in range(episodes):
        signals = rng.choice(PATTERNS)
        episode(brain, signals, signals[relevant], learning=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=2500, help="episodes with all five channels per run")
    parser.add_argument("--warmup", type=int, default=6000, help="single-channel motor training before gate learning")
    args = parser.parse_args()
    if args.episodes < 1 or args.warmup < 0:
        parser.error("episodes must be positive and warmup must be non-negative")

    print("| Useful channel | Goal reached | Useful channel selected | Uniform gate | Cue flipped | Memory loop disconnected |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: |")
    transfers = []
    for relevant, seed in enumerate(SEEDS):
        brain = make_brain(random.Random(seed))
        world_rng = random.Random(seed + 100)
        if args.warmup:
            warm_up(brain, world_rng, args.warmup)
        train_gate(brain, world_rng, relevant, args.episodes)

        successful, selected = probe(brain, relevant, seed)
        flipped, _ = probe(brain, relevant, seed, flip_cue=True)
        uniform = deepcopy(brain)
        uniform.memory.values = dict.fromkeys(CHANNELS, 0.0)
        uniform_success, _ = probe(uniform, relevant, seed)
        interrupted = deepcopy(brain)
        for ring in RINGS:
            del interrupted.lattice.nodes[ring[-1]].links[ring[0]]
        interrupted_success, _ = probe(interrupted, relevant, seed)

        results = (successful, selected, uniform_success, flipped, interrupted_success)
        counts = " | ".join(f"{value}/{len(PATTERNS)}" for value in results)
        print(f"| {relevant + 1} | {counts} |", flush=True)

        replacement = (relevant + 1) % len(CHANNELS)
        before, _ = probe(brain, replacement, seed)
        train_gate(brain, world_rng, replacement, args.episodes)
        after, selected_after = probe(brain, replacement, seed)
        transfers.append((relevant + 1, replacement + 1, before, after, selected_after))

    print("\n| Previous channel | New useful channel | Goal reached before adaptation | After adaptation | New channel selected |")
    print("| ---: | ---: | ---: | ---: | ---: |")
    for previous, replacement, before, after, selected in transfers:
        total = len(PATTERNS)
        print(f"| {previous} | {replacement} | {before}/{total} | {after}/{total} | {selected}/{total} |")


if __name__ == "__main__":
    main()
