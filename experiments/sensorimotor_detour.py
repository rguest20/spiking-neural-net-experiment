"""Learn to take a detour and remember a brief cue using terminal rewards."""

import argparse
import random
from dataclasses import dataclass

from brain import SpikingLattice, SpikingNode
from brain.lattice import Position
from brain.motor import MotorController


MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))
START = (1, 2)
GOALS = ((2, 0), (2, 4))
OPEN = {(0, col) for col in range(5)} | {START, (1, 0), (1, 4), *GOALS}
MOTOR = tuple((3, direction) for direction in range(len(MOVES)))
CUES = ((0, 0), (0, 1))
SEEDS = (11, 22, 33, 44, 55)


class CueLatchMotorController(MotorController):
    """Experimental non-neural retention of the latest cue."""

    def __init__(
        self, lattice: SpikingLattice, motors: tuple[Position, ...], rng: random.Random, *,
        exploration: float = 0.25, discount: float = 0.8, rate: float = 0.12,
        memory_cues: frozenset[Position] = frozenset(),
    ):
        super().__init__(lattice, motors, rng, exploration=exploration, discount=discount, rate=rate)
        self.memory_cues = memory_cues
        self.context: set[Position] = set()

    def reset(self):
        self.context.clear()
        super().reset()

    def act(self, sensory: set[Position], *, learning: bool) -> int | None:
        cue = sensory & self.memory_cues
        if cue:
            self.context = cue
        return super().act(sensory | self.context, learning=learning)


def move(position: Position, action: int) -> Position:
    row, col = position
    dr, dc = MOVES[action]
    return row + dr, col + dc


@dataclass
class Detour:
    goal: int
    position: Position = START
    steps: int = 0

    def exit_sensor(self) -> Position:
        exits = sum(1 << action for action in range(len(MOVES)) if move(self.position, action) in OPEN)
        return (1, exits)

    def observe(self) -> set[Position]:
        sensory = {self.exit_sensor()}
        if self.steps == 0:
            sensory.add(CUES[self.goal])
        return sensory

    def step(self, action: int | None) -> float:
        if action is not None and (next_position := move(self.position, action)) in OPEN:
            self.position = next_position
        self.steps += 1
        if self.position == GOALS[self.goal]:
            return 1
        return -0.03 if self.steps == 5 else 0


def make_brain(rng: random.Random, *, memory: bool, discount: float = 0.9) -> CueLatchMotorController:
    nodes = {motor: SpikingNode((), threshold=0.04, fixed_infrastructure=True) for motor in MOTOR}
    for cue in CUES:
        nodes[cue] = SpikingNode((), fixed_infrastructure=True)
    for exits in range(16):
        sensor = (1, exits)
        relays = ((2, 2 * exits), (2, 2 * exits + 1)) if memory else ((2, exits),)
        nodes[sensor] = SpikingNode(relays, fixed_infrastructure=True)
        for relay in relays:
            nodes[relay] = SpikingNode(MOTOR, threshold=1.5 if memory else 1.0, fixed_infrastructure=True)
            nodes[sensor].forge_link(relay, 1.0, plastic=False)
            for motor in MOTOR:
                nodes[relay].forge_link(motor, 0.20)
        if memory:
            for cue, relay in zip(CUES, relays):
                node = nodes[cue]
                node.neighbours += (relay,)
                node.forge_link(relay, 0.6, plastic=False)
    return CueLatchMotorController(
        SpikingLattice(nodes=nodes), MOTOR, rng, exploration=0.4, discount=discount, rate=0.08,
        memory_cues=frozenset(CUES) if memory else frozenset(),
    )


def episode(brain: MotorController, world: Detour, *, training: bool) -> bool:
    brain.reset()
    while True:
        action = brain.act(world.observe(), learning=training)
        reward = world.step(action)
        brain.feedback(reward)
        if reward:
            return reward > 0


def evaluate(brain: CueLatchMotorController, seed: int) -> int:
    probe = CueLatchMotorController(brain.lattice, MOTOR, random.Random(seed), memory_cues=brain.memory_cues)
    return sum(episode(probe, Detour(goal), training=False) for _ in range(50) for goal in range(2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=6000, help="training episodes per seed")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("episodes must be positive")

    print("| Circuit | Before training | After training |")
    print("| --- | ---: | ---: |")
    for condition, memory, discount in (
        ("Current observation only", False, 0.9),
        ("Retains initial cue, final-action credit", True, 0.0),
        ("Retains initial cue, delayed credit", True, 0.9),
    ):
        before = after = 0
        for seed in SEEDS:
            brain = make_brain(random.Random(seed), memory=memory, discount=discount)
            world_rng = random.Random(seed + 100)
            before += evaluate(brain, seed)
            for _ in range(args.episodes):
                episode(brain, Detour(world_rng.randrange(2)), training=True)
            after += evaluate(brain, seed)
        print(f"| {condition} | {before}/500 | {after}/500 |")


if __name__ == "__main__":
    main()
