"""Learn motor actions from delayed rewards in a small corridor."""

import argparse
import random
from dataclasses import dataclass

from brain import SpikingLattice, SpikingNode
from brain.motor import MotorController


SENSORY = tuple((0, column) for column in range(4))
ASSOCIATION = tuple((1, column) for column in range(4))
MOTOR = ((2, 0), (2, 1))
SEEDS = (11, 22, 33, 44, 55)
PROBES = 100


@dataclass
class Corridor:
    goal: int
    reversed_signal: bool = False
    position: int = 2
    steps: int = 0

    def observe(self) -> int:
        direction = (self.goal > self.position) ^ self.reversed_signal
        nearby = abs(self.goal - self.position) == 1
        return 2 * direction + nearby

    def step(self, action: int | None) -> int:
        if action is not None:
            self.position = min(4, max(0, self.position + 2 * action - 1))
        self.steps += 1
        if self.position == self.goal:
            return 1
        return -1 if self.steps == 4 else 0


def make_brain() -> SpikingLattice:
    nodes = {motor: SpikingNode((), threshold=0.5, fixed_infrastructure=True) for motor in MOTOR}
    for sensor, relay in zip(SENSORY, ASSOCIATION):
        nodes[sensor] = SpikingNode((relay,), fixed_infrastructure=True)
        nodes[sensor].forge_link(relay, 1.0, plastic=False)
        nodes[relay] = SpikingNode(MOTOR, fixed_infrastructure=True)
        for motor in MOTOR:
            nodes[relay].forge_link(motor, 0.55)
    return SpikingLattice(nodes=nodes)


def episode(brain: MotorController, world: Corridor, *, training: bool) -> bool:
    brain.reset()
    while True:
        action = brain.act({SENSORY[world.observe()]}, learning=training)
        reward = world.step(action)
        brain.feedback(reward)
        if reward:
            return reward > 0


def train(lattice: SpikingLattice, episodes: int, rng: random.Random, *, reversed_signal: bool = False):
    brain = MotorController(lattice, MOTOR, rng)
    goals = [0, 4] * (episodes // 2) + [rng.choice((0, 4))] * (episodes % 2)
    rng.shuffle(goals)
    for goal in goals:
        episode(brain, Corridor(goal, reversed_signal), training=True)


def evaluate(lattice: SpikingLattice, rng: random.Random, *, reversed_signal: bool = False) -> int:
    brain = MotorController(lattice, MOTOR, rng)
    return sum(episode(brain, Corridor(goal, reversed_signal), training=False)
               for _ in range(PROBES // 2) for goal in (0, 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=240, help="training episodes before and after reversal")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("episodes must be positive")

    totals = [0] * 4
    for seed in SEEDS:
        lattice = make_brain()
        training_rng = random.Random(seed)
        totals[0] += evaluate(lattice, random.Random(seed))
        train(lattice, args.episodes, training_rng)
        totals[1] += evaluate(lattice, random.Random(seed))
        totals[2] += evaluate(lattice, random.Random(seed), reversed_signal=True)
        train(lattice, args.episodes, training_rng, reversed_signal=True)
        totals[3] += evaluate(lattice, random.Random(seed), reversed_signal=True)

    print("| Frozen probe | Reached goal |")
    print("| --- | ---: |")
    for stage, successes in zip(("Before learning", "After learning", "After reversing the beacon",
                                 "After learning the reversed beacon"), totals):
        total = PROBES * len(SEEDS)
        print(f"| {stage} | {successes}/{total} ({successes / total:.1%}) |")


if __name__ == "__main__":
    main()
