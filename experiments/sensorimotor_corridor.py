"""Learn motor actions from delayed rewards in a small corridor."""

import argparse
import random
from copy import deepcopy
from dataclasses import dataclass

from brain import RustSpikingBrain, create_brain


ACTIONS = ("left", "right")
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


def make_brain(seed: int = 0) -> RustSpikingBrain:
    """Create a fresh shared brain with no corridor-specific circuit."""
    return create_brain((ACTIONS,), seed, plasticity="aversive")


def episode(brain: RustSpikingBrain, world: Corridor, *, training: bool) -> bool:
    brain.start_episode()
    while True:
        observation = world.observe()
        action = brain.choose(frozenset({f"observation:{observation}"}), ACTIONS, learn=training)
        environment_action = None if action is None else ACTIONS.index(action)
        reward = world.step(environment_action)
        if training:
            brain.feedback(reward, terminal=bool(reward))
        if reward:
            return reward > 0


def train(brain: RustSpikingBrain, episodes: int, rng: random.Random, *, reversed_signal: bool = False):
    goals = [0, 4] * (episodes // 2) + [rng.choice((0, 4))] * (episodes % 2)
    rng.shuffle(goals)
    for goal in goals:
        episode(brain, Corridor(goal, reversed_signal), training=True)


def evaluate(brain: RustSpikingBrain, rng: random.Random, *, reversed_signal: bool = False) -> int:
    probe = deepcopy(brain)
    # Match the probe's decision noise to the caller's generator.
    probe.rng.from_random(rng)
    return sum(episode(probe, Corridor(goal, reversed_signal), training=False)
               for _ in range(PROBES // 2) for goal in (0, 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=240, help="training episodes before and after reversal")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("episodes must be positive")

    totals = [0] * 4
    for seed in SEEDS:
        brain = make_brain(seed)
        training_rng = random.Random(seed)
        totals[0] += evaluate(brain, random.Random(seed))
        train(brain, args.episodes, training_rng)
        totals[1] += evaluate(brain, random.Random(seed))
        totals[2] += evaluate(brain, random.Random(seed), reversed_signal=True)
        train(brain, args.episodes, training_rng, reversed_signal=True)
        totals[3] += evaluate(brain, random.Random(seed), reversed_signal=True)

    print("| Frozen probe | Reached goal |")
    print("| --- | ---: |")
    for stage, successes in zip(("Before learning", "After learning", "After reversing the beacon",
                                 "After learning the reversed beacon"), totals):
        total = PROBES * len(SEEDS)
        print(f"| {stage} | {successes}/{total} ({successes / total:.1%}) |")


if __name__ == "__main__":
    main()
