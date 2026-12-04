"""Learn when a late cue should overwrite a remembered goal."""

import argparse
import random
from copy import deepcopy
from itertools import product

from brain import MotorController
from brain.memory_gate import SynapticWriteGate

from .selective_memory import CHANNELS, RINGS, make_brain, warm_up
from .sensorimotor_detour import SEEDS, Detour


START_CUE = CHANNELS[0]
LATE_CUES = CHANNELS[1:3]


def episode(
    brain: MotorController, initial: int, channel: int, late: int, goal: int, *, learning: bool,
) -> bool:
    world = Detour(goal)
    brain.reset()
    while True:
        sensory = {world.exit_sensor()}
        if world.steps == 0:
            sensory.add(START_CUE[initial])
        elif world.steps == 1:
            sensory.add(LATE_CUES[channel][late])
        move = brain.act(sensory, learning=learning)
        reward = world.step(move)
        brain.feedback(reward)
        if reward:
            return reward > 0


def probe(brain: MotorController, useful: int) -> tuple[int, int, int]:
    update = distractor = same = 0
    for _ in range(8):
        for initial, channel, late in product(range(2), repeat=3):
            goal = late if channel == useful else initial
            success = episode(brain, initial, channel, late, goal, learning=False)
            if initial == late:
                same += success
            elif channel == useful:
                update += success
            else:
                distractor += success
    return update, distractor, same


def add_scores(left: tuple[int, ...], right: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(a + b for a, b in zip(left, right, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=6000, help="episodes for the existing motor policy")
    parser.add_argument("--episodes", type=int, default=800, help="episodes with late cues per run")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS, help="independent motor and gate runs")
    args = parser.parse_args()
    if min(args.warmup, args.episodes) < 1:
        parser.error("warmup and episodes must be positive")

    results = {stage: (0, 0, 0) for stage in ("Untrained gate", "Trained gate", "Reset inhibition cut")}
    for index, seed in enumerate(args.seeds):
        useful = index % len(LATE_CUES)
        world_rng = random.Random(seed + 100)
        brain = make_brain(random.Random(seed))
        warm_up(brain, world_rng, args.warmup)
        gate = SynapticWriteGate((START_CUE, *LATE_CUES), RINGS)
        gate.connect(brain.lattice)
        brain.memory = gate
        results["Untrained gate"] = add_scores(results["Untrained gate"], probe(brain, useful))

        for _ in range(args.episodes):
            initial, channel, late = (world_rng.randrange(2) for _ in range(3))
            goal = late if channel == useful else initial
            episode(brain, initial, channel, late, goal, learning=True)

        results["Trained gate"] = add_scores(results["Trained gate"], probe(brain, useful))
        cut = deepcopy(brain)
        for _, inhibit in gate.ingress:
            cut.lattice.nodes[inhibit].links.clear()
        results["Reset inhibition cut"] = add_scores(results["Reset inhibition cut"], probe(cut, useful))

    print("| Frozen gate | Goal changed | Contradictory distractor | Late cue agrees |")
    print("| --- | ---: | ---: | ---: |")
    count = 16 * len(args.seeds)
    for name, (update, distractor, same) in results.items():
        print(f"| {name} | {update}/{count} | {distractor}/{count} | {same}/{(2 * count)} |")


if __name__ == "__main__":
    main()
