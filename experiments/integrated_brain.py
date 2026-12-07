"""Learn new visual signs on a detour while retaining old signs and motor skills."""

import argparse
import random
from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
from itertools import combinations

from brain import MotorController
from brain.associations import SpikingAssociations
from brain.lattice import Position
from brain.memory_gate import SynapticWriteGate

from .memory_overwrite import LATE_CUES, START_CUE
from .selective_memory import RINGS, make_brain
from .sensorimotor_detour import MOTOR, Detour


OLD = (0, 3)
NEW = (1, 2)
FEATURES = ((0, 1, 2), (0, 3, 4), (5, 6, 7), (5, 8, 9))
PIXELS = tuple((8, col) for col in range(12))
WORDS = tuple((9, col) for col in range(len(FEATURES)))
MASKS = tuple(tuple({PIXELS[first], PIXELS[second]} for first, second in combinations(features, 2))
              for features in FEATURES)
SEEDS = (11, 22, 33)


def cue(word: int) -> Position:
    channel, value = divmod(word, 2)
    return LATE_CUES[channel][value]


def episode(
    brain: MotorController, signs: SpikingAssociations, initial: int, word: int, useful: int,
    rng: random.Random, *, learning: bool, motor_practice: bool = False, raw_cue: bool = False,
    teach: bool = False,
) -> tuple[bool, bool]:
    gate = brain.memory
    channel, value = divmod(word, 2)
    goal = value if channel == useful and not motor_practice else initial
    world = Detour(goal)
    if not brain.continuous:
        brain.reset()
    recognized = False
    while True:
        sensory = {world.exit_sensor()}
        if world.steps == 0:
            sensory.add(START_CUE[initial])
        if world.steps == 1 and not motor_practice:
            if raw_cue:
                sensory.add(cue(word))
            else:
                picture = rng.choice(MASKS[word])
                if not learning:
                    picture = picture | {rng.choice(PIXELS[-2:])}
                if teach:
                    signs.teach(brain.lattice, picture, word, preserve=gate.cells, continuous=brain.continuous)
                spikes = signs.read(brain.lattice, picture, preserve=gate.cells, continuous=brain.continuous)
                recognized = spikes & set(WORDS) == {WORDS[word]}
                sensory.update(spikes & signs.outputs)
        if brain.continuous and world.steps:
            for _ in range(world.steps % 3):
                brain.lattice.tick()
        action = brain.act(sensory, learning=learning)
        reward = world.step(action)
        brain.feedback(reward)
        if reward:
            if brain.continuous:
                for _ in range(6):
                    brain.lattice.tick()
            return reward > 0, recognized


def recall(brain: MotorController, signs: SpikingAssociations, words: tuple[int, ...]) -> int:
    return sum(signs.read(brain.lattice, mask | {distortion}, preserve=frozenset()) == {WORDS[word], cue(word)}
               for word in words for mask in MASKS[word] for distortion in PIXELS[-2:])


def navigation(brain: MotorController, signs: SpikingAssociations, useful: int, seed: int) -> int:
    rng = random.Random(seed)
    training_rng = brain.rng
    brain.rng = random.Random(seed)
    try:
        return sum(episode(brain, signs, initial, word, useful, rng, learning=False, raw_cue=True)[0]
                   for _ in range(4) for initial in range(2) for word in range(len(WORDS)))
    finally:
        brain.rng = training_rng


def motor_weights(brain: MotorController) -> dict[tuple[Position, Position], float]:
    return {(source, target): synapse.weight for source, node in brain.lattice.nodes.items()
            for target, synapse in node.links.items() if target in MOTOR and synapse.plastic}


def run(seed: int, protect_used: bool, episodes: int, warmup: int, *, continuous: bool = False,
        lattice_setup=None, observe_trained=None):
    rng = random.Random(seed + 100)
    brain = make_brain(random.Random(seed), continuous=continuous)
    signs = SpikingAssociations(PIXELS, WORDS, tuple(map(cue, range(len(WORDS)))), protect_used=protect_used)
    brain.lattice.nodes.update(signs.nodes)
    gate = SynapticWriteGate((START_CUE, *LATE_CUES), RINGS, lattice=brain.lattice, continuous=continuous)
    gate.connect(brain.lattice)
    brain.memory = gate
    if lattice_setup is not None:
        brain.lattice = gate.circuit = lattice_setup(brain.lattice)
    training = brain.lattice.training_phase if lattice_setup is not None else nullcontext

    def boundary():
        if lattice_setup is not None:
            brain.lattice.trial_boundary()

    brain.reset()
    useful = seed % 2

    with training():
        for _ in range(warmup):
            episode(brain, signs, rng.randrange(2), 0, useful, rng, learning=True, motor_practice=True)
            boundary()
        brain.rate, brain.exploration = 0.0, 0.0
        for _ in range(800):
            word = rng.randrange(len(WORDS))
            # A contradictory late cue makes the outcome informative about the gate's choice.
            episode(brain, signs, 1 - word % 2, word, useful, rng, learning=True, raw_cue=True)
            boundary()
        for _ in range(12):
            for word in OLD:
                for picture in MASKS[word]:
                    signs.teach(brain.lattice, picture, word, preserve=frozenset(), continuous=continuous)
                    boundary()

    readings: dict[str, tuple[int, int, int]] = {}

    def measure(phase: str):
        probe = deepcopy(brain) if continuous else brain
        readings[phase] = (recall(probe, signs, OLD), recall(probe, signs, NEW), navigation(probe, signs, useful, seed))

    measure("Before new signs")
    previous_motor_weights = motor_weights(brain)
    brain.rate, brain.exploration = 0.008, 0.08
    gate.exploration = 0.1
    for start, end, label in ((0, episodes // 2, "Halfway"), (episodes // 2, episodes, "After new signs")):
        with training():
            for index in range(start, end):
                word = NEW[index % len(NEW)]
                initial = 1 - (word % 2)
                episode(brain, signs, initial, word, useful, rng, learning=True, teach=True)
                boundary()
        if end or label == "After new signs":
            measure(label)
    if observe_trained is not None:
        observe_trained(deepcopy(brain), signs, useful)

    probes = Counter()
    for initial in range(2):
        for word in range(len(WORDS)):
            changed_goal = word // 2 == useful and word % 2 != initial
            for _ in range(6):
                if changed_goal:
                    disconnected = deepcopy(brain)
                    del disconnected.lattice.nodes[WORDS[word]].links[cue(word)]
                    paired_rng = random.Random()
                    paired_rng.setstate(rng.getstate())
                success, recognized = episode(brain, signs, initial, word, useful, rng, learning=False)
                if changed_goal:
                    probes["picture changed goal"] += success and recognized
                    without_signal, still_recognized = episode(
                        disconnected, signs, initial, word, useful, paired_rng, learning=False,
                    )
                    probes["changed goal without word signal"] += without_signal
                    probes["word still fired with link cut"] += still_recognized
                elif word // 2 != useful and word % 2 != initial:
                    probes["distracting sign ignored"] += success and recognized
    assert gate.circuit is brain.lattice
    probes["motor links changed during mixed training"] = sum(
        weight != previous_motor_weights[edge] for edge, weight in motor_weights(brain).items()
    )
    return readings, probes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=120, help="episodes teaching new signs while moving")
    parser.add_argument("--warmup", type=int, default=8000, help="initial motor practice episodes")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--continuous", action="store_true", help="run the lattice continuously across trials")
    args = parser.parse_args()
    if args.episodes < 2 or args.warmup < 1:
        parser.error("episodes must be at least two and warmup must be positive")

    for protect_used in (False, True):
        totals: dict[str, Counter] = {}
        probes = Counter()
        for seed in args.seeds:
            readings, counts = run(seed, protect_used, args.episodes, args.warmup, continuous=args.continuous)
            for phase, values in readings.items():
                totals.setdefault(phase, Counter()).update(dict(enumerate(values)))
            probes.update(counts)
        print(f"\n{'Use-dependent retention' if protect_used else 'Standard decay'}")
        print("| Frozen probe | Old signs | New signs | Navigation with direct cues |")
        print("| --- | ---: | ---: | ---: |")
        sign_total = 12 * len(args.seeds)
        navigation_total = 32 * len(args.seeds)
        for phase, counts in totals.items():
            print(f"| {phase} | {counts[0]}/{sign_total} | {counts[1]}/{sign_total} | {counts[2]}/{navigation_total} |")
        print(f"Changed goal reached using the picture: {probes['picture changed goal']}/{sign_total}")
        print(f"Changed goal reached with word signal disconnected: {probes['changed goal without word signal']}/{sign_total}")
        print(f"Correct word still fired with its cue link cut: {probes['word still fired with link cut']}/{sign_total}")
        print(f"Distracting sign recognized and ignored: {probes['distracting sign ignored']}/{sign_total}")
        print(f"Motor links changed during mixed training: {probes['motor links changed during mixed training']}")


if __name__ == "__main__":
    main()
