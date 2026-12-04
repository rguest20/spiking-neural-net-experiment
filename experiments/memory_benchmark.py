"""Compare cued recall on lattices with different face sizes."""

import argparse
import random
from dataclasses import dataclass, field

from brain.routing import SHAPE, Lattice
from brain.types import Coordinate, RouteWeights


@dataclass
class RecallStats:
    bit_matches: int = 0
    cue_matches: int = 0
    overwrites: int = 0
    visited: set[Coordinate] = field(default_factory=set)


def recall_round(
    lattice: Lattice, weights: list[RouteWeights], rng: random.Random,
    stats: RecallStats, *, training: bool,
):
    cues = list(range(len(weights)))
    bits = [rng.randrange(2) for _ in cues]
    route_seeds = [rng.getrandbits(64) for _ in cues] if training else cues.copy()
    writes: dict[int, list[Coordinate]] = {}
    owners: dict[Coordinate, int] = {}

    def route(cue: int) -> list[Coordinate]:
        # Reuse 16 inputs at the edge of the original face for every lattice size.
        row, col = divmod(cue % 16, 4)
        edge = SHAPE[1] - 4
        entry = lattice.nodes[0, edge + row, edge + col]
        path, _ = lattice.propagate(
            entry, random.Random(route_seeds[cue]), 0.2 if training else 0.0, weights[cue]
        )
        stats.visited.update(path)
        return path

    rng.shuffle(cues)
    for cue in cues:
        path = route(cue)
        slot = path[-1]
        writes[cue] = path
        stats.overwrites += slot in owners
        owners[slot] = cue
        lattice.nodes[slot].memory = bits[cue]

    feedback = []
    rng.shuffle(cues)
    for cue in cues:
        path = route(cue)
        slot = path[-1]
        exact = owners.get(slot) == cue
        stats.bit_matches += lattice.nodes[slot].memory == bits[cue]
        stats.cue_matches += exact
        if training:
            feedback.append((cue, path, 1 if exact else -1))

    for cue, path, reward in feedback:
        write_path = writes[cue]
        lattice.reinforce_path(write_path, reward, weights[cue])
        if path != write_path:
            lattice.reinforce_path(path, reward, weights[cue])

    for slot in owners:
        lattice.nodes[slot].memory = None


def benchmark(face: int, cues: int, episodes: int, trials: int, seed: int):
    lattice = Lattice(face)
    weights: list[RouteWeights] = [{} for _ in range(cues)]
    baseline = RecallStats()
    evaluation_rng = random.Random(seed + 1)
    for _ in range(trials):
        recall_round(lattice, weights, evaluation_rng, baseline, training=False)

    training_rng = random.Random(seed)
    training = RecallStats()
    for _ in range(episodes):
        recall_round(lattice, weights, training_rng, training, training=True)

    evaluation_rng = random.Random(seed + 1)
    final = RecallStats()
    for _ in range(trials):
        recall_round(lattice, weights, evaluation_rng, final, training=False)
    return baseline, final, len(training.visited | final.visited)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faces", type=int, nargs="+", default=[16, 32, 64])
    parser.add_argument("--cues", type=int, nargs="+", default=[16, 32, 64])
    parser.add_argument("--episodes", type=int, default=150)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.faces) < SHAPE[1]:
        parser.error(f"face sizes must be at least {SHAPE[1]}")
    if min(*args.cues, args.episodes, args.trials) < 1:
        parser.error("cues, episodes, and trials must be positive")

    print("| Cues | Face | Exact recall before | Exact recall after | Bit accuracy after | Overwritten writes after | Nodes visited |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for cues in args.cues:
        attempts = cues * args.trials
        for face in args.faces:
            baseline, final, visited = benchmark(face, cues, args.episodes, args.trials, args.seed)
            print(
                f"| {cues} | {face} × {face} | {baseline.cue_matches / attempts:.1%} | "
                f"{final.cue_matches / attempts:.1%} | {final.bit_matches / attempts:.1%} | "
                f"{final.overwrites / attempts:.1%} | {visited}/{SHAPE[0] * face**2} |"
            )


if __name__ == "__main__":
    main()
