"""Compare fixed recurrent spiking connections with matched non-recurrent controls."""

import argparse
import random

from brain import MotorController
from brain.lattice import Position
from .relational_games import (
    SYMBOLS, delayed_action, delayed_controller, delayed_first_sensitivity, delayed_pools, delayed_score,
)


Edge = tuple[Position, Position]


def make_circuit(
    seed: int, hidden: int, *, recurrent: bool,
) -> tuple[MotorController, dict[str, Position], tuple[Edge, ...]]:
    controller, inputs = delayed_controller(seed, hidden)
    cells = tuple((1, index) for index in range(hidden))
    wiring = random.Random(seed + 5000)
    edges = []
    for source in cells:
        node = controller.lattice.nodes[source]
        for target in cells:
            if source == target or wiring.random() >= 0.15:
                continue
            weight = wiring.uniform(0.35, 0.65)
            if wiring.random() < 0.2:
                weight = -weight
            if recurrent:
                node.neighbours += (target,)
                node.forge_link(target, weight, plastic=False)
                edges.append((source, target))
    if recurrent and not edges:
        raise ValueError("no recurrent links were sampled; increase the hidden population or change the seed")
    return controller, inputs, tuple(edges)


def activity_probe(
    controller: MotorController, inputs: dict[str, Position], delay: int,
) -> tuple[int, int]:
    patterns = set()
    active = 0
    for symbol in SYMBOLS:
        controller.reset()
        spikes = controller.lattice.tick({inputs[symbol]})
        for _ in range(delay):
            spikes = controller.lattice.tick()
        pattern = frozenset(position for position in spikes if position[0] == 1)
        active += bool(pattern)
        patterns.add(pattern)
    return active, len(patterns)


def ablated_score(
    controller: MotorController, inputs: dict[str, Position], edges: tuple[Edge, ...],
    pairs: list[tuple[str, str]], delay: int, seed: int,
) -> int:
    weights = {(source, target): controller.lattice.nodes[source].links[target].weight for source, target in edges}
    try:
        for source, target in edges:
            controller.lattice.nodes[source].links[target].weight = 0.0
        return delayed_score(controller, inputs, pairs, delay, seed)
    finally:
        for (source, target), weight in weights.items():
            controller.lattice.nodes[source].links[target].weight = weight


def run(seed: int, episodes: int, hidden: int, delay: int) -> list[str]:
    practice, held_out = delayed_pools(seed)
    same = [pair for pair in practice if pair[0] == pair[1]]
    different = [pair for pair in practice if pair[0] != pair[1]]
    probe_seed = seed + 3000
    random_rng = random.Random(seed + 4000)
    random_hits = sum((random_rng.randrange(2) == 0) == (a == b) for a, b in held_out)
    lines = [f"  Random actions: {random_hits}/{len(held_out)}."]
    for enabled in (False, True):
        controller, inputs, edges = make_circuit(seed + 1000, hidden, recurrent=enabled)
        active, patterns = activity_probe(controller, inputs, delay)
        initial = delayed_score(controller, inputs, held_out, delay, probe_seed)
        schedule = random.Random(seed + 2000)
        for _ in range(episodes):
            pair = schedule.choice(same if schedule.randrange(2) else different)
            if schedule.randrange(2):
                pair = pair[::-1]
            action = delayed_action(controller, inputs, pair, delay, learning=True)
            correct = action is not None and (action == 0) == (pair[0] == pair[1])
            controller.feedback(1.0 if correct else -1.0)
        held = delayed_score(controller, inputs, held_out, delay, probe_seed)
        swapped = delayed_score(controller, inputs, held_out, delay, probe_seed, swap=True)
        sensitivity = delayed_first_sensitivity(controller, inputs, delay, probe_seed)
        same_hits = delayed_score(controller, inputs, same, delay, probe_seed)
        different_hits = delayed_score(controller, inputs, different, delay, probe_seed)
        name = "recurrent" if enabled else "no recurrence"
        lines.append(
            f"  {name}: untrained {initial}/{len(held_out)}, held-out {held}/{len(held_out)}, "
            f"swapped {swapped}/{len(held_out)}, first-input sensitivity {sensitivity}/{len(SYMBOLS)}."
        )
        lines.append(
            f"    Practice same {same_hits}/{len(same)}, different {different_hits}/{len(different)}; "
            f"pre-second hidden spikes {active}/{len(SYMBOLS)} inputs, {patterns} distinct patterns."
        )
        if enabled:
            ablated = ablated_score(controller, inputs, edges, held_out, delay, probe_seed)
            lines.append(f"    Recurrent links {len(edges)}; after removing their influence: "
                         f"{ablated}/{len(held_out)} held-out.")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=(17, 19, 23))
    parser.add_argument("--episodes", type=int, default=512)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--delay", type=int, default=2)
    args = parser.parse_args()
    if args.episodes < 0 or args.hidden < 2 or args.delay < 0:
        parser.error("episodes and delay must be nonnegative and hidden must be at least two")
    for seed in args.seeds:
        print(f"\nDelayed matching · seed {seed}", flush=True)
        try:
            lines = run(seed, args.episodes, args.hidden, args.delay)
        except ValueError as error:
            parser.error(str(error))
        print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
