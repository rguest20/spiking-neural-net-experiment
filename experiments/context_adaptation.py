"""Test whether activity-dependent neuronal thresholds help delayed matching."""

import argparse
import random
from dataclasses import replace

from brain import MotorController
from brain.lattice import Position
from .recurrent_memory import activity_probe, make_circuit
from .relational_games import (
    SYMBOLS, delayed_action, delayed_first_sensitivity, delayed_pools, delayed_score,
)
from .reward_recurrence import post_second_sensitivity


ADAPTATION_RATE = 0.5
ADAPTATION_DECAY = 0.8


def make_context_circuit(
    seed: int, hidden: int, *, adaptation: bool,
) -> tuple[MotorController, dict[str, Position]]:
    controller, inputs, _ = make_circuit(seed, hidden, recurrent=True)
    if adaptation:
        for index in range(hidden):
            position = (1, index)
            node = controller.lattice.nodes[position]
            controller.lattice.nodes[position] = replace(
                node, adaptation_rate=ADAPTATION_RATE, adaptation_decay=ADAPTATION_DECAY,
            )
    return controller, inputs


def context_probe(
    controller: MotorController, inputs: dict[str, Position], hidden: int, delay: int,
) -> tuple[int, int]:
    active = 0
    patterns = set()
    for symbol in SYMBOLS:
        controller.reset()
        controller.lattice.tick({inputs[symbol]})
        for _ in range(delay):
            controller.lattice.tick()
        pattern = tuple(round(controller.lattice.nodes[1, index].adaptation, 6) for index in range(hidden))
        active += any(pattern)
        patterns.add(pattern)
    return active, len(patterns)


def ablated_score(
    controller: MotorController, inputs: dict[str, Position], hidden: int,
    pairs: list[tuple[str, str]], delay: int, seed: int,
) -> int:
    nodes = [controller.lattice.nodes[1, index] for index in range(hidden)]
    rates = [node.adaptation_rate for node in nodes]
    try:
        for node in nodes:
            node.adaptation_rate = 0.0
        return delayed_score(controller, inputs, pairs, delay, seed)
    finally:
        for node, rate in zip(nodes, rates, strict=True):
            node.adaptation_rate = rate


def run(seed: int, episodes: int, hidden: int, delay: int) -> list[str]:
    practice, held_out = delayed_pools(seed)
    same = [pair for pair in practice if pair[0] == pair[1]]
    different = [pair for pair in practice if pair[0] != pair[1]]
    probe_seed = seed + 3000
    random_rng = random.Random(seed + 4000)
    random_hits = sum((random_rng.randrange(2) == 0) == (a == b) for a, b in held_out)
    lines = [f"  Random actions: {random_hits}/{len(held_out)}."]
    for enabled in (False, True):
        controller, inputs = make_context_circuit(seed + 1000, hidden, adaptation=enabled)
        initial = delayed_score(controller, inputs, held_out, delay, probe_seed)
        initial_post = post_second_sensitivity(controller, inputs, delay)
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
        first_sensitive = delayed_first_sensitivity(controller, inputs, delay, probe_seed)
        post_sensitive = post_second_sensitivity(controller, inputs, delay)
        spikes, spike_patterns = activity_probe(controller, inputs, delay)
        active, patterns = context_probe(controller, inputs, hidden, delay)
        same_hits = delayed_score(controller, inputs, same, delay, probe_seed)
        different_hits = delayed_score(controller, inputs, different, delay, probe_seed)
        name = "adaptive threshold" if enabled else "fixed threshold"
        lines.append(
            f"  {name}: untrained {initial}/{len(held_out)}, held-out {held}/{len(held_out)}, "
            f"swapped {swapped}/{len(held_out)}, first-input action sensitivity {first_sensitive}/{len(SYMBOLS)}."
        )
        lines.append(
            f"    Practice same {same_hits}/{len(same)}, different {different_hits}/{len(different)}; "
            f"post-second hidden sensitivity {initial_post} → {post_sensitive}/{len(SYMBOLS)}."
        )
        lines.append(
            f"    Pre-second spikes {spikes}/{len(SYMBOLS)} inputs, {spike_patterns} patterns; "
            f"adaptation {active}/{len(SYMBOLS)} inputs, {patterns} patterns."
        )
        if enabled:
            ablated = ablated_score(controller, inputs, hidden, held_out, delay, probe_seed)
            lines.append(f"    Context disabled after training: {ablated}/{len(held_out)} held-out.")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=(331, 337, 347, 349, 353, 359))
    parser.add_argument("--episodes", type=int, default=2048)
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
