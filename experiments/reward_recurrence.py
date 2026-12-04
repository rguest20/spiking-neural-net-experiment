"""Compare reward-modulated recurrent synapses with fixed and shuffled controls."""

import argparse
import random
from typing import Literal

from brain import MotorController
from brain.lattice import Position
from brain.reward_plasticity import Edge, RewardTraceLattice
from .recurrent_memory import ablated_score, activity_probe, make_circuit
from .relational_games import (
    SYMBOLS, delayed_action, delayed_first_sensitivity, delayed_pools, delayed_score,
)


Mode = Literal["fixed", "reward", "shuffled"]
BATCH_SIZE = 16


def apply_batch(
    lattice: RewardTraceLattice, batch: list[tuple[dict[Edge, float], float]], mode: Mode, rng: random.Random,
):
    if mode == "fixed":
        return
    rewards = [reward for _, reward in batch]
    if mode == "shuffled":
        rng.shuffle(rewards)
    elif mode != "reward":
        raise ValueError(f"unknown reward learning mode {mode!r}")
    for (trace, _), reward in zip(batch, rewards, strict=True):
        lattice.apply_reward(trace, reward)


def post_second_sensitivity(
    controller: MotorController, inputs: dict[str, Position], delay: int,
) -> int:
    sensitive = 0
    for second in SYMBOLS:
        patterns = set()
        for first in SYMBOLS:
            controller.reset()
            controller.lattice.tick({inputs[first]})
            for _ in range(delay):
                controller.lattice.tick()
            controller.lattice.tick({inputs[second]})
            spikes = controller.lattice.tick()
            patterns.add(frozenset(position for position in spikes if position[0] == 1))
        sensitive += len(patterns) > 1
    return sensitive


def run(seed: int, episodes: int, hidden: int, delay: int) -> list[str]:
    practice, held_out = delayed_pools(seed)
    same = [pair for pair in practice if pair[0] == pair[1]]
    different = [pair for pair in practice if pair[0] != pair[1]]
    probe_seed = seed + 3000
    random_rng = random.Random(seed + 4000)
    random_hits = sum((random_rng.randrange(2) == 0) == (a == b) for a, b in held_out)
    lines = [f"  Random actions: {random_hits}/{len(held_out)}."]
    for mode in ("fixed", "reward", "shuffled"):
        controller, inputs, edges = make_circuit(seed + 1000, hidden, recurrent=True)
        for source, target in edges:
            controller.lattice.nodes[source].links[target].plastic = True
        lattice = RewardTraceLattice(controller.lattice.nodes, edges)
        controller.lattice = lattice
        initial_weights = {(source, target): lattice.nodes[source].links[target].weight for source, target in edges}
        initial = delayed_score(controller, inputs, held_out, delay, probe_seed)
        initial_sensitivity = post_second_sensitivity(controller, inputs, delay)
        schedule = random.Random(seed + 2000)
        shuffle_rng = random.Random(seed + 5000)
        batch: list[tuple[dict[Edge, float], float]] = []
        for _ in range(episodes):
            pair = schedule.choice(same if schedule.randrange(2) else different)
            if schedule.randrange(2):
                pair = pair[::-1]
            action = delayed_action(controller, inputs, pair, delay, learning=True)
            correct = action is not None and (action == 0) == (pair[0] == pair[1])
            reward = 1.0 if correct else -1.0
            controller.feedback(reward)
            batch.append((lattice.snapshot_reward_trace(), reward))
            if len(batch) == BATCH_SIZE:
                apply_batch(lattice, batch, mode, shuffle_rng)
                batch.clear()
        apply_batch(lattice, batch, mode, shuffle_rng)

        held = delayed_score(controller, inputs, held_out, delay, probe_seed)
        swapped = delayed_score(controller, inputs, held_out, delay, probe_seed, swap=True)
        first_sensitive = delayed_first_sensitivity(controller, inputs, delay, probe_seed)
        post_sensitive = post_second_sensitivity(controller, inputs, delay)
        active, patterns = activity_probe(controller, inputs, delay)
        same_hits = delayed_score(controller, inputs, same, delay, probe_seed)
        different_hits = delayed_score(controller, inputs, different, delay, probe_seed)
        ablated = ablated_score(controller, inputs, edges, held_out, delay, probe_seed)
        changes = [abs(lattice.nodes[source].links[target].weight - initial_weights[source, target])
                   for source, target in edges]
        changed = sum(change > 1e-12 for change in changes)
        saturated = sum(abs(lattice.nodes[source].links[target].weight) >= 1.0
                        or lattice.nodes[source].links[target].weight == 0.0 for source, target in edges)
        lines.append(
            f"  {mode}: untrained {initial}/{len(held_out)}, held-out {held}/{len(held_out)}, "
            f"swapped {swapped}/{len(held_out)}, ablated {ablated}/{len(held_out)}."
        )
        lines.append(
            f"    Practice same {same_hits}/{len(same)}, different {different_hits}/{len(different)}; "
            f"first-input action sensitivity {first_sensitive}/{len(SYMBOLS)}."
        )
        lines.append(
            f"    Pre-second spikes {active}/{len(SYMBOLS)} inputs, {patterns} patterns; "
            f"post-second hidden sensitivity {initial_sensitivity} → {post_sensitive}/{len(SYMBOLS)}."
        )
        lines.append(
            f"    Recurrent links changed {changed}/{len(edges)}, "
            f"mean |change| {sum(changes) / len(changes):.4f}, at bounds {saturated}/{len(edges)}."
        )
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=(211, 223, 227, 229, 233, 239))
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
