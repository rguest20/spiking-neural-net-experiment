"""Compare reward-modulated sensory synapses with fixed and shuffled controls."""

import argparse
import random

from brain import MotorController
from brain.lattice import Position
from brain.reward_plasticity import Edge, RewardTraceLattice
from .context_adaptation import make_context_circuit
from .relational_games import (
    SYMBOLS, delayed_action, delayed_first_sensitivity, delayed_pools, delayed_score,
)
from .reward_recurrence import BATCH_SIZE, Mode, apply_batch, post_second_sensitivity


def make_learning_circuit(
    seed: int, hidden: int, *, adaptation: bool,
) -> tuple[MotorController, dict[str, Position], RewardTraceLattice, tuple[Edge, ...]]:
    controller, inputs = make_context_circuit(seed, hidden, adaptation=adaptation)
    edges = tuple((source, (1, index)) for source in inputs.values() for index in range(hidden))
    for source, target in edges:
        controller.lattice.nodes[source].links[target].plastic = True
    lattice = RewardTraceLattice(controller.lattice.nodes, edges, max_magnitude=1.25)
    controller.lattice = lattice
    return controller, inputs, lattice, edges


def restored_score(
    controller: MotorController, inputs: dict[str, Position], initial: dict[Edge, float],
    pairs: list[tuple[str, str]], delay: int, seed: int,
) -> int:
    links = {(source, target): controller.lattice.nodes[source].links[target] for source, target in initial}
    learned = {edge: link.weight for edge, link in links.items()}
    try:
        for edge, weight in initial.items():
            links[edge].weight = weight
        return delayed_score(controller, inputs, pairs, delay, seed)
    finally:
        for edge, weight in learned.items():
            links[edge].weight = weight


def abstentions(
    controller: MotorController, inputs: dict[str, Position],
    pairs: list[tuple[str, str]], delay: int, seed: int,
) -> int:
    saved_rng = controller.rng
    controller.rng = random.Random(seed)
    try:
        return sum(delayed_action(controller, inputs, pair, delay, learning=False) is None for pair in pairs)
    finally:
        controller.rng = saved_rng


def run(seed: int, episodes: int, hidden: int, delay: int) -> list[str]:
    practice, held_out = delayed_pools(seed)
    same = [pair for pair in practice if pair[0] == pair[1]]
    different = [pair for pair in practice if pair[0] != pair[1]]
    random_rng = random.Random(seed + 4000)
    random_hits = sum((random_rng.randrange(2) == 0) == (a == b) for a, b in held_out)
    lines = [f"  Random actions: {random_hits}/{len(held_out)}."]
    modes: tuple[Mode, ...] = ("fixed", "reward", "shuffled")
    for adaptation in (False, True):
        for mode in modes:
            controller, inputs, lattice, edges = make_learning_circuit(
                seed + 1000, hidden, adaptation=adaptation,
            )
            initial_weights = {(source, target): lattice.nodes[source].links[target].weight for source, target in edges}
            probe_seed = seed + 3000
            initial = delayed_score(controller, inputs, held_out, delay, probe_seed)
            initial_post = post_second_sensitivity(controller, inputs, delay)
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
            silent = abstentions(controller, inputs, held_out, delay, probe_seed)
            swapped = delayed_score(controller, inputs, held_out, delay, probe_seed, swap=True)
            restored = restored_score(controller, inputs, initial_weights, held_out, delay, probe_seed)
            same_hits = delayed_score(controller, inputs, same, delay, probe_seed)
            different_hits = delayed_score(controller, inputs, different, delay, probe_seed)
            first_sensitive = delayed_first_sensitivity(controller, inputs, delay, probe_seed)
            post_sensitive = post_second_sensitivity(controller, inputs, delay)
            changes = [abs(lattice.nodes[source].links[target].weight - initial_weights[source, target])
                       for source, target in edges]
            changed = sum(change > 1e-12 for change in changes)
            bounded = sum(lattice.nodes[source].links[target].weight in (0.0, lattice.max_magnitude)
                          for source, target in edges)
            context = "adaptive" if adaptation else "fixed"
            lines.append(
                f"  threshold={context} sensory={mode}: untrained {initial}/{len(held_out)}, "
                f"held-out {held}/{len(held_out)}, abstentions {silent}/{len(held_out)}, "
                f"reversed {swapped}/{len(held_out)}, "
                f"initial sensory restored {restored}/{len(held_out)}."
            )
            lines.append(
                f"    Practice same {same_hits}/{len(same)}, different {different_hits}/{len(different)}; "
                f"first-input action sensitivity {first_sensitive}/{len(SYMBOLS)}; "
                f"post-second hidden sensitivity {initial_post} → {post_sensitive}/{len(SYMBOLS)}."
            )
            lines.append(
                f"    Sensory links changed {changed}/{len(edges)}, "
                f"mean |change| {sum(changes) / len(changes):.4f}, at bounds {bounded}/{len(edges)}."
            )
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=(367, 373, 379, 383, 389, 397))
    parser.add_argument("--episodes", type=int, default=2048)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--delay", type=int, default=2)
    args = parser.parse_args()
    if args.episodes < 0 or args.hidden < 2 or args.delay < 0:
        parser.error("episodes and delay must be nonnegative and hidden must be at least two")
    for seed in args.seeds:
        print(f"\nDelayed matching · seed {seed}", flush=True)
        print("\n".join(run(seed, args.episodes, args.hidden, args.delay)), flush=True)


if __name__ == "__main__":
    main()
