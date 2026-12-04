"""Test post-outcome neural activity without supplying a solution or replay."""

import argparse
import json
import random
from typing import Literal

from brain import MotorController
from brain.lattice import Position, SpikingNode
from brain.reward_plasticity import Edge, RewardTraceLattice
from .relational_games import delayed_action, delayed_pools, delayed_score
from .reward_recurrence import BATCH_SIZE, apply_batch
from .sensory_plasticity import make_learning_circuit


Condition = Literal[
    "immediate", "wait-frozen", "wait-evolving", "wait-neutral", "wait-outcome", "wait-outcome-shuffled",
]
CONDITIONS: tuple[Condition, ...] = (
    "immediate", "wait-frozen", "wait-evolving", "wait-neutral", "wait-outcome", "wait-outcome-shuffled",
)


def make_circuit(
    seed: int, hidden: int,
) -> tuple[MotorController, dict[str, Position], RewardTraceLattice, tuple[Position, Position]]:
    controller, inputs, lattice, _ = make_learning_circuit(seed, hidden, adaptation=False)
    lattice.normalize_by_target = True
    controller.exploration_current = 64.0
    controller.explore_available = True
    cues = ((3, 0), (3, 1))
    cells = tuple((1, index) for index in range(hidden))
    wiring = random.Random(seed + 7000)
    for cue in cues:
        node = lattice.nodes[cue] = SpikingNode(cells)
        for target in cells:
            node.forge_link(target, wiring.uniform(0.25, 0.65), plastic=False)
    return controller, inputs, lattice, cues


def post_outcome(
    lattice: RewardTraceLattice, cues: tuple[Position, Position], reward: float,
    condition: Condition, ticks: int,
) -> tuple[dict[Edge, float], int, float]:
    if condition not in CONDITIONS or ticks < 1 or reward not in (-1.0, 1.0):
        raise ValueError("invalid post-outcome condition, ticks, or reward")
    before = lattice.snapshot_reward_trace()
    if condition == "immediate":
        return before, 0, sum(before.values())
    hidden_spikes = 0
    for tick in range(ticks):
        stimulus = None
        if tick == 0 and condition in ("wait-neutral", "wait-outcome", "wait-outcome-shuffled"):
            stimulus = {cues[0 if condition == "wait-neutral" or reward > 0 else 1]}
        fired = lattice.tick(stimulus)
        hidden_spikes += sum(position[0] == 1 for position in fired)
    after = lattice.snapshot_reward_trace()
    trace = before if condition == "wait-frozen" else after
    return trace, hidden_spikes, sum(after.values())


def run(
    seed: int, checkpoints: tuple[int, ...], hidden: int, delay: int, ticks: int, condition: Condition,
) -> list[dict[str, object]]:
    if (not checkpoints or tuple(sorted(set(checkpoints))) != checkpoints
            or any(value < 0 or value % BATCH_SIZE for value in checkpoints)
            or hidden < 2 or delay < 1 or ticks < 1 or condition not in CONDITIONS):
        raise ValueError("checkpoints must be sorted distinct nonnegative multiples of 16; "
                         "hidden must be at least two and delay and ticks positive")
    practice, held_out = delayed_pools(seed)
    same = [pair for pair in practice if pair[0] == pair[1]]
    different = [pair for pair in practice if pair[0] != pair[1]]
    controller, inputs, lattice, cues = make_circuit(seed + 1000, hidden)
    schedule = random.Random(seed + 2000)
    shuffle_rng = random.Random(seed + 5000)
    batch: list[tuple[dict[Edge, float], float]] = []
    counts: dict[str, int | float] = {
        "positive": 0, "negative": 0, "abstentions": 0, "post_hidden_spikes": 0,
        "post_active_trials": 0, "trace_mass_before": 0.0, "trace_mass_after": 0.0,
    }
    results: list[dict[str, object]] = []
    episode = 0
    for checkpoint in checkpoints:
        while episode < checkpoint:
            pair = schedule.choice(same if schedule.randrange(2) else different)
            if schedule.randrange(2):
                pair = pair[::-1]
            action = delayed_action(controller, inputs, pair, delay, learning=True)
            correct = action is not None and (action == 0) == (pair[0] == pair[1])
            reward = 1.0 if correct else -1.0
            counts["positive" if correct else "negative"] += 1
            counts["abstentions"] += action is None
            counts["trace_mass_before"] += sum(lattice.snapshot_reward_trace().values())
            controller.feedback(reward)
            trace, spikes, after_mass = post_outcome(lattice, cues, reward, condition, ticks)
            counts["post_hidden_spikes"] += spikes
            counts["post_active_trials"] += spikes > 0
            counts["trace_mass_after"] += after_mass
            batch.append((trace, reward))
            if len(batch) == BATCH_SIZE:
                mode = "shuffled" if condition == "wait-outcome-shuffled" else "reward"
                apply_batch(lattice, batch, mode, shuffle_rng)
                batch.clear()
            episode += 1
        probe_seed = seed + 3000
        results.append({
            "seed": seed, "condition": condition, "episodes": episode, "delay": delay, "ticks": ticks,
            "held_correct": delayed_score(controller, inputs, held_out, delay, probe_seed),
            "held_trials": len(held_out),
            "swapped_correct": delayed_score(controller, inputs, held_out, delay, probe_seed, swap=True),
            "practice_same_correct": delayed_score(controller, inputs, same, delay, probe_seed),
            "practice_same_trials": len(same),
            "practice_different_correct": delayed_score(controller, inputs, different, delay, probe_seed),
            "practice_different_trials": len(different),
            **counts,
        })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=(601, 607, 613, 617))
    parser.add_argument("--checkpoints", type=int, nargs="+", default=(0, 512, 2048))
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--delay", type=int, default=2)
    parser.add_argument("--ticks", type=int, default=4)
    parser.add_argument("--conditions", choices=CONDITIONS, nargs="+", default=CONDITIONS)
    args = parser.parse_args()
    checkpoints = tuple(args.checkpoints)
    if (not checkpoints or tuple(sorted(set(checkpoints))) != checkpoints
            or any(value < 0 or value % BATCH_SIZE for value in checkpoints)
            or args.hidden < 2 or args.delay < 1 or args.ticks < 1):
        parser.error("checkpoints must be sorted distinct nonnegative multiples of 16; "
                     "hidden must be at least two and delay and ticks positive")
    for seed in args.seeds:
        for condition in args.conditions:
            for result in run(seed, checkpoints, args.hidden, args.delay, args.ticks, condition):
                print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
