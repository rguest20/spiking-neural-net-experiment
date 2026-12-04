"""Compare temporary synaptic facilitation and slower reward-dependent stability."""

import argparse
import json
import random
from itertools import product
from typing import Literal

from brain import MotorController
from brain.lattice import Position
from brain.temporal_plasticity import TemporalLattice
from .relational_games import SYMBOLS, Pair, delayed_action, delayed_pools
from .reward_recurrence import BATCH_SIZE, apply_batch
from .sensory_plasticity import make_learning_circuit


Condition = Literal["control", "short", "slow", "both"]
CONDITIONS: tuple[Condition, ...] = ("control", "short", "slow", "both")


def make_circuit(seed: int, hidden: int, condition: Condition) -> tuple[
    MotorController, dict[str, Position], TemporalLattice,
]:
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}")
    controller, inputs, base, edges = make_learning_circuit(seed, hidden, adaptation=False)
    lattice = TemporalLattice(
        base.nodes, edges, rate=base.rate, decay=base.decay, max_magnitude=base.max_magnitude,
        normalize_by_target=True, facilitation_gain=1.0 if condition in ("short", "both") else 0.0,
        stability_rate=0.0005 if condition in ("slow", "both") else 0.0,
    )
    controller.lattice = lattice
    controller.exploration_current = 64.0
    controller.explore_available = True
    return controller, inputs, lattice


def score(
    controller: MotorController, inputs: dict[str, Position], pairs: list[Pair], delay: int, seed: int,
) -> dict[str, int]:
    saved_rng = controller.rng
    controller.rng = random.Random(seed)
    counts = {"trials": len(pairs), "correct": 0, "reversed_rule_correct": 0,
              "same_correct": 0, "different_correct": 0, "same_trials": 0, "different_trials": 0,
              "abstentions": 0}
    try:
        for pair in pairs:
            action = delayed_action(controller, inputs, pair, delay, learning=False)
            same = pair[0] == pair[1]
            counts["same_trials" if same else "different_trials"] += 1
            if action is None:
                counts["abstentions"] += 1
                continue
            correct = (action == 0) == same
            counts["correct"] += correct
            counts["reversed_rule_correct"] += not correct
            counts["same_correct" if same else "different_correct"] += correct
    finally:
        controller.rng = saved_rng
    return counts


def memory_probe(
    controller: MotorController, inputs: dict[str, Position], lattice: TemporalLattice, delay: int, seed: int,
) -> dict[str, int]:
    counts = {"same_pairs": 0, "different_pairs": 0, "same_hidden_changed": 0,
              "different_hidden_changed": 0, "same_action_changed": 0, "different_action_changed": 0,
              "same_action_switched": 0, "different_action_switched": 0,
              "same_abstention_changed": 0, "different_abstention_changed": 0}
    saved_rng = controller.rng
    try:
        for first, second in product(SYMBOLS, repeat=2):
            outcomes = []
            for ablated in (False, True):
                controller.rng = random.Random(seed)
                controller.reset()
                lattice.tick({inputs[first]})
                for _ in range(delay):
                    lattice.tick()
                if ablated:
                    lattice.facilitation = dict.fromkeys(lattice.facilitation, 0.0)
                lattice.tick({inputs[second]})
                hidden = frozenset(position for position in lattice.tick() if position[0] == 1)

                controller.reset()
                lattice.tick({inputs[first]})
                for _ in range(delay):
                    lattice.tick()
                if ablated:
                    lattice.facilitation = dict.fromkeys(lattice.facilitation, 0.0)
                action = controller.act({inputs[second]}, learning=False)
                outcomes.append((hidden, action))
            category = "same" if first == second else "different"
            counts[f"{category}_pairs"] += 1
            counts[f"{category}_hidden_changed"] += outcomes[0][0] != outcomes[1][0]
            first_action, second_action = outcomes[0][1], outcomes[1][1]
            if first_action != second_action:
                counts[f"{category}_action_changed"] += 1
                if first_action is None or second_action is None:
                    counts[f"{category}_abstention_changed"] += 1
                else:
                    counts[f"{category}_action_switched"] += 1
    finally:
        controller.rng = saved_rng
    return counts


def run(seed: int, episodes: int, hidden: int, delay: int, condition: Condition) -> list[dict[str, object]]:
    if episodes < 0 or episodes % BATCH_SIZE or hidden < 2 or delay < 1:
        raise ValueError("episodes must be a nonnegative multiple of 16, hidden at least two, and delay positive")
    practice, held_out = delayed_pools(seed)
    same = [pair for pair in practice if pair[0] == pair[1]]
    different = [pair for pair in practice if pair[0] != pair[1]]
    controller, inputs, lattice = make_circuit(seed + 1000, hidden, condition)
    schedule = random.Random(seed + 2000)
    batch_rng = random.Random(seed + 5000)
    counts = {"positive": 0, "negative": 0, "abstentions": 0}
    results: list[dict[str, object]] = []

    def snapshot(phase: str):
        results.append({
            "seed": seed, "condition": condition, "delay": delay, "phase": phase,
            "episodes_per_phase": episodes, "training": counts.copy(),
            "held": score(controller, inputs, held_out, delay, seed + 3000),
            "swapped": score(controller, inputs, [pair[::-1] for pair in held_out], delay, seed + 3000),
            "practice": score(controller, inputs, practice, delay, seed + 3000),
            "memory": memory_probe(controller, inputs, lattice, delay, seed + 3000),
            "mean_stability": sum(lattice.stability.values()) / len(lattice.stability),
            "max_stability": max(lattice.stability.values()),
        })

    snapshot("untrained")
    if not episodes:
        return results
    for phase, reverse in (("original", False), ("reversed", True), ("restored", False)):
        batch = []
        for _ in range(episodes):
            pair = schedule.choice(same if schedule.randrange(2) else different)
            if schedule.randrange(2):
                pair = pair[::-1]
            action = delayed_action(controller, inputs, pair, delay, learning=True)
            correct = action is not None and ((action == 0) == (pair[0] == pair[1])) != reverse
            reward = 1.0 if correct else -1.0
            counts["positive" if correct else "negative"] += 1
            counts["abstentions"] += action is None
            trace = lattice.snapshot_reward_trace()
            controller.feedback(reward)
            batch.append((trace, reward))
            if len(batch) == BATCH_SIZE:
                apply_batch(lattice, batch, "reward", batch_rng)
                batch.clear()
        snapshot(phase)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=(631, 641, 643, 647))
    parser.add_argument("--episodes", type=int, default=2048, help="trials per original/reversal/restore phase")
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--delays", type=int, nargs="+", default=(2, 5, 10))
    parser.add_argument("--conditions", choices=CONDITIONS, nargs="+", default=CONDITIONS)
    args = parser.parse_args()
    if args.episodes < 0 or args.episodes % BATCH_SIZE or args.hidden < 2 or any(delay < 1 for delay in args.delays):
        parser.error("episodes must be a nonnegative multiple of 16, hidden at least two, and delays positive")
    for seed, delay, condition in product(args.seeds, args.delays, args.conditions):
        for result in run(seed, args.episodes, args.hidden, delay, condition):
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
