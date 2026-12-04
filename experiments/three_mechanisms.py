"""Compare local reward balancing, motor exploration, and inhibitory readout."""

import argparse
import json
import random
from dataclasses import dataclass
from itertools import product

from brain import MotorController
from brain.lattice import Position
from brain.reward_plasticity import Edge
from .learning_diagnostics import DiagnosticLattice, contrast_probe, probe, probe_with_weights
from .relational_games import delayed_action, delayed_pools
from .reward_recurrence import BATCH_SIZE, Mode, apply_batch
from .sensory_plasticity import make_learning_circuit


@dataclass(frozen=True)
class Condition:
    name: str
    balanced: bool
    exploration: bool
    inhibitory: bool
    mode: Mode = "reward"


CONDITIONS = tuple(
    Condition(f"balance={int(balance)},explore={int(explore)},inhibit={int(inhibit)}",
              balance, explore, inhibit)
    for balance, explore, inhibit in product((False, True), repeat=3)
) + (
    Condition("fixed-sensory", False, False, False, "fixed"),
    Condition("shuffled-baseline", False, False, False, "shuffled"),
    Condition("shuffled-combined", True, True, True, "shuffled"),
)


def effective_credit_mass(trace: dict[Edge, float], *, balanced: bool) -> float:
    if not balanced:
        return sum(trace.values())
    totals: dict[Position, float] = {}
    for (_, target), value in trace.items():
        totals[target] = totals.get(target, 0.0) + value
    return sum(min(1.0, value) for value in totals.values())


def make_circuit(
    seed: int, hidden: int, *, adaptation: bool, condition: Condition,
) -> tuple[MotorController, dict[str, Position], DiagnosticLattice, tuple[Edge, ...], tuple[Edge, ...]]:
    controller, inputs, base, edges = make_learning_circuit(seed, hidden, adaptation=adaptation)
    base.normalize_by_target = condition.balanced
    lattice = DiagnosticLattice(base, controller.motors)
    controller.lattice = lattice
    controller.exploration_current = 64.0 if condition.exploration else 0.0
    controller.explore_available = condition.exploration
    controller.learn_inhibitory = condition.inhibitory
    inhibitory: tuple[Edge, ...] = ()
    if condition.inhibitory:
        cells = random.Random(seed + 6000).sample(range(hidden), max(1, hidden // 4))
        inhibitory = tuple(((1, index), target) for index in cells for target in controller.motors)
        for source, target in inhibitory:
            lattice.nodes[source].links[target].weight *= -1
    return controller, inputs, lattice, edges, inhibitory


def run(seed: int, episodes: int, hidden: int, delay: int, *, adaptation: bool, condition: Condition) -> dict[str, object]:
    if episodes < 0 or hidden < 2 or delay < 1:
        raise ValueError("episodes must be nonnegative, hidden at least two, and delay positive")
    practice, held_out = delayed_pools(seed)
    same = [pair for pair in practice if pair[0] == pair[1]]
    different = [pair for pair in practice if pair[0] != pair[1]]
    controller, inputs, lattice, edges, inhibitory = make_circuit(
        seed + 1000, hidden, adaptation=adaptation, condition=condition,
    )
    initial = {(source, target): lattice.nodes[source].links[target].weight for source, target in edges}
    initial_inhibitory = {(source, target): lattice.nodes[source].links[target].weight
                          for source, target in inhibitory}
    probe_seed = seed + 3000
    initial_held = probe(controller, lattice, inputs, held_out, delay, probe_seed)
    initial_contrasts = contrast_probe(controller, lattice, inputs, delay, probe_seed)
    random_rng = random.Random(seed + 4000)
    random_hits = sum((random_rng.randrange(2) == 0) == (a == b) for a, b in held_out)
    schedule = random.Random(seed + 2000)
    shuffle_rng = random.Random(seed + 5000)
    batch: list[tuple[dict[Edge, float], float]] = []
    positive = negative = pulses = followed = 0
    credit: dict[str, int | float] = {
        "positive_trials": 0, "negative_trials": 0,
        "positive_raw": 0.0, "negative_raw": 0.0, "positive_effective": 0.0, "negative_effective": 0.0,
    }
    for episode in range(episodes):
        pair = schedule.choice(same if schedule.randrange(2) else different)
        if schedule.randrange(2):
            pair = pair[::-1]
        action = delayed_action(controller, inputs, pair, delay, learning=True)
        correct = action is not None and (action == 0) == (pair[0] == pair[1])
        reward = 1.0 if correct else -1.0
        positive += correct
        negative += not correct
        if lattice.last_pulse is not None:
            pulses += 1
            followed += action is not None and controller.motors[action] == lattice.last_pulse
        trace = lattice.snapshot_reward_trace()
        if episode < 512:
            outcome = "positive" if correct else "negative"
            credit[f"{outcome}_trials"] += 1
            credit[f"{outcome}_raw"] += sum(trace.values())
            credit[f"{outcome}_effective"] += effective_credit_mass(trace, balanced=condition.balanced)
        controller.feedback(reward)
        batch.append((trace, reward))
        if len(batch) == BATCH_SIZE:
            apply_batch(lattice, batch, condition.mode, shuffle_rng)
            batch.clear()
    apply_batch(lattice, batch, condition.mode, shuffle_rng)
    weights = {(source, target): lattice.nodes[source].links[target].weight for source, target in edges}
    inhibitory_changed = sum(
        abs(lattice.nodes[source].links[target].weight - weight) > 1e-12
        for (source, target), weight in initial_inhibitory.items()
    )
    held = probe(controller, lattice, inputs, held_out, delay, probe_seed)
    result: dict[str, object] = {
        "seed": seed, "episodes": episodes, "hidden": hidden, "delay": delay, "adaptation": adaptation,
        "condition": condition.name, "balanced": condition.balanced, "exploration": condition.exploration,
        "inhibitory": condition.inhibitory, "mode": condition.mode, "random": random_hits,
        "initial_held": initial_held, "initial_contrasts": initial_contrasts,
        "held": held, "reversed": probe(controller, lattice, inputs, [pair[::-1] for pair in held_out],
                                         delay, probe_seed),
        "practice": probe(controller, lattice, inputs, practice, delay, probe_seed),
        "contrasts": contrast_probe(controller, lattice, inputs, delay, probe_seed),
        "sensory_mean_initial": sum(initial.values()) / len(initial),
        "sensory_mean": sum(weights.values()) / len(weights),
        "sensory_decreased": sum(weights[edge] < initial[edge] - 1e-12 for edge in edges),
        "inhibitory_links": len(inhibitory), "inhibitory_changed": inhibitory_changed,
        "training_positive": positive, "training_negative": negative,
        "exploration_pulses": pulses, "exploration_followed": followed,
        "credit_first_512": credit,
    }
    if inhibitory:
        result["inhibitory_ablated"] = probe_with_weights(
            controller, lattice, inputs, dict.fromkeys(inhibitory, 0.0), held_out, delay, probe_seed,
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=(523, 541, 547, 557, 563, 569))
    parser.add_argument("--episodes", type=int, default=2048)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--delay", type=int, default=2)
    parser.add_argument("--adaptation", action="store_true")
    parser.add_argument("--conditions", choices=[condition.name for condition in CONDITIONS], nargs="+",
                        default=[condition.name for condition in CONDITIONS])
    args = parser.parse_args()
    if args.episodes < 0 or args.hidden < 2 or args.delay < 1:
        parser.error("episodes must be nonnegative, hidden at least two, and delay positive")
    for seed in args.seeds:
        for condition in CONDITIONS:
            if condition.name in args.conditions:
                print(json.dumps(run(seed, args.episodes, args.hidden, args.delay, adaptation=args.adaptation,
                                     condition=condition)), flush=True)


if __name__ == "__main__":
    main()
