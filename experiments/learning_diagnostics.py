"""Trace delayed-matching activity and reward credit without changing the learner."""

import argparse
import json
import random
from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite

from brain import MotorController
from brain.lattice import Position
from brain.reward_plasticity import Edge, RewardTraceLattice
from .relational_games import SYMBOLS, Pair, delayed_action, delayed_pools
from .reward_recurrence import BATCH_SIZE, Mode, apply_batch
from .sensory_plasticity import make_learning_circuit


@dataclass(frozen=True)
class TickActivity:
    hidden_spikes: int
    available_motors: int
    motor_drive: float
    motor_tie: bool
    hidden_pattern: frozenset[Position]


class DiagnosticLattice(RewardTraceLattice):
    def __init__(self, base: RewardTraceLattice, motors: tuple[Position, ...], *, pulse_boost: float = 0.0):
        if not isfinite(pulse_boost) or pulse_boost < 0:
            raise ValueError("pulse boost must be finite and nonnegative")
        super().__init__(base.nodes, base.edges, rate=base.rate, decay=base.decay, max_magnitude=base.max_magnitude,
                         normalize_by_target=base.normalize_by_target)
        self.motors = motors
        self.pulse_boost = pulse_boost
        self.recording = False
        self.activity: list[TickActivity] = []
        self.last_pulse: Position | None = None

    def tick(
        self, stimulus: set[Position] | None = None, *, learning: bool = False,
        competition: tuple[Position, ...] = (),
        currents: Mapping[Position, float] | None = None,
    ) -> set[Position]:
        available = [position for position in self.motors if self.nodes[position].refractory == 0] \
            if self.recording else []
        potentials = {position: self.nodes[position].potential for position in available}
        if competition:
            self.last_pulse = next(iter(stimulus)) if stimulus else None
            if self.pulse_boost and stimulus:
                currents = dict(currents or {})
                for position in stimulus.intersection(self.motors):
                    currents[position] = currents.get(position, 0.0) + self.pulse_boost
        spikes = super().tick(stimulus, learning=learning, competition=competition, currents=currents)
        if self.recording:
            scores = [potentials[position] * self.nodes[position].membrane_retention + self.last_drive.get(position, 0.0)
                      for position in available]
            self.activity.append(TickActivity(
                sum(position[0] == 1 for position in spikes), len(available),
                sum(self.last_drive.get(position, 0.0) for position in self.motors),
                len(scores) == 2 and abs(scores[0] - scores[1]) < 1e-12,
                frozenset(position for position in spikes if position[0] == 1),
            ))
        return spikes


def probe(
    controller: MotorController, lattice: DiagnosticLattice, inputs: dict[str, Position],
    pairs: list[Pair], delay: int, seed: int,
) -> dict[str, int | float]:
    if delay < 1:
        raise ValueError("the activity probe requires at least one blank tick")
    totals: dict[str, int | float] = {
        "trials": len(pairs), "correct": 0, "same_correct": 0, "different_correct": 0,
        "same_trials": 0, "different_trials": 0, "action_zero": 0, "action_one": 0, "abstentions": 0,
        "first_hidden_spikes": 0, "second_hidden_spikes": 0, "motor_drive": 0.0,
        "silent_without_hidden": 0, "silent_with_motors_blocked": 0, "motor_ties": 0,
    }
    saved_rng = controller.rng
    saved_recording = lattice.recording
    controller.rng = random.Random(seed)
    lattice.recording = True
    try:
        for pair in pairs:
            lattice.activity.clear()
            action = delayed_action(controller, inputs, pair, delay, learning=False)
            first, second, decision = lattice.activity[1], lattice.activity[-2], lattice.activity[-1]
            same = pair[0] == pair[1]
            correct = action is not None and (action == 0) == same
            totals["same_trials" if same else "different_trials"] += 1
            totals["correct"] += correct
            totals["same_correct" if same else "different_correct"] += correct
            if action is None:
                totals["abstentions"] += 1
                totals["silent_without_hidden"] += second.hidden_spikes == 0
                totals["silent_with_motors_blocked"] += decision.available_motors == 0
            else:
                totals["action_zero" if action == 0 else "action_one"] += 1
            totals["first_hidden_spikes"] += first.hidden_spikes
            totals["second_hidden_spikes"] += second.hidden_spikes
            totals["motor_drive"] += decision.motor_drive
            totals["motor_ties"] += decision.motor_tie
        return totals
    finally:
        controller.rng = saved_rng
        lattice.recording = saved_recording
        lattice.activity.clear()


def contrast_probe(
    controller: MotorController, lattice: DiagnosticLattice, inputs: dict[str, Position], delay: int, seed: int,
) -> dict[str, int]:
    if delay < 1:
        raise ValueError("the contrast probe requires at least one blank tick")
    totals = {"comparisons": 0, "hidden_contrasts": 0, "action_contrasts": 0,
              "correct_contrasts": 0, "silent_comparisons": 0}
    saved_rng = controller.rng
    saved_recording = lattice.recording
    lattice.recording = True
    try:
        for second in SYMBOLS:
            responses: dict[str, tuple[int | None, frozenset[Position]]] = {}
            for first in SYMBOLS:
                controller.rng = random.Random(seed)
                lattice.activity.clear()
                action = delayed_action(controller, inputs, (first, second), delay, learning=False)
                responses[first] = (action, lattice.activity[-2].hidden_pattern)
            same_action, same_pattern = responses[second]
            for first, (action, pattern) in responses.items():
                if first == second:
                    continue
                totals["comparisons"] += 1
                totals["hidden_contrasts"] += pattern != same_pattern
                totals["silent_comparisons"] += same_action is None or action is None
                totals["action_contrasts"] += (
                    same_action is not None and action is not None and same_action != action
                )
                totals["correct_contrasts"] += same_action == 0 and action == 1
        return totals
    finally:
        controller.rng = saved_rng
        lattice.recording = saved_recording
        lattice.activity.clear()


def probe_with_weights(
    controller: MotorController, lattice: DiagnosticLattice, inputs: dict[str, Position],
    weights: dict[Edge, float], pairs: list[Pair], delay: int, seed: int,
) -> dict[str, int | float]:
    links = {edge: lattice.nodes[edge[0]].links[edge[1]] for edge in weights}
    learned = {edge: link.weight for edge, link in links.items()}
    try:
        for edge, weight in weights.items():
            links[edge].weight = weight
        return probe(controller, lattice, inputs, pairs, delay, seed)
    finally:
        for edge, weight in learned.items():
            links[edge].weight = weight


def run(
    seed: int, episodes: int, hidden: int, delay: int, *, adaptation: bool, mode: Mode, pulse_boost: float = 0.0,
) -> list[dict[str, object]]:
    if episodes < 0 or episodes % BATCH_SIZE or hidden < 2 or delay < 1:
        raise ValueError("episodes must be a nonnegative multiple of 16, hidden at least two, and delay positive")
    if mode not in ("fixed", "reward", "shuffled"):
        raise ValueError(f"unknown reward learning mode {mode!r}")
    practice, held_out = delayed_pools(seed)
    same = [pair for pair in practice if pair[0] == pair[1]]
    different = [pair for pair in practice if pair[0] != pair[1]]
    controller, inputs, base, edges = make_learning_circuit(seed + 1000, hidden, adaptation=adaptation)
    lattice = DiagnosticLattice(base, controller.motors, pulse_boost=pulse_boost)
    controller.lattice = lattice
    initial = {(source, target): lattice.nodes[source].links[target].weight for source, target in edges}
    motor_initial = {(source, target): node.links[target].weight
                     for source, node in lattice.nodes.items() if source[0] == 1
                     for target in controller.motors}
    schedule = random.Random(seed + 2000)
    shuffle_rng = random.Random(seed + 5000)
    batch: list[tuple[dict[Edge, float], float]] = []
    counts: dict[str, int | float] = {
        "positive": 0, "negative": 0, "positive_trace_mass": 0.0, "negative_trace_mass": 0.0,
        "training_abstentions": 0, "no_motor_eligibility": 0,
        "different_trials": 0, "first_source_trace_mass": 0.0, "second_source_trace_mass": 0.0,
        "exploration_pulses": 0, "exploration_pulses_followed": 0,
    }
    for relation in ("same", "different"):
        for outcome in ("positive", "negative"):
            counts[f"{relation}_{outcome}"] = 0
            counts[f"{relation}_{outcome}_trace_mass"] = 0.0
    checkpoints = sorted({0, min(512, episodes), episodes})
    rows: list[dict[str, object]] = []
    for checkpoint in checkpoints:
        while counts["positive"] + counts["negative"] < checkpoint:
            pair = schedule.choice(same if schedule.randrange(2) else different)
            if schedule.randrange(2):
                pair = pair[::-1]
            action = delayed_action(controller, inputs, pair, delay, learning=True)
            correct = action is not None and (action == 0) == (pair[0] == pair[1])
            reward = 1.0 if correct else -1.0
            trace = lattice.snapshot_reward_trace()
            trace_mass = sum(trace.values())
            category = f"{'same' if pair[0] == pair[1] else 'different'}_{'positive' if correct else 'negative'}"
            counts["positive" if correct else "negative"] += 1
            counts["positive_trace_mass" if correct else "negative_trace_mass"] += trace_mass
            counts[category] += 1
            counts[f"{category}_trace_mass"] += trace_mass
            counts["training_abstentions"] += action is None
            counts["no_motor_eligibility"] += not controller.eligibility
            if lattice.last_pulse is not None:
                counts["exploration_pulses"] += 1
                counts["exploration_pulses_followed"] += (
                    action is not None and controller.motors[action] == lattice.last_pulse
                )
            if pair[0] != pair[1]:
                counts["different_trials"] += 1
                counts["first_source_trace_mass"] += sum(value for (source, _), value in trace.items()
                                                         if source == inputs[pair[0]])
                counts["second_source_trace_mass"] += sum(value for (source, _), value in trace.items()
                                                          if source == inputs[pair[1]])
            controller.feedback(reward)
            batch.append((trace, reward))
            if len(batch) == BATCH_SIZE:
                apply_batch(lattice, batch, mode, shuffle_rng)
                batch.clear()

        weights = {(source, target): lattice.nodes[source].links[target].weight for source, target in edges}
        changes = [weights[edge] - initial[edge] for edge in edges]
        probe_seed = seed + 3000
        row: dict[str, object] = {
            "seed": seed, "delay": delay, "adaptation": adaptation, "mode": mode, "episodes": checkpoint,
            "pulse_boost": pulse_boost,
            "training": counts.copy(),
            "sensory_mean_initial": sum(initial.values()) / len(initial),
            "sensory_mean": sum(weights.values()) / len(weights),
            "sensory_decreased": sum(change < -1e-12 for change in changes),
            "sensory_increased": sum(change > 1e-12 for change in changes),
            "sensory_at_zero": sum(weight == 0 for weight in weights.values()),
            "sensory_initial_suprathreshold": sum(initial[source, target] >= lattice.nodes[target].threshold
                                                  for source, target in edges),
            "sensory_suprathreshold": sum(weights[source, target] >= lattice.nodes[target].threshold
                                          for source, target in edges),
            "held": probe(controller, lattice, inputs, held_out, delay, probe_seed),
            "practice": probe(controller, lattice, inputs, practice, delay, probe_seed),
            "held_initial_sensory": probe_with_weights(controller, lattice, inputs, initial, held_out,
                                                       delay, probe_seed),
            "held_initial_motor": probe_with_weights(controller, lattice, inputs, motor_initial, held_out,
                                                     delay, probe_seed),
        }
        if checkpoint in (0, episodes):
            row["contrasts"] = contrast_probe(controller, lattice, inputs, delay, probe_seed)
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=(401, 409, 419, 421, 431, 433))
    parser.add_argument("--episodes", type=int, default=2048)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--delay", type=int, default=2)
    parser.add_argument("--pulse-boost", type=float, default=0.0,
                        help="additional current to randomly selected exploration motor; experimental control")
    args = parser.parse_args()
    if (args.episodes < 0 or args.episodes % BATCH_SIZE or args.hidden < 2 or args.delay < 1
            or not isfinite(args.pulse_boost) or args.pulse_boost < 0):
        parser.error("episodes must be a nonnegative multiple of 16, hidden at least two, delay positive, "
                     "and pulse boost finite and nonnegative")
    modes: tuple[Mode, ...] = ("fixed", "reward", "shuffled")
    for seed in args.seeds:
        for adaptation in (False, True):
            for mode in modes:
                for row in run(seed, args.episodes, args.hidden, args.delay, adaptation=adaptation, mode=mode,
                               pulse_boost=args.pulse_boost):
                    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
