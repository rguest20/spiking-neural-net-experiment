"""Probe activity-learned self-excitation on existing shared relays."""

import argparse
from copy import deepcopy
from random import Random
from time import perf_counter
import tracemalloc

from brain.options import CONTEXT_MODES
from experiments.context_fixed_budget import new_brain, weights
from rule_crossing.simulator import GATES


DELAYS = (0, 1, 2, 3, 4, 8)


def build(seed, mode, *, recurrent):
    brain = new_brain(seed, mode, recurrent_context=True)
    research = brain.research
    relays = tuple(position for position in research.nodes if position[0] == -1)
    if not recurrent:
        # Explicit construction control: remove the relays' self-contact before any experience.
        for position in relays:
            node = research.nodes[position]
            if node.kind not in ("credit_relay", "activity_relay"):
                raise TypeError(f"shared relay {position} does not support reward credit")
            research.set_node(position, neighbours=[target for target in node.neighbours if target != position],
                              self_recurrence=None)
    return brain, relays


def sense(brain, features, *, learn):
    research = brain.research
    research.present(research.encode(features, GATES, grow=False), GATES, learn=learn)


def trial(brain, shade, delay, *, learn, reversed_rule=False, reset_query=False):
    research = brain.research
    research.reset_activity()
    research.reset_context()
    sense(brain, frozenset({f"shade:{shade}"}), learn=learn)
    for _ in range(delay):
        research.tick(learn=learn, currents=research.motor_gate())
    if reset_query:
        research.reset_activity()
        research.reset_context()
    sense(brain, frozenset({"pattern:0"}), learn=learn)
    population = research.spikes
    action = brain.motor_step(GATES, learn=learn)
    if learn:
        brain.feedback(1.0 if action == GATES[shade ^ reversed_rule] else -1.0, terminal=True)
    return action, population


def frozen(brain, seed, delay, *, reversed_rule=False, reset_query=False, cut_self=False):
    probe = deepcopy(brain)
    probe.rng.seed(seed)
    if cut_self:
        for position, node in probe.research.nodes.items():
            if position in node.links:
                probe.research.remove_link(position, position)
    correct = quiet = 0
    populations = []
    for shade in (0, 1) * 16:
        action, population = trial(probe, shade, delay, learn=False, reversed_rule=reversed_rule,
                                   reset_query=reset_query)
        correct += action == GATES[shade ^ reversed_rule]
        quiet += action is None
        if len(populations) < 2:
            populations.append(population)
    union = populations[0] | populations[1]
    return {"correct": correct, "quiet": quiet, "trials": 32,
            "overlap": len(populations[0] & populations[1]) / len(union) if union else 0.0}


def train(brain, rng, start, end, *, reversed_rule=False):
    correct = 0
    for index in range(start, end):
        shade, delay = rng.randrange(2), rng.randrange(4)
        action, _ = trial(brain, shade, delay, learn=True, reversed_rule=reversed_rule)
        correct += action == GATES[shade ^ reversed_rule]
        if (index + 1) % 16 == 0:
            brain.sleep()
    return correct


def run(seed, mode, trials):
    if trials < 1:
        raise ValueError("trials must be positive")
    results = {}
    for recurrent in (False, True):
        tracemalloc.start()
        started = perf_counter()
        brain, relays = build(seed, mode, recurrent=recurrent)
        nodes = len(brain.research.nodes)
        initial = weights(brain)
        rng = Random(seed + 401)
        checkpoints = sorted({0, min(64, trials), min(256, trials), trials})
        acquisition = {0: frozen(brain, seed + 400, 0)["correct"]}
        previous = 0
        for checkpoint in checkpoints[1:]:
            train(brain, rng, previous, checkpoint)
            acquisition[checkpoint] = frozen(brain, seed + 400, 0)["correct"]
            previous = checkpoint
        delayed = {delay: frozen(brain, seed + 400, delay) for delay in DELAYS}
        reset = frozen(brain, seed + 400, 0, reset_query=True)
        cut = frozen(brain, seed + 400, 0, cut_self=True)
        learned = weights(brain)
        changed = sum(initial.get(edge) != learned.get(edge) for edge in initial.keys() | learned.keys())
        links = sum(position in brain.research.nodes[position].links for position in relays)
        reversal = {0: frozen(brain, seed + 400, 0, reversed_rule=True)["correct"]}
        previous = 0
        for checkpoint in checkpoints[1:]:
            train(brain, rng, previous, checkpoint, reversed_rule=True)
            reversal[checkpoint] = frozen(brain, seed + 400, 0, reversed_rule=True)["correct"]
            previous = checkpoint
        retained = frozen(brain, seed + 400, 0)["correct"]
        if len(brain.research.nodes) != nodes:
            raise AssertionError("the recurrent probe grew the lattice")
        elapsed = perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        results["self" if recurrent else "no_recurrence"] = {
            "nodes": nodes, "acquisition": acquisition, "delays": delayed, "reset": reset, "cut": cut,
            "reversal": reversal, "old_after_reversal": retained, "self_links": links,
            "changed_after_training": changed, "seconds": round(elapsed, 2),
            "peak_mib": round(peak / 2**20, 2),
        }
    policy = Random(seed + 500)
    random_correct = sum(policy.choice(GATES) == GATES[shade] for shade in (0, 1) * 16)
    return {"seed": seed, "mode": mode, "trials": trials,
            "random_correct": random_correct, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=(17, 29, 47))
    parser.add_argument("--modes", nargs="+", choices=CONTEXT_MODES, default=("off", "full"))
    parser.add_argument("--trials", type=int, default=1024)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("trials must be positive")
    for seed in args.seeds:
        for mode in args.modes:
            print(run(seed, mode, args.trials), flush=True)


if __name__ == "__main__":
    main()
