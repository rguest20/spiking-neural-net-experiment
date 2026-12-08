"""Probe experimental context modes on one fixed, task-neutral sensorimotor lattice."""

import argparse
from copy import deepcopy
from itertools import combinations, product
from random import Random
from time import perf_counter
import tracemalloc

from brain import create_brain
from brain.options import CONTEXT_MODES
from rule_crossing.simulator import GATES


VOCABULARY = tuple(f"{name}:{value}" for name, count in (("shade", 2), ("pattern", 2), ("detail", 16))
                   for value in range(count))
TRAIN_DETAILS = tuple(range(4))
TRANSFER_DETAILS = tuple(range(4, 8))
TEST_DETAILS = tuple(range(8, 12))
TRANSFER_TEST_DETAILS = tuple(range(12, 16))


def new_brain(seed, mode, *, recurrent_context=False):
    brain = create_brain((GATES,), seed, plasticity="aversive",
                         exploration="leaky-homeostatic", context_mode=mode,
                         recurrent_context=recurrent_context)
    # Declared fixed-budget control: the whole vocabulary is preallocated before experience.
    for size in (1, 2):
        for key in combinations(VOCABULARY, size):
            brain.research.preallocate(tuple(sorted(key)))
    return brain


def observation(shade, pattern, detail):
    return frozenset((f"shade:{shade}", f"pattern:{pattern}", f"detail:{detail}"))


def score_action(action, shade, pattern, rule):
    if rule == "shade":
        expected = shade
    elif rule == "pattern":
        expected = pattern
    elif rule == "reverse":
        expected = 1 - shade
    else:
        raise ValueError(f"unknown rule {rule!r}")
    return action == GATES[expected]


def present(brain, features, *, learn, grow=False):
    research = brain.research
    research.present(research.encode(features, GATES, grow=grow), GATES, learn=learn)


def choose(brain, features, *, learn):
    present(brain, features, learn=learn, grow=learn)
    population = brain.research.spikes
    return brain.motor_step(GATES, learn=learn), population


def train(brain, rng, rule, details, trials):
    correct = 0
    for index in range(trials):
        if brain.recurrent_context:
            brain.research.reset_activity()
        shade, pattern = rng.randrange(2), rng.randrange(2)
        action, _ = choose(brain, observation(shade, pattern, rng.choice(details)), learn=True)
        success = score_action(action, shade, pattern, rule)
        brain.feedback(1.0 if success else -1.0, terminal=True)
        correct += success
        if (index + 1) % 16 == 0:
            brain.sleep()
    return correct


def frozen(brain, rule, details, seed, *, mode=None, reset_context=True):
    probe = deepcopy(brain)
    probe.rng.seed(seed)
    if mode is not None:
        probe.research.set_context_mode(mode)
    correct = 0
    populations = {}
    for shade, pattern, detail in product(range(2), range(2), details):
        if probe.recurrent_context:
            probe.research.reset_activity()
        if reset_context:
            probe.research.reset_context()
        action, active = choose(probe, observation(shade, pattern, detail), learn=False)
        correct += score_action(action, shade, pattern, rule)
        populations[shade, pattern, detail] = active
    return correct, len(populations), populations


def weights(brain):
    return {(source, target): link.weight for source, node in brain.research.nodes.items()
            for target, link in node.links.items() if link.plastic}


def overlap(populations):
    within, across = [], []
    for (left, first), (right, second) in combinations(populations.items(), 2):
        union = first | second
        value = len(first & second) / len(union) if union else 0.0
        (within if left[0] == right[0] else across).append(value)
    return (sum(within) / len(within), sum(across) / len(across))


def temporal_probe(brain, seed, *, reset_before_query=False):
    probe = deepcopy(brain)
    probe.rng.seed(seed)
    correct = 0
    for shade in (0, 1) * 16:
        probe.research.reset_activity()
        probe.research.reset_context()
        present(probe, frozenset({f"shade:{shade}"}), learn=False)
        if reset_before_query:
            probe.research.reset_activity()
            probe.research.reset_context()
        action, _ = choose(probe, frozenset({"pattern:0"}), learn=False)
        correct += action == GATES[shade]
    return correct


def train_temporal(brain, seed, trials):
    rng = Random(seed)
    for index in range(trials):
        shade = rng.randrange(2)
        brain.research.reset_activity()
        brain.research.reset_context()
        present(brain, frozenset({f"shade:{shade}"}), learn=True)
        action, _ = choose(brain, frozenset({"pattern:0"}), learn=True)
        brain.feedback(1.0 if action == GATES[shade] else -1.0, terminal=True)
        if (index + 1) % 16 == 0:
            brain.sleep()


def run(seed, mode, trials, schedule, *, continuous_temporal=False, recurrent_context=False):
    tracemalloc.start()
    started = perf_counter()
    brain = new_brain(seed, mode, recurrent_context=recurrent_context)
    count = len(brain.research.nodes)
    initial = weights(brain)
    rng = Random(seed + 100)
    random_rng = Random(seed + 204)
    random_a = sum(score_action(random_rng.choice(GATES), shade, pattern, "shade")
                   for shade, pattern, _ in product(range(2), range(2), TEST_DETAILS))
    before_a = frozen(brain, "shade", TEST_DETAILS, seed + 200)[0]
    before_b = frozen(brain, "shade", TRANSFER_TEST_DETAILS, seed + 201)[0]
    early_trials = min(64, trials)
    train_a = train(brain, rng, "shade", TRAIN_DETAILS, early_trials)
    early_a = frozen(brain, "shade", TEST_DETAILS, seed + 200)[0]
    train_a += train(brain, rng, "shade", TRAIN_DETAILS, trials - early_trials)
    after_a, total, populations = frozen(brain, "shade", TEST_DETAILS, seed + 200)
    transfer = frozen(brain, "shade", TRANSFER_TEST_DETAILS, seed + 201)[0]
    learned = weights(brain)
    changed_after_a = sum(initial.get(edge) != learned.get(edge) for edge in initial.keys() | learned.keys())
    within, across = overlap(populations)
    before_unfamiliar = frozen(brain, "pattern", TEST_DETAILS, seed + 202)[0]
    train_b = train(brain, rng, "shade", TRANSFER_DETAILS, trials)
    if schedule == "sequential":
        train(brain, rng, "shade", TRAIN_DETAILS, trials)
        train_c = train(brain, rng, "pattern", TRAIN_DETAILS, trials)
    else:
        train_c = 0
        for index in range(trials):
            train(brain, rng, "shade", TRAIN_DETAILS, 1)
            train_c += train(brain, rng, "pattern", TRAIN_DETAILS, 1)
            if (index + 1) % 8 == 0:
                brain.sleep()
    retention = frozen(brain, "shade", TEST_DETAILS, seed + 200)[0]
    unfamiliar = frozen(brain, "pattern", TEST_DETAILS, seed + 202)[0]
    ablations = {}
    if mode == "full":
        ablations["transmission_disabled"] = frozen(
            brain, "shade", TEST_DETAILS, seed + 200, mode="tags-plasticity")[0]
        ablations["context_carried"] = frozen(brain, "shade", TEST_DETAILS, seed + 200,
                                             reset_context=False)[0]
    reverse = deepcopy(brain)
    before_reverse = frozen(reverse, "reverse", TEST_DETAILS, seed + 203)[0]
    train_reverse = train(reverse, Random(seed + 300), "reverse", TRAIN_DETAILS, trials)
    after_reverse = frozen(reverse, "reverse", TEST_DETAILS, seed + 203)[0]
    temporal = new_brain(seed, mode, recurrent_context=recurrent_context)
    temporal.research.set_continuous(GATES, continuous_temporal or recurrent_context)
    temporal_before = temporal_probe(temporal, seed + 400)
    train_temporal(temporal, seed + 401, trials)
    temporal_after = temporal_probe(temporal, seed + 400)
    temporal_reset = temporal_probe(temporal, seed + 400, reset_before_query=True)
    assert len(brain.research.nodes) == len(reverse.research.nodes) == len(temporal.research.nodes) == count
    learned = weights(brain)
    changed = sum(initial.get(edge) != learned.get(edge) for edge in initial.keys() | learned.keys())
    elapsed = perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    result = {
        "seed": seed, "mode": mode, "schedule": schedule, "nodes": count, "probe_total": total,
        "random_a": random_a, "untrained_a": before_a, "untrained_b": before_b, "early_trials": early_trials,
        "early_a": early_a, "train_a": train_a,
        "after_a": after_a, "transfer_before_b_training": transfer,
        "train_b": train_b, "unfamiliar_before": before_unfamiliar, "train_c": train_c,
        "retention_a": retention, "unfamiliar_after": unfamiliar,
        "reversal_before": before_reverse, "reversal_train": train_reverse, "reversal_after": after_reverse,
        "temporal_before": temporal_before, "temporal_after": temporal_after, "temporal_reset": temporal_reset,
        "overlap_within": round(within, 3), "overlap_across": round(across, 3),
        "changed_after_a": changed_after_a, "changed_final": changed, "ablations": ablations,
        "seconds": round(elapsed, 2), "peak_mib": round(peak / 2**20, 2),
    }
    if continuous_temporal:
        result["continuous_temporal"] = True
    if recurrent_context:
        result["recurrent_context"] = True
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=(17, 29, 47))
    parser.add_argument("--modes", nargs="+", choices=CONTEXT_MODES,
                        default=CONTEXT_MODES)
    parser.add_argument("--trials", type=int, default=512)
    parser.add_argument("--continuous-temporal", action="store_true",
                        help="carry transient activity between the temporal cue and query")
    parser.add_argument("--recurrent-context", action="store_true",
                        help="enable experimental learned recurrent sensory relays")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("trials must be positive")
    for seed, mode, schedule in product(args.seeds, args.modes, ("sequential", "interleaved")):
        print(run(seed, mode, args.trials, schedule, continuous_temporal=args.continuous_temporal,
                  recurrent_context=args.recurrent_context), flush=True)


if __name__ == "__main__":
    main()
