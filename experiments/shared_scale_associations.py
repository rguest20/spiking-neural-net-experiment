"""Probe fixed-lattice association learning without an external feature selector."""

import random
from collections import Counter
from copy import deepcopy
from time import perf_counter
import tracemalloc

from experiments.context_fixed_budget import weights
from experiments.fixed_lifetime import CHANNELS
from experiments.fixed_sensory_budget import FixedSensoryBrain
from experiments.scale_associations import TRAINING_MASKS, raw_examples
from experiments.shared_sleep import ANSWERS, ask


def sensory(sample: tuple[float, ...]) -> frozenset[str]:
    return frozenset(f"axis:{index}:bin:{round(value * 4)}" for index, value in enumerate(sample))


def score(brain: FixedSensoryBrain, examples, count: int, seed: int, *, random_policy: bool = False):
    probe = deepcopy(brain)
    probe.rng.seed(seed)
    rng = random.Random(seed + 1000)
    policy = random.Random(seed + 2000)
    totals: Counter[str] = Counter()
    for label, variants in enumerate(examples[:count]):
        for sample in variants[TRAINING_MASKS:]:
            wrong = rng.randrange(len(examples) - 1)
            wrong += wrong >= label
            for candidate in (label, wrong):
                cue = ask(sensory(sample), f"event:{candidate}")
                answer = policy.choice(ANSWERS) if random_policy else probe.choose(cue, ANSWERS, learn=False)
                expected = "yes" if candidate == label else "no"
                totals["positive_correct" if candidate == label else "negative_correct"] += answer == expected
                totals["quiet"] += answer is None
                totals["queries"] += 1
    return totals


def run(seed: int, sizes: tuple[int, ...], repeats: int):
    if not sizes or min(sizes) < 2 or repeats < 1:
        raise ValueError("sizes must be at least two and repeats positive")
    sizes = tuple(sorted(set(sizes)))
    count = sizes[-1]
    examples = raw_examples(count, random.Random(seed))
    brain = FixedSensoryBrain((ANSWERS,), seed + 1000, channels=CHANNELS, plasticity="aversive")
    nodes = len(brain.research.nodes)
    active_receptors = sum(len(brain.research.encode(ask(sensory(variants[0]), f"event:{index}"),
                                                     ANSWERS, grow=False))
                           for index, variants in enumerate(examples)) / count
    initial = weights(brain)
    before = score(brain, examples, sizes[0], seed + 2000)
    baseline = score(brain, examples, sizes[0], seed + 2000, random_policy=True)
    rng = random.Random(seed + 3000)
    checkpoints = {}
    early = min(4, sizes[0])
    early_before = None
    queries = 0
    tracemalloc.start()
    started = perf_counter()
    try:
        for label, variants in enumerate(examples):
            for _ in range(repeats):
                for sample in variants[:TRAINING_MASKS]:
                    wrong = rng.randrange(count - 1)
                    wrong += wrong >= label
                    candidates = [label, wrong]
                    rng.shuffle(candidates)
                    for candidate in candidates:
                        action = brain.choose(ask(sensory(sample), f"event:{candidate}"), ANSWERS, learn=True)
                        expected = "yes" if candidate == label else "no"
                        brain.feedback(1.0 if action == expected else -1.0, terminal=True)
                        queries += 1
                        if queries % 16 == 0:
                            brain.sleep()
            trained = label + 1
            if trained == early:
                early_before = score(brain, examples, early, seed + 2000)
            if trained in sizes:
                checkpoints[trained] = {"all": score(brain, examples, trained, seed + 2000),
                                        "early": score(brain, examples, early, seed + 2000)}
        final = weights(brain)
        changed = sum(initial[edge] != weight for edge, weight in final.items())
        elapsed = perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    if len(brain.research.nodes) != nodes:
        raise AssertionError("the fixed-size lattice grew")
    return {"seed": seed, "nodes": nodes, "queries": queries, "before": before, "random": baseline,
            "early_after_training": early_before, "checkpoints": checkpoints,
            "mean_active_receptors": round(active_receptors, 2), "changed_weights": changed,
            "seconds": round(elapsed, 2), "peak_mib": round(peak / 2**20, 2)}
