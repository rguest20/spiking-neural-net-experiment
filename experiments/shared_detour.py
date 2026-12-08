"""Delayed navigation with a single shared spiking lattice."""

import random
from copy import deepcopy

from brain import create_brain
from brain.diagnostics import size
from experiments.shared_selective_memory import ACTIONS, episode


def probe(brain, seed, *, reset=False, random_policy=False):
    frozen = deepcopy(brain)
    frozen.rng.seed(seed)
    policy = random.Random(seed + 1000) if random_policy else None
    return sum(episode(frozen, (goal, None, None, None, None), goal, learn=False,
                       ablate_context=reset, random_policy=policy)
               for _ in range(50) for goal in range(2))


def run(seed, episodes):
    if episodes < 1:
        raise ValueError("episodes must be positive")
    results = {}
    for recurrent in (False, True):
        brain = create_brain((ACTIONS,), seed + 1000,
                             plasticity="aversive", recurrent_context=recurrent)
        initial_nodes = size(brain)[0]
        before = probe(brain, seed + 2000)
        baseline = probe(brain, seed + 2000, random_policy=True)
        rng = random.Random(seed + 100)
        for number in range(episodes):
            goal = rng.randrange(2)
            episode(brain, (goal, None, None, None, None), goal, learn=True)
            if (number + 1) % 16 == 0:
                brain.sleep()
        after = probe(brain, seed + 2000)
        reset = probe(brain, seed + 2000, reset=True)
        results["recurrent" if recurrent else "baseline"] = {
            "initial_nodes": initial_nodes, "nodes": size(brain)[0],
            "before": before, "random": baseline, "after": after, "context_reset": reset,
        }
    return {"seed": seed, "episodes": episodes, "probe_trials": 100, "results": results}
