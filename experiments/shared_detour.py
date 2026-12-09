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


def run(seed, episodes, selections=None):
    """Legacy aversive baseline/recurrent pair, or each (label, options) selection when given."""
    if episodes < 1:
        raise ValueError("episodes must be positive")
    configured = selections is not None
    if not configured:
        selections = [(name, {"plasticity": "aversive", "recurrent_context": recurrent})
                      for name, recurrent in (("baseline", False), ("recurrent", True))]
    results = {}
    for label, options in selections:
        brain = create_brain((ACTIONS,), seed + 1000, **options)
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
        results[label] = {
            "initial_nodes": initial_nodes, "nodes": size(brain)[0],
            "before": before, "random": baseline, "after": after, "context_reset": reset,
        }
        if configured:
            results[label]["config_toml"] = brain.config_toml()
    return {"seed": seed, "episodes": episodes, "probe_trials": 100, "results": results}
