"""Probe delayed cue revision on a shared spiking lattice."""

import random
from copy import deepcopy
from itertools import product

from brain import RustSpikingBrain, create_brain
from brain.diagnostics import size
from experiments.shared_selective_memory import ACTIONS, episode, train


def probe(brain: RustSpikingBrain, useful: int, seed: int, *, ablate_context: bool = False,
          random_policy: bool = False):
    frozen = deepcopy(brain)
    frozen.rng.seed(seed)
    policy = random.Random(seed + 1000) if random_policy else None
    counts = dict.fromkeys(("update", "distractor", "same"), 0)
    for _ in range(8):
        for initial, channel, late in product(range(2), repeat=3):
            goal = late if channel == useful else initial
            category = "same" if initial == late else "update" if channel == useful else "distractor"
            counts[category] += episode(frozen, (initial, None, None, None, None), goal, learn=False,
                                        late=frozenset({f"signal:{channel + 1}:{late}"}), ablate_context=ablate_context,
                                        random_policy=policy)
    return counts


def run(seed: int, useful: int, warmup: int, episodes: int):
    if useful not in (0, 1) or warmup < 0 or episodes < 1:
        raise ValueError("invalid channel or training budget")
    results = {}
    for recurrent in (False, True):
        brain = create_brain((ACTIONS,), seed + 1000,
                             plasticity="aversive", recurrent_context=recurrent)
        initial_nodes = size(brain)[0]
        rng = random.Random(seed + 100)
        train(brain, rng, 0, warmup, warmup=True)
        before = probe(brain, useful, seed + 2000)
        random_baseline = probe(brain, useful, seed + 2000, random_policy=True)
        for number in range(episodes):
            initial, channel, late = (rng.randrange(2) for _ in range(3))
            goal = late if channel == useful else initial
            episode(brain, (initial, None, None, None, None), goal, learn=True,
                    late=frozenset({f"signal:{channel + 1}:{late}"}))
            if (number + 1) % 16 == 0:
                brain.sleep()
        after = probe(brain, useful, seed + 2000)
        reset = probe(brain, useful, seed + 2000, ablate_context=True)
        results["recurrent" if recurrent else "baseline"] = {
            "before": before, "random": random_baseline, "after": after, "context_reset": reset,
            "initial_nodes": initial_nodes, "nodes": size(brain)[0],
        }
    return {"seed": seed, "useful_channel": useful, "warmup": warmup, "episodes": episodes, "results": results}
