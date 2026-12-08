"""Learn visual responses and delayed navigation on one shared spiking brain."""

import random
from copy import deepcopy

from brain import create_brain
from brain.diagnostics import size
from experiments.integrated_brain import MASKS, NEW, OLD, PIXELS
from experiments.shared_selective_memory import ACTIONS, episode

SIGN_ACTIONS = tuple(f"sign:{index}" for index in range(len(MASKS)))


def picture(mask):
    return frozenset(f"pixel:{row}:{column}" for row, column in mask)


def recognize(brain, mask, word, *, learn):
    brain.start_episode()
    answer = brain.choose(picture(mask), SIGN_ACTIONS, learn=learn)
    if learn:
        brain.feedback(1.0 if answer == SIGN_ACTIONS[word] else -0.03, terminal=True)
    return answer == SIGN_ACTIONS[word]


def measure(brain, useful, seed, *, reset=False, random_policy=False):
    frozen = deepcopy(brain)
    frozen.rng.seed(seed)
    policy = random.Random(seed + 1000) if random_policy else None
    counts = {"old_signs": 0, "new_signs": 0, "update": 0, "distractor": 0}
    for word in range(len(MASKS)):
        for mask in MASKS[word]:
            for noise in PIXELS[-2:]:
                observed = mask | {noise}
                if policy is None:
                    correct = recognize(frozen, observed, word, learn=False)
                else:
                    correct = policy.choice(SIGN_ACTIONS) == SIGN_ACTIONS[word]
                counts["old_signs" if word in OLD else "new_signs"] += correct
                initial = 1 - word % 2
                goal = word % 2 if word // 2 == useful else initial
                category = "update" if word // 2 == useful else "distractor"
                counts[category] += episode(
                    frozen, (initial, None, None, None, None), goal, learn=False,
                    late=picture(observed), ablate_context=reset, random_policy=policy,
                )
    return counts


def run(seed, warmup, episodes):
    if warmup < 1 or episodes < 2:
        raise ValueError("warmup must be positive and episodes at least two")
    results = {}
    for recurrent in (False, True):
        brain = create_brain((ACTIONS, SIGN_ACTIONS), seed + 1000,
                             plasticity="aversive", recurrent_context=recurrent)
        initial_nodes = size(brain)[0]
        rng = random.Random(seed + 100)
        useful = seed % 2
        before = measure(brain, useful, seed + 2000)
        random_baseline = measure(brain, useful, seed + 2000, random_policy=True)
        for number in range(warmup):
            initial = rng.randrange(2)
            episode(brain, (initial, None, None, None, None), initial, learn=True)
            if (number + 1) % 16 == 0:
                brain.sleep()
        for _ in range(12):
            for word in OLD:
                for mask in MASKS[word]:
                    recognize(brain, mask, word, learn=True)
        after_old = measure(brain, useful, seed + 2000)
        for number in range(episodes):
            word = NEW[number % len(NEW)]
            mask = rng.choice(MASKS[word])
            recognize(brain, mask, word, learn=True)
            initial = 1 - word % 2
            goal = word % 2 if word // 2 == useful else initial
            episode(brain, (initial, None, None, None, None), goal, learn=True, late=picture(mask))
            if (number + 1) % 16 == 0:
                brain.sleep()
        after = measure(brain, useful, seed + 2000)
        reset = measure(brain, useful, seed + 2000, reset=True)
        results["recurrent" if recurrent else "baseline"] = {
            "initial_nodes": initial_nodes, "nodes": size(brain)[0],
            "before": before, "random": random_baseline,
            "after_old": after_old, "after_new": after, "context_reset": reset,
        }
    return {"seed": seed, "useful_channel": seed % 2, "warmup": warmup,
            "mixed_episodes": episodes, "probes_per_category": 12, "results": results}
