"""Learn a delayed detour from raw signals on the shared spiking lattice."""

import random
from copy import deepcopy
from itertools import product

from brain import RustSpikingBrain, create_brain
from brain.diagnostics import size
from experiments.sensorimotor_detour import Detour, MOVES


ACTIONS = tuple(f"move:{index}" for index in range(len(MOVES)))
PATTERNS = tuple(product(range(2), repeat=5))


def episode(brain: RustSpikingBrain, signals: tuple[int | None, ...], goal: int, *,
            learn: bool, ablate_context: bool = False, random_policy: random.Random | None = None,
            late: frozenset[str] | None = None) -> bool:
    world = Detour(goal)
    brain.start_episode()
    while True:
        if ablate_context and world.steps:
            brain.ablate_context()
        cue = {f"exit:{world.exit_sensor()[1]}"}
        if world.steps == 0:
            cue.update(f"signal:{index}:{value}" for index, value in enumerate(signals) if value is not None)
        elif world.steps == 1 and late is not None:
            cue.update(late)
        action = (random_policy.choice(ACTIONS) if random_policy is not None
                  else brain.choose(frozenset(cue), ACTIONS, learn=learn))
        reward = world.step(ACTIONS.index(action) if action is not None else None)
        if reward:
            if learn:
                brain.feedback(reward, terminal=True)
            return reward > 0


def probe(brain: RustSpikingBrain, relevant: int, seed: int, *, flip: bool = False,
          ablate_context: bool = False, random_policy: bool = False) -> int:
    frozen = deepcopy(brain)
    frozen.rng.seed(seed)
    policy = random.Random(seed + 1000) if random_policy else None
    correct = 0
    for signals in PATTERNS:
        shown = tuple(value ^ (flip and index == relevant) for index, value in enumerate(signals))
        correct += episode(frozen, shown, signals[relevant], learn=False, ablate_context=ablate_context,
                           random_policy=policy)
    return correct


def train(brain: RustSpikingBrain, rng: random.Random, relevant: int, episodes: int, *, warmup: bool = False):
    for number in range(episodes):
        if warmup:
            goal = rng.randrange(2)
            channel = rng.randrange(5)
            signals = tuple(goal if index == channel else None for index in range(5))
        else:
            signals = rng.choice(PATTERNS)
            goal = signals[relevant]
        episode(brain, signals, goal, learn=True)
        if (number + 1) % 16 == 0:
            brain.sleep()


def run(seed: int, relevant: int, episodes: int, warmup: int):
    if not 0 <= relevant < 5 or episodes < 1 or warmup < 0:
        raise ValueError("invalid channel or training budget")
    results = {}
    for recurrent in (False, True):
        brain = create_brain((ACTIONS,), seed + 1000,
                             plasticity="aversive", recurrent_context=recurrent)
        initial_nodes = size(brain)[0]
        before = probe(brain, relevant, seed + 2000)
        random_baseline = probe(brain, relevant, seed + 2000, random_policy=True)
        rng = random.Random(seed + 100)
        train(brain, rng, relevant, warmup, warmup=True)
        early_budget = min(64, episodes)
        train(brain, rng, relevant, early_budget)
        early = probe(brain, relevant, seed + 2000)
        train(brain, rng, relevant, episodes - early_budget)
        learned = probe(brain, relevant, seed + 2000)
        flipped = probe(brain, relevant, seed + 2000, flip=True)
        reset = probe(brain, relevant, seed + 2000, ablate_context=True)
        replacement = (relevant + 1) % 5
        replacement_before = probe(brain, replacement, seed + 2000)
        train(brain, rng, replacement, episodes)
        replacement_after = probe(brain, replacement, seed + 2000)
        retained = probe(brain, relevant, seed + 2000)
        results["recurrent" if recurrent else "baseline"] = {
            "before": before, "random": random_baseline, "early": early,
            "learned": learned, "flipped": flipped, "context_reset": reset,
            "replacement_before": replacement_before, "replacement_after": replacement_after,
            "original_after": retained, "initial_nodes": initial_nodes, "nodes": size(brain)[0],
        }
    return {"seed": seed, "relevant_channel": relevant, "probe_trials": len(PATTERNS),
            "warmup": warmup, "episodes_per_rule": episodes, "results": results}
