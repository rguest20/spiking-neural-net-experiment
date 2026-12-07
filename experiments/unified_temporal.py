"""Probe a recurrent temporal task and vault learning in one spiking brain."""

import argparse
from copy import deepcopy
from random import Random

from brain import SpikingBrain
from brain.temporal_context import TemporalReservoir
from experiments.games import temporal_context as temporal
from experiments.games.playground import VAULT_ACTIONS, Rules, World
from experiments.unified_brain import vault_trials


def run(seed, trials, *, isolated=False):
    if trials < 1:
        raise ValueError("trials must be positive")
    options = {"plasticity": "aversive", "exploration": "leaky-homeostatic"}
    if isolated:
        temporal_brain = SpikingBrain((temporal.MENU,), seed, **options)
        vault_brain = SpikingBrain((VAULT_ACTIONS,), seed + 1, **options)
    else:
        temporal_brain = vault_brain = SpikingBrain((temporal.MENU, VAULT_ACTIONS), seed, **options)
    reservoir = TemporalReservoir.attach(temporal_brain, temporal.MENU, seed ^ 0x314159)
    rules = Rules.generate(seed + 1)
    vault_world = World(seed + 2, rules)
    vault_test = vault_trials(seed + 3, rules, heldout=True)
    rng = Random(seed + 4)
    ticks = 0

    def temporal_step():
        history = rng.choice(temporal.BASE_HISTORIES)
        temporal.choose(temporal_brain, reservoir, rng, history=history, target=temporal.TARGET[history],
                        learn=True, clutter=0, variable_gap=False)

    def vault_step():
        trial = vault_world.trial("vault")
        action = vault_brain.choose(trial.observation, VAULT_ACTIONS, learn=True)
        outcome = vault_world.resolve(trial, action, persistent=False)
        vault_brain.feedback(outcome.reward, terminal=True)

    def sleep():
        nonlocal ticks
        ticks += 1
        if ticks % 16 == 0:
            temporal_brain.sleep()
            if isolated:
                vault_brain.sleep()

    def probe(*, cut=False):
        temporal_probe = deepcopy(temporal_brain)
        if cut:
            reservoir.disconnect_recurrence(temporal_probe)
        temporal_score = temporal.summarize(temporal.evaluate(temporal_probe, reservoir, seed + 100))
        vault_probe = deepcopy(vault_brain)
        vault_score = sum(
            vault_world.resolve(trial, vault_probe.choose(trial.observation, VAULT_ACTIONS, learn=False),
                                persistent=False).success
            for trial in vault_test
        )
        return {"temporal": temporal_score["correct"], "temporal_total": temporal_score["trials"],
                "vault": vault_score, "vault_total": len(vault_test)}

    random_rng = Random(seed + 5)
    random_temporal = sum(random_rng.choice(temporal.MENU) == temporal.TARGET[
        temporal.BASE_HISTORIES[index % len(temporal.BASE_HISTORIES)]
    ] for index in range(48))
    random_vault = sum(vault_world.resolve(trial, random_rng.choice(VAULT_ACTIONS), persistent=False).success
                       for trial in vault_test)
    scores = {
        "random": {"temporal": random_temporal, "temporal_total": 48,
                   "vault": random_vault, "vault_total": len(vault_test)},
        "untrained": probe(),
    }
    for _ in range(trials):
        temporal_step()
        sleep()
    scores["after_temporal"] = probe()
    for _ in range(trials):
        vault_step()
        sleep()
    scores["after_vault"] = probe()
    for _ in range(trials):
        temporal_step()
        sleep()
        vault_step()
        sleep()
    scores["after_interleaving"] = probe()
    scores["reservoir_inputs_cut"] = probe(cut=True)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=(17, 29, 47))
    parser.add_argument("--trials", type=int, default=2000, help="trials per task and phase")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("trials must be positive")
    for seed in args.seeds:
        for isolated in (False, True):
            scores = run(seed, args.trials, isolated=isolated)
            print(f"\nseed {seed}: {'isolated controls' if isolated else 'one shared brain'}", flush=True)
            for phase, score in scores.items():
                print(f"  {phase}: temporal {score['temporal']}/{score['temporal_total']}, "
                      f"vault {score['vault']}/{score['vault_total']}", flush=True)


if __name__ == "__main__":
    main()
