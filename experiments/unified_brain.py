"""Compare one shared spiking brain with isolated brains across two environments."""

import argparse
from collections import Counter
from copy import deepcopy
from random import Random

from brain import SpikingBrain
from brain.cooperative import EXPLORATION_MODES
from experiments.games.playground import RUNES, VAULT_ACTIONS, Rules, World
from rule_crossing.neural import channels
from rule_crossing.simulator import Crossing, GATES


MENUS = (GATES, VAULT_ACTIONS)


def vault_trials(seed, rules, *, heldout):
    world = World(seed, rules, heldout=heldout)
    return [world.trial("vault", state) for state in RUNES for _ in range(12)]


def evaluate(crossing_brain, vault_brain, crossing, crossing_test, vault_world, vault_test):
    # Frozen probes operate on copies so activity and RNG cannot alter training.
    crossing_brain = deepcopy(crossing_brain)
    vault_brain = deepcopy(vault_brain)
    crossings = 0
    for party in crossing_test:
        action = crossing_brain.choose(frozenset(channels(party, comparisons=False)), GATES, learn=False)
        crossings += action is not None and crossing.attempt(party, action)
    vaults = 0
    by_rune = {}
    drive_sums = {}
    for trial in vault_test:
        action = vault_brain.choose(trial.observation, VAULT_ACTIONS, learn=False)
        success = vault_world.resolve(trial, action, persistent=False).success
        vaults += success
        by_rune.setdefault(trial.state, Counter())[action] += 1
        sums = drive_sums.setdefault(trial.state, Counter())
        for label, motor in zip(VAULT_ACTIONS, vault_brain.controllers[VAULT_ACTIONS].motors, strict=True):
            sums[label] += vault_brain.lattice.last_drive.get(motor, 0.0)
    mean_drives = {rune: {action: round(total / sum(by_rune[rune].values()), 3)
                          for action, total in sums.items()}
                   for rune, sums in drive_sums.items()}
    return {"crossing": crossings, "crossing_total": len(crossing_test),
            "vault": vaults, "vault_total": len(vault_test), "vault_actions": by_rune,
            "vault_mean_drives": mean_drives}


def run(seed, trials, *, isolated=False, plasticity="baseline", exploration="standard", order="crossing-first"):
    if trials < 1:
        raise ValueError("trials must be positive")
    if order not in ("crossing-first", "vault-first"):
        raise ValueError("order must be crossing-first or vault-first")
    crossing = Crossing(1, "single", seed)
    crossing_train, crossing_test = crossing.parties()
    rules = Rules.generate(seed + 1)
    vault_world = World(seed + 2, rules)
    vault_test = vault_trials(seed + 3, rules, heldout=True)
    if isolated:
        crossing_brain = SpikingBrain((GATES,), seed + 4, plasticity=plasticity, exploration=exploration)
        vault_brain = SpikingBrain((VAULT_ACTIONS,), seed + 5, plasticity=plasticity, exploration=exploration)
    else:
        crossing_brain = vault_brain = SpikingBrain(MENUS, seed + 4, plasticity=plasticity, exploration=exploration)
    rng = Random(seed + 6)

    def crossing_step():
        party = rng.choice(crossing_train)
        action = crossing_brain.choose(frozenset(channels(party, comparisons=False)), GATES, learn=True)
        reward = 1.0 if action is not None and crossing.attempt(party, action) else -1.0
        crossing_brain.feedback(reward, terminal=True)

    def vault_step():
        trial = vault_world.trial("vault")
        action = vault_brain.choose(trial.observation, VAULT_ACTIONS, learn=True)
        outcome = vault_world.resolve(trial, action, persistent=False)
        vault_brain.feedback(outcome.reward, terminal=True)

    def probe():
        return evaluate(crossing_brain, vault_brain, crossing, crossing_test, vault_world, vault_test)

    random_rng = Random(seed + 7)
    random_crossing = sum(crossing.attempt(party, random_rng.choice(GATES)) for party in crossing_test)
    random_vault = sum(vault_world.resolve(trial, random_rng.choice(VAULT_ACTIONS), persistent=False).success
                       for trial in vault_test)
    scores = {
        "random": {"crossing": random_crossing, "crossing_total": len(crossing_test),
                   "vault": random_vault, "vault_total": len(vault_test)},
        "untrained": probe(),
    }
    steps = (("crossing", crossing_step), ("vault", vault_step))
    if order == "vault-first":
        steps = steps[::-1]
    for name, step in steps:
        for _ in range(trials):
            step()
        scores[f"after_{name}"] = probe()
    for _ in range(trials):
        crossing_step()
        vault_step()
    scores["after_interleaving"] = probe()
    weights = {}
    for rune in RUNES:
        receptor = vault_brain.receptors.get((VAULT_ACTIONS, (f"rune:{rune}",)))
        if receptor is None:
            continue
        relay, = vault_brain.lattice.nodes[receptor].neighbours
        links = vault_brain.lattice.nodes[relay].links
        weights[rune] = {
            action: round(links[motor].weight, 3)
            for action, motor in zip(VAULT_ACTIONS, vault_brain.controllers[VAULT_ACTIONS].motors, strict=True)
        }
    scores["after_interleaving"]["vault_rune_weights"] = weights
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=(17, 29, 47))
    parser.add_argument("--trials", type=int, default=1000, help="training trials per task in each phase")
    parser.add_argument("--plasticity", choices=("baseline", "aversive", "competitive", "aversive-competitive"),
                        default="baseline", help="existing local reward-plasticity mode")
    parser.add_argument("--order", choices=("crossing-first", "vault-first"), default="crossing-first",
                        help="order of sequential training phases")
    parser.add_argument("--exploration", choices=EXPLORATION_MODES, default="standard",
                        help="existing exploration or motor homeostasis mode")
    parser.add_argument("--trace", action="store_true", help="show learned rune-to-motor synaptic weights")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("trials must be positive")
    for seed in args.seeds:
        for isolated in (False, True):
            scores = run(seed, args.trials, isolated=isolated, plasticity=args.plasticity,
                         exploration=args.exploration, order=args.order)
            print(f"\nseed {seed}: {'isolated controls' if isolated else 'one shared brain'} "
                  f"({args.plasticity}, {args.exploration}, {args.order})")
            for phase, values in scores.items():
                print(f"  {phase}: crossing {values['crossing']}/{values['crossing_total']}, "
                      f"vault {values['vault']}/{values['vault_total']}")
            print(f"  final vault actions by rune: {scores['after_interleaving']['vault_actions']}")
            if args.trace:
                print(f"  final rune relay weights: {scores['after_interleaving']['vault_rune_weights']}")
                print(f"  final mean motor drives: {scores['after_interleaving']['vault_mean_drives']}")


if __name__ == "__main__":
    main()
