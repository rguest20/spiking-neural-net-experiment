"""Foraging under unannounced seasonal rule changes, with savings on return.

The safe species changes with an unannounced season and the seasons cycle, so
seasons 3-5 revisit the rules of seasons 0-2. The environment supplies only
raw observations, the eat/ignore menu, the outcome and elapsed time. It never
announces the season, resets the learner or forces consolidation. With
``felt=True`` it also presents the observed bodily consequence of eating as a
raw sensory event. Frozen probes run on clones and are never fed back.
"""

import argparse
from copy import deepcopy
import json
from random import Random

from brain import SpikingBrain
from experiments.games import foraging

MENU = foraging.FORAGE_ACTIONS
FULL = ("short-term", "reward", "replay", "prediction")
CONDITIONS = {
    "full": (FULL, {}),
    "full-fast": (FULL, {"reward_fast_gain": 3.0}),
    "reward": (("reward",), {}),
    "reward-fast": (("reward",), {"reward_fast_gain": 3.0}),
    "full-local-homeostatic": (FULL, {"exploration": "local-homeostatic"}),
    "full-fast-local-homeostatic": (FULL, {"reward_fast_gain": 3.0, "exploration": "local-homeostatic"}),
    "full-leaky-homeostatic": (FULL, {"exploration": "leaky-homeostatic"}),
    "full-fast-leaky-homeostatic": (FULL, {"reward_fast_gain": 3.0, "exploration": "leaky-homeostatic"}),
    "full-fast10": (FULL, {"reward_fast_gain": 10.0}),
    "full-fast10-local-homeostatic": (FULL, {"reward_fast_gain": 10.0, "exploration": "local-homeostatic"}),
    "full-fast10-leaky-homeostatic": (FULL, {"reward_fast_gain": 10.0, "exploration": "leaky-homeostatic"}),
    "full-volatile-fast10": (FULL, {"reward_fast_gain": 10.0, "reward_fast_volatility": True}),
    "full-volatile-fast10-leaky-homeostatic": (FULL, {"reward_fast_gain": 10.0, "reward_fast_volatility": True,
                                                       "exploration": "leaky-homeostatic"}),
}


def observation(species, world, *, sites=range(8)):
    return foraging.SPECIES[species] | {f"weather:{world.randrange(6)}", f"site:{world.choice(sites)}"}


def probe(brain, season, seed, *, clear_context=False):
    """Read-only frozen panel on held-out sites; reports eating of safe and toxic cues."""
    clone = deepcopy(brain)
    if clear_context:
        clone.ablate_context()
    clone.rng.seed(seed)
    world = Random(seed)
    safe = toxic = 0
    for species in range(len(foraging.SPECIES)):
        for _ in range(4):
            action = clone.choose(observation(species, world, sites=range(16, 20)), MENU, learn=False)
            if species == season % len(foraging.SPECIES):
                safe += action == "eat"
            else:
                toxic += action == "eat"
    return {"safe_eaten": safe, "safe_cues": 4, "toxic_eaten": toxic, "toxic_cues": 8}


def _segment():
    return {"safe_eaten": 0, "safe_seen": 0, "toxic_eaten": 0, "toxic_seen": 0, "net": 0}


def run(seed, condition="full", *, season_days=60, seasons=6, felt=False, interval=0):
    systems, options = CONDITIONS[condition]
    brain = SpikingBrain((MENU,), seed, systems=systems, **options)
    world = Random(seed + 107)
    report = []
    for season in range(seasons):
        thirds = [_segment() for _ in range(3)]
        for day in range(season_days):
            species = world.randrange(len(foraging.SPECIES))
            action = brain.choose(observation(species, world), MENU, learn=True)
            safe = species == season % len(foraging.SPECIES)
            reward = (1.0 if safe else -1.0) if action == "eat" else 0.0
            if felt and action == "eat":
                brain.sense(frozenset({"felt:energy" if safe else "felt:sick"}), MENU, learn=True)
            brain.feedback(reward, terminal=True)
            if interval:
                brain.advance(MENU, interval, learn=True)
            segment = thirds[min(2, 3 * day // season_days)]
            kind = "safe" if safe else "toxic"
            segment[f"{kind}_seen"] += 1
            segment[f"{kind}_eaten"] += action == "eat"
            segment["net"] += reward
        report.append({"season": season, "safe_species": season % len(foraging.SPECIES),
                       "thirds": thirds, "net": sum(part["net"] for part in thirds),
                       "probe": probe(brain, season, seed + 3000 + season),
                       "probe_context_cleared": probe(brain, season, seed + 3000 + season,
                                                      clear_context=True)})
    first, returns = report[:3], report[3:6]
    return {
        "seed": seed, "condition": condition, "season_days": season_days, "felt": felt,
        "seasons": report,
        "net": sum(season["net"] for season in report),
        "early_net_first_exposure": sum(season["thirds"][0]["net"] for season in first),
        "early_net_on_return": sum(season["thirds"][0]["net"] for season in returns),
        "random_policy_expected_net": -seasons * season_days / 6,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 47, 59, 61, 67])
    parser.add_argument("--conditions", nargs="+", choices=tuple(CONDITIONS), default=("full", "full-fast"))
    parser.add_argument("--season-days", type=int, default=60)
    parser.add_argument("--felt", action="store_true")
    args = parser.parse_args()
    for seed in args.seeds:
        for condition in args.conditions:
            print(json.dumps(run(seed, condition, season_days=args.season_days, felt=args.felt)), flush=True)


if __name__ == "__main__":
    main()
