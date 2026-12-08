"""Foraging under unannounced seasonal rule changes, with savings on return.

The safe species changes with an unannounced season and the seasons cycle, so
seasons 3-5 revisit the rules of seasons 0-2. The environment supplies only
raw observations, the eat/ignore menu, the outcome and elapsed time. It never
announces the season, resets the learner or forces consolidation. With
``felt=True`` it also presents the observed bodily consequence of eating as a
raw sensory event. With ``cue_reliability`` each observation also carries
three raw seasonal clues: light level, flowering stage and day length. Each
independently shows the season's value with that probability, otherwise a
random value of the same kind. The environment never says what the clues mean
or which species is safe. Frozen probes run on clones and are never fed back.
"""

import argparse
from copy import deepcopy
import json
from random import Random

from brain import create_brain
from brain.diagnostics import size
from brain.options import INTEGRATED_OPTIONS, PREVIOUS_DEFAULTS
from experiments.games import foraging

MENU = foraging.FORAGE_ACTIONS
SEASON_CLUES = {
    "light": ("dim", "medium", "bright"),
    "flowers": ("none", "blooming", "seeding"),
    "daylength": ("short", "medium", "long"),
}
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
    "full-fast10-broad": (FULL, {"reward_fast_gain": 10.0, "exploration": "broad"}),
    "full-fast10-action-recency": (FULL, {
        "reward_fast_gain": 10.0, "exploration": "action-recency",
    }),
    "full-fast10-sensory-action-recency": (FULL, {
        "reward_fast_gain": 10.0, "exploration": "sensory-action-recency",
    }),
    "full-fast10-sensory-action-recency-gain15": (FULL, {
        "reward_fast_gain": 10.0, "exploration": "sensory-action-recency",
        "action_recency_gain": 1.5,
    }),
    "full-fast10-sensory-action-recency-gain125": (FULL, {
        "reward_fast_gain": 10.0, "exploration": "sensory-action-recency",
        "action_recency_gain": 1.25,
    }),
    "full-fast10-sensory-action-recency-short": (FULL, {
        "reward_fast_gain": 10.0, "exploration": "sensory-action-recency",
        "action_recency_gain": 1.25, "action_recency_decay": 0.5,
    }),
    "full-fast10-sensory-action-recency-medium": (FULL, {
        "reward_fast_gain": 10.0, "exploration": "sensory-action-recency",
        "action_recency_gain": 1.25, "action_recency_decay": 0.7,
    }),
    "full-fast10-sensory-action-recency-long": (FULL, {
        "reward_fast_gain": 10.0, "exploration": "sensory-action-recency",
        "action_recency_gain": 1.25, "action_recency_decay": 0.97,
    }),
    "full-fast10-sensory-action-recency-short-high": (FULL, {
        "reward_fast_gain": 10.0, "exploration": "sensory-action-recency",
        "action_recency_gain": 1.75, "action_recency_decay": 0.5,
    }),
    "full-fast10-sensory-action-recency-long-high": (FULL, {
        "reward_fast_gain": 10.0, "exploration": "sensory-action-recency",
        "action_recency_gain": 1.75, "action_recency_decay": 0.97,
    }),
    "full-fast10-sensory-action-recency-long-low": (FULL, {
        "reward_fast_gain": 10.0, "exploration": "sensory-action-recency",
        "action_recency_gain": 0.75, "action_recency_decay": 0.97,
    }),
    "full-fast10-local-homeostatic": (FULL, {"reward_fast_gain": 10.0, "exploration": "local-homeostatic"}),
    "full-fast10-leaky-homeostatic": (FULL, {"reward_fast_gain": 10.0, "exploration": "leaky-homeostatic"}),
    "full-conjunctions": (FULL, {"conjunctions": True}),
    "full-fast10-conjunctions": (FULL, {"reward_fast_gain": 10.0, "conjunctions": True}),
    "full-fast10-conjunctions-attention": (FULL, {"reward_fast_gain": 10.0, "conjunctions": True,
                                                   "reward_attention": True}),
    "full-fast10-conjunctions-consolidation": (FULL, {"reward_fast_gain": 10.0, "conjunctions": True,
                                                       "conjunction_fast_consolidation": 0.1}),
    "full-fast10-conjunctions-attention-consolidation": (FULL, {
        "reward_fast_gain": 10.0, "conjunctions": True, "reward_attention": True,
        "conjunction_fast_consolidation": 0.1}),
    "full-integrated": (FULL, INTEGRATED_OPTIONS),
    "full-volatile-fast10": (FULL, {"reward_fast_gain": 10.0, "reward_fast_volatility": True}),
    "full-volatile-fast10-leaky-homeostatic": (FULL, {"reward_fast_gain": 10.0, "reward_fast_volatility": True,
                                                       "exploration": "leaky-homeostatic"}),
}


def observation(species, world, *, sites=range(8), season=None, cue_reliability=None):
    features = foraging.SPECIES[species] | {f"weather:{world.randrange(6)}", f"site:{world.choice(sites)}"}
    if cue_reliability is not None:
        for kind, values in SEASON_CLUES.items():
            value = values[season % 3] if world.random() < cue_reliability else world.choice(values)
            features |= {f"{kind}:{value}"}
    return features


def probe(brain, season, seed, *, clear_context=False, cue_reliability=None):
    """Read-only frozen panel on held-out sites; reports eating of safe and toxic cues."""
    clone = deepcopy(brain)
    if clear_context:
        clone.ablate_context()
    clone.rng.seed(seed)
    world = Random(seed)
    safe = toxic = 0
    for species in range(len(foraging.SPECIES)):
        for _ in range(4):
            action = clone.choose(observation(species, world, sites=range(16, 20), season=season,
                                              cue_reliability=cue_reliability), MENU, learn=False)
            if species == season % len(foraging.SPECIES):
                safe += action == "eat"
            else:
                toxic += action == "eat"
    return {"safe_eaten": safe, "safe_cues": 4, "toxic_eaten": toxic, "toxic_cues": 8}


def _segment():
    return {
        "safe_eaten": 0, "safe_seen": 0, "toxic_eaten": 0, "toxic_seen": 0, "net": 0,
        "exploratory": 0,
    }


def run(seed, condition="full", *, season_days=60, seasons=6, felt=False, interval=0, cue_reliability=None):
    systems, options = CONDITIONS[condition]
    if condition != "full-integrated":
        # Named conditions are defined relative to the pre-integration defaults.
        options = {**PREVIOUS_DEFAULTS, **options} if "reward" in systems else options
    brain = create_brain((MENU,), seed, systems=systems, **options)
    world = Random(seed + 107)
    report = []
    for season in range(seasons):
        thirds = [_segment() for _ in range(3)]
        first_safe_eat = None
        cost_before_first_safe_eat = 0
        season_net = 0
        for day in range(season_days):
            species = world.randrange(len(foraging.SPECIES))
            action = brain.choose(observation(species, world, season=season, cue_reliability=cue_reliability),
                                  MENU, learn=True)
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
            segment["exploratory"] += brain.last_exploratory
            if safe and action == "eat" and first_safe_eat is None:
                first_safe_eat = day + 1
                cost_before_first_safe_eat = season_net
            season_net += reward
        report.append({"season": season, "safe_species": season % len(foraging.SPECIES),
                       "thirds": thirds, "net": sum(part["net"] for part in thirds),
                       "first_safe_eat": first_safe_eat,
                       "cost_before_first_safe_eat": (
                           cost_before_first_safe_eat if first_safe_eat is not None else season_net
                       ),
                       "exploratory": sum(part["exploratory"] for part in thirds),
                       "probe": probe(brain, season, seed + 3000 + season, cue_reliability=cue_reliability),
                       "probe_context_cleared": probe(brain, season, seed + 3000 + season,
                                                      clear_context=True, cue_reliability=cue_reliability)})
    first, returns, second_returns = report[:3], report[3:6], report[6:9]
    return {
        "seed": seed, "condition": condition, "season_days": season_days, "felt": felt,
        "cue_reliability": cue_reliability,
        "seasons": report,
        "net": sum(season["net"] for season in report),
        "early_net_first_exposure": sum(season["thirds"][0]["net"] for season in first),
        "early_net_on_return": sum(season["thirds"][0]["net"] for season in returns),
        "early_net_on_second_return": (sum(season["thirds"][0]["net"] for season in second_returns)
                                       if second_returns else None),
        "random_policy_expected_net": -seasons * season_days / 6,
        "conjunction_cells": len(brain.research.state.conjunction_cells),
        "neurons": size(brain)[0],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 47, 59, 61, 67])
    parser.add_argument("--conditions", nargs="+", choices=tuple(CONDITIONS), default=("full", "full-fast"))
    parser.add_argument("--season-days", type=int, default=60)
    parser.add_argument("--felt", action="store_true")
    parser.add_argument("--cue-reliability", type=float, default=None)
    parser.add_argument("--seasons", type=int, default=6)
    args = parser.parse_args()
    if args.cue_reliability is not None and not 0 <= args.cue_reliability <= 1:
        parser.error("--cue-reliability must be in [0, 1]")
    for seed in args.seeds:
        for condition in args.conditions:
            print(json.dumps(run(seed, condition, season_days=args.season_days, felt=args.felt,
                                 cue_reliability=args.cue_reliability, seasons=args.seasons)), flush=True)


if __name__ == "__main__":
    main()
