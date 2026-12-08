"""Pre-registered action-recency replication and matched switch intervention."""

import argparse
from copy import deepcopy
import json
from random import Random

from brain import create_brain
from experiments.games import foraging
from experiments.seasonal_foraging import CONDITIONS, FULL, MENU, observation, run

SEEDS = (163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223, 227)
REPLICATION_CONDITIONS = (
    "full-fast10",
    "full-fast10-broad",
    "full-fast10-action-recency",
    "full-fast10-sensory-action-recency-gain125",
    "full-fast10-sensory-action-recency-long-high",
)
STATIONARY_CONDITIONS = REPLICATION_CONDITIONS
BRANCH_GAIN = 1.25
BRANCH_DECAY = 0.97


def _play_season(brain, world, season, season_days):
    safe_eaten = toxic_eaten = net = exploratory = 0
    first_safe_eat = None
    cost_before_first_safe_eat = 0
    for day in range(season_days):
        species = world.randrange(len(foraging.SPECIES))
        features = observation(species, world, season=season)
        action = brain.choose(features, MENU, learn=True)
        safe = species == season % len(foraging.SPECIES)
        reward = (1.0 if safe else -1.0) if action == "eat" else 0.0
        brain.feedback(reward, terminal=True)
        if safe and action == "eat":
            safe_eaten += 1
            if first_safe_eat is None:
                first_safe_eat = day + 1
                cost_before_first_safe_eat = net
        elif not safe and action == "eat":
            toxic_eaten += 1
        net += reward
        exploratory += brain.last_exploratory
    return {
        "season": season,
        "safe_eaten": safe_eaten,
        "toxic_eaten": toxic_eaten,
        "net": net,
        "exploratory": exploratory,
        "first_safe_eat": first_safe_eat,
        "cost_before_first_safe_eat": (
            cost_before_first_safe_eat if first_safe_eat is not None else net
        ),
    }


def _branch_summary(brain, world, season_days):
    seasons = [_play_season(brain, world, season, season_days) for season in range(1, 6)]
    trace_values = [link["action_recency"] for link in brain.snapshot()["links"].values()]
    first_switch = seasons[0]
    return {
        "seasons": seasons,
        "post_switch_net": sum(season["net"] for season in seasons),
        "first_switch_net": first_switch["net"],
        "first_safe_eat": first_switch["first_safe_eat"],
        "cost_before_first_safe_eat": first_switch["cost_before_first_safe_eat"],
        "safe_eaten_after_switch": first_switch["safe_eaten"],
        "toxic_eaten_after_switch": first_switch["toxic_eaten"],
        "early_return_net": seasons[2]["net"],
        "non_greedy_fraction": sum(s["exploratory"] for s in seasons) / (5 * season_days),
        "active_trace_contacts": sum(value > 0.0 for value in trace_values),
        "total_trace": sum(trace_values),
    }


def run_switch_branch(seed, *, season_days=60):
    """Branch one warmed brain at the first unannounced seasonal change."""
    systems, options = CONDITIONS["full-fast10"]
    brain = create_brain((MENU,), seed, systems=systems, **options)
    world = Random(seed + 107)
    warmup = _play_season(brain, world, 0, season_days)

    control = deepcopy(brain)
    treatment = deepcopy(brain)
    control_world = deepcopy(world)
    treatment_world = deepcopy(world)
    twins_equal_before_intervention = control.snapshot() == treatment.snapshot()
    decision_rngs_equal = control.research.rng.getstate() == treatment.research.rng.getstate()
    environment_rngs_equal = control_world.getstate() == treatment_world.getstate()
    control_mode = control.research.state.action_recency_mode
    treatment.research.set_action_recency("sensory", gain=BRANCH_GAIN, decay=BRANCH_DECAY)

    control_result = _branch_summary(control, control_world, season_days)
    treatment_result = _branch_summary(treatment, treatment_world, season_days)
    return {
        "kind": "switch_branch",
        "seed": seed,
        "season_days": season_days,
        "warmup": warmup,
        "control_mode_before_branch": control_mode,
        "treatment_mode_after_intervention": treatment.research.state.action_recency_mode,
        "twins_equal_before_intervention": twins_equal_before_intervention,
        "decision_rngs_equal_before_intervention": decision_rngs_equal,
        "environment_rngs_equal_before_intervention": environment_rngs_equal,
        "gain": BRANCH_GAIN,
        "decay": BRANCH_DECAY,
        "control": control_result,
        "treatment": treatment_result,
        "net_difference": treatment_result["post_switch_net"] - control_result["post_switch_net"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--season-days", type=int, default=60)
    parser.add_argument("--mode", choices=("all", "replication", "branch"), default="all")
    args = parser.parse_args()

    if args.mode in ("all", "replication"):
        for seed in args.seeds:
            for condition in REPLICATION_CONDITIONS:
                print(json.dumps({
                    "kind": "cycling_replication",
                    **run(seed, condition, season_days=args.season_days, seasons=6),
                }), flush=True)
            for condition in STATIONARY_CONDITIONS:
                print(json.dumps({
                    "kind": "stationary_replication",
                    **run(seed, condition, season_days=args.season_days, seasons=1),
                }), flush=True)

    if args.mode in ("all", "branch"):
        for seed in args.seeds:
            print(json.dumps(run_switch_branch(seed, season_days=args.season_days)), flush=True)


if __name__ == "__main__":
    main()
