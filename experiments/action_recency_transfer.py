"""Transfer action-recency settings to the independent signaling game."""

import argparse
import json

from brain import create_brain
from brain.options import PREVIOUS_DEFAULTS
from experiments.games import signaling
from experiments.games.signaling import CHIRPS
from experiments.seasonal_foraging import CONDITIONS

SEEDS = (229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281, 283)
CONDITION_NAMES = (
    "full-fast10",
    "full-fast10-broad",
    "full-fast10-action-recency",
    "full-fast10-sensory-action-recency-gain125",
    "full-fast10-sensory-action-recency-long-high",
)


def run(seed, condition, scene_mode="varied", action_count=3, split_streams=False):
    systems, options = CONDITIONS[condition]
    if "reward" in systems:
        options = {**PREVIOUS_DEFAULTS, **options}
    actions = CHIRPS if action_count == 3 and not split_streams else signaling.action_spec(seed, action_count)[0]
    brain = create_brain((actions,), seed + 1000, systems=systems, **options)
    result = signaling.play_shared(seed, False, brain=brain, trials=144, sleep_every=0,
                                   scene_mode=scene_mode, action_count=action_count,
                                   split_streams=split_streams, actions=actions)
    phase_nets = [2 * phase["food"] - phase["trials"] for phase in result["training"]]
    return {
        "kind": "action_recency_transfer",
        "seed": seed,
        "condition": condition,
        "scene_mode": scene_mode,
        "action_count": action_count,
        "sleep_every": 0,
        "training": result["training"],
        "phase_net": phase_nets,
        "net_utility": sum(phase_nets),
        "non_greedy_fraction": sum(phase["exploratory"] for phase in result["training"]) / 288,
        "before": dict(result["before"]),
        "random": dict(result["random"]),
        "trained": dict(result["trained"]),
        "switched": dict(result["switched"]),
        "adapted": dict(result["adapted"]),
        "retained": dict(result["retained"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--conditions", nargs="+", choices=CONDITION_NAMES, default=CONDITION_NAMES)
    parser.add_argument("--scene-modes", nargs="+", choices=("varied", "repeated"), default=("varied",))
    parser.add_argument("--action-counts", nargs="+", type=int, choices=(2, 3), default=(3,))
    parser.add_argument("--split-streams", action="store_true")
    args = parser.parse_args()
    for seed in args.seeds:
        for scene_mode in args.scene_modes:
            for action_count in args.action_counts:
                for condition in args.conditions:
                    print(json.dumps(run(seed, condition, scene_mode, action_count,
                                         split_streams=args.split_streams)), flush=True)


if __name__ == "__main__":
    main()
