"""Probe several environments on one fixed-size hashed-sensory lattice."""

import argparse
from copy import deepcopy
from json import dumps
from random import Random
from time import perf_counter
import tracemalloc

from brain.options import CONTEXT_MODES
from experiments.fixed_sensory_budget import FixedSensoryBrain
from experiments.games import context_doors, dungeon, foraging, inspection, signaling
from rule_crossing.neural import channels, play
from rule_crossing.simulator import Crossing, GATES


MENUS = (GATES, foraging.FORAGE_ACTIONS, signaling.CHIRPS, dungeon.ACTIONS,
         inspection.INSPECTION_ACTIONS, inspection.KEYS)
# Preserve the original sensory/motor allocation and count the new fixed monitor
# for each group explicitly; the encoder and all experience streams stay unchanged.
SENSORY_MOTOR_NODES = 424
MAX_NODES = SENSORY_MOTOR_NODES + len(MENUS)
CHANNELS = (SENSORY_MOTOR_NODES - sum(map(len, MENUS))) // 2 - 1


def crossing_score(brain, seed, *, random_policy=False):
    world = Crossing(1, "single", seed)
    _, held_out = world.parties()
    probe = deepcopy(brain)
    probe.rng.seed(seed + 5001)
    policy = Random(seed + 5002)
    hits = 0
    for party in held_out:
        cue = frozenset(channels(party))
        action = policy.choice(GATES) if random_policy else probe.choose(cue, GATES, learn=False)
        hits += action is not None and world.attempt(party, action)
    return hits, len(held_out)


def run(seed, mode, crossing_trials, signal_trials, dungeon_episodes, inspection_repetitions, door_rounds=48,
        *, recurrent_context=False):
    if min(crossing_trials, signal_trials, dungeon_episodes, inspection_repetitions, door_rounds) < 1:
        raise ValueError("all budgets must be positive")
    tracemalloc.start()
    start = perf_counter()
    brain = FixedSensoryBrain(MENUS, seed + 1000, channels=CHANNELS, plasticity="aversive",
                              exploration="leaky-homeostatic", context_mode=mode,
                              recurrent_context=recurrent_context)
    nodes = len(brain.research.nodes)
    if nodes > MAX_NODES:
        raise AssertionError("initial lattice exceeds the fixed budget")
    crossing = {"before": crossing_score(brain, seed),
                "random": crossing_score(brain, seed, random_policy=True)}
    play(Crossing(1, "single", seed), seed, episodes=crossing_trials, brain=brain)
    crossing["trained"] = crossing_score(brain, seed)
    forage_seed = seed + 10000
    forage = foraging.play_shared(forage_seed, False, brain=brain)
    crossing["after_foraging"] = crossing_score(brain, seed)
    signal_seed = seed + 11000
    signal = signaling.play_shared(signal_seed, False, brain=brain, trials=signal_trials)
    crossing["after_signaling"] = crossing_score(brain, seed)
    forage_after_signal = foraging.frozen_shared(brain, 5, forage_seed + 3000)
    dungeon_seed = seed + 12000
    dungeon_report = dungeon.play_shared(dungeon_seed, False, brain=brain, episodes=dungeon_episodes)
    crossing["after_dungeon"] = crossing_score(brain, seed)
    inspection_report = inspection.play_shared(
        seed + 13000, False, brain=brain, key_repetitions=max(1, inspection_repetitions // 2),
        inspection_repetitions=inspection_repetitions)
    crossing["after_inspection"] = crossing_score(brain, seed)
    forage_after_inspection = foraging.frozen_shared(brain, 5, forage_seed + 3000)
    original = dict(zip(Random(signal_seed).sample(signaling.CHIRPS, 3), (*signaling.LIGHTS, "none"), strict=True))
    revised = {chirp: signaling.LIGHTS[1 - signaling.LIGHTS.index(lever)] if lever in signaling.LIGHTS else lever
               for chirp, lever in original.items()}
    signal_after_inspection = signaling.frozen_shared(brain, revised, signal_seed + 3000)
    dungeon_after_inspection = dungeon.frozen_shared(brain, dungeon_seed + 3000, "red")
    doors = context_doors.play_shared(seed + 14000, False, brain=brain, practice_rounds=door_rounds,
                                      reversal_rounds=max(1, door_rounds // 3))
    crossing["after_doors"] = crossing_score(brain, seed)
    forage_after_doors = foraging.frozen_shared(brain, 5, forage_seed + 3000)
    signal_after_doors = signaling.frozen_shared(brain, revised, signal_seed + 3000)
    dungeon_after_doors = dungeon.frozen_shared(brain, dungeon_seed + 3000, "red")
    if len(brain.research.nodes) != nodes:
        raise AssertionError("the fixed-size lattice grew during the lifetime")
    elapsed = perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "seed": seed, "mode": mode, "recurrent_context": recurrent_context, "nodes": nodes, "channels": CHANNELS,
        "crossing": crossing, "foraging": forage, "foraging_after_signaling": forage_after_signal,
        "foraging_after_inspection": forage_after_inspection, "signaling": signal,
        "signaling_after_inspection": signal_after_inspection, "dungeon": dungeon_report,
        "dungeon_after_inspection": dungeon_after_inspection, "inspection": inspection_report,
        "doors": doors, "foraging_after_doors": forage_after_doors,
        "signaling_after_doors": signal_after_doors, "dungeon_after_doors": dungeon_after_doors,
        "seconds": round(elapsed, 2), "peak_mib": round(peak / 2**20, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=(17, 29, 47))
    parser.add_argument("--modes", nargs="+", choices=CONTEXT_MODES, default=("off", "full"))
    parser.add_argument("--crossing-trials", type=int, default=1000)
    parser.add_argument("--signal-trials", type=int, default=144)
    parser.add_argument("--dungeon-episodes", type=int, default=256)
    parser.add_argument("--inspection-repetitions", type=int, default=24)
    parser.add_argument("--door-rounds", type=int, default=48)
    parser.add_argument("--recurrent-context", action="store_true",
                        help="enable experimental learned recurrent sensory relays")
    args = parser.parse_args()
    if min(args.crossing_trials, args.signal_trials, args.dungeon_episodes,
           args.inspection_repetitions, args.door_rounds) < 1:
        parser.error("all training budgets must be positive")
    for seed in args.seeds:
        for mode in args.modes:
            print(dumps(run(seed, mode, args.crossing_trials, args.signal_trials,
                            args.dungeon_episodes, args.inspection_repetitions, args.door_rounds,
                            recurrent_context=args.recurrent_context)), flush=True)


if __name__ == "__main__":
    main()
