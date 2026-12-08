"""Compare recurrent shared relays on delayed doors with query-time ablations."""

import argparse
from json import dumps
from time import perf_counter
import tracemalloc

from brain.options import CONTEXT_MODES
from experiments.fixed_lifetime import CHANNELS, MAX_NODES, MENUS
from experiments.fixed_sensory_budget import FixedSensoryBrain
from experiments.games.context_doors import play_shared


def run(seed, mode, rounds):
    if rounds < 1:
        raise ValueError("rounds must be positive")
    results = {}
    for recurrent in (False, True):
        tracemalloc.start()
        started = perf_counter()
        brain = FixedSensoryBrain(MENUS, seed + 1000, channels=CHANNELS, plasticity="aversive",
                                  exploration="leaky-homeostatic", context_mode=mode,
                                  recurrent_context=recurrent)
        nodes = len(brain.research.nodes)
        report = play_shared(seed + 14000, False, brain=brain, practice_rounds=rounds,
                             reversal_rounds=max(1, rounds // 3), ablate_context=True)
        if len(brain.research.nodes) != nodes or nodes > MAX_NODES:
            raise AssertionError("the fixed-size lattice changed")
        elapsed = perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        results["recurrent" if recurrent else "baseline"] = {
            "nodes": nodes, "report": report, "seconds": round(elapsed, 2),
            "peak_mib": round(peak / 2**20, 2),
        }
    return {"seed": seed, "mode": mode, "rounds": rounds, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=(17, 29, 47))
    parser.add_argument("--modes", nargs="+", choices=CONTEXT_MODES, default=("off", "full"))
    parser.add_argument("--rounds", type=int, default=48)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    for seed in args.seeds:
        for mode in args.modes:
            print(dumps(run(seed, mode, args.rounds)), flush=True)


if __name__ == "__main__":
    main()
