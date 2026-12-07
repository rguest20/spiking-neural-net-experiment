"""Measure CPU simulation cost; sensory growth uses ordinary observations."""

import argparse
import json
import time
import tracemalloc

from brain import SpikingBrain
from brain.developing import SYSTEMS


MENU = ("left", "right")


def measure(features: int, ticks: int, condition: str, seed: int = 17) -> dict:
    if features < 1 or ticks < 1 or condition not in ("baseline", "full"):
        raise ValueError("positive features/ticks and baseline/full condition are required")
    tracemalloc.start()
    started = time.perf_counter()
    brain = SpikingBrain((MENU,), seed, associative=True,
                         systems=SYSTEMS if condition == "full" else ())
    for first in range(0, features, 16):
        brain.sense(frozenset(f"raw:{index}" for index in range(first, min(features, first + 16))),
                    MENU, learn=True)
    growth_seconds = time.perf_counter() - started
    allocated, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    started = time.perf_counter()
    for tick in range(ticks):
        if tick % 16 == 0:
            brain.sense(frozenset({f"raw:{tick % features}"}), MENU, learn=True)
        else:
            brain.advance(MENU, 1, learn=True)
    elapsed = time.perf_counter() - started
    neural_ticks = ticks + (ticks + 15) // 16
    started = time.perf_counter()
    brain.advance(MENU, ticks, learn=True)
    idle_seconds = time.perf_counter() - started
    prediction = getattr(brain.lattice, "prediction", None)
    return {
        "condition": condition, "seed": seed, "features": features,
        "neurons": len(brain.lattice.nodes),
        "synapses": sum(len(node.links) for node in brain.lattice.nodes.values()),
        "growth_seconds_instrumented": growth_seconds,
        "allocated_python_mib": allocated / 1024 ** 2,
        "peak_python_mib": peak / 1024 ** 2,
        "learning_ticks": neural_ticks, "simulation_seconds": elapsed,
        "ticks_per_second": neural_ticks / elapsed,
        "idle_ticks": ticks, "idle_seconds": idle_seconds,
        "idle_ticks_per_second": ticks / idle_seconds,
        "internal_replay_ticks": prediction.replay_ticks if prediction is not None else 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", nargs="+", type=int, default=[32, 128, 512, 2048])
    parser.add_argument("--ticks", type=int, default=256)
    parser.add_argument("--conditions", nargs="+", choices=("baseline", "full"),
                        default=["baseline", "full"])
    args = parser.parse_args()
    if args.ticks < 1 or any(size < 1 for size in args.features):
        parser.error("features and ticks must be positive")
    for condition in args.conditions:
        for size in args.features:
            print(json.dumps(measure(size, args.ticks, condition)), flush=True)


if __name__ == "__main__":
    main()
