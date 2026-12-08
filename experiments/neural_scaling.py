"""Measure CPU simulation cost; sensory growth uses ordinary observations.

The Python reference and the Rust engine run the same workload (``--engine``).
"""

import argparse
import json
import resource
import sys
import time
import tracemalloc

from brain import SpikingBrain
from brain.developing import SYSTEMS
from brain.diagnostics import size
from brain.engine import RustSpikingBrain


MENU = ("left", "right")


def _max_rss_mib() -> float:
    # ru_maxrss is bytes on macOS and kibibytes on Linux.
    scale = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale / 1024 ** 2


def measure(features: int, ticks: int, condition: str, seed: int = 17, engine: str = "python") -> dict:
    if features < 1 or ticks < 1 or condition not in ("baseline", "full") or engine not in ("python", "rust"):
        raise ValueError("positive features/ticks, baseline/full condition and python/rust engine are required")
    tracemalloc.start()
    rss_before = _max_rss_mib()
    started = time.perf_counter()
    factory = SpikingBrain if engine == "python" else RustSpikingBrain
    brain = factory((MENU,), seed, associative=True, systems=SYSTEMS if condition == "full" else ())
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
    if engine == "python":
        prediction = getattr(brain.lattice, "prediction", None)
        replay_ticks = prediction.replay_ticks if prediction is not None else 0
    else:
        replay_ticks = brain.counters()["replay_ticks"]
    neurons, synapses = size(brain)
    return {
        "engine": engine, "condition": condition, "seed": seed, "features": features,
        "neurons": neurons, "synapses": synapses,
        "growth_seconds_instrumented": growth_seconds,
        "allocated_python_mib": allocated / 1024 ** 2,
        "peak_python_mib": peak / 1024 ** 2,
        "learning_ticks": neural_ticks, "simulation_seconds": elapsed,
        "ticks_per_second": neural_ticks / elapsed,
        "idle_ticks": ticks, "idle_seconds": idle_seconds,
        "idle_ticks_per_second": ticks / idle_seconds,
        "internal_replay_ticks": replay_ticks,
        # Process-wide high-water mark; Rust allocations are invisible to tracemalloc.
        "max_rss_growth_mib": _max_rss_mib() - rss_before,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", nargs="+", type=int, default=[32, 128, 512, 2048])
    parser.add_argument("--ticks", type=int, default=256)
    parser.add_argument("--conditions", nargs="+", choices=("baseline", "full"),
                        default=["baseline", "full"])
    parser.add_argument("--engine", choices=("python", "rust"), default="python")
    args = parser.parse_args()
    if args.ticks < 1 or any(value < 1 for value in args.features):
        parser.error("features and ticks must be positive")
    for condition in args.conditions:
        for features in args.features:
            print(json.dumps(measure(features, args.ticks, condition, engine=args.engine)), flush=True)


if __name__ == "__main__":
    main()
