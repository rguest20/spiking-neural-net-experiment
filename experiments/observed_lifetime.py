"""Present demonstrations from three games to one growing shared brain."""

import argparse
from collections.abc import Callable
from contextlib import nullcontext
from json import dumps
from pathlib import Path
from time import perf_counter
import tracemalloc

from brain import create_brain
from brain.options import CONTEXT_MODES
from experiments.context_fixed_budget import weights
from experiments.games import dungeon, foraging, inspection
from experiments.games.demonstrations import (
    COURTYARD, DUNGEON_DEMOS, HALLWAY, frozen_dungeon_shared,
    play_dungeon_observation_shared, play_foraging_observation_shared, play_inspection_observation_shared,
)


MENUS = (foraging.FORAGE_ACTIONS, dungeon.ACTIONS, inspection.INSPECTION_ACTIONS, inspection.KEYS)
ORDERS = ("foraging-first", "dungeon-first")


def run(seed, mode, order, *, foraging_repeats=30, dungeon_repeats=6, inspection_repetitions=12,
        diagnostics: Callable[[dict], None] | None = None):
    if order not in ORDERS:
        raise ValueError(f"unknown observation order {order!r}")
    if min(foraging_repeats, dungeon_repeats, inspection_repetitions) < 1:
        raise ValueError("all observation budgets must be positive")
    tracemalloc.start()
    started = perf_counter()
    brain = create_brain(MENUS, seed + 1000, plasticity="aversive", context_mode=mode,
                         recurrent_context=True)
    nodes = len(brain.research.nodes)
    initial = weights(brain)
    world = inspection.PlaqueWorld(seed + 200)
    world.visits(inspection_repetitions, (False, True))
    probes = world.visits(8, (False, True))

    def collector(phase, probe):
        if diagnostics is None:
            return None
        return lambda record: diagnostics({"seed": seed, "mode": mode, "order": order,
                                           "phase": phase, "probe": probe, **record})

    def snapshot(phase):
        return {
            "foraging": foraging.frozen_shared(brain, seed % len(foraging.SPECIES), seed + 2000,
                                                diagnostics=collector(phase, "foraging")),
            "dungeon_courtyard": frozen_dungeon_shared(brain, COURTYARD, seed + 100,
                                                       diagnostics=collector(phase, "dungeon_courtyard")),
            "dungeon_hallway": frozen_dungeon_shared(brain, HALLWAY, seed + 100,
                                                     diagnostics=collector(phase, "dungeon_hallway")),
            "inspection": inspection.frozen_shared(world, brain, probes, seed + 2200,
                                                   diagnostics=collector(phase, "inspection")),
            "inspection_no_sigil": inspection.frozen_shared(world, brain, probes, seed + 2200,
                                                            ablate_sigil=True,
                                                            diagnostics=collector(phase, "inspection_no_sigil")),
        }

    phases = ("foraging", "dungeon", "inspection") if order == "foraging-first" else (
        "dungeon", "foraging", "inspection"
    )
    snapshots = {"before": snapshot("before")}
    training = {}
    for phase in phases:
        if phase == "foraging":
            report = play_foraging_observation_shared(seed, brain=brain, repeats=foraging_repeats)
            training[phase] = {key: report[key] for key in ("demonstrations", "meals", "toxic_meals")}
        elif phase == "dungeon":
            report = play_dungeon_observation_shared(
                seed + 100, DUNGEON_DEMOS["Full route"], brain=brain, repeats=dungeon_repeats,
                diagnostics=collector(phase, "dungeon_training"))
            training[phase] = {key: report[key] for key in ("observed_actions", "successful_clips")}
        else:
            report = play_inspection_observation_shared(seed + 200, brain=brain,
                                                        repetitions=inspection_repetitions)
            training[phase] = {key: report[key] for key in ("demonstrations", "opened", "looked")}
        snapshots[phase] = snapshot(phase)

    learned = weights(brain)
    changed = sum(initial.get(edge) != learned.get(edge) for edge in initial.keys() | learned.keys())
    elapsed = perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {"seed": seed, "mode": mode, "order": order, "initial_nodes": nodes,
            "nodes": len(brain.research.nodes), "training": training,
            "snapshots": snapshots, "changed_weights": changed,
            "seconds": round(elapsed, 2), "peak_mib": round(peak / 2**20, 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=(17, 29, 47))
    parser.add_argument("--modes", nargs="+", choices=CONTEXT_MODES, default=("off",))
    parser.add_argument("--orders", nargs="+", choices=ORDERS, default=ORDERS)
    parser.add_argument("--diagnostics", type=Path, help="write frozen-probe traces as JSONL (new file only)")
    args = parser.parse_args()
    output = args.diagnostics.open("x", encoding="utf-8") if args.diagnostics else nullcontext(None)
    with output as trace:
        def record(entry):
            print(dumps(entry), file=trace, flush=True)

        for seed in args.seeds:
            for mode in args.modes:
                for order in args.orders:
                    print(dumps(run(seed, mode, order, diagnostics=record if trace else None)), flush=True)


if __name__ == "__main__":
    main()
