"""Run protected threshold plasticity against matched spiking benchmarks."""

import argparse
import json
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from random import Random
from time import perf_counter

from brain import SpikingBrain

from . import sensorimotor_corridor as corridor
from .games import coordination_retention as rooms
from .games import delayed_coordination
from .games import temporal_context as temporal
from .games.playground import Config
from .games.playground_report import game
from .intrinsic_plasticity import BENCHMARKS as PILOT
from .intrinsic_plasticity import MeasuredLattice, TREATMENTS


def receptive_lattice(brain, seed, treatment):
    lattice = MeasuredLattice(brain.lattice, seed, treatment, sleep_on_reset=False, track_paths=False)
    brain.lattice = lattice
    for controller in brain.controllers.values():
        controller.lattice = lattice
    return lattice


def count(correct, trials):
    return {"correct": correct, "trials": trials}


def telemetry(lattice):
    factors = lattice.thresholds()
    fixed = [p for p, node in lattice.nodes.items() if node.fixed_infrastructure]
    if any(factors[p] != 1 or lattice.initial[p] != lattice.original[p] for p in fixed):
        raise AssertionError("fixed infrastructure thresholds changed")
    return {"nodes": len(lattice.nodes), "fixed": len(fixed), "eligible": len(lattice.intrinsic_positions),
            "changed": sum(factor != 1 for factor in factors.values()),
            "intrinsic_updates": lattice.work["intrinsic_updates"],
            "active_nodes": len(lattice.spike_counts), "ticks": lattice.work["ticks"],
            "transmissions": lattice.work["synaptic_transmissions"],
            "sleep_seconds": lattice.sleep_seconds}


def context(seed, budget, treatment):
    brain = SpikingBrain((temporal.MENU,), seed, plasticity="aversive",
                         exploration="leaky-homeostatic", recurrent_context=True)
    lattice = receptive_lattice(brain, seed, treatment)
    rng = Random(seed + 1)
    probe_seed = seed + 100
    probe = partial(temporal.evaluate, brain, probe_seed, clutter=2, variable_gap=True)
    scores = {"untrained": temporal.summarize(probe())}
    for history in temporal.BASE_HISTORIES:
        for start in range(0, budget, 16):
            lattice.train(partial(temporal.train, brain, rng, min(16, budget - start),
                                  histories=(history,), clutter=2, variable_gap=True))
        scores[history] = temporal.summarize(probe(histories=(history,)))
    scores["both_histories"] = temporal.summarize(probe())
    scores["state_cleared"] = temporal.summarize(probe(reset_before_query=True))
    if treatment != "baseline":
        scores["controls"] = lattice.controls(lambda: temporal.summarize(probe()), seed + 901)
    return scores, (lattice,)


def cooperative(seed, budget, treatment, *, train_delay=None):
    config = Config(exploration="leaky-homeostatic", plasticity="aversive")
    sim = game(seed, config)
    choose = (rooms.immediate_actions if train_delay is None else
              delayed_coordination.train_delayed_actions(sim.agents, train_delay))
    lattices = tuple(receptive_lattice(brain, seed * 2 + index, treatment)
                     for index, brain in enumerate(sim.agents))
    layout = "distinct"
    probe_seed = seed + 10_000
    main = rooms.probe_scenes(probe_seed, 12, room_cues=layout)
    annex = rooms.probe_scenes(probe_seed, 12, annex=True, room_cues=layout)

    def probe(panel, *, channel="normal", mapping=rooms.ORIGINAL):
        outcomes, _ = rooms.evaluate(sim.agents, config, panel, probe_seed, channel=channel, mapping=mapping)
        return count(sum(all(pair) for pair in outcomes), len(panel))

    def train(start, total, rng, *, phase="original"):
        for index in range(start, start + total, 16):
            with ExitStack() as stack:
                for lattice in lattices:
                    stack.enter_context(lattice.training_phase())
                rooms.practice(sim, rng, index, min(16, start + total - index), sleep_every=16,
                               phase=phase, room_cues=layout, choose_actions=choose)

    def delayed_panel(panel, mapping):
        comparisons = delayed_coordination.delayed_probes(
            sim.agents, config, panel, probe_seed, (12, 101), mapping=mapping,
        )
        return {delay: {mode: count(sum(cell["joint"] for cell in split.values()), len(panel))
                        for mode, split in variants.items() if mode in ("recurrent", "activity_reset")}
                for delay, variants in comparisons["delays"].items()}

    scores = {"untrained": probe(main)}
    train(0, budget, Random(seed + 1_701))
    scores["main_acquired"] = probe(main)
    scores["main_muted"] = probe(main, channel="disconnected")
    scores["main_shuffled"] = probe(main, channel="shuffled")
    if train_delay is not None:
        scores["main_acquired_delayed"] = delayed_panel(main, rooms.ORIGINAL)
    scores["annex_untrained"] = probe(annex, mapping=rooms.ROTATED)
    train(budget, budget, Random(probe_seed + 9_001), phase="blocked")
    scores["return_to_main"] = probe(main)
    scores["annex_acquired"] = probe(annex, mapping=rooms.ROTATED)
    scores["annex_muted"] = probe(annex, mapping=rooms.ROTATED, channel="disconnected")
    if train_delay is not None:
        scores["return_to_main_delayed"] = delayed_panel(main, rooms.ORIGINAL)
        scores["annex_delayed"] = delayed_panel(annex, rooms.ROTATED)
    if treatment != "baseline":
        final = [{p: lattice.nodes[p].threshold for p in lattice.original} for lattice in lattices]
        try:
            for lattice in lattices:
                for p, threshold in lattice.original.items():
                    lattice.nodes[p].threshold = threshold
            scores["restored_main"] = probe(main)
            scores["restored_annex"] = probe(annex, mapping=rooms.ROTATED)
        finally:
            for lattice, previous in zip(lattices, final, strict=True):
                for p, threshold in previous.items():
                    lattice.nodes[p].threshold = threshold
    return scores, lattices








def reversal(seed, budget, treatment):
    brain = corridor.make_brain(seed)
    lattice = receptive_lattice(brain, seed, treatment)
    rng = Random(seed)

    def assess(reversed_signal=False):
        return count(corridor.evaluate(brain, Random(seed), reversed_signal=reversed_signal), corridor.PROBES)

    scores = {"untrained": assess()}
    lattice.train(partial(corridor.train, brain, budget, rng))
    scores["original"] = assess()
    scores["before_retraining"] = assess(True)
    lattice.train(partial(corridor.train, brain, budget, rng, reversed_signal=True))
    scores["after_reversal"] = assess(True)
    return scores, (lattice,)




def pilot(name, seed, budget, treatment):
    scores, lattice = PILOT[name](seed, budget, treatment)
    return scores, (lattice,)


BENCHMARKS = {
    "association": (partial(pilot, "association"), 128),
    "delayed-report": (partial(pilot, "delayed-report"), 512),
    "delayed-matching": (partial(pilot, "delayed-matching"), 2048),
    "temporal-context": (context, 1024),
    "room-and-communication": (cooperative, 4096),
    "delayed-coordination": (partial(cooperative, train_delay=12), 4096),
    "reversal": (reversal, 240),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=BENCHMARKS)
    parser.add_argument("--budget", type=int, help="override the benchmark's training budget or vocabulary size")
    parser.add_argument("--seeds", nargs="+", type=int, default=(17, 19, 23, 59, 61, 67))
    parser.add_argument("--treatments", nargs="+", choices=TREATMENTS, default=TREATMENTS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    experiment, default = BENCHMARKS[args.benchmark]
    budget = default if args.budget is None else args.budget
    if budget < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("use distinct seeds and a positive budget")
    with args.output.open("w", encoding="utf-8") as output:
        for seed in args.seeds:
            for treatment in args.treatments:
                start = perf_counter()
                scores, lattices = experiment(seed, budget, treatment)
                row = {"benchmark": args.benchmark, "seed": seed, "budget": budget, "treatment": treatment,
                       "scores": scores, "lattices": [telemetry(lattice) for lattice in lattices],
                       "wall_seconds": perf_counter() - start}
                output.write(json.dumps(row, separators=(",", ":")) + "\n")
                output.flush()
                print(args.benchmark, seed, treatment, flush=True)


if __name__ == "__main__":
    main()
