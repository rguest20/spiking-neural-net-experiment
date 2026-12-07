"""Run protected threshold plasticity against matched spiking benchmarks."""

import argparse
import json
from contextlib import ExitStack
from copy import deepcopy
from functools import partial
from pathlib import Path
from random import Random
from time import perf_counter

from brain.cooperative import CooperativeBrain
from brain.temporal_context import TemporalReservoir

from . import integrated_brain, scale_associations, selective_memory
from . import sensorimotor_corridor as corridor
from . import sensorimotor_detour as detour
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
    brain = CooperativeBrain((temporal.MENU,), seed, plasticity="aversive", exploration="leaky-homeostatic")
    reservoir = TemporalReservoir.attach(brain, temporal.MENU, seed ^ 0x314159)
    lattice = receptive_lattice(brain, seed, treatment)
    rng = Random(seed + 1)
    probe_seed = seed + 100
    probe = partial(temporal.evaluate, brain, reservoir, probe_seed, clutter=2, variable_gap=True)
    scores = {"untrained": temporal.summarize(probe())}
    for history in temporal.BASE_HISTORIES:
        for start in range(0, budget, 16):
            lattice.train(partial(temporal.train, brain, reservoir, rng, min(16, budget - start),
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
    choose = rooms.immediate_actions if train_delay is None else delayed_coordination.train_delayed_actions(
        sim.agents, train_delay,
    )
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
                        for mode, split in variants.items() if mode in ("intact", "cut", "no_read")}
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


def sign_retention(seed, budget, treatment, *, vary_only=None):
    captured = []
    restorations = {}

    def setup(base):
        if vary_only is not None:
            for position, node in base.nodes.items():
                if vary_only == "motors":
                    node.fixed_infrastructure = position not in integrated_brain.MOTOR
                elif position in integrated_brain.MOTOR:
                    node.fixed_infrastructure = True
        lattice = MeasuredLattice(base, seed, treatment, sleep_on_reset=False)
        captured.append(lattice)
        return lattice

    def inspect(brain, signs, useful):
        profiles = {"all": brain.lattice.intrinsic_positions, "motors": integrated_brain.MOTOR,
                    "memory_gate_evidence": brain.memory.evidence, "sign_evidence": signs.evidence}
        for role, positions in profiles.items():
            copy = deepcopy(brain)
            for p in positions:
                copy.lattice.nodes[p].threshold = copy.lattice.original[p]
            restorations[role] = count(integrated_brain.navigation(copy, signs, useful, seed), 32)

    phases, probes = integrated_brain.run(seed, True, 120, budget, continuous=True, lattice_setup=setup,
                                         observe_trained=inspect if treatment != "baseline" else None)
    return {"phases": {phase: {"old": count(old, 12), "new": count(new, 12), "navigation": count(nav, 32)}
                       for phase, (old, new, nav) in phases.items()},
            "picture_changed_goal": count(probes["picture changed goal"], 12),
            "word_link_cut": count(probes["changed goal without word signal"], 12),
            "navigation_after_threshold_restoration": restorations}, tuple(captured)


def select_memory(seed, budget, treatment):
    brain = selective_memory.make_brain(Random(seed))
    lattice = brain.lattice = MeasuredLattice(brain.lattice, seed, treatment)
    rng = Random(seed + 100)
    size = len(selective_memory.PATTERNS)
    channel = selective_memory.SEEDS.index(seed) if seed in selective_memory.SEEDS else seed % len(selective_memory.CHANNELS)
    replacement = (channel + 1) % len(selective_memory.CHANNELS)
    lattice.train(partial(selective_memory.warm_up, brain, rng, 6000))
    lattice.train(partial(selective_memory.train_gate, brain, rng, channel, budget))
    initial, selected = selective_memory.probe(brain, channel, seed)
    first_transfer, _ = selective_memory.probe(brain, replacement, seed)
    controls = {}
    if treatment != "baseline":
        controls = lattice.controls(lambda: count(selective_memory.probe(brain, channel, seed)[0], size), seed + 500)
    lattice.train(partial(selective_memory.train_gate, brain, rng, replacement, budget))
    after, selected_after = selective_memory.probe(brain, replacement, seed)
    return {"learned": count(initial, size), "selected": count(selected, size),
            "before_transfer": count(first_transfer, size), "after_transfer": count(after, size),
            "new_channel_selected": count(selected_after, size), "controls": controls}, (lattice,)


def delayed_credit(seed, budget, treatment):
    scores = {}
    lattices = []
    for label, discount in (("final_action_only", 0.0), ("delayed_credit", 0.9)):
        brain = detour.make_brain(Random(seed), memory=True, discount=discount)
        lattice = brain.lattice = MeasuredLattice(brain.lattice, seed, treatment)
        rng = Random(seed + 100)

        def train():
            for _ in range(budget):
                detour.episode(brain, detour.Detour(rng.randrange(2)), training=True)

        scores[label + "_untrained"] = count(detour.evaluate(brain, seed), 100)
        lattice.train(train)
        scores[label] = count(detour.evaluate(brain, seed), 100)
        if discount and treatment != "baseline":
            scores["delayed_credit_controls"] = lattice.controls(lambda: count(detour.evaluate(brain, seed), 100),
                                                                 seed + 500)
        lattices.append(lattice)
    return scores, lattices


def reversal(seed, budget, treatment):
    lattice = MeasuredLattice(corridor.make_brain(), seed, treatment)
    rng = Random(seed)

    def assess(reversed_signal=False):
        return count(corridor.evaluate(lattice, Random(seed), reversed_signal=reversed_signal), corridor.PROBES)

    scores = {"untrained": assess()}
    lattice.train(partial(corridor.train, lattice, budget, rng))
    scores["original"] = assess()
    scores["before_retraining"] = assess(True)
    lattice.train(partial(corridor.train, lattice, budget, rng, reversed_signal=True))
    scores["after_reversal"] = assess(True)
    return scores, (lattice,)


def scale(seed, budget, treatment):
    captured = []

    def setup(base):
        lattice = MeasuredLattice(base, seed, treatment, track_paths=False)
        captured.append(lattice)
        return lattice

    sizes = tuple(sorted({4, budget, *(n for n in scale_associations.FIXED_BANK_CHECKPOINTS if n <= budget)}))
    checkpoints, swap = scale_associations.run(4096, sizes, seed, "competitive", 2, 8, False, lattice_setup=setup)
    return {"checkpoints": {
        size: {"recall": count(row.correct, size * 2), "earliest": count(row.earliest, 8),
               "recent": count(row.recent, 8), "initially_correct": row.initially_correct, "retained": row.retained}
        for size, row in checkpoints.items()
    }, "swap_cycles": swap}, tuple(captured)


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
    "sign-retention": (sign_retention, 8000),
    "selective-memory": (select_memory, 2500),
    "delayed-credit": (delayed_credit, 6000),
    "reversal": (reversal, 240),
    "scale": (scale, 3072),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=BENCHMARKS)
    parser.add_argument("--budget", type=int, help="override the benchmark's training budget or vocabulary size")
    parser.add_argument("--seeds", nargs="+", type=int, default=(17, 19, 23, 59, 61, 67))
    parser.add_argument("--treatments", nargs="+", choices=TREATMENTS, default=TREATMENTS)
    parser.add_argument("--vary-only", choices=("motors", "evidence"),
                        help="sign-retention control that limits intrinsic changes to one population")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    experiment, default = BENCHMARKS[args.benchmark]
    if args.vary_only is not None:
        if args.benchmark != "sign-retention":
            parser.error("--vary-only is a sign-retention control")
        experiment = partial(experiment, vary_only=args.vary_only)
    budget = default if args.budget is None else args.budget
    if budget < 1 or (args.benchmark == "scale" and budget < 4) or len(set(args.seeds)) != len(args.seeds):
        parser.error("use distinct seeds and a positive budget (at least four for scale)")
    with args.output.open("w", encoding="utf-8") as output:
        for seed in args.seeds:
            for treatment in args.treatments:
                start = perf_counter()
                scores, lattices = experiment(seed, budget, treatment)
                row = {"benchmark": args.benchmark, "seed": seed, "budget": budget, "treatment": treatment,
                       "vary_only": args.vary_only,
                       "scores": scores, "lattices": [telemetry(lattice) for lattice in lattices],
                       "wall_seconds": perf_counter() - start}
                output.write(json.dumps(row, separators=(",", ":")) + "\n")
                output.flush()
                print(args.benchmark, seed, treatment, flush=True)


if __name__ == "__main__":
    main()
