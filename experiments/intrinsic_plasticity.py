"""Compare innate threshold diversity and sleep-time threshold regulation."""

import argparse
import json
import random
import tracemalloc
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
from functools import partial
from pathlib import Path
from time import perf_counter

from brain import SpikingBrain, SpikingLattice
from brain.intrinsic import IntrinsicLattice
from brain.spiking_brain import ActivityRelay
from rule_crossing.simulator import GATES

from . import associative_lattice as associations
from .games import delayed_report as report
from .relational_games import delayed_pools, shared_delayed_action


TREATMENTS = ("baseline", "modest", "greater", "adaptive")
DIVERSITY = {"modest": 0.02, "greater": 0.08}
SLEEP_INTERVAL = 32


class MeasuredLattice(IntrinsicLattice):
    """Schedule intrinsic sleep at trial boundaries and count training work."""

    def __init__(self, base: SpikingLattice, seed: int, treatment: str, *, include_fixed_infrastructure=False,
                 sleep_on_reset=True, track_paths=True):
        self.original = {position: node.threshold for position, node in sorted(base.nodes.items())}
        super().__init__(
            base.nodes, regulate_thresholds=treatment == "adaptive", sparse=base.pending is not None,
            include_fixed_infrastructure=include_fixed_infrastructure,
        )
        self.diversity_rng = random.Random(seed)
        self.spread = DIVERSITY.get(treatment, 0.0)
        for position in self.original:
            self.apply_variation(position)
        self.intrinsic_learning = False
        self.initial = {position: self.nodes[position].threshold for position in self.original}
        self.training = False
        self.sleep_on_reset = sleep_on_reset
        self.track_paths = track_paths
        self.work = Counter()
        self.spike_counts = Counter()
        self.blank_spikes = Counter()
        self.propagated_links = set()
        self.window = 0
        self.sleep_seconds = 0.0
        self.training_seconds = 0.0
        self.evaluation_seconds = 0.0
        self.control_seconds = 0.0

    def apply_variation(self, position):
        if self.spread:
            factor = 1 + self.spread * self.diversity_rng.uniform(-1, 1)
            if position in self.intrinsic_positions:
                self.nodes[position].threshold *= factor

    def add_node(self, position, node):
        super().add_node(position, node)
        self.original[position] = node.threshold
        self.apply_variation(position)
        self.initial[position] = node.threshold

    def thresholds(self):
        return {position: self.nodes[position].threshold / value for position, value in self.original.items()}

    def reset_activity(self, *, preserve=frozenset()):
        if self.sleep_on_reset:
            self.trial_boundary()
        super().reset_activity(preserve=preserve)

    def trial_boundary(self):
        if self.training and self.window >= SLEEP_INTERVAL:
            self.sleep()

    def tick(self, stimulus=None, *, learning=False, competition=(), currents=None):
        if self.training:
            self.window += 1
            self.work["ticks"] += 1
            for source in self.spikes:
                node = self.nodes[source]
                self.work["synaptic_transmissions"] += len(node.links)
                if self.track_paths:
                    self.propagated_links.update((source, target) for target in node.links)
                if node.fanout is not None:
                    self.work["synaptic_transmissions"] += len(node.fanout.targets) - (
                        node.fanout.exempt in node.fanout.targets
                    )
                    if self.track_paths:
                        self.propagated_links.update((source, target) for target in node.fanout.targets
                                                     if target != node.fanout.exempt)
        spikes = super().tick(stimulus, learning=learning, competition=competition, currents=currents)
        if self.training:
            self.spike_counts.update(spikes)
            if not stimulus and not currents:
                self.blank_spikes.update(spikes)
        return spikes

    def sleep(self):
        start = perf_counter()
        self.work["sleep_boundaries"] += 1
        self.work["intrinsic_updates"] += self.intrinsic_sleep()
        self.window = 0
        self.sleep_seconds += perf_counter() - start

    @contextmanager
    def training_phase(self, *, regulate=True):
        self.training = True
        self.intrinsic_learning = self.regulate_thresholds and regulate
        start = perf_counter()
        try:
            yield
            if self.window:
                self.sleep()
        finally:
            self.training_seconds += perf_counter() - start
            self.training = self.intrinsic_learning = False

    def train(self, run, *, regulate=True):
        with self.training_phase(regulate=regulate):
            run()

    def evaluate(self, run):
        start = perf_counter()
        try:
            return run()
        finally:
            self.evaluation_seconds += perf_counter() - start

    def controls(self, probe, seed):
        start = perf_counter()
        learned = {position: self.nodes[position].threshold for position in self.original}
        eligible = [position for position in self.original if position in self.intrinsic_positions]
        factors = self.thresholds()
        shuffled = [factors[position] for position in eligible]
        random.Random(seed).shuffle(shuffled)
        try:
            for position, threshold in self.original.items():
                self.nodes[position].threshold = threshold
            restored = probe()
            for position, factor in zip(eligible, shuffled, strict=True):
                self.nodes[position].threshold = self.original[position] * factor
            return {"restored": restored, "shuffled": probe()}
        finally:
            for position, threshold in learned.items():
                self.nodes[position].threshold = threshold
            self.control_seconds += perf_counter() - start

    def metrics(self):
        final = self.thresholds()
        return {
            "training_seconds": self.training_seconds,
            "evaluation_seconds": self.evaluation_seconds,
            "control_seconds": self.control_seconds,
            "sleep_seconds": self.sleep_seconds,
            "nodes": len(self.nodes),
            "synapses_after_training": sum(len(node.links) for node in self.nodes.values()),
            "active_nodes": len(self.spike_counts),
            "active_synapses": len(self.propagated_links) if self.track_paths else None,
            "work": dict(self.work),
            "neurons": [
                {"position": position, "construction_threshold": self.original[position],
                 "initial_factor": self.initial[position] / self.original[position], "final_factor": final[position],
                 "fixed_infrastructure": self.nodes[position].fixed_infrastructure,
                 "intrinsic_eligible": position in self.intrinsic_positions,
                 "spikes": self.spike_counts[position], "blank_tick_spikes": self.blank_spikes[position]}
                for position in self.original
            ],
        }


def recall(seed, budget, treatment, *, regulate=True, include_fixed_infrastructure=False):
    lattice = MeasuredLattice(
        SpikingLattice(), seed, treatment, include_fixed_infrastructure=include_fixed_infrastructure,
    )
    stimuli = associations.STIMULI

    def probe():
        return {
            cue: ["".join(name for name, cells in stimuli.items() if cells <= spikes)
                  for spikes in lattice.probe(stimuli[cue])]
            for cue in ("A", "C", "D")
        }

    scores = {"untrained": lattice.evaluate(probe)}
    lattice.train(partial(associations.train, lattice, ("AB", "BC"), budget), regulate=regulate)
    scores["paired"] = lattice.evaluate(probe)
    links = [(source, target) for source in sorted(stimuli["B"]) for target in sorted(stimuli["C"])]
    cut = {(source, target): lattice.nodes[source].links.pop(target) for source, target in links
           if target in lattice.nodes[source].links}
    scores["paired_without_B_to_C"] = lattice.evaluate(probe)
    for (source, target), synapse in cut.items():
        lattice.nodes[source].links[target] = synapse
    factors = lattice.thresholds()
    scores["paired_B_to_C_link_count"] = len(cut)
    scores["paired_B_to_C_relative_threshold_gaps"] = [
        abs(factors[source] - factors[target]) for source, target in cut
    ]
    lattice.train(partial(associations.train, lattice, ("CD",), budget), regulate=regulate)
    scores["after_CD"] = lattice.evaluate(probe)
    if treatment in DIVERSITY or (treatment == "adaptive" and regulate):
        scores["controls"] = lattice.controls(probe, seed + 500)
    return scores, lattice


def make_delayed_report(seed, treatment, *, lattice_type=MeasuredLattice, include_fixed_infrastructure=False):
    brain = report._brain(seed)
    lattice = lattice_type(
        brain.lattice, seed, treatment, include_fixed_infrastructure=include_fixed_infrastructure,
    )
    brain.lattice = lattice
    for controller in brain.controllers.values():
        controller.lattice = lattice
    for node in lattice.nodes.values():
        if isinstance(node, ActivityRelay):
            node.activity_lattice = lattice
    schedule = random.Random(seed + 1000)
    mapping = {picture: schedule.choice(report.MENU) for picture in report.OLD}
    mapping.update({picture: schedule.choice(report.MENU) for picture in report.NEW})
    return brain, lattice, schedule, mapping


def delayed_report(seed, budget, treatment, *, regulate=True, include_fixed_infrastructure=False):
    brain, lattice, schedule, mapping = make_delayed_report(
        seed, treatment, include_fixed_infrastructure=include_fixed_infrastructure,
    )

    def assess(pictures, **kwargs):
        return asdict(report._score(brain, mapping, pictures, seed + 2000, report.PROBE_DELAYS, **kwargs))

    def train_group(pictures):
        lessons = [(picture, delay) for picture in pictures for delay in report.TRAIN_DELAYS]
        with lattice.training_phase(regulate=regulate):
            for index in range(budget):
                if index % len(lessons) == 0:
                    schedule.shuffle(lessons)
                picture, delay = lessons[index % len(lessons)]
                action = report._trial(brain, picture, delay, learn=True)
                report._reward(brain, action, mapping[picture])

    scores = {"untrained": lattice.evaluate(partial(assess, report.OLD))}
    train_group(report.OLD)
    scores["old_after_old"] = lattice.evaluate(partial(assess, report.OLD))
    train_group(report.NEW)
    scores["old_after_new"] = lattice.evaluate(partial(assess, report.OLD))
    scores["new_after_new"] = lattice.evaluate(partial(assess, report.NEW))
    if treatment in DIVERSITY or (treatment == "adaptive" and regulate):
        scores["controls"] = lattice.controls(
            lambda: {"old": assess(report.OLD), "new": assess(report.NEW)}, seed + 500,
        )
    return scores, lattice


def delayed_matching(seed, budget, treatment, *, regulate=True, include_fixed_infrastructure=False):
    brain = SpikingBrain((GATES,), seed + 1000, recurrent_context=True)
    lattice = MeasuredLattice(
        brain.lattice, seed, treatment, include_fixed_infrastructure=include_fixed_infrastructure,
    )
    brain.lattice = lattice
    for controller in brain.controllers.values():
        controller.lattice = lattice
    for node in lattice.nodes.values():
        if isinstance(node, ActivityRelay):
            node.activity_lattice = lattice
    practice, held_out = delayed_pools(seed)
    same = [pair for pair in practice if pair[0] == pair[1]]
    different = [pair for pair in practice if pair[0] != pair[1]]
    schedule = random.Random(seed + 2000)

    def correct(learner, pair, reverse, *, learning):
        action = shared_delayed_action(learner, pair, 2, learning=learning)
        return action is not None and (action == 0) == ((pair[0] == pair[1]) != reverse)

    def assess(reverse):
        probe = deepcopy(brain)
        probe.rng.seed(seed + 3000)
        return {"correct": sum(correct(probe, pair, reverse, learning=False) for pair in held_out),
                "trials": len(held_out)}

    def train_phase(reverse):
        for _ in range(budget):
            pair = schedule.choice(same if schedule.randrange(2) else different)
            if schedule.randrange(2):
                pair = pair[::-1]
            brain.feedback(1.0 if correct(brain, pair, reverse, learning=True) else -1.0, terminal=True)

    scores = {"untrained": lattice.evaluate(partial(assess, False))}
    lattice.train(partial(train_phase, False), regulate=regulate)
    scores["initial_rule"] = lattice.evaluate(partial(assess, False))
    scores["before_reversal"] = lattice.evaluate(partial(assess, True))
    lattice.train(partial(train_phase, True), regulate=regulate)
    scores["after_reversal"] = lattice.evaluate(partial(assess, True))
    if treatment in DIVERSITY or (treatment == "adaptive" and regulate):
        scores["controls"] = lattice.controls(partial(assess, True), seed + 500)
    return scores, lattice


BENCHMARKS = {"association": recall, "delayed-report": delayed_report, "delayed-matching": delayed_matching}


def run(benchmark, seed, budget, treatment, *, measure_memory, include_fixed_infrastructure=False):
    if measure_memory:
        tracemalloc.start()
    adaptive_frozen = treatment == "adaptive-frozen"
    try:
        scores, lattice = BENCHMARKS[benchmark](
            seed, budget, "adaptive" if adaptive_frozen else treatment, regulate=not adaptive_frozen,
            include_fixed_infrastructure=include_fixed_infrastructure,
        )
        metrics = lattice.metrics()
        if measure_memory:
            metrics["peak_traced_bytes"] = tracemalloc.get_traced_memory()[1]
    finally:
        if measure_memory:
            tracemalloc.stop()
    return {"benchmark": benchmark, "seed": seed, "budget": budget, "treatment": treatment,
            "include_fixed_infrastructure": include_fixed_infrastructure,
            "scores": scores, "metrics": metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=BENCHMARKS, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--budget", type=int, required=True, help="paired presentations or episodes per phase")
    parser.add_argument("--treatments", choices=(*TREATMENTS, "adaptive-frozen"), nargs="+", default=TREATMENTS)
    parser.add_argument("--measure-memory", action="store_true", help="trace Python allocations, with runtime overhead")
    parser.add_argument("--include-fixed-infrastructure", action="store_true",
                        help="allow threshold changes in fixed infrastructure to reproduce the unrestricted controls")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.budget < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("use a positive training budget and distinct seeds")
    rows = [
        run(args.benchmark, seed, args.budget, treatment, measure_memory=args.measure_memory,
            include_fixed_infrastructure=args.include_fixed_infrastructure)
        for treatment in args.treatments for seed in args.seeds
    ]
    args.output.write_text(json.dumps(rows, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
