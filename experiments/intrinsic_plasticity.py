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

from brain import RustSpikingBrain, create_brain
from brain.diagnostics import size
from rule_crossing.simulator import GATES

from .games import delayed_report as report
from .relational_games import delayed_pools, shared_delayed_action


TREATMENTS = ("baseline", "modest", "greater", "adaptive")
DIVERSITY = {"modest": 0.02, "greater": 0.08}
SLEEP_INTERVAL = 32


class MeasuredLattice:
    """Schedule intrinsic sleep at trial boundaries and count training work.

    A thin harness over the engine's explicit threshold treatment
    (``brain.research.install_treatment``). Thresholds are varied once per
    measured cell, in sorted order and then in growth order, and regulated only
    at sleep boundaries during training phases. Threshold restoration and
    shuffling in ``controls`` are explicit frozen research interventions.
    """

    def __init__(self, brain: RustSpikingBrain, seed: int, treatment: str, *, include_fixed_infrastructure=False,
                 sleep_on_reset=True, track_paths=True):
        self.brain = brain
        brain.research.install_treatment(
            seed, spread=DIVERSITY.get(treatment, 0.0), regulate=treatment == "adaptive",
            include_fixed_infrastructure=include_fixed_infrastructure, sleep_on_reset=sleep_on_reset,
            track_paths=track_paths,
        )
        self.track_paths = track_paths
        self.training_seconds = 0.0
        self.evaluation_seconds = 0.0
        self.control_seconds = 0.0

    def _state(self):
        return self.brain.research.treatment()

    @property
    def nodes(self):
        return self.brain.research.nodes

    @property
    def original(self):
        return {neuron[0]: neuron[1] for neuron in self._state().neurons}

    @property
    def initial(self):
        return {neuron[0]: neuron[2] for neuron in self._state().neurons}

    @property
    def intrinsic_positions(self):
        return {neuron[0] for neuron in self._state().neurons if neuron[5]}

    @property
    def work(self):
        return Counter(self._state().work)

    @property
    def spike_counts(self):
        return Counter({neuron[0]: neuron[6] for neuron in self._state().neurons if neuron[6]})

    @property
    def sleep_seconds(self):
        return self._state().sleep_seconds

    def thresholds(self):
        return {neuron[0]: neuron[3] / neuron[1] for neuron in self._state().neurons}

    def set_thresholds(self, thresholds):
        """Explicit intervention: overwrite cell thresholds for a frozen control."""
        for position, threshold in thresholds.items():
            self.brain.research.set_node(position, threshold=threshold)

    @contextmanager
    def training_phase(self, *, regulate=True):
        self.brain.research.treatment_phase(True, regulate=regulate)
        start = perf_counter()
        try:
            yield
        finally:
            # Ending the phase runs the final sleep boundary when the window is open.
            self.brain.research.treatment_phase(False)
            self.training_seconds += perf_counter() - start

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
        neurons = self._state().neurons
        original = {neuron[0]: neuron[1] for neuron in neurons}
        learned = {neuron[0]: neuron[3] for neuron in neurons}
        eligible = [neuron[0] for neuron in neurons if neuron[5]]
        factors = self.thresholds()
        shuffled = [factors[position] for position in eligible]
        random.Random(seed).shuffle(shuffled)
        try:
            self.set_thresholds(original)
            restored = probe()
            self.set_thresholds({position: original[position] * factor
                                 for position, factor in zip(eligible, shuffled, strict=True)})
            return {"restored": restored, "shuffled": probe()}
        finally:
            self.set_thresholds(learned)
            self.control_seconds += perf_counter() - start

    def metrics(self):
        state = self._state()
        nodes, synapses = size(self.brain)
        return {
            "training_seconds": self.training_seconds,
            "evaluation_seconds": self.evaluation_seconds,
            "control_seconds": self.control_seconds,
            "sleep_seconds": state.sleep_seconds,
            "nodes": nodes,
            "synapses_after_training": synapses,
            "active_nodes": state.active_nodes,
            "active_synapses": state.active_synapses,
            "work": dict(state.work),
            "neurons": [
                {"position": position, "construction_threshold": construction,
                 "initial_factor": initial / construction, "final_factor": current / construction,
                 "fixed_infrastructure": fixed, "intrinsic_eligible": eligible,
                 "spikes": spikes, "blank_tick_spikes": blank}
                for position, construction, initial, current, fixed, eligible, spikes, blank in state.neurons
            ],
        }


def make_delayed_report(seed, treatment, *, lattice_type=MeasuredLattice, include_fixed_infrastructure=False):
    brain = report._brain(seed)
    lattice = lattice_type(brain, seed, treatment, include_fixed_infrastructure=include_fixed_infrastructure)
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
    brain = create_brain((GATES,), seed + 1000, recurrent_context=True)
    lattice = MeasuredLattice(brain, seed, treatment, include_fixed_infrastructure=include_fixed_infrastructure)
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


BENCHMARKS = {"delayed-report": delayed_report, "delayed-matching": delayed_matching}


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
