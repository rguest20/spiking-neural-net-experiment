"""Trace delayed-report failures and cross trained synapses with threshold profiles."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .games import delayed_report as report
from .intrinsic_plasticity import MeasuredLattice, TREATMENTS, make_delayed_report


class TracedLattice(MeasuredLattice):
    def __init__(self, base, seed, treatment, *, include_fixed_infrastructure=False):
        super().__init__(base, seed, treatment, include_fixed_infrastructure=include_fixed_infrastructure)
        self.trace = False
        self.detail = False
        self.frames = []
        self.threshold_updates = []

    def reset_activity(self, *, preserve=frozenset()):
        super().reset_activity(preserve=preserve)
        if self.trace:
            self.frames.clear()

    def tick(self, stimulus=None, *, learning=False, competition=(), currents=None):
        before = {}
        if self.detail:
            before = {position: (node.potential, node.refractory) for position, node in self.nodes.items()}
        spikes = super().tick(stimulus, learning=learning, competition=competition, currents=currents)
        if self.trace:
            frame = {"spikes": sorted(spikes)}
            if stimulus:
                frame["stimulus"] = sorted(stimulus)
            if self.detail:
                if competition:
                    frame["competition"] = competition
                touched = sorted(set(self.last_drive) | spikes |
                                 {position for position, (potential, _) in before.items() if potential})
                frame["cells"] = [
                    {"position": position, "drive": self.last_drive.get(position, 0.0),
                     "potential_before": before[position][0], "refractory_before": before[position][1],
                     "threshold": self.nodes[position].threshold,
                     "potential_after": self.nodes[position].potential}
                    for position in touched
                ]
            self.frames.append(frame)
        return spikes

    def sleep(self):
        before = {position: self.nodes[position].threshold for position in self.wake_activity}
        activity = {position: asdict(counts) for position, counts in self.wake_activity.items()}
        super().sleep()
        for position, threshold in sorted(before.items()):
            after = self.nodes[position].threshold
            if after != threshold:
                self.threshold_updates.append({"wake_tick": self.work["ticks"], "position": position,
                                               "before": threshold, "after": after, **activity[position]})


def roles(signs, memory):
    evidence = signs.evidence
    excite = tuple((row + 1, column) for row, column in evidence)
    inhibit = tuple((row + 2, column) for row, column in evidence)
    return {
        "recognition": (*report.PIXELS, *evidence, *excite, *inhibit, *report.WORDS),
        "ports": report.PORTS,
        "rings": tuple(position for ring in memory.rings for position in ring),
        "readout": memory.outputs,
        "go_and_motors": (report.GO, *report.MOTORS),
    }


def train(seed, episodes, treatment, *, include_fixed_infrastructure):
    controller, signs, memory, schedule, actions = make_delayed_report(
        seed, treatment, lattice_type=TracedLattice, include_fixed_infrastructure=include_fixed_infrastructure,
    )
    lattice = controller.lattice
    checkpoints = []
    for group in (report.OLD, report.NEW):
        def teach_and_reward():
            report.teach_signs(lattice, signs, group)
            report.train_actions(controller, actions, group, schedule, episodes)

        lattice.train(teach_and_reward)
        checkpoints.append({
            "labels": group,
            "wake_tick": lattice.work["ticks"],
            "spikes": [(position, lattice.spike_counts[position]) for position in sorted(lattice.nodes)],
            "motor_weights": [(tuple(lattice.nodes[output].links[motor].weight for motor in report.MOTORS))
                              for output in memory.outputs],
        })
    return controller, signs, memory, actions, checkpoints


def assess(controller, signs, memory, actions, seed, profile, *, detail=False, motor_source=None):
    lattice = controller.lattice
    saved = {position: node.threshold for position, node in lattice.nodes.items()}
    motor_links = ()
    if motor_source is not None:
        motor_links = tuple(
            (lattice.nodes[output].links[motor], motor_source.nodes[output].links[motor].weight)
            for output in memory.outputs for motor in report.MOTORS
        )
    saved_weights = [link.weight for link, _ in motor_links]
    stages = Counter()
    first_missing = Counter()
    examples = []

    def observe(traced, label, delay, clutter, trial):
        frames = traced.frames
        go_tick = 6 + delay
        spikes = [set(frame["spikes"]) for frame in frames]
        encoding = set.union(*spikes[:go_tick])
        ring = set(memory.rings[label])
        evidence = signs.evidence[label]
        excite = (evidence[0] + 1, evidence[1])
        route = {
            "evidence_before_go": evidence in encoding,
            "excitatory_relay_before_go": excite in encoding,
            "word_before_go": report.WORDS[label] in encoding,
            "port_before_go": report.PORTS[label] in encoding,
            "ring_entered_by_go": bool(ring.intersection(set.union(*spikes[:go_tick + 1]))),
            "ring_active_at_go": bool(ring.intersection(spikes[go_tick])),
            "readout_after_go": memory.outputs[label] in spikes[go_tick + 1],
            "response": trial.action is not None,
            "correct": trial.action == actions[label],
        }
        stages.update(name for name, reached in route.items() if reached)
        first_missing[next((name for name, reached in route.items() if not reached), "complete")] += 1
        if detail and clutter == report.PIXELS[10] and delay == 16:
            examples.append({"label": label, "delay": delay, "go_tick": go_tick, "expected_action": actions[label],
                             "action": trial.action, "stages": route, "ticks": list(frames)})

    try:
        for position, value in profile.items():
            lattice.nodes[position].threshold = value
        for link, weight in motor_links:
            link.weight = weight
        lattice.trace = True
        lattice.detail = detail
        score = report.probe(controller, memory, actions, report.NEW, seed + 2000, observe_trial=observe)
    finally:
        lattice.trace = lattice.detail = False
        for position, value in saved.items():
            lattice.nodes[position].threshold = value
        for (link, _), weight in zip(motor_links, saved_weights, strict=True):
            link.weight = weight
    return {"score": asdict(score), "stages": dict(stages), "first_missing": dict(first_missing),
            "examples": examples}


def diagnose(seed, episodes, treatments, *, include_fixed_infrastructure=False):
    baseline_run = train(seed, episodes, "baseline", include_fixed_infrastructure=include_fixed_infrastructure)
    baseline = baseline_run[0]
    original = baseline.lattice.original
    zero_margin = {
        target for node in baseline.lattice.nodes.values()
        for target, link in node.links.items()
        if not link.plastic and link.weight == original[target]
    }
    results = []
    for treatment in treatments:
        controller, signs, memory, actions, checkpoints = (
            baseline_run if treatment == "baseline" else train(
                seed, episodes, treatment, include_fixed_infrastructure=include_fixed_infrastructure,
            )
        )
        altered = {position: node.threshold for position, node in controller.lattice.nodes.items()}
        cells_by_role = roles(signs, memory)
        cases = {"intact": assess(controller, signs, memory, actions, seed, altered, detail=True)}
        if treatment != "baseline":
            cases["all_restored"] = assess(controller, signs, memory, actions, seed, original, detail=True)
            cases["baseline_synapses_altered_thresholds"] = assess(baseline, signs, memory, actions, seed, altered)
            cases["thresholds_and_motor_weights_restored"] = assess(
                controller, signs, memory, actions, seed, original, motor_source=baseline.lattice,
            )
            capped = altered | {position: min(original[position], altered[position]) for position in zero_margin}
            raised = original | {position: max(original[position], altered[position]) for position in zero_margin}
            cases["cap_zero_margin_thresholds"] = assess(controller, signs, memory, actions, seed, capped)
            cases["only_raise_zero_margin_thresholds"] = assess(baseline, signs, memory, actions, seed, raised)
            upstream_restored = altered.copy()
            for role, positions in cells_by_role.items():
                restored = altered | {position: original[position] for position in positions}
                only_altered = original | {position: altered[position] for position in positions}
                cases[f"restore_{role}"] = assess(controller, signs, memory, actions, seed, restored)
                cases[f"only_alter_{role}"] = assess(
                    baseline, signs, memory, actions, seed, only_altered, detail=role == "rings",
                )
                upstream_restored.update({position: original[position] for position in positions})
                cases[f"restore_through_{role}"] = assess(
                    controller, signs, memory, actions, seed, upstream_restored,
                )
        results.append({
            "seed": seed, "episodes_per_block": episodes, "treatment": treatment,
            "include_fixed_infrastructure": include_fixed_infrastructure,
            "fixed_infrastructure": sorted(p for p, node in controller.lattice.nodes.items()
                                           if node.fixed_infrastructure),
            "roles": cells_by_role, "words": report.WORDS, "ports": report.PORTS, "go": report.GO,
            "zero_margin_targets": sorted(zero_margin),
            "rings": memory.rings, "outputs": memory.outputs, "expected_actions": actions,
            "thresholds": [(position, original[position], altered[position]) for position in original],
            "training": checkpoints, "threshold_updates": controller.lattice.threshold_updates, "cases": cases,
        })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=(17, 19, 23, 59, 61, 67))
    parser.add_argument("--episodes", type=int, default=512)
    parser.add_argument("--treatments", nargs="+", choices=TREATMENTS, default=TREATMENTS)
    parser.add_argument("--include-fixed-infrastructure", action="store_true",
                        help="include fixed infrastructure to reproduce the unrestricted regression")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.episodes < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("use distinct seeds and a positive training budget")
    with args.output.open("w", encoding="utf-8") as output:
        for seed in args.seeds:
            for row in diagnose(seed, args.episodes, args.treatments,
                                include_fixed_infrastructure=args.include_fixed_infrastructure):
                output.write(json.dumps(row, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
