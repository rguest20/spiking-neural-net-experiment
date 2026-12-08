"""Compare learned memory release with fixed clearing and fixed retention."""

import argparse
from copy import deepcopy
from itertools import product
from json import dumps
from random import Random

from brain import SpikingBrain
from experiments.learner_curriculum import (
    MENUS, SYSTEMS, _detour_panel, _report_panel, _train_detour, _train_reports,
)


MOVE = ("move",)
REPORT = ("report-left", "report-right")
CUES = ("card:amber", "card:blue")
OPTIONS = {
    "default": {},
    "fixed-clear": {"sensory_memory": 32},
    "fixed-hold": {"sensory_memory": 32, "memory_action_reset": False},
    "learned": {"sensory_memory": 32, "learned_memory_release": True},
    "visible-detour": {},
}


def _released(brain, action):
    if brain.learned_memory_release:
        return brain.lattice.memory_gate[1] in brain.lattice.spikes
    return brain.memory_action_reset and action is not None


def _held(brain, card):
    receptor = brain.receptors.get((REPORT, (CUES[card],)))
    return receptor is not None and (-9, receptor[1]) in brain.lattice.spikes


def _two_reports(brain, first, second, delay, *, learn, moves=1, idle_ticks=0):
    observations = {}
    brain.sense(frozenset({CUES[first]}), REPORT, learn=learn)
    made_moves = move_releases = 0
    for _ in range(moves):
        move = brain.choose(frozenset({"handle"}), MOVE, learn=learn)
        made_moves += move is not None
        if not learn:
            move_releases += _released(brain, move)
    brain.advance(REPORT, delay + idle_ticks, learn=learn)
    if not learn:
        observations["first_card_held"] = _held(brain, first)
        observations["move_release"] = move_releases
    observed_first = brain.choose(frozenset({"query"}), REPORT, learn=learn)
    if not learn:
        observations["first_report_release"] = _released(brain, observed_first)
    brain.sense(frozenset({CUES[second]}), REPORT, learn=learn)
    brain.advance(REPORT, delay, learn=learn)
    if not learn:
        observations["first_card_still_held"] = _held(brain, first)
    observed_second = brain.choose(frozenset({"query"}), REPORT, learn=learn)

    first_correct = observed_first == REPORT[first]
    second_correct = observed_second == REPORT[second]
    both_correct = first_correct and second_correct
    moved = made_moves == moves
    if learn:
        reward = float(first_correct + second_correct - 1) if moved else -1.0
        brain.feedback(reward, terminal=True)
    return {
        "move": moved, "first_correct": first_correct,
        "second_correct": second_correct, "both_correct": both_correct,
        "completed": moved and both_correct, **observations,
    }


def _two_report_panel(brain, seed, *, lesion=False, lesion_refresh=False, assign_gate=False,
                      moves=1, idle_ticks=0):
    probe = deepcopy(brain)
    probe.rng.seed(seed)
    if lesion:
        # Preserve the learned competition and silence only its inhibitory output.
        release = probe.lattice.nodes[probe.lattice.memory_gate[1]]
        for link in release.links.values():
            link.weight = 0.0
    if lesion_refresh:
        keep = probe.lattice.nodes[probe.lattice.memory_gate[0]]
        for link in keep.links.values():
            link.weight = 0.0
    if assign_gate:
        # Privileged frozen control for the report readout, never used in training.
        keep, release = probe.lattice.memory_gate
        move_motor, = probe.controllers[MOVE].motors
        report_motors = set(probe.controllers[REPORT].motors)
        competition_losers = probe.lattice._competition_losers

        def assign_frozen_gate(competition, drive):
            losers = competition_losers(competition, drive)
            if move_motor in competition:
                return (losers - {keep}) | {release}
            if report_motors.intersection(competition):
                return (losers - {release}) | {keep}
            return losers

        probe.lattice._competition_losers = assign_frozen_gate
    trials = list(product(range(len(CUES)), range(len(CUES)), (2, 4, 6))) * 4
    Random(seed).shuffle(trials)
    counts = {"same": {"trials": 0}, "different": {"trials": 0}}
    for first, second, delay in trials:
        row = counts["same" if first == second else "different"]
        row["trials"] += 1
        for name, value in _two_reports(probe, first, second, delay, learn=False, moves=moves,
                                        idle_ticks=idle_ticks).items():
            row[name] = row.get(name, 0) + value
    return counts


def _practice_paired_reports(brain, seed, trials, movement_options):
    schedule = list(product(range(len(CUES)), range(len(CUES)), (1, 2, 3, 4), movement_options))
    rng = Random(seed + 1000)
    for index in range(trials):
        if index % len(schedule) == 0:
            rng.shuffle(schedule)
        first, second, delay, moves = schedule[index % len(schedule)]
        _two_reports(brain, first, second, delay, learn=True, moves=moves)


def run(seed, trials, condition):
    brain = SpikingBrain((*MENUS, MOVE, REPORT), seed, systems=SYSTEMS["full"], **OPTIONS[condition])
    probe_seed = seed + 2000
    before = _two_report_panel(brain, probe_seed)
    _practice_paired_reports(brain, seed, trials, (1,))
    after = _two_report_panel(brain, probe_seed)
    lesion = _two_report_panel(brain, probe_seed, lesion=True) if brain.learned_memory_release else None
    _train_reports(brain, seed, trials, delayed=True)
    report = _report_panel(brain, probe_seed, delayed=True)
    visible = condition == "visible-detour"
    detour_practice = _train_detour(brain, seed, trials, cue_visible=visible)
    detour = _detour_panel(brain, probe_seed, cue_visible=visible)
    retained = _two_report_panel(brain, probe_seed)
    return {
        "seed": seed, "condition": condition, "trials_per_stage": trials,
        "two_reports_before": before, "two_reports": after, "release_lesion": lesion,
        "curriculum_report": report, "detour_training": detour_practice,
        "detour": detour, "two_reports_retained": retained,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=(17, 29, 47))
    parser.add_argument("--trials", type=int, default=512)
    parser.add_argument("--conditions", choices=tuple(OPTIONS), nargs="+", default=tuple(OPTIONS))
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("trials must be positive")
    for seed in args.seeds:
        for condition in args.conditions:
            print(dumps(run(seed, args.trials, condition)), flush=True)


if __name__ == "__main__":
    main()
