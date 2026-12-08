"""Measure learned memory release across moves and separate memory from detour credit."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
from json import dumps
from random import Random

from brain import create_brain
from experiments.learner_curriculum import (
    DETOUR_MENU, MENUS, SYSTEMS, _detour_episode, _detour_panel, _train_detour,
)
from experiments.memory_gate import CUES, MOVE, OPTIONS, REPORT, _practice_paired_reports, _two_report_panel
from experiments.sensorimotor_detour import GOALS, OPEN


REPORT_OPTIONS = {name: options for name, options in OPTIONS.items() if name != "visible-detour"}
MAINTENANCE_OPTIONS = {
    "learned-long": {**OPTIONS["learned"], "sensory_memory": 64},
    "learned-refresh": {**OPTIONS["learned"], "memory_keep_refresh": True},
}
DETOUR_OPTIONS = {
    "terminal": {},
    "td": {"reward_td": True},
    "hold": {"reward_td": True, "memory_action_reset": False},
    "learned": {"reward_td": True, "learned_memory_release": True},
}
LOCAL_DETOUR_OPTIONS = {
    "local": {**DETOUR_OPTIONS["learned"], "memory_release_scope": "local"},
}
LOCAL_DETOUR_OPTIONS["local-gumbel"] = {**LOCAL_DETOUR_OPTIONS["local"], "local_gate_noise": "gumbel"}
LOCAL_DETOUR_OPTIONS["local-gumbel-refresh"] = {**LOCAL_DETOUR_OPTIONS["local-gumbel"], "memory_keep_refresh": True}
TRANSFER_OPTIONS = {
    "td": DETOUR_OPTIONS["td"],
    "learned": DETOUR_OPTIONS["learned"],
    "learned-refresh": {**DETOUR_OPTIONS["learned"], "memory_keep_refresh": True},
}
REPORT_SCHEDULES = {"one": (1,), "varied": (1, 2, 3)}
REPORT_PROBE_MOVES = (1, 2, 4, 6, 10)
MIXED_STARTS = tuple(sorted(OPEN.difference(GOALS)))


def _practice_visible_reports(brain, seed, trials):
    rng = Random(seed + 3000)
    cards = list(range(len(CUES)))
    for index in range(trials):
        if index % len(cards) == 0:
            rng.shuffle(cards)
        card = cards[index % len(cards)]
        action = brain.choose(frozenset({CUES[card], "query"}), REPORT, learn=True)
        brain.feedback(1.0 if action == REPORT[card] else -1.0, terminal=True)
        brain.advance(REPORT, 3, learn=True)


def run_reports(seed, trials, condition, variant):
    schedule, readout_control, warmup = variant
    options = (REPORT_OPTIONS | MAINTENANCE_OPTIONS)[condition]
    brain = create_brain((*MENUS, MOVE, REPORT), seed, systems=SYSTEMS["full"], **options)
    _practice_visible_reports(brain, seed, warmup)
    _practice_paired_reports(brain, seed, trials - warmup, REPORT_SCHEDULES[schedule])
    panels = {moves: _two_report_panel(brain, seed + 2000, moves=moves) for moves in REPORT_PROBE_MOVES}
    lesions = None
    if brain.learned_memory_release:
        lesions = {moves: _two_report_panel(brain, seed + 2000, moves=moves, lesion=True)
                   for moves in REPORT_PROBE_MOVES}
    refresh_lesions = None
    if brain.memory_keep_refresh:
        refresh_lesions = {moves: _two_report_panel(brain, seed + 2000, moves=moves, lesion_refresh=True)
                           for moves in REPORT_PROBE_MOVES}
    assigned_gate = None
    if readout_control and brain.learned_memory_release:
        assigned_gate = {moves: _two_report_panel(brain, seed + 2000, moves=moves, assign_gate=True)
                         for moves in REPORT_PROBE_MOVES}
    elapsed_time_control = None
    if condition in MAINTENANCE_OPTIONS:
        # Each repeated choose advances two sensory ticks and one motor tick.
        elapsed_time_control = {
            "moves": _two_report_panel(brain, seed + 2000, moves=12),
            "quiet": _two_report_panel(brain, seed + 2000, idle_ticks=33),
        }
        if brain.memory_keep_refresh:
            elapsed_time_control["refresh_lesion"] = _two_report_panel(
                brain, seed + 2000, moves=12, lesion_refresh=True)
    return {"seed": seed, "condition": condition, "training": schedule, "trials": trials, "warmup": warmup,
            "panels": panels, "release_lesions": lesions, "refresh_lesions": refresh_lesions,
            "assigned_gate": assigned_gate, "elapsed_time_control": elapsed_time_control}


def _paired_detour_panel(brain, seed, *, visible, lesion=None):
    """Probe both cues from identical frozen states and random streams."""
    if lesion is not None:
        brain = deepcopy(brain)
        if lesion == "release":
            gates = brain.research.lattice
            if gates.memory_gate:
                positions = (gates.memory_gate[1],)
            else:
                positions = tuple(release for _, release in gates.local_memory_gates.values())
        elif lesion == "cue_hold_readout":
            # Keep the sensory pulse and hold dynamics. Remove only the cue's hold-cell outputs.
            positions = []
            for goal in range(len(GOALS)):
                receptor = brain.research.receptor(DETOUR_MENU, (f"detour:light:{goal}",))
                if receptor is not None:
                    positions.extend((row, receptor[1]) for row in (-9, -10))
        else:
            raise ValueError(f"unknown detour lesion {lesion!r}")
        for position in positions:
            if position not in brain.research.nodes:
                continue
            for target in brain.research.nodes[position].links:
                if target != position:
                    brain.research.set_link(position, target, weight=0.0)
    final_positions = [{"left": 0, "right": 0, "other": 0} for _ in GOALS]
    both_won = 0
    for repeat in range(12):
        wins = []
        for goal in range(len(GOALS)):
            probe = deepcopy(brain)
            probe.rng.seed(seed + repeat)
            path = []
            won, _, _ = _detour_episode(probe, goal, learn=False, cue_visible=visible, delay=5, path=path)
            endpoint = {GOALS[0]: "left", GOALS[1]: "right"}.get(path[-1], "other")
            final_positions[goal][endpoint] += 1
            wins.append(won)
        both_won += all(wins)
    return {"trials_per_goal": 12, "both_won": both_won, "final_positions": final_positions}


def _detour_gate_controls(brain, seed, *, visible, paired):
    if not brain.learned_memory_release or not paired["both_won"]:
        return {}
    controls = {"release": _paired_detour_panel(brain, seed, visible=visible, lesion="release")}
    if not visible:
        controls["cue_hold_readout"] = _paired_detour_panel(brain, seed, visible=False, lesion="cue_hold_readout")
    return controls


def _trace_brief_cue(brain, seed, goal):
    probe = deepcopy(brain)
    probe.rng.seed(seed)
    receptor = probe.research.receptor(DETOUR_MENU, (f"detour:light:{goal}",))
    memory = (-9, receptor[1]) if receptor is not None else None
    gates = probe.research.lattice
    gate = gates.memory_gate or gates.local_memory_gates.get(memory, ())
    release = gate[1] if gate else None
    path, decisions = [], []
    motor_step = probe.motor_step

    def trace_motor_step(menu, *, learn):
        action = motor_step(menu, learn=learn)
        spikes = probe.research.spikes
        other_releases = sum(pair[1] in spikes for position, pair in
                             probe.research.lattice.local_memory_gates.items() if position != memory)
        decisions.append({"action": action, "cue_held": memory in spikes,
                          "release": release in spikes, "other_releases": other_releases})
        return action

    probe.motor_step = trace_motor_step
    won, _, _ = _detour_episode(probe, goal, learn=False, delay=5, path=path)
    return {"won": won, "path": path, "decisions": decisions}


def _continuous_brief_detour(brain, seed, gap):
    probe = deepcopy(brain)
    probe.rng.seed(seed + 41)
    wins = [0] * len(GOALS)
    for trial in range(12):
        if trial and gap:
            probe.advance(DETOUR_MENU, gap, learn=False)
        goal = trial % len(GOALS)
        won, _, _ = _detour_episode(probe, goal, learn=False, delay=5)
        wins[goal] += won
    return wins


def run_detour(seed, trials, condition, variant):
    cue, starts, training_steps = variant
    options = (DETOUR_OPTIONS | LOCAL_DETOUR_OPTIONS)[condition]
    brain = create_brain(MENUS, seed, systems=SYSTEMS["full"], sensory_memory=32, **options)
    visible = cue == "visible"
    start_positions = MIXED_STARTS if starts == "mixed" else None
    snapshots = []
    for stage, start in enumerate(range(0, trials, 512)):
        practice = _train_detour(brain, seed + 6007 * stage, min(512, trials - start), cue_visible=visible,
                                 start_positions=start_positions, max_steps=training_steps)
        frozen = _detour_panel(brain, seed + 2001, cue_visible=visible)
        snapshots.append({"practice": practice, "frozen": frozen})
    paired = _paired_detour_panel(brain, seed + 2001, visible=visible)
    controls = _detour_gate_controls(brain, seed + 2001, visible=visible, paired=paired)
    brief_cue_check = None
    if visible and controls:
        brief_paired = _paired_detour_panel(brain, seed + 2001, visible=False)
        brief_cue_check = {
            "paired": brief_paired,
            "continuous": _detour_panel(brain, seed + 2001, cue_visible=False),
            "without_release": _paired_detour_panel(brain, seed + 2001, visible=False, lesion="release"),
            "traces": [_trace_brief_cue(brain, seed + 2001, goal) for goal in range(len(GOALS))],
        }
        if brief_paired["both_won"]:
            brief_cue_check["without_goal_hold_readout"] = _paired_detour_panel(
                brain, seed + 2001, visible=False, lesion="cue_hold_readout")
            brief_cue_check["continuous_gap_wins_by_goal"] = {
                gap: _continuous_brief_detour(brain, seed + 2001, gap) for gap in (0, 4, 16, 36)
            }
    return {"seed": seed, "condition": condition, "cue": cue, "starts": starts,
            "training_steps": training_steps, "trials": trials, "stages": snapshots, "paired": paired,
            "frozen_lesions": controls, "brief_cue_check": brief_cue_check}


def run_transfer(seed, trials, condition, training_steps):
    brain = create_brain(MENUS, seed, systems=SYSTEMS["full"], sensory_memory=32, **TRANSFER_OPTIONS[condition])

    def practice(learner, offset, visible):
        return [_train_detour(learner, seed + 6007 * (offset + stage), min(512, trials - start),
                              cue_visible=visible, max_steps=training_steps)
                for stage, start in enumerate(range(0, trials, 512))]

    def probe(learner):
        record = {}
        for cue in ("visible", "brief"):
            visible = cue == "visible"
            paired = _paired_detour_panel(learner, seed + 2001, visible=visible)
            paired["frozen_lesions"] = _detour_gate_controls(learner, seed + 2001, visible=visible, paired=paired)
            record[cue] = paired
        return record

    initial_practice = practice(brain, 0, True)
    initial = probe(brain)
    branches = {}
    for cue in ("visible", "brief"):
        learner = deepcopy(brain)
        later_practice = practice(learner, len(initial_practice), cue == "visible")
        branches[cue] = {"practice": later_practice, "frozen": probe(learner)}
    return {"seed": seed, "condition": condition, "trials_per_phase": trials,
            "training_steps": training_steps, "initial_practice": initial_practice,
            "after_visible_practice": initial, "branches": branches}


def _run_case(case):
    study, seed, trials, condition, variant = case
    if study == "reports":
        return run_reports(seed, trials, condition, variant)
    if study == "transfer":
        return run_transfer(seed, trials, condition, variant)
    return run_detour(seed, trials, condition, variant)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("reports", "detour", "transfer"))
    parser.add_argument("--seeds", type=int, nargs="+", default=(17, 29, 47, 59, 61, 67))
    parser.add_argument("--trials", type=int)
    parser.add_argument("--conditions", nargs="+")
    parser.add_argument("--cues", choices=("visible", "brief"), nargs="+")
    parser.add_argument("--starts", choices=("standard", "mixed"), nargs="+")
    parser.add_argument("--training-steps", type=int)
    parser.add_argument("--readout-control", action="store_true")
    parser.add_argument("--report-warmup", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.training_steps is not None and args.training_steps < 1:
        parser.error("training steps must be positive")
    if args.study == "reports":
        if args.cues is not None or args.starts is not None or args.training_steps is not None:
            parser.error("--cues, --starts and --training-steps apply to detour studies")
        options, default_trials = REPORT_OPTIONS, 512
        variants = product(REPORT_SCHEDULES, (args.readout_control,), (args.report_warmup,))
    else:
        if args.readout_control or args.report_warmup:
            parser.error("--readout-control and --report-warmup apply to the report study")
        if args.study == "transfer":
            if args.cues is not None or args.starts is not None:
                parser.error("transfer uses matched brief and visible probes at the original detour start")
            options, variants = TRANSFER_OPTIONS, (args.training_steps or 10,)
        else:
            options = DETOUR_OPTIONS
            variants = product(args.cues or ("visible", "brief"), args.starts or ("standard",),
                               (args.training_steps or 5,))
        default_trials = 2048
    conditions = args.conditions or tuple(options)
    if args.study == "reports":
        options = options | MAINTENANCE_OPTIONS
    if args.study == "detour":
        options = options | LOCAL_DETOUR_OPTIONS
    if any(condition not in options for condition in conditions):
        parser.error(f"conditions for {args.study} are {', '.join(options)}")
    trials = default_trials if args.trials is None else args.trials
    if trials < 1 or args.jobs < 1:
        parser.error("trials and jobs must be positive")
    if not 0 <= args.report_warmup < trials:
        parser.error("report warm-up must be nonnegative and leave some paired trials")
    cases = list(product((args.study,), args.seeds, (trials,), conditions, variants))
    if args.jobs == 1:
        for case in cases:
            print(dumps(_run_case(case)), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            for result in executor.map(_run_case, cases):
                print(dumps(result), flush=True)


if __name__ == "__main__":
    main()
