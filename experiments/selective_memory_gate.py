"""Test keeping one card while discarding or replacing another."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
from json import dumps
from random import Random

from brain import create_brain


MOVE = ("empty-slot",)
REPORT = ("report-amber", "report-blue")
SLOTS = ("left", "right")
COLORS = ("amber", "blue")
HOLD = 16
HELD_OUT_PAIR = (1, 0)
OPTIONS = {
    "hold": {"memory_action_reset": False},
    "global": {"learned_memory_release": True},
    "local": {"learned_memory_release": True, "memory_release_scope": "local"},
}
OPTIONS["local-gumbel"] = {**OPTIONS["local"], "local_gate_noise": "gumbel"}


def _card(slot, color):
    return f"{SLOTS[slot]}:{COLORS[color]}"


def _held(brain, card):
    receptor = brain.research.receptor(REPORT, (card,))
    return receptor is not None and (-9, receptor[1]) in brain.research.spikes


def _episode(brain, colors, emptied, delay, *, learn, replacement=None, report_slot=None):
    retained = 1 - emptied
    cards = tuple(_card(slot, color) for slot, color in enumerate(colors))
    brain.advance(REPORT, HOLD + 2, learn=learn)
    brain.sense(frozenset(cards), REPORT, learn=learn)
    loaded = not learn and all(_held(brain, card) for card in cards)
    moved = brain.choose(frozenset({f"empty:{SLOTS[emptied]}"}), MOVE, learn=learn) == MOVE[0]
    brain.advance(REPORT, 1, learn=learn)
    observations = {}
    if not learn:
        kept = _held(brain, cards[retained])
        cleared = not _held(brain, cards[emptied])
        observations.update(kept=kept, cleared=cleared, selective=loaded and kept and cleared)
    if replacement is None:
        query = "report:remaining"
        expected = colors[retained]
    else:
        new_card = _card(emptied, replacement)
        brain.sense(frozenset({new_card}), REPORT, learn=learn)
        query = f"report:{SLOTS[report_slot]}"
        expected = replacement if report_slot == emptied else colors[retained]
    brain.advance(REPORT, delay, learn=learn)
    if not learn and replacement is not None and replacement != colors[emptied]:
        observations["updated_holds"] = (_held(brain, cards[retained]) and _held(brain, new_card)
                                         and not _held(brain, cards[emptied]))
    reported = brain.choose(frozenset({query}), REPORT, learn=learn)
    correct = moved and reported == REPORT[expected]
    if learn:
        brain.feedback(1.0 if correct else -1.0, terminal=True)
    return {"moved": moved, "correct": correct, **observations}


def _schedule(delays, replacement):
    values = tuple(product(range(len(COLORS)), repeat=len(SLOTS)))
    if replacement:
        return list(product(values, range(len(SLOTS)), delays, range(len(COLORS)), range(len(SLOTS))))
    return [(colors, emptied, delay, None, None)
            for colors, emptied, delay in product(values, range(len(SLOTS)), delays)]


def _silence_release(brain):
    for _, release in brain.research.lattice.local_memory_gates.values():
        for target in brain.research.nodes[release].links:
            brain.research.set_link(release, target, weight=0.0)


def _assess(brain, seed, *, replacement=False, lesion=False):
    frozen = deepcopy(brain)
    frozen.rng.seed(seed)
    if lesion:
        _silence_release(frozen)
    panel = _schedule((2, 4, 7), replacement)
    Random(seed).shuffle(panel)
    counts = {slot: {"trials": 0} for slot in SLOTS}
    for colors, emptied, delay, new_color, report_slot in panel:
        record = counts[SLOTS[emptied]]
        record["trials"] += 1
        result = _episode(frozen, colors, emptied, delay, learn=False, replacement=new_color,
                          report_slot=report_slot)
        for key, value in result.items():
            record[key] = record.get(key, 0) + value
        if report_slot is not None:
            report_key = "replacement" if report_slot == emptied else "original"
            record[f"{report_key}_correct"] = record.get(f"{report_key}_correct", 0) + result["correct"]
    return counts


def _assess_swapped_signal(brain, seed, *, lesion=False, heldout=False):
    counts = {"pairs": 0, "both_selective": 0, "both_correct": 0, "both_selective_and_correct": 0}
    card_pairs = (HELD_OUT_PAIR,) if heldout else tuple(product(range(len(COLORS)), repeat=len(SLOTS)))
    if lesion:
        brain = deepcopy(brain)
        _silence_release(brain)
    for index, (colors, delay) in enumerate(product(card_pairs, (2, 4, 7))):
        results = []
        for emptied in range(len(SLOTS)):
            frozen = deepcopy(brain)
            frozen.rng.seed(seed + index)
            results.append(_episode(frozen, colors, emptied, delay, learn=False))
        selective = all(r["selective"] and r["moved"] for r in results)
        correct = all(r["correct"] for r in results)
        counts["pairs"] += 1
        counts["both_selective"] += selective
        counts["both_correct"] += correct
        counts["both_selective_and_correct"] += selective and correct
    return counts


def _assess_replacement_pair(brain, seed, *, lesion=False):
    if lesion:
        brain = deepcopy(brain)
        _silence_release(brain)
    counts = {"pairs": 0, "both_correct": 0, "updated_holds": 0, "both_correct_with_updated_holds": 0}
    panel = product(product(range(len(COLORS)), repeat=len(SLOTS)), range(len(SLOTS)), (2, 4, 7))
    for index, (colors, emptied, delay) in enumerate(panel):
        results = []
        for report_slot in range(len(SLOTS)):
            frozen = deepcopy(brain)
            frozen.rng.seed(seed + index)
            results.append(_episode(frozen, colors, emptied, delay, learn=False,
                                    replacement=1 - colors[emptied], report_slot=report_slot))
        correct = all(r["correct"] for r in results)
        updated = all(r["moved"] and r["updated_holds"] for r in results)
        counts["pairs"] += 1
        counts["both_correct"] += correct
        counts["updated_holds"] += updated
        counts["both_correct_with_updated_holds"] += updated and correct
    return counts


def _practice(brain, seed, trials, *, replacement=False, heldout=False):
    rng = Random(seed)
    schedule = _schedule((1, 2, 3), replacement)
    if heldout:
        schedule = [trial for trial in schedule if trial[0] != HELD_OUT_PAIR]
    for index in range(trials):
        if index % len(schedule) == 0:
            rng.shuffle(schedule)
        colors, emptied, delay, new_color, report_slot = schedule[index % len(schedule)]
        _episode(brain, colors, emptied, delay, learn=True, replacement=new_color, report_slot=report_slot)


def _single_card_report(brain, slot, color, delay, *, learn):
    brain.advance(REPORT, HOLD + 2, learn=learn)
    brain.sense(frozenset({_card(slot, color)}), REPORT, learn=learn)
    # Match the three ticks of choosing and the one tick after the move.
    brain.advance(REPORT, 4 + delay, learn=learn)
    reported = brain.choose(frozenset({"report:remaining"}), REPORT, learn=learn)
    correct = reported == REPORT[color]
    if learn:
        brain.feedback(1.0 if correct else -1.0, terminal=True)
    return correct


def _warmup(brain, seed, trials):
    schedule = list(product(range(len(SLOTS)), range(len(COLORS)), (1, 2, 3)))
    rng = Random(seed)
    for index in range(trials):
        if index % len(schedule) == 0:
            rng.shuffle(schedule)
        _single_card_report(brain, *schedule[index % len(schedule)], learn=True)
    frozen = deepcopy(brain)
    frozen.rng.seed(seed + 100)
    return sum(_single_card_report(frozen, *trial, learn=False)
               for trial in product(range(len(SLOTS)), range(len(COLORS)), (2, 4, 7)))


def run(seed, condition, trials, revision_trials=0, warmup_trials=0, heldout=False):
    brain = create_brain((MOVE, REPORT), seed, systems=("reward",), sensory_memory=HOLD,
                         conjunctions=False, **OPTIONS[condition])
    probe_seed = seed + 2000
    untrained = _assess(brain, probe_seed)
    warmup_correct = _warmup(brain, seed + 4000, warmup_trials) if warmup_trials else None
    _practice(brain, seed + 1000, trials - warmup_trials, heldout=heldout)
    discard = _assess(brain, probe_seed)
    swapped = _assess_swapped_signal(brain, probe_seed)
    local = brain.memory_release_scope == "local"
    lesion = _assess(brain, probe_seed, lesion=True) if local else None
    swapped_lesion = _assess_swapped_signal(brain, probe_seed, lesion=True) if local else None
    heldout_probe = _assess_swapped_signal(brain, probe_seed, heldout=True) if heldout else None
    revision = None
    if revision_trials:
        _practice(brain, seed + 3000, revision_trials, replacement=True, heldout=heldout)
        revision = {
            "replacement": _assess(brain, probe_seed, replacement=True),
            "replacement_pairs": _assess_replacement_pair(brain, probe_seed),
            "discard_retained": _assess(brain, probe_seed),
            "swapped_signal_retained": _assess_swapped_signal(brain, probe_seed),
        }
        if local:
            revision["release_lesion"] = _assess(brain, probe_seed, replacement=True, lesion=True)
            revision["replacement_pair_lesion"] = _assess_replacement_pair(brain, probe_seed, lesion=True)
    return {"seed": seed, "condition": condition, "trials": trials, "revision_trials": revision_trials,
            "warmup_trials": warmup_trials, "warmup_correct": warmup_correct, "untrained": untrained,
            "discard": discard, "swapped_signal": swapped, "swapped_signal_lesion": swapped_lesion,
            "heldout_pair": heldout_probe,
            "release_lesion": lesion, "revision": revision}


def _run_case(case):
    return run(*case)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=(17, 29, 47, 59, 61, 67))
    parser.add_argument("--trials", type=int, default=1024)
    parser.add_argument("--revision-trials", type=int, default=0)
    parser.add_argument("--warmup-trials", type=int, default=0)
    parser.add_argument("--hold-out-pair", action="store_true")
    parser.add_argument("--conditions", choices=tuple(OPTIONS), nargs="+", default=tuple(OPTIONS))
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.trials < 1 or args.revision_trials < 0 or args.jobs < 1:
        parser.error("jobs and trials must be positive, and revision trials must be nonnegative")
    if not 0 <= args.warmup_trials < args.trials:
        parser.error("warm-up trials must be nonnegative and leave some discard trials")
    cases = product(args.seeds, args.conditions, (args.trials,), (args.revision_trials,),
                    (args.warmup_trials,), (args.hold_out_pair,))
    if args.jobs == 1:
        for case in cases:
            print(dumps(_run_case(case)), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            for result in executor.map(_run_case, cases):
                print(dumps(result), flush=True)


if __name__ == "__main__":
    main()
