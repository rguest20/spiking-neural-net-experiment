"""Private, continuous acquisition and isolated mechanism diagnostics."""

import argparse
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
import json
from random import Random
from unittest.mock import patch

from brain import SpikingBrain
from brain.developing import INTEGRATED_OPTIONS, PREVIOUS_DEFAULTS


MENU = ("left", "right")
LIGHTS = (("lamp:amber", "lamp:violet"), ("lamp:white", "lamp:blue"))
BACKGROUNDS = tuple(f"background:{index}" for index in range(4))
ASSEMBLIES = (("shape:arch", "surface:rough", "edge:dark"),
              ("shape:ring", "surface:smooth", "edge:bright"))
TONES = ("tone:low", "tone:high")
READY = frozenset({"ready"})
FULL = ("short-term", "reward", "replay", "prediction")
CONDITIONS = {
    "associative": (),
    "reward": ("reward",),
    "reward-legacy-credit": ("reward",),
    "reward-pairing-only": ("reward",),
    "reward-capture-only": ("reward",),
    "reward-no-reconsolidation": ("reward",),
    "full": FULL,
    "full-legacy-credit": FULL,
    "full-pairing-only": FULL,
    "full-capture-only": FULL,
    "full-no-reconsolidation": FULL,
    "associative-no-predictive": (),
    "reward-no-predictive": ("reward",),
    "full-no-predictive": FULL,
    "reward-no-bias-credit": ("reward",),
    "full-no-bias-credit": FULL,
    "reward-inhibitory": ("reward",),
    "full-inhibitory": FULL,
    "reward-alarm": ("reward",),
    "full-alarm": FULL,
    "full-fast": FULL,
    "full-seasonal-bundle": FULL,
    "full-integrated": FULL,
    "full-integrated-td": FULL,
    "full-minus-reward": ("short-term", "replay", "prediction"),
}
# Brain defaults are used unless a condition's suffix removes one mechanism,
# restores the earlier rules in full, or adds opt-in inhibitory readout.
LEGACY = {"reward_pairing_decay": None, "reward_tag_capture": 0.0, "reward_reconsolidation": False,
          "predictive_associations": False, "bias_credit": False}
OPTIONS = {
    "legacy-credit": LEGACY,
    "pairing-only": {**LEGACY, "reward_pairing_decay": 0.5, "predictive_associations": True,
                     "bias_credit": True},
    "capture-only": {**LEGACY, "reward_tag_capture": 1.0, "predictive_associations": True,
                     "bias_credit": True},
    "no-reconsolidation": {"reward_reconsolidation": False},
    "no-predictive": {"predictive_associations": False},
    "no-bias-credit": {"bias_credit": False},
    "inhibitory": {"inhibitory_readout": True},
    "alarm": {"reward_alarm_gain": 2.0},
    "fast": {"reward_fast_gain": 10.0},
    "seasonal-bundle": {"reward_fast_gain": 10.0, "conjunctions": True, "reward_attention": True,
                        "conjunction_fast_consolidation": 0.1},
    "integrated": INTEGRATED_OPTIONS,
    "integrated-td": {**INTEGRATED_OPTIONS, "reward_td": True},
}


def make_brain(seed, condition):
    options = next((value for suffix, value in OPTIONS.items() if condition.endswith(suffix)), {})
    if "reward" in CONDITIONS[condition] and not condition.endswith(("integrated", "integrated-td")):
        # Named conditions are defined relative to the pre-integration defaults.
        options = {**PREVIOUS_DEFAULTS, **options}
    if "reward" not in CONDITIONS[condition]:
        options = {key: value for key, value in options.items()
                   if key in ("predictive_associations",)}
    return SpikingBrain((MENU,), seed, associative=True, systems=CONDITIONS[condition], **options)


def credit_selectivity(brain, state, phase, action):
    """Read-only split of actor tags at an outcome: current cue to the chosen motor versus the rest."""
    system = getattr(brain.lattice, "reward_system", None)
    if system is None or action is None:
        return None
    motors = brain.controllers[MENU].motors
    chosen = motors[MENU.index(action)]
    cue = relay(brain, LIGHTS[phase][state])
    clock = brain.lattice.context_clock
    split = {"cue_to_chosen": 0.0, "other_light_to_chosen": 0.0, "to_unchosen": 0.0}
    others = {relay(brain, label) for label in LIGHTS[phase] if (MENU, (label,)) in brain.receptors} - {cue}
    for (source, target), (value, tagged) in system.eligibility.items():
        if target not in motors:
            continue
        value *= system.decay ** (clock - tagged)
        if target != chosen:
            split["to_unchosen"] += value
        elif source == cue:
            split["cue_to_chosen"] += value
        elif source in others:
            split["other_light_to_chosen"] += value
    return split


def observation(phase, state, background):
    return frozenset({LIGHTS[phase][state], BACKGROUNDS[background]})


def cases(held_out):
    return [(state, background) for state in range(2) for background in range(4)
            if (background == state) == held_out]


def practice(learner, schedule, phase, delay, interval):
    """Normal environment loop. The outcome arrives after the learner acts."""
    correct = silent = 0
    split = {}
    for state, background in schedule:
        action = learner.choose(observation(phase, state, background), MENU, learn=True)
        success = action == MENU[state ^ phase]
        correct += success
        silent += action is None
        learner.advance(MENU, delay, learn=True)
        tags = credit_selectivity(learner, state, phase, action)
        for key, value in (tags or {}).items():
            split[key] = split.get(key, 0.0) + value / len(schedule)
        learner.feedback(1.0 if success else -1.0, terminal=True)
        learner.advance(MENU, interval - delay, learn=True)
    return {"correct": correct, "silent": silent, "trials": len(schedule),
            "mean_outcome_tags": {key: round(value, 4) for key, value in split.items()}}


def relay(brain, label):
    position = brain.receptors[MENU, (label,)]
    return -1, position[1]


def panel(brain, phase, seed, *, intervention=None):
    trial_cases = cases(False) + cases(True)
    order = trial_cases * 8
    Random(seed).shuffle(order)
    probe = deepcopy(brain)
    if intervention == "context":
        probe.ablate_context()
    elif intervention == "recurrence":
        probe.ablate_associations()
    report = {}
    for group in ("practiced", "held_out"):
        report[group] = dict(trials=0, correct=0, silent=0, represented=0, actions={})
    for state, background in order:
        cue = observation(phase, state, background)
        group = report["held_out" if state == background else "practiced"]
        group["represented"] += all((MENU, (label,)) in probe.receptors for label in cue)
        action = probe.choose(cue, MENU, learn=False)
        group["trials"] += 1
        group["correct"] += action == MENU[state ^ phase]
        group["silent"] += action is None
        key = f"{state}/{action}"
        group["actions"][key] = group["actions"].get(key, 0) + 1
    return report


def policy_controls(seed):
    schedule = cases(False) * 8 + cases(True) * 8
    rng = Random(seed)
    return {name: {
        "practiced": sum(action() == MENU[state] for state, _ in schedule[:48]),
        "held_out": sum(action() == MENU[state] for state, _ in schedule[48:]),
    } for name, action in (("constant_left", lambda: MENU[0]),
                           ("constant_right", lambda: MENU[1]),
                           ("random", lambda: rng.choice(MENU)))}


def lifetime(seed, condition, blocks, *, reward_delay=0, interval=4):
    brain = make_brain(seed, condition)

    def evaluate(phase):
        return {name: panel(brain, phase, seed + 100 + phase, intervention=intervention)
                for name, intervention in (("natural", None), ("context_cleared", "context"),
                                           ("recurrence_cut", "recurrence"))}

    start = evaluate(0)
    training = []
    for phase in range(2):
        schedule = cases(False) * blocks
        Random(seed + phase).shuffle(schedule)
        training.append(practice(brain, schedule, phase, reward_delay, interval))
        if phase == 0:
            acquired = evaluate(0)
    return {"start": start, "acquired": acquired, "retained": evaluate(0),
            "interfering_acquired": evaluate(1), "training": training,
            "controls": policy_controls(seed), "training_ticks": brain.lattice.context_clock}


@contextmanager
def record_ticks(lattice):
    """Observe actual propagation in a scientific run, without modifying its state."""
    rows = []
    tick = lattice.tick
    effective_weight = lattice.effective_weight

    def observed_tick(*args, **kwargs):
        clock = lattice.context_clock
        incoming = []
        previous = sorted(lattice.spikes)
        pre = {position: (node.potential, node.refractory, node.threshold,
                          node.adaptation, node.membrane_retention, node.adaptation_decay)
               for position, node in lattice.nodes.items()}

        def observed_weight(source, target):
            effective = effective_weight(source, target)
            if lattice.context_clock > clock:
                incoming.append((source, target, lattice.nodes[source].links[target].weight, effective))
            return effective

        with patch.object(lattice, "effective_weight", observed_weight):
            fired = tick(*args, **kwargs)
        rows.append({"tick": lattice.context_clock, "previous": previous, "fired": sorted(fired),
                     "incoming": incoming,
                     "cells": [(position, *state, lattice.last_drive.get(position, 0.0))
                               for position, state in pre.items()]})
        return fired

    with patch.object(lattice, "tick", observed_tick):
        yield rows


def assembly_probe(seed, blocks):
    results = {}
    for gap in (2, 12):
        brain = SpikingBrain((MENU,), seed, associative=True)
        order = [0, 1] * blocks
        for state in order:
            brain.sense(frozenset(ASSEMBLIES[state]), MENU, learn=True)
            brain.advance(MENU, gap if state == 0 else 24 - gap, learn=True)
        groups = [set(relay(brain, label) for label in group) for group in ASSEMBLIES]
        weights = [(source, target, brain.lattice.nodes[source].links[target].weight)
                   for state, group in enumerate(groups) for source in sorted(group)
                   for target in sorted(groups[1 - state])
                   if target in brain.lattice.nodes[source].links]
        probes = {}
        for state, features in enumerate(ASSEMBLIES):
            for intervention in ("natural", "cleared", "cleared_recurrence_cut"):
                clone = deepcopy(brain)
                if intervention != "natural":
                    clone.ablate_context()
                if intervention == "cleared_recurrence_cut":
                    clone.ablate_associations()
                with record_ticks(clone.lattice) as rows:
                    clone.sense(frozenset(features[:1]), MENU, learn=False)
                    clone.advance(MENU, 6, learn=False)
                fired = {position for row in rows for position in row["fired"]}
                probes[f"{state}/{intervention}"] = {
                    "own_recalled": len(fired & groups[state]) - (relay(clone, features[0]) in fired),
                    "other": len(fired & groups[1 - state]), "ticks": rows,
                }
        results[gap] = {"cross_weights": weights, "probes": probes,
                        "training_ticks": brain.lattice.context_clock}
    return results


def credit_probe(seed, gap, pairing=None):
    brain = SpikingBrain((MENU,), seed, systems=("reward",), reward_pairing_decay=pairing, **PREVIOUS_DEFAULTS)
    # Familiarize through observations only. No motor is driven by the harness.
    for light in LIGHTS[0]:
        brain.sense(frozenset({light}), MENU, learn=True)
        brain.advance(MENU, 8, learn=True)
    lattice = brain.lattice
    system = lattice.reward_system
    motors = brain.controllers[MENU].motors

    with record_ticks(lattice) as rows:
        first = brain.choose(frozenset({LIGHTS[0][0]}), MENU, learn=True)
        brain.advance(MENU, gap, learn=True)
        second = brain.choose(frozenset({LIGHTS[0][1]}), MENU, learn=True)
    reward = 1.0 if second == MENU[1] else -1.0
    before = {edge: lattice.nodes[edge[0]].links[edge[1]].weight
              for edge in system.eligibility if edge[1] in motors}
    tags = system.eligibility.copy()
    brain.feedback(reward, terminal=True)
    links = []
    for edge, weight in sorted(before.items()):
        source, target = edge
        value, tagged = tags[edge]
        links.append({"edge": edge, "source_cue": next(
            (label for label in LIGHTS[0] if relay(brain, label) == source), None),
            "motor": MENU[motors.index(target)],
            "tagged_tick": tagged, "tag": value, "weight_before": weight,
            "weight_after": lattice.nodes[source].links[target].weight})
    return {"actions": [first, second], "reward": reward, "error": system.last_prediction_error,
            "feedback_tick": lattice.context_clock, "motor_links": links, "ticks": rows}


def practice_prediction(learner, trials, delay):
    actions = Counter()
    for _ in range(trials):
        action = learner.choose(READY, MENU, learn=True)
        actions[str(action)] += 1
        learner.advance(MENU, delay, learn=True)
        if action is None:
            learner.advance(MENU, 2, learn=True)
        else:
            learner.sense(frozenset({TONES[MENU.index(action)]}), MENU, learn=True)
        learner.advance(MENU, 8 - delay, learn=True)
    return dict(actions)


def prediction_probe(seed, blocks, delay):
    brain = SpikingBrain((MENU,), seed, systems=("prediction", "short-term"))
    # The world plays both tones and background sounds before it offers a choice.
    for label in (*TONES, *(f"ambient:{index}" for index in range(16))):
        brain.sense(frozenset({label}), MENU, learn=True)
        brain.advance(MENU, 4, learn=True)
    actions = practice_prediction(brain, blocks * 6, delay)
    lattice = brain.lattice
    fast = lattice.prediction
    targets = [fast.feature_nodes[relay(brain, label)] for label in TONES]
    copies = [fast.motor_nodes[motor] for motor in brain.controllers[MENU].motors]
    direct_links = [[lattice.nodes[source].links[target].weight
                     if target in lattice.nodes[source].links else None
                     for target in targets] for source in copies]
    probes = []
    policy = deepcopy(brain)
    for _ in range(12):
        action = policy.choose(READY, MENU, learn=False)
        if action is not None:
            expected = MENU.index(action)
            variants = {}
            for variant in ("intact", "unit_transmission", "inhibition_cut", "sequence_cut"):
                clone = deepcopy(policy)
                if variant == "unit_transmission":
                    clone.lattice.dynamics.clear()
                    clone.lattice._transmission_gains.clear()
                elif variant == "inhibition_cut":
                    for node in clone.lattice.nodes.values():
                        if node.inhibitory:
                            for link in node.links.values():
                                link.weight = 0.0
                elif variant == "sequence_cut":
                    clone.ablate_sequences()
                with record_ticks(clone.lattice) as rows:
                    clone.advance(MENU, 8, learn=False)
                fired = {position for row in rows for position in row["fired"]}
                variants[variant] = {"target": targets[expected] in fired,
                                     "off_target": targets[1 - expected] in fired,
                                     "copy_fired": copies[expected] in fired, "ticks": rows}
            probes.append({"action": action, "target_position": targets[expected],
                           "copy_position": copies[expected], "variants": variants})
        policy.advance(MENU, 8, learn=False)
    return {"training_actions": actions, "direct_links": direct_links, "probes": probes,
            "training_ticks": lattice.context_clock}


def run(seed, blocks, *, intervals=(4,), conditions=tuple(CONDITIONS)):
    return {
        "seed": seed,
        "lifetime": {f"interval={interval}/delay={delay}": {
            condition: lifetime(seed, condition, blocks, reward_delay=delay, interval=interval)
            for condition in conditions}
            for interval in intervals for delay in (0, 4) if delay <= interval},
        "assembly": assembly_probe(seed, blocks),
        "credit": {f"gap={gap}/pairing={pairing}": credit_probe(seed, gap, pairing)
                   for gap in (0, 12, 48) for pairing in (None, 0.5)},
        "prediction": {delay: prediction_probe(seed, blocks, delay) for delay in (0, 6)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 47, 59, 61, 67])
    parser.add_argument("--blocks", type=int, default=24)
    parser.add_argument("--intervals", nargs="+", type=int, default=[4],
                        help="environmental ticks from each choice to the next")
    parser.add_argument("--conditions", nargs="+", choices=tuple(CONDITIONS), default=tuple(CONDITIONS))
    args = parser.parse_args()
    if args.blocks < 1:
        parser.error("--blocks must be positive")
    if any(interval < 0 for interval in args.intervals):
        parser.error("--intervals must be nonnegative")
    print(json.dumps([run(seed, args.blocks, intervals=tuple(args.intervals), conditions=tuple(args.conditions))
                      for seed in args.seeds]))


if __name__ == "__main__":
    main()
