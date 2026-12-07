"""Test reward learning conditioned on the temporal state of one spiking lattice."""

import argparse
import json
from collections import defaultdict
from copy import deepcopy
from random import Random

from brain.cooperative import CooperativeBrain
from brain.sleep_replay import LABILE_LIMIT
from brain.temporal_context import (
    DEFAULT_DEPRESSION_RATE, DEFAULT_STABLE_DECAY_RATE, TemporalReservoir,
)


MENU = ("press-left", "press-right", "press-up")
QUERY = frozenset({"door:closed", "switch:ready"})
HISTORIES = {
    "amber-first": ("event:amber", "event:cedar"),
    "cedar-first": ("event:cedar", "event:amber"),
    "birch-last": ("event:birch", "event:pine"),
}
TARGET = {"amber-first": MENU[0], "cedar-first": MENU[1]}
BASE_HISTORIES = tuple(TARGET)


def begin(brain, reservoir):
    reservoir.reset_activity(brain)


def present_event(brain, reservoir, feature, rng, clutter, gap, noise_start, *, learn):
    marks = {feature}
    marks.update(f"noise:{value}" for value in rng.sample(range(noise_start, noise_start + 16), clutter))
    reservoir.present(brain, MENU, frozenset(marks), gap=gap, learn=learn)


def choose(brain, reservoir, rng, *, history, target, learn, clutter, variable_gap,
           reset_before_query=False, reverse_history=False, misleading=0.0, noise_start=0, payoffs=None):
    begin(brain, reservoir)
    events = HISTORIES[history][::-1] if reverse_history else HISTORIES[history]
    for feature in events:
        gap = rng.randint(1, 5) if variable_gap else 2
        present_event(brain, reservoir, feature, rng, clutter, gap, 0 if learn else 16, learn=learn)
    if reset_before_query:
        reservoir.reset_activity(brain)
    reservoir.present(brain, MENU, QUERY, gap=0, learn=learn)
    action = brain.motor_step(MENU, learn=learn)
    if learn:
        reward = payoffs.get(action, -1.0) if payoffs is not None else (1.0 if action == target else -1.0)
        if rng.random() < misleading:
            reward = -reward
        brain.feedback(reward, terminal=True)
    return action


def train(brain, reservoir, rng, trials, *, clutter=0, variable_gap=False, misleading=0.0,
          mapping=None, histories=BASE_HISTORIES, sleeps=True):
    mapping = TARGET if mapping is None else mapping
    for index in range(trials):
        history = rng.choice(histories)
        choose(brain, reservoir, rng, history=history, target=mapping[history], learn=True,
               clutter=clutter, variable_gap=variable_gap, misleading=misleading)
        if sleeps and (index + 1) % 16 == 0:
            brain.sleep()


def evaluate(brain, reservoir, seed, *, trials=48, clutter=0, variable_gap=False,
             reset_before_query=False, reverse_history=False, mapping=None, histories=None):
    copy = deepcopy(brain)
    copy.rng.seed(seed + 41)
    rng = Random(seed)
    mapping = TARGET if mapping is None else mapping
    histories = BASE_HISTORIES if histories is None else tuple(histories)
    counts = defaultdict(lambda: {"correct": 0, "trials": 0})
    for index in range(trials):
        history = histories[index % len(histories)]
        target = mapping[history]
        action = choose(copy, reservoir, rng, history=history, target=target, learn=False,
                        clutter=clutter, variable_gap=variable_gap,
                        reset_before_query=reset_before_query, reverse_history=reverse_history, noise_start=0)
        counts[history]["correct"] += action == target
        counts[history]["trials"] += 1
    return dict(counts)


def summarize(scores):
    correct = sum(cell["correct"] for cell in scores.values())
    trials = sum(cell["trials"] for cell in scores.values())
    return {"correct": correct, "trials": trials, "by_history": scores}


def evaluate_indistinguishable(brain, reservoir, seed, trials=48):
    """Present an identical sensory history with two externally different answers."""
    copy = deepcopy(brain)
    copy.rng.seed(seed + 41)
    rng = Random(seed)
    correct = 0
    for index in range(trials):
        target = MENU[index % len(MENU)]
        action = choose(copy, reservoir, rng, history="amber-first", target=target, learn=False,
                        clutter=0, variable_gap=False, noise_start=16)
        correct += action == target
    return {"correct": correct, "trials": trials}


def run(seed, *, trials, clutter, variable_gap, misleading, sleep_every=True, extensions=True,
        plasticity="balanced", depression_rate=None, stable_decay_rate=None, normalization_scale=1.0,
        homeostatic_topology=False):
    modes = {"potentiation-only", "balanced", "normalized", "balanced-normalized"}
    if plasticity not in modes:
        raise ValueError(f"plasticity must be one of {sorted(modes)}")
    depression_enabled = plasticity in {"balanced", "balanced-normalized"}
    normalize_outgoing = plasticity in {"normalized", "balanced-normalized"}
    depression_rate = (
        DEFAULT_DEPRESSION_RATE if depression_rate is None else depression_rate
    ) if depression_enabled else 0.0
    stable_decay_rate = (
        DEFAULT_STABLE_DECAY_RATE if stable_decay_rate is None else stable_decay_rate
    ) if depression_enabled else 0.0
    brain = CooperativeBrain((MENU,), seed, plasticity="aversive", exploration="leaky-homeostatic",
                             homeostatic_topology=homeostatic_topology)
    reservoir = TemporalReservoir.attach(
        brain, MENU, seed ^ 0x314159,
        depression_rate=depression_rate, stable_decay_rate=stable_decay_rate,
        normalize_outgoing=normalize_outgoing, normalization_scale=normalization_scale,
    )
    rng = Random(seed + 1)
    first_trials = trials // 2
    train(brain, reservoir, rng, first_trials, clutter=clutter, variable_gap=variable_gap,
          misleading=misleading, histories=("amber-first",), sleeps=sleep_every)
    first_context = summarize(evaluate(brain, reservoir, seed + 100, trials=24,
                                       histories=("amber-first",), clutter=clutter,
                                       variable_gap=variable_gap))
    train(brain, reservoir, rng, trials - first_trials, clutter=clutter, variable_gap=variable_gap,
          misleading=misleading, histories=("cedar-first",), sleeps=sleep_every)
    extensions_report = {}
    if extensions:
        adaptation = deepcopy(brain)
        adaptation_reservoir = deepcopy(reservoir)
        revised = {"amber-first": MENU[2], "cedar-first": MENU[1]}
        train(adaptation, adaptation_reservoir, Random(seed + 301), max(256, trials // 2), clutter=clutter,
              variable_gap=variable_gap, mapping=revised, sleeps=sleep_every)
        extensions_report["within_sequence_rule_revision"] = summarize(evaluate(
            adaptation, adaptation_reservoir, seed + 700, clutter=clutter, variable_gap=variable_gap,
            mapping=revised,
        ))

        revisit = deepcopy(brain)
        revisit_reservoir = deepcopy(reservoir)
        rng = Random(seed + 401)
        for index in range(max(128, trials // 8)):
            choose(revisit, revisit_reservoir, rng, history="birch-last", target=None, learn=True,
                   clutter=clutter, variable_gap=variable_gap, payoffs={MENU[0]: -1, MENU[1]: -1})
            if sleep_every and (index + 1) % 16 == 0:
                revisit.sleep()
        train(revisit, revisit_reservoir, rng, max(256, trials // 4), clutter=clutter,
              variable_gap=variable_gap, histories=("cedar-first",), sleeps=sleep_every)
        improved_mapping = {"birch-last": MENU[0]}
        revisit_before = evaluate(revisit, revisit_reservoir, seed + 800, trials=24,
                                  histories=("birch-last",), mapping=improved_mapping)
        for index in range(max(256, trials)):
            choose(revisit, revisit_reservoir, rng, history="birch-last", target=MENU[0], learn=True,
                   clutter=clutter, variable_gap=variable_gap, payoffs={MENU[0]: 1, MENU[1]: -1})
            if sleep_every and (index + 1) % 16 == 0:
                revisit.sleep()
        revisit_after = evaluate(revisit, revisit_reservoir, seed + 800, trials=24,
                                 histories=("birch-last",), mapping=improved_mapping)
        preferred_after_revisit = evaluate(revisit, revisit_reservoir, seed + 801, trials=24,
                                           histories=("cedar-first",), mapping=TARGET)
        extensions_report["revisit_after_reward_improvement"] = {
            "before_improvement": summarize(revisit_before), "after_improvement": summarize(revisit_after),
            "preferred_context_after_return": summarize(preferred_after_revisit),
            "prior_preferred_action": MENU[1], "improved_action": MENU[0],
        }
    panels = {
        "normal_return": summarize(evaluate(
            brain, reservoir, seed + 100, clutter=clutter, variable_gap=variable_gap,
        )),
        "reset_recurrent_state": summarize(evaluate(
            brain, reservoir, seed + 100, clutter=clutter, variable_gap=variable_gap, reset_before_query=True,
        )),
        "reversed_order_under_original_rule": summarize(evaluate(
            brain, reservoir, seed + 100, clutter=clutter, variable_gap=variable_gap, reverse_history=True,
        )),
        "reversed_order_under_reversed_rule": summarize(evaluate(
            brain, reservoir, seed + 100, clutter=clutter, variable_gap=variable_gap, reverse_history=True,
            mapping={"amber-first": MENU[1], "cedar-first": MENU[0]},
        )),
        "indistinguishable_context": evaluate_indistinguishable(brain, reservoir, seed + 100),
    }
    isolated = deepcopy(brain)
    isolated_reservoir = deepcopy(reservoir)
    isolated_reservoir.disconnect_recurrence(isolated)
    panels["recurrent_path_cut"] = summarize(evaluate(
        isolated, isolated_reservoir, seed + 100, clutter=clutter, variable_gap=variable_gap,
    ))
    recurrent_synapses = [brain.lattice.nodes[source].links[target]
                          for source in reservoir.cells for target in reservoir.cells
                          if target in brain.lattice.nodes[source].links]
    plasticity_state = {
        "recurrent_synapses": len(recurrent_synapses),
        "labile_at_cap": sum(link.labile >= LABILE_LIMIT - 1e-6 for link in recurrent_synapses),
        "mean_labile": round(sum(link.labile for link in recurrent_synapses) / len(recurrent_synapses), 4),
        "mean_stable": round(sum(link.stable for link in recurrent_synapses) / len(recurrent_synapses), 4),
        "nonzero_contradictions": sum(link.contradictions > 0 for link in recurrent_synapses),
    }
    return {
        "seed": seed, "training_trials": trials, "clutter_marks": clutter,
        "variable_timing": variable_gap, "misleading_outcome_rate": misleading,
        "sleep_enabled": sleep_every, "local_plasticity": plasticity,
        "depression_rate": depression_rate, "stable_decay_rate": stable_decay_rate,
        "outgoing_normalization": normalize_outgoing, "normalization_scale": normalization_scale,
        "homeostatic_topology": homeostatic_topology,
        "recurrent_plasticity_state": plasticity_state,
        "topology": brain.lattice.topology.summary() if brain.lattice.topology is not None else None,
        "first_context_before_second": first_context, "scores": panels,
        "within_sequence_rule_revision": extensions_report.get("within_sequence_rule_revision"),
        **extensions_report,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=(17, 29, 47, 59))
    parser.add_argument("--trials", type=int, default=12_000)
    parser.add_argument("--clutter", type=int, default=0)
    parser.add_argument("--variable-gap", action="store_true")
    parser.add_argument("--misleading", type=float, default=0.0)
    parser.add_argument("--no-sleep", action="store_true")
    parser.add_argument("--plasticity", choices=("potentiation-only", "balanced", "normalized",
                                                  "balanced-normalized"), default="balanced",
                        help="local depression and/or outgoing weight normalization")
    parser.add_argument("--depression-rate", type=float,
                        help=f"local pre-active/post-silent labile decrement (default: {DEFAULT_DEPRESSION_RATE})")
    parser.add_argument("--stable-decay-rate", type=float,
                        help=f"slow stable decrement after repeated contradiction (default: {DEFAULT_STABLE_DECAY_RATE})")
    parser.add_argument("--normalization-scale", type=float, default=1.0,
                        help="multiple of the initial outgoing labile-weight budget (default: 1.0)")
    parser.add_argument("--acquisition-only", action="store_true",
                        help="omit mapping revision and delayed revisit branches")
    parser.add_argument("--homeostatic-topology", action="store_true",
                        help="compare local sleep-time grid growth and contraction")
    args = parser.parse_args()
    if (args.trials < 1 or args.clutter < 0 or not 0 <= args.misleading < 0.5
            or (args.depression_rate is not None and args.depression_rate < 0)
            or (args.stable_decay_rate is not None and not 0 <= args.stable_decay_rate < 1)
            or args.normalization_scale <= 0):
        parser.error("invalid trials, clutter, misleading rate, or plasticity rate")
    for seed in args.seeds:
        print(json.dumps(run(seed, trials=args.trials, clutter=args.clutter,
                             variable_gap=args.variable_gap, misleading=args.misleading,
                             sleep_every=not args.no_sleep, extensions=not args.acquisition_only,
                             plasticity=args.plasticity, depression_rate=args.depression_rate,
                             stable_decay_rate=args.stable_decay_rate,
                             normalization_scale=args.normalization_scale,
                             homeostatic_topology=args.homeostatic_topology)), flush=True)


if __name__ == "__main__":
    main()
