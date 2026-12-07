"""Measure organic growth and experimental, intentionally lossy sleep retirement.

Run ``python3 -m experiments.organic_sleep_audit --seeds 1 2 3``.
The environment owns arbitrary cue/action associations and scalar rewards.
Retirement uses only local firing age and outgoing synaptic efficacy, not
environment answers. The exploratory threshold exceeds initial contact weights;
the brain's opt-in API defaults to a lower threshold. Forgetting is permitted.
Unfamiliar combinations reuse a familiar cue plus unrewarded novel features.
Unseen pair channels, and retired novel features, may be ignored while frozen:
this is not evidence of unfamiliar-rule transfer. Timing and peak traced memory
cover the entire audit, including matched clones and evaluation, not brain-only memory.
"""

import argparse
from copy import deepcopy
import json
from random import Random
from time import perf_counter
import tracemalloc

from brain.cooperative import CreditRelay
from brain.spiking_brain import SpikingBrain


ACTIONS = ("left", "right")


def structure(brain):
    """Count connectivity and retained state, not task relevance or importance."""
    lattice = brain.lattice
    sensory = {position for copies in brain._receptor_copies.values() for position in copies}
    motors = {position for controller in brain.controllers.values() for position in controller.motors}
    referenced = {target for node in lattice.nodes.values()
                  for target in (*node.neighbours, *node.links)}
    for node in lattice.nodes.values():
        if node.fanout is not None:
            referenced.update(node.fanout.targets)
    relays = [node for node in lattice.nodes.values() if isinstance(node, CreditRelay)]
    # Even a disconnected cell may retain local knowledge; this is only an
    # upper bound on deletions, not a pruning authorization.
    isolated = sum(
        position not in sensory | motors | referenced
        and not node.neighbours and not node.links and node.fanout is None
        for position, node in lattice.nodes.items()
    )
    return {
        "nodes": len(lattice.nodes),
        "receptors": len(brain._shared_receptors),
        "links": sum(len(node.links) for node in lattice.nodes.values()),
        "relays": len(relays),
        "membrane_quiescent_relays": sum(not (node.potential or node.refractory or node.adaptation)
                                        for node in relays),
        "context_active_relays": sum(
            lattice._context_activity(position) > 0
            for position, node in lattice.nodes.items() if isinstance(node, CreditRelay)
        ),
        "connected_relays": sum(bool(node.links) for node in relays),
        "stable_relays": sum(any(getattr(link, "stable", 0.0) > 0 for link in node.links.values())
                            for node in relays),
        "isolated_noninterface_upper_bound": isolated,
    }


def frozen(brain, visits, seed):
    probe = deepcopy(brain)
    probe.rng.seed(seed)
    nodes = len(probe.lattice.nodes)
    answers = [probe.choose(features, ACTIONS, learn=False) for features, _ in visits]
    if len(probe.lattice.nodes) != nodes:
        raise AssertionError("frozen evaluation grew the brain")
    return {
        "correct": sum(answer == target for answer, (_, target) in zip(answers, visits, strict=True)),
        "trials": len(visits),
        "quiet": sum(answer is None for answer in answers),
        "answers": answers,
    }


def run(seed, **options):
    """Measure the full matched study; do not disturb an existing memory tracer."""
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    started = perf_counter()
    try:
        result = _run(seed, **options)
        _, peak = tracemalloc.get_traced_memory()
        result["elapsed_seconds"] = round(perf_counter() - started, 4)
        result["peak_traced_mib"] = round(peak / 2**20, 4)
        return result
    finally:
        if not was_tracing:
            tracemalloc.stop()


def _run(seed, *, lessons=160, novelty=16, probes=40, max_weight=0.13,
         min_idle_ticks=30, max_channels=8):
    if min(lessons, novelty, probes) < 1:
        raise ValueError("lessons, novelty and probes must be positive")
    environment = Random(seed)
    cues = tuple(frozenset((f"cue:{index}",)) for index in range(4))
    targets = list(ACTIONS) * 2
    environment.shuffle(targets)
    associations = tuple(zip(cues, targets, strict=True))
    visits = [environment.choice(associations) for _ in range(probes)]
    # New combinations of already observed symbols, never used for training.
    unfamiliar = [(cue | {f"novel:{index % novelty}"}, target)
                  for index, (cue, target) in enumerate(visits)]
    brain = SpikingBrain((ACTIONS,), seed + 1000)
    initial = structure(brain)
    untrained = frozen(brain, visits, seed + 2000)
    for _ in range(lessons):
        cue, target = environment.choice(associations)
        action = brain.choose(cue, ACTIONS, learn=True)
        brain.feedback(1.0 if action == target else -1.0, terminal=True)
    learned = structure(brain)
    # Unrewarded sensory experience demonstrates growth independently of
    # performance. No feature is retained or discarded based on its reward.
    for index in range(novelty):
        brain.sense(frozenset((f"novel:{index}",)), ACTIONS, learn=True)
    brain.advance(ACTIONS, min_idle_ticks, learn=False)
    grown = structure(brain)
    before = frozen(brain, visits, seed + 2000)
    control = deepcopy(brain)
    slept = deepcopy(brain)
    control.sleep()
    retirement = slept.sleep(compact=True, min_idle_ticks=min_idle_ticks,
                             max_weight=max_weight, max_channels=max_channels)
    # Both conditions have identical consolidation and transient resets.
    # Only the opt-in condition retires eligible channels.
    after_control = frozen(control, visits, seed + 2000)
    after_sleep = frozen(slept, visits, seed + 2000)
    moved_control = frozen(control, unfamiliar, seed + 3000)
    moved_sleep = frozen(slept, unfamiliar, seed + 3000)
    regrown = deepcopy(slept)
    for index in range(novelty):
        regrown.sense(frozenset((f"novel:{index}",)), ACTIONS, learn=True)
    relearning_rng = Random(seed + 5000)
    relearning_lessons = [relearning_rng.choice(associations) for _ in range(lessons)]
    relearned_control, relearned_sleep = deepcopy(control), deepcopy(slept)
    for condition in (relearned_control, relearned_sleep):
        condition.rng.seed(seed + 6000)
        for cue, target in relearning_lessons:
            action = condition.choose(cue, ACTIONS, learn=True)
            condition.feedback(1.0 if action == target else -1.0, terminal=True)
    after_relearning_control = frozen(relearned_control, visits, seed + 2000)
    after_relearning_sleep = frozen(relearned_sleep, visits, seed + 2000)
    random_policy = Random(seed + 4000)
    random_correct = sum(random_policy.choice(ACTIONS) == target for _, target in visits)
    return {
        "seed": seed,
        "lessons": lessons,
        "novel_observations": novelty,
        "policy": {"max_weight": max_weight, "min_idle_ticks": min_idle_ticks,
                   "max_channels": max_channels},
        "initial": initial,
        "after_learning": learned,
        "after_novelty": grown,
        "after_sleep": structure(slept),
        "after_control_sleep": structure(control),
        "after_reexposure": structure(regrown),
        "after_relearning": structure(relearned_sleep),
        "relearning_control": {key: value for key, value in after_relearning_control.items()
                              if key != "answers"},
        "relearning_compacted": {key: value for key, value in after_relearning_sleep.items()
                                if key != "answers"},
        "untrained": {key: value for key, value in untrained.items() if key != "answers"},
        "random_correct": random_correct,
        "before_sleep": {key: value for key, value in before.items() if key != "answers"},
        "control_retention": {key: value for key, value in after_control.items() if key != "answers"},
        "sleep_retention": {key: value for key, value in after_sleep.items() if key != "answers"},
        "unfamiliar_retention": {key: value for key, value in moved_sleep.items() if key != "answers"},
        "control_unfamiliar": {key: value for key, value in moved_control.items() if key != "answers"},
        "matched_retention": after_control == after_sleep,
        "matched_unfamiliar": moved_control == moved_sleep,
        "compacted_nodes": retirement["retired_nodes"],
        "retired_keys": sorted(set(brain._shared_receptors) - set(slept._shared_receptors)),
        "retired_node_types": "one fixed sensory node and its credit relay per copy of each retired channel",
        "compaction_implemented": True,
        "limitation": "Retirement forgets channel state; small frozen scores do not establish redundancy or transfer.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=(1, 2, 3))
    parser.add_argument("--lessons", type=int, default=160)
    parser.add_argument("--novelty", type=int, default=16)
    parser.add_argument("--probes", type=int, default=40)
    parser.add_argument("--max-weight", type=float, default=0.13)
    parser.add_argument("--min-idle-ticks", type=int, default=30)
    parser.add_argument("--max-channels", type=int, default=8)
    args = parser.parse_args()
    for seed in args.seeds:
        print(json.dumps(run(seed, lessons=args.lessons, novelty=args.novelty, probes=args.probes,
                             max_weight=args.max_weight, min_idle_ticks=args.min_idle_ticks,
                             max_channels=args.max_channels),
                         sort_keys=True))


if __name__ == "__main__":
    main()
