"""Longitudinal probes for acquisition, interference, and retention.

Each task is an ordinary sensory/action/reward environment. A and B reuse the
same stimulus and action channels but provide different visible context cues;
their mappings conflict. C uses unfamiliar stimulus channels. Probes operate on
frozen copies and never feed outcomes back to the learner.
"""

import argparse
from copy import deepcopy
import json
from random import Random

from brain import create_brain
from brain.diagnostics import size
from brain.options import PREVIOUS_DEFAULTS, STABILITY_PREVIOUS, add_config_arguments, config_selections


MENU = ("left", "right")
BACKGROUNDS = tuple(f"background:{index}" for index in range(8))
TASKS = {
    "A": {"context": "task-context:amber", "stimuli": ("shape:circle", "shape:triangle"), "flip": 0},
    "B": {"context": "task-context:violet", "stimuli": ("shape:circle", "shape:triangle"), "flip": 1},
    "C": {"context": "task-context:striped", "stimuli": ("texture:rough", "texture:smooth"), "flip": 0},
    "D": {"context": "task-context:checked", "stimuli": ("tone:low", "tone:high"), "flip": 1},
}
FULL = ("short-term", "reward", "replay", "prediction")
CONDITIONS = {
    "full": {},
    "full-no-reconsolidation": {**PREVIOUS_DEFAULTS, "reward_reconsolidation": False},
    "full-synaptic-inertia-1": {"synaptic_inertia": 1.0},
    "full-synaptic-inertia-4": {"synaptic_inertia": 4.0},
    "full-synaptic-inertia-16": {"synaptic_inertia": 16.0},
    "full-synaptic-inertia-32": {"synaptic_inertia": 32.0},
    "full-synaptic-inertia-64": {"synaptic_inertia": 64.0},
    "full-synaptic-inertia-128": {"synaptic_inertia": 128.0},
    "full-synaptic-inertia-256": {"synaptic_inertia": 256.0},
    "full-synaptic-inertia-512": {"synaptic_inertia": 512.0},
    "full-temporal-context-512": {"synaptic_inertia": 512.0, "temporal_context": True},
    "full-uncertainty-pause-512": {"synaptic_inertia": 512.0, "uncertainty_pause": True},
    "full-context-and-pause-512": {"synaptic_inertia": 512.0, "temporal_context": True, "uncertainty_pause": True},
    "full-synaptic-asymmetry-512": {"synaptic_inertia": 512.0, "synaptic_asymmetry": True,
                                    "synaptic_error_release": True},
    "full-synaptic-soft-asymmetry-512": {"synaptic_inertia": 512.0, "synaptic_asymmetry": True,
                                        "synaptic_soft_bounds": True},
    "full-synaptic-soft-asymmetry-context-release-512": {
        "synaptic_inertia": 512.0, "synaptic_asymmetry": True, "synaptic_soft_bounds": True,
        "synaptic_error_release": True,
    },
    "full-synaptic-asymmetry-no-release-512": {"synaptic_inertia": 512.0, "synaptic_asymmetry": True},
}
DEFAULT_CHECKPOINTS = (0, 64, 128, 256, 512, 1024, 2048, 4096)


def observation(task, state, rng):
    spec = TASKS[task]
    return frozenset({spec["context"], spec["stimuli"][state], rng.choice(BACKGROUNDS)})


def target(task, state):
    return MENU[state ^ TASKS[task]["flip"]]


def train(brain, task, trials, rng):
    correct = 0
    actions = 0
    for _ in range(trials):
        state = rng.randrange(2)
        action = brain.choose(observation(task, state, rng), MENU, learn=True)
        success = action == target(task, state)
        correct += success
        actions += action is not None
        brain.feedback(1.0 if success else -1.0, terminal=True)
        brain.advance(MENU, 4, learn=True)
    return {"trials": trials, "correct": correct, "accuracy": correct / trials if trials else None,
            "actions": actions}


def probe(brain, task, seed, repeats=16):
    clone = deepcopy(brain)
    clone.rng.seed(seed)
    rng = Random(seed + 31)
    cases = [(state, background) for state in range(2) for background in BACKGROUNDS
             for _ in range(repeats)]
    rng.shuffle(cases)
    scores = {"correct": 0, "trials": len(cases), "by_state": {"0": 0, "1": 0}, "confusion": {}}
    for state, background in cases:
        spec = TASKS[task]
        features = frozenset({spec["context"], spec["stimuli"][state], background})
        action = clone.choose(features, MENU, learn=False)
        wanted = target(task, state)
        scores["correct"] += action == wanted
        scores["by_state"][str(state)] += action == wanted
        key = f"state={state}/action={action}"
        scores["confusion"][key] = scores["confusion"].get(key, 0) + 1
    scores["accuracy"] = scores["correct"] / scores["trials"]
    spec = TASKS[task]
    scores["represented_inputs"] = sum(
        clone.research.receptor(MENU, (label,)) is not None
        for label in (spec["context"], *spec["stimuli"])
    )
    return scores


def structure(brain):
    neurons, synapses = size(brain)
    links = [link for node in brain.research.nodes.values() for link in node.links.values()]
    stable = [link.stable for link in links if link.stable > 0]
    labile = [link.labile for link in links if link.labile > 0]
    prediction = brain.research.prediction
    reward = brain.research.reward
    return {
        "neurons": neurons,
        "synapses": synapses,
        "stable_contacts": len(stable),
        "mean_stable": sum(stable) / len(stable) if stable else 0.0,
        "labile_contacts": len(labile),
        "mean_labile": sum(labile) / len(labile) if labile else 0.0,
        "active_spikes_at_checkpoint": len(brain.research.spikes),
        "context_releases": reward.context_releases,
        "context_release_blocks": reward.context_release_blocks,
        "surprise_fast": reward.surprise_fast,
        "surprise_slow": reward.surprise_slow,
        "paused_outcomes": reward.paused_outcomes,
        "stable_writes_paused": reward.stable_writes_paused,
        "replay_ticks": prediction.replay_ticks if prediction is not None else 0,
        "replayed_edges": prediction.replayed_edges if prediction is not None else 0,
    }


def make_brain(seed, condition, options=None):
    # Named conditions were recorded before the stability stack was promoted; presets set it explicitly.
    defaults = {"systems": FULL, "associative": True, **STABILITY_PREVIOUS}
    return create_brain((MENU,), seed, **{**defaults, **(CONDITIONS[condition] if options is None else options)})


def emit_record(seed, condition, protocol, phase, per_task_trials, training, brain, probe_tasks):
    return {
        "seed": seed,
        "condition": condition,
        "protocol": protocol,
        "phase": phase,
        "per_task_trials": per_task_trials,
        "training_window": training,
        "probes": {task: probe(brain, task, seed + 7001 + index * 101)
                   for index, task in enumerate(probe_tasks)},
        "structure": structure(brain),
        "clock": brain.research.clock,
    }


def independent(brain, seed, condition, task, checkpoints):
    rng = Random(seed + 400 + ord(task))
    previous = 0
    for checkpoint in checkpoints:
        training = train(brain, task, checkpoint - previous, rng)
        previous = checkpoint
        yield emit_record(seed, condition, f"independent-{task}", "acquisition", {task: checkpoint},
                          {task: training}, brain, (task,))


def sequential(brain, seed, condition, order, checkpoints):
    first, second = order
    rng = Random(seed + 800 + ord(first))
    previous = 0
    for checkpoint in checkpoints:
        training = train(brain, first, checkpoint - previous, rng)
        previous = checkpoint
        yield emit_record(seed, condition, f"sequential-{order}", f"acquire-{first}",
                          {first: checkpoint}, {first: training}, brain, (first, second))
    rng = Random(seed + 900 + ord(second))
    previous = 0
    yield emit_record(seed, condition, f"sequential-{order}", f"before-{second}",
                      {first: checkpoints[-1], second: 0}, {second: {"trials": 0, "correct": 0,
                      "accuracy": None, "actions": 0}}, brain, (first, second))
    for checkpoint in checkpoints[1:]:
        training = train(brain, second, checkpoint - previous, rng)
        previous = checkpoint
        yield emit_record(seed, condition, f"sequential-{order}", f"acquire-{second}",
                          {first: checkpoints[-1], second: checkpoint}, {second: training},
                          brain, (first, second))
    rng = Random(seed + 1000 + ord("C"))
    previous = 0
    for checkpoint in checkpoints[1:]:
        training = train(brain, "C", checkpoint - previous, rng)
        previous = checkpoint
        yield emit_record(seed, condition, f"sequential-{order}", "acquire-C",
                          {first: checkpoints[-1], second: checkpoints[-1], "C": checkpoint},
                          {"C": training}, brain, (first, second, "C"))
    rng = Random(seed + 1100 + ord("D"))
    previous = 0
    for checkpoint in checkpoints[1:]:
        training = train(brain, "D", checkpoint - previous, rng)
        previous = checkpoint
        yield emit_record(seed, condition, f"sequential-{order}", "acquire-D",
                          {first: checkpoints[-1], second: checkpoints[-1], "C": checkpoints[-1],
                           "D": checkpoint}, {"D": training}, brain, (first, second, "C", "D"))


def first_choices(brain, task, seed, idle_ticks=0):
    """Every choice starts from the same frozen state with no earlier probe cues."""
    snapshot = deepcopy(brain)
    snapshot.advance(MENU, idle_ticks, learn=False)
    spec = TASKS[task]
    correct = 0
    cases = [(state, background) for state in range(2) for background in BACKGROUNDS]
    for index, (state, background) in enumerate(cases):
        clone = deepcopy(snapshot)
        clone.rng.seed(seed + index)
        features = frozenset({spec["context"], spec["stimuli"][state], background})
        correct += clone.choose(features, MENU, learn=False) == target(task, state)
    return correct / len(cases)


def return_sequence(brain, seed, condition, order, budget):
    """Reverse the context without resetting the learner or signalling a switch."""
    first, second = order
    protocol = f"return-{order}"
    schedule = Random(seed + 3700)
    budgets = {task: schedule.randint(3 * budget // 4, budget) for task in order}
    train(brain, first, budgets[first], Random(seed + 800 + ord(first)))
    yield emit_record(seed, condition, protocol, "before-switch", {first: budgets[first], second: 0},
                      {}, brain, (first, second))
    rng = Random(seed + 900 + ord(second))
    previous = 0
    for checkpoint in (32, 64, 128, 256, 512, 1024, 2048, 4096, 8192):
        if checkpoint >= budgets[second]:
            break
        training = train(brain, second, checkpoint - previous, rng)
        yield emit_record(seed, condition, protocol, "second-skill", {first: budgets[first], second: checkpoint},
                          {second: training}, brain, (first, second))
        previous = checkpoint

    training = train(brain, second, budgets[second] - previous, rng)
    result = emit_record(seed, condition, protocol, "before-return", budgets, {second: training},
                         brain, (first, second))
    result["return_first_choice"] = {gap: first_choices(brain, first, seed + 6000, gap)
                                     for gap in (0, 256)}
    yield result

    rng = Random(seed + 1100 + ord(first))
    previous = 0
    for checkpoint in (32, 128, 256):
        training = train(brain, first, checkpoint - previous, rng)
        result = emit_record(seed, condition, protocol, "after-return",
                             {**budgets, first: budgets[first] + checkpoint},
                             {first: training}, brain, (first, second))
        result["return_trials"] = checkpoint
        yield result
        previous = checkpoint


def interleaved(brain, seed, condition, checkpoints):
    rng_a = Random(seed + 1201)
    rng_b = Random(seed + 1202)
    previous = 0
    for checkpoint in checkpoints:
        count = checkpoint - previous
        order = ["A", "B"] * count
        Random(seed + 1300 + checkpoint).shuffle(order)
        results = {"A": {"trials": 0, "correct": 0, "actions": 0},
                   "B": {"trials": 0, "correct": 0, "actions": 0}}
        for task in order:
            result = train(brain, task, 1, rng_a if task == "A" else rng_b)
            for key in results[task]:
                results[task][key] += result[key]
        for task in ("A", "B"):
            results[task]["accuracy"] = results[task]["correct"] / results[task]["trials"] if results[task]["trials"] else None
        previous = checkpoint
        yield emit_record(seed, condition, "interleaved-AB", "acquire-A-and-B",
                          {"A": checkpoint, "B": checkpoint}, results, brain, ("A", "B"))


def run(seed, condition, checkpoints, protocols, options=None, *, include_metadata=False):
    def execute(protocol, *args):
        nonlocal include_metadata
        brain = make_brain(seed, condition, options)
        if include_metadata:
            yield {"type": "metadata", "seed": seed, "condition": condition,
                   "config_toml": brain.config_toml()}
            include_metadata = False
        yield from protocol(brain, seed, condition, *args)

    if "independent" in protocols:
        for task in ("A", "B"):
            yield from execute(independent, task, checkpoints)
    for order in ("AB", "BA"):
        if f"sequential-{order}" in protocols:
            yield from execute(sequential, order, checkpoints)
        if f"return-{order}" in protocols:
            yield from execute(return_sequence, order, checkpoints[-1])
    if "interleaved-AB" in protocols:
        yield from execute(interleaved, checkpoints)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=(17, 29, 47, 59, 61, 67))
    add_config_arguments(parser, CONDITIONS)
    parser.add_argument("--protocols", nargs="+", choices=("independent", "sequential-AB", "sequential-BA",
                                                               "interleaved-AB", "return-AB", "return-BA"),
                        default=("independent", "sequential-AB", "sequential-BA", "interleaved-AB"))
    parser.add_argument("--max-trials", type=int, default=4096,
                        help="training examples per task; checkpoints are logged on the way")
    args = parser.parse_args()
    if args.max_trials < 64:
        parser.error("--max-trials must be at least 64")
    checkpoints = tuple(value for value in DEFAULT_CHECKPOINTS if value <= args.max_trials)
    if checkpoints[-1] != args.max_trials:
        checkpoints += (args.max_trials,)
    selections = config_selections(parser, args, CONDITIONS, ("full",), {"full": "integrated_previous"})
    for seed in args.seeds:
        for condition, options in selections:
            for record in run(seed, condition, checkpoints, args.protocols, options, include_metadata=True):
                print(json.dumps(record, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
