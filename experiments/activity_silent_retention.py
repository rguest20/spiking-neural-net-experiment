"""Probe short-term synaptic retention across quiet delays.

Training uses only ordinary observations, choices, elapsed time, and reward.
Frozen-copy controls clear synaptic dynamics or keep the cue externally
available through repeated sensory observations. The latter is a sensory
support control, not a brain capability.
"""

import argparse
from collections import defaultdict
from copy import deepcopy
from itertools import product
import json
import random

from brain import create_brain


MENU = ("left", "right")
CUES = {"A": frozenset({"cue:A"}), "B": frozenset({"cue:B"})}
REPORT = frozenset({"neutral:report"})
DISTRACTOR = frozenset({"sound:soft"})
TRAIN_DELAYS = (0, 1, 2, 4)
PROBE_DELAYS = (8, 16, 32, 64)
CONDITIONS = ("quiet", "facilitation-cleared", "facilitation-cleared-throughout", "cue-maintained")


def new_brain(seed):
    return create_brain((MENU,), seed, associative=True, systems=("short-term", "reward"))


def _during_delay(brain, cue, delay, *, distractor=False, persistent=False,
                  clear_throughout=False):
    """Advance exactly `delay` ticks; persistent re-presents cue on frozen probes."""
    at = (delay - 2) // 2 if distractor and delay >= 2 else None
    elapsed = 0
    if clear_throughout:
        brain.research.clear_dynamics()
    while elapsed < delay:
        if at is not None and elapsed == at:
            brain.sense(DISTRACTOR, MENU, learn=False)
            if clear_throughout:
                brain.research.clear_dynamics()
            elapsed += 2
            continue
        before_distractor = at is None or elapsed + 2 <= at
        after_distractor = at is not None and elapsed >= at + 2
        if persistent and elapsed + 2 <= delay and (before_distractor or after_distractor):
            brain.sense(CUES[cue], MENU, learn=False)
            elapsed += 2
        else:
            step = (1 if clear_throughout or (at is not None and elapsed < at < elapsed + 2)
                    else delay - elapsed)
            brain.advance(MENU, step, learn=False)
            if clear_throughout:
                brain.research.clear_dynamics()
            elapsed += step


def relay_position(brain, cue):
    receptor = brain.research.receptor(MENU, (f"cue:{cue}",))
    if receptor is None:
        raise RuntimeError(f"training did not allocate cue receptor for {cue}")
    return brain.research.nodes[receptor].neighbours[0]


def present_and_report(brain, cue, delay, *, learn, distractor=False,
                       persistent=False, clear_dynamics=False, clear_throughout=False):
    brain.sense(CUES[cue], MENU, learn=learn)
    if learn:
        # Distractor is a sensory event, not an instruction about the cue.
        if distractor and delay >= 2:
            quiet_ticks = delay - 2  # a sensory presentation occupies two ticks
            first = quiet_ticks // 2
            brain.advance(MENU, first, learn=True)
            brain.sense(DISTRACTOR, MENU, learn=True)
            brain.advance(MENU, quiet_ticks - first, learn=True)
        else:
            brain.advance(MENU, delay, learn=True)
    else:
        _during_delay(brain, cue, delay, distractor=distractor, persistent=persistent,
                      clear_throughout=clear_throughout)
    if clear_dynamics and not clear_throughout:
        # Explicit frozen-copy ablation of facilitation/depression only.
        brain.research.clear_dynamics()
    return brain.choose(REPORT, MENU, learn=learn)


def train(seed, episodes):
    brain = new_brain(seed)
    rng = random.Random(seed + 100_003)
    first_action = rng.choice(MENU)
    mapping = {"A": first_action, "B": MENU[1 - MENU.index(first_action)]}
    schedule = list(product(("A", "B"), TRAIN_DELAYS, (False, True)))
    rng.shuffle(schedule)
    correct = 0
    for index in range(episodes):
        if index and index % len(schedule) == 0:
            rng.shuffle(schedule)
        cue, delay, distractor = schedule[index % len(schedule)]
        action = present_and_report(brain, cue, delay, learn=True, distractor=distractor)
        correct += action == mapping[cue]
        brain.feedback(1.0 if action == mapping[cue] else -1.0, terminal=True)
    return brain, mapping, correct


def probe(brain, mapping, seed, condition, cue, delay, distractor):
    frozen = deepcopy(brain)
    frozen.rng.seed(seed)
    action = present_and_report(
        frozen, cue, delay, learn=False, distractor=distractor,
        persistent=condition == "cue-maintained",
        clear_dynamics=condition == "facilitation-cleared",
        clear_throughout=condition == "facilitation-cleared-throughout",
    )
    return action == mapping[cue], action


def quiet_activity(brain, cue, delay):
    """Count cue-relay spikes during a matched quiet delay on a frozen copy."""
    frozen = deepcopy(brain)
    position = relay_position(frozen, cue)
    frozen.sense(CUES[cue], MENU, learn=False)
    with frozen.research.record_ticks() as rows:
        frozen.advance(MENU, delay, learn=False)
    return {
        "cue_relay_spikes": sum(position in row["fired"] for row in rows),
        "network_spikes": sum(len(row["fired"]) for row in rows),
        "delay_ticks": delay,
    }


def maintained_activity(brain, cue, delay):
    """Measure cue-relay firing while the environment re-presents the cue."""
    frozen = deepcopy(brain)
    position = relay_position(frozen, cue)
    frozen.sense(CUES[cue], MENU, learn=False)
    with frozen.research.record_ticks() as rows:
        _during_delay(frozen, cue, delay, persistent=True)
    return {
        "cue_relay_spikes": sum(position in row["fired"] for row in rows),
        "network_spikes": sum(len(row["fired"]) for row in rows),
        "delay_ticks": delay,
    }


def run(seeds, episodes, delays):
    totals = defaultdict(lambda: {"correct": 0, "trials": 0, "silent": 0})
    training = []
    activity = defaultdict(lambda: {"cue_relay_spikes": 0, "network_spikes": 0,
                                    "delay_ticks": 0, "trials": 0})
    maintained = defaultdict(lambda: {"cue_relay_spikes": 0, "network_spikes": 0,
                                      "delay_ticks": 0, "trials": 0})
    per_seed = {}
    for seed in seeds:
        brain, mapping, train_correct = train(seed, episodes)
        training.append({"seed": seed, "correct": train_correct, "episodes": episodes})
        per_seed[str(seed)] = {}
        for cue, delay in product(("A", "B"), delays):
            observed = quiet_activity(brain, cue, delay)
            supported = maintained_activity(brain, cue, delay)
            key = f"delay={delay}"
            for name in ("cue_relay_spikes", "network_spikes", "delay_ticks"):
                activity[key][name] += observed[name]
                maintained[key][name] += supported[name]
            activity[key]["trials"] += 1
            maintained[key]["trials"] += 1
        for condition, cue, delay, distractor in product(
                CONDITIONS, ("A", "B"), delays, (False, True)):
            key = f"{condition}|delay={delay}|distractor={int(distractor)}"
            correct, action = probe(brain, mapping, seed + delay * 100 + int(distractor),
                                   condition, cue, delay, distractor)
            totals[key]["correct"] += correct
            totals[key]["trials"] += 1
            totals[key]["silent"] += action is None
            group = per_seed[str(seed)].setdefault(
                key, {"correct": 0, "trials": 0, "actions": {"left": 0, "right": 0, "silent": 0}}
            )
            group["correct"] += correct
            group["trials"] += 1
            action_key = "silent" if action is None else action
            group["actions"][action_key] += 1
    return {"training": training, "probes": dict(totals), "per_seed": per_seed,
            "quiet_delay_activity": dict(activity), "cue_maintained_activity": dict(maintained)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=(211, 223, 227, 229, 233, 239,
                                                                   241, 251, 257, 263, 269, 271))
    parser.add_argument("--episodes", type=int, default=512)
    parser.add_argument("--delays", type=int, nargs="+", default=PROBE_DELAYS)
    args = parser.parse_args()
    if args.episodes < 0 or not args.delays or min(args.delays) < 0:
        parser.error("episodes and delays must be nonnegative; provide at least one delay")
    print(json.dumps(run(args.seeds, args.episodes, tuple(args.delays)), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
