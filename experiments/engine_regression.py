"""Regression check of the Rust brain against its own recorded traces.

``tests/data/engine_traces.json.gz`` holds the engine's behaviour on a seeded
workload: actions, spike-set digests after every operation, and the complete
final neural state for representative configurations and explicit
interventions. This tool replays the workload and reports any difference.

The workload is a seeded stream of observations, decisions, outcomes, unobserved
time and sleep. Its hidden reward rule is environment infrastructure only; this
tool detects behaviour changes, not cognitive performance.

    python -m experiments.engine_regression                      # check all stored scenarios
    python -m experiments.engine_regression --scenarios full     # check selected scenarios
    python -m experiments.engine_regression --record             # re-record after a deliberate behaviour change

Re-record only for an intended, documented change to neural behaviour, and
report which scenarios changed.
"""

import argparse
import gzip
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from random import Random

from brain import RustSpikingBrain
from brain.diagnostics import snapshot
from brain.options import STABILITY_PREVIOUS, SYSTEMS

MENUS = (("left", "right", "wait"), ("up", "down"))
VOCABULARY = tuple(f"f{index}" for index in range(24))
TRACES = Path(__file__).resolve().parent.parent / "tests" / "data" / "engine_traces.json.gz"

# Representative configurations covering every ported subsystem. The traces were recorded
# before the stability stack became the reward-enabled default, so each config pins it off.
CONFIGS = {
    "plain": {},
    "habituation-curiosity": {"plasticity": "combined", "curiosity": "progress", "exploration": "homeostatic"},
    "aversive-competitive-context": {"plasticity": "aversive-competitive", "exploration": "leaky-homeostatic",
                                     "recurrent_context": True, "context_mode": "full"},
    "covariance-terminal": {"plasticity": "covariance", "exploration": "reward-homeostatic", "relay_copies": 2},
    "value-action-recency": {"plasticity": "value", "credit": "action", "exploration": "action-recency",
                             "curiosity": "novelty", "context_mode": "tags-plasticity"},
    "precision-local": {"plasticity": "precision-aversive", "exploration": "local-homeostatic",
                        "recurrent_context": True},
    "associative": {"associative": True, "plasticity": "aversive"},
    "associative-context": {"associative": True, "context_mode": "combined", "readout_decay": 0.7},
    "replay-prediction": {"systems": ("short-term", "replay", "prediction"), "plasticity": "competitive"},
    "full": {"systems": SYSTEMS},
    "full-td-growth": {"systems": SYSTEMS, "reward_td": True, "novelty_gain": 0.2, "frustration_gain": 1.0,
                       "frustration_mode": "growth", "surprise_exploration": 1.0,
                       "reward_fast_volatility": True, "reward_alarm_gain": 2.0},
    "full-td-attention": {"systems": SYSTEMS, "reward_td": True, "td_discount": 0.9, "frustration_gain": 0.5,
                          "frustration_mode": "attention", "surprise_mode": "absolute",
                          "learned_memory_release": True, "memory_keep_refresh": True},
    "full-local-gates": {"systems": SYSTEMS, "learned_memory_release": True, "memory_release_scope": "local",
                         "local_gate_noise": "gumbel", "relay_copies": 2, "readout_decay": 0.6},
    "full-suppress": {"systems": SYSTEMS, "reward_td": True, "frustration_gain": 0.8,
                      "reward_pairing_decay": None, "reward_tag_capture": 0.0,
                      "reward_reconsolidation": False, "context_mode": "full"},
    "reward-only": {"systems": ("reward",), "bias_credit": False, "inhibitory_readout": False,
                    "sensory_memory": 4, "memory_action_reset": False},
}
CONFIGS = {name: {**STABILITY_PREVIOUS, **options} for name, options in CONFIGS.items()}
SEED, STEPS = 29, 160


def workload(seed: int, steps: int):
    """Yield a deterministic sequence of brain operations."""
    rng = Random(seed + 1)
    for step in range(steps):
        menu = MENUS[0] if rng.random() < 0.7 else MENUS[1]
        features = frozenset(rng.sample(VOCABULARY, rng.randint(1, 4)))
        frozen = step % 17 == 16
        yield ("choose", features, menu, not frozen)
        correct = menu[(sum(int(f[1:]) for f in features) + step // 400) % len(menu)]
        # Intermittent outcomes leave decision chains open for temporal-difference bootstrapping.
        if rng.random() < 0.6:
            yield ("feedback_for", correct, step % 3 == 2)
        roll = rng.random()
        if roll < 0.15:
            yield ("advance", menu, rng.randint(1, 20), True)
        elif roll < 0.25:
            yield ("sense", frozenset(rng.sample(VOCABULARY, 2)), menu, True)
        if step == steps // 3:
            yield ("register", ("north", "south", "east", "west"))
        if step % 97 == 96:
            yield ("sleep",)


def apply(brain, operation, last_action):
    kind = operation[0]
    if kind == "choose":
        _, features, menu, learn = operation
        return brain.choose(features, menu, learn=learn)
    if kind == "feedback_for":
        _, correct, terminal = operation
        reward = 0.0 if last_action is None else (1.0 if last_action == correct else -1.0)
        brain.feedback(reward, terminal=terminal)
    elif kind == "advance":
        _, menu, ticks, learn = operation
        brain.advance(menu, ticks, learn=learn)
    elif kind == "sense":
        _, features, menu, learn = operation
        brain.sense(features, menu, learn=learn)
    elif kind == "register":
        brain.register_action_group(operation[1])
    elif kind == "sleep":
        brain.sleep()
    return last_action


def _spikes(brain) -> list:
    return sorted(brain.spikes())


def _digest(spikes) -> str:
    return hashlib.blake2b(repr(spikes).encode(), digest_size=6).hexdigest()


class Recorder:
    """Run operations on one brain and record actions, spike digests and the final state."""

    def __init__(self, brain):
        self.brain = brain
        self.actions: list = []
        self.spikes: list = []
        self.last = None

    def run(self, operations):
        for operation in operations:
            self.last = apply(self.brain, operation, self.last)
            if operation[0] == "choose":
                self.actions.append(self.last)
            self.spikes.append(_digest(_spikes(self.brain)))
        return self

    def mark(self, label: str):
        self.spikes.append(label + ":" + _digest(_spikes(self.brain)))

    def result(self, **extra) -> dict:
        return {"actions": self.actions, "spikes": self.spikes, "state": encode_state(snapshot(self.brain)), **extra}


def encode_state(state: dict) -> dict:
    """JSON-friendly form of a diagnostics snapshot."""
    return {
        "clock": state["clock"], "spikes": [list(p) for p in state["spikes"]],
        "nodes": [[list(position), node] for position, node in sorted(state["nodes"].items())],
        "links": [[list(source), list(target), link] for (source, target), link in sorted(state["links"].items())],
        "eligibility": sorted([list(source), list(target)] for source, target in state["eligibility"]),
        "counters": state["counters"],
    }


def scenarios(factory) -> dict:
    """All recorded scenarios, each run on a brain made by ``factory(menus, seed, **options)``."""
    results = {}
    for name, options in CONFIGS.items():
        results[name] = Recorder(factory(MENUS, SEED, **options)).run(workload(SEED, STEPS)).result()
    operations = list(workload(5, 120))
    cut = len(operations) // 3
    for config, interventions in (("full", ("ablate_sequences", "ablate_associations", "ablate_context")),
                                  ("aversive-competitive-context", ("start_episode", "ablate_context",
                                                                    "reset_action_recency"))):
        recorder = Recorder(factory(MENUS, 5, **CONFIGS[config])).run(operations[:cut])
        for intervention in interventions:
            getattr(recorder.brain, intervention)()
            recorder.brain.cancel_pending_credit()
            recorder.mark(intervention)
        results[f"interventions:{config}"] = recorder.run(operations[cut:]).result()
    recorder = Recorder(factory(MENUS, 11, **CONFIGS["plain"])).run(workload(11, 90))
    recorder.brain.advance(MENUS[0], 50, learn=True)
    report = recorder.brain.sleep(compact=True, min_idle_ticks=20, max_weight=0.65, max_channels=5)
    recorder.mark("compact")
    results["compact-sleep"] = recorder.run(workload(12, 40)).result(report=report)
    original = Recorder(factory(MENUS, 8, **CONFIGS["full"])).run(workload(8, 80))
    probe = Recorder(deepcopy(original.brain))
    probe.brain.rng.seed(123)
    probe.run([("choose", frozenset({"f1", "f9"}), MENUS[0], True)] * 25)
    results["frozen-probe"] = probe.result(original=encode_state(snapshot(original.brain)))
    return results


def compare_state(reference: dict, candidate: dict, tolerance: float = 1e-12) -> list[str]:
    """Differences between two encoded states.

    The tolerance allows for last-bit differences in platform math libraries;
    on one platform the engine is deterministic.
    """
    problems = []
    # Legacy non-VTE recordings predate the isolated conflict monitors. Permit
    # only this explicit topology addition, and require each added cell to be
    # silent and disconnected. Actions, spikes, RNG-derived behaviour and every
    # pre-existing cell/contact still compare against the original recordings.
    extra_monitors = legacy_conflict_monitors(reference, candidate)
    for position, node in extra_monitors:
        expected = {"kind": "conflict", "inhibitory": False, "threshold": 1.0,
                    "potential": 0.0, "refractory": 0, "adaptation": 0.0, "action_recency": 0.0}
        if node != expected or position[0] != -14:
            problems.append(f"added conflict monitor {position} is not inert")
        if any(position in link[:2] for link in candidate["links"]):
            problems.append(f"added conflict monitor {position} has a synapse")
    extra_positions = {tuple(p) for p, _ in extra_monitors}
    candidate = {**candidate, "nodes": [(p, n) for p, n in candidate["nodes"] if tuple(p) not in extra_positions]}
    for key in ("clock", "spikes", "eligibility"):
        if reference[key] != candidate[key]:
            problems.append(f"{key} differs")
    for name, value in reference["counters"].items():
        if candidate["counters"].get(name) != value:
            problems.append(f"counter {name}: {value!r} != {candidate['counters'].get(name)!r}")
    if [n[0] for n in reference["nodes"]] != [n[0] for n in candidate["nodes"]]:
        return problems + ["neuron positions differ"]
    if [l[:2] for l in reference["links"]] != [l[:2] for l in candidate["links"]]:
        return problems + ["synapse edges differ"]
    for (position, node), (_, other) in zip(reference["nodes"], candidate["nodes"]):
        for field, value in node.items():
            if isinstance(value, float):
                if abs(value - other[field]) > tolerance:
                    problems.append(f"node {position} {field}: {value} != {other[field]}")
            elif value != other[field]:
                problems.append(f"node {position} {field}: {value!r} != {other[field]!r}")
    for (source, target, link), (_, _, other) in zip(reference["links"], candidate["links"]):
        for field, value in link.items():
            if isinstance(value, float):
                if abs(value - other[field]) > tolerance:
                    problems.append(f"link {source}->{target} {field}: {value} != {other[field]}")
            elif value != other[field]:
                problems.append(f"link {source}->{target} {field}: {value!r} != {other[field]!r}")
    return problems[:20]


def legacy_conflict_monitors(reference, candidate):
    positions = {tuple(p) for p, _ in reference["nodes"]}
    return [(p, node) for p, node in candidate["nodes"]
            if tuple(p) not in positions and node["kind"] == "conflict"]


def compare(reference: dict, candidate: dict) -> list[str]:
    problems = []
    if reference["actions"] != candidate["actions"]:
        first = next(i for i, (a, b) in enumerate(zip(reference["actions"], candidate["actions"])) if a != b)
        problems.append(f"actions diverge at decision {first}")
    if reference["spikes"] != candidate["spikes"]:
        first = next((i for i, (a, b) in enumerate(zip(reference["spikes"], candidate["spikes"])) if a != b),
                     min(len(reference["spikes"]), len(candidate["spikes"])))
        problems.append(f"spikes diverge at operation {first}")
    problems += compare_state(reference["state"], candidate["state"])
    for key in ("report", "original"):
        if key in reference:
            if key == "original":
                problems += [f"original: {p}" for p in compare_state(reference[key], candidate[key])]
            else:
                expected = dict(reference[key])
                if "remaining_nodes" in expected:
                    expected["remaining_nodes"] += len(legacy_conflict_monitors(reference["state"], candidate["state"]))
                if expected != candidate[key]:
                    problems.append(f"{key} differs")
    return problems


def load_traces(path: Path = TRACES) -> dict:
    with gzip.open(path, "rt") as handle:
        return json.load(handle)


def save_traces(results: dict, path: Path = TRACES) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as handle:
        json.dump(results, handle, separators=(",", ":"), default=list)


def normalise(results: dict) -> dict:
    """Round-trip through JSON so stored and fresh results compare like for like."""
    return json.loads(json.dumps(results, default=list))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenarios", nargs="+")
    parser.add_argument("--record", nargs="?", type=Path, const=TRACES,
                        help="write fresh traces (default: the stored trace file) instead of checking")
    args = parser.parse_args()
    fresh = normalise(scenarios(RustSpikingBrain))
    if args.record:
        changed = []
        if args.record.exists():
            previous = load_traces(args.record)
            changed = [name for name in fresh if name not in previous or compare(previous[name], fresh[name])]
        save_traces(fresh, args.record)
        print(f"recorded {len(fresh)} scenarios; changed: {', '.join(changed) or 'none'}")
        return
    reference = load_traces()
    names = args.scenarios or list(reference)
    failed = False
    for name in names:
        problems = compare(reference[name], fresh[name])
        failed |= bool(problems)
        print(f"{'OK  ' if not problems else 'FAIL'} {name}" + "".join(f"\n     {p}" for p in problems))
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
