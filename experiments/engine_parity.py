"""Compare the Rust brain engine with the Python reference in lockstep.

The workload is a seeded stream of observations, decisions, outcomes, unobserved
time and sleep. Its hidden reward rule is environment infrastructure only; this
tool measures engine equivalence, not cognitive performance.

    python -m experiments.engine_parity                  # all configurations
    python -m experiments.engine_parity --steps 2000 --configs full
    python -m experiments.engine_parity --record traces.json   # Python reference traces
"""

import argparse
import json
import time
from random import Random

from brain import SpikingBrain
from brain.developing import SYSTEMS
from brain.diagnostics import python_snapshot
from brain.engine import RustSpikingBrain, available

MENUS = (("left", "right", "wait"), ("up", "down"))
VOCABULARY = tuple(f"f{index}" for index in range(24))

# Representative configurations covering every ported subsystem.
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


def compare_state(reference: dict, candidate: dict) -> dict:
    """Structural equality and maximum absolute differences between two snapshots."""
    result = {"structure": True, "max_weight_diff": 0.0, "max_node_diff": 0.0, "counter_diffs": {}}
    if reference["nodes"].keys() != candidate["nodes"].keys() or reference["links"].keys() != candidate["links"].keys():
        result["structure"] = False
        result["missing_nodes"] = sorted(reference["nodes"].keys() - candidate["nodes"].keys())[:5]
        result["extra_nodes"] = sorted(candidate["nodes"].keys() - reference["nodes"].keys())[:5]
        result["missing_links"] = sorted(reference["links"].keys() - candidate["links"].keys())[:5]
        result["extra_links"] = sorted(candidate["links"].keys() - reference["links"].keys())[:5]
        return result
    for position, node in reference["nodes"].items():
        other = candidate["nodes"][position]
        if node["kind"] != other["kind"] or node["inhibitory"] != other["inhibitory"]:
            result["structure"] = False
            result["kind_mismatch"] = (position, node["kind"], other["kind"])
            return result
        for field in ("threshold", "potential", "adaptation", "action_recency", "refractory"):
            result["max_node_diff"] = max(result["max_node_diff"], abs(node[field] - other[field]))
    for edge, link in reference["links"].items():
        other = candidate["links"][edge]
        if link["kind"] != other["kind"] or link["plastic"] != other["plastic"]:
            result["structure"] = False
            result["link_mismatch"] = (edge, link["kind"], other["kind"])
            return result
        for field in ("weight", "labile", "stable", "fast", "contradictions"):
            result["max_weight_diff"] = max(result["max_weight_diff"], abs(link[field] - other[field]))
    for name, value in reference["counters"].items():
        if candidate["counters"].get(name) != value:
            result["counter_diffs"][name] = (value, candidate["counters"].get(name))
    if reference["eligibility"].keys() != candidate["eligibility"].keys():
        result["structure"] = False
        result["eligibility_mismatch"] = True
    return result


def lockstep(config: str, seed: int, steps: int, checkpoint: int = 100) -> dict:
    options = CONFIGS[config]
    reference = SpikingBrain(MENUS, seed, **options)
    candidate = RustSpikingBrain(MENUS, seed, **options)
    timings = {"python": 0.0, "rust": 0.0}
    first_action_divergence = first_spike_divergence = None
    worst = {"max_weight_diff": 0.0, "max_node_diff": 0.0, "structure": True}
    last = [None, None]
    choices = 0
    for index, operation in enumerate(workload(seed, steps)):
        for slot, brain, name in ((0, reference, "python"), (1, candidate, "rust")):
            started = time.perf_counter()
            last[slot] = apply(brain, operation, last[slot])
            timings[name] += time.perf_counter() - started
        if operation[0] == "choose":
            choices += 1
            if first_action_divergence is None and last[0] != last[1]:
                first_action_divergence = choices
        if first_spike_divergence is None and sorted(reference.lattice.spikes) != candidate.spikes():
            first_spike_divergence = index
        if operation[0] == "choose" and choices % checkpoint == 0 and first_action_divergence is None:
            comparison = compare_state(python_snapshot(reference), candidate.snapshot())
            worst["structure"] &= comparison["structure"]
            worst["max_weight_diff"] = max(worst["max_weight_diff"], comparison["max_weight_diff"])
            worst["max_node_diff"] = max(worst["max_node_diff"], comparison["max_node_diff"])
            if not comparison["structure"] or comparison["counter_diffs"]:
                worst.setdefault("first_problem", (choices, comparison))
    final = compare_state(python_snapshot(reference), candidate.snapshot())
    return {
        "config": config, "seed": seed, "decisions": choices,
        "first_action_divergence": first_action_divergence,
        "first_spike_divergence_operation": first_spike_divergence,
        "checkpoint_structure_equal": worst["structure"],
        "checkpoint_max_weight_diff": worst["max_weight_diff"],
        "checkpoint_max_node_diff": worst["max_node_diff"],
        "checkpoint_first_problem": worst.get("first_problem"),
        "final_structure_equal": final["structure"],
        "final_max_weight_diff": final["max_weight_diff"],
        "final_counter_diffs": final["counter_diffs"],
        "python_seconds": round(timings["python"], 3), "rust_seconds": round(timings["rust"], 3),
        "speedup": round(timings["python"] / max(timings["rust"], 1e-9), 1),
    }


def record(config: str, seed: int, steps: int) -> dict:
    """Seeded Python reference trace: per-decision actions and spikes plus final state digest."""
    brain = SpikingBrain(MENUS, seed, **CONFIGS[config])
    actions, spikes, last = [], [], None
    for operation in workload(seed, steps):
        last = apply(brain, operation, last)
        if operation[0] == "choose":
            actions.append(last)
            spikes.append(sorted(brain.lattice.spikes))
    state = python_snapshot(brain)
    return {"config": config, "seed": seed, "actions": actions, "spikes": spikes,
            "neurons": len(state["nodes"]), "synapses": len(state["links"]),
            "weight_sum": sum(link["weight"] for link in state["links"].values()),
            "counters": state["counters"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", nargs="+", choices=sorted(CONFIGS), default=list(CONFIGS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[17])
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--record", help="write Python reference traces to this JSON file instead")
    args = parser.parse_args()
    if args.record:
        traces = [record(config, seed, args.steps) for config in args.configs for seed in args.seeds]
        with open(args.record, "w") as handle:
            json.dump(traces, handle, default=str)
        return
    if not available():
        parser.error("spikebrain_engine is not built; run `maturin develop --release` in engine/")
    for config in args.configs:
        for seed in args.seeds:
            print(json.dumps(lockstep(config, seed, args.steps), default=str), flush=True)


if __name__ == "__main__":
    main()
