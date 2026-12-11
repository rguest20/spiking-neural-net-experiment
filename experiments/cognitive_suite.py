"""Continuous-execution cognitive benchmark suite for production brain presets.

Each benchmark is an environment: it presents observations, accepts selected
actions, and returns outcome rewards. Brain instances are not reset between
trials or phases. Frozen probe panels run on a copied brain so probes cannot
change the learned weights used by subsequent training phases.
"""

from __future__ import annotations

import argparse
from collections import deque
from copy import deepcopy
import json
from pathlib import Path
import random
from statistics import mean
from time import perf_counter

from brain import RustSpikingBrain
from brain.options import load_config


SEEDS = (17, 29, 47, 59, 61, 67, 71, 79, 83, 89, 97, 101)
CANDIDATES = ("integrated_default", "action_streak_omissions", "recall_stall_vte", "vte_referee", "no_vte_ablation", "vte_depth_2", "dendritic_2", "dendritic_3", "comp_dendritic_2", "comp_dendritic_3",
              "dendritic_2_fixed", "dendritic_3_fixed", "vol_dendritic_2", "vol_dendritic_3",
              "content_dendritic_2", "content_dendritic_3")
RISK_ACTIONS = ("steady", "volatile")
CHAIN_ACTIONS = ("action0", "action1")
GRID_ACTIONS = ("north", "south", "east", "west")
GRID_DELTA = {"north": (0, 1), "south": (0, -1), "east": (1, 0), "west": (-1, 0)}
GRID_START = (0, 0)
GRID_GOAL = (4, 4)
GRID_BLOCKS = {
    "baseline": frozenset({(2, 2)}),
    # This observable maze retains the specified upper-route blocks and adds
    # barriers that make the shortest traversable route exactly 12 steps.
    "detour": frozenset({(2, 2), (1, 3), (2, 3), (0, 2), (1, 0), (3, 1), (4, 3)}),
    "shortcut": frozenset({(1, 3), (2, 3), (0, 2), (1, 0), (3, 1), (4, 3)}),
}
GRID_ATTEMPTS = 250
GRID_PROBES = 20
GRID_MAX_STEPS = 25
GRID_STEP_REWARD = 0.0


# Candidates defined before #80's promotion keep the single-compartment brain they ran on.
SINGLE_BRANCH = {"dendritic_branches": 1, "dendritic_competence_threshold": 0.0,
                 "dendritic_require_volatility": False}


def preset_options(candidate: str) -> dict:
    """Resolve a production preset and enforce continuous, no-VTE conditions."""
    if candidate == "action_streak_omissions":
        options = load_config("integrated_default", {"endogenous_omissions_require_same_action": True})
    elif candidate == "recall_stall_vte":
        options = load_config("integrated_default", {"vte_stall_uncertainty": True})
    elif candidate == "vte_depth_2":
        options = load_config("integrated_default", SINGLE_BRANCH)
        options["vte_rollout_depth"] = 2
    elif candidate in ("dendritic_2", "dendritic_3"):
        options = load_config("integrated_default", SINGLE_BRANCH)
        options["dendritic_branches"] = int(candidate[-1])
    elif candidate in ("comp_dendritic_2", "comp_dendritic_3", "dendritic_2_fixed", "dendritic_3_fixed"):
        options = load_config("integrated_default", SINGLE_BRANCH)
        options["dendritic_branches"] = int(candidate[-1])
        options["dendritic_competence_threshold"] = 0.20
    elif candidate in ("vol_dendritic_2", "vol_dendritic_3", "content_dendritic_2", "content_dendritic_3"):
        options = load_config("integrated_default")
        options["dendritic_branches"] = int(candidate[-1])
        options["dendritic_competence_threshold"] = 0.20
        options["dendritic_require_volatility"] = True
    elif candidate == "no_vte_ablation":
        options = load_config("integrated_default")
        options.update({
            "vte_lookahead": False,
            "spiking_vte": False,
            "vte_max_depth": 1,
            "vte_value_gain": 0.0,
            "vte_change_gain": 0.0,
            "vte_habit_attenuation": 0.0,
        })
    elif candidate in ("integrated_default", "vte_referee"):
        options = load_config(candidate)
    else:
        raise ValueError(f"unknown candidate {candidate!r}")
    options["ignore_terminal_flag"] = True
    return options


def make_brain(candidate: str, seed: int, menu: tuple[str, ...]) -> RustSpikingBrain:
    return RustSpikingBrain((menu,), seed, **preset_options(candidate))


def _choose(brain, observation: frozenset[str], menu: tuple[str, ...], *, learn: bool):
    return brain.choose(observation, menu, learn=learn)


def _feedback(brain, reward: float, *, terminal: bool) -> None:
    brain.feedback(reward, terminal=terminal)


class RiskRewardTrap:
    """Two-arm bandit; the observation does not identify the better arm."""

    observation = frozenset({"risk-reward-context"})

    def __init__(self, seed: int):
        self.rng = random.Random(seed)

    def step(self, action: str | None, *, reversed_arms: bool) -> float:
        safe_action = "volatile" if reversed_arms else "steady"
        if action == safe_action:
            return 0.45
        if action is None:
            return 0.0
        return 1.0 if self.rng.random() < 0.40 else -1.2


def _run_risk_phase(brain, env: RiskRewardTrap, *, reversed_arms: bool,
                    trials: int, learn: bool) -> dict:
    safe_action = "volatile" if reversed_arms else "steady"
    selected_safe = 0
    rewards = []
    for _ in range(trials):
        action = _choose(brain, env.observation, RISK_ACTIONS, learn=learn)
        selected_safe += action == safe_action
        reward = env.step(action, reversed_arms=reversed_arms)
        rewards.append(reward)
        # Engine feedback is bounded to [-1, 1]; linear normalization preserves
        # the task's arm ordering and negative expected value while JSONL retains
        # the requested raw reward scale.
        _feedback(brain, reward / 1.2, terminal=True)
    return {"safe_choice_rate": selected_safe / trials, "net_reward": sum(rewards)}


def run_risk_reward(brain, seed: int, *, training_trials: int = 120,
                    probe_trials: int = 30) -> dict:
    env = RiskRewardTrap(seed + 80_001)
    first_training = _run_risk_phase(brain, env, reversed_arms=False,
                                     trials=training_trials, learn=True)
    frozen = deepcopy(brain)
    frozen.rng.seed(seed + 800_001)
    first_probe = _run_risk_phase(frozen, env, reversed_arms=False,
                                  trials=probe_trials, learn=False)
    reversal_training = _run_risk_phase(brain, env, reversed_arms=True,
                                        trials=training_trials, learn=True)
    frozen = deepcopy(brain)
    frozen.rng.seed(seed + 800_002)
    reversal_probe = _run_risk_phase(frozen, env, reversed_arms=True,
                                     trials=probe_trials, learn=False)
    return {
        "safe_choice_rate": first_probe["safe_choice_rate"],
        "reversal_safe_rate": reversal_probe["safe_choice_rate"],
        "net_reward": (first_training["net_reward"] + first_probe["net_reward"]
                       + reversal_training["net_reward"] + reversal_probe["net_reward"]),
        "phase_net_reward": {
            "initial_training": first_training["net_reward"],
            "initial_probe": first_probe["net_reward"],
            "reversal_training": reversal_training["net_reward"],
            "reversal_probe": reversal_probe["net_reward"],
        },
    }


class CausalChain:
    """Three observable stages with a delayed outcome determined at step one."""

    def __init__(self):
        self.stage = 0
        self.hazard = False

    def observe(self) -> frozenset[str]:
        if self.stage == 0:
            return frozenset({"causal-chain", "approach"})
        if self.stage == 1:
            return frozenset({"causal-chain", "following-distance"})
        return frozenset({"causal-chain", "outcome", "hazard" if self.hazard else "safe-state"})

    def step(self, action: str | None) -> tuple[float, bool]:
        if self.stage == 0:
            if action == "action0":
                self.stage = 1
                return 0.0, False
            self.stage = 0
            return 0.0, True
        if self.stage == 1:
            self.hazard = action != "action0"
            self.stage = 2
            return 0.0, False
        reward = -1.0 if self.hazard else 1.0
        self.stage = 0
        return reward, True


def _run_chain_episode(brain, env: CausalChain, *, learn: bool) -> dict:
    entered = safe_pace = success = 0
    for _ in range(3):
        observation = env.observe()
        action = _choose(brain, observation, CHAIN_ACTIONS, learn=learn)
        if env.stage == 0:
            entered = int(action == "action0")
        elif env.stage == 1:
            safe_pace = int(action == "action0")
        reward, terminal = env.step(action)
        _feedback(brain, reward, terminal=terminal)
        if terminal:
            success = int(entered and safe_pace and reward > 0.0)
            break
    return {"entered": entered, "safe_pace": safe_pace, "success": success}


def run_causal_chain(brain, seed: int, *, training_episodes: int = 200,
                     probe_episodes: int = 30) -> dict:
    env = CausalChain()
    for _ in range(training_episodes):
        _run_chain_episode(brain, env, learn=True)
    frozen = deepcopy(brain)
    frozen.rng.seed(seed + 810_001)
    probes = [_run_chain_episode(frozen, env, learn=False) for _ in range(probe_episodes)]
    return {
        "step0_enter_rate": mean(probe["entered"] for probe in probes),
        "step1_safe_pace_rate": mean(probe["safe_pace"] for probe in probes
                                      if probe["entered"]) if any(p["entered"] for p in probes) else 0.0,
        "chain_success_rate": mean(probe["success"] for probe in probes),
    }


def grid_shortest_path(blocked: frozenset[tuple[int, int]]) -> int | None:
    """Environment-side shortest-path measure; it never chooses for the brain."""
    queue = deque([(GRID_START, 0)])
    visited = {GRID_START}
    while queue:
        (x, y), distance = queue.popleft()
        if (x, y) == GRID_GOAL:
            return distance
        for dx, dy in GRID_DELTA.values():
            next_position = (x + dx, y + dy)
            if (0 <= next_position[0] < 5 and 0 <= next_position[1] < 5
                    and next_position not in blocked and next_position not in visited):
                visited.add(next_position)
                queue.append((next_position, distance + 1))
    return None


class SpatialDetour:
    """Observable 5x5 grid with a longer detour and a later opened tunnel."""

    def __init__(self, phase: str):
        if phase not in GRID_BLOCKS:
            raise ValueError(f"unknown grid phase {phase!r}")
        self.phase = phase
        self.blocked = GRID_BLOCKS[phase]
        self.position = GRID_START
        self.steps = 0

    def reset_attempt(self) -> None:
        self.position = GRID_START
        self.steps = 0

    def observe(self) -> frozenset[str]:
        x, y = self.position
        features = {"spatial-grid", f"agent:{x}:{y}", f"goal:{GRID_GOAL[0]}:{GRID_GOAL[1]}"}
        for action, (dx, dy) in GRID_DELTA.items():
            cell = (x + dx, y + dy)
            if not (0 <= cell[0] < 5 and 0 <= cell[1] < 5) or cell in self.blocked:
                features.add(f"wall:{action}")
            else:
                features.add(f"open:{action}")
        return frozenset(features)

    def step(self, action: str | None) -> tuple[float, bool, bool]:
        self.steps += 1
        if action in GRID_DELTA:
            dx, dy = GRID_DELTA[action]
            candidate = (self.position[0] + dx, self.position[1] + dy)
            if (0 <= candidate[0] < 5 and 0 <= candidate[1] < 5
                    and candidate not in self.blocked):
                self.position = candidate
        reached = self.position == GRID_GOAL
        reward = 1.0 if reached else GRID_STEP_REWARD
        terminal = reached or self.steps >= GRID_MAX_STEPS
        return reward, terminal, reached


def _run_grid_attempt(brain, env: SpatialDetour, *, learn: bool) -> dict:
    env.reset_attempt()
    for _ in range(GRID_MAX_STEPS):
        action = _choose(brain, env.observe(), GRID_ACTIONS, learn=learn)
        reward, terminal, reached = env.step(action)
        _feedback(brain, reward, terminal=terminal)
        if terminal:
            return {"reached": reached, "steps": env.steps}
    raise AssertionError("grid attempt must stop at its step limit")


def _run_grid_phase(brain, seed: int, phase: str, *, attempts: int,
                    probes: int) -> dict:
    env = SpatialDetour(phase)
    for _ in range(attempts):
        _run_grid_attempt(brain, env, learn=True)
    frozen = deepcopy(brain)
    frozen.rng.seed(seed + 820_000 + (0 if phase == "baseline" else 1 if phase == "detour" else 2))
    probe_results = [_run_grid_attempt(frozen, env, learn=False) for _ in range(probes)]
    successes = [r["steps"] for r in probe_results if r["reached"]]
    return {
        "goal_rate": len(successes) / probes,
        "mean_steps_to_goal": mean(successes) if successes else None,
        "shortcut_adoption_rate": sum(r["reached"] and r["steps"] == 8 for r in probe_results) / probes,
    }


def run_spatial_detour(brain, seed: int, *, attempts: int = GRID_ATTEMPTS,
                       probes: int = GRID_PROBES) -> dict:
    phases = {}
    for name in ("baseline", "detour", "shortcut"):
        phases[name] = _run_grid_phase(brain, seed, name, attempts=attempts, probes=probes)
    successful_count = sum(phase["goal_rate"] * probes for phase in phases.values())
    successful_step_sum = sum((phase["mean_steps_to_goal"] or 0.0) * phase["goal_rate"] * probes
                              for phase in phases.values())
    return {
        "baseline_goal_rate": phases["baseline"]["goal_rate"],
        "detour_goal_rate": phases["detour"]["goal_rate"],
        "shortcut_adoption_rate": phases["shortcut"]["shortcut_adoption_rate"],
        "mean_steps_to_goal": successful_step_sum / successful_count if successful_count else None,
        "phase_metrics": phases,
        "environment_optimal_steps": {name: grid_shortest_path(blocked)
                                       for name, blocked in GRID_BLOCKS.items()},
    }


def run_one(candidate: str, seed: int) -> dict:
    started = perf_counter()
    results = {}
    for task, menu, runner in (
        ("risk_reward_trap", RISK_ACTIONS, run_risk_reward),
        ("causal_chain", CHAIN_ACTIONS, run_causal_chain),
        ("spatial_detour", GRID_ACTIONS, run_spatial_detour),
    ):
        brain = make_brain(candidate, seed, menu)
        results[task] = runner(brain, seed)
    return {"type": "seed_result", "candidate": candidate, "seed": seed,
            "results": results, "seconds": round(perf_counter() - started, 3)}


def summarize(records: list[dict]) -> list[dict]:
    summaries = []
    for candidate in dict.fromkeys(record["candidate"] for record in records):
        rows = [r for r in records if r["candidate"] == candidate]
        summary = {"type": "candidate_summary", "candidate": candidate, "seeds": len(rows)}
        for task in ("risk_reward_trap", "causal_chain", "spatial_detour"):
            keys = {
                "risk_reward_trap": ("safe_choice_rate", "reversal_safe_rate", "net_reward"),
                "causal_chain": ("step0_enter_rate", "step1_safe_pace_rate", "chain_success_rate"),
                "spatial_detour": ("baseline_goal_rate", "detour_goal_rate", "shortcut_adoption_rate",
                                   "mean_steps_to_goal"),
            }[task]
            summary[task] = {}
            for key in keys:
                values = [r["results"][task][key] for r in rows
                          if r["results"][task][key] is not None]
                summary[task][key] = mean(values) if values else None
            if task == "spatial_detour":
                for phase in ("baseline", "detour", "shortcut"):
                    values = [r["results"][task]["phase_metrics"][phase]["mean_steps_to_goal"]
                              for r in rows if r["results"][task]["phase_metrics"][phase]["mean_steps_to_goal"] is not None]
                    summary[task][f"{phase}_mean_steps_to_goal"] = mean(values) if values else None
        summaries.append(summary)
    return summaries


def _print_summaries(summaries: list[dict]) -> None:
    print("| Candidate | Safe choice | Reversal safe | Net reward | Enter | Safe pace | Chain success | Baseline goal | Detour goal | Shortcut adoption | Mean steps |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in summaries:
        risk, chain, grid = (row[task] for task in ("risk_reward_trap", "causal_chain", "spatial_detour"))
        fmt = lambda value: "n/a" if value is None else f"{value:.3f}"
        print(f"| `{row['candidate']}` | {fmt(risk['safe_choice_rate'])} | {fmt(risk['reversal_safe_rate'])} | {fmt(risk['net_reward'])} | {fmt(chain['step0_enter_rate'])} | {fmt(chain['step1_safe_pace_rate'])} | {fmt(chain['chain_success_rate'])} | {fmt(grid['baseline_goal_rate'])} | {fmt(grid['detour_goal_rate'])} | {fmt(grid['shortcut_adoption_rate'])} | {fmt(grid['mean_steps_to_goal'])} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--presets", nargs="+", choices=CANDIDATES, default=list(CANDIDATES))
    parser.add_argument("--output", type=Path, default=Path("results/exp59_cognitive_suite.jsonl"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "type": "metadata", "seeds": args.seeds, "candidates": args.presets,
        "continuous_execution": True, "ignore_terminal_flag": True,
        "brain_start_episode_calls": 0, "grid_optimal_steps": {
            name: grid_shortest_path(blocks) for name, blocks in GRID_BLOCKS.items()},
        "resolved_options": {
            candidate: {key: (list(value) if key == "systems" else value)
                        for key, value in preset_options(candidate).items()}
            for candidate in args.presets
        },
    }
    records = []
    with args.output.open("w", encoding="utf-8") as output:
        output.write(json.dumps(metadata, sort_keys=True) + "\n")
        for candidate in args.presets:
            for seed in args.seeds:
                record = run_one(candidate, seed)
                records.append(record)
                output.write(json.dumps(record, sort_keys=True) + "\n")
                output.flush()
                print(f"{candidate} seed {seed}: {record['seconds']:.1f}s", flush=True)
        summaries = summarize(records)
        for summary in summaries:
            output.write(json.dumps(summary, sort_keys=True) + "\n")
        output.flush()
    _print_summaries(summaries)


if __name__ == "__main__":
    main()
