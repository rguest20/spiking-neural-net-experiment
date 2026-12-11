"""Held-out multi-step transfer in a four-room workshop switchyard.

The environment exposes only room, inventory and station state. Its guild
contract changes by phase without an explicit phase token; an ingredient is
observed only after the learner gathers from the storeroom.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import json
from pathlib import Path
import random
import sys

from brain import RustSpikingBrain
from brain.options import load_config


ACTIONS = ("north", "south", "east", "west", "interact", "deliver")
SEEDS = (17, 29, 47, 59, 61, 67, 71, 79, 83, 89, 97, 101)
PRESETS = ("baseline", "biological_64", "integrated_default", "vte_referee",
           "subgoal_referee", "subgoal_referee_off", "vte_referee_td", "td_brake_no_vte",
           "spiking_vte", "autonomous_continuous")
# Matched ablations: preset name plus option overrides.
CANDIDATES = {"subgoal_referee_off": ("subgoal_referee", {"subgoal_dopamine_gain": 0.0})}
RAW = {"ingot": "ore", "elixir": "herb"}
MILESTONES = ("gathered", "crafted", "delivered")
PHASE_EPISODES = (("A", "ingot", 1536), ("B", "elixir", 1536), ("A_return", "ingot", 384))
PROBE_COUNT = 30
MOVE_LIMIT = 40
AMBIENT_POOL = ("bellows:hiss", "spark:dim", "dust:mote", "clock:tick",
                "hammer:ring", "steam:curl", "gear:click")
ROOMS = frozenset(("storeroom", "central_hall", "forge", "alembic", "guild_counter"))


class WorkshopEnv:
    """Small seeded environment; contract state is never included in observations."""

    def __init__(self, seed: int):
        self.seed = int(seed)
        self.start_episode("ingot", episode_id=0)

    def start_episode(self, target: str, *, episode_id: int) -> None:
        if target not in ("ingot", "elixir"):
            raise ValueError("target must be 'ingot' or 'elixir'")
        self._target = target
        self.room = "central_hall"
        self.holding = "none"
        self.steps = 0
        self._ambient = random.Random(self.seed + 104729 * episode_id)

    def observe(self) -> frozenset[str]:
        station_ready = (
            (self.room == "storeroom" and self.holding == "none")
            or (self.room == "forge" and self.holding == "ore")
            or (self.room == "alembic" and self.holding == "herb")
        )
        ambient = self._ambient.sample(AMBIENT_POOL, 3)
        return frozenset((
            f"room:{self.room}", f"holding:{self.holding}",
            f"station:{'ready' if station_ready else 'empty'}", *ambient,
        ))

    def step(self, action: str | None) -> tuple[float, bool]:
        """Apply one action and return only its scalar reward and terminal flag."""
        self.steps += 1
        if action == "north":
            if self.room == "central_hall":
                self.room = "forge"
            elif self.room == "alembic":
                self.room = "central_hall"
        elif action == "south":
            if self.room == "central_hall":
                self.room = "alembic"
            elif self.room == "forge":
                self.room = "central_hall"
        elif action == "west":
            if self.room == "central_hall":
                self.room = "storeroom"
            elif self.room == "guild_counter":
                self.room = "central_hall"
        elif action == "east":
            if self.room == "central_hall":
                self.room = "guild_counter"
            elif self.room == "storeroom" or self.room in ("forge", "alembic"):
                self.room = "central_hall"
        elif action == "interact":
            if self.room == "storeroom" and self.holding == "none":
                # The stocked raw material is an environmental outcome. The
                # learner sees its identity on the next observation.
                self.holding = "ore" if self._target == "ingot" else "herb"
            elif self.room == "forge" and self.holding == "ore":
                self.holding = "ingot"
            elif self.room == "alembic" and self.holding == "herb":
                self.holding = "elixir"
        elif action == "deliver":
            if self.room == "guild_counter":
                return (1.0 if self.holding == self._target else -1.0), True
        elif action is not None:
            raise ValueError(f"unknown action {action!r}")

        if self.steps >= MOVE_LIMIT:
            return -1.0, True
        return 0.0, False


def play_episode(brain, env: WorkshopEnv, target: str, *, learn: bool,
                 policy_rng: random.Random | None = None, episode_id: int = 0,
                 milestones: dict | None = None,
                 reset_brain: bool = True,
                 feedback_frozen: bool = False) -> tuple[bool, int]:
    """Run one episode through ordinary observations, actions and feedback.

    ``milestones`` is read-only instrumentation of environment state; the
    learner never receives it.
    """
    env.start_episode(target, episode_id=episode_id)
    reached = set()
    if brain is not None and reset_brain:
        brain.start_episode()
    for _ in range(MOVE_LIMIT):
        if brain is None:
            action = policy_rng.choice(ACTIONS)
        else:
            action = brain.choose(env.observe(), ACTIONS, learn=learn)
        reward, terminal = env.step(action)
        if env.holding == RAW[target]:
            reached.add("gathered")
        elif env.holding == target:
            reached.update(("gathered", "crafted"))
        if brain is not None and (learn or feedback_frozen):
            brain.feedback(reward, terminal=terminal)
        if terminal:
            if reward > 0.0:
                reached.add("delivered")
            if milestones is not None:
                for name in reached:
                    milestones[name] += 1
            return reward > 0.0, env.steps
    raise AssertionError("the environment must terminate within its move budget")


def play_reversal_phase(brain, env: WorkshopEnv, target: str, *, seed: int,
                        episode_offset: int, capture_pickup: bool,
                        reset_brain: bool = True) -> list[dict]:
    """Train one contract and report route, pickup and silent-action windows."""
    windows = []
    window = {"episodes": 0, "wins": 0, "junction_choices": {},
              "storeroom_interact": 0, "storeroom_silent": 0,
              "successful_pickups": 0, "silent_decisions": 0,
              "decisions": 0}
    episode_count = 1536
    material = RAW[target]

    for index in range(episode_count):
        env.start_episode(target, episode_id=episode_offset + index)
        if reset_brain:
            brain.start_episode()
        saw_junction = False
        for _ in range(MOVE_LIMIT):
            observation = env.observe()
            room, holding = env.room, env.holding
            action = brain.choose(observation, ACTIONS, learn=True)
            if room == "central_hall" and holding == material and not saw_junction:
                key = "None" if action is None else action
                window["junction_choices"][key] = window["junction_choices"].get(key, 0) + 1
                saw_junction = True
            if capture_pickup and room == "storeroom" and holding == "none":
                if action == "interact":
                    window["storeroom_interact"] += 1
                elif action is None:
                    window["storeroom_silent"] += 1
            reward, terminal = env.step(action)
            if room == "storeroom" and holding == "none" and env.holding == material:
                window["successful_pickups"] += 1
            brain.feedback(reward, terminal=terminal)
            window["decisions"] += 1
            window["silent_decisions"] += action is None
            if terminal:
                window["wins"] += reward > 0.0
                break

        window["episodes"] += 1
        if window["episodes"] == 128 or index + 1 == episode_count:
            windows.append({"end_episode": episode_offset + index + 1, **window})
            window = {"episodes": 0, "wins": 0, "junction_choices": {},
                      "storeroom_interact": 0, "storeroom_silent": 0,
                      "successful_pickups": 0, "silent_decisions": 0,
                      "decisions": 0}
    return windows


def run_reversal(candidate: str, preset: str, overrides: dict, seed: int,
                 order: tuple[str, str], no_episode_reset: bool = False) -> dict:
    options = load_config(preset, overrides)
    brain = RustSpikingBrain((ACTIONS,), seed, **options)
    env = WorkshopEnv(seed + 100_003)
    phases = []
    offset = 0
    for phase_index, target in enumerate(order):
        windows = play_reversal_phase(
            brain, env, target, seed=seed, episode_offset=offset,
            capture_pickup=seed == 17,
            reset_brain=not no_episode_reset,
        )
        offset += 1536
        inhibition = {}
        if options.get("exploration", "standard") == "local-homeostatic":
            motors = dict(zip(ACTIONS, brain.research.motors(ACTIONS)))
            sources = brain.research.state.last_decision_sources
            for action, motor in motors.items():
                values = [link.motor_inhibition for source in sources
                          if (link := brain.research.link(source, motor)) is not None]
                inhibition[action] = sum(values) / len(values) if values else 0.0
        phases.append({"target": target, "role": "phase_A" if phase_index == 0 else "phase_B",
                       "windows": windows, "mean_motor_inhibition": inhibition})
    return {"candidate": candidate, "preset": preset, "overrides": overrides,
            "seed": seed, "order": list(order), "phases": phases,
            "resolved_config": brain.config_toml(),
            "no_episode_reset": no_episode_reset}


def probe(brain, seed: int, target: str, *, episode_base: int,
          uninterrupted: bool = False) -> dict:
    """Evaluate a frozen snapshot on a 30-trial panel."""
    frozen = deepcopy(brain)
    frozen.rng.seed(seed + 700_001 + episode_base)
    boundary_start = int(frozen.counters().get("endogenous_boundaries", 0))
    env = WorkshopEnv(seed + 300_007)
    wins = 0
    winning_steps = []
    trials = []
    for index in range(PROBE_COUNT):
        won, steps = play_episode(frozen, env, target, learn=False,
                                  episode_id=episode_base + index,
                                  reset_brain=not uninterrupted,
                                  feedback_frozen=uninterrupted)
        if won:
            wins += 1
            winning_steps.append(steps)
        if uninterrupted:
            trials.append({"trial": index + 1, "won": bool(won),
                           "cumulative_accuracy": wins / (index + 1)})
    result = {
        "wins": wins,
        "episodes": PROBE_COUNT,
        "mean_steps_on_wins": (sum(winning_steps) / len(winning_steps)) if winning_steps else None,
        "endogenous_boundaries": int(frozen.counters().get("endogenous_boundaries", 0)) - boundary_start,
    }
    if uninterrupted:
        result["trial_accuracy"] = trials
    return result


def subgoal_counters(brain) -> dict:
    counters = brain.counters()
    return {"pulses": int(counters["subgoal_pulses_fired"]),
            "reward_total": float(counters["subgoal_reward_total"])}


def train_preset(candidate: str, seed: int, no_episode_reset: bool = False,
                 uninterrupted_probes: bool = False) -> dict:
    preset, overrides = CANDIDATES.get(candidate, (candidate, {}))
    options = load_config(preset, overrides)
    brain = RustSpikingBrain((ACTIONS,), seed, **options)
    config_toml = brain.config_toml()
    boundary_start = int(brain.counters().get("endogenous_boundaries", 0))
    env = WorkshopEnv(seed + 100_003)
    training = {}
    probes = {}
    offset = 0

    wins = 0
    milestones = dict.fromkeys(MILESTONES, 0)
    before = subgoal_counters(brain)
    for index in range(PHASE_EPISODES[0][2]):
        won, _ = play_episode(brain, env, "ingot", learn=True, episode_id=offset + index,
                              milestones=milestones,
                              reset_brain=not no_episode_reset)
        wins += won
    training["A"] = {"wins": int(wins), "episodes": PHASE_EPISODES[0][2],
                     "milestones": milestones, "subgoal": phase_delta(brain, before)}
    offset += PHASE_EPISODES[0][2]
    probes["A_after_A"] = probe(brain, seed, "ingot", episode_base=1_000_000,
                                 uninterrupted=uninterrupted_probes)

    wins = 0
    milestones = dict.fromkeys(MILESTONES, 0)
    before = subgoal_counters(brain)
    for index in range(PHASE_EPISODES[1][2]):
        won, _ = play_episode(brain, env, "elixir", learn=True,
                              episode_id=offset + index, milestones=milestones,
                              reset_brain=not no_episode_reset)
        wins += won
    training["B"] = {"wins": int(wins), "episodes": PHASE_EPISODES[1][2],
                       "milestones": milestones, "subgoal": phase_delta(brain, before)}
    offset += PHASE_EPISODES[1][2]
    probes["B_after_B"] = probe(brain, seed, "elixir", episode_base=2_000_000,
                                 uninterrupted=uninterrupted_probes)
    probes["A_after_B"] = probe(brain, seed, "ingot", episode_base=3_000_000,
                                 uninterrupted=uninterrupted_probes)

    wins = 0
    milestones = dict.fromkeys(MILESTONES, 0)
    before = subgoal_counters(brain)
    for index in range(PHASE_EPISODES[2][2]):
        won, _ = play_episode(brain, env, "ingot", learn=True,
                              episode_id=offset + index, milestones=milestones,
                              reset_brain=not no_episode_reset)
        wins += won
    training["A_return"] = {"wins": int(wins), "episodes": PHASE_EPISODES[2][2],
                       "milestones": milestones, "subgoal": phase_delta(brain, before)}
    probes["A_return"] = probe(brain, seed, "ingot", episode_base=4_000_000,
                                uninterrupted=uninterrupted_probes)

    return {"candidate": candidate, "seed": seed, "config_toml": config_toml,
            "training": training, "probes": probes,
            "no_episode_reset": no_episode_reset,
            "uninterrupted_probes": uninterrupted_probes,
            "endogenous_boundaries_training": int(brain.counters().get("endogenous_boundaries", 0)) - boundary_start}


def phase_delta(brain, before: dict) -> dict:
    after = subgoal_counters(brain)
    return {key: after[key] - before[key] for key in after}


def train_random(seed: int) -> dict:
    policy = random.Random(seed + 500_009)
    env = WorkshopEnv(seed + 100_003)
    training = {}
    probes = {}
    offset = 0
    for label, target, episodes in PHASE_EPISODES:
        wins = 0
        milestones = dict.fromkeys(MILESTONES, 0)
        for index in range(episodes):
            won, _ = play_episode(None, env, target, learn=False, policy_rng=policy,
                                  episode_id=offset + index, milestones=milestones)
            wins += won
        training[label] = {"wins": int(wins), "episodes": episodes, "milestones": milestones}
        offset += episodes
        if label == "A":
            probes["A_after_A"] = random_probe(policy, seed, "ingot", 1_000_000)
        elif label == "B":
            probes["B_after_B"] = random_probe(policy, seed, "elixir", 2_000_000)
            probes["A_after_B"] = random_probe(policy, seed, "ingot", 3_000_000)
        else:
            probes["A_return"] = random_probe(policy, seed, "ingot", 4_000_000)
    return {"candidate": "random", "seed": seed,
            "config_toml": 'policy = "uniform_random"\nactions = [' +
                           ", ".join(f'"{action}"' for action in ACTIONS) + "]\n",
            "training": training, "probes": probes}


def random_probe(policy_rng: random.Random, seed: int, target: str, episode_base: int) -> dict:
    env = WorkshopEnv(seed + 300_007)
    wins = 0
    winning_steps = []
    for index in range(PROBE_COUNT):
        won, steps = play_episode(None, env, target, learn=False, policy_rng=policy_rng,
                                  episode_id=episode_base + index)
        if won:
            wins += 1
            winning_steps.append(steps)
    return {"wins": wins, "episodes": PROBE_COUNT,
            "mean_steps_on_wins": (sum(winning_steps) / len(winning_steps)) if winning_steps else None}


def aggregate(records: list[dict]) -> list[dict]:
    summaries = []
    for candidate in ("random", *PRESETS):
        subset = [record for record in records if record["candidate"] == candidate]
        if not subset:
            continue
        training = {}
        for phase in ("A", "B", "A_return"):
            wins = sum(record["training"][phase]["wins"] for record in subset)
            episodes = sum(record["training"][phase]["episodes"] for record in subset)
            training[phase] = {"wins": wins, "episodes": episodes,
                               "win_rate": wins / episodes if episodes else 0.0,
                               "milestones": {name: sum(record["training"][phase]["milestones"][name]
                                                        for record in subset)
                                              for name in MILESTONES}}
            if all("subgoal" in record["training"][phase] for record in subset):
                training[phase]["subgoal_pulses"] = sum(
                    record["training"][phase]["subgoal"]["pulses"] for record in subset)
        probes = {}
        for label in ("A_after_A", "B_after_B", "A_after_B", "A_return"):
            values = [record["probes"][label] for record in subset]
            wins = sum(value["wins"] for value in values)
            weight = sum(value["wins"] for value in values)
            weighted_steps = sum(value["mean_steps_on_wins"] * value["wins"] for value in values
                                 if value["mean_steps_on_wins"] is not None)
            probes[label] = {"wins": wins, "episodes": sum(value["episodes"] for value in values),
                             "mean_steps_on_wins": weighted_steps / weight if weight else None}
        summaries.append({"candidate": candidate, "seeds": [r["seed"] for r in subset],
                          "training": training, "probes": probes})
    return summaries


def print_table(summaries: list[dict]) -> None:
    print("| Preset | Train A | Train B | Train A return | A after A | B after B | A after B | A return |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for summary in summaries:
        train = summary["training"]
        probes = summary["probes"]
        values = [f"{probes[name]['wins']}/{probes[name]['episodes']}" for name in
                  ("A_after_A", "B_after_B", "A_after_B", "A_return")]
        print(f"| `{summary['candidate']}` | {train['A']['wins']}/{train['A']['episodes']} "
              f"({train['A']['win_rate']:.3f}) | {train['B']['wins']}/{train['B']['episodes']} "
              f"({train['B']['win_rate']:.3f}) | {train['A_return']['wins']}/"
              f"{train['A_return']['episodes']} ({train['A_return']['win_rate']:.3f}) | "
              + " | ".join(values) + " |")
    print()
    print("| Preset | Phase | Gathered | Crafted | Delivered | Subgoal pulses |")
    print("| --- | --- | ---: | ---: | ---: | ---: |")
    for summary in summaries:
        for phase in ("A", "B", "A_return"):
            train = summary["training"][phase]
            m = train["milestones"]
            print(f"| `{summary['candidate']}` | {phase} | {m['gathered']} | {m['crafted']} | "
                  f"{m['delivered']} | {train.get('subgoal_pulses', '-')} |")


def run_one(candidate: str, seed: int, no_episode_reset: bool = False,
            uninterrupted_probes: bool = False) -> dict:
    return (train_random(seed) if candidate == "random"
            else train_preset(candidate, seed, no_episode_reset=no_episode_reset,
                              uninterrupted_probes=uninterrupted_probes))


def parse_overrides(values: list[str]) -> dict:
    overrides = {}
    for entry in values:
        key, separator, value = entry.partition("=")
        if not separator or not key:
            raise ValueError(f"override must have KEY=VALUE form, got {entry!r}")
        if value.lower() in ("true", "false"):
            parsed = value.lower() == "true"
        else:
            try:
                parsed = int(value)
            except ValueError:
                try:
                    parsed = float(value)
                except ValueError:
                    parsed = value
        overrides[key] = parsed
    return overrides


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--presets", nargs="+", choices=PRESETS, default=PRESETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("results/workshop_transfer.jsonl"))
    parser.add_argument("--no-episode-reset", action="store_true",
                        help="keep the brain state continuous between training episodes")
    parser.add_argument("--uninterrupted-probes", action="store_true",
                        help="run each frozen 30-trial probe panel on one clone without episode resets")
    parser.add_argument("--override", nargs="+", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--orders", nargs="+", choices=("ingot-elixir", "elixir-ingot"),
                        default=("ingot-elixir", "elixir-ingot"))
    parser.add_argument("--phase-b-telemetry", action="store_true",
                        help="run checkpointed context, synapse and reward diagnostics")
    args = parser.parse_args(argv)
    if args.jobs < 1 or not args.seeds:
        parser.error("jobs must be positive and at least one seed is required")

    if args.override:
        try:
            overrides = parse_overrides([entry for group in args.override for entry in group])
        except ValueError as error:
            parser.error(str(error))
        candidates = []
        for preset in args.presets:
            candidates.append((preset, preset, {}))
            candidates.append((f"{preset}+override", preset, overrides))
        orders = {"ingot-elixir": ("ingot", "elixir"),
                  "elixir-ingot": ("elixir", "ingot")}
        jobs = [(candidate, preset, option_overrides, seed, orders[order], args.no_episode_reset)
                for candidate, preset, option_overrides in candidates
                for order in args.orders for seed in args.seeds]
        records = []
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as output:
            output.write(json.dumps({"type": "metadata", "presets": args.presets,
                                     "overrides": overrides, "seeds": args.seeds,
                                     "orders": args.orders,
                                     "no_episode_reset": args.no_episode_reset,
                                     "uninterrupted_probes": args.uninterrupted_probes}) + "\n")
            output.flush()
            with ProcessPoolExecutor(max_workers=args.jobs) as pool:
                futures = {pool.submit(run_reversal, *job): job for job in jobs}
                for future in as_completed(futures):
                    record = future.result()
                    records.append(record)
                    output.write(json.dumps({"type": "result", **record}, sort_keys=True) + "\n")
                    output.flush()
                    phase_b = record["phases"][1]
                    print(f"completed {record['candidate']} seed {record['seed']} "
                          f"{'→'.join(record['order'])}: {sum(w['wins'] for w in phase_b['windows'])}/1536",
                          file=sys.stderr, flush=True)
        for record in sorted(records, key=lambda row: (
                row["candidate"], row["order"], row["seed"])):
            phase_b = record["phases"][1]
            totals = {key: sum(window[key] for window in phase_b["windows"])
                      for key in ("wins", "successful_pickups", "storeroom_interact",
                                  "storeroom_silent", "silent_decisions", "decisions")}
            junction = {}
            for window in phase_b["windows"]:
                for action, count in window["junction_choices"].items():
                    junction[action] = junction.get(action, 0) + count
            print(record["candidate"], record["seed"], "→".join(record["order"]), totals,
                  junction)
        return

    if args.phase_b_telemetry:
        from experiments.workshop_phase_b_telemetry import main as telemetry_main
        telemetry_args = ["--seeds", *(str(seed) for seed in args.seeds),
                          "--output", str(args.output)]
        telemetry_main(telemetry_args)
        return

    candidates = ("random", *args.presets)
    jobs = [(candidate, seed, args.no_episode_reset, args.uninterrupted_probes)
            for candidate in candidates for seed in args.seeds]
    records = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(run_one, *job): job for job in jobs}
        for future in as_completed(futures):
            candidate, seed, _, _ = futures[future]
            record = future.result()
            records.append(record)
            print(f"completed {candidate} seed {seed}", file=sys.stderr, flush=True)

    records.sort(key=lambda record: (candidates.index(record["candidate"]), record["seed"]))
    summaries = aggregate(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        output.write(json.dumps({"type": "metadata", "environment": "workshop_switchyard",
                                 "seeds": list(args.seeds), "presets": list(args.presets),
                                 "no_episode_reset": args.no_episode_reset,
                                 "uninterrupted_probes": args.uninterrupted_probes,
                                 "random_control": True, "actions": ACTIONS,
                                 "phase_episodes": {key: count for key, _, count in PHASE_EPISODES},
                                 "frozen_probes_per_measure": PROBE_COUNT,
                                 "move_limit": MOVE_LIMIT}) + "\n")
        for record in records:
            output.write(json.dumps({"type": "metadata", "candidate": record["candidate"],
                                     "seed": record["seed"],
                                     "config_toml": record["config_toml"]}, sort_keys=True) + "\n")
            output.write(json.dumps({"type": "result", **record}, sort_keys=True) + "\n")
        for summary in summaries:
            output.write(json.dumps({"type": "summary", **summary}, sort_keys=True) + "\n")
    print_table(summaries)
    print(f"Results written to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
