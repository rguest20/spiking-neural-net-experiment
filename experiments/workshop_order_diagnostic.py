"""Compare workshop contract order and inspect sensory-to-motor context gains.

This is a frozen-probe diagnostic. Research snapshots are read-only and are
used only to report neural state after ordinary training and interaction.
"""

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

from brain import RustSpikingBrain
from brain.options import load_config
from experiments.workshop_transfer import (
    ACTIONS, MOVE_LIMIT, PHASE_EPISODES, PROBE_COUNT, RAW, WorkshopEnv,
    play_episode,
)


def inspect_context(brain, target):
    """Summarise anchored sensory-to-motor contacts relevant to a target cue."""
    material = RAW[target]
    motors = set(brain.research.motors(ACTIONS))
    sensors = brain.research.encode(
        (f"room:central_hall", f"holding:{material}", "station:empty"),
        ACTIONS,
    )
    sensor_relays = {brain.research.relay(sensor) for sensor in sensors}
    contacts = []
    for source, node in brain.research.nodes.items():
        if source not in sensor_relays:
            continue
        for target_motor, link in node.links.items():
            if target_motor in motors and link.plastic:
                contacts.append({
                    "source": source,
                    "motor": target_motor,
                    "weight": link.weight,
                    "stable": link.stable,
                    "gain": link.temporal_gain,
                    "anchored": link.temporal_anchor is not None,
                })
    return contacts


def probe(brain, seed, target, base, *, ablate_context=False):
    frozen = deepcopy(brain)
    if ablate_context:
        frozen.research.ablate_temporal_anchors()
    frozen.rng.seed(seed + 700_001 + base)
    env = WorkshopEnv(seed + 300_007)
    wins = 0
    stages = Counter()
    junction_choices = Counter()
    for index in range(PROBE_COUNT):
        env.start_episode(target, episode_id=base + index)
        frozen.start_episode()
        seen_junction = False
        episode_stages = set()
        for _ in range(MOVE_LIMIT):
            observation = env.observe()
            action = frozen.choose(observation, ACTIONS, learn=False)
            if env.room == "central_hall" and env.holding == RAW[target] and not seen_junction:
                junction_choices[action] += 1
                seen_junction = True
                episode_stages.add("gathered")
            reward, terminal = env.step(action)
            if env.holding == target:
                episode_stages.add("crafted")
            if terminal:
                wins += reward > 0
                if reward > 0:
                    episode_stages.add("delivered")
                stages.update(episode_stages)
                break
    return {"wins": wins, "stages": dict(stages),
            "first_material_choice": dict(junction_choices)}


def run(seed, order):
    brain = RustSpikingBrain((ACTIONS,), seed, **load_config("vte_referee_td"))
    env = WorkshopEnv(seed + 100_003)
    outcomes = {}
    offset = 0
    for phase_index, contract in enumerate(order):
        episode_count = PHASE_EPISODES[phase_index][2]
        training = Counter()
        for episode in range(episode_count):
            won, _ = play_episode(brain, env, contract, learn=True,
                                  episode_id=offset + episode)
            training["wins"] += won
        offset += episode_count
        outcomes[f"after_{contract}_{phase_index + 1}"] = {
            "training_wins": training["wins"],
            "probe": probe(brain, seed, contract, 1_000_000 + phase_index * 1_000_000),
            "other_contract_probe": probe(
                brain, seed, "elixir" if contract == "ingot" else "ingot",
                1_500_000 + phase_index * 1_000_000,
            ),
            "other_contract_probe_without_temporal_anchors": probe(
                brain, seed, "elixir" if contract == "ingot" else "ingot",
                1_500_000 + phase_index * 1_000_000, ablate_context=True,
            ),
            "target_context_contacts": inspect_context(brain, contract),
            "other_context_contacts": inspect_context(
                brain, "elixir" if contract == "ingot" else "ingot"),
        }
    return {"seed": seed, "order": order, "outcomes": outcomes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 47, 59, 61, 67])
    parser.add_argument("--output", type=Path, default=Path("results/workshop_order_diagnostic.jsonl"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    schedules = (("ingot",), ("elixir",), ("ingot", "elixir"), ("elixir", "ingot"))
    records = [run(seed, order) for order in schedules for seed in args.seeds]
    with args.output.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, sort_keys=True) + "\n")
    for record in records:
        print(record["seed"], "→".join(record["order"]),
              {phase: (value["probe"]["wins"], value["other_contract_probe"]["wins"],
                       value["other_contract_probe_without_temporal_anchors"]["wins"])
               for phase, value in record["outcomes"].items()})


if __name__ == "__main__":
    main()
