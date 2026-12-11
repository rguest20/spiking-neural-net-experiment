"""Trace acquisition and contract-specific choices during workshop training."""

import argparse
import json
from pathlib import Path

from brain import RustSpikingBrain
from brain.options import load_config
from experiments.workshop_transfer import ACTIONS, MOVE_LIMIT, PHASE_EPISODES, RAW, WorkshopEnv


WINDOW = 128


def train_phase(brain, env, contract, episode_offset, phase_index):
    windows = []
    window = {"episodes": 0, "wins": 0, "gathered": 0, "crafted": 0,
              "delivered": 0, "junction_choices": {}}
    material = RAW[contract]
    episode_count = PHASE_EPISODES[phase_index][2]

    for episode in range(episode_count):
        env.start_episode(contract, episode_id=episode_offset + episode)
        brain.start_episode()
        episode_stages = set()
        saw_material_junction = False

        for _ in range(MOVE_LIMIT):
            observation = env.observe()
            action = brain.choose(observation, ACTIONS, learn=True)
            if (not saw_material_junction and env.room == "central_hall"
                    and env.holding == material):
                choice = "none" if action is None else action
                window["junction_choices"][choice] = window["junction_choices"].get(choice, 0) + 1
                saw_material_junction = True

            reward, terminal = env.step(action)
            if env.holding == RAW[contract]:
                episode_stages.add("gathered")
            elif env.holding == contract:
                episode_stages.update(("gathered", "crafted"))
            if brain is not None:
                brain.feedback(reward, terminal=terminal)
            if terminal:
                if reward > 0.0:
                    episode_stages.add("delivered")
                    window["wins"] += 1
                break

        for stage in episode_stages:
            window[stage] += 1
        window["episodes"] += 1
        if window["episodes"] == WINDOW or episode + 1 == episode_count:
            windows.append({"end_episode": episode_offset + episode + 1,
                            "contract": contract, **window})
            window = {"episodes": 0, "wins": 0, "gathered": 0, "crafted": 0,
                      "delivered": 0, "junction_choices": {}}

    return windows


def run(seed, order):
    brain = RustSpikingBrain((ACTIONS,), seed, **load_config("vte_referee_td"))
    env = WorkshopEnv(seed + 100_003)
    phases = []
    episode_offset = 0
    for phase_index, contract in enumerate(order):
        windows = train_phase(brain, env, contract, episode_offset, phase_index)
        episode_offset += PHASE_EPISODES[phase_index][2]
        phases.append({"contract": contract, "windows": windows})
    return {"seed": seed, "order": order, "phases": phases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 71, 101, 203])
    parser.add_argument("--output", type=Path, default=Path("results/workshop_learning_dynamics.jsonl"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        for order in (("ingot", "elixir"), ("elixir", "ingot")):
            for seed in args.seeds:
                record = run(seed, order)
                output.write(json.dumps(record, sort_keys=True) + "\n")
                output.flush()
                phase_summary = []
                for phase in record["phases"]:
                    windows = phase["windows"]
                    phase_summary.append((phase["contract"], sum(w["wins"] for w in windows),
                                          sum(w["gathered"] for w in windows),
                                          sum(w["crafted"] for w in windows),
                                          sum(w["delivered"] for w in windows)))
                print(record["seed"], "→".join(record["order"]), phase_summary, flush=True)


if __name__ == "__main__":
    main()
