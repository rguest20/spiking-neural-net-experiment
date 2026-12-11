"""Checkpointed synaptic and reward telemetry for workshop phase switches."""

import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path

from brain import RustSpikingBrain
from brain.options import load_config
from experiments.workshop_transfer import ACTIONS, MOVE_LIMIT, PHASE_EPISODES, RAW, WorkshopEnv


CHECKPOINTS = (0, 128, 512, 1024, 1536)
MATERIAL_ACTION = {"ore": "north", "herb": "south"}
MOTOR_NAMES = {"north", "south", "west", "east", "interact"}


def relay_positions(brain, feature):
    sensors = brain.research.encode((feature,), ACTIONS)
    return {brain.research.relay(sensor) for sensor in sensors}


def motor_drive_probe(brain, features):
    frozen = deepcopy(brain)
    frozen.start_episode()
    material_feature = next(feature for feature in features if feature.startswith("holding:"))
    room_feature = "room:central_hall"
    input_categories = {}
    for (_, key), receptor in frozen.research.state.receptors.items():
        source = frozen.research.relay(receptor)
        key_features = set(key)
        if key_features == {room_feature}:
            input_categories[source] = "room_central_hall"
        elif key_features == {material_feature}:
            input_categories[source] = material_feature
        elif {room_feature, material_feature}.issubset(key_features):
            input_categories[source] = "room_material_sensory_conjunction"
        elif len(key_features) > 1:
            input_categories[source] = "other_sensory_conjunction"
        else:
            input_categories[source] = "other_sensory_relay"
    conjunctions = set(frozen.research.state.conjunction_cells)
    motors = dict(zip(ACTIONS, frozen.research.motors(ACTIONS)))
    motor_names = {position: name for name, position in motors.items()}
    sums = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))

    with frozen.research.record_ticks() as ticks:
        action = frozen.choose(features, ACTIONS, learn=False)

    for tick in ticks:
        for source, target, _weight, effective in tick["incoming"]:
            motor = motor_names.get(target)
            if motor not in MOTOR_NAMES:
                continue
            link = frozen.research.link(source, target)
            if link is None:
                continue
            if source in conjunctions:
                category = "conjunction"
            else:
                category = input_categories.get(source, "other")

            output = sums[motor][category]
            output["effective_drive"] += effective
            output["w_stable"] += link.stable
            output["w_labile"] += link.labile
            output["w_fast"] += link.fast
            output["failure_brake"] += link.failure_brake
            output["active_contacts"] += 1
            gain = link.temporal_gain
            output["temporal_context_delta"] += link.stable * (gain - 1.0)

    reward_state = frozen.research.reward
    critic = None if reward_state is None else {
        "value": reward_state.td_value,
        "positive_prediction": reward_state.td_prediction[0],
        "negative_prediction": reward_state.td_prediction[1],
    }
    return {"selected_action": action, "critic_at_probe": critic,
            "motors": {motor: {category: dict(values) for category, values in categories.items()}
                       for motor, categories in sums.items()}}


def conjunction_probe(brain, material):
    growth = brain.research.state.conjunction_growth
    if growth is None:
        return {"growth_enabled": False, "grown": False, "pair_observed": False}
    room = relay_positions(brain, "room:central_hall")
    holding = relay_positions(brain, f"holding:{material}")
    candidates = {tuple(sorted((left, right))) for left in room for right in holding if left != right}
    grown_pairs = {tuple(sorted(pair)) for pair in growth.grown}
    observed_pairs = {tuple(sorted(pair)) for pair in growth.pairs}
    return {"growth_enabled": True,
            "grown": bool(candidates & grown_pairs),
            "pair_observed": bool(candidates & observed_pairs),
            "matching_grown_pairs": len(candidates & grown_pairs),
            "matching_observed_pairs": len(candidates & observed_pairs)}


def checkpoint(brain, seed, phase_order, episodes, material):
    features = ("room:central_hall", f"holding:{material}", "station:empty",
                "bellows:hiss", "spark:dim", "dust:mote")
    data = {"seed": seed, "order": phase_order, "phase_b_episodes": episodes,
            "probe_material": material,
            "central_hall": motor_drive_probe(brain, features),
            "conjunction": conjunction_probe(brain, material)}
    if seed == 17:
        store_features = ("room:storeroom", "holding:none", "station:ready",
                          "bellows:hiss", "spark:dim", "dust:mote")
        data["storeroom"] = motor_drive_probe(brain, store_features)
    return data


def run(seed, phase_order):
    brain = RustSpikingBrain((ACTIONS,), seed, **load_config("vte_referee_td"))
    env = WorkshopEnv(seed + 100_003)
    records = []
    offset = 0
    for phase_index, contract in enumerate(phase_order):
        material = RAW[contract]
        episode_count = PHASE_EPISODES[phase_index][2]
        is_reversal = phase_index == 1
        window_start = 0
        checkpoint_targets = CHECKPOINTS if is_reversal else ()
        if is_reversal:
            records.append(checkpoint(brain, seed, phase_order, 0, material))

        signal_steps = 0
        paused_steps = 0
        competence_sum = 0.0
        wrong_transition_td_errors = []
        negative_terminals = 0
        for episode in range(episode_count):
            env.start_episode(contract, episode_id=offset + episode)
            brain.start_episode()
            for _ in range(MOVE_LIMIT):
                features = env.observe()
                room = env.room
                holding = env.holding
                action = brain.choose(features, ACTIONS, learn=True)
                reward, terminal = env.step(action)
                brain.feedback(reward, terminal=terminal)

                if is_reversal:
                    reward_state = brain.research.reward
                    if reward_state is not None:
                        signal_steps += 1
                        paused_steps += reward_state.stable_writes_paused
                        competence_sum += reward_state.global_competence
                        if (room == "central_hall" and holding == material
                                and action in MOTOR_NAMES
                                and action != MATERIAL_ACTION[material]):
                            wrong_transition_td_errors.append(reward_state.last_td_error)
                    if terminal and reward < 0:
                        negative_terminals += 1

                if terminal:
                    break

            completed = episode + 1
            if is_reversal and completed in checkpoint_targets[1:]:
                record = checkpoint(brain, seed, phase_order, completed, material)
                record["signal_summary"] = {
                    "steps_observed": signal_steps,
                    "stable_writes_paused_duty": paused_steps / signal_steps if signal_steps else 0.0,
                    "mean_global_competence": competence_sum / signal_steps if signal_steps else 0.0,
                    "wrong_workstation_transitions": len(wrong_transition_td_errors),
                    "mean_td_error_after_wrong_transition": (
                        sum(wrong_transition_td_errors) / len(wrong_transition_td_errors)
                        if wrong_transition_td_errors else None),
                    "negative_terminal_feedback": negative_terminals,
                }
                records.append(record)
        offset += episode_count
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 71, 101, 203])
    parser.add_argument("--output", type=Path, default=Path("results/workshop_phase_b_telemetry.jsonl"))
    args = parser.parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        for order in (("ingot", "elixir"), ("elixir", "ingot")):
            for seed in args.seeds:
                for record in run(seed, order):
                    output.write(json.dumps(record, sort_keys=True) + "\n")
                    output.flush()
                print(seed, "→".join(order), "finished", flush=True)


if __name__ == "__main__":
    main()
