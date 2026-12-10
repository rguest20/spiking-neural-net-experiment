"""Trace red-to-blue dungeon interference and test internal replay/inhibition."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
from random import Random
from statistics import median

from brain import create_brain
from brain.options import STABILITY_PREVIOUS, add_config_arguments, config_selections
from experiments.game_retention import CONDITIONS as RETENTION_CONDITIONS, START_NAMES
from experiments.dungeon_frustration import STARTS
from experiments.games import dungeon
from experiments.knowledge_stability import FULL


SEEDS = (17, 29, 47, 59, 61, 67)
IDLE_TICKS = 128
FULL_NO_REPLAY = tuple(system for system in FULL if system != "replay")
CONDITIONS = {
    "current": {"options": RETENTION_CONDITIONS["full-biological-64"], "idle": None,
                "associative": False, "inhibitory": None},
    "protected-contradiction": {
        "options": {**RETENTION_CONDITIONS["full-biological-64"],
                    "context_protected_contradiction": True},
        "idle": None, "associative": False, "inhibitory": None},
    "d2-nogo-brake": {
        "options": {**RETENTION_CONDITIONS["full-biological-64"],
                    "failed_action_brake": 2.0, "failed_action_decay": 0.90,
                    "failure_jitter_gain": 0.35},
        "idle": None, "associative": False, "inhibitory": None},
    "d2-nogo-brake-3.5": {
        "options": RETENTION_CONDITIONS["d2-nogo-brake-3.5"],
        "idle": None, "associative": False, "inhibitory": None},
    "failed-action-brake-3.5": {
        "options": RETENTION_CONDITIONS["failed-action-brake-3.5"],
        "idle": None, "associative": False, "inhibitory": None},
    "failed-action-brake": {
        "options": {**RETENTION_CONDITIONS["full-biological-64"],
                    "failed_action_brake": 2.0, "failed_action_decay": 0.90},
        "idle": None, "associative": False, "inhibitory": None},
    "failure-jitter": {
        "options": {**RETENTION_CONDITIONS["full-biological-64"],
                    "failure_jitter_gain": 0.35},
        "idle": None, "associative": False, "inhibitory": None},
    "frustration-growth": {
        "options": {**RETENTION_CONDITIONS["full-biological-64"],
                    "frustration_gain": 1.0, "frustration_mode": "growth"},
        "idle": None, "associative": False, "inhibitory": None},
    "frustration-suppression": {
        "options": {**RETENTION_CONDITIONS["full-biological-64"],
                    "frustration_gain": 1.0, "frustration_mode": "suppress"},
        "idle": None, "associative": False, "inhibitory": None},
    "quiet-control": {"options": RETENTION_CONDITIONS["full-biological-64"], "idle": False,
                       "associative": False, "inhibitory": None},
    "endogenous-replay": {"options": RETENTION_CONDITIONS["full-biological-64"], "idle": True,
                           "associative": False, "inhibitory": None},
    "replay-disabled": {"options": RETENTION_CONDITIONS["full-biological-64"], "idle": True,
                         "associative": False, "inhibitory": None,
                         "systems": FULL_NO_REPLAY},
    "associative-control": {"options": RETENTION_CONDITIONS["full-biological-64"], "idle": None,
                             "associative": True, "inhibitory": False},
    "associative-inhibition": {"options": RETENTION_CONDITIONS["full-biological-64"], "idle": None,
                               "associative": True, "inhibitory": True},
}


def train(brain, seed, episodes, lock, idle, arbiter_stats=None,
          no_episode_reset=False, boundary_diagnostics=None):
    wins = dict.fromkeys(START_NAMES, 0)
    prediction = brain.research.prediction
    cue_bursts_before = 0 if prediction is None else prediction.cue_replay_bursts
    cue_checks_before = 0 if prediction is None else prediction.cue_replay_trigger_checks
    cue_familiar_before = 0 if prediction is None else prediction.cue_replay_familiar_checks
    cue_signal_before = 0 if prediction is None else prediction.cue_replay_signal_checks
    diagnostic_episodes = {0, 1, episodes - 1}
    for episode in range(episodes):
        if not no_episode_reset:
            brain.start_episode()
        index = episode % len(STARTS)
        scene = STARTS[index]
        world = Random(seed + episode)
        won = False
        first_decision = True
        episode_diagnostic = None
        for _ in range(32):
            cue = dungeon.shared_observation(scene, world, unfamiliar=False)
            if first_decision and boundary_diagnostics is not None and episode in diagnostic_episodes:
                state = brain.research.state
                episode_diagnostic = {
                    "episode": episode,
                    "reset_called": not no_episode_reset,
                    "pre_decision_sensory_stall": state.last_sensory_stall,
                    "pre_decision_sensory_overlap": state.last_sensory_overlap,
                    "pre_decision_failure_brakes": _failure_brake_summary(brain),
                }
                boundary_diagnostics.append(episode_diagnostic)
            action = brain.choose(cue, dungeon.ACTIONS, learn=True)
            if first_decision:
                if episode_diagnostic is not None:
                    state = brain.research.state
                    episode_diagnostic["first_decision_sensory_stall"] = state.last_sensory_stall
                    episode_diagnostic["first_decision_sensory_overlap"] = state.last_sensory_overlap
                    episode_diagnostic["first_decision_failure_brakes"] = _failure_brake_summary(brain)
                first_decision = False
            if arbiter_stats is not None:
                decision = brain.research.state
                arbiter_stats["steps"] += 1
                arbiter_stats["active_steps"] += decision.last_arbiter_alpha > 0.0
                arbiter_stats["conflict_steps"] = arbiter_stats.get("conflict_steps", 0) + (
                    decision.conflict_cells[0] in brain.research.spikes)
            if action is None:
                break
            scene, event = dungeon.step(scene, action, lock, adaptive=True)
            if event == "treasure":
                won = True
                break
        terminal_reward = 1.0 if won else -1.0
        brain.feedback(terminal_reward, terminal=True)
        if episode_diagnostic is not None:
            episode_diagnostic["terminal_reward"] = terminal_reward
            episode_diagnostic["post_terminal_failure_brakes"] = _failure_brake_summary(brain)
        wins[START_NAMES[index]] += won
        if idle is not None:
            # Explicit experimental quiet interval. The learner receives no task cue
            # or target; the replay circuit decides whether to reactivate sequences.
            for _ in range(IDLE_TICKS):
                brain.research.tick((), learn=idle)
    if arbiter_stats is not None:
        arbiter_stats["arbiter_duty_cycle"] = arbiter_stats["active_steps"] / max(1, arbiter_stats["steps"])
        prediction = brain.research.prediction
        arbiter_stats["cue_replay_bursts"] = (0 if prediction is None else prediction.cue_replay_bursts) - cue_bursts_before
        arbiter_stats["cue_replay_trigger_checks"] = (0 if prediction is None else prediction.cue_replay_trigger_checks) - cue_checks_before
        arbiter_stats["cue_replay_familiar_checks"] = (0 if prediction is None else prediction.cue_replay_familiar_checks) - cue_familiar_before
        arbiter_stats["cue_replay_signal_checks"] = (0 if prediction is None else prediction.cue_replay_signal_checks) - cue_signal_before
        arbiter_stats["conflict_duty_cycle"] = arbiter_stats["conflict_steps"] / max(1, arbiter_stats["steps"])
    return wins


def _failure_brake_summary(brain):
    brakes = brain.research.state.braked_links
    values = [float(value) for _, _, value in brakes]
    return {"links": len(values), "sum": sum(values), "max": max(values, default=0.0)}


def panel(brain, seed, lock, unfamiliar, *, uninterrupted_probes=False, trial_log=None):
    probe = deepcopy(brain)
    probe.rng.seed(seed + 1000)
    boundary_start = int(probe.counters().get("endogenous_boundaries", 0))
    omission_start = int(probe.counters().get("endogenous_omission_boundaries", 0))
    wins = dict.fromkeys(START_NAMES, 0)
    starts = (dungeon.Scene(), dungeon.Scene("hallway", "blue"), dungeon.Scene("garden", "blue"))
    trials = []
    for repeat in range(10):
        for index, start in enumerate(starts):
            if not uninterrupted_probes:
                probe.start_episode()
            scene = start
            episode_world = Random(seed + repeat * len(starts) + index)
            won = False
            for _ in range(32):
                cue = dungeon.shared_observation(scene, episode_world, unfamiliar=unfamiliar)
                action = probe.choose(cue, dungeon.ACTIONS, learn=False)
                if action is None:
                    break
                scene, event = dungeon.step(scene, action, lock, adaptive=True)
                if event == "treasure":
                    won = True
                    break
            probe.feedback(1.0 if won else -1.0, terminal=True)
            wins[START_NAMES[index]] += won
            if trial_log is not None:
                trial_number = len(trials) + 1
                cumulative_wins = sum(trial["won"] for trial in trials) + int(won)
                trials.append({"trial": trial_number, "start": START_NAMES[index],
                               "won": bool(won),
                               "cumulative_accuracy": cumulative_wins / trial_number,
                               "endogenous_boundaries": int(probe.counters().get("endogenous_boundaries", 0))
                               - boundary_start,
                               "endogenous_omission_boundaries": int(probe.counters().get(
                                   "endogenous_omission_boundaries", 0)) - omission_start})
    if trial_log is not None:
        trial_log["endogenous_boundaries"] = (
            int(probe.counters().get("endogenous_boundaries", 0)) - boundary_start
        )
        trial_log["endogenous_omission_boundaries"] = (
            int(probe.counters().get("endogenous_omission_boundaries", 0)) - omission_start
        )
        trial_log["trials"] = trials
    return wins


def cue_for(scene, seed):
    return dungeon.shared_observation(scene, Random(seed), unfamiliar=False)


def direct_weights(brain, cue):
    """Sum active sensory-relay contacts into each action and critic cell."""
    active_sensors = brain.research.encode(cue, dungeon.ACTIONS, grow=False)
    relays = sorted({brain.research.relay(sensor) for sensor in active_sensors})
    state = brain.research.state
    motors = state.motors[0]
    reward = brain.research.reward
    source_set = set(reward.sources)
    relays = [relay for relay in relays if relay in source_set]

    def component(target, name):
        total = 0.0
        for source in relays:
            link = brain.research.link(source, target)
            if link is not None:
                total += getattr(link, name)
        return total

    motor = {}
    for action, position in zip(dungeon.ACTIONS, motors, strict=True):
        motor[action] = {name: component(position, name)
                         for name in ("weight", "stable", "labile", "fast", "contradictions")}
    critic = {}
    for name, target in (("positive", reward.positive), ("negative", reward.negative)):
        critic[name] = {field: component(target, field)
                        for field in ("weight", "stable", "labile", "fast", "contradictions")}
    return {"active_sensory_sources": [list(pos) for pos in relays],
            "motor_contacts": motor, "critic_contacts": critic}


def context_gain_summary(brain, cue):
    sensors = brain.research.encode(cue, dungeon.ACTIONS, grow=False)
    relays = sorted({brain.research.relay(sensor) for sensor in sensors})
    motors = brain.research.state.motors[0]
    result = {}
    for action in ("west", "unlock"):
        target = motors[dungeon.ACTIONS.index(action)]
        gains = [link.temporal_gain for source in relays
                 if (link := brain.research.link(source, target)) is not None
                 and link.temporal_anchor is not None]
        result[action] = {"anchored_contacts": len(gains),
                          "median_gain": median(gains) if gains else None,
                          "minimum_gain": min(gains) if gains else None,
                          "gains_below_0_85": sum(gain < 0.85 for gain in gains)}
    return result


def critic_value(brain):
    """Compute the same clipped V(s) output from currently active critic sources."""
    reward = brain.research.reward
    active = set(brain.research.spikes) & set(reward.sources)
    values = {}
    for name, target in (("positive", reward.positive), ("negative", reward.negative)):
        total = 0.0
        for source in active:
            link = brain.research.link(source, target)
            if link is not None:
                total += max(0.0, link.weight)
        values[name] = min(1.0, total)
    values["v"] = values["positive"] - values["negative"]
    return values


def route_trace(brain, seed, start, lock="red"):
    probe = deepcopy(brain)
    probe.rng.seed(seed + 7001)
    scene = start
    world = Random(seed + 7002)
    probe.start_episode()
    trace = []
    for turn in range(32):
        cue = dungeon.shared_observation(scene, world, unfamiliar=False)
        weights = direct_weights(probe, cue)
        probe.sense(cue, dungeon.ACTIONS, learn=False)
        values = critic_value(probe)
        gains = context_gain_summary(probe, cue)
        neural = probe.research.state
        active = probe.research.spikes
        active_inhibition = {name: 0.0 for name in dungeon.ACTIONS}
        for source in neural.interneurons:
            if source not in active:
                continue
            for name, target in zip(dungeon.ACTIONS, neural.motors[0], strict=True):
                link = probe.research.link(source, target)
                if link is not None:
                    active_inhibition[name] += min(0.0, link.weight)
        active_inhibitory_cells = sorted(source for source in neural.interneurons if source in active)
        covert = precision = None
        if (len(neural.last_vte) == len(dungeon.ACTIONS)
                and probe.research.prediction.forward_model is not None):
            def label(key):
                return "|".join(key) if isinstance(key, tuple) and all(isinstance(k, str) for k in key) else str(key)
            covert = {name: {label(key): round(activation, 3)
                             for key, activation in predicted.items()
                             if activation >= 0.2 and not str(key).startswith(("shiny_pebble", "echo"))}
                      for name, predicted in probe.forward_prediction(dungeon.ACTIONS).items()}
            precision = {label(key): round(value, 3) for key, value in probe.forward_precision().items()}
        action = probe.motor_step(dungeon.ACTIONS, learn=False)
        drive = probe.last_motor_drive(dungeon.ACTIONS)
        decision = probe.research.state
        if (covert is not None
                and (len(decision.last_vte) != len(dungeon.ACTIONS)
                     or len(decision.last_vte_sweeps) != len(dungeon.ACTIONS))):
            covert = None
        reward = probe.research.reward
        active_sources = set(decision.last_decision_sources)
        active_brake = dict.fromkeys(dungeon.ACTIONS, 0.0)
        max_brake = dict.fromkeys(dungeon.ACTIONS, 0.0)
        action_for_motor = dict(zip(neural.motors[0], dungeon.ACTIONS, strict=True))
        for source, motor, brake in decision.braked_links:
            if source in active_sources and motor in action_for_motor:
                label = action_for_motor[motor]
                active_brake[label] += brake
                max_brake[label] = max(max_brake[label], brake)
        next_scene, event = dungeon.step(scene, action, lock, adaptive=True)
        stalled = action is not None and next_scene == scene and event != "treasure"
        trace.append({"turn": turn + 1, "room": scene.room, "key": scene.key,
                      "torch": scene.torch, "door_unlocked": scene.unlocked,
                      "action": action, "event": event, "next_room": next_scene.room,
                      "motor_drive": drive, "critic_v": values,
                      "context_gains": gains,
                      "active_brake_after_decision": active_brake,
                      "max_active_brake_after_decision": max_brake,
                      "active_motor_sources": len(active_sources),
                      "stalled": stalled,
                      "sensory_stall_detected": neural.last_sensory_stall,
                      "sensory_overlap": neural.last_sensory_overlap,
                      "shortfall_before_decision": neural.last_failure_shortfall,
                      "arbiter_alpha": decision.last_arbiter_alpha,
                      "conflict_spiked": decision.conflict_cells[0] in probe.research.spikes,
                      "conflict_drive": decision.last_conflict_drive,
                      "habit_uncertainty": decision.last_habit_uncertainty,
                      "forward_reliability": decision.last_forward_reliability,
                      "td_error": reward.last_td_error if reward.last_td_compared and reward.td_value is not None else None,
                      "active_inhibitory_drive": active_inhibition,
                      "active_inhibitory_cells": [list(pos) for pos in active_inhibitory_cells],
                      "active_contact_summary": weights})
        if covert is not None:
            trace[-1]["vte"] = {name: {"value": value, "change": change, "bias": bias}
                                for name, (value, change, bias) in zip(dungeon.ACTIONS, decision.last_vte, strict=True)}
            trace[-1]["vte_predicted_next"] = covert
            trace[-1]["vte_precision"] = precision
            trace[-1]["vte_sweeps"] = {
                name: {"depth": depth, "value_depth": value_depth,
                       "mean_precision": mean_precision, "stop_reason": reason}
                for name, (depth, value_depth, mean_precision, reason)
                in zip(dungeon.ACTIONS, decision.last_vte_sweeps, strict=True)}
        terminal = event == "treasure" or action is None or turn == 31
        feedback = (1.0 if event == "treasure" else -1.0) if terminal else None
        if terminal:
            probe.feedback(feedback, terminal=True)
        outcome = probe.research.state
        trace[-1]["feedback"] = feedback
        trace[-1]["brake_contacts"] = len(outcome.braked_links)
        trace[-1]["failure_shortfall"] = outcome.last_failure_shortfall
        scene = next_scene
        if event == "treasure":
            break
        if action is None:
            break
    return trace


def replay_stats(brain):
    state = brain.research.prediction
    if state is None:
        return {"replay_ticks": 0, "replayed_edges": 0, "temporal_updates": 0}
    return {"replay_ticks": state.replay_ticks,
            "replayed_edges": state.replayed_edges,
            "temporal_updates": state.temporal_updates}


def inhibition_summary(brain):
    state = brain.research.state
    total = {name: 0.0 for name in dungeon.ACTIONS}
    nonzero = {name: 0 for name in dungeon.ACTIONS}
    for source in state.interneurons:
        for name, target in zip(dungeon.ACTIONS, state.motors[0], strict=True):
            link = brain.research.link(source, target)
            if link is not None:
                total[name] += link.weight
                nonzero[name] += link.weight < 0.0
    return {"cells": len(state.interneurons), "signed_weight_sum": total,
            "nonzero_contacts": nonzero}


def run(condition, seed, episodes, no_episode_reset=False, uninterrupted_probes=False):
    return _run_trial(condition, seed, episodes, CONDITIONS[condition]["options"],
                       no_episode_reset, uninterrupted_probes)[1]


def _run_trial(condition, seed, episodes, options, no_episode_reset=False,
               uninterrupted_probes=False):
    spec = CONDITIONS.get(condition, {})
    # Named conditions were recorded before the stability stack was promoted; presets set it explicitly.
    defaults = {"systems": spec.get("systems", FULL), "reward_td": True,
                "associative": spec.get("associative", False), **STABILITY_PREVIOUS}
    if spec.get("inhibitory") is not None:
        defaults["inhibitory_readout"] = spec["inhibitory"]
    brain = create_brain((dungeon.ACTIONS,), seed, **{**defaults, **options})
    header = {"type": "metadata", "condition": condition, "seed": seed,
              "config_toml": brain.config_toml()}

    red_arbiter = {"steps": 0, "active_steps": 0}
    blue_arbiter = {"steps": 0, "active_steps": 0}
    red_boundary_start = int(brain.counters().get("endogenous_boundaries", 0))
    red_omission_start = int(brain.counters().get("endogenous_omission_boundaries", 0))
    diagnostic = seed in (17, 29, 101, 108)
    red_boundaries, blue_boundaries = [], []
    red_training = train(brain, seed + 1009, episodes, "red", spec.get("idle"),
                         red_arbiter if diagnostic else None,
                         no_episode_reset=no_episode_reset,
                         boundary_diagnostics=red_boundaries if diagnostic else None)
    red_endogenous_boundaries = int(brain.counters().get("endogenous_boundaries", 0)) - red_boundary_start
    red_omission_boundaries = int(brain.counters().get("endogenous_omission_boundaries", 0)) - red_omission_start
    after_red = deepcopy(brain)
    red_probe_log, blue_before_log = ({} if uninterrupted_probes else None), ({} if uninterrupted_probes else None)
    red_before_blue = panel(after_red, seed + 2404, "red", False,
                            uninterrupted_probes=uninterrupted_probes,
                            trial_log=red_probe_log)
    blue_before = panel(after_red, seed + 2404, "blue", False,
                        uninterrupted_probes=uninterrupted_probes,
                        trial_log=blue_before_log)
    red_cue = cue_for(dungeon.Scene(), seed + 8101)
    blue_cue = cue_for(dungeon.Scene("garden", "blue"), seed + 8102)
    contacts_before = {"red_start": direct_weights(after_red, red_cue),
                       "blue_start": direct_weights(after_red, blue_cue)}
    replay_after_red = replay_stats(brain)

    blue_boundary_start = int(brain.counters().get("endogenous_boundaries", 0))
    blue_omission_start = int(brain.counters().get("endogenous_omission_boundaries", 0))
    blue_training = train(brain, seed + 1009 + episodes, episodes, "blue", spec.get("idle"),
                          blue_arbiter if diagnostic else None,
                          no_episode_reset=no_episode_reset,
                          boundary_diagnostics=blue_boundaries if diagnostic else None)
    blue_endogenous_boundaries = int(brain.counters().get("endogenous_boundaries", 0)) - blue_boundary_start
    blue_omission_boundaries = int(brain.counters().get("endogenous_omission_boundaries", 0)) - blue_omission_start
    red_after_blue_log, blue_after_blue_log = ({} if uninterrupted_probes else None), ({} if uninterrupted_probes else None)
    red_after_blue = panel(brain, seed + 2404, "red", False,
                           uninterrupted_probes=uninterrupted_probes,
                           trial_log=red_after_blue_log)
    blue_after_blue = panel(brain, seed + 2404, "blue", False,
                            uninterrupted_probes=uninterrupted_probes,
                            trial_log=blue_after_blue_log)
    contacts_after = {"red_start": direct_weights(brain, red_cue),
                      "blue_start": direct_weights(brain, blue_cue)}
    result = {"condition": condition, "seed": seed, "episodes_per_phase": episodes,
              "no_episode_reset": no_episode_reset,
              "uninterrupted_probes": uninterrupted_probes,
              "endogenous_boundaries_training": {"red": red_endogenous_boundaries,
                                                  "blue": blue_endogenous_boundaries,
                                                  "total": red_endogenous_boundaries + blue_endogenous_boundaries},
              "endogenous_omission_boundaries_training": {"red": red_omission_boundaries,
                                                          "blue": blue_omission_boundaries,
                                                          "total": red_omission_boundaries + blue_omission_boundaries},
              "red_training": red_training, "blue_training": blue_training,
              "familiar_red_after_red": red_before_blue,
              "familiar_blue_after_red": blue_before,
              "familiar_red_after_blue": red_after_blue,
              "familiar_blue_after_blue": blue_after_blue,
              "replay_after_red": replay_after_red,
              "replay_after_blue": replay_stats(brain),
              "inhibition_after_blue": inhibition_summary(brain),
              "interneuron_count": len(brain.research.state.interneurons),
              "red_cue_contacts_before_blue": contacts_before["red_start"],
              "red_cue_contacts_after_blue": contacts_after["red_start"],
              "blue_cue_contacts_before_blue": contacts_before["blue_start"],
              "blue_cue_contacts_after_blue": contacts_after["blue_start"]}
    if uninterrupted_probes:
        result["uninterrupted_probe_panels"] = {
            "red_after_red": red_probe_log,
            "blue_after_red": blue_before_log,
            "red_after_blue": red_after_blue_log,
            "blue_after_blue": blue_after_blue_log,
        }
    if diagnostic:
        result["episode_boundary_diagnostics"] = {
            "red": red_boundaries, "blue": blue_boundaries,
        }
        steps = red_arbiter["steps"] + blue_arbiter["steps"]
        result["training_arbiter"] = {"red": red_arbiter, "blue": blue_arbiter,
                                      "arbiter_duty_cycle": (red_arbiter["active_steps"] + blue_arbiter["active_steps"]) / max(1, steps),
                                      "conflict_duty_cycle": (red_arbiter["conflict_steps"] + blue_arbiter["conflict_steps"]) / max(1, steps)}
        starts = {"courtyard": dungeon.Scene(),
                  "hallway-blue": dungeon.Scene("hallway", "blue"),
                  "garden-blue": dungeon.Scene("garden", "blue")}
        result["red_routes_after_red"] = {
            name: route_trace(after_red, seed, start) for name, start in starts.items()
        }
        result["red_routes_after_blue"] = {
            name: route_trace(brain, seed, start) for name, start in starts.items()
        }
    return header, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser, CONDITIONS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--episodes", type=int, default=1024)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--no-episode-reset", action="store_true",
                        help="keep brain state continuous between dungeon training episodes and phases")
    parser.add_argument("--uninterrupted-probes", action="store_true",
                        help="run each frozen 30-trial panel on one clone without episode resets")
    parser.add_argument("--output", type=Path,
                        help="also write metadata and result JSONL records to this path")
    args = parser.parse_args()
    if args.jobs < 1 or args.episodes < 1:
        parser.error("jobs and episodes must be positive")
    selections = config_selections(parser, args, {name: spec["options"] for name, spec in CONDITIONS.items()},
                                   tuple(CONDITIONS), {"current": "biological_64",
                                                       "d2-nogo-brake-3.5": "dungeon_brake_3_5"})
    trials = [(condition, seed, args.episodes, options, args.no_episode_reset,
               args.uninterrupted_probes)
              for condition, options in selections for seed in args.seeds]
    records = []
    if args.jobs == 1:
        for header, result in (_run_trial(*trial) for trial in trials):
            records.append((header, result))
            print(json.dumps(header), flush=True)
            print(json.dumps(result), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for header, result in pool.map(_run_trial, *zip(*trials, strict=True)):
                records.append((header, result))
                print(json.dumps(header), flush=True)
                print(json.dumps(result), flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as output:
            for header, result in records:
                output.write(json.dumps(header, sort_keys=True) + "\n")
                output.write(json.dumps(result, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
