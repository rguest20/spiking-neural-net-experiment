"""Compare reward-learning stability options in existing game environments."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from random import Random
from statistics import median

from brain import create_brain
from brain.options import STABILITY_PREVIOUS, add_config_arguments, config_selections
from experiments import seasonal_foraging
from experiments.dungeon_frustration import SEEDS, STARTS, play
from experiments.games import context_doors, dungeon, signaling
from experiments.knowledge_stability import FULL


BASELINE = {"synaptic_inertia": 0.0, "temporal_context": False, "uncertainty_pause": False,
            "context_gated_plasticity": False}
INERTIA = {**BASELINE, "synaptic_inertia": 512.0, "competence_gated_inertia": False}
PAIRED_GATES = {"temporal_context": True, "uncertainty_pause": True}
EVENT_PAUSE = {**BASELINE, "uncertainty_pause": True, "event_uncertainty": True}
CONTEXT_GATED_PLASTICITY = {**BASELINE, "temporal_context": True,
                            "context_gated_plasticity": True}
BIOLOGICAL_64 = {**PAIRED_GATES, "synaptic_inertia": 64.0,
                 "competence_gated_inertia": True, "context_gated_plasticity": True,
                 "event_uncertainty": True}
CONDITIONS = {
    "baseline": BASELINE,
    "inertia": INERTIA,
    "context": {**INERTIA, "temporal_context": True},
    "pause": {**INERTIA, "uncertainty_pause": True},
    "both": {**BASELINE, "synaptic_inertia": 512.0, "competence_gated_inertia": False, **PAIRED_GATES},
    "context-only": {**BASELINE, "temporal_context": True},
    "pause-only": {**BASELINE, "uncertainty_pause": True},
    "context-and-pause-only": {**BASELINE, **PAIRED_GATES},
    "dynamic-inertia-16": {**BASELINE, "synaptic_inertia": 16.0, "competence_gated_inertia": True},
    "dynamic-inertia-64": {**BASELINE, "synaptic_inertia": 64.0, "competence_gated_inertia": True},
    "dynamic-inertia-512": {**BASELINE, "synaptic_inertia": 512.0, "competence_gated_inertia": True},
    "static-inertia-16": {**BASELINE, "synaptic_inertia": 16.0, "competence_gated_inertia": False},
    "static-inertia-64": {**BASELINE, "synaptic_inertia": 64.0, "competence_gated_inertia": False},
    "event-pause": EVENT_PAUSE,
    "fixed-pause": {**EVENT_PAUSE, "event_uncertainty": False},
    "context-plasticity": CONTEXT_GATED_PLASTICITY,
    "gates-dynamic-16": {**PAIRED_GATES, "synaptic_inertia": 16.0, "competence_gated_inertia": True},
    "gates-dynamic-64": {**PAIRED_GATES, "synaptic_inertia": 64.0, "competence_gated_inertia": True},
    "gates-dynamic-512": {**PAIRED_GATES, "synaptic_inertia": 512.0, "competence_gated_inertia": True},
    "full-biological-64": BIOLOGICAL_64,
    "failed-action-control": {**BIOLOGICAL_64},
    "failed-action-brake": {**BIOLOGICAL_64,
                             "failed_action_brake": 2.0, "failed_action_decay": 0.90},
    "failure-jitter": {**BIOLOGICAL_64, "failure_jitter_gain": 0.35},
    "d2-nogo-brake": {**BIOLOGICAL_64,
                       "failed_action_brake": 2.0, "failed_action_decay": 0.90,
                       "failure_jitter_gain": 0.35},
    "failed-action-brake-3.5": {**BIOLOGICAL_64,
                                "failed_action_brake": 3.5, "failed_action_decay": 0.90},
    "d2-nogo-brake-3.5": {**BIOLOGICAL_64,
                           "failed_action_brake": 3.5, "failed_action_decay": 0.90,
                           "failure_jitter_gain": 0.35},
}
DEFAULT_CONDITIONS = ("baseline", "inertia", "both", "context-and-pause-only")
GAMES = ("dungeon", "dungeon-starts", "doors", "signaling", "foraging", "cued-foraging")
START_NAMES = ("courtyard", "hallway-blue", "garden-blue")


def dungeon_panel(brain, seed, lock, *, adaptive, turns, unfamiliar=True):
    frozen = deepcopy(brain)
    frozen.rng.seed(seed + 1000)
    wins = {name: 0 for name in START_NAMES}
    for repeat in range(10):
        for index, start in enumerate(STARTS):
            won, _, _ = play(start, Random(seed + repeat * len(STARTS) + index),
                             lambda cue: frozen.choose(cue, dungeon.ACTIONS, learn=False),
                             unfamiliar=unfamiliar, lock=lock, adaptive=adaptive, turns=turns)
            wins[START_NAMES[index]] += won
    return wins


def train_dungeon(brain, seed, episodes, lock, *, adaptive, turns, start_indices=(0, 1, 2)):
    wins = dict.fromkeys(START_NAMES, 0)
    trials = dict.fromkeys(START_NAMES, 0)
    moves = repeats = 0
    for episode in range(episodes):
        index = start_indices[episode % len(start_indices)]
        won, count, repeated = play(STARTS[index], Random(seed + episode),
                                    lambda cue: brain.choose(cue, dungeon.ACTIONS, learn=True),
                                    unfamiliar=False, lock=lock, adaptive=adaptive, turns=turns)
        brain.feedback(1.0 if won else -1.0, terminal=True)
        wins[START_NAMES[index]] += won
        trials[START_NAMES[index]] += 1
        moves += count
        repeats += repeated
    return {"wins": wins, "trials": trials, "moves": moves, "repeats": repeats}


def dungeon_reversal(brain, seed, episodes):
    """Change the actual lock without announcing which color it accepts."""
    def panel():
        return {
            lock: {
                "familiar": dungeon_panel(brain, seed + 2404, lock, adaptive=True,
                                          turns=32, unfamiliar=False),
                "unfamiliar": dungeon_panel(brain, seed + 2404, lock, adaptive=True,
                                            turns=32, unfamiliar=True),
            }
            for lock in ("red", "blue")
        }

    before = panel()
    phases = []
    for index, (lock, budget) in enumerate((("red", episodes), ("blue", episodes), ("red", 256))):
        training = train_dungeon(brain, seed + 1009 + index * episodes, budget, lock, adaptive=True, turns=32)
        phases.append({"lock": lock, "training": training, "frozen": panel()})
    return {"before": before, "phases": phases}


def dungeon_starts(brain, seed, episodes):
    """Keep the red lock and compare focusing on wrong-key starts with continued mixing."""
    def panel(learner):
        return dungeon_panel(learner, seed + 2404, "red", adaptive=False, turns=10)

    before = panel(brain)
    initial = train_dungeon(brain, seed + 1009, episodes, "red", adaptive=False, turns=10)
    trained = panel(brain)
    continuations = {}
    for name, starts in (("mixed", (0, 1, 2)), ("blue-starts", (1, 2))):
        continued = deepcopy(brain)
        training = train_dungeon(continued, seed + 1009 + episodes, 2 * episodes // 3, "red",
                                 adaptive=False, turns=10, start_indices=starts)
        continuations[name] = {"training": training, "frozen": panel(continued)}
    return {"before": before, "initial": initial, "trained": trained, "continuations": continuations}


def reward_diagnostics(brain, inertia):
    """Summarize the symmetric update multiplier on plastic actor and critic inputs."""
    reward = brain.research.reward
    links = brain.snapshot()["links"]
    result = {"paused_comparisons": reward.paused_outcomes,
              "comparisons": reward.feedback_count + reward.td_updates}
    for name, targets in (("motor", brain.motor_positions(dungeon.ACTIONS)),
                          ("critic", (reward.positive, reward.negative))):
        contacts = [link for (_, target), link in links.items() if target in targets and link["plastic"]]
        result[name] = {"contacts": len(contacts),
                        "median_stable": median(link["stable"] for link in contacts),
                        "median_update_gain": median(1 / (1 + inertia * link["stable"]) for link in contacts),
                        "median_absolute_fast": median(abs(link["fast"]) for link in contacts)}
    return result


def dungeon_diagnostics(brain, seed, episodes, inertia):
    """Inspect the first mixed-start red-lock block without intervening in training."""
    result = []
    begin = 0
    for end in sorted({episodes, *(n for n in (96, 384, 1536) if n < episodes)}):
        training = train_dungeon(brain, seed + 1009 + begin, end - begin, "red", adaptive=False, turns=10)
        result.append({"episodes": end, "training": training,
                       "frozen": dungeon_panel(brain, seed + 2404, "red", adaptive=False, turns=10),
                       "reward": reward_diagnostics(brain, inertia)})
        begin = end

    panel_seed = seed + 2404
    frozen = deepcopy(brain)
    frozen.rng.seed(panel_seed + 1000)
    moves = []

    def choose(cue):
        action = frozen.choose(cue, dungeon.ACTIONS, learn=False)
        moves.append({"scene": sorted(f for f in cue if f.startswith(("room:", "key:", "torch:", "door:"))),
                      "action": action, "motor_drive": frozen.last_motor_drive(dungeon.ACTIONS)})
        return action

    play(STARTS[0], Random(panel_seed), choose, unfamiliar=True)
    return {"checkpoints": result, "courtyard_trace": moves}


def run(game, condition, seed, episodes):
    return _run_trial(game, condition, seed, episodes, CONDITIONS[condition])[1]


def _run_trial(game, condition, seed, episodes, options):
    # Named conditions were recorded before the stability stack was promoted; presets set it explicitly.
    options = {"systems": FULL, **STABILITY_PREVIOUS, **options}
    if game in ("dungeon", "dungeon-starts", "dungeon-diagnostics"):
        brain = create_brain((dungeon.ACTIONS,), seed, **{"reward_td": True, **options})
        if game == "dungeon":
            result = dungeon_reversal(brain, seed, episodes)
        elif game == "dungeon-starts":
            result = dungeon_starts(brain, seed, episodes)
        else:
            result = dungeon_diagnostics(brain, seed, episodes, options.get("synaptic_inertia", 0.0))
    elif game == "doors":
        brain = create_brain((context_doors.KEYS,), seed + 1000, **options)
        result = context_doors.play_shared(seed, False, brain=brain, sleep_every=0)
    elif game == "signaling":
        brain = create_brain((signaling.CHIRPS,), seed + 1000, **options)
        result = signaling.play_shared(seed, False, brain=brain, sleep_every=0)
    else:
        brain = create_brain((seasonal_foraging.MENU,), seed, **options)
        result = seasonal_foraging.run(seed, "full-integrated", seasons=15,
                                      cue_reliability=0.8 if game == "cued-foraging" else None,
                                      brain=brain)
    header = {"type": "metadata", "game": game, "condition": condition, "seed": seed,
              "config_toml": brain.config_toml()}
    counters = brain.counters()
    return header, {**result, "game": game, "condition": condition, "seed": seed,
                    "endogenous_boundaries": counters.get("endogenous_boundaries", 0),
                    "endogenous_omission_boundaries": counters.get("endogenous_omission_boundaries", 0),
                    "endogenous_peak_drop_boundaries": counters.get("endogenous_peak_drop_boundaries", 0),
                    "endogenous_consecutive_omission_boundaries": counters.get(
                        "endogenous_consecutive_omission_boundaries", 0)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", nargs="+", choices=(*GAMES, "dungeon-diagnostics"), default=GAMES)
    add_config_arguments(parser, CONDITIONS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--dungeon-episodes", type=int, default=3072, help="episodes per long dungeon phase")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.dungeon_episodes < 3 or args.jobs < 1:
        parser.error("dungeon episodes must be at least three and jobs must be positive")
    selections = config_selections(parser, args, CONDITIONS, DEFAULT_CONDITIONS,
                                   {"full-biological-64": "biological_64", "d2-nogo-brake-3.5": "dungeon_brake_3_5"})
    trials = [(game, condition, seed, args.dungeon_episodes, options)
              for game in args.games for condition, options in selections for seed in args.seeds]
    if args.jobs == 1:
        for header, result in (_run_trial(*trial) for trial in trials):
            print(json.dumps(header), flush=True)
            print(json.dumps(result), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for header, result in pool.map(_run_trial, *zip(*trials, strict=True)):
                print(json.dumps(header), flush=True)
                print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
