"""Rank brain configurations by generalization across five benchmark families.

Every candidate runs on the same seeds through the unchanged protocols of the
individual runners: sequential knowledge stability (#18 return-AB/BA), the
Red -> Blue dungeon, delayed doors, signaling, and uncued/cued seasonal
foraging. Each benchmark keeps its runner's own brain defaults, so a preset
behaves here exactly as it does under `--config` in that runner.

Scores are mapped onto [0, 1] by fixed reference points, then summarised per
candidate by their arithmetic mean, geometric mean (floor 1e-3) and worst
metric. Normalisation is evaluation only: the brain never sees these scores.

  python -m experiments.generalization_tournament --stage screen --jobs 8 \
      --output tournament_screen.jsonl
  python -m experiments.generalization_tournament --stage confirm --jobs 8 \
      --finalists-from tournament_screen.jsonl --output tournament_confirm.jsonl
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import sys
import time

from brain import create_brain
from brain.options import STABILITY_PREVIOUS, load_config
from experiments import dungeon_systems_trace, game_retention, knowledge_stability
from experiments.games import dungeon


NO_CONTEXT = {"temporal_context": False, "uncertainty_pause": False,
              # context-gated plasticity reads the temporal context and cannot run without it
              "context_gated_plasticity": False}
# Candidates defined before #80's promotion keep the single-compartment brain they ran on.
SINGLE_BRANCH = {"dendritic_branches": 1, "dendritic_competence_threshold": 0.0,
                 "dendritic_require_volatility": False}
CANDIDATES = {
    "integrated_default": ("integrated_default", {}),
    "action_streak_omissions": ("integrated_default", {"endogenous_omissions_require_same_action": True}),
    "recall_stall_vte": ("integrated_default", {"vte_stall_uncertainty": True}),
    "single_branch_62": ("integrated_default", SINGLE_BRANCH),
    "exp50_peak_drop_015": ("integrated_default", {**SINGLE_BRANCH, "endogenous_peak_drop_threshold": 0.15}),
    "exp50_omissions_2": ("integrated_default", {**SINGLE_BRANCH, "endogenous_consecutive_omissions": 2}),
    "exp50_omissions_3": ("integrated_default", {**SINGLE_BRANCH, "endogenous_consecutive_omissions": 3}),
    "exp50_peak_drop_015_omissions_2": ("integrated_default", {**SINGLE_BRANCH,
        "endogenous_peak_drop_threshold": 0.15, "endogenous_consecutive_omissions": 2,
    }),
    "vte_depth_2": ("integrated_default", {**SINGLE_BRANCH, "vte_rollout_depth": 2}),
    # #79: same configuration as #75; on this branch regime shifts are chosen by compartment content.
    "content_dendritic_2": ("integrated_default", {
        "dendritic_branches": 2, "dendritic_competence_threshold": 0.20, "dendritic_require_volatility": True,
    }),
    "content_dendritic_3": ("integrated_default", {
        "dendritic_branches": 3, "dendritic_competence_threshold": 0.20, "dendritic_require_volatility": True,
    }),
    "dendritic_2": ("integrated_default", {**SINGLE_BRANCH, "dendritic_branches": 2}),
    "dendritic_3": ("integrated_default", {**SINGLE_BRANCH, "dendritic_branches": 3}),
    "comp_dendritic_2": ("integrated_default", {
        "dendritic_branches": 2, "dendritic_competence_threshold": 0.20, "dendritic_require_volatility": False,
    }),
    "comp_dendritic_3": ("integrated_default", {
        "dendritic_branches": 3, "dendritic_competence_threshold": 0.20, "dendritic_require_volatility": False,
    }),
    # #73: same gate with an active-contact mastery requirement and belief-synced readouts.
    "dendritic_2_fixed": ("integrated_default", {
        "dendritic_branches": 2, "dendritic_competence_threshold": 0.20, "dendritic_require_volatility": False,
    }),
    "dendritic_3_fixed": ("integrated_default", {
        "dendritic_branches": 3, "dendritic_competence_threshold": 0.20, "dendritic_require_volatility": False,
    }),
    # #75: #73's guard plus a sustained-volatility requirement for learning-time switches.
    "vol_dendritic_2": ("integrated_default", {
        "dendritic_branches": 2, "dendritic_competence_threshold": 0.20, "dendritic_require_volatility": True,
    }),
    "vol_dendritic_3": ("integrated_default", {
        "dendritic_branches": 3, "dendritic_competence_threshold": 0.20, "dendritic_require_volatility": True,
    }),
    "dendritic_2": ("integrated_default", {**SINGLE_BRANCH, "dendritic_branches": 2}),
    "dendritic_3": ("integrated_default", {**SINGLE_BRANCH, "dendritic_branches": 3}),
    "baseline": ("baseline", {}),
    "inertia_64": ("biological_64", NO_CONTEXT),
    "inertia_512": ("biological_64", {**NO_CONTEXT, "synaptic_inertia": 512.0}),
    "biological_64": ("biological_64", {}),
    "biological_512": ("biological_64", {"synaptic_inertia": 512.0}),
    "bio64_brake_only": ("dungeon_brake_3_5", {"failure_jitter_gain": 0.0}),
    "bio64_brake_jitter": ("dungeon_brake_3_5", {}),
    "bio64_vte": ("vte_lookahead", {}),
    "bio64_vte_brake": ("vte_brake", {}),
    "bio64_vte_brake_arbiter": ("vte_brake", {"vte_habit_attenuation": 0.65}),
    # Referee ablation: same lookahead and gains, raw (unarbitrated) VTE bias.
    "vte_referee_off": ("vte_referee", {"vte_habit_attenuation": 0.0}),
    # Subgoal-dopamine ablation: identical TD referee with the endogenous pulse silenced.
    "subgoal_referee_off": ("subgoal_referee", {"subgoal_dopamine_gain": 0.0}),
    # Workshop reversal screen: keep local contact homeostasis experimental.
    "vte_referee_td_local_homeostatic": ("vte_referee_td", {
        "exploration": "local-homeostatic", "tonic_motor_drive": True,
    }),
}
STAGES = {
    "screen": {"seeds": (17, 29, 47, 59, 61, 67), "stability_trials": 2048, "dungeon_episodes": 1024},
    "confirm": {"seeds": (17, 29, 47, 59, 61, 67, 71, 79, 83, 89, 97, 101),
                "stability_trials": 8192, "dungeon_episodes": 1024},
}
TASKS = ("stability-AB", "stability-BA", "dungeon", "doors", "signaling", "foraging", "cued-foraging")


def _clamp(value):
    return min(1.0, max(0.0, value))


# Reference points: chance -> 0 and the stated ceiling -> 1.
NORMALISE = {
    "seq_stability_speed": lambda x: _clamp((x - 0.50) / 0.50),
    "seq_stability_retention": lambda x: _clamp((x - 0.50) / 0.50),
    "dungeon_acquisition": lambda x: _clamp(x / 1.0),
    # Ceiling 0.5 so that any post-Blue Red recovery registers.
    "dungeon_retention": lambda x: _clamp(x / 0.50),
    "doors_adaptation": lambda x: _clamp((x - 0.333) / 0.667),
    # Floor fixed at 0.25 by the tournament specification; three chirps give chance 1/3.
    "signaling_adaptation": lambda x: _clamp((x - 0.25) / 0.75),
    "foraging_uncued": lambda x: _clamp((x + 150.0) / 210.0),
    "foraging_cued": lambda x: _clamp((x + 150.0) / 210.0),
}
METRICS = tuple(NORMALISE)


def resolve_candidate(name):
    """A grid name, or any preset name / TOML path (labelled by its stem)."""
    if name in CANDIDATES:
        preset, overrides = CANDIDATES[name]
        return name, preset, overrides
    return Path(name).stem, name, {}


# ----- benchmark tasks (each builds its own brain from the seed) -------------

def _stability(seed, options, order, trials):
    brain = knowledge_stability.make_brain(seed, None, options)
    first, second = order
    result = {"config_toml": brain.config_toml()}
    for record in knowledge_stability.return_sequence(brain, seed, "tournament", order, trials):
        if record["phase"] == "second-skill" and record["per_task_trials"][second] == 256:
            result["second_at_256"] = record["probes"][second]["accuracy"]
        if record["phase"] == "before-return":
            result["first_full_panel"] = record["probes"][first]["accuracy"]
            result["second_before_return"] = record["probes"][second]["accuracy"]
            result["first_choice_on_return"] = record["return_first_choice"][0]
            break
    prediction = brain.research.prediction
    result["cue_replay_bursts"] = 0 if prediction is None else prediction.cue_replay_bursts
    result["cue_replay_reactivated_contacts"] = (
        0 if prediction is None else prediction.cue_replay_reactivated_contacts)
    result["cue_replay_trigger_checks"] = 0 if prediction is None else prediction.cue_replay_trigger_checks
    result["cue_replay_familiar_checks"] = 0 if prediction is None else prediction.cue_replay_familiar_checks
    result["cue_replay_signal_checks"] = 0 if prediction is None else prediction.cue_replay_signal_checks
    return result


def _dungeon(seed, options, episodes):
    # Same defaults, seeds and panels as experiments.dungeon_systems_trace.
    defaults = {"systems": knowledge_stability.FULL, "reward_td": True, "associative": False,
                **STABILITY_PREVIOUS}
    brain = create_brain((dungeon.ACTIONS,), seed, **{**defaults, **options})
    config_toml = brain.config_toml()
    trace = dungeon_systems_trace
    counters_before = brain.counters()
    trace.train(brain, seed + 1009, episodes, "red", None)
    counters_after_red = brain.counters()
    red_after_red = trace.panel(brain, seed + 2404, "red", False)
    trace.train(brain, seed + 1009 + episodes, episodes, "blue", None)
    counters_after_blue = brain.counters()
    red_after_blue = trace.panel(brain, seed + 2404, "red", False)
    blue_after_blue = trace.panel(brain, seed + 2404, "blue", False)
    return {"config_toml": config_toml, "episodes_per_phase": episodes, "panel_trials": 30,
            "red_after_red": sum(red_after_red.values()), "blue_after_blue": sum(blue_after_blue.values()),
            "red_after_blue": sum(red_after_blue.values()),
            "endogenous_omission_boundaries_training": {
                "red": counters_after_red.get("endogenous_omission_boundaries", 0)
                      - counters_before.get("endogenous_omission_boundaries", 0),
                "blue": counters_after_blue.get("endogenous_omission_boundaries", 0)
                       - counters_after_red.get("endogenous_omission_boundaries", 0),
            },
            "endogenous_boundaries_training": {
                "red": counters_after_red.get("endogenous_boundaries", 0)
                       - counters_before.get("endogenous_boundaries", 0),
                "blue": counters_after_blue.get("endogenous_boundaries", 0)
                        - counters_after_red.get("endogenous_boundaries", 0),
            },
            "endogenous_peak_drop_boundaries_training": {
                "red": counters_after_red.get("endogenous_peak_drop_boundaries", 0)
                       - counters_before.get("endogenous_peak_drop_boundaries", 0),
                "blue": counters_after_blue.get("endogenous_peak_drop_boundaries", 0)
                        - counters_after_red.get("endogenous_peak_drop_boundaries", 0),
            },
            "endogenous_consecutive_omission_boundaries_training": {
                "red": counters_after_red.get("endogenous_consecutive_omission_boundaries", 0)
                       - counters_before.get("endogenous_consecutive_omission_boundaries", 0),
                "blue": counters_after_blue.get("endogenous_consecutive_omission_boundaries", 0)
                        - counters_after_red.get("endogenous_consecutive_omission_boundaries", 0),
            }}


def _game(seed, options, game):
    header, result = game_retention._run_trial(game, "tournament", seed, 0, options)
    raw = {"config_toml": header["config_toml"]}
    if game == "doors":
        changed = result["changed_door"]
        adapted = result["adapted"]
        raw.update(changed_door=changed,
                   changed_opened=adapted[f"door_{changed}_opened"], changed_trials=adapted[f"door_{changed}_trials"],
                   unchanged_opened=adapted[f"door_{1 - changed}_opened"],
                   unchanged_trials=adapted[f"door_{1 - changed}_trials"])
    elif game == "signaling":
        raw.update(adapted_food=result["adapted"]["food"], adapted_trials=result["adapted"]["trials"],
                   retained_food=result["retained"]["food"])
    else:
        raw.update(net=result["net"], random_policy_expected_net=result["random_policy_expected_net"])
    raw["endogenous_boundaries"] = result.get("endogenous_boundaries", 0)
    raw["endogenous_omission_boundaries"] = result.get("endogenous_omission_boundaries", 0)
    raw["endogenous_peak_drop_boundaries"] = result.get("endogenous_peak_drop_boundaries", 0)
    raw["endogenous_consecutive_omission_boundaries"] = result.get("endogenous_consecutive_omission_boundaries", 0)
    return raw


def run_task(candidate, options, seed, task, stage):
    started = time.perf_counter()
    if task.startswith("stability-"):
        raw = _stability(seed, options, task.split("-")[1], stage["stability_trials"])
    elif task == "dungeon":
        raw = _dungeon(seed, options, stage["dungeon_episodes"])
    else:
        raw = _game(seed, options, task)
    config_toml = raw.pop("config_toml")
    return {"type": "task", "candidate": candidate, "seed": seed, "task": task, "raw": raw,
            "config_toml": config_toml, "seconds": round(time.perf_counter() - started, 1)}


# ----- scoring ---------------------------------------------------------------

def seed_metrics(tasks):
    """Raw metric values for one seed from its task records (keyed by task name)."""
    ab, ba = tasks["stability-AB"], tasks["stability-BA"]
    dungeon_raw = tasks["dungeon"]
    doors = tasks["doors"]
    trials = dungeon_raw["panel_trials"]
    return {
        "seq_stability_speed": (ab["second_at_256"] + ba["second_at_256"]) / 2,
        "seq_stability_retention": (ab["first_full_panel"] + ba["first_full_panel"]) / 2,
        "dungeon_acquisition": (dungeon_raw["red_after_red"] + dungeon_raw["blue_after_blue"]) / (2 * trials),
        "dungeon_retention": dungeon_raw["red_after_blue"] / trials,
        "doors_adaptation": doors["changed_opened"] / doors["changed_trials"],
        "signaling_adaptation": tasks["signaling"]["adapted_food"] / tasks["signaling"]["adapted_trials"],
        "foraging_uncued": tasks["foraging"]["net"],
        "foraging_cued": tasks["cued-foraging"]["net"],
    }


def summarise(candidate, per_seed):
    seeds = sorted(per_seed)
    raw = {metric: sum(per_seed[seed][metric] for seed in seeds) / len(seeds) for metric in METRICS}
    normalised = {metric: NORMALISE[metric](raw[metric]) for metric in METRICS}
    values = list(normalised.values())
    worst = min(METRICS, key=normalised.get)
    return {"type": "summary", "candidate": candidate, "seeds": seeds, "raw": raw,
            "normalised": normalised,
            "per_seed_normalised": {seed: {m: NORMALISE[m](per_seed[seed][m]) for m in METRICS} for seed in seeds},
            "mean_norm": sum(values) / len(values),
            "geo_mean_norm": math.exp(sum(math.log(max(1e-3, v)) for v in values) / len(values)),
            "min_norm": normalised[worst], "worst_metric": worst}


def pareto_front(summaries):
    def dominates(a, b):
        pairs = [(a["normalised"][m], b["normalised"][m]) for m in METRICS]
        return all(x >= y for x, y in pairs) and any(x > y for x, y in pairs)
    return {s["candidate"] for s in summaries if not any(dominates(o, s) for o in summaries if o is not s)}


def leaderboard(summaries, front):
    ranked = sorted(summaries, key=lambda s: (-s["geo_mean_norm"], -s["mean_norm"]))
    lines = ["| Rank | Candidate | Seq speed | Seq retention | Dungeon RaR / BaB | Red after Blue | Doors changed | "
             "Signaling revised | Foraging | Cued foraging | mean_norm | geo_mean_norm | min_norm (worst) | Pareto |",
             "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | :---: |"]
    for rank, s in enumerate(ranked, 1):
        r = s["raw"]
        lines.append(
            f"| {rank} | `{s['candidate']}` | {r['seq_stability_speed']:.3f} | {r['seq_stability_retention']:.3f} | "
            f"{r['dungeon_acquisition']:.3f} | {r['dungeon_retention']:.3f} | {r['doors_adaptation']:.3f} | "
            f"{r['signaling_adaptation']:.3f} | {r['foraging_uncued']:.1f} | {r['foraging_cued']:.1f} | "
            f"{s['mean_norm']:.3f} | {s['geo_mean_norm']:.3f} | {s['min_norm']:.3f} ({s['worst_metric']}) | "
            f"{'yes' if s['candidate'] in front else ''} |")
    return "\n".join(lines)


def load_records(path):
    if not path or not Path(path).exists():
        return []
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def finalists(path, count=3):
    summaries = [r for r in load_records(path) if r.get("type") == "summary"]
    if not summaries:
        raise ValueError(f"no summary records in {path}")
    ranked = sorted(summaries, key=lambda s: (-s["geo_mean_norm"], -s["mean_norm"]))
    return [s["candidate"] for s in ranked[:count]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=tuple(STAGES), default="screen")
    parser.add_argument("--presets", nargs="+", metavar="CANDIDATE_OR_PRESET",
                        help=f"grid candidates ({', '.join(CANDIDATES)}) or preset names/TOML paths")
    parser.add_argument("--finalists-from", metavar="JSONL",
                        help="take the top three candidates by geo_mean_norm from an earlier tournament output")
    parser.add_argument("--seeds", nargs="+", type=int, help="default: the stage's seed list")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--stability-trials", type=int, help="override the stage's #18 block budget")
    parser.add_argument("--dungeon-episodes", type=int, help="override the stage's dungeon episodes per phase")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", required=True, help="JSONL file; completed tasks found there are reused")
    args = parser.parse_args()

    stage = dict(STAGES[args.stage])
    if args.stability_trials is not None:
        stage["stability_trials"] = args.stability_trials
    if args.dungeon_episodes is not None:
        stage["dungeon_episodes"] = args.dungeon_episodes
    if stage["stability_trials"] < 512 or stage["dungeon_episodes"] < 3 or args.jobs < 1:
        parser.error("stability trials must be >= 512, dungeon episodes >= 3 and jobs positive")
    seeds = tuple(args.seeds or stage["seeds"])
    try:
        names = finalists(args.finalists_from) if args.finalists_from else (args.presets or tuple(CANDIDATES))
        candidates = {}
        for name in names:
            label, preset, overrides = resolve_candidate(name)
            candidates[label] = (preset, overrides, load_config(preset, overrides))
    except (OSError, ValueError) as error:
        parser.error(str(error))

    budget = {"stability_trials": stage["stability_trials"], "dungeon_episodes": stage["dungeon_episodes"]}
    previous = load_records(args.output)
    done = {(r["candidate"], r["seed"], r["task"]): r for r in previous
            if r.get("type") == "task" and r.get("budget") == budget}
    with open(args.output, "a") as out:
        def emit(record):
            out.write(json.dumps(record, sort_keys=True) + "\n")
            out.flush()

        emit({"type": "metadata", "stage": args.stage, "budget": budget, "seeds": list(seeds),
              "tasks": list(args.tasks), "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
              "candidates": {label: {"preset": preset, "overrides": overrides}
                             for label, (preset, overrides, _) in candidates.items()}})
        jobs = [(label, options, seed, task) for label, (_, _, options) in candidates.items()
                for seed in seeds for task in args.tasks if (label, seed, task) not in done]
        print(f"{len(jobs)} tasks to run ({len(done)} reused)", file=sys.stderr, flush=True)
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures = {pool.submit(run_task, *job, stage): job for job in jobs}
            for finished, future in enumerate(as_completed(futures), 1):
                record = {**future.result(), "budget": budget}
                done[(record["candidate"], record["seed"], record["task"])] = record
                emit(record)
                print(f"[{finished}/{len(jobs)}] {record['candidate']} seed {record['seed']} {record['task']} "
                      f"{record['seconds']}s", file=sys.stderr, flush=True)

        if set(args.tasks) != set(TASKS):
            return
        summaries = []
        for label in candidates:
            per_seed = {}
            for seed in seeds:
                tasks = {task: done[(label, seed, task)]["raw"] for task in TASKS}
                per_seed[seed] = seed_metrics(tasks)
                emit({"type": "seed_metrics", "candidate": label, "seed": seed, "raw": per_seed[seed],
                      "normalised": {m: NORMALISE[m](v) for m, v in per_seed[seed].items()}})
            summaries.append(summarise(label, per_seed))
        front = pareto_front(summaries)
        for summary in summaries:
            emit({**summary, "pareto": summary["candidate"] in front, "stage": args.stage, "budget": budget,
                  "config_toml": done[(summary["candidate"], seeds[0], "dungeon")]["config_toml"]})
    print(leaderboard(summaries, front))


if __name__ == "__main__":
    main()
