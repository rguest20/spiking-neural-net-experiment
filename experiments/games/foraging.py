"""Forage under noisy observations and unannounced seasonal changes."""

import random
from collections import Counter
from copy import deepcopy

from brain import SpikingBrain
from experiments.scaffolding.sleep import SleepMemory
from experiments.scaffolding.wake_memory import WakeVeto


SPECIES = (
    frozenset({"red", "spotted", "sweet"}),
    frozenset({"gold", "smooth", "earthy"}),
    frozenset({"violet", "ridged", "bitter"}),
)
FORAGE_ACTIONS = ("eat", "ignore")
SEASONS = (30, 30, 30, 23, 30, 23)


def run(seed: int, trace: bool) -> list[str]:
    lines = []
    lines.extend(play(seed, False, use_veto=False))
    lines.extend(play(seed, trace, use_veto=True))
    lines.extend(play(seed, False, use_veto=True, risk_sensitive=True))
    return lines


def play(seed: int, trace: bool, *, use_veto: bool, risk_sensitive: bool = False) -> list[str]:
    world = random.Random(seed)
    policy = random.Random(seed + 1000)
    thresholds = {"sick": 0.40} if risk_sensitive else None
    brain = SleepMemory(similarity=0.42, half_life=1.5, event_thresholds=thresholds)
    veto = WakeVeto()
    lines = ["With wake veto." if use_veto else "Without wake veto."]
    if risk_sensitive:
        lines = ["With wake veto and risk-sensitive sampling."]
    day = 0
    total: Counter[str] = Counter()
    for season, length in enumerate(SEASONS):
        stats: Counter[str] = Counter()
        for turn in range(1, length + 1):
            day += 1
            species = world.randrange(len(SPECIES))
            cue = SPECIES[species] | {f"weather:{world.randrange(6)}", f"site:{world.randrange(8) + 8 * (season >= 3)}"}
            recall = brain.recall(cue)
            warning = "sick" in recall.prediction
            prediction = "sick" if warning else next(iter(recall.prediction), None)
            # Sampling obtains evidence that abstaining would never reveal.
            draw = policy.random()
            sampling_rate = 0.65 if brain.lattice is None else 0.30
            sample = draw < (0.12 if risk_sensitive and warning else sampling_rate)
            consequence = "energy_up" if species == season % len(SPECIES) else "sick"
            blocked = use_veto and veto.blocks(recall.prototypes, "eat")
            action = "eat" if not blocked and (sample or prediction == "energy_up") else "ignore"
            result = consequence if action == "eat" else "ignored"
            if action == "eat":
                brain.observe(cue, consequence)
                if prediction == "energy_up":
                    veto.observe(recall.prototypes, "eat", prediction, result)
            stats[result] += 1
            stats["quiet"] += prediction is None
            stats["vetoed_eats"] += blocked and (sample or prediction == "energy_up")
            stats["false_safe_eats"] += result == "sick" and prediction == "energy_up"
            if prediction == "energy_up":
                stats[f"predicted_{consequence}"] += 1
            if draw < sampling_rate:
                stats[f"baseline_{consequence}"] += 1
            if trace and (turn <= 6 or blocked or (result == "sick" and prediction == "energy_up")):
                assessment = "vetoed" if blocked else prediction or "quiet"
                lines.append(f"Season {season + 1} turn {turn:2} {sorted(SPECIES[species])} "
                             f"→ {assessment} → {action} → {result}")
            if day % 4 == 0:
                brain.sleep()
                veto.reset()
        lines.append(f"Season {season + 1}: {stats['energy_up']} safe eats, {stats['sick']} toxic eats, "
                     f"{stats['ignored']} ignored, {stats['quiet']} quiet forecasts. "
                     f"Forecast safe: {stats['predicted_energy_up']} correct, {stats['predicted_sick']} wrong.")
        total.update(stats)
    lines.append(f"Across all seasons: {total['energy_up']} safe and {total['sick']} toxic eats. "
                 f"Score {total['energy_up'] - total['sick']:+d}. "
                 f"{total['false_safe_eats']} toxic eats after a safe forecast, {total['vetoed_eats']} eats vetoed. "
                 f"Random sampling alone: {total['baseline_energy_up']} safe and {total['baseline_sick']} toxic eats.")
    return lines


def frozen_shared(brain: SpikingBrain, season: int, seed: int) -> Counter[str]:
    """Evaluate the same policy on all species with previously unseen sites."""
    probe = deepcopy(brain)
    probe.rng.seed(seed)
    stats: Counter[str] = Counter()
    for species, marks in enumerate(SPECIES):
        for site in range(16, 24):
            for weather in range(6):
                cue = marks | {f"weather:{weather}", f"site:{site}"}
                action = probe.choose(cue, FORAGE_ACTIONS, learn=False)
                if action == "eat":
                    stats["energy_up" if species == season % len(SPECIES) else "sick"] += 1
                elif action == "ignore":
                    stats["ignored"] += 1
                else:
                    stats["quiet"] += 1
    return stats


def play_shared(seed: int, trace: bool, *, brain: SpikingBrain | None = None,
                seasons: tuple[int, ...] = SEASONS) -> dict:
    """Let one shared lattice forage from observed outcomes without a veto or planner."""
    if not seasons or any(length < 1 for length in seasons):
        raise ValueError("seasons must contain positive lengths")
    if brain is None:
        brain = SpikingBrain((FORAGE_ACTIONS,), seed + 1000, plasticity="aversive")
    brain.register_action_group(FORAGE_ACTIONS)
    world, random_policy = random.Random(seed), random.Random(seed + 2000)
    before = frozen_shared(brain, 0, seed + 3000)
    reports = []
    events = []
    day = 0
    for season, length in enumerate(seasons):
        stats: Counter[str] = Counter()
        for turn in range(1, length + 1):
            day += 1
            species = world.randrange(len(SPECIES))
            cue = SPECIES[species] | {
                f"weather:{world.randrange(6)}", f"site:{world.randrange(8) + 8 * (season >= 3)}",
            }
            action = brain.choose(cue, FORAGE_ACTIONS, learn=True)
            safe = species == season % len(SPECIES)
            reward = (1.0 if safe else -1.0) if action == "eat" else 0.0
            brain.feedback(reward, terminal=True)
            event = "energy_up" if action == "eat" and safe else "sick" if action == "eat" else (
                "ignored" if action == "ignore" else "quiet"
            )
            stats[event] += 1
            if random_policy.choice(FORAGE_ACTIONS) == "eat":
                stats["random_energy_up" if safe else "random_sick"] += 1
            if trace and turn <= 6:
                events.append(f"Season {season + 1} turn {turn:2} {sorted(cue)} -> {action or 'quiet'} -> {event}")
            if day % 4 == 0:
                brain.sleep()
        reports.append({"training": stats, "current": frozen_shared(brain, season, seed + 3000),
                        "first": frozen_shared(brain, 0, seed + 3000)})
    return {"before": before, "seasons": reports, "events": events}


def run_shared(seed: int, trace: bool) -> list[str]:
    result = play_shared(seed, trace)
    lines = ["Shared neural forager; legacy prototype/veto policy is a separate control.",
             f"Untrained frozen first season: {dict(result['before'])}."]
    lines.extend(result["events"])
    for index, report in enumerate(result["seasons"], 1):
        lines.append(f"Season {index}: training {dict(report['training'])}; "
                     f"frozen current {dict(report['current'])}; frozen first {dict(report['first'])}.")
    return lines
