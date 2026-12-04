"""Forage under noisy observations and unannounced seasonal changes."""

import random
from collections import Counter

from experiments.scaffolding.sleep import SleepMemory
from experiments.scaffolding.wake_memory import WakeVeto


SPECIES = (
    frozenset({"red", "spotted", "sweet"}),
    frozenset({"gold", "smooth", "earthy"}),
    frozenset({"violet", "ridged", "bitter"}),
)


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
    for season, length in enumerate((30, 30, 30, 23, 30, 23)):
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
