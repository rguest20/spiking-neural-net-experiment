"""Forage under noisy observations and unannounced seasonal changes."""

import random
from collections import Counter
from collections.abc import Callable
from copy import deepcopy

from brain import RustSpikingBrain, create_brain

from .diagnostics import decision_trace


SPECIES = (
    frozenset({"red", "spotted", "sweet"}),
    frozenset({"gold", "smooth", "earthy"}),
    frozenset({"violet", "ridged", "bitter"}),
)
FORAGE_ACTIONS = ("eat", "ignore")
SEASONS = (30, 30, 30, 23, 30, 23)


def frozen_shared(brain: RustSpikingBrain, season: int, seed: int, *, random_policy: bool = False,
                  diagnostics: Callable[[dict], None] | None = None) -> Counter[str]:
    """Evaluate the same policy on all species with previously unseen sites."""
    probe = deepcopy(brain)
    probe.rng.seed(seed)
    policy = random.Random(seed + 1000)
    stats: Counter[str] = Counter()
    for species, marks in enumerate(SPECIES):
        for site in range(16, 24):
            for weather in range(6):
                cue = marks | {f"weather:{weather}", f"site:{site}"}
                action = (policy.choice(FORAGE_ACTIONS) if random_policy
                          else probe.choose(cue, FORAGE_ACTIONS, learn=False))
                if action == "eat":
                    event = "energy_up" if species == season % len(SPECIES) else "sick"
                elif action == "ignore":
                    event = "ignored"
                else:
                    event = "quiet"
                stats[event] += 1
                if diagnostics is not None:
                    diagnostics({**decision_trace(probe, FORAGE_ACTIONS, cue, action, random_policy=random_policy),
                                 "available_outcome": "energy_up" if species == season % len(SPECIES) else "sick",
                                 "event": event})
    return stats


def play_shared(seed: int, trace: bool, *, brain: RustSpikingBrain | None = None,
                seasons: tuple[int, ...] = SEASONS, sleep_every: int = 4) -> dict:
    """Let one shared lattice forage from observed outcomes without a veto or planner."""
    if not seasons or any(length < 1 for length in seasons):
        raise ValueError("seasons must contain positive lengths")
    if isinstance(sleep_every, bool) or not isinstance(sleep_every, int) or sleep_every < 0:
        raise ValueError("sleep_every must be a nonnegative integer")
    if brain is None:
        brain = create_brain((FORAGE_ACTIONS,), seed + 1000, plasticity="aversive")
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
            if sleep_every and day % sleep_every == 0:
                brain.sleep()
        reports.append({"training": stats, "current": frozen_shared(brain, season, seed + 3000),
                        "first": frozen_shared(brain, 0, seed + 3000)})
    return {"before": before, "seasons": reports, "events": events}


def run_shared(seed: int, trace: bool) -> list[str]:
    result = play_shared(seed, trace)
    lines = ["Shared neural forager.",
             f"Untrained frozen first season: {dict(result['before'])}."]
    lines.extend(result["events"])
    for index, report in enumerate(result["seasons"], 1):
        lines.append(f"Season {index}: training {dict(report['training'])}; "
                     f"frozen current {dict(report['current'])}; frozen first {dict(report['first'])}.")
    return lines
