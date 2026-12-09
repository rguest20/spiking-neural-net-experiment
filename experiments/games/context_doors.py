"""Remember an early sign and update one of two identical-looking locks."""

import random
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass

from brain import RustSpikingBrain, create_brain


KEYS = ("bronze", "glass", "iron")
DOOR = frozenset({"closed", "keyhole", "stone_frame"})
OPEN = frozenset({"open", "keyhole", "stone_frame"})


@dataclass(frozen=True)
class Trial:
    door: int
    delay: int
    clutter: frozenset[str]


def schedule(world: random.Random, rounds: int) -> list[Trial]:
    doors = [0, 1] * rounds
    world.shuffle(doors)
    return [Trial(door, world.randint(2, 5), frozenset({f"clutter:{world.randrange(12)}"})) for door in doors]


def shared_trial(brain: RustSpikingBrain, trial: Trial, sign: frozenset[str], key: str, *, learn: bool,
                 random_policy: random.Random | None = None,
                 reset_before_choice: bool = False) -> tuple[bool, bool]:
    brain.start_episode()
    brain.sense(sign, KEYS, learn=learn)
    brain.advance(KEYS, trial.delay, learn=learn)
    if reset_before_choice:
        brain.ablate_context()
    cue = DOOR | trial.clutter
    action = random_policy.choice(KEYS) if random_policy is not None else brain.choose(cue, KEYS, learn=learn)
    opened = action == key
    if learn:
        brain.feedback(1.0 if opened else -1.0, terminal=True)
    return opened, action is None


def frozen_shared(brain: RustSpikingBrain, trials: list[Trial], signs: tuple[frozenset[str], ...],
                  rules: tuple[str, ...], seed: int, *, random_policy: bool = False,
                  reset_before_choice: bool = False) -> Counter[str]:
    probe = deepcopy(brain)
    probe.rng.seed(seed)
    policy = random.Random(seed + 1000) if random_policy else None
    stats: Counter[str] = Counter()
    for trial in trials:
        opened, quiet = shared_trial(probe, trial, signs[trial.door], rules[trial.door],
                                     learn=False, random_policy=policy, reset_before_choice=reset_before_choice)
        stats[f"door_{trial.door}_trials"] += 1
        stats[f"door_{trial.door}_opened"] += opened
        stats["quiet"] += quiet
    return stats


def play_shared(seed: int, trace: bool, *, brain: RustSpikingBrain | None = None,
                practice_rounds: int = 48, reversal_rounds: int = 16,
                ablate_context: bool = False, sleep_every: int = 16) -> dict:
    """Present the sign and subsequent frames separately, without an external memory."""
    if min(practice_rounds, reversal_rounds) < 1:
        raise ValueError("practice and reversal rounds must be positive")
    if isinstance(sleep_every, bool) or not isinstance(sleep_every, int) or sleep_every < 0:
        raise ValueError("sleep_every must be a nonnegative integer")
    world = random.Random(seed)
    old_key, stable_key, new_key = world.sample(KEYS, len(KEYS))
    changed = world.randrange(2)
    initial = (old_key, stable_key) if changed == 0 else (stable_key, old_key)
    revised = (new_key, stable_key) if changed == 0 else (stable_key, new_key)
    marks = world.sample(range(100), 10)
    signs = tuple(frozenset(f"sign:{mark}" for mark in marks[offset:offset + 5]) for offset in (0, 5))
    practice = schedule(world, practice_rounds)
    reversal = schedule(world, reversal_rounds)
    probes = [Trial(door, delay, frozenset({f"clutter:{clutter}"}))
              for clutter in range(12) for delay in range(2, 6) for door in range(2)]
    if brain is None:
        brain = create_brain((KEYS,), seed + 1000, plasticity="aversive")
    brain.register_action_group(KEYS)
    before = frozen_shared(brain, probes, signs, initial, seed + 2000)
    random_baseline = frozen_shared(brain, probes, signs, initial, seed + 2000, random_policy=True)
    reports = []
    events = []
    for phase, (visits, rules) in enumerate(((practice, initial), (reversal, revised))):
        stats: Counter[str] = Counter()
        for index, visit in enumerate(visits):
            opened, quiet = shared_trial(brain, visit, signs[visit.door], rules[visit.door], learn=True)
            stats["opened"] += opened
            stats["quiet"] += quiet
            if trace and index < 6:
                events.append(f"Phase {phase + 1}: {visit.delay} frames -> "
                              f"{'opened' if opened else 'not opened'}{' (quiet)' if quiet else ''}")
            if sleep_every and (index + 1) % sleep_every == 0:
                brain.sleep()
        reports.append(stats)
        if phase == 0:
            trained = frozen_shared(brain, probes, signs, initial, seed + 2000)
            switched = frozen_shared(brain, probes, signs, revised, seed + 2000)
            if ablate_context:
                trained_reset = frozen_shared(brain, probes, signs, initial, seed + 2000, reset_before_choice=True)
    result = {"before": before, "random": random_baseline, "practice": reports,
            "trained": trained, "switched": switched, "adapted": frozen_shared(brain, probes, signs, revised,
                                                                                 seed + 2000),
            "retained": frozen_shared(brain, probes, signs, initial, seed + 2000),
            "changed_door": changed, "events": events}
    if ablate_context:
        result["trained_reset"] = trained_reset
        result["adapted_reset"] = frozen_shared(brain, probes, signs, revised, seed + 2000,
                                               reset_before_choice=True)
    return result


def run_shared(seed: int, trace: bool) -> list[str]:
    result = play_shared(seed, trace)
    return ["Shared neural delayed doors.",
            *result["events"], f"Training: {[dict(report) for report in result['practice']]}.",
            f"Frozen before {dict(result['before'])}; trained {dict(result['trained'])}; "
            f"switched {dict(result['switched'])}; adapted {dict(result['adapted'])}; "
            f"original after reversal {dict(result['retained'])}; random {dict(result['random'])}; "
            f"changed door {result['changed_door']}."]
