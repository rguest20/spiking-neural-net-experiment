"""Remember an early sign and update one of two identical-looking locks."""

import random
from dataclasses import dataclass

from experiments.scaffolding.action_memory import ActionMemory
from experiments.scaffolding.planning import Observation, PlanningBrain, Transition
from experiments.scaffolding.sleep import SleepMemory


KEYS = ("bronze", "glass", "iron")
DOOR = frozenset({"closed", "keyhole", "stone_frame"})
OPEN = frozenset({"open", "keyhole", "stone_frame"})
THRESHOLDS = (1.7, 2.0, 2.3, 2.6, 3.0)


@dataclass(frozen=True)
class Trial:
    door: int
    delay: int
    clutter: frozenset[str]


def schedule(world: random.Random, rounds: int) -> list[Trial]:
    doors = [0, 1] * rounds
    world.shuffle(doors)
    return [Trial(door, world.randint(2, 5), frozenset({f"clutter:{world.randrange(12)}"})) for door in doors]


def play(
    brain: PlanningBrain, trial: Trial, sign: frozenset[str], correct_key: str, *,
    practice: bool = False, feedback: bool = False, limit: int = 1,
) -> list[tuple[str, bool]]:
    brain.start_episode()
    brain.sense_context(sign)
    for _ in range(trial.delay):
        brain.sense_context(frozenset())

    observation = Observation(DOOR, trial.clutter)
    attempts = []
    for _ in range(limit):
        decision = brain.decide(observation, practice=practice)
        if decision is None:
            break
        opened = decision.action == correct_key
        attempts.append((decision.action, opened))
        if feedback:
            result = Transition(OPEN, "opened") if opened else Transition(DOOR, "locked")
            brain.observe(observation, decision, result, consolidate=True)
        if opened:
            break
    return attempts


def run(seed: int, trace: bool) -> list[str]:
    world = random.Random(seed)
    old_key, stable_key, new_key = world.sample(KEYS, len(KEYS))
    changed_door = world.randrange(2)
    initial = (old_key, stable_key) if changed_door == 0 else (stable_key, old_key)
    revised = (new_key, stable_key) if changed_door == 0 else (stable_key, new_key)
    marks = world.sample(range(100), 10)
    signs = tuple(frozenset(f"sign:{mark}" for mark in marks[offset:offset + 5]) for offset in (0, 5))
    practice = schedule(world, 48)
    familiar = schedule(world, 12)
    reversal = schedule(world, 16)
    retained = schedule(world, 12)
    lines = [f"World rules: {initial} → {revised}. Door labels are only used for scoring."]

    def score_first(
        brain: PlanningBrain, trials: list[Trial], rules: tuple[str, str],
    ) -> tuple[int, int]:
        hits = [0, 0]
        for trial in trials:
            attempts = play(brain, trial, signs[trial.door], rules[trial.door])
            hits[trial.door] += bool(attempts and attempts[0][1])
        return hits[changed_door], hits[1 - changed_door]

    for name, mode, retain_context, replays in (
        ("Context, wake updates, and surprise replay", "wake", True, 12),
        ("Context and wake updates", "wake", True, 0),
        ("Wake updates without context", "wake", False, 0),
        ("Context with wake updates frozen", "frozen", True, 0),
    ):
        memory = ActionMemory(KEYS, memory_factory=lambda: SleepMemory(half_life=4, thresholds=THRESHOLDS))
        brain = PlanningBrain(memory, "opened", seed + 1000, mode=mode,
                              retain_context=retain_context, surprise_replays=replays)
        for trial in practice:
            play(brain, trial, signs[trial.door], initial[trial.door], practice=True, feedback=True, limit=3)
        brain.sleep()
        before = score_first(brain, familiar, initial)

        first = [0, 0]
        opened = [0, 0]
        changed_attempts: list[bool] = []
        stable_after_repair: bool | None = None
        for trial in reversal:
            attempts = play(brain, trial, signs[trial.door], revised[trial.door], feedback=True, limit=3)
            first_hit = bool(attempts and attempts[0][1])
            first[trial.door] += first_hit
            opened[trial.door] += any(success for _, success in attempts)
            if trial.door == changed_door:
                changed_attempts.append(first_hit)
            elif opened[changed_door] and stable_after_repair is None:
                stable_after_repair = first_hit
            if trace and replays:
                kind = "changed" if trial.door == changed_door else "unchanged"
                moves = ", ".join(f"{key} ({'open' if success else 'locked'})" for key, success in attempts)
                lines.append(f"{kind} door after {trial.delay} cue-free frames → {moves}")

        brain.sleep()
        after = score_first(brain, retained, revised)
        lines.append(f"{name}. First try shown as changed / unchanged.")
        lines.append(f"  Before switch: {before[0]}/12 / {before[1]}/12.")
        lines.append(f"  Before sleep: {first[changed_door]}/16 / {first[1 - changed_door]}/16; "
                     f"opened within three tries {opened[changed_door]}/16 / {opened[1 - changed_door]}/16.")
        first_recovery = next((n for n, success in enumerate(changed_attempts, 1) if success), None)
        stable_result = {None: "untested", False: "missed", True: "correct"}[stable_after_repair]
        lines.append(f"  Changed door first-try recovery: visit {first_recovery or 'none'}. "
                     f"Next unchanged door after the new key first worked: {stable_result}.")
        lines.append(f"  After sleep: {after[0]}/12 / {after[1]}/12.")
    return lines
