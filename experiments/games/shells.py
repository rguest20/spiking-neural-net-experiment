"""Find a fresh prize by completing the remembered pattern of its cup."""

import random
from collections import Counter

from experiments.scaffolding.sleep import SleepMemory


CALIBRATED_THRESHOLDS = (0.75, 1.05, 1.30, 1.55, 1.80, 2.05, 2.30, 2.55, 2.80)
READOUTS = (
    ("Prize cup only, default tiers", False, False),
    ("Prize cup only, calibrated tiers", False, True),
    ("All cups, default tiers", True, False),
    ("All cups, calibrated tiers", True, True),
)


def run(seed: int, trace: bool) -> list[str]:
    world = random.Random(seed)
    policy = random.Random(seed + 1000)
    lines = []
    for visible_count, shared_count in ((3, 0), (2, 0), (3, 4), (2, 4)):
        scores: dict[str, Counter[str]] = {name: Counter() for name, _, _ in READOUTS}
        random_wins = 0
        unique_count = 6 - shared_count
        for turn in range(60):
            # Every round has new markings and an independently drawn prize location.
            marks = [f"mark:{mark}" for mark in world.sample(range(60), shared_count + 3 * unique_count)]
            shared = frozenset(marks[:shared_count])
            patterns = [shared | frozenset(marks[offset:offset + unique_count])
                        for offset in range(shared_count, len(marks), unique_count)]
            prize = world.randrange(3)
            partials = [frozenset(world.sample(sorted(pattern), visible_count)) | {f"clutter:{world.randrange(10)}"}
                        for pattern in patterns]
            guess = policy.randrange(3)
            random_wins += guess == prize
            for name, all_cups, calibrated in READOUTS:
                memory = SleepMemory(thresholds=CALIBRATED_THRESHOLDS) if calibrated else SleepMemory()
                memory.observe(patterns[prize] | {"prize_here"}, "prize_seen")
                if all_cups:
                    for slot, pattern in enumerate(patterns):
                        if slot != prize:
                            memory.observe(pattern, "empty_cup")
                memory.sleep()

                candidates = [slot for slot, partial in enumerate(partials)
                              if "prize_here" in memory.recall(partial).completion]
                direct = len(candidates) == 1
                choice = candidates[0] if direct else guess
                score = scores[name]
                score["direct"] += direct
                score["wrong_direct"] += direct and choice != prize
                score["silent"] += not candidates
                score["ambiguous"] += len(candidates) > 1
                score["wins"] += choice == prize
                if trace and turn < 2:
                    lines.append(f"{visible_count} visible, {shared_count} shared, {name} "
                                 f"→ recall {candidates} → choose {choice} → prize at {prize}")
        lines.append(f"{visible_count}/6 marks visible, {shared_count} shared among cups. "
                     f"Random choice: {random_wins}/60 prizes.")
        for name, score in scores.items():
            lines.append(f"  {name}: {score['wins']}/60 prizes, {score['direct']}/60 direct "
                         f"({score['wrong_direct']} wrong), {score['ambiguous']} ambiguous, {score['silent']} quiet.")
    return lines
