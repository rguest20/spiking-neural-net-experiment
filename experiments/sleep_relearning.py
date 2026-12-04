"""Probe sleep consolidation under reordered replay and changing evidence."""

import random
from itertools import permutations

from .scaffolding.sleep import SleepMemory


def reordered_batch() -> tuple[int, int]:
    shared = frozenset(("eye", "nose", "mouth", "chin"))
    batch = ((shared | {"left mark"}, "bell"), (shared, "bell"), (shared | {"right mark"}, "click"))
    signatures = set()
    orders = list(permutations(batch))
    for order in orders:
        memory = SleepMemory(similarity=0.75)
        for cue, later in order:
            memory.observe(cue, later)
        memory.sleep()
        signatures.add(tuple((pattern.observations, tuple(sorted(pattern.features.items())),
                              tuple(sorted(pattern.following.items()))) for pattern in memory.prototypes))
    return len(signatures), len(orders)


def changing_evidence():
    cue = frozenset(("left eye", "right eye", "nose", "mouth", "chin"))
    detail = "mark"
    memory = SleepMemory()
    for index in range(20):
        episode = cue | {detail} if index < 11 else cue
        memory.observe(episode, "bell")
    memory.sleep()
    initial = detail in memory.recall(cue).completion

    for _ in range(5):
        memory.observe(cue | {detail}, "bell")
    memory.sleep()
    recovered = detail in memory.recall(cue).completion

    changed = retired = None
    events = []
    for cycle in range(1, 11):
        for _ in range(10):
            memory.observe(cue | {detail}, "click")
        memory.sleep()
        predicted = memory.recall(cue).prediction
        events.append(", ".join(sorted(predicted)) or "quiet")
        if changed is None and predicted == {"click"}:
            changed = cycle
        if retired is None and not any("bell" in pattern.following for pattern in memory.prototypes):
            retired = cycle
    return initial, recovered, changed, retired, events


def multiple_prototypes(size: int = 32) -> int:
    rng = random.Random(12)
    cues = [frozenset(("shared", *(f"{index}:{part}" for part in range(4)))) for index in range(size)]
    memory = SleepMemory()
    for cycle in range(2):
        batch = [(index, sample) for index in range(size) for sample in range(3)]
        rng.shuffle(batch)
        for index, sample in batch:
            cue = cues[index] | {f"noise:{cycle}:{index}:{sample}"}
            memory.observe(cue, f"event:{index}")
        memory.sleep()
    return sum(memory.recall(cue).prediction == {f"event:{index}"} for index, cue in enumerate(cues))


def main():
    signatures, orders = reordered_batch()
    initial, recovered, changed, retired, events = changing_evidence()
    print(f"Initial summaries across {orders} episode orders: {signatures}.")
    print(f"Detail emitted at 11/20 observations: {initial}.")
    print(f"Detail emitted after five more supporting observations and one sleep: {recovered}.")
    print(f"Predictions after the event changes: {', '.join(events)}.")
    print(f"First new prediction: sleep {changed}. Old event evidence retired: sleep {retired}.")
    print(f"Cue predictions in a separate 32-prototype run across two sleep cycles: {multiple_prototypes()}/32.")


if __name__ == "__main__":
    main()
