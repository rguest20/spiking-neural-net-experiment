"""Experience-driven alternatives to the prototype-based sleep studies."""

import random
from collections import Counter
from copy import deepcopy
from time import perf_counter
import tracemalloc

from experiments.context_fixed_budget import weights
from experiments.fixed_lifetime import CHANNELS, MAX_NODES
from experiments.fixed_sensory_budget import FixedSensoryBrain
from experiments.games import foraging
from experiments.sleep_generalization import EVENTS, LAYOUTS, encode, example, layout


ANSWERS = ("yes", "no")
EVENT_ACTIONS = (*EVENTS, "static")
MENUS = (ANSWERS, EVENT_ACTIONS)
MANY_EVENTS = tuple(f"event:{index}" for index in range(32))
DETAILS = tuple(f"{part}@{side},{height}" for part, height in (("brow", -2), ("cheek", 0), ("chin", 2))
                for side in (-1, 1))


def samples(seed: int, episodes: int):
    rng = random.Random(seed)
    order = list(range(len(LAYOUTS))) * episodes
    rng.shuffle(order)
    return [(index, example(index, rng, probe=False), EVENTS[index] if rng.random() > 0.2 else "static")
            for index in order]


def probes(seed: int, count: int, *, displaced: bool = False):
    rng = random.Random(seed + 400)
    return [(index, example(index, rng, probe=True, occluded=not displaced, displaced=displaced))
            for index in range(len(LAYOUTS)) for _ in range(count)]


def ask(cue: frozenset[str], detail: str) -> frozenset[str]:
    return cue | {f"query:{detail}"}


def train(brain: FixedSensoryBrain, lessons, *, sleep: bool):
    """Learn by choosing predictions and receiving only scalar correctness feedback."""
    for number, (index, cue, event) in enumerate(lessons, 1):
        prediction = brain.choose(cue, EVENT_ACTIONS, learn=True)
        brain.feedback(1.0 if prediction == event else -1.0, terminal=True)
        target = encode(layout(index))
        for detail in DETAILS:
            question = cue - {detail} if number % 2 else cue
            answer = brain.choose(ask(question, detail), ANSWERS, learn=True)
            expected = "yes" if detail in target else "no"
            brain.feedback(1.0 if answer == expected else -1.0, terminal=True)
        if sleep and number in (len(lessons) // 2, len(lessons)):
            brain.sleep()


def score(brain: FixedSensoryBrain, visits, seed: int, *, events=EVENTS, random_policy: bool = False):
    """Frozen held-out event predictions and binary reconstruction queries."""
    probe = deepcopy(brain)
    probe.rng.seed(seed)
    policy = random.Random(seed + 1000)
    counts: Counter[str] = Counter()
    for index, cue in visits:
        target = encode(layout(index))
        prediction = (policy.choice(EVENT_ACTIONS) if random_policy
                      else probe.choose(cue, EVENT_ACTIONS, learn=False))
        counts["event_correct"] += prediction == events[index]
        counts["event_quiet"] += prediction is None
        reconstructed = set()
        complete = True
        for detail in DETAILS:
            answer = (policy.choice(ANSWERS) if random_policy
                      else probe.choose(ask(cue, detail), ANSWERS, learn=False))
            expected = "yes" if detail in target else "no"
            counts["detail_correct"] += answer == expected
            counts["detail_quiet"] += answer is None
            if detail in target and detail not in cue:
                counts["hidden_queries"] += 1
                counts["hidden_correct"] += answer == "yes"
            complete &= answer is not None
            if answer == "yes":
                reconstructed.add(detail)
        counts["exact_details"] += complete and reconstructed == target.intersection(DETAILS)
        counts["examples"] += 1
    counts["detail_queries"] = counts["examples"] * len(DETAILS)
    return counts


def run_generalization(seed: int, episodes: int, probe_count: int):
    if min(episodes, probe_count) < 1:
        raise ValueError("episodes and probes must be positive")
    lessons = samples(seed, episodes)
    visits = probes(seed, probe_count)
    displaced = probes(seed, probe_count, displaced=True)
    shuffled = [event for _, _, event in lessons]
    random.Random(seed + 2000).shuffle(shuffled)
    shuffled_lessons = [(index, cue, event) for (index, cue, _), event in zip(lessons, shuffled, strict=True)]
    initial = FixedSensoryBrain(MENUS, seed + 1000, channels=CHANNELS, plasticity="aversive")
    nodes = len(initial.research.nodes)
    initial_weights = weights(initial)
    before = score(initial, visits, seed + 3000)
    random_baseline = score(initial, visits, seed + 3000, random_policy=True)
    results = {}
    for name, condition_lessons, sleep in (("sleep", lessons, True), ("wake_only", lessons, False),
                                            ("shuffled_events", shuffled_lessons, True)):
        brain = deepcopy(initial)
        tracemalloc.start()
        started = perf_counter()
        try:
            train(brain, condition_lessons, sleep=sleep)
            after = score(brain, visits, seed + 3000)
            moved = score(brain, displaced, seed + 3000)
            learned_weights = weights(brain)
            changed = sum(initial_weights[edge] != weight for edge, weight in learned_weights.items())
            elapsed = perf_counter() - started
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        if len(brain.research.nodes) != nodes:
            raise AssertionError("the fixed-size lattice grew")
        results[name] = {"after": after, "displaced": moved, "nodes": nodes, "changed_weights": changed,
                         "seconds": round(elapsed, 2),
                         "peak_mib": round(peak / 2**20, 2)}
    return {"seed": seed, "lessons": len(lessons), "before": before, "random": random_baseline,
            "results": results}


def run_relearning(seed: int, episodes: int, probe_count: int):
    if min(episodes, probe_count) < 1:
        raise ValueError("episodes and probes must be positive")
    original = samples(seed, episodes)
    revised_events = EVENTS[1:] + EVENTS[:1]
    revised = [(index, cue, "static" if event == "static" else revised_events[index])
               for index, cue, event in original]
    visits = probes(seed, probe_count)
    initial = FixedSensoryBrain(MENUS, seed + 1000, channels=CHANNELS, plasticity="aversive")
    nodes = len(initial.research.nodes)
    initial_weights = weights(initial)
    random_baseline = score(initial, visits, seed + 3000, random_policy=True)
    results = {}
    for name, sleep in (("sleep", True), ("wake_only", False)):
        brain = deepcopy(initial)
        tracemalloc.start()
        started = perf_counter()
        try:
            before = score(brain, visits, seed + 3000)
            train(brain, original, sleep=sleep)
            learned = score(brain, visits, seed + 3000)
            train(brain, revised, sleep=sleep)
            after_original = score(brain, visits, seed + 3000)
            after_reversal = score(brain, visits, seed + 3000, events=revised_events)
            learned_weights = weights(brain)
            changed = sum(initial_weights[edge] != weight for edge, weight in learned_weights.items())
            elapsed = perf_counter() - started
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        if len(brain.research.nodes) != nodes:
            raise AssertionError("the fixed-size lattice grew")
        results[name] = {"before": before, "learned": learned, "after_original": after_original,
                         "after_reversal": after_reversal, "nodes": nodes, "changed_weights": changed,
                         "seconds": round(elapsed, 2), "peak_mib": round(peak / 2**20, 2)}
    return {"seed": seed, "lessons_per_phase": len(original), "random": random_baseline, "results": results}


def many_cue_score(brain: FixedSensoryBrain, seed: int, *, random_policy: bool = False):
    probe = deepcopy(brain)
    probe.rng.seed(seed)
    policy = random.Random(seed + 1000)
    counts: Counter[str] = Counter()
    for index, event in enumerate(MANY_EVENTS):
        cue = frozenset(("shared", *(f"{index}:{part}" for part in range(4))))
        exact = True
        for candidate in MANY_EVENTS:
            action = (policy.choice(ANSWERS) if random_policy
                      else probe.choose(ask(cue, candidate), ANSWERS, learn=False))
            expected = "yes" if candidate == event else "no"
            correct = action == expected
            counts["positive_correct" if candidate == event else "negative_correct"] += correct
            counts["quiet"] += action is None
            counts["queries"] += 1
            exact &= correct
        counts["exact_events"] += exact
        counts["cues"] += 1
    return counts


def train_many_cues(brain: FixedSensoryBrain, seed: int, *, sleep: bool):
    rng = random.Random(seed)
    for cycle in range(2):
        batch = [(index, sample) for index in range(len(MANY_EVENTS)) for sample in range(3)]
        rng.shuffle(batch)
        for index, sample in batch:
            cue = frozenset(("shared", *(f"{index}:{part}" for part in range(4)),
                             f"noise:{cycle}:{index}:{sample}"))
            wrong = rng.randrange(len(MANY_EVENTS) - 1)
            wrong += wrong >= index
            for candidate in (index, wrong):
                action = brain.choose(ask(cue, MANY_EVENTS[candidate]), ANSWERS, learn=True)
                expected = "yes" if candidate == index else "no"
                brain.feedback(1.0 if action == expected else -1.0, terminal=True)
        if sleep:
            brain.sleep()


def run_lifetime(seed: int, episodes: int, probe_count: int, forage_trials: int):
    """Train layouts, 32 cue-event associations, and foraging in one fixed lattice."""
    if min(episodes, probe_count, forage_trials) < 1:
        raise ValueError("all budgets must be positive")
    menus = (*MENUS, foraging.FORAGE_ACTIONS)
    channels = min(CHANNELS, (MAX_NODES - sum(map(len, menus))) // 2 - 1)
    initial = FixedSensoryBrain(menus, seed + 1000, channels=channels, plasticity="aversive")
    nodes = len(initial.research.nodes)
    lessons = samples(seed, episodes)
    visits = probes(seed, probe_count)
    random_baseline = {"layouts": score(initial, visits, seed + 3000, random_policy=True),
                       "many": many_cue_score(initial, seed + 4000, random_policy=True),
                       "foraging": foraging.frozen_shared(initial, 0, seed + 6000, random_policy=True)}
    results = {}
    for name, sleep in (("sleep", True), ("wake_only", False)):
        brain = deepcopy(initial)
        initial_weights = weights(brain)
        tracemalloc.start()
        started = perf_counter()
        try:
            def snapshot():
                return {"layouts": score(brain, visits, seed + 3000),
                        "many": many_cue_score(brain, seed + 4000),
                        "foraging": foraging.frozen_shared(brain, 0, seed + 6000)}

            before = snapshot()
            train(brain, lessons, sleep=sleep)
            after_layouts = snapshot()
            train_many_cues(brain, seed + 5000, sleep=sleep)
            after_many = snapshot()
            forage = foraging.play_shared(seed + 7000, False, brain=brain, seasons=(forage_trials,),
                                          sleep_every=4 if sleep else 0)
            after_foraging = snapshot()
            learned_weights = weights(brain)
            changed = sum(initial_weights[edge] != weight for edge, weight in learned_weights.items())
            elapsed = perf_counter() - started
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        if len(brain.research.nodes) != nodes or nodes > MAX_NODES:
            raise AssertionError("the fixed-size lattice changed")
        results[name] = {"before": before, "after_layouts": after_layouts, "after_many": after_many,
                         "after_foraging": after_foraging, "foraging_training": forage["seasons"][0]["training"],
                         "changed_weights": changed, "seconds": round(elapsed, 2),
                         "peak_mib": round(peak / 2**20, 2)}
    return {"seed": seed, "nodes": nodes, "channels": channels, "layout_lessons": len(lessons),
            "many_lessons": 12 * len(MANY_EVENTS), "foraging_trials": forage_trials,
            "random": random_baseline, "results": results}
