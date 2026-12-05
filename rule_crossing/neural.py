"""Present raw travelers and scalar feedback to the spiking controller."""

import random
from collections import Counter
from statistics import mean
from typing import Literal, get_args

from brain.spiking_choice import SpikingChoice
from .simulator import Crossing, GATES, VARIATIONS
from .types import Party


Demonstrator = Literal[
    "expert", "explorer", "imitation-control", "fallible", "fallible-imitation", "dunce", "dunce-imitation",
]
DEMONSTRATORS = get_args(Demonstrator)
IMITATION = ("expert", "imitation-control", "fallible-imitation", "dunce-imitation")
SCRIPTED_ERRORS = {"expert": 0.0, "fallible": 0.25, "fallible-imitation": 0.25,
                   "dunce": 1.0, "dunce-imitation": 1.0}


def channels(party: Party, *, comparisons: bool) -> tuple[str, ...]:
    raw = tuple(f"{number}:{trait}={value}" for number, traveler in enumerate(party) for trait, value in traveler)
    if comparisons:
        first, second = map(dict, party)
        return raw + tuple(f"different:{trait}={first[trait] != second[trait]}" for trait in VARIATIONS)
    return raw


def vocabulary(travelers: int, *, comparisons: bool) -> tuple[str, ...]:
    raw = tuple(f"{number}:{trait}={value}" for number in range(travelers)
                for trait, variants in VARIATIONS.items() for value in variants)
    if comparisons:
        return raw + tuple(f"different:{trait}={different}" for trait in VARIATIONS for different in (False, True))
    return raw


def play(
    world: Crossing, seed: int, *, episodes: int, hidden: int, plastic_features: bool, comparisons: bool,
    pair_practice: int | None = None, depth: int = 1, trace: bool = False, ablate_growth: bool = False,
    balance_gates: bool = False, curriculum: tuple[Crossing, Crossing] | None = None,
    demonstrator: Demonstrator | None = None,
) -> list[str]:
    if curriculum and (world.level != 6 or episodes < 4 or episodes % 4):
        raise ValueError("the curriculum requires Level 6 and a positive reward budget divisible by four")
    practice, held_out = world.parties(pair_practice=pair_practice)
    travelers = len(practice[0])
    comparisons = comparisons and travelers == 2
    brain = SpikingChoice(vocabulary(travelers, comparisons=comparisons), seed + 1000,
                          hidden=hidden, depth=depth, plastic_features=plastic_features)
    initial_strong_links = brain.strong_feature_links
    initial_targets = {}
    if ablate_growth:
        initial_targets = {source: frozenset(brain.lattice.nodes[source].links) for source in brain.feature_sources}
    schedule = random.Random(seed + 2000)
    actor = random.Random(seed + 3000) if demonstrator is not None else None
    unit = "demonstrations" if demonstrator is not None else "rewards"
    lines = []
    if demonstrator is not None:
        lines.append(f"  Watch-only practice: {demonstrator}, no learner gate attempts during training.")
    demo_rejections = 0
    practice_rules = {0: world}
    if curriculum:
        quarter = episodes // 4
        practice_rules = {0: curriculum[0], quarter: curriculum[1], 2 * quarter: world}
        lines.append(f"  Curriculum: AND for {quarter} trials, OR for {quarter}, XOR for {2 * quarter}.")

    def practice_pool(rule: Crossing) -> tuple[list[Party], ...]:
        if not balance_gates:
            return (practice,)
        # The environment balances exposure. The learner still only sees traits and outcome.
        sun, moon = [], []
        for party in practice:
            (sun if rule.attempt(party, GATES[0]) else moon).append(party)
        return sun, moon

    def check(parties: list[Party]) -> Counter[tuple[bool, ...]]:
        hits: Counter[tuple[bool, ...]] = Counter()
        for party in parties:
            gate = GATES[brain.act(channels(party, comparisons=comparisons), learning=False)]
            hits[world.case(party)] += world.attempt(party, gate)
        return hits

    coverage = Counter(map(world.case, held_out))
    checkpoints = {0, 128, 512, 2048, 8192, episodes}
    if curriculum:
        checkpoints.update((quarter, 2 * quarter, 3 * quarter))
    training_world = practice_rules[0]
    pools = practice_pool(training_world)
    for trial in range(episodes + 1):
        if trial in checkpoints:
            hits = check(held_out)
            lines.append(f"  {trial} {unit}: {hits.total()}/{len(held_out)} held-out openings")
        if trial != episodes:
            if trial and trial in practice_rules:
                training_world = practice_rules[trial]
                pools = practice_pool(training_world)
            party = schedule.choice(schedule.choice(pools) if balance_gates else pools[0])
            cues = channels(party, comparisons=comparisons)
            if actor is not None and demonstrator in SCRIPTED_ERRORS:
                action = int(not training_world.attempt(party, GATES[0]))
                error = SCRIPTED_ERRORS[demonstrator]
                if error == 1.0 or (error > 0 and actor.random() < error):
                    action = 1 - action
            elif actor is not None:
                action = actor.randrange(len(GATES))
            else:
                action = brain.act(cues, learning=True)
            gate = GATES[action]
            accepted = training_world.attempt(party, gate)
            if demonstrator is not None:
                demo_rejections += not accepted
            if demonstrator in IMITATION:
                brain.watch(cues, action, imitate=True)
            else:
                if demonstrator is not None:
                    brain.watch(cues, action)
                brain.feedback(1.0 if accepted else -1.0)
            if trace and trial < 8:
                source = "Watched: " if demonstrator is not None else ""
                lines.append(f"    {source}{world.describe_party(party)} → {gate} → "
                             f"{'accepted' if accepted else 'rejected'}")
    if demonstrator is not None:
        lines.append(f"  Demonstrator rejections: {demo_rejections}/{episodes}.")
    cases = ", ".join(f"{''.join(str(int(bit)) for bit in row)} {hits[row]}/{count}"
                      for row, count in sorted(coverage.items()))
    lines.append(f"  Final held-out rows: {cases}")
    lines.append(f"  Practice {check(practice).total()}/{len(practice)}; "
                 f"feature links {brain.initial_feature_links} → {brain.feature_links}; "
                 f"at |weight| ≥ 0.15: {initial_strong_links} → {brain.strong_feature_links}.")
    if travelers == 2:
        sun_rows = {world.case(party) for party in held_out if world.attempt(party, GATES[0])}
        sun_hits = sum(hits[row] for row in sun_rows)
        sun_total = sum(coverage[row] for row in sun_rows)
        moon_hits, moon_total = hits.total() - sun_hits, len(held_out) - sun_total
        balanced = mean((sun_hits / sun_total, moon_hits / moon_total))
        lines.append(f"  Held-out gate recall: sun {sun_hits}/{sun_total}, moon {moon_hits}/{moon_total}; "
                     f"balanced accuracy {balanced:.1%}.")
        lines.append(f"  Reversed held-out pairs: {check([party[::-1] for party in held_out]).total()}/{len(held_out)}.")
    if ablate_growth:
        for source, targets in initial_targets.items():
            outgoing = brain.lattice.nodes[source].links
            for target in outgoing.keys() - targets:
                del outgoing[target]
        lines.append(f"  Held-out openings after removing newly formed links: {check(held_out).total()}/{len(held_out)}.")
    return lines
