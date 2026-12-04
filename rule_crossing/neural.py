"""Present raw travelers and scalar feedback to the spiking controller."""

import random
from collections import Counter

from brain.spiking_choice import SpikingChoice
from .simulator import Crossing, GATES, VARIATIONS
from .types import Party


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
) -> list[str]:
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
    lines = []

    def check(parties: list[Party]) -> Counter[tuple[bool, ...]]:
        hits: Counter[tuple[bool, ...]] = Counter()
        for party in parties:
            gate = GATES[brain.act(channels(party, comparisons=comparisons), learning=False)]
            hits[world.case(party)] += world.attempt(party, gate)
        return hits

    coverage = Counter(map(world.case, held_out))
    checkpoints = {0, 128, 512, 2048, 8192, episodes}
    for trial in range(episodes + 1):
        if trial in checkpoints:
            hits = check(held_out)
            lines.append(f"  {trial} rewards: {hits.total()}/{len(held_out)} held-out openings")
        if trial != episodes:
            party = schedule.choice(practice)
            gate = GATES[brain.act(channels(party, comparisons=comparisons), learning=True)]
            accepted = world.attempt(party, gate)
            brain.feedback(1.0 if accepted else -1.0)
            if trace and trial < 8:
                lines.append(f"    {world.describe_party(party)} → {gate} → {'accepted' if accepted else 'rejected'}")
    cases = ", ".join(f"{''.join(str(int(bit)) for bit in row)} {hits[row]}/{count}"
                      for row, count in sorted(coverage.items()))
    lines.append(f"  Final held-out rows: {cases}")
    lines.append(f"  Practice {check(practice).total()}/{len(practice)}; "
                 f"feature links {brain.initial_feature_links} → {brain.feature_links}; "
                 f"at |weight| ≥ 0.15: {initial_strong_links} → {brain.strong_feature_links}.")
    if travelers == 2:
        lines.append(f"  Reversed held-out pairs: {check([party[::-1] for party in held_out]).total()}/{len(held_out)}.")
    if ablate_growth:
        for source, targets in initial_targets.items():
            outgoing = brain.lattice.nodes[source].links
            for target in outgoing.keys() - targets:
                del outgoing[target]
        lines.append(f"  Held-out openings after removing newly formed links: {check(held_out).total()}/{len(held_out)}.")
    return lines
