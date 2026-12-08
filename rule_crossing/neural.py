"""Present raw travelers and scalar feedback to the spiking brain."""

import random
from collections import Counter
from copy import deepcopy
from statistics import mean
from typing import Literal, get_args

from brain import RustSpikingBrain, create_brain
from .simulator import Crossing, GATES
from .types import Party


Demonstrator = Literal["expert", "explorer", "fallible", "dunce"]
DEMONSTRATORS = get_args(Demonstrator)
SCRIPTED_ERRORS = {"expert": 0.0, "fallible": 0.25, "dunce": 1.0}


def channels(party: Party) -> tuple[str, ...]:
    """Encode each traveler's observed traits without computing relations."""
    return tuple(
        f"{number}:{trait}={value}"
        for number, traveler in enumerate(party)
        for trait, value in traveler
    )


def play(
    world: Crossing,
    seed: int,
    *,
    episodes: int,
    pair_practice: int | None = None,
    trace: bool = False,
    ablate_growth: bool = False,
    balance_gates: bool = False,
    curriculum: tuple[Crossing, Crossing] | None = None,
    demonstrator: Demonstrator | None = None,
    brain: RustSpikingBrain | None = None,
) -> list[str]:
    if curriculum and (world.level != 6 or episodes < 4 or episodes % 4):
        raise ValueError("the curriculum requires Level 6 and a positive reward budget divisible by four")
    practice, held_out = world.parties(pair_practice=pair_practice)
    paired = len(practice[0]) == 2
    if brain is None:
        brain = create_brain((GATES,), seed + 1000)
    else:
        brain.register_action_group(GATES)
    initial_channels = {copy for copies in brain.research.state.receptor_copies.values() for copy in copies}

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
        # The environment balances exposure; the brain still sees only raw traits and outcomes.
        sun, moon = [], []
        for party in practice:
            (sun if rule.attempt(party, GATES[0]) else moon).append(party)
        return sun, moon

    def check(parties: list[Party], *, ablate=False) -> Counter[tuple[bool, ...]]:
        hits: Counter[tuple[bool, ...]] = Counter()
        probe = deepcopy(brain)
        for party in parties:
            observation = frozenset(channels(party))
            if ablate:
                # Explicit frozen lesion: newly grown sensory channels stay silent.
                sensors = probe.research.encode(observation, GATES) & initial_channels
                probe.research.present(sensors, GATES, learn=False)
                action = probe.motor_step(GATES, learn=False)
            else:
                action = probe.choose(observation, GATES, learn=False)
            hits[world.case(party)] += action is not None and world.attempt(party, action)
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
        if trial == episodes:
            continue
        if trial and trial in practice_rules:
            training_world = practice_rules[trial]
            pools = practice_pool(training_world)
        party = schedule.choice(schedule.choice(pools) if balance_gates else pools[0])
        cues = channels(party)
        if actor is not None:
            if demonstrator in SCRIPTED_ERRORS:
                action = int(not training_world.attempt(party, GATES[0]))
                error = SCRIPTED_ERRORS[demonstrator]
                if error == 1.0 or (error > 0 and actor.random() < error):
                    action = 1 - action
            else:
                action = actor.randrange(len(GATES))
            gate = GATES[action]
        else:
            gate = brain.choose(frozenset(cues), GATES, learn=True)

        accepted = gate is not None and training_world.attempt(party, gate)
        if demonstrator is not None:
            demo_rejections += not accepted
            brain.start_episode()
            observation = frozenset((*cues, f"witnessed_gate={gate}",
                                     f"outcome={'accepted' if accepted else 'rejected'}"))
            brain.sense(observation, GATES, learn=True)
        else:
            brain.feedback(1.0 if accepted else -1.0, terminal=True)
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
                 f"shared sensory channels {len(brain.research.channels())}.")
    if paired:
        sun_rows = {world.case(party) for party in held_out if world.attempt(party, GATES[0])}
        sun_hits = sum(hits[row] for row in sun_rows)
        sun_total = sum(coverage[row] for row in sun_rows)
        moon_hits, moon_total = hits.total() - sun_hits, len(held_out) - sun_total
        balanced = mean((sun_hits / sun_total, moon_hits / moon_total))
        lines.append(f"  Held-out gate recall: sun {sun_hits}/{sun_total}, moon {moon_hits}/{moon_total}; "
                     f"balanced accuracy {balanced:.1%}.")
        lines.append(f"  Reversed held-out pairs: {check([party[::-1] for party in held_out]).total()}/"
                     f"{len(held_out)}.")
    if ablate_growth:
        lines.append(f"  Held-out openings after suppressing newly grown channels: "
                     f"{check(held_out, ablate=True).total()}/{len(held_out)}.")
    return lines
