"""Probe relational comparison, retention, and reversal without supplied answers."""

import argparse
import random
from copy import deepcopy
from itertools import combinations, product

from brain import RustSpikingBrain, create_brain
from rule_crossing.neural import channels
from rule_crossing.simulator import Crossing, GATES
from rule_crossing.types import Party


SYMBOLS = tuple("abcdefghijkl")
GAMES = ("matching", "two-trait", "reversal", "delayed")
Pair = tuple[str, str]


def relation(world: Crossing, party: Party, game: str) -> bool:
    row = world.case(party)
    if game in ("matching", "reversal"):
        return not row[0]
    if game == "two-trait":
        return not any(row)
    raise ValueError(f"unknown relational game {game!r}")


def paired_pools(world: Crossing, game: str) -> tuple[list[Party], list[Party]]:
    practice, held_out = world.parties()
    if game == "two-trait":
        def balance(parties: list[Party]) -> list[Party]:
            positives = [party for party in parties if relation(world, party, game)]
            negatives = [party for party in parties if not relation(world, party, game)]
            return positives + negatives[:len(positives)]

        return balance(practice), balance(held_out)
    if game not in ("matching", "reversal"):
        raise ValueError(f"unknown paired game {game!r}")
    return practice, held_out


def delayed_pools(seed: int) -> tuple[list[Pair], list[Pair]]:
    rng = random.Random(seed)
    same = [(value, value) for value in SYMBOLS]
    different = list(combinations(SYMBOLS, 2))
    rng.shuffle(same)
    rng.shuffle(different)
    return same[4:] + different[4:], same[:4] + different[:4]


def paired_score(
    brain: RustSpikingBrain, world: Crossing, parties: list[Party], game: str, *, reverse_rule: bool = False,
    swap: bool = False, probe_seed: int | None = None,
) -> int:
    correct = 0
    probe = deepcopy(brain)
    if probe_seed is not None:
        probe.rng.seed(probe_seed)
    for party in parties:
        shown = party[::-1] if swap else party
        action = paired_action(probe, shown, learning=False)
        correct += action is not None and (action == 0) == (relation(world, party, game) != reverse_rule)
    return correct


def paired_action(brain, party, *, learning):
    cues = channels(party)
    action = brain.choose(frozenset(cues), GATES, learn=learning)
    return GATES.index(action) if action is not None else None


def shared_delayed_action(brain, pair, delay, *, learning):
    brain.start_episode()
    brain.sense(frozenset({f"symbol:{pair[0]}"}), GATES, learn=learning)
    brain.advance(GATES, delay, learn=learning)
    action = brain.choose(frozenset({f"symbol:{pair[1]}"}), GATES, learn=learning)
    return GATES.index(action) if action is not None else None


def shared_delayed_score(brain, pairs, delay, seed, *, swap=False):
    probe = deepcopy(brain)
    probe.rng.seed(seed)
    hits = 0
    for pair in pairs:
        shown = pair[::-1] if swap else pair
        action = shared_delayed_action(probe, shown, delay, learning=False)
        hits += action is not None and (action == 0) == (pair[0] == pair[1])
    return hits


def shared_first_sensitivity(brain, delay, seed):
    probe = deepcopy(brain)
    changes = 0
    for second in SYMBOLS:
        actions = set()
        for first in SYMBOLS:
            probe.rng.seed(seed)
            actions.add(shared_delayed_action(probe, (first, second), delay, learning=False))
        changes += len(actions) > 1
    return changes


def run_paired(game: str, seed: int, episodes: int, *, brain: RustSpikingBrain | None = None) -> list[str]:
    world = Crossing(6, "relational-xor", seed)
    practice, held_out = paired_pools(world, game)
    learner = brain if brain is not None else create_brain((GATES,), seed + 1000, recurrent_context=True)
    learner.register_action_group(GATES)
    schedule = random.Random(seed + 2000)
    probe_seed = seed + 5000
    initial = paired_score(learner, world, held_out, game, probe_seed=probe_seed)
    random_rng = random.Random(seed + 3000)
    random_hits = sum((random_rng.randrange(2) == 0) == relation(world, party, game) for party in held_out)
    label = "Before game" if brain is not None else "Untrained"
    lines = [f"  {label} {initial}/{len(held_out)}; random {random_hits}/{len(held_out)}."]
    phases = (False, True, False) if game == "reversal" else (False,)
    for phase, reversed_rule in enumerate(phases, 1):
        before = paired_score(learner, world, held_out, game, reverse_rule=reversed_rule,
                              probe_seed=probe_seed)
        for _ in range(episodes):
            party = schedule.choice(practice)
            action = paired_action(learner, party, learning=True)
            correct = action is not None and (action == 0) == (relation(world, party, game) != reversed_rule)
            learner.feedback(1.0 if correct else -1.0, terminal=True)
        trained = paired_score(learner, world, practice, game, reverse_rule=reversed_rule,
                               probe_seed=probe_seed)
        held = paired_score(learner, world, held_out, game, reverse_rule=reversed_rule,
                            probe_seed=probe_seed)
        swapped = paired_score(learner, world, held_out, game, reverse_rule=reversed_rule,
                               swap=True, probe_seed=probe_seed)
        lines.append(f"  Phase {phase} ({'reversed' if reversed_rule else 'original'}): "
                     f"before {before}/{len(held_out)}, practice {trained}/{len(practice)}, "
                     f"held-out {held}/{len(held_out)}, "
                     f"swapped {swapped}/{len(held_out)}.")
        if game == "reversal":
            original = paired_score(learner, world, held_out, game, probe_seed=probe_seed)
            lines.append(f"    Original rule probe: {original}/{len(held_out)}.")
    return lines


def run_delayed(seed: int, episodes: int, delay: int, *, brain: RustSpikingBrain | None = None) -> list[str]:
    practice, held_out = delayed_pools(seed)
    if brain is None:
        brain = create_brain((GATES,), seed + 1000, recurrent_context=True)
    brain.register_action_group(GATES)
    schedule = random.Random(seed + 2000)
    probe_seed = seed + 3000
    def score(pairs, *, swap=False):
        return shared_delayed_score(brain, pairs, delay, probe_seed, swap=swap)

    initial = score(held_out)
    random_rng = random.Random(seed + 4000)
    random_hits = sum((random_rng.randrange(2) == 0) == (pair[0] == pair[1]) for pair in held_out)
    same = [pair for pair in practice if pair[0] == pair[1]]
    different = [pair for pair in practice if pair[0] != pair[1]]
    for _ in range(episodes):
        pair = schedule.choice(same if schedule.randrange(2) else different)
        if schedule.randrange(2):
            pair = pair[::-1]
        action = shared_delayed_action(brain, pair, delay, learning=True)
        correct = action is not None and (action == 0) == (pair[0] == pair[1])
        brain.feedback(1.0 if correct else -1.0, terminal=True)
    trained_same = score(same)
    trained_different = score(different)
    held = score(held_out)
    swapped = score(held_out, swap=True)
    sensitive = shared_first_sensitivity(brain, delay, probe_seed)
    label = "Before game"
    return [f"  {label} {initial}/{len(held_out)}; random {random_hits}/{len(held_out)}.",
            f"  Practice same {trained_same}/{len(same)}, different {trained_different}/{len(different)}; "
            f"held-out {held}/{len(held_out)}; "
            f"swapped {swapped}/{len(held_out)}.",
            f"  First-value sensitivity: {sensitive}/{len(SYMBOLS)} second values."]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", choices=GAMES, nargs="+", default=GAMES)
    parser.add_argument("--seeds", type=int, nargs="+", default=(17, 19, 23))
    parser.add_argument("--episodes", type=int, default=512, help="training trials per game or reversal phase")
    parser.add_argument("--delay", type=int, default=2, help="blank ticks between delayed-match observations")
    args = parser.parse_args()
    if args.episodes < 0 or args.delay < 0:
        parser.error("episodes and delay must be nonnegative")
    brains = {seed: create_brain((GATES,), seed + 1000, recurrent_context=True)
              for seed in args.seeds}
    for game, seed in product(args.game, args.seeds):
        print(f"\n{game} · seed {seed}", flush=True)
        brain = brains.get(seed)
        if game == "delayed":
            lines = run_delayed(seed, args.episodes, args.delay, brain=brain)
        else:
            lines = run_paired(game, seed, args.episodes, brain=brain)
        print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
