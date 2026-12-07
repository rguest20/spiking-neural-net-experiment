"""Probe relational comparison, retention, and reversal without supplied answers."""

import argparse
import random
from copy import deepcopy
from itertools import combinations, product

from brain import MotorController, SpikingBrain, SpikingLattice, SpikingNode
from brain.lattice import Position
from brain.spiking_choice import SpikingChoice
from brain.temporal_context import TemporalReservoir
from rule_crossing.neural import channels, vocabulary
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


def delayed_controller(seed: int, hidden: int) -> tuple[MotorController, dict[str, Position]]:
    if hidden < 1:
        raise ValueError("the delayed circuit requires at least one hidden neuron")
    rng = random.Random(seed)
    inputs = {value: (0, index) for index, value in enumerate(SYMBOLS)}
    hidden_cells = tuple((1, index) for index in range(hidden))
    motors = ((2, 0), (2, 1))
    nodes = {motor: SpikingNode((), threshold=0.04, fixed_infrastructure=True) for motor in motors}
    for cell in inputs.values():
        nodes[cell] = SpikingNode(hidden_cells, fixed_infrastructure=True)
        for target in hidden_cells:
            nodes[cell].forge_link(target, rng.uniform(0.25, 1.25), plastic=False)
    for cell in hidden_cells:
        nodes[cell] = SpikingNode(motors, threshold=0.75)
        for motor in motors:
            nodes[cell].forge_link(motor, 0.20)
    lattice = SpikingLattice(nodes=nodes, sparse=True)
    return MotorController(lattice, motors, rng, exploration=0.25, rate=0.12, continuous=True), inputs


def delayed_action(
    controller: MotorController, inputs: dict[str, Position], pair: Pair, delay: int, *, learning: bool,
) -> int | None:
    controller.reset()
    controller.lattice.tick({inputs[pair[0]]})
    for _ in range(delay):
        controller.lattice.tick()
    return controller.act({inputs[pair[1]]}, learning=learning)


def paired_score(
    brain: SpikingChoice | SpikingBrain, world: Crossing, parties: list[Party], game: str, *, reverse_rule: bool = False,
    comparisons: bool = False, swap: bool = False, probe_seed: int | None = None,
) -> int:
    correct = 0
    probe = deepcopy(brain) if isinstance(brain, SpikingBrain) else brain
    if isinstance(probe, SpikingBrain) and probe_seed is not None:
        probe.rng.seed(probe_seed)
    for party in parties:
        shown = party[::-1] if swap else party
        action = paired_action(probe, shown, comparisons=comparisons, learning=False)
        correct += action is not None and (action == 0) == (relation(world, party, game) != reverse_rule)
    return correct


def paired_action(brain, party, *, comparisons, learning):
    cues = channels(party, comparisons=comparisons)
    if isinstance(brain, SpikingBrain):
        action = brain.choose(frozenset(cues), GATES, learn=learning)
        return GATES.index(action) if action is not None else None
    return brain.act(cues, learning=learning)


def shared_delayed_action(brain, reservoir, pair, delay, *, learning):
    reservoir.reset_activity(brain)
    reservoir.present(brain, GATES, frozenset({f"symbol:{pair[0]}"}), gap=delay, learn=learning)
    reservoir.present(brain, GATES, frozenset({f"symbol:{pair[1]}"}), gap=0, learn=learning)
    action = brain.motor_step(GATES, learn=learning)
    return GATES.index(action) if action is not None else None


def shared_delayed_score(brain, reservoir, pairs, delay, seed, *, swap=False):
    probe = deepcopy(brain)
    probe.rng.seed(seed)
    hits = 0
    for pair in pairs:
        shown = pair[::-1] if swap else pair
        action = shared_delayed_action(probe, reservoir, shown, delay, learning=False)
        hits += action is not None and (action == 0) == (pair[0] == pair[1])
    return hits


def shared_first_sensitivity(brain, reservoir, delay, seed):
    probe = deepcopy(brain)
    changes = 0
    for second in SYMBOLS:
        actions = set()
        for first in SYMBOLS:
            probe.rng.seed(seed)
            actions.add(shared_delayed_action(probe, reservoir, (first, second), delay, learning=False))
        changes += len(actions) > 1
    return changes


def delayed_score(
    controller: MotorController, inputs: dict[str, Position], pairs: list[Pair], delay: int, seed: int,
    *, swap: bool = False,
) -> int:
    saved_rng = controller.rng
    controller.rng = random.Random(seed)
    try:
        hits = 0
        for pair in pairs:
            shown = pair[::-1] if swap else pair
            action = delayed_action(controller, inputs, shown, delay, learning=False)
            hits += action is not None and (action == 0) == (pair[0] == pair[1])
        return hits
    finally:
        controller.rng = saved_rng


def delayed_first_sensitivity(
    controller: MotorController, inputs: dict[str, Position], delay: int, seed: int,
) -> int:
    saved_rng = controller.rng
    try:
        changes = 0
        for second in SYMBOLS:
            actions = set()
            for first in SYMBOLS:
                controller.rng = random.Random(seed)
                actions.add(delayed_action(controller, inputs, (first, second), delay, learning=False))
            changes += len(actions) > 1
        return changes
    finally:
        controller.rng = saved_rng


def run_paired(
    game: str, seed: int, episodes: int, hidden: int, *, comparisons: bool, brain: SpikingBrain | None = None,
) -> list[str]:
    world = Crossing(6, "relational-xor", seed)
    practice, held_out = paired_pools(world, game)
    if brain is None:
        learner = SpikingChoice(vocabulary(2, comparisons=comparisons), seed + 1000, hidden=hidden)
    else:
        brain.register_action_group(GATES)
        learner = brain
    schedule = random.Random(seed + 2000)
    probe_seed = seed + 5000 if brain is not None else None
    initial = paired_score(learner, world, held_out, game, comparisons=comparisons, probe_seed=probe_seed)
    random_rng = random.Random(seed + 3000)
    random_hits = sum((random_rng.randrange(2) == 0) == relation(world, party, game) for party in held_out)
    label = "Before game" if brain is not None else "Untrained"
    lines = [f"  {label} {initial}/{len(held_out)}; random {random_hits}/{len(held_out)}."]
    phases = (False, True, False) if game == "reversal" else (False,)
    for phase, reversed_rule in enumerate(phases, 1):
        before = paired_score(learner, world, held_out, game, reverse_rule=reversed_rule,
                              comparisons=comparisons, probe_seed=probe_seed)
        for _ in range(episodes):
            party = schedule.choice(practice)
            action = paired_action(learner, party, comparisons=comparisons, learning=True)
            correct = action is not None and (action == 0) == (relation(world, party, game) != reversed_rule)
            if isinstance(learner, SpikingBrain):
                learner.feedback(1.0 if correct else -1.0, terminal=True)
            else:
                learner.feedback(1.0 if correct else -1.0)
        trained = paired_score(learner, world, practice, game, reverse_rule=reversed_rule,
                               comparisons=comparisons, probe_seed=probe_seed)
        held = paired_score(learner, world, held_out, game, reverse_rule=reversed_rule,
                            comparisons=comparisons, probe_seed=probe_seed)
        swapped = paired_score(learner, world, held_out, game, reverse_rule=reversed_rule,
                               comparisons=comparisons, swap=True, probe_seed=probe_seed)
        lines.append(f"  Phase {phase} ({'reversed' if reversed_rule else 'original'}): "
                     f"before {before}/{len(held_out)}, practice {trained}/{len(practice)}, "
                     f"held-out {held}/{len(held_out)}, "
                     f"swapped {swapped}/{len(held_out)}.")
        if game == "reversal":
            original = paired_score(learner, world, held_out, game, comparisons=comparisons, probe_seed=probe_seed)
            lines.append(f"    Original rule probe: {original}/{len(held_out)}.")
    return lines


def run_delayed(seed: int, episodes: int, hidden: int, delay: int, *, brain: SpikingBrain | None = None,
                reservoir: TemporalReservoir | None = None) -> list[str]:
    practice, held_out = delayed_pools(seed)
    if brain is None:
        if reservoir is not None:
            raise ValueError("a temporal reservoir requires its shared brain")
        controller, inputs = delayed_controller(seed + 1000, hidden)
    else:
        brain.register_action_group(GATES)
        if reservoir is None:
            reservoir = TemporalReservoir.attach(brain, GATES, seed ^ 0x314159)
        elif not set(reservoir.cells).issubset(brain.lattice.nodes):
            raise ValueError("the temporal reservoir is not attached to this brain")
    schedule = random.Random(seed + 2000)
    probe_seed = seed + 3000
    def score(pairs, *, swap=False):
        if brain is not None and reservoir is not None:
            return shared_delayed_score(brain, reservoir, pairs, delay, probe_seed, swap=swap)
        return delayed_score(controller, inputs, pairs, delay, probe_seed, swap=swap)

    initial = score(held_out)
    random_rng = random.Random(seed + 4000)
    random_hits = sum((random_rng.randrange(2) == 0) == (pair[0] == pair[1]) for pair in held_out)
    same = [pair for pair in practice if pair[0] == pair[1]]
    different = [pair for pair in practice if pair[0] != pair[1]]
    for _ in range(episodes):
        pair = schedule.choice(same if schedule.randrange(2) else different)
        if schedule.randrange(2):
            pair = pair[::-1]
        action = (shared_delayed_action(brain, reservoir, pair, delay, learning=True)
                  if brain is not None and reservoir is not None
                  else delayed_action(controller, inputs, pair, delay, learning=True))
        correct = action is not None and (action == 0) == (pair[0] == pair[1])
        if brain is not None:
            brain.feedback(1.0 if correct else -1.0, terminal=True)
        else:
            controller.feedback(1.0 if correct else -1.0)
    trained_same = score(same)
    trained_different = score(different)
    held = score(held_out)
    swapped = score(held_out, swap=True)
    sensitive = (shared_first_sensitivity(brain, reservoir, delay, probe_seed)
                 if brain is not None and reservoir is not None
                 else delayed_first_sensitivity(controller, inputs, delay, probe_seed))
    label = "Before game" if brain is not None else "Untrained"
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
    parser.add_argument("--hidden", type=int, default=32, help="hidden neurons")
    parser.add_argument("--delay", type=int, default=2, help="blank ticks between delayed-match observations")
    parser.add_argument("--comparison-cues", action="store_true", help="supply comparisons to paired-game controls")
    parser.add_argument("--learner", choices=("unified", "spiking"), default="unified",
                        help="shared brain (default) or legacy specialized controllers")
    args = parser.parse_args()
    if args.episodes < 0 or args.hidden < 1 or args.delay < 0:
        parser.error("episodes and delay must be nonnegative and hidden must be positive")
    if args.learner == "unified" and args.hidden != 32:
        parser.error("--hidden configures the legacy controller; use --learner spiking")
    brains = {seed: SpikingBrain((GATES,), seed + 1000) for seed in args.seeds} if args.learner == "unified" else {}
    reservoirs = {}
    for game, seed in product(args.game, args.seeds):
        print(f"\n{game} · seed {seed}", flush=True)
        brain = brains.get(seed)
        if game == "delayed":
            if brain is not None and seed not in reservoirs:
                reservoirs[seed] = TemporalReservoir.attach(brain, GATES, seed ^ 0x314159)
            lines = run_delayed(seed, args.episodes, args.hidden, args.delay,
                                brain=brain, reservoir=reservoirs.get(seed))
        else:
            lines = run_paired(game, seed, args.episodes, args.hidden,
                               comparisons=args.comparison_cues, brain=brain)
        print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
