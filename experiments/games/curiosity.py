"""Compare local curiosity signals in a small choice-and-learning environment."""

import argparse
from collections import Counter
from copy import deepcopy
from random import Random

from brain import SpikingBrain
from brain.cooperative import CREDIT_MODES, CURIOSITY_MODES, EXPLORATION_MODES, PLASTICITY_MODES, CooperativeBrain


VISITS = ("visit:0", "visit:1", "visit:2")
ACTIONS = ("action:0", "action:1")
KINDS = ("familiar", "learnable", "noisy")


class World:
    def __init__(self, seed):
        setup = Random(seed)
        self.places = dict(zip(KINDS, setup.sample(VISITS, len(VISITS))))
        self.rules = (setup.randrange(2), setup.randrange(2))
        self.scenes = {kind: Random(setup.getrandbits(64)) for kind in (*KINDS, "transfer")}
        self.noise = Random(setup.getrandbits(64))

    def scene(self, kind, *, heldout=False):
        rng = self.scenes[kind]
        state = rng.randrange(2)
        clutter = rng.randrange(4, 8) if heldout else rng.randrange(4)
        return state, self.cue(kind, state, clutter)

    def cue(self, kind, state, clutter):
        place = self.places[kind] if kind in self.places else "new"
        mark = state + (2 if kind == "transfer" else 0)
        return frozenset({f"place:{place}", f"mark:{mark}", f"clutter:{clutter}"})

    def outcome(self, kind, state, action):
        if action not in ACTIONS:
            return -1.0
        if kind == "familiar":
            return 1.0
        if kind == "noisy":
            return 1.0 if self.noise.randrange(2) else -1.0
        rule = self.rules[kind == "transfer"]
        return 1.0 if action == ACTIONS[state ^ rule] else -1.0


def frozen_accuracy(brain, world, kind):
    learner = deepcopy(brain)
    successes = 0
    for state in range(2):
        for clutter in range(4, 8):
            cue = world.cue(kind, state, clutter)
            action = learner.choose(cue, ACTIONS, learn=False)
            successes += action == ACTIONS[state ^ world.rules[kind == "transfer"]]
    return successes, 8


def practice_transfer(brain, world, rounds):
    for _ in range(rounds):
        state, cue = world.scene("transfer")
        action = brain.choose(cue, ACTIONS, learn=True)
        brain.feedback(world.outcome("transfer", state, action), terminal=True)


def experiment(seed, mode, episodes, transfer_rounds, schedule, *, credit="relay", exploration="standard",
               plasticity="aversive", brain: SpikingBrain | None = None, legacy=False):
    world = World(seed)
    if brain is not None and legacy:
        raise ValueError("a supplied shared brain cannot be used with the legacy controller")
    if brain is not None:
        if (brain.curiosity, brain.credit_mode, brain.exploration_mode, brain.plasticity_mode) != (
            mode, credit, exploration, plasticity
        ):
            raise ValueError("supplied brain configuration does not match the experiment")
        brain.register_action_group(VISITS)
        brain.register_action_group(ACTIONS)
    else:
        brain_type = CooperativeBrain if legacy else SpikingBrain
        brain = brain_type((VISITS, ACTIONS), seed * 1009, plasticity=plasticity, curiosity=mode,
                           credit=credit, exploration=exploration)
    counts = Counter()
    rewards = Counter()
    bonuses = Counter()
    late_counts = Counter()
    for episode in range(episodes):
        if schedule == "balanced":
            kind = KINDS[episode % len(KINDS)]
            # Forced exposure is a control; no visit decision is credited.
        else:
            choice = brain.choose(frozenset({"lobby"}), VISITS, learn=True)
            if choice is None:
                counts["quiet"] += 1
                continue
            kind = next(kind for kind in KINDS if world.places[kind] == choice)
        state, cue = world.scene(kind)
        action = brain.choose(cue, ACTIONS, learn=True)
        reward = world.outcome(kind, state, action)
        previous = brain.curiosity_total
        brain.feedback(reward, terminal=True)
        counts[kind] += 1
        rewards[kind] += reward
        bonuses[kind] += brain.curiosity_total - previous
        if episode >= episodes // 2:
            late_counts[kind] += 1

    learned = frozen_accuracy(brain, world, "learnable")
    options = dict(plasticity=plasticity, curiosity=mode, credit=credit, exploration=exploration,
                   context_mode=brain.lattice.context_mode)
    if isinstance(brain, SpikingBrain):
        fresh = SpikingBrain((VISITS, ACTIONS), seed * 1009, relay_copies=brain.relay_copies, **options)
    else:
        fresh = CooperativeBrain((VISITS, ACTIONS), seed * 1009, **options)
    fresh_world = deepcopy(world)
    transfer, fresh_transfer = {}, {}
    previous_checkpoint = 0
    for checkpoint in sorted({min(point, transfer_rounds) for point in (0, 1, 3, 5, 10, 30, 100, transfer_rounds)}):
        practice_transfer(brain, world, checkpoint - previous_checkpoint)
        practice_transfer(fresh, fresh_world, checkpoint - previous_checkpoint)
        transfer[checkpoint] = frozen_accuracy(brain, world, "transfer")
        fresh_transfer[checkpoint] = frozen_accuracy(fresh, fresh_world, "transfer")
        previous_checkpoint = checkpoint
    return {
        "visits": counts,
        "late_visits": late_counts,
        "rewards": rewards,
        "curiosity": bonuses,
        "learned": learned,
        "transfer": transfer,
        "fresh_transfer": fresh_transfer,
        "retained": frozen_accuracy(brain, world, "learnable"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=(17, 29, 47, 59))
    parser.add_argument("--episodes", type=int, default=1800)
    parser.add_argument("--transfer-rounds", type=int, default=300)
    parser.add_argument("--schedule", choices=("free", "balanced"), default="free")
    parser.add_argument("--credit", choices=CREDIT_MODES, default="relay")
    parser.add_argument("--exploration", choices=EXPLORATION_MODES, default="standard")
    parser.add_argument("--plasticity", choices=PLASTICITY_MODES, default="aversive")
    parser.add_argument("--legacy-brain", action="store_true", help="use the original menu-isolated control")
    args = parser.parse_args()
    if args.episodes < 1 or args.transfer_rounds < 1:
        parser.error("episodes and transfer rounds must be positive")
    print(f"schedule {args.schedule}; episodes {args.episodes}; transfer rounds {args.transfer_rounds}; "
          f"credit {args.credit}; exploration {args.exploration}; plasticity {args.plasticity}; "
          f"brain {'legacy' if args.legacy_brain else 'shared'}; seeds {args.seeds}")
    for mode in CURIOSITY_MODES:
        for seed in args.seeds:
            result = experiment(seed, mode, args.episodes, args.transfer_rounds, args.schedule,
                                credit=args.credit, exploration=args.exploration, plasticity=args.plasticity,
                                legacy=args.legacy_brain)
            counts, bonuses = result["visits"], result["curiosity"]
            mean = {kind: round(bonuses[kind] / counts[kind], 4) if counts[kind] else None for kind in KINDS}
            print(f"{mode} seed {seed}: visits {dict(counts)}; late {dict(result['late_visits'])}; "
                  f"reward {dict(result['rewards'])}; local signal mean {mean}; "
                  f"learned {result['learned']}; transfer {result['transfer']}, "
                  f"fresh {result['fresh_transfer']}; "
                  f"retained {result['retained']}", flush=True)


if __name__ == "__main__":
    main()
