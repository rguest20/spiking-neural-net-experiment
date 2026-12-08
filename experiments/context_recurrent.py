"""Probe local recurrent learning on existing shared relays under a fixed node budget."""

import argparse
from copy import deepcopy
from math import isfinite
from random import Random

from brain.options import CONTEXT_MODES
from experiments.context_fixed_budget import new_brain
from rule_crossing.simulator import GATES


def build(seed, mode, *, recurrence, rate, relay_refractory=2):
    if isinstance(relay_refractory, bool) or not isinstance(relay_refractory, int) or relay_refractory < 0:
        raise ValueError("relay refractory period must be a nonnegative integer")
    brain = new_brain(seed, mode)
    research = brain.research
    relays = sorted(position for position in research.nodes if position[0] == -1)
    # Explicit construction controls on the existing relays: refractory period and generic local contacts.
    for index, position in enumerate(relays):
        node = research.nodes[position]
        fields = {"potentiation_rate": rate, "refractory_ticks": relay_refractory}
        if recurrence:
            fields["neighbours"] = [*node.neighbours, *(
                relays[other] for other in range(max(0, index - 3), min(len(relays), index + 4))
                if other != index
            )]
        research.set_node(position, **fields)
    return brain, relays


def sense(brain, features, *, learn):
    research = brain.research
    inputs = research.encode(features, GATES, grow=False)
    for stimulus in (inputs, None):
        research.tick(stimulus, learn=learn, currents=research.motor_gate())


def trial(brain, shade, *, learn, reset_query=False):
    brain.research.reset_activity()
    brain.research.reset_context()
    sense(brain, frozenset({f"shade:{shade}"}), learn=learn)
    if reset_query:
        brain.research.reset_activity()
        brain.research.reset_context()
    sense(brain, frozenset({"pattern:0"}), learn=learn)
    action = brain.motor_step(GATES, learn=learn)
    if learn:
        brain.feedback(1.0 if action == GATES[shade] else -1.0, terminal=True)
    return action


def frozen(brain, seed, *, reset_query=False):
    probe = deepcopy(brain)
    probe.rng.seed(seed)
    shades = (0, 1) * 16
    actions = [trial(probe, shade, learn=False, reset_query=reset_query) for shade in shades]
    return {"correct": sum(action == GATES[shade] for action, shade in zip(actions, shades)),
            "quiet": sum(action is None for action in actions), "trials": len(shades)}


def run(seed, mode, trials, rate, *, relay_refractory=2):
    if trials < 1 or not isfinite(rate) or rate <= 0:
        raise ValueError("trials and potentiation rate must be positive")
    results = {}
    for recurrence in (False, True):
        brain, relays = build(seed, mode, recurrence=recurrence, rate=rate, relay_refractory=relay_refractory)
        nodes = len(brain.research.nodes)
        before = frozen(brain, seed + 400)
        rng = Random(seed + 401)
        for index in range(trials):
            trial(brain, rng.randrange(2), learn=True)
            if (index + 1) % 16 == 0:
                brain.sleep()
        assert len(brain.research.nodes) == nodes
        links = sum(target[0] == -1 for source in relays for target in brain.research.nodes[source].links)
        results["local" if recurrence else "no_recurrence"] = {
            "before": before, "after": frozen(brain, seed + 400),
            "reset": frozen(brain, seed + 400, reset_query=True), "relay_links": links, "nodes": nodes,
        }
    return {"seed": seed, "mode": mode, "trials": trials, "rate": rate,
            "relay_refractory": relay_refractory, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=(17, 29, 47))
    parser.add_argument("--modes", nargs="+", choices=CONTEXT_MODES, default=("off", "full"))
    parser.add_argument("--trials", type=int, default=512)
    parser.add_argument("--rate", type=float, default=0.25)
    parser.add_argument("--relay-refractory", type=int, default=2)
    args = parser.parse_args()
    if args.trials < 1 or not isfinite(args.rate) or args.rate <= 0 or args.relay_refractory < 0:
        parser.error("trials and rate must be positive and relay refractory period nonnegative")
    for seed in args.seeds:
        for mode in args.modes:
            print(run(seed, mode, args.trials, args.rate, relay_refractory=args.relay_refractory), flush=True)


if __name__ == "__main__":
    main()
