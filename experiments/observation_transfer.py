"""Test transfer from observed key outcomes to interactive key selection."""

import argparse
from copy import deepcopy
from dataclasses import dataclass
from json import dumps
from random import Random

from experiments.fixed_lifetime import CHANNELS
from experiments.fixed_sensory_budget import FixedSensoryBrain
from experiments.games.inspection import DOOR, KEYS, PlaqueWorld


@dataclass(frozen=True)
class SourceWorld:
    marks: tuple[frozenset[str], ...]
    accepted: tuple[str, ...]

    def observe(self, door, dust):
        return self.marks[door] | {f"dust:{dust}"}

    def attempt(self, door, action):
        return action == self.accepted[door]


def target_cue(world, visit):
    return DOOR | world.scenery(visit) | world.view(visit)


def source_probe(brain, world, seed):
    probe = deepcopy(brain)
    probe.rng.seed(seed)
    correct = 0
    for door in (0, 1):
        for dust in range(8, 12):
            action = probe.choose(world.observe(door, dust), KEYS, learn=False)
            correct += world.attempt(door, action)
    return correct


def target_probe(brain, world, visits, seed, *, random_policy=False, omit_shared_marks=False):
    probe = deepcopy(brain)
    probe.rng.seed(seed)
    policy = Random(seed + 1000)
    result = {"agreeing": 0, "conflicting": 0, "quiet": 0}
    for visit in visits:
        cue = target_cue(world, visit)
        if omit_shared_marks:
            cue = cue.difference(world.sigil[visit.door])
        action = (policy.choice(KEYS) if random_policy
                  else probe.choose(cue, KEYS, learn=False))
        kind = "conflicting" if visit.conflicting else "agreeing"
        result[kind] += action == world.keys[visit.door]
        result["quiet"] += action is None
    return result


def run(seed, *, source_repeats=36, target_repeats=32):
    if source_repeats < 1 or target_repeats < 8:
        raise ValueError("source repetitions must be positive and target repetitions at least 8")
    world = PlaqueWorld(seed)
    training = world.visits(target_repeats, (False, True))
    held_out = world.visits(8, (False, True))
    initial = FixedSensoryBrain((KEYS,), seed + 1000, channels=CHANNELS, plasticity="aversive")
    results = {}
    for condition in ("fresh", "aligned", "mismatched"):
        brain = deepcopy(initial)
        nodes = len(brain.lattice.nodes)
        source = SourceWorld(world.sigil, tuple(reversed(world.keys)) if condition == "mismatched"
                             else tuple(world.keys))
        source_rng = Random(seed + 3000)
        if condition != "fresh":
            for index in range(source_repeats * 4):
                door = index % 2
                action = KEYS[(index // 2) % len(KEYS)]
                accepted = source.attempt(door, action)
                cue = source.observe(door, source_rng.randrange(8))
                brain.observe_move(cue, KEYS, action, "accepted" if accepted else "rejected",
                                   1.0 if accepted else -1.0, learn=True)
                if (index + 1) % 16 == 0:
                    brain.sleep()
            brain.sleep()
        brain.rng.seed(seed + 5000)
        source_before = source_probe(brain, source, seed + 6000)
        checkpoints = {0, 16, 64, len(training)}
        targets = {0: target_probe(brain, world, held_out, seed + 7000)}
        ablated = target_probe(brain, world, held_out, seed + 7000, omit_shared_marks=True)
        for index, visit in enumerate(training, 1):
            action = brain.choose(target_cue(world, visit), KEYS, learn=True)
            brain.feedback(1.0 if action == world.keys[visit.door] else -1.0, terminal=True)
            if index % 16 == 0:
                brain.sleep()
            if index in checkpoints:
                targets[index] = target_probe(brain, world, held_out, seed + 7000)
        if len(brain.lattice.nodes) != nodes:
            raise AssertionError("the transfer experiment grew the fixed lattice")
        results[condition] = {
            "source_before": source_before,
            "source_after": source_probe(brain, source, seed + 6000),
            "target": targets, "shared_marks_removed": ablated, "nodes": nodes,
        }
    return {"seed": seed, "source_lessons": source_repeats * 4,
            "target_trials": len(training), "target_probe_trials": len(held_out),
            "random": target_probe(initial, world, held_out, seed + 7000, random_policy=True),
            "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=(17, 29, 47))
    parser.add_argument("--source-repeats", type=int, default=36)
    parser.add_argument("--target-repeats", type=int, default=32)
    args = parser.parse_args()
    if args.source_repeats < 1 or args.target_repeats < 8:
        parser.error("source repetitions must be positive and target repetitions at least 8")
    for seed in args.seeds:
        print(dumps(run(seed, source_repeats=args.source_repeats, target_repeats=args.target_repeats)),
              flush=True)


if __name__ == "__main__":
    main()
