"""Compare TD frustration treatments on the mixed-start curriculum dungeon."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from random import Random

from brain import create_brain
from experiments.games import dungeon
from experiments.learner_curriculum import MENUS, SYSTEMS


STARTS = (dungeon.Scene(), dungeon.Scene("hallway", "blue"), dungeon.Scene("garden", "blue"))
SEEDS = (17, 29, 47, 59, 61, 67)
CONDITIONS = {
    "td": {},
    "suppression": {"frustration_gain": 1.0, "frustration_decay": 0.8},
    "growth": {"frustration_gain": 1.0, "frustration_mode": "growth"},
    "attention": {"frustration_gain": 1.0, "frustration_mode": "attention"},
}


def play(start, world, policy, *, unfamiliar, lock="red", adaptive=False, turns=10):
    scene = start
    moves = repeats = 0
    previous_action = None
    previous_changed = True
    for _ in range(turns):
        cue = dungeon.shared_observation(scene, world, unfamiliar=unfamiliar)
        action = policy(cue)
        if action is None:
            break
        moves += 1
        next_scene, event = dungeon.step(scene, action, lock, adaptive=adaptive)
        repeats += action == previous_action and not previous_changed and next_scene == scene
        previous_action, previous_changed = action, next_scene != scene
        scene = next_scene
        if event == "treasure":
            return True, moves, repeats
    return False, moves, repeats


def panel(brain, seed):
    """Score the standard frozen panel, retaining the count for each start."""
    probe = deepcopy(brain)
    probe.rng.seed(seed + 1000)
    world = Random(seed)
    wins = [0] * len(STARTS)
    for episode in range(30):
        start = episode % len(STARTS)
        won, _, _ = play(STARTS[start], world, lambda cue: probe.choose(cue, dungeon.ACTIONS, learn=False),
                         unfamiliar=True)
        wins[start] += won
    return wins


def run(condition, seed, episodes):
    brain = create_brain(MENUS, seed, systems=SYSTEMS["full"], reward_td=True, **CONDITIONS[condition])
    panel_seed = seed + 2404
    initial = panel(brain, panel_seed)
    blocks = []
    first_win = [None] * len(STARTS)
    for begin in range(0, episodes, 1024):
        wins = [0] * len(STARTS)
        moves = repeats = 0
        for episode in range(begin, min(begin + 1024, episodes)):
            start = episode % len(STARTS)
            won, count, repeated = play(
                STARTS[start], Random(seed + 1009 + episode),
                lambda cue: brain.choose(cue, dungeon.ACTIONS, learn=True), unfamiliar=False)
            brain.feedback(1.0 if won else -1.0, terminal=True)
            wins[start] += won
            moves += count
            repeats += repeated
            if won and first_win[start] is None:
                first_win[start] = episode + 1
        blocks.append({"wins": wins, "moves": moves, "repeats": repeats})

    # Read-only instrumentation, outside the learner's environment interface.
    state = brain.research.state
    growth = state.frustration_growth
    return {"condition": condition, "seed": seed, "episodes": episodes, "before": initial,
            "training": blocks, "first_win": first_win, "frozen": panel(brain, panel_seed),
            "conjunctions": len(state.conjunction_cells),
            "shortfall_conjunctions": len(growth["grown"]) if growth is not None else 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=tuple(CONDITIONS))
    parser.add_argument("--episodes", type=int, default=3072)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if min(args.jobs, args.episodes) < 1:
        parser.error("jobs and episodes must be positive")
    trials = [(condition, seed, args.episodes) for condition in args.conditions for seed in args.seeds]
    if args.jobs == 1:
        for trial in trials:
            print(json.dumps(run(*trial)), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for result in pool.map(run, *zip(*trials)):
                print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
