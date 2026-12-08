"""Explore a four-room dungeon and plan with learned action consequences."""

import random
from copy import deepcopy
from dataclasses import dataclass, replace

from brain import RustSpikingBrain, create_brain


ROOMS = {"courtyard": (0, 0), "hallway": (0, 1), "vault": (0, 2), "garden": (1, 1)}
LOCATIONS = {position: room for room, position in ROOMS.items()}
ADAPTIVE_LOCATIONS = {**LOCATIONS, (-1, 1): "alcove"}
ADAPTIVE_KEYS = {"courtyard": "red", "garden": "blue", "alcove": "amber"}
MOVES = {"north": (-1, 0), "east": (0, 1), "south": (1, 0), "west": (0, -1)}
ACTIONS = (*MOVES, "take", "unlock", "open")


@dataclass(frozen=True)
class Scene:
    room: str = "courtyard"
    key: str = "none"
    torch: bool = False
    unlocked: bool = False

def step(scene: Scene, action: str, lock: str, *, adaptive: bool = False) -> tuple[Scene, str]:
    if action in MOVES:
        row, column = (-1, 1) if scene.room == "alcove" else ROOMS[scene.room]
        dr, dc = MOVES[action]
        locations = ADAPTIVE_LOCATIONS if adaptive else LOCATIONS
        room = locations.get((row + dr, column + dc))
        if room is None:
            return scene, "wall"
        if room == "vault" and not scene.unlocked:
            return scene, "door_locked"
        return replace(scene, room=room), "move"
    if action == "take":
        if scene.room == "hallway":
            return replace(scene, torch=True), "torch_taken"
        key = ADAPTIVE_KEYS.get(scene.room)
        if key is not None:
            return replace(scene, key=key), "key_taken"
    if action == "unlock" and scene.room == "hallway":
        if scene.key == lock:
            return replace(scene, unlocked=True, key="none" if adaptive else scene.key), "door_open"
        return scene, "door_locked"
    if action == "open" and scene.room == "vault":
        return scene, "treasure" if scene.torch else "too_dark"
    return scene, "nothing"


def scenery(world: random.Random, *, unfamiliar: bool) -> frozenset[str]:
    label = "fools_gold" if unfamiliar else "shiny_pebble"
    return frozenset({f"{label}:{world.randrange(10)}", f"echo:{world.randrange(8) + 8 * unfamiliar}"})




def shared_observation(scene: Scene, world: random.Random, *, unfamiliar: bool) -> frozenset[str]:
    return scenery(world, unfamiliar=unfamiliar) | {
        f"room:{scene.room}", f"key:{scene.key}", f"torch:{scene.torch}", f"door:{scene.unlocked}",
    }


def frozen_shared(brain: RustSpikingBrain, seed: int, lock: str, *,
                  random_policy: bool = False, adaptive: bool = False) -> tuple[int, int]:
    probe = deepcopy(brain)
    probe.rng.seed(seed + 1000)
    world, policy = random.Random(seed), random.Random(seed + 2000)
    starts = (Scene(), Scene("hallway", "blue"), Scene("garden", "blue"))
    wins = 0
    for episode in range(30):
        scene = starts[episode % len(starts)]
        for _ in range(10):
            cue = shared_observation(scene, world, unfamiliar=True)
            action = policy.choice(ACTIONS) if random_policy else probe.choose(cue, ACTIONS, learn=False)
            if action is None:
                break
            scene, event = step(scene, action, lock, adaptive=adaptive)
            if event == "treasure":
                wins += 1
                break
    return wins, 30


def play_shared(seed: int, trace: bool, *, brain: RustSpikingBrain | None = None,
                episodes: int = 256, adaptive: bool = False) -> dict:
    """Learn only from observed moves and the final treasure or timeout outcome."""
    if episodes < 1:
        raise ValueError("episodes must be positive")
    if brain is None:
        brain = create_brain((ACTIONS,), seed + 1000, plasticity="aversive")
    brain.register_action_group(ACTIONS)
    world = random.Random(seed)
    before = frozen_shared(brain, seed + 3000, "red", adaptive=adaptive)
    random_baseline = frozen_shared(brain, seed + 3000, "red", random_policy=True, adaptive=adaptive)
    before_changed = frozen_shared(brain, seed + 3000, "blue", adaptive=adaptive)
    random_changed = frozen_shared(brain, seed + 3000, "blue", random_policy=True, adaptive=adaptive)
    wins = 0
    events = []
    for episode in range(episodes):
        scene = Scene()
        found = False
        for turn in range(32):
            cue = shared_observation(scene, world, unfamiliar=False)
            action = brain.choose(cue, ACTIONS, learn=True)
            if action is None:
                break
            scene, event = step(scene, action, "red", adaptive=adaptive)
            if trace and episode == 0:
                events.append(f"Turn {turn + 1}: {action} -> {scene.room} ({event})")
            if event == "treasure":
                found = True
                break
        brain.feedback(1.0 if found else -1.0, terminal=True)
        wins += found
        if (episode + 1) % 16 == 0:
            brain.sleep()
    return {"training": (wins, episodes), "before": before, "random": random_baseline,
            "before_changed_lock": before_changed, "random_changed_lock": random_changed,
            "frozen": frozen_shared(brain, seed + 3000, "red", adaptive=adaptive),
            "changed_lock": frozen_shared(brain, seed + 3000, "blue", adaptive=adaptive), "events": events}


def run_shared(seed: int, trace: bool) -> list[str]:
    return report_shared(play_shared(seed, trace))


def run_adaptive_shared(seed: int, trace: bool) -> list[str]:
    return report_shared(play_shared(seed, trace, adaptive=True))


def report_shared(result: dict) -> list[str]:
    return ["Shared neural dungeon.", *result["events"],
            f"Practice wins {result['training']}; frozen before {result['before']}, "
            f"after {result['frozen']}, random {result['random']}; changed lock before "
            f"{result['before_changed_lock']}, after {result['changed_lock']}, "
            f"random {result['random_changed_lock']}."]
