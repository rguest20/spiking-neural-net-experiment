"""Explore a four-room dungeon and plan with learned action consequences."""

import random
from copy import deepcopy
from dataclasses import dataclass, replace
from itertools import combinations

from brain import SpikingBrain
from experiments.scaffolding.action_memory import ActionMemory
from experiments.scaffolding.cue_guidance import CueGuide
from experiments.scaffolding.planning import Mode, Observation, PlanningBrain, Transition
from experiments.scaffolding.sleep import SleepMemory


ROOMS = {"courtyard": (0, 0), "hallway": (0, 1), "vault": (0, 2), "garden": (1, 1)}
LOCATIONS = {position: room for room, position in ROOMS.items()}
ADAPTIVE_LOCATIONS = {**LOCATIONS, (-1, 1): "alcove"}
ADAPTIVE_KEYS = {"courtyard": "red", "garden": "blue", "alcove": "amber"}
MOVES = {"north": (-1, 0), "east": (0, 1), "south": (1, 0), "west": (0, -1)}
ACTIONS = (*MOVES, "take", "unlock", "open")
TRANSITION_THRESHOLDS = tuple(0.65 + 0.2 * tier for tier in range(22))


@dataclass(frozen=True)
class Scene:
    room: str = "courtyard"
    key: str = "none"
    torch: bool = False
    unlocked: bool = False

    def features(self) -> frozenset[str]:
        attributes = (f"room:{self.room}", f"key:{self.key}", f"torch:{self.torch}", f"door:{self.unlocked}")
        return frozenset({
            *attributes,
            f"hand:{self.room}/{self.key}", f"light:{self.room}/{self.torch}",
            f"entrance:{self.room}/{self.unlocked}",
            f"scene:{self.room}/{self.key}/{self.torch}/{self.unlocked}",
            *("&".join(parts) for parts in combinations(attributes, 3)),
        })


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


def observe(scene: Scene, world: random.Random, *, unfamiliar: bool) -> Observation:
    label = "fools_gold" if unfamiliar else "shiny_pebble"
    extra = frozenset({f"{label}:{world.randrange(10)}", f"echo:{world.randrange(8) + 8 * unfamiliar}"})
    return Observation(scene.features(), extra)


def shared_observation(scene: Scene, world: random.Random, *, unfamiliar: bool) -> frozenset[str]:
    scenery = observe(scene, world, unfamiliar=unfamiliar).extra
    return scenery | {f"room:{scene.room}", f"key:{scene.key}", f"torch:{scene.torch}",
                      f"door:{scene.unlocked}"}


def frozen_shared(brain: SpikingBrain, seed: int, lock: str, *,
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


def play_shared(seed: int, trace: bool, *, brain: SpikingBrain | None = None,
                episodes: int = 256, adaptive: bool = False) -> dict:
    """Learn only from observed moves and the final treasure or timeout outcome."""
    if episodes < 1:
        raise ValueError("episodes must be positive")
    if brain is None:
        brain = SpikingBrain((ACTIONS,), seed + 1000, plasticity="aversive")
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
    return ["Shared neural dungeon; the original planner is a separate control.", *result["events"],
            f"Practice wins {result['training']}; frozen before {result['before']}, "
            f"after {result['frozen']}, random {result['random']}; changed lock before "
            f"{result['before_changed_lock']}, after {result['changed_lock']}, "
            f"random {result['random_changed_lock']}."]


def practice(seed: int, *, adaptive: bool = False) -> tuple[ActionMemory, int]:
    world = random.Random(seed)
    # Close look-alike states can differ by only a few tenths in input strength.
    memory = ActionMemory(ACTIONS, memory_factory=lambda: SleepMemory(thresholds=TRANSITION_THRESHOLDS))
    brain = PlanningBrain(memory, "treasure", seed + 1000, mode="frozen")

    training_wins = 0
    sleep_interval = 96 if adaptive else 16
    for episode in range(384 if adaptive else 256):
        scene = Scene()
        for _ in range(32):
            cue = observe(scene, world, unfamiliar=False)
            # Training sees the consequences of moves made in the world, including blocked moves.
            decision = brain.decide(cue, practice=True)
            assert decision is not None
            scene, event = step(scene, decision.action, "red", adaptive=adaptive)
            brain.observe(cue, decision, Transition(scene.features(), event), consolidate=True)
            if event == "treasure":
                training_wins += 1
                break
        if (episode + 1) % sleep_interval == 0:
            brain.sleep()
    return memory, training_wins


def run(seed: int, trace: bool) -> list[str]:
    memory, training_wins = practice(seed)
    lines = [f"Random exploration found treasure in {training_wins}/256 practice episodes."]

    def probe(lock: str, mode: Mode) -> tuple[int, int, int]:
        scenery = random.Random(seed + 2000)
        brain = PlanningBrain(memory, "treasure", seed + 3000, mode=mode)
        wins = 0
        planned_wins = 0
        repeated_errors = 0
        starts = (Scene(), Scene("hallway", "blue"), Scene("garden", "blue"))
        for turn in range(30):
            scene = starts[turn % len(starts)]
            all_planned = True
            brain.start_episode()
            for _ in range(10):
                cue = observe(scene, scenery, unfamiliar=True)
                decision = brain.decide(cue)
                if decision is None:
                    break
                all_planned = all_planned and decision.source == "planned"
                scene, event = step(scene, decision.action, lock)
                brain.observe(cue, decision, Transition(scene.features(), event))
                if trace and mode != "random" and turn == 0:
                    lines.append(f"{lock} lock {mode}: {decision.source:7} "
                                 f"{decision.action:6} → {scene.room} ({event})")
                if event == "treasure":
                    wins += 1
                    planned_wins += all_planned
                    break
            repeated_errors += brain.repeat_errors
        return wins, planned_wins, repeated_errors

    brain = PlanningBrain(memory, "treasure", seed, mode="frozen")
    for key in ("red", "blue"):
        prediction = brain.predict(Observation(Scene("hallway", key).features()), "unlock")
        lines.append(f"Predicted unlock with the {key} key: {prediction.event if prediction else 'quiet'}.")
    wins, planned, _ = probe("red", "frozen")
    random_wins, _, _ = probe("red", "random")
    changed_wins, _, repeats = probe("blue", "frozen")
    veto_wins, _, veto_repeats = probe("blue", "veto")
    lines.append(f"Treasure with fresh scenery and three starting states: {wins}/30 ({planned} entirely planned), "
                 f"{random_wins}/30 with random moves. "
                 f"After the correct key changed, with learning frozen: {changed_wins}/30.")
    lines.append(f"Changed lock with wake veto: {veto_wins}/30 wins. "
                 f"Repeated forecast errors without veto: {repeats}; with veto: {veto_repeats}.")
    return lines


def run_adaptive(seed: int, trace: bool) -> list[str]:
    memory, wins = practice(seed, adaptive=True)
    lines = [f"Random exploration found treasure in {wins}/384 practice episodes."]
    for mode in ("frozen", "veto", "wake", "repair"):
        for alternate in ("blue", "amber"):
            world = random.Random(seed + 2000)
            brain = PlanningBrain(memory, "treasure", seed + 3000, mode=mode)
            for lock in ("red", alternate, "red"):
                label = f"{mode}, {alternate} sequence, {lock} lock"
                lines.extend(play_adaptive(brain, world, lock, label, trace and mode == "repair"))

    brain = PlanningBrain(memory, "treasure", seed + 3000, guide=CueGuide("door_open", "inspect"))
    world = random.Random(seed + 2000)
    marks = iter(world.sample(range(40), 12))
    signs = {key: frozenset(f"mark:{next(marks)}" for _ in range(4)) for key in ("red", "blue", "amber")}
    for key in ("red", "blue"):
        lines.extend(play_adaptive(brain, world, key, f"Learning the {key} sign", trace,
                                   marks=signs[key], learn_cue=True))
    brain.sleep()
    lines.extend(play_adaptive(brain, world, "amber", "Learning a new sign", trace,
                               marks=signs["amber"], learn_cue=True))
    brain.sleep()
    for key in ("amber", "blue", "red"):
        lines.extend(play_adaptive(brain, world, key, f"Recognizing the {key} sign", trace, marks=signs[key]))
        lines.extend(play_adaptive(brain, world, key, f"Recognizing the {key} sign with distinctive marks", trace,
                                   marks=signs[key], distinctive=True))
    return lines


def play_adaptive(
    brain: PlanningBrain, world: random.Random, lock: str, label: str, trace: bool, *,
    marks: frozenset[str] = frozenset(), learn_cue: bool = False, distinctive: bool = False,
) -> list[str]:
    brain.start_episode()
    scene = Scene(torch=True)
    inspections = 0
    unlocks = 0
    guided_unlocks = 0
    moves = 0
    event = ""
    lines = []
    for moves in range(1, 33):
        before = observe(scene, world, unfamiliar=True)
        if marks and scene.room == "hallway":
            visible = frozenset({"mark:frame", "mark:border"})
            if distinctive:
                visible |= frozenset(sorted(marks)[:2])
            before = replace(before, sign=visible | marks if inspections else visible, can_inspect=not inspections)
        decision = brain.decide(before)
        if decision is None:
            break
        if decision.action == "inspect":
            inspections += 1
            event = "sign_revealed"
        else:
            unlocks += decision.action == "unlock"
            guided_unlocks += decision.action == "unlock" and decision.source == "cue"
            scene, event = step(scene, decision.action, lock, adaptive=True)
        brain.observe(before, decision, Transition(scene.features(), event), learn_cue=learn_cue)
        if trace:
            lines.append(f"{label}, move {moves}: {decision.source} {decision.action} → {scene.room} ({event})")
        if event == "treasure":
            break
    report = (f"{label}: {'treasure' if event == 'treasure' else 'no treasure'}, "
              f"{moves} moves, {unlocks} unlock attempts")
    if marks:
        report += f", {inspections} inspections, {guided_unlocks} cue-guided unlocks"
    lines.append(report + ".")
    return lines
