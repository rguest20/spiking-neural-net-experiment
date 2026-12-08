"""Discover an arbitrary convention with a scripted partner."""

import random
from collections import Counter
from copy import deepcopy

from brain import RustSpikingBrain, create_brain


CHIRPS = ("chirp_1", "chirp_2", "chirp_3")
LIGHTS = ("amber", "blue")


def action_spec(seed: int, action_count: int = 3) -> tuple[tuple[str, ...], dict[str, str]]:
    """Return a seeded signaling menu and its initial light convention."""
    if action_count not in (2, 3):
        raise ValueError("action_count must be 2 or 3")
    order = random.Random(seed).sample(CHIRPS, 3)
    full_mapping = dict(zip(order, (*LIGHTS, "none"), strict=True))
    actions = tuple(order if action_count == 3 else [chirp for chirp in order if full_mapping[chirp] != "none"])
    return actions, {chirp: full_mapping[chirp] for chirp in actions}


def frozen_shared(brain: RustSpikingBrain, mapping: dict[str, str], seed: int,
                  *, actions: tuple[str, ...] = CHIRPS,
                  random_policy: bool = False) -> Counter[str]:
    probe = deepcopy(brain)
    probe.rng.seed(seed)
    policy = random.Random(seed + 1000)
    stats: Counter[str] = Counter()
    for light in LIGHTS:
        for clutter in range(8, 16):
            for noise in range(8):
                cue = frozenset({f"light:{light}", f"clutter:{clutter}", f"room_noise:{noise}"})
                chirp = policy.choice(actions) if random_policy else probe.choose(cue, actions, learn=False)
                stats["trials"] += 1
                stats["food"] += chirp is not None and mapping[chirp] == light
                stats["quiet"] += chirp is None
    return stats


def play_shared(seed: int, trace: bool, *, brain: RustSpikingBrain | None = None,
                trials: int = 144, sleep_every: int = 12,
                scene_mode: str = "varied", action_count: int = 3,
                split_streams: bool = False,
                actions: tuple[str, ...] | None = None) -> dict:
    """Learn a partner convention from visible lights and observed food outcomes."""
    if trials < 1:
        raise ValueError("trials must be positive")
    if isinstance(sleep_every, bool) or not isinstance(sleep_every, int) or sleep_every < 0:
        raise ValueError("sleep_every must be a nonnegative integer")
    if scene_mode not in ("varied", "repeated"):
        raise ValueError("scene_mode must be 'varied' or 'repeated'")
    if action_count not in (2, 3):
        raise ValueError("action_count must be 2 or 3")
    if split_streams:
        expected_actions, mapping = action_spec(seed, action_count)
        if actions is not None and tuple(actions) != expected_actions:
            raise ValueError("actions do not match the seeded action specification")
        actions = expected_actions
        world = random.Random(seed + 10_000)
    else:
        world = random.Random(seed)
        menu_order = tuple(CHIRPS)
        mapping = dict(zip(world.sample(CHIRPS, 3), (*LIGHTS, "none"), strict=True))
        if action_count == 2:
            menu_order = tuple(chirp for chirp in menu_order if mapping[chirp] != "none")
            mapping = {chirp: mapping[chirp] for chirp in menu_order}
        if actions is None:
            actions = menu_order
        elif set(actions) != set(menu_order):
            raise ValueError("actions do not match the sampled action specification")
        else:
            actions = tuple(actions)
    first_mapping = mapping.copy()
    fixed_world = random.Random(seed + 4000)
    repeated_clutter = fixed_world.randrange(8)
    repeated_noise = fixed_world.randrange(8)
    if brain is None:
        brain = create_brain((actions,), seed + 1000, plasticity="aversive")
    brain.register_action_group(actions)
    before = frozen_shared(brain, mapping, seed + 3000, actions=actions)
    random_baseline = frozen_shared(brain, mapping, seed + 3000, actions=actions, random_policy=True)
    events = []
    training = []
    reports = []
    for phase in range(2):
        hits = 0
        quiet = 0
        exploratory = 0
        for index in range(trials):
            light = world.choice(LIGHTS)
            clutter = world.randrange(8)
            noise = world.randrange(8)
            if scene_mode == "repeated":
                clutter = repeated_clutter
                noise = repeated_noise
            cue = frozenset({f"light:{light}", f"clutter:{clutter}", f"room_noise:{noise}"})
            chirp = brain.choose(cue, actions, learn=True)
            success = chirp is not None and mapping[chirp] == light
            brain.feedback(1.0 if success else -1.0, terminal=True)
            hits += success
            quiet += chirp is None
            exploratory += brain.last_exploratory
            if trace and index < 6:
                events.append(f"Phase {phase + 1}: {light} -> {chirp or 'quiet'} -> "
                              f"{'food' if success else 'nothing'}")
            if sleep_every and (index + 1) % sleep_every == 0:
                brain.sleep()
        training.append({"food": hits, "quiet": quiet, "exploratory": exploratory, "trials": trials})
        reports.append(frozen_shared(brain, mapping, seed + 3000, actions=actions))
        if phase == 0:
            mapping = {chirp: LIGHTS[1 - LIGHTS.index(lever)] if lever in LIGHTS else lever
                       for chirp, lever in mapping.items()}
            switched = frozen_shared(brain, mapping, seed + 3000, actions=actions)
            random_switched = frozen_shared(brain, mapping, seed + 3000, actions=actions, random_policy=True)
    return {"before": before, "random": random_baseline, "training": training,
            "trained": reports[0], "switched": switched, "random_switched": random_switched,
            "adapted": reports[1], "retained": frozen_shared(brain, first_mapping, seed + 3000, actions=actions),
            "scene_mode": scene_mode, "action_count": action_count,
            "events": events}


def run_shared(seed: int, trace: bool) -> list[str]:
    result = play_shared(seed, trace)
    return ["Shared neural signaling.",
            *result["events"], f"Training: {result['training']}.",
            f"Frozen before {dict(result['before'])}; trained {dict(result['trained'])}; "
            f"switched {dict(result['switched'])}; adapted {dict(result['adapted'])}; "
            f"original after reversal {dict(result['retained'])}; random original {dict(result['random'])}, "
            f"switched {dict(result['random_switched'])}."]
