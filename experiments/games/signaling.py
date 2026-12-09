"""Discover an arbitrary convention with a scripted partner."""

import random
from collections import Counter
from copy import deepcopy

from brain import RustSpikingBrain, create_brain


CHIRPS = ("chirp_1", "chirp_2", "chirp_3")
LIGHTS = ("amber", "blue")


def frozen_shared(brain: RustSpikingBrain, mapping: dict[str, str], seed: int,
                  *, random_policy: bool = False) -> Counter[str]:
    probe = deepcopy(brain)
    probe.rng.seed(seed)
    policy = random.Random(seed + 1000)
    stats: Counter[str] = Counter()
    for light in LIGHTS:
        for clutter in range(8, 16):
            for noise in range(8):
                cue = frozenset({f"light:{light}", f"clutter:{clutter}", f"room_noise:{noise}"})
                chirp = policy.choice(CHIRPS) if random_policy else probe.choose(cue, CHIRPS, learn=False)
                stats["trials"] += 1
                stats["food"] += chirp is not None and mapping[chirp] == light
                stats["quiet"] += chirp is None
    return stats


def play_shared(seed: int, trace: bool, *, brain: RustSpikingBrain | None = None,
                trials: int = 144, sleep_every: int = 12) -> dict:
    """Learn a partner convention from visible lights and observed food outcomes."""
    if trials < 1:
        raise ValueError("trials must be positive")
    if isinstance(sleep_every, bool) or not isinstance(sleep_every, int) or sleep_every < 0:
        raise ValueError("sleep_every must be a nonnegative integer")
    world = random.Random(seed)
    mapping = dict(zip(world.sample(CHIRPS, 3), (*LIGHTS, "none"), strict=True))
    first_mapping = mapping.copy()
    if brain is None:
        brain = create_brain((CHIRPS,), seed + 1000, plasticity="aversive")
    brain.register_action_group(CHIRPS)
    before = frozen_shared(brain, mapping, seed + 3000)
    random_baseline = frozen_shared(brain, mapping, seed + 3000, random_policy=True)
    events = []
    training = []
    reports = []
    for phase in range(2):
        hits = 0
        quiet = 0
        for index in range(trials):
            light = world.choice(LIGHTS)
            cue = frozenset({f"light:{light}", f"clutter:{world.randrange(8)}",
                             f"room_noise:{world.randrange(8)}"})
            chirp = brain.choose(cue, CHIRPS, learn=True)
            success = chirp is not None and mapping[chirp] == light
            brain.feedback(1.0 if success else -1.0, terminal=True)
            hits += success
            quiet += chirp is None
            if trace and index < 6:
                events.append(f"Phase {phase + 1}: {light} -> {chirp or 'quiet'} -> "
                              f"{'food' if success else 'nothing'}")
            if sleep_every and (index + 1) % sleep_every == 0:
                brain.sleep()
        training.append({"food": hits, "quiet": quiet, "trials": trials})
        reports.append(frozen_shared(brain, mapping, seed + 3000))
        if phase == 0:
            mapping = {chirp: LIGHTS[1 - LIGHTS.index(lever)] if lever in LIGHTS else lever
                       for chirp, lever in mapping.items()}
            switched = frozen_shared(brain, mapping, seed + 3000)
            random_switched = frozen_shared(brain, mapping, seed + 3000, random_policy=True)
    return {"before": before, "random": random_baseline, "training": training,
            "trained": reports[0], "switched": switched, "random_switched": random_switched,
            "adapted": reports[1], "retained": frozen_shared(brain, first_mapping, seed + 3000),
            "events": events}


def run_shared(seed: int, trace: bool) -> list[str]:
    result = play_shared(seed, trace)
    return ["Shared neural signaling.",
            *result["events"], f"Training: {result['training']}.",
            f"Frozen before {dict(result['before'])}; trained {dict(result['trained'])}; "
            f"switched {dict(result['switched'])}; adapted {dict(result['adapted'])}; "
            f"original after reversal {dict(result['retained'])}; random original {dict(result['random'])}, "
            f"switched {dict(result['random_switched'])}."]
