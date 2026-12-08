"""A fixed-budget, multi-environment curriculum for one growing shared brain.

Frozen panels clone the complete natural transient state. Random controls use
only an environment-side policy; they never interact with a learner. A late
reversal deliberately conflicts with the original mapping for the same cues.
Between stages, quiet time is advanced normally; any replay is initiated by
the brain. Frozen pre-rest and post-rest panels isolate the timing effect.
"""

import argparse
from copy import deepcopy
import json
from random import Random
from time import perf_counter

from brain import SpikingBrain
from brain.developing import INTEGRATED_OPTIONS, PREVIOUS_DEFAULTS
from experiments.games import dungeon, foraging
from experiments.sensorimotor_detour import START, Detour


SIMPLE_MENU = ("press:left", "press:right")
REPORT_MENU = tuple(f"report:{mask:04b}" for mask in range(16))
FORAGE_MENU = foraging.FORAGE_ACTIONS
TONE_MENU = ("tone:down", "tone:hold", "tone:up")
DETOUR_MENU = ("north", "east", "south", "west")
DUNGEON_MENU = dungeon.ACTIONS
MENUS = (SIMPLE_MENU, REPORT_MENU, FORAGE_MENU, TONE_MENU, DETOUR_MENU, DUNGEON_MENU)

TRAIN_MASKS = (0b0000, 0b0101, 0b1010, 0b1111)
UNSEEN_MASKS = (0b0001, 0b0010, 0b0100, 0b1000, 0b0111, 0b1011)
LIGHT_FEATURES = tuple(f"light:on:{index}" for index in range(4))
SIMPLE_LIGHTS = ("simple:light:0", "simple:light:1")
TONE_COUNT = 5
TONE_DELTA = {TONE_MENU[0]: -1, TONE_MENU[1]: 0, TONE_MENU[2]: 1}

CONDITIONS = (
    "baseline",
    "full",
    "no-short-term",
    "no-reward",
    "no-replay",
    "no-prediction",
    "full-legacy-credit",
    "full-no-reconsolidation",
    "baseline-no-predictive",
    "full-no-predictive",
    "full-no-bias-credit",
    "full-inhibitory",
    "full-alarm",
    "full-fast",
    "full-seasonal-bundle",
    "full-integrated",
    "full-previous-defaults",
)
SYSTEMS = {
    "baseline": (),
    "full": ("short-term", "reward", "replay", "prediction"),
    "no-short-term": ("reward", "replay", "prediction"),
    "no-reward": ("short-term", "replay", "prediction"),
    "no-replay": ("short-term", "reward", "prediction"),
    "no-prediction": ("short-term", "reward", "replay"),
    "full-legacy-credit": ("short-term", "reward", "replay", "prediction"),
    "full-no-reconsolidation": ("short-term", "reward", "replay", "prediction"),
    "baseline-no-predictive": (),
    "full-no-predictive": ("short-term", "reward", "replay", "prediction"),
    "full-no-bias-credit": ("short-term", "reward", "replay", "prediction"),
    "full-inhibitory": ("short-term", "reward", "replay", "prediction"),
    "full-alarm": ("short-term", "reward", "replay", "prediction"),
    "full-fast": ("short-term", "reward", "replay", "prediction"),
    "full-seasonal-bundle": ("short-term", "reward", "replay", "prediction"),
    "full-integrated": ("short-term", "reward", "replay", "prediction"),
    "full-previous-defaults": ("short-term", "reward", "replay", "prediction"),
}
# Every other neural-reward condition uses the brain's defaults, including the
# integrated options. Comparisons named after a single mechanism are defined
# relative to the pre-integration defaults (PREVIOUS_DEFAULTS), so their
# documented results stay reproducible; full-legacy-credit restores the
# original rules in full.
CONDITION_OPTIONS = {
    "full-legacy-credit": {**PREVIOUS_DEFAULTS, "reward_pairing_decay": None, "reward_tag_capture": 0.0,
                           "reward_reconsolidation": False, "predictive_associations": False,
                           "bias_credit": False},
    "full-no-reconsolidation": {**PREVIOUS_DEFAULTS, "reward_reconsolidation": False},
    "full-no-predictive": {**PREVIOUS_DEFAULTS, "predictive_associations": False},
    "baseline-no-predictive": {"predictive_associations": False},
    "full-no-bias-credit": {**PREVIOUS_DEFAULTS, "bias_credit": False},
    "full-inhibitory": {**PREVIOUS_DEFAULTS, "inhibitory_readout": True},
    "full-alarm": {**PREVIOUS_DEFAULTS, "reward_alarm_gain": 2.0},
    "full-fast": {**PREVIOUS_DEFAULTS, "reward_fast_gain": 10.0},
    "full-seasonal-bundle": {**PREVIOUS_DEFAULTS, "reward_fast_gain": 10.0, "conjunctions": True,
                             "reward_attention": True, "conjunction_fast_consolidation": 0.1},
    "full-integrated": INTEGRATED_OPTIONS,
    "full-previous-defaults": PREVIOUS_DEFAULTS,
}
PHASES = ("simple_consequence", "immediate_report", "delayed_report", "tone_transition",
          "foraging", "detour", "dungeon", "immediate_reversal")
PHASE_MENUS = (SIMPLE_MENU, REPORT_MENU, REPORT_MENU, TONE_MENU,
               FORAGE_MENU, DETOUR_MENU, DUNGEON_MENU, REPORT_MENU)


def _raw_lights(mask):
    return frozenset(feature for index, feature in enumerate(LIGHT_FEATURES) if mask & (1 << index))


def _simple_observation(light, nuisance):
    return frozenset({SIMPLE_LIGHTS[light], f"simple:background:{nuisance}"})


def _simple_panel(brain, seed):
    probe = deepcopy(brain)
    probe.rng.seed(seed)
    groups = {}
    for label, sites in (("familiar_nuisance", range(4)), ("heldout_nuisance", range(4, 8))):
        correct = 0
        for light in range(2):
            for site in sites:
                action = probe.choose(_simple_observation(light, site), SIMPLE_MENU, learn=False)
                correct += action == SIMPLE_MENU[light]
        groups[label] = {"correct": correct, "trials": 8, "accuracy": correct / 8}
    return groups


def _report_trial(brain, mask, delay, *, learn):
    brain.sense(_raw_lights(mask), REPORT_MENU, learn=learn)
    if delay:
        brain.advance(REPORT_MENU, delay, learn=learn)
    action = brain.choose(frozenset({"bell:report"}), REPORT_MENU, learn=learn)
    return action


def _report_panel(brain, seed, *, delayed):
    probe = deepcopy(brain)
    probe.rng.seed(seed)
    masks = (*TRAIN_MASKS, *UNSEEN_MASKS)
    delays = (0, 1, 2, 4, 8) if delayed else (0,)
    groups = {"trained_masks": [0, 0], "unseen_masks": [0, 0], "heldout_delays": [0, 0]}
    for mask in masks:
        for delay in delays:
            action = _report_trial(probe, mask, delay, learn=False)
            correct = action == REPORT_MENU[mask]
            group = "trained_masks" if mask in TRAIN_MASKS else "unseen_masks"
            groups[group][0] += int(correct)
            groups[group][1] += 1
            if delay == 8:
                groups["heldout_delays"][0] += int(correct)
                groups["heldout_delays"][1] += 1
    return {
        key: {"correct": values[0], "trials": values[1],
              "accuracy": round(values[0] / values[1], 4) if values[1] else None}
        for key, values in groups.items()
    }


def _reversal_panel(brain, seed):
    """Score both incompatible rules against the same action on each trial."""
    probe = deepcopy(brain)
    probe.rng.seed(seed)
    groups = {}
    for label, masks in (("trained_masks", TRAIN_MASKS), ("unseen_masks", UNSEEN_MASKS)):
        scores = {"old_correct": 0, "new_correct": 0, "other_or_silent": 0, "trials": 0}
        for mask in masks:
            action = _report_trial(probe, mask, 0, learn=False)
            if action == REPORT_MENU[mask]:
                scores["old_correct"] += 1
            elif action == REPORT_MENU[mask ^ 15]:
                scores["new_correct"] += 1
            else:
                scores["other_or_silent"] += 1
            scores["trials"] += 1
        groups[label] = scores
    return groups


def _tone_transition(tone, action, drift):
    following = (tone + TONE_DELTA[action] + drift) % TONE_COUNT
    return following


def _tone_populations(brain):
    """Resolve existing raw tone channels for read-only spike instrumentation."""
    lattice = getattr(brain, "lattice", None)
    if lattice is None:
        return {}
    prediction = getattr(lattice, "prediction", None)
    populations = {"sensory_relays": {}}
    if prediction is not None:
        populations["fast_sequence_cells"] = {}
    for tone in range(TONE_COUNT):
        receptor = brain.receptors.get((TONE_MENU, (f"tone:{tone}",)))
        if receptor is None:
            continue
        relay = (-1, receptor[1])
        populations["sensory_relays"][tone] = relay
        if prediction is not None and relay in prediction.feature_nodes:
            populations["fast_sequence_cells"][tone] = prediction.feature_nodes[relay]
    return populations


def _tone_counts():
    return {"transitions": 0, "target_channel_present": 0, "missing_target": 0,
            "target_fired": 0, "off_target_opportunities": 0, "off_target_fired": 0,
            "complete_channels": 0, "exact_selective": 0}


def _count_tone_spikes(counts, positions, spikes, target):
    counts["transitions"] += 1
    target_position = positions.get(target)
    if target_position is None:
        counts["missing_target"] += 1
    else:
        counts["target_channel_present"] += 1
        counts["target_fired"] += target_position in spikes
    others = [position for tone, position in positions.items() if tone != target]
    counts["off_target_opportunities"] += len(others)
    counts["off_target_fired"] += sum(position in spikes for position in others)
    if len(positions) == TONE_COUNT:
        counts["complete_channels"] += 1
        counts["exact_selective"] += target_position in spikes and not any(
            position in spikes for position in others
        )


def _tone_panel(brain, seed, *, lesion=False):
    probe = deepcopy(brain)
    if lesion:
        if getattr(getattr(probe, "lattice", None), "prediction", None) is None:
            return None
        probe.ablate_sequences()
    probe.rng.seed(seed + 11)
    world = Random(seed + 23)
    drift = 1 + seed % 2
    tone = world.randrange(TONE_COUNT)
    populations = _tone_populations(probe)
    counts = {name: {"pre_action": _tone_counts(), "post_action_6_ticks": _tone_counts()}
              for name in populations}
    seen = set()
    transitions = 0
    for _ in range(24):
        probe.sense(frozenset({f"tone:{tone}"}), TONE_MENU, learn=False)
        before = set(probe.lattice.spikes) if populations else set()
        action = probe.motor_step(TONE_MENU, learn=False)
        if action is None:
            continue
        following = _tone_transition(tone, action, drift)
        window = set()
        for _ in range(6):
            probe.advance(TONE_MENU, 1, learn=False)
            if populations:
                window.update(probe.lattice.spikes)
        for name, positions in populations.items():
            _count_tone_spikes(counts[name]["pre_action"], positions, before, following)
            _count_tone_spikes(counts[name]["post_action_6_ticks"], positions, window, following)
        probe.sense(frozenset({f"tone:{following}"}), TONE_MENU, learn=False)
        seen.add((tone, action, following))
        transitions += 1
        tone = following
    return {
        "observed_transitions": transitions,
        "distinct_tone_action_outcomes": len(seen),
        "tone_states_visited": len({state for state, _, _ in seen}),
        "spike_coverage": counts,
    }


def _forage_event(action, species, season):
    safe = species == season % len(foraging.SPECIES)
    if action == "eat":
        return "energy_up" if safe else "sick"
    return "ignored" if action == "ignore" else "quiet"


def _forage_panel(brain, seed):
    probe = deepcopy(brain)
    probe.rng.seed(seed + 31)
    events = {}
    for season in (0, 1):
        for species, marks in enumerate(foraging.SPECIES):
            for site in range(16, 20):
                for weather in range(3):
                    cue = marks | {f"weather:{weather}", f"site:{site}"}
                    action = probe.choose(cue, FORAGE_MENU, learn=False)
                    event = _forage_event(action, species, season)
                    events[event] = events.get(event, 0) + 1
    meals = events.get("energy_up", 0)
    sick = events.get("sick", 0)
    trials = sum(events.values())
    return {
        "events": events,
        "trials": trials,
        "net_utility": meals - sick,
        "safe_meals": meals,
        "toxic_meals": sick,
    }


def _detour_episode(brain, goal, *, learn, delay, cue_visible=False, start=START, max_steps=5, path=None):
    world = Detour(goal=goal, position=start, max_steps=max_steps)
    decisions = actions = 0
    reward = 0.0
    light = frozenset({f"detour:light:{goal}"})
    brain.sense(light, DETOUR_MENU, learn=learn)
    brain.advance(DETOUR_MENU, delay, learn=learn)
    for _ in range(max_steps):
        _, exits = world.exit_sensor()
        observation = frozenset({f"open_exits:{exits:04b}"})
        if cue_visible:
            observation |= light
        action = brain.choose(observation, DETOUR_MENU, learn=learn)
        decisions += 1
        actions += action is not None
        reward = world.step(None if action is None else DETOUR_MENU.index(action))
        if path is not None:
            path.append(world.position)
        if reward:
            break
    if learn:
        brain.feedback(reward, terminal=True)
    return reward > 0, decisions, actions


def _detour_panel(brain, seed, *, cue_visible=False):
    probe = deepcopy(brain)
    probe.rng.seed(seed + 41)
    wins = decisions = actions = 0
    for index in range(12):
        won, count, moved = _detour_episode(probe, index % 2, learn=False, delay=5, cue_visible=cue_visible)
        wins += won
        decisions += count
        actions += moved
    return {"wins": wins, "episodes": 12, "decisions": decisions, "actions": actions}


def _dungeon_episode(brain, start, seed, *, learn, lock="red"):
    world = Random(seed)
    scene = start
    decisions = actions = 0
    found = False
    for _ in range(10):
        cue = dungeon.shared_observation(scene, world, unfamiliar=False)
        action = brain.choose(cue, DUNGEON_MENU, learn=learn)
        decisions += 1
        if action is None:
            break
        actions += 1
        scene, event = dungeon.step(scene, action, lock)
        if event == "treasure":
            found = True
            break
    if learn:
        brain.feedback(1.0 if found else -1.0, terminal=True)
    return found, decisions, actions


def _dungeon_panel(brain, seed):
    wins, trials = dungeon.frozen_shared(brain, seed, "red")
    return {"wins": wins, "trials": trials}


def evaluate_panel(name, brain, seed):
    """Run one frozen panel on a clone; never alter the supplied learner."""
    if name == "simple_consequence":
        return _simple_panel(brain, seed)
    if name == "immediate_report":
        return _report_panel(brain, seed, delayed=False)
    if name == "delayed_report":
        return _report_panel(brain, seed, delayed=True)
    if name == "tone_transition":
        return _tone_panel(brain, seed)
    if name == "foraging":
        return _forage_panel(brain, seed)
    if name == "detour":
        return _detour_panel(brain, seed)
    if name == "dungeon":
        return _dungeon_panel(brain, seed)
    if name == "immediate_reversal":
        return _reversal_panel(brain, seed)
    raise ValueError(f"unknown curriculum panel {name!r}")


def _train_simple(brain, seed, trials):
    rng = Random(seed + 97)
    offset = rng.randrange(2)
    actions = 0
    for index in range(trials):
        light = (index + offset) % 2
        cue = _simple_observation(light, rng.randrange(4))
        action = brain.choose(cue, SIMPLE_MENU, learn=True)
        actions += action is not None
        brain.feedback(1.0 if action == SIMPLE_MENU[light] else -1.0, terminal=True)
    return {"trials": trials, "decisions": trials, "actions": actions}


def _train_reports(brain, seed, trials, *, delayed, reversed_rule=False):
    rng = Random(seed + 101)
    decisions = actions = 0
    delays = (0, 1, 2, 4) if delayed else (0,)
    for _ in range(trials):
        mask = rng.choice(TRAIN_MASKS)
        delay = rng.choice(delays)
        action = _report_trial(brain, mask, delay, learn=True)
        decisions += 1
        actions += action is not None
        target = mask ^ 15 if reversed_rule else mask
        brain.feedback(1.0 if action == REPORT_MENU[target] else -1.0, terminal=True)
    return {"trials": trials, "decisions": decisions, "actions": actions}


def _train_tones(brain, seed, trials):
    rng = Random(seed + 103)
    tone = rng.randrange(TONE_COUNT)
    drift = 1 + seed % 2
    decisions = actions = transitions = 0
    for _ in range(trials):
        action = brain.choose(frozenset({f"tone:{tone}"}), TONE_MENU, learn=True)
        decisions += 1
        if action is None:
            continue
        actions += 1
        tone = _tone_transition(tone, action, drift)
        brain.sense(frozenset({f"tone:{tone}"}), TONE_MENU, learn=True)
        transitions += 1
    return {"trials": trials, "decisions": decisions, "actions": actions,
            "observed_outcomes": transitions}


def _train_foraging(brain, seed, trials):
    world = Random(seed + 107)
    decisions = actions = 0
    events = {}
    for day in range(trials):
        season = 0
        remaining = day
        for length in foraging.SEASONS:
            if remaining < length:
                break
            remaining -= length
            season += 1
        species = world.randrange(len(foraging.SPECIES))
        cue = foraging.SPECIES[species] | {
            f"weather:{world.randrange(6)}", f"site:{world.randrange(8) + 8 * (season >= 3)}",
        }
        action = brain.choose(cue, FORAGE_MENU, learn=True)
        decisions += 1
        actions += action is not None
        event = _forage_event(action, species, season)
        events[event] = events.get(event, 0) + 1
        reward = 1.0 if event == "energy_up" else -1.0 if event == "sick" else 0.0
        brain.feedback(reward, terminal=True)
    return {"trials": trials, "decisions": decisions, "actions": actions, "events": events}


def _train_detour(brain, seed, trials, *, cue_visible=False, start_positions=None, max_steps=5):
    rng = Random(seed + 109)
    start_rng = Random(seed + 121) if start_positions else None
    wins = decisions = actions = 0
    for _ in range(trials):
        start = START if start_rng is None else start_rng.choice(start_positions)
        won, count, moved = _detour_episode(brain, rng.randrange(2), learn=True, delay=2, cue_visible=cue_visible,
                                            start=start, max_steps=max_steps)
        wins += won
        decisions += count
        actions += moved
    return {"episodes": trials, "wins": wins, "decisions": decisions, "actions": actions}


def _train_dungeon(brain, seed, trials):
    starts = (dungeon.Scene(), dungeon.Scene("hallway", "blue"), dungeon.Scene("garden", "blue"))
    wins = decisions = actions = 0
    for episode in range(trials):
        start = starts[episode % len(starts)]
        won, count, moved = _dungeon_episode(
            brain, start, seed + 1009 + episode, learn=True,
        )
        wins += won
        decisions += count
        actions += moved
    return {"episodes": trials, "wins": wins, "decisions": decisions, "actions": actions}


TRAINERS = {
    "simple_consequence": _train_simple,
    "immediate_report": lambda brain, seed, trials: _train_reports(
        brain, seed, trials, delayed=False,
    ),
    "delayed_report": lambda brain, seed, trials: _train_reports(
        brain, seed, trials, delayed=True,
    ),
    "tone_transition": _train_tones,
    "foraging": _train_foraging,
    "detour": _train_detour,
    "dungeon": _train_dungeon,
    "immediate_reversal": lambda brain, seed, trials: _train_reports(
        brain, seed, trials, delayed=False, reversed_rule=True,
    ),
}


class RandomPolicy:
    """Environment-only action control, with no learner or feedback interface."""

    def __init__(self, seed):
        self.rng = Random(seed)

    def sense(self, features, menu, *, learn):
        if learn:
            raise ValueError("the random control is evaluation-only")

    def advance(self, menu, ticks, *, learn):
        if learn:
            raise ValueError("the random control is evaluation-only")

    def choose(self, features, menu, *, learn):
        if learn:
            raise ValueError("the random control is evaluation-only")
        return self.rng.choice(menu)

    def motor_step(self, menu, *, learn):
        return self.choose(frozenset(), menu, learn=learn)


def random_controls(seed):
    """Evaluate the same environments using independent random actions."""
    return {
        phase: evaluate_panel(phase, RandomPolicy(seed + 5000 + index),
                              seed + 2000 + (index - 1) * 101)
        for index, phase in enumerate(PHASES)
    }


def _network_metrics(brain):
    return {
        "neurons": len(brain.lattice.nodes),
        "synapses": sum(len(node.links) for node in brain.lattice.nodes.values()),
    }


def _replay_diagnostics(brain):
    """Read engine counters without intervening in its activity."""
    prediction = getattr(brain.lattice, "prediction", None)
    return {
        "available": prediction is not None,
        "replay_ticks": prediction.replay_ticks if prediction is not None else 0,
        "replayed_edges": prediction.replayed_edges if prediction is not None else 0,
    }


def run(seed, trials=128, condition="full", *, rest_ticks=256):
    """Run each curriculum stage on one learner with equal per-stage budgets."""
    if isinstance(trials, bool) or not isinstance(trials, int) or trials < 1:
        raise ValueError("trials must be a positive integer")
    if isinstance(rest_ticks, bool) or not isinstance(rest_ticks, int) or rest_ticks < 0:
        raise ValueError("rest_ticks must be a nonnegative integer")
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}")
    started = perf_counter()
    systems = SYSTEMS[condition]
    brain = SpikingBrain(MENUS, seed, systems=systems, associative=not systems,
                         **CONDITION_OPTIONS.get(condition, {}))
    initial_network = _network_metrics(brain)
    stages = {}

    for index, phase in enumerate(PHASES):
        phase_index = index - 1
        panel_seed = seed + 2000 + phase_index * 101
        pre = evaluate_panel(phase, brain, panel_seed)
        replay_before_training = _replay_diagnostics(brain)
        start_clock = brain.lattice.context_clock
        training = TRAINERS[phase](brain, seed + phase_index * 10007, trials)
        training["ticks"] = brain.lattice.context_clock - start_clock
        post_before_rest = evaluate_panel(phase, brain, panel_seed)
        replay_before_rest = _replay_diagnostics(brain)
        rest_start = brain.lattice.context_clock
        brain.advance(PHASE_MENUS[index], rest_ticks, learn=True)
        elapsed_rest = brain.lattice.context_clock - rest_start
        replay_after_rest = _replay_diagnostics(brain)
        post = evaluate_panel(phase, brain, panel_seed)
        stages[phase] = {
            "pre": pre,
            "post_before_rest": post_before_rest,
            "post": post,
            "training": training,
            "rest": {"requested_ticks": rest_ticks, "ticks": elapsed_rest},
            "replay_diagnostics": {"before_training": replay_before_training,
                                   "before_rest": replay_before_rest,
                                   "after_rest": replay_after_rest},
            "retention": {
                previous: evaluate_panel(previous, brain, seed + 2000 + (PHASES.index(previous) - 1) * 101)
                for previous in PHASES[:index]
            },
        }
        if phase == "tone_transition":
            stages[phase]["sequence_lesion"] = _tone_panel(brain, panel_seed, lesion=True)

    active_ticks = sum(stage["training"]["ticks"] for stage in stages.values())
    elapsed_rest = sum(stage["rest"]["ticks"] for stage in stages.values())
    return {
        "seed": seed,
        "condition": condition,
        "systems": systems,
        "reward_credit": (None if "reward" not in systems
                          else "legacy" if condition == "full-legacy-credit" else "paired-capture"),
        "brain_options": CONDITION_OPTIONS.get(condition, {}),
        "trials_per_stage": trials,
        "initial_network": initial_network,
        "final_network": _network_metrics(brain),
        "training_actions": sum(stage["training"]["actions"] for stage in stages.values()),
        "active_training_ticks": active_ticks,
        "rest_ticks_per_stage": rest_ticks,
        "rest_ticks": elapsed_rest,
        "training_ticks": active_ticks + elapsed_rest,
        "stages": stages,
        "random_controls": random_controls(seed),
        "seconds": round(perf_counter() - started, 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=(17, 29, 47))
    parser.add_argument("--trials", type=int, default=128, help="training trials per curriculum stage")
    parser.add_argument("--rest-ticks", type=int, default=256, help="quiet ticks after each training stage")
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=("baseline", "full"))
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    if args.rest_ticks < 0:
        parser.error("--rest-ticks must be nonnegative")
    for seed in args.seeds:
        for condition in args.conditions:
            print(json.dumps(run(seed, args.trials, condition, rest_ticks=args.rest_ticks),
                             sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
