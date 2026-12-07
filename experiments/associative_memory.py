"""Run a bounded, controlled probe of generic associative sensory relays."""

import argparse
from collections import Counter
from copy import deepcopy
import json
from time import perf_counter

from brain import SpikingBrain
from experiments.sensorimotor_detour import Detour
from experiments.shared_selective_memory import ACTIONS as GAME_ACTIONS, PATTERNS


MENU = ("action:0", "action:1")
LABELS = ("A", "B", "C", "D", "E", "F")
STIMULI = {label: frozenset(f"{label}:{index}" for index in range(3)) for label in LABELS}
FEATURES = tuple(sorted(set().union(*STIMULI.values())))
PAIRED_SLOTS = (("A", "B"), ("B", "C"), None, None)
UNPAIRED_SLOTS = (("A",), ("B",), ("B",), ("C",))
AB_ONLY_SLOTS = (("A", "B"), None, None, None)
INTERFERENCE_SLOTS = (("E", "F"), None, None, None)
DEFAULT_GAP_TICKS = 3
PROBE_TICKS = 6


def new_brain(seed, *, associative=True):
    """Create a seeded learner without externally constructing sensory channels."""
    return SpikingBrain((MENU,), seed, associative=associative)


def raw_features(slot):
    return frozenset().union(*(STIMULI[label] for label in slot)) if slot else frozenset()


def schedule_exposures(slots, repeats):
    counts = Counter()
    for _ in range(repeats):
        for slot in slots:
            counts.update(raw_features(slot))
    return {feature: counts[feature] for feature in FEATURES}


def channel_counts(brain):
    keys = [key for (menu, key) in brain.receptors if menu == MENU]
    return {
        "singletons": sum(len(key) == 1 for key in keys),
        "pairs": sum(len(key) == 2 for key in keys),
        "total": len(keys),
    }


def familiarize(brain, gap_ticks=DEFAULT_GAP_TICKS):
    """Present A-D once each as raw observations, without reward or labels."""
    if isinstance(gap_ticks, bool) or not isinstance(gap_ticks, int) or gap_ticks < 0:
        raise ValueError("gap_ticks must be a nonnegative integer")
    started = perf_counter()
    before_clock = brain.lattice.context_clock
    before_channels = channel_counts(brain)
    before_nodes = len(brain.lattice.nodes)
    for label in ("A", "B", "C", "D"):
        brain.sense(STIMULI[label], MENU, learn=True)
        brain.advance(MENU, gap_ticks, learn=True)
    after_channels = channel_counts(brain)
    return {
        "slots": 4,
        "gap_ticks_per_slot": gap_ticks,
        "raw_feature_exposures": schedule_exposures(((label,) for label in ("A", "B", "C", "D")), 1),
        "neural_ticks": brain.lattice.context_clock - before_clock,
        "channels_before": before_channels,
        "channels_after": after_channels,
        "channel_growth": {name: after_channels[name] - before_channels[name] for name in before_channels},
        "node_growth": len(brain.lattice.nodes) - before_nodes,
        "seconds": round(perf_counter() - started, 6),
    }


def train_schedule(brain, slots, repeats, gap_ticks=DEFAULT_GAP_TICKS):
    """Train with equal-length observation slots; blank slots still carry bias."""
    if isinstance(gap_ticks, bool) or not isinstance(gap_ticks, int) or gap_ticks < 0:
        raise ValueError("gap_ticks must be a nonnegative integer")
    if repeats < 1:
        raise ValueError("repeats must be positive")
    started = perf_counter()
    before_clock = brain.lattice.context_clock
    before_channels = channel_counts(brain)
    before_nodes = len(brain.lattice.nodes)
    for _ in range(repeats):
        for slot in slots:
            brain.sense(raw_features(slot), MENU, learn=True)
            brain.advance(MENU, gap_ticks, learn=True)
    after_channels = channel_counts(brain)
    return {
        "slots": len(slots) * repeats,
        "gap_ticks_per_slot": gap_ticks,
        "raw_feature_exposures": schedule_exposures(slots, repeats),
        "neural_ticks": brain.lattice.context_clock - before_clock,
        "channels_before": before_channels,
        "channels_after": after_channels,
        "channel_growth": {name: after_channels[name] - before_channels[name] for name in before_channels},
        "node_growth": len(brain.lattice.nodes) - before_nodes,
        "seconds": round(perf_counter() - started, 6),
    }


def singleton_positions(brain):
    positions = {}
    for label, features in STIMULI.items():
        present = {}
        for feature in sorted(features):
            receptor = brain.receptors.get((MENU, (feature,)))
            if receptor is not None:
                present[feature] = brain.lattice.nodes[receptor].neighbours[0]
        positions[label] = present
    return positions


def _probe_direct(brain, cue_label, *, clear_context=False):
    """Probe a clone without learning and retain singleton firing in a fixed window."""
    cue = frozenset(sorted(STIMULI[cue_label])[:2])
    positions = singleton_positions(brain)
    reverse = {position: (label, feature) for label, group in positions.items()
               for feature, position in group.items()}
    if clear_context:
        brain.ablate_context()
    brain.sense(cue, MENU, learn=False)
    events = []
    for _ in range(PROBE_TICKS):
        brain.advance(MENU, 1, learn=False)
        events.append({reverse[position] for position in brain.lattice.spikes if position in reverse})

    fired = set().union(*events) if events else set()
    group_counts = {
        label: sum((label, feature) in fired for feature in STIMULI[label])
        for label in LABELS
    }
    off_target = fired - {(cue_label, feature) for feature in STIMULI[cue_label]}
    off_target_events = sum(
        sum(label != cue_label for label, _ in tick_events) for tick_events in events
    )
    other_singletons = sum(
        len(features) for label, features in positions.items() if label != cue_label
    )
    return {
        "cue_features": sorted(cue),
        "clear_context": clear_context,
        "window_ticks": PROBE_TICKS,
        "missing_cue_features": sorted(feature for feature in cue if
                                       (MENU, (feature,)) not in brain.receptors),
        "fired_singletons": sorted(feature for _, feature in fired),
        "firing_events": sum(map(len, events)),
        "coverage": {
            label: {
                "fired": group_counts[label],
                "available": len(positions[label]),
                "fraction": (group_counts[label] / len(positions[label])
                             if positions[label] else None),
                "missing_features": sorted(set(STIMULI[label]) - positions[label].keys()),
            }
            for label in LABELS
        },
        "off_target_singletons": len(off_target),
        "off_target_feature_fraction": len(off_target) / other_singletons if other_singletons else None,
        "off_target_events": off_target_events,
        "off_target_event_fraction": (
            off_target_events / (PROBE_TICKS * other_singletons) if other_singletons else None
        ),
    }


def frozen_probe(brain, cue_label, *, clear_context=False):
    """Run a measurement on a deep copy so the trained model remains untouched."""
    probe = deepcopy(brain)
    receptors_before = set(probe.receptors)
    nodes_before = set(probe.lattice.nodes)
    result = _probe_direct(probe, cue_label, clear_context=clear_context)
    receptors_after = set(probe.receptors)
    nodes_after = set(probe.lattice.nodes)
    result["frozen_growth"] = {
        "receptors_before": len(receptors_before),
        "receptors_after": len(receptors_after),
        "nodes_before": len(nodes_before),
        "nodes_after": len(nodes_after),
        "new_receptors": len(receptors_after - receptors_before),
        "new_nodes": len(nodes_after - nodes_before),
    }
    return result


def anatomy(brain):
    nodes = brain.lattice.nodes
    return {
        "nodes": len(nodes),
        "edges": sum(len(node.links) for node in nodes.values()),
        "inhibitory_nodes": sum(bool(node.inhibitory) for node in nodes.values()),
        "inhibitory_edges": sum(
            len(node.links) for node in nodes.values() if node.inhibitory
        ),
        "sensory_channels": channel_counts(brain),
    }


def recurrent_weights(brain):
    weights = {}
    for source, node in brain.lattice.nodes.items():
        for target in getattr(node, "association_targets", ()):
            link = node.links.get(target)
            if link is not None:
                weights[source, target] = link.weight
    return weights


def recurrent_stats(before, after):
    edges = before.keys() | after.keys()
    return {
        "initial_edges": len(before),
        "final_edges": len(after),
        "changed_weights": sum(before.get(edge) != after.get(edge) for edge in edges),
    }


def cut_associative_links(brain):
    cut = deepcopy(brain)
    cut.ablate_associations()
    return cut


def condition_result(brain, *, clear_context=False):
    return {
        cue: frozen_probe(brain, cue, clear_context=clear_context)
        for cue in ("A", "B", "C", "D")
    }


def detour_episode(brain, signals, goal, *, learn):
    """Run the existing Detour world through its raw observation/action/reward interface."""
    world = Detour(goal)
    while True:
        cue = {f"exit:{world.exit_sensor()[1]}"}
        if world.steps == 0:
            cue.update(f"signal:{index}:{value}" for index, value in enumerate(signals) if value is not None)
        action = brain.choose(frozenset(cue), GAME_ACTIONS, learn=learn)
        reward = world.step(GAME_ACTIONS.index(action) if action is not None else None)
        if reward:
            if learn:
                brain.feedback(reward, terminal=True)
            return reward > 0


def run_seed(seed, repeats, *, gap_ticks=DEFAULT_GAP_TICKS):
    if repeats < 1:
        raise ValueError("repeats must be positive")
    if isinstance(gap_ticks, bool) or not isinstance(gap_ticks, int) or gap_ticks < 0:
        raise ValueError("gap_ticks must be a nonnegative integer")
    timings = {}
    started = perf_counter()
    initial = new_brain(seed)
    initial_anatomy = anatomy(initial)
    timings["initialization_seconds"] = round(perf_counter() - started, 6)
    timings["familiarization"] = familiarize(initial, gap_ticks)

    models = {
        "familiarized": deepcopy(initial),
        "unpaired": deepcopy(initial),
        "AB_only": deepcopy(initial),
        "paired": deepcopy(initial),
    }
    timings["training"] = {
        "unpaired": train_schedule(models["unpaired"], UNPAIRED_SLOTS, repeats, gap_ticks),
        "AB_only": train_schedule(models["AB_only"], AB_ONLY_SLOTS, repeats, gap_ticks),
        "paired": train_schedule(models["paired"], PAIRED_SLOTS, repeats, gap_ticks),
    }

    probe_started = perf_counter()
    probes = {
        "natural_carried_state": {
            name: condition_result(model) for name, model in models.items()
        },
        "context_cleared": {
            name: condition_result(model, clear_context=True) for name, model in models.items()
        },
    }
    timings["base_probes_seconds"] = round(perf_counter() - probe_started, 6)

    before_weights = recurrent_weights(initial)
    paired_weights = recurrent_weights(models["paired"])
    probe_started = perf_counter()
    probes["natural_carried_state"]["paired_novel_E_before_interference"] = frozen_probe(
        models["paired"], "E"
    )
    probes["context_cleared"]["paired_novel_E_before_interference"] = frozen_probe(
        models["paired"], "E", clear_context=True
    )
    timings["novel_E_frozen_probe_seconds"] = round(perf_counter() - probe_started, 6)

    cut = cut_associative_links(models["paired"])
    cut_anatomy = anatomy(cut)
    probe_started = perf_counter()
    probes["natural_carried_state"]["paired_associative_links_cut"] = condition_result(cut)
    probes["context_cleared"]["paired_associative_links_cut"] = condition_result(
        cut, clear_context=True
    )
    timings["cut_probe_seconds"] = round(perf_counter() - probe_started, 6)

    interference = deepcopy(models["paired"])
    before_interference = recurrent_weights(interference)
    before_interference_anatomy = anatomy(interference)
    interference_timing = train_schedule(interference, INTERFERENCE_SLOTS, repeats, gap_ticks)
    interference_weights = recurrent_weights(interference)
    after_interference_anatomy = anatomy(interference)
    probe_started = perf_counter()
    probes["natural_carried_state"]["paired_after_EF_interference"] = {
        "A": frozen_probe(interference, "A"),
    }
    probes["context_cleared"]["paired_after_EF_interference"] = {
        "A": frozen_probe(interference, "A", clear_context=True),
    }
    timings["interference_probe_seconds"] = round(perf_counter() - probe_started, 6)
    timings["interference_training"] = interference_timing

    # This map demonstrates equal raw exposure totals for the paired and
    # unpaired schedules; their co-presence structure is the manipulation.
    paired_exposure = schedule_exposures(PAIRED_SLOTS, repeats)
    unpaired_exposure = schedule_exposures(UNPAIRED_SLOTS, repeats)
    return {
        "seed": seed,
        "repeats": repeats,
        "gap_ticks": gap_ticks,
        "shape": {
            "probed_labels": 4,
            "interference_labels": 2,
            "raw_features_per_label": 3,
            "partial_cues": 4,
            "probe_panels": 2,
            "singleton_coverage_cells": 16,
            "probe_window_ticks": PROBE_TICKS,
        },
        "controls": {
            "paired_unpaired_raw_exposures_match": paired_exposure == unpaired_exposure,
            "paired_unpaired_exposures": paired_exposure,
            "familiarization": "Before cloning, A, B, C, and D are each presented once as raw three-feature observations using public sense/advance, with no reward or state reset; gap_ticks idle ticks follow each observation. The familiarized baseline is before cross-label association training, not an untrained brain. E/F are not presented.",
            "timing": "Each schedule has four consecutive slots per repeat. Each senses once then advances the configured gap_ticks; sense's two internal ticks are included in measured neural_ticks. Activity carries continuously across observations and blank slots, which carry bias input only. No ordinary training reset or sleep is called. Unpaired is a non-simultaneous comparison, not a no-learning null.",
            "probes": "Partial cue is the first two of each label's three raw features. Both natural_carried_state and context_cleared panels use independent deep copies with learn=False and six advance ticks; only the latter explicitly calls ablate_context on its clone. Missing singleton channels are unavailable, and frozen novel E probes do not grow them. D is an unrelated negative-control cue.",
            "topology_confounds": "Only ordinary public sensory input grows channels and candidate connectivity. Paired, unpaired, and AB-only conditions are cloned from the same familiarized state, then allowed to grow naturally; their channel, recurrent candidate, node/edge, and inhibition counts are reported without external topology matching. The explicit recurrent-link cut is the sole post-training intervention.",
            "pair_channel_confound": "The current associative encoder exposes singleton raw-feature channels and reports observed pair-channel counts; no pair channels are allocated externally. Any pair-channel growth supported by the active encoder is allowed to occur naturally and is not forced to match.",
            "game_interface": "The optional shared-detour adapter uses Detour raw observations, brain.choose, observed scalar terminal reward, and brain.feedback only. It does not import the resetting shared_selective_memory.episode helper and carries neural activity across episode boundaries.",
        },
        "anatomy": {
            "before_familiarization": initial_anatomy,
            "familiarized": anatomy(initial),
            "unpaired": anatomy(models["unpaired"]),
            "AB_only": anatomy(models["AB_only"]),
            "paired": anatomy(models["paired"]),
            "paired_associative_links_cut": cut_anatomy,
            "before_EF_interference": before_interference_anatomy,
            "after_EF_interference": after_interference_anatomy,
            "recurrent_weights": recurrent_stats(before_weights, paired_weights),
            "after_EF_interference_weights": recurrent_stats(before_interference, interference_weights),
        },
        "probes": probes,
        "timings": timings,
    }


def game_comparison(seed, trials):
    """Compare matched shared-detour schedules with associative links off/on."""
    if trials < 1:
        raise ValueError("game trials must be positive")
    from random import Random

    pool = list(PATTERNS)
    Random(seed + 90_001).shuffle(pool)
    training_pool, evaluation_pool = pool[:len(pool) // 2], pool[len(pool) // 2:]
    schedule_rng = Random(seed + 90_002)
    training_schedule = [schedule_rng.choice(training_pool) for _ in range(trials)]
    evaluation_schedule = [evaluation_pool[index % len(evaluation_pool)] for index in range(trials)]
    results = {}
    for associative in (False, True):
        brain = SpikingBrain((GAME_ACTIONS,), seed, associative=associative)
        before_model = deepcopy(brain)
        before = 0
        for signals in evaluation_schedule:
            before += detour_episode(before_model, signals, signals[0], learn=False)
        for signals in training_schedule:
            detour_episode(brain, signals, signals[0], learn=True)
        after_model = deepcopy(brain)
        after = 0
        for signals in evaluation_schedule:
            after += detour_episode(after_model, signals, signals[0], learn=False)
        results[str(associative).lower()] = {
            "training_trials": trials,
            "evaluation_trials": trials,
            "before": before,
            "after": after,
            "evaluation_is_held_out": True,
            "nodes": len(brain.lattice.nodes),
        }
    return {
        "seed": seed,
        "task": "shared_detour",
        "schedule_matched": True,
        "associative_false_true": results,
        "note": "The same seeded training and held-out signal schedules are used in each condition; actions and environmental rewards remain part of the existing adapter.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=(17, 29, 47))
    parser.add_argument("--repeats", type=int, default=8, help="repetitions of each four-slot association schedule")
    parser.add_argument("--gap-ticks", type=int, default=DEFAULT_GAP_TICKS,
                        help="idle neural ticks after each observation in familiarization and training")
    parser.add_argument("--game-trials", type=int, default=0,
                        help="optional matched shared-detour training/evaluation trial budget (0 disables)")
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.gap_ticks < 0 or args.game_trials < 0:
        parser.error("repeats must be positive; gap-ticks and game-trials must be nonnegative")
    for seed in args.seeds:
        result = run_seed(seed, args.repeats, gap_ticks=args.gap_ticks)
        if args.game_trials:
            result["game_comparison"] = game_comparison(seed, args.game_trials)
        print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
