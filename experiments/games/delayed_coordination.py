"""Probe a delayed partner pulse using recurrence on the cooperative motor lattice."""

import argparse
import json
from copy import deepcopy
from random import Random

from .coordination_retention import (
    ORIGINAL, ROOM_ENCODINGS, ROTATED, evaluate, immediate_actions, practice, probe_scenes, receptor_relay,
    relay_contacts, scores,
)
from .playground import ENTRIES, SIGNALS, Config
from .playground_report import game


def delayed_choice(brain, pulse, cue, delay, *, learn, reset_activity=False):
    """Present a pulse, let recurrent activity evolve, then choose from the scene."""
    brain.start_episode()
    if pulse is not None:
        brain.sense(frozenset({pulse}), SIGNALS, learn=learn)
    if reset_activity:
        brain.reset_activity()
    brain.advance(SIGNALS, delay, learn=learn)
    brain.sense(cue, ENTRIES, learn=learn)
    return brain.motor_step(ENTRIES, learn=learn)


def train_delayed_actions(agents, delay):
    def choose(simulator, cues, exchange, informed):
        listener = 1 - informed
        informed_choice = simulator._choose(
            informed, simulator._sense(cues, (False, False), exchange[-1].heard)[informed], ENTRIES
        )[0]
        listener_choice = delayed_choice(
            agents[listener], exchange[-1].heard[listener], cues[listener], delay,
            learn=simulator.plastic[listener],
        )
        return (listener_choice, informed_choice) if listener == 0 else (informed_choice, listener_choice)

    return choose


def delayed_probes(agents, config, examples, seed, delays, *, mapping=ORIGINAL):
    reference, transcripts = evaluate(agents, config, examples, seed, mapping=mapping)
    comparisons = {"full_immediate": scores(examples, reference)}
    brains, reset_brains, immediate = deepcopy(agents), deepcopy(agents), deepcopy(agents)

    immediate_choices = []
    for index, (example, transcript) in enumerate(zip(examples, transcripts, strict=True)):
        listener = 1 - example.informed
        brain = immediate[listener]
        brain.start_episode()
        brain.rng.seed(seed + 2 * index + listener)
        pulse = transcript[-1].heard[listener]
        cue = example.observations()[listener] | ({pulse} if pulse is not None else set())
        immediate_choices.append(brain.choose(cue, ENTRIES, learn=False))
    anchor = paired_results(examples, reference, immediate_choices, mapping)
    comparisons["final_pulse_immediate"] = scores(examples, anchor)
    comparisons["delays"] = {}
    for delay in delays:
        result = {}
        for mode, policies in (("recurrent", brains), ("activity_reset", reset_brains)):
            choices = []
            for index, (example, transcript) in enumerate(zip(examples, transcripts, strict=True)):
                listener = 1 - example.informed
                pulse = transcript[-1].heard[listener]
                brain = policies[listener]
                brain.rng.seed(seed + 2 * index + listener)
                choices.append(delayed_choice(
                    brain, pulse, example.observations()[listener], delay, learn=False,
                    reset_activity=mode == "activity_reset",
                ))
            result[mode] = scores(examples, paired_results(examples, reference, choices, mapping), anchor)
            result[mode + "_same_choice"] = sum(a == b for a, b in zip(choices, immediate_choices, strict=True))
        comparisons["delays"][delay] = result
    return comparisons


def paired_results(examples, reference, choices, mapping):
    results = []
    for example, previous, chosen in zip(examples, reference, choices, strict=True):
        correct = chosen == ENTRIES[mapping[example.cue]]
        if example.informed == 0:
            results.append((previous[0], correct))
        else:
            results.append((correct, previous[1]))
    return results


def retaining_only(agents, component):
    """Use one component of the learned synapses in an otherwise matched frozen pair."""
    copies = deepcopy(agents)
    for brain in copies:
        for key in brain.research.state.receptors:
            relay = receptor_relay(brain, key)
            for target, link in relay_contacts(brain, key).items():
                brain.research.set_link(relay, target, weight=getattr(link, component))
    return copies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=(17, 29, 47, 59))
    parser.add_argument("--trials", type=int, default=12_000)
    parser.add_argument("--annex-trials", type=int, default=0,
                        help="train a second room and compare with the main room before and after")
    parser.add_argument("--room-cues", choices=ROOM_ENCODINGS, help="vary visible overlap between the two rooms")
    parser.add_argument("--delays", nargs="+", type=int, default=(0, 12, 31, 101))
    parser.add_argument("--train-delay", type=int, help="also train through the recurrent signal lifecycle")
    parser.add_argument("--sleep-every", type=int, default=16, help="consolidation interval, 0 disables")
    parser.add_argument("--component-probes", action="store_true",
                        help="also run frozen probes with stable-only and labile-only synaptic drive")
    args = parser.parse_args()
    if args.trials < 1 or args.annex_trials < 0 or min(args.delays) < 0 or args.sleep_every < 0:
        parser.error("use positive practice trials and nonnegative annex trials, delays and sleep interval")
    if args.train_delay is not None and args.train_delay < 0:
        parser.error("training delay must be nonnegative")
    config = Config(exploration="leaky-homeostatic", plasticity="aversive")
    for seed in args.seeds:
        sim = game(seed, config)
        room_cues = args.room_cues or ("distinct" if args.annex_trials else "shared")
        choose = immediate_actions if args.train_delay is None else train_delayed_actions(sim.agents, args.train_delay)
        practice(sim, Random(seed + 1_701), 0, args.trials, sleep_every=args.sleep_every,
                 room_cues=room_cues, choose_actions=choose)
        probe_seed = seed + 10_000
        panels = [(False, sim.agents, "first")]
        if args.annex_trials:
            panels = [(False, deepcopy(sim.agents), "first"), (False, sim.agents, "second"),
                      (True, sim.agents, "second")]
            practice(sim, Random(probe_seed + 9_001), args.trials, args.annex_trials, sleep_every=args.sleep_every,
                     phase="blocked", room_cues=room_cues, choose_actions=choose)
        for annex, agents, phase in panels:
            examples = probe_scenes(probe_seed, 12, annex=annex, room_cues=room_cues)
            mapping = ROTATED if annex else ORIGINAL
            results = delayed_probes(agents, config, examples, probe_seed, args.delays, mapping=mapping)
            if args.component_probes:
                results["synaptic_components"] = {
                    component: delayed_probes(
                        retaining_only(agents, component), config, examples, probe_seed, args.delays, mapping=mapping,
                    )
                    for component in ("stable", "labile")
                }
            print(json.dumps({"seed": seed, "trials": args.trials, "annex_trials": args.annex_trials,
                              "train_delay": args.train_delay,
                              "sleep_every": args.sleep_every, "room_cues": room_cues, "phase": phase,
                              "room": "annex" if annex else "main", **results}), flush=True)


if __name__ == "__main__":
    main()
