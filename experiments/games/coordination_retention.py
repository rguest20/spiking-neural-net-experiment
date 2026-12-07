"""Measure acquisition, drift, interference and reversal of private goal conventions."""

import argparse
import json
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from random import Random

from brain.cooperative import EXPLORATION_MODES, PLASTICITY_MODES

from .playground import ENTRIES, SIGNALS, STATIONS, Channel, Config
from .playground_report import game


AWAKE = (False, False)
PUBLIC = frozenset({"station:lobby", "partner:awake", *(f"{station}:ready" for station in STATIONS)})
ORIGINAL = (0, 1, 2)
ROTATED = (1, 2, 0)
CHANNELS = ("normal", "disconnected", "shuffled", "mute-a", "mute-b")
ROOM_ENCODINGS = ("shared", "marked", "distinct")
PHASES = ("blocked", "interleaved", "reversal")


@dataclass(frozen=True)
class Scene:
    cue: int
    informed: int
    clutter: tuple[frozenset[str], frozenset[str]]
    annex: bool = False
    room_cues: str = "shared"

    def observations(self):
        public = public_marks(self.annex, self.room_cues)
        attention = {f"spotlight:{STATIONS[self.cue]}"}
        return tuple(public | clutter | (attention if i == self.informed else set())
                     for i, clutter in enumerate(self.clutter))


def public_marks(annex, room_cues):
    room = "annex" if annex else "main"
    if room_cues == "distinct":
        return frozenset(f"{mark}:room-{room}" for mark in PUBLIC)
    if annex or room_cues == "marked":
        return PUBLIC | {f"room:{room}"}
    return PUBLIC


def scene(rng, cue, informed, *, heldout=False, annex=False, room_cues="shared"):
    start = 8 if heldout else 0
    clutter = tuple(frozenset(f"clutter:{mark}" for mark in rng.sample(range(start, start + 8), 2))
                    for _ in range(2))
    return Scene(cue, informed, clutter, annex, room_cues)


def immediate_actions(simulator, cues, exchange, informed):
    return tuple(simulator._choose(i, sensed, ENTRIES)[0]
                 for i, sensed in enumerate(simulator._sense(cues, AWAKE)))


def trial(simulator, example, mapping=ORIGINAL, *, choose_actions=immediate_actions):
    for brain in simulator.agents:
        brain.reset_perception()
    cues = example.observations()
    exchange, _, _ = simulator._converse(cues, AWAKE)
    choices = choose_actions(simulator, cues, exchange, example.informed)
    goal = ENTRIES[mapping[example.cue]]
    correct = tuple(action == goal for action in choices)
    reward = 1.0 if all(correct) else -1.0
    for brain, learn in zip(simulator.agents, simulator.plastic, strict=True):
        if learn:
            brain.feedback(reward, terminal=True)
    return correct, exchange


def practice(simulator, rng, start, count, *, sleep_every, phase="original", room_cues="shared",
             choose_actions=immediate_actions):
    """Give a fixed budget on an unchanged, interleaved, or changed environment."""
    for number in range(start, start + count):
        annex = phase == "blocked" or (phase == "interleaved" and number % 4 >= 2)
        mapping = ROTATED if annex or phase == "reversal" else ORIGINAL
        example = scene(rng, rng.randrange(len(STATIONS)), number % 2, annex=annex, room_cues=room_cues)
        trial(simulator, example, mapping, choose_actions=choose_actions)
        if sleep_every and (number + 1) % sleep_every == 0:
            for brain in simulator.agents:
                brain.sleep()


def probe_scenes(seed, repeats, *, annex=False, room_cues="shared"):
    rng = Random(seed)
    return tuple(scene(rng, cue, informed, heldout=True, annex=annex, room_cues=room_cues)
                 for _ in range(repeats) for informed in range(2) for cue in range(len(STATIONS)))


def evaluate(agents, config, examples, seed, *, channel="normal", mapping=ORIGINAL):
    """Freeze copies and match tie-breaking on every probe across policies."""
    sim = game(seed, config, condition=channel, agents=deepcopy(agents), frozen=True)
    results = []
    transcripts = []
    for index, example in enumerate(examples):
        for i, brain in enumerate(sim.agents):
            brain.rng.seed(seed + 2 * index + i)
        correct, transcript = trial(sim, example, mapping)
        results.append(correct)
        transcripts.append(transcript)
    return results, transcripts


def scores(examples, results, reference=None):
    cells = defaultdict(lambda: {"joint": 0, "informed": 0, "listener": 0, "total": 0,
                                "old_correct": 0, "retained": 0})
    for index, (example, outcomes) in enumerate(zip(examples, results, strict=True)):
        cell = cells[f"{'AB'[example.informed]}:{STATIONS[example.cue]}"]
        joint = all(outcomes)
        cell["joint"] += joint
        cell["informed"] += outcomes[example.informed]
        cell["listener"] += outcomes[1 - example.informed]
        cell["total"] += 1
        if reference is not None and all(reference[index]):
            cell["old_correct"] += 1
            cell["retained"] += joint
    return dict(cells)


def replay_partner(brain, agent, example, exchange, *, seed, substitutions=False):
    """Hold a partner's transmitted pulses fixed during a frozen readout probe."""
    brain.rng.seed(seed)
    brain.reset_perception()
    cue = example.observations()[agent]
    emissions = []
    for frame in exchange:
        emissions.append(brain.choose(brain.sensed(cue), SIGNALS, learn=False))
        heard = frame.heard[agent]
        brain.receive_signal(heard.removeprefix("heard:") if heard is not None else None)

    if not substitutions:
        return tuple(emissions)
    # Test every possible final token against the same earlier conversation.
    earlier = tuple(frame.heard[agent] for frame in exchange[:-1])
    actions = []
    rand = brain.rng.getstate()
    for token in (None, "0", "1", "2", "3"):
        brain.rng.setstate(rand)
        brain.reset_perception()
        for pulse in earlier:
            brain.receive_signal(pulse.removeprefix("heard:") if pulse is not None else None)
        brain.receive_signal(token)
        actions.append(brain.choose(brain.sensed(cue), ENTRIES, learn=False))
    return tuple(actions)


def compare_roles(reference, current, examples, transcripts, seed):
    original, recent = deepcopy(reference), deepcopy(current)
    counts = {name: {"sender_exact": 0, "sender_final": 0, "sender_total": 0,
                     "receiver_exact": 0, "receiver_total": 0} for name in "AB"}
    for index, (example, exchange) in enumerate(zip(examples, transcripts, strict=True)):
        for i in range(2):
            sender = i == example.informed
            cell = counts["AB"[i]]
            kwargs = {"seed": seed + 2 * index + i, "substitutions": not sender}
            before = replay_partner(original[i], i, example, exchange, **kwargs)
            after = replay_partner(recent[i], i, example, exchange, **kwargs)
            if sender:
                cell["sender_exact"] += before == after
                cell["sender_final"] += before[-1] == after[-1]
                cell["sender_total"] += 1
            else:
                cell["receiver_exact"] += sum(a == b for a, b in zip(before, after, strict=True))
                cell["receiver_total"] += len(before)
    return counts


def relay_contacts(brain, key):
    receptor = brain.receptors.get(key)
    if receptor is None:
        return {}
    relay, = brain.lattice.nodes[receptor].neighbours
    return brain.lattice.nodes[relay].links


def with_original_inhibition(reference, current):
    """Intervene on frozen copies, leaving the learned excitatory weights intact."""
    restored = deepcopy(current)
    for old, recent in zip(reference, restored, strict=True):
        recent.motor_bias.update(old.motor_bias)
        if not recent.local_homeostasis:
            continue
        for key in recent.receptors:
            old_links = relay_contacts(old, key)
            for target, link in relay_contacts(recent, key).items():
                link.motor_inhibition = old_links[target].motor_inhibition if target in old_links else 0.0
    return restored


def with_original_shared_excitation(reference, current, room_cues):
    """Restore the drive of contacts without a room-specific public mark on frozen copies."""
    room_specific = public_marks(False, room_cues) ^ public_marks(True, room_cues)
    restored = deepcopy(current)
    for old, recent in zip(reference, restored, strict=True):
        for key in recent.receptors:
            if room_specific.isdisjoint(key[1]):
                old_links = relay_contacts(old, key)
                for target, link in relay_contacts(recent, key).items():
                    link.weight = old_links[target].weight if target in old_links else 0.0
    return restored


def probe_checkpoint(reference, current, config, examples, seed, old_results, old_exchange):
    policies = {
        "current": current,
        "old-a": (reference[0], current[1]),
        "old-b": (current[0], reference[1]),
        "old-bias": with_original_inhibition(reference, current),
    }
    results = {}
    for name, agents in policies.items():
        correct, _ = evaluate(agents, config, examples, seed)
        results[name] = scores(examples, correct, old_results)
    for condition in CHANNELS[1:]:
        correct, _ = evaluate(current, config, examples, seed, channel=condition)
        results[condition] = scores(examples, correct, old_results)
    return {"pairs": results, "roles": compare_roles(reference, current, examples, old_exchange, seed)}


def topology_summary(agents):
    return [brain.lattice.topology.summary() if brain.lattice.topology is not None else None
            for brain in agents]


def branches(reference, config, examples, seed, at, budget, sleep_every, old_results, *, room_cues,
             condition="normal", phases=PHASES, diagnose_shared_contacts=False):
    annex = probe_scenes(seed, len(examples) // 6, annex=True, room_cues=room_cues)
    for phase in phases:
        sim = game(seed, config, condition=condition, agents=deepcopy(reference))
        rng = Random(seed + 9_001)
        new_examples = examples if phase == "reversal" else annex
        before, _ = evaluate(reference, config, new_examples, seed, mapping=ROTATED)
        trained = 0
        for checkpoint in sorted({budget // 4 or 1, budget}):
            practice(sim, rng, at + trained, checkpoint - trained, sleep_every=sleep_every, phase=phase,
                     room_cues=room_cues)
            trained = checkpoint
            old, _ = evaluate(sim.agents, config, examples, seed)
            new, _ = evaluate(sim.agents, config, new_examples, seed, mapping=ROTATED)
            new_mute, _ = evaluate(sim.agents, config, new_examples, seed, mapping=ROTATED, channel="disconnected")
            restored_bias = with_original_inhibition(reference, sim.agents)
            restored, _ = evaluate(restored_bias, config, examples, seed)
            measurements = {"phase": phase, "practice": checkpoint, "old": scores(examples, old, old_results),
                            "old_with_original_bias": scores(examples, restored, old_results),
                            "new_before": scores(new_examples, before), "new": scores(new_examples, new),
                            "new_disconnected": scores(new_examples, new_mute)}
            if diagnose_shared_contacts and phase == "blocked":
                conditions = {"restored_shared_excitation": sim.agents, "restored_shared_excitation_and_bias": restored_bias}
                for label, agents in conditions.items():
                    held = with_original_shared_excitation(reference, agents, room_cues)
                    old_held, _ = evaluate(held, config, examples, seed)
                    new_held, _ = evaluate(held, config, new_examples, seed, mapping=ROTATED)
                    measurements[label] = {
                        "old": scores(examples, old_held, old_results), "new": scores(new_examples, new_held),
                    }
            measurements["topology"] = topology_summary(sim.agents)
            yield measurements


def run(seed, config, checkpoints, *, repeats, branches_budget=0, condition="normal", sleep_every=16,
        room_cues="shared", phases=PHASES, diagnose_shared_contacts=False,
        homeostatic_topology=False, topology_grid_weight=0.0,
        topology_afferent_jitter=0.25, topology_projection_weight_scale=1.0,
        topology_projection_growth=True):
    sim = game(seed, config, condition=condition)
    if homeostatic_topology:
        for brain in sim.agents:
            brain.lattice.enable_homeostatic_topology(grid_weight=topology_grid_weight,
                                                       seed=brain.topology_seed,
                                                       afferent_jitter=topology_afferent_jitter,
                                                       projection_weight_scale=topology_projection_weight_scale,
                                                       projection_growth=topology_projection_growth)
    rng = Random(seed + 1_701)
    probe_seed = seed + 10_000
    examples = probe_scenes(probe_seed, repeats, room_cues=room_cues)
    trained = 0
    for checkpoint in checkpoints:
        practice(sim, rng, trained, checkpoint - trained, sleep_every=sleep_every, room_cues=room_cues)
        if trained == 0:
            acquired_at = checkpoint
            reference = deepcopy(sim.agents)
            old_results, old_exchange = evaluate(reference, config, examples, probe_seed)
        trained = checkpoint
        yield {"phase": "original", "practice": checkpoint,
               **probe_checkpoint(reference, sim.agents, config, examples, probe_seed, old_results, old_exchange),
               "topology": topology_summary(sim.agents)}
    if branches_budget:
        yield from branches(reference, config, examples, probe_seed, acquired_at, branches_budget,
                            sleep_every, old_results, room_cues=room_cues, condition=condition, phases=phases,
                            diagnose_shared_contacts=diagnose_shared_contacts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=(17, 29, 47, 59))
    parser.add_argument("--checkpoints", type=int, nargs="+", default=(12_000, 24_000, 48_000))
    parser.add_argument("--exploration", choices=EXPLORATION_MODES, default="homeostatic")
    parser.add_argument("--plasticity", choices=PLASTICITY_MODES, default="aversive")
    parser.add_argument("--credit", choices=("relay", "action"), default="relay")
    parser.add_argument("--condition", choices=("normal", "disconnected"), default="normal")
    parser.add_argument("--branch-trials", type=int, default=0, help="budget for each interference or reversal branch")
    parser.add_argument("--phases", nargs="+", choices=PHASES, default=PHASES,
                        help="interference or reversal branches to run when a branch budget is supplied")
    parser.add_argument("--repeats", type=int, default=12, help="probes per goal and informed partner")
    parser.add_argument("--sleep-every", type=int, default=16, help="isolated simultaneous consolidation interval, 0 disables")
    parser.add_argument("--room-cues", choices=ROOM_ENCODINGS, default="shared",
                        help="vary overlap of the two rooms' visible public cues")
    parser.add_argument("--diagnose-shared-contacts", action="store_true",
                        help="restore the original weights of shared receptors on frozen blocked-branch copies")
    parser.add_argument("--homeostatic-topology", action="store_true",
                        help="compare local sleep-time grid growth and contraction")
    parser.add_argument("--topology-grid-weight", type=float, default=0.0,
                        help="plastic grid-contact weight; zero avoids ungrounded links between indexed cells")
    parser.add_argument("--topology-afferent-jitter", type=float, default=0.25,
                        help="projection input weight variation as a fraction (default: 0.25)")
    parser.add_argument("--topology-projection-weight-scale", type=float, default=1.0,
                        help="copied projection output efficacy scale (default: 1.0)")
    parser.add_argument("--topology-no-projection-growth", action="store_true",
                        help="disable 4D/5D projection creation as a controlled ablation")
    args = parser.parse_args()
    if (min(*args.checkpoints, args.repeats) < 1 or args.branch_trials < 0 or args.sleep_every < 0
            or not 0 <= args.topology_grid_weight < 1
            or not 0 <= args.topology_afferent_jitter < 1
            or not 0 < args.topology_projection_weight_scale <= 1):
        parser.error("use positive checkpoints and repeats and valid nonnegative topology weights/scales")
    checkpoints = tuple(sorted(set(args.checkpoints)))
    config = Config(exploration=args.exploration, plasticity=args.plasticity, credit=args.credit)
    for seed in args.seeds:
        for result in run(seed, config, checkpoints, repeats=args.repeats, branches_budget=args.branch_trials,
                          condition=args.condition, sleep_every=args.sleep_every, room_cues=args.room_cues,
                          phases=tuple(dict.fromkeys(args.phases)),
                          diagnose_shared_contacts=args.diagnose_shared_contacts,
                          homeostatic_topology=args.homeostatic_topology,
                          topology_grid_weight=args.topology_grid_weight,
                          topology_afferent_jitter=args.topology_afferent_jitter,
                          topology_projection_weight_scale=args.topology_projection_weight_scale,
                          topology_projection_growth=not args.topology_no_projection_growth):
            print(json.dumps({"seed": seed, "exploration": args.exploration, "plasticity": args.plasticity,
                              "credit": args.credit, "condition": args.condition, "room_cues": args.room_cues,
                              "homeostatic_topology": args.homeostatic_topology,
                              "topology_grid_weight": args.topology_grid_weight,
                              "topology_afferent_jitter": args.topology_afferent_jitter,
                              "topology_projection_weight_scale": args.topology_projection_weight_scale,
                              "topology_projection_growth": not args.topology_no_projection_growth,
                              **result}), flush=True)


if __name__ == "__main__":
    main()
