"""Learn two event lifetimes from reward with the same initial synaptic decay."""

import argparse
import random
from dataclasses import dataclass
from itertools import product
from statistics import mean

from brain import MotorController, SpikingNode
from brain.lattice import Position
from brain.plastic_decay import PlasticDecayLattice
from brain.read_traces import ReadTrace, ReadTraceLattice
from brain.recurrent_readout import RecurrentReadout, wire_recurrent_readout


CUES = ((0, 0), (0, 1))
QUERY, RECALL = (1, 0), (1, 1)
DETECTORS = ((2, 0), (2, 1))
DEFAULT = (3, 0)
MOTORS = ((4, 0), (4, 1))
EXPIRED, TIMELY = range(2)
DEADLINES = (8, 64)
TRAIN_DELAYS = (3, 5, 8, 10, 12, 13, 16, 20, 24, 32, 40, 48, 52, 56, 64, 66, 72, 80, 96, 100, 120)
HELD_OUT_DELAYS = ((4, 6, 7, 9, 11, 14), (28, 46, 60, 68, 76, 108))


@dataclass(frozen=True)
class Trial:
    action: int | None
    recalled: frozenset[Position]
    levels: tuple[float, ...]


@dataclass(frozen=True)
class Probe:
    correct: tuple[int, int]
    recalls: int
    recall_preserved: int
    stale_rejections: int
    new_observations: int


@dataclass(frozen=True)
class Result:
    baseline: Probe
    trained: Probe
    shuffled: Probe
    reversed: Probe
    retrained: Probe
    rates: tuple[float, ...]
    reversed_rates: tuple[float, ...]


def make_brain(
    seed: int, initial_decay: float, *, plastic: bool,
) -> tuple[MotorController, RecurrentReadout, tuple[ReadTrace, ...]]:
    nodes = {cue: SpikingNode(()) for cue in (*CUES, RECALL)}
    nodes[QUERY] = SpikingNode((*DETECTORS, DEFAULT))
    for output in MOTORS:
        nodes[output] = SpikingNode((), threshold=0.2)
    nodes[DEFAULT] = SpikingNode(MOTORS)
    nodes[DEFAULT].forge_link(MOTORS[EXPIRED], 0.5, plastic=False)
    nodes[DEFAULT].forge_link(MOTORS[TIMELY], 0.25, plastic=False)
    nodes[QUERY].forge_link(DEFAULT, 1.0, plastic=False)
    for output in DETECTORS:
        nodes[output] = SpikingNode((MOTORS[TIMELY],), threshold=1.5)
        nodes[output].forge_link(MOTORS[TIMELY], 0.75, plastic=False)
        nodes[QUERY].forge_link(output, 1.0, plastic=False)
    memory = wire_recurrent_readout(nodes, CUES, RECALL)
    traces = tuple(ReadTrace(cue, QUERY, detector, initial_decay)
                   for cue, detector in zip(CUES, DETECTORS, strict=True))
    lattice = (PlasticDecayLattice(nodes, traces, random.Random(seed)) if plastic
               else ReadTraceLattice(nodes, traces))
    controller = MotorController(lattice, MOTORS, random.Random(seed + 1), rate=0.0, continuous=True)
    return controller, memory, traces


def present(
    brain: MotorController, cue: Position, delay: int, *,
    recall: bool = False, observe_again: bool = False,
) -> Trial:
    brain.reset()
    lattice = brain.lattice
    lattice.tick({cue})
    recalled: set[Position] = set()
    for elapsed in range(1, delay):
        stimulus = set()
        if recall and elapsed == delay - 3:
            stimulus.add(RECALL)
        if observe_again and elapsed == delay - 3:
            stimulus.add(cue)
        recalled.update(lattice.tick(stimulus))
    levels = tuple(lattice.traces.values())
    action = brain.act({QUERY}, learning=False)
    return Trial(action, frozenset(recalled), levels)


def schedule(rng: random.Random, episodes: int) -> list[tuple[int, int]]:
    samples = list(product(range(len(CUES)), TRAIN_DELAYS))
    lessons = []
    while len(lessons) < episodes:
        rng.shuffle(samples)
        lessons.extend(samples)
    return lessons[:episodes]


def train(
    brain: MotorController, lanes: tuple[int, int], lessons: list[tuple[int, int]], *,
    scripted_rewards: list[float] | None = None,
) -> list[float]:
    lattice = brain.lattice
    lattice.decay_learning = True
    rewards = []
    for index, (scale, delay) in enumerate(lessons):
        trial = present(brain, CUES[lanes[scale]], delay)
        target = TIMELY if delay <= DEADLINES[scale] else EXPIRED
        reward = 1.0 if trial.action == target else -1.0
        lattice.feedback(reward if scripted_rewards is None else scripted_rewards[index])
        rewards.append(reward)
    lattice.decay_learning = False
    return rewards


def probe(brain: MotorController, memory: RecurrentReadout, lanes: tuple[int, int]) -> Probe:
    hits = []
    recalls = recall_preserved = stale_rejections = new_observations = 0
    for scale, (lane, delays) in enumerate(zip(lanes, HELD_OUT_DELAYS, strict=True)):
        correct = 0
        for delay in delays:
            first = present(brain, CUES[lane], delay)
            target = TIMELY if delay <= DEADLINES[scale] else EXPIRED
            correct += first.action == target
            read = present(brain, CUES[lane], delay, recall=True)
            recalls += read.recalled.intersection(memory.outputs) == {memory.outputs[lane]}
            recall_preserved += first.action == read.action and first.levels == read.levels
            if target == first.action == EXPIRED:
                stale_rejections += 1
                new = present(brain, CUES[lane], delay, observe_again=True)
                new_observations += new.action == TIMELY and new.levels[lane] > first.levels[lane]
        hits.append(correct)
    return Probe((hits[0], hits[1]), recalls, recall_preserved, stale_rejections, new_observations)


def run(seed: int, episodes: int) -> Result:
    rng = random.Random(seed + 3000)
    short_lane = rng.randrange(len(CUES))
    lanes = (short_lane, 1 - short_lane)
    brain, memory, traces = make_brain(seed, 0.95, plastic=True)
    baseline = probe(brain, memory, lanes)
    lessons = schedule(rng, episodes)
    rewards = train(brain, lanes, lessons)
    learned = probe(brain, memory, lanes)
    rates = tuple(brain.lattice.learned_decay(traces[lane]) for lane in lanes)

    # Control: replay the same outcomes within each lane with their timing shuffled.
    control, control_memory, _ = make_brain(seed, 0.95, plastic=True)
    shuffled = rewards.copy()
    shuffle_rng = random.Random(seed + 4000)
    for scale in range(len(lanes)):
        indexes = [index for index, lesson in enumerate(lessons) if lesson[0] == scale]
        outcomes = [rewards[index] for index in indexes]
        shuffle_rng.shuffle(outcomes)
        for index, reward in zip(indexes, outcomes, strict=True):
            shuffled[index] = reward
    train(control, lanes, lessons, scripted_rewards=shuffled)
    shuffled_probe = probe(control, control_memory, lanes)

    reversed_lanes = lanes[::-1]
    before_reversal = probe(brain, memory, reversed_lanes)
    train(brain, reversed_lanes, schedule(rng, episodes))
    after_reversal = probe(brain, memory, reversed_lanes)
    reversed_rates = tuple(brain.lattice.learned_decay(traces[lane]) for lane in reversed_lanes)
    return Result(baseline, learned, shuffled_probe, before_reversal, after_reversal, rates, reversed_rates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=(11, 22, 33))
    parser.add_argument("--episodes", type=int, default=6144, help="reward trials before and after reversal")
    args = parser.parse_args()
    if args.episodes < 0:
        parser.error("episodes must be nonnegative")

    rows = [run(seed, args.episodes) for seed in args.seeds]
    print("| Evaluation | Short window | Long window |")
    print("| --- | ---: | ---: |")
    for decay in (0.80, 0.95, 0.99, 0.997):
        brain, memory, _ = make_brain(0, decay, plastic=False)
        fixed = probe(brain, memory, (0, 1))
        print(f"| Fixed {decay:g} | {fixed.correct[0]}/6 | {fixed.correct[1]}/6 |")
    phases = (
        ("Untrained", (row.baseline for row in rows)),
        ("Trained", (row.trained for row in rows)),
        ("Shuffled reward", (row.shuffled for row in rows)),
        ("Immediately after reversal", (row.reversed for row in rows)),
        ("Retrained", (row.retrained for row in rows)),
    )
    for label, probes in phases:
        scores = tuple(sum(column) for column in zip(*(probe.correct for probe in probes), strict=True))
        print(f"| {label} | {scores[0]}/{6 * len(rows)} | {scores[1]}/{6 * len(rows)} |")
    rates = tuple(mean(column) for column in zip(*(row.rates for row in rows), strict=True))
    reversed_rates = tuple(mean(column) for column in zip(*(row.reversed_rates for row in rows), strict=True))
    print(f"Trained mean decay, short and long: {rates[0]:.5f}, {rates[1]:.5f}")
    print(f"Retrained mean decay, short and long: {reversed_rates[0]:.5f}, {reversed_rates[1]:.5f}")
    print(f"Content readouts after training: {sum(row.trained.recalls for row in rows)}/{12 * len(rows)}")
    print(f"Recall preserved trace and action: {sum(row.trained.recall_preserved for row in rows)}/{12 * len(rows)}")
    print(f"New observations restored timely responses on late probes: "
          f"{sum(row.trained.new_observations for row in rows)}/"
          f"{sum(row.trained.stale_rejections for row in rows)}")


if __name__ == "__main__":
    main()
