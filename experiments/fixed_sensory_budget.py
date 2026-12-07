"""Compare fixed-size hashed sensory channels with the preallocated vocabulary control."""

import argparse
from hashlib import blake2b
from itertools import combinations, product
from json import dumps
from random import Random
from time import perf_counter
import tracemalloc

from brain import SpikingBrain
from experiments.context_fixed_budget import (
    TEST_DETAILS, TRAIN_DETAILS, TRANSFER_DETAILS, TRANSFER_TEST_DETAILS, VOCABULARY,
    frozen, new_brain, score_action, train, weights,
)
from rule_crossing.simulator import GATES


class FixedSensoryBrain(SpikingBrain):
    """Map all raw singleton and pair inputs to a fixed pool of shared receptors."""

    def __init__(self, menus, seed, *, channels=210, **options):
        if isinstance(channels, bool) or not isinstance(channels, int) or channels < 1:
            raise ValueError("channels must be a positive integer")
        self.channels = channels
        super().__init__(menus, seed, **options)
        for index in range(channels):
            self._add_receptor((menus[0], ("fixed-channel", str(index))), menus[0])

    def _encode(self, features, menu, *, grow):
        features = sorted(features)
        receptors = {self.receptors[menu, ()]}
        for key in (*((feature,) for feature in features), *combinations(features, 2)):
            bucket = self._bucket(key)
            receptors.add(self.receptors[menu, ("fixed-channel", str(bucket))])
        return {position for receptor in receptors for position in self._receptor_positions(receptor)}

    def _bucket(self, key):
        payload = dumps(key, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
        return int.from_bytes(blake2b(payload, digest_size=8).digest(), "big") % self.channels


def run(seed, trials, schedule="sequential"):
    if trials < 1:
        raise ValueError("trials must be positive")
    if schedule not in ("sequential", "interleaved"):
        raise ValueError("unknown training schedule")
    results = {}
    for kind in ("vocabulary", "hashed"):
        tracemalloc.start()
        start = perf_counter()
        brain = (new_brain(seed, "off") if kind == "vocabulary" else
                 FixedSensoryBrain((GATES,), seed, plasticity="aversive", exploration="leaky-homeostatic"))
        count = len(brain.lattice.nodes)
        initial = weights(brain)
        before = frozen(brain, "shade", TEST_DETAILS, seed + 200)[0]
        random_rng = Random(seed + 204)
        random_score = sum(score_action(random_rng.choice(GATES), shade, pattern, "shade")
                           for shade, pattern, _ in product(range(2), range(2), TEST_DETAILS))
        rng = Random(seed + 100)
        early = min(64, trials)
        train(brain, rng, "shade", TRAIN_DETAILS, early)
        early_score = frozen(brain, "shade", TEST_DETAILS, seed + 200)[0]
        train(brain, rng, "shade", TRAIN_DETAILS, trials - early)
        trained = frozen(brain, "shade", TEST_DETAILS, seed + 200)[0]
        transfer = frozen(brain, "shade", TRANSFER_TEST_DETAILS, seed + 201)[0]
        train(brain, rng, "shade", TRANSFER_DETAILS, trials)
        if schedule == "sequential":
            train(brain, rng, "shade", TRAIN_DETAILS, trials)
            train(brain, rng, "pattern", TRAIN_DETAILS, trials)
        else:
            for index in range(trials):
                train(brain, rng, "shade", TRAIN_DETAILS, 1)
                train(brain, rng, "pattern", TRAIN_DETAILS, 1)
                if (index + 1) % 8 == 0:
                    brain.sleep()
        retention = frozen(brain, "shade", TEST_DETAILS, seed + 200)[0]
        unfamiliar = frozen(brain, "pattern", TEST_DETAILS, seed + 202)[0]
        train(brain, Random(seed + 300), "reverse", TRAIN_DETAILS, trials)
        reversal = frozen(brain, "reverse", TEST_DETAILS, seed + 203)[0]
        if len(brain.lattice.nodes) != count:
            raise AssertionError("fixed sensory budget grew during the experiment")
        changed = sum(initial[edge] != weight for edge, weight in weights(brain).items())
        elapsed = perf_counter() - start
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        results[kind] = {"nodes": count, "before": before, "random": random_score,
                         "early": early_score, "trained": trained,
                         "transfer": transfer, "retention": retention, "unfamiliar": unfamiliar,
                         "reversal": reversal, "changed": changed, "seconds": round(elapsed, 2),
                         "peak_mib": round(peak / 2**20, 2)}
        if isinstance(brain, FixedSensoryBrain):
            keys = [(feature,) for feature in VOCABULARY] + list(combinations(sorted(VOCABULARY), 2))
            results[kind]["aliased_keys"] = len(keys) - len({brain._bucket(key) for key in keys})
    return {"seed": seed, "trials": trials, "schedule": schedule, "probe_total": 16, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=(17, 29, 47))
    parser.add_argument("--trials", type=int, default=512)
    parser.add_argument("--schedules", nargs="+", choices=("sequential", "interleaved"),
                        default=("sequential", "interleaved"))
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("trials must be positive")
    for seed, schedule in product(args.seeds, args.schedules):
        print(run(seed, args.trials, schedule), flush=True)


if __name__ == "__main__":
    main()
