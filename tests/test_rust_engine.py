"""Software regression checks for the Rust brain engine against the Python reference."""

import os
import unittest
from copy import deepcopy
from random import Random
from unittest.mock import patch

from brain import SpikingBrain, create_brain
from brain.diagnostics import python_snapshot, size, snapshot
from brain.engine import RustSpikingBrain, available
from experiments.engine_parity import CONFIGS, MENUS, apply, compare_state, workload

if available():
    import spikebrain_engine


def run_both(config, seed, steps, operations=None):
    reference = SpikingBrain(MENUS, seed, **CONFIGS[config])
    candidate = RustSpikingBrain(MENUS, seed, **CONFIGS[config])
    last = [None, None]
    for operation in operations if operations is not None else workload(seed, steps):
        last[0] = apply(reference, operation, last[0])
        last[1] = apply(candidate, operation, last[1])
        if operation[0] == "choose" and last[0] != last[1]:
            raise AssertionError(f"{config}: actions diverged ({last[0]!r} != {last[1]!r})")
        if sorted(reference.lattice.spikes) != candidate.spikes():
            raise AssertionError(f"{config}: spikes diverged after {operation[0]}")
    return reference, candidate


@unittest.skipUnless(available(), "spikebrain_engine is not built")
class RustEngineParityTest(unittest.TestCase):
    def assertSameState(self, reference, candidate, tolerance=1e-12):
        comparison = compare_state(python_snapshot(reference), candidate.snapshot())
        self.assertTrue(comparison["structure"], comparison)
        self.assertLessEqual(comparison["max_weight_diff"], tolerance)
        self.assertLessEqual(comparison["max_node_diff"], tolerance)
        self.assertEqual(comparison["counter_diffs"], {})

    def test_random_streams_match_python(self):
        for seed in (0, 17, -3, 17 ^ 0x5E175, 2 ** 40 + 1):
            rng = Random(seed)
            self.assertEqual(spikebrain_engine._random_stream(seed, "random", 700, 0),
                             [rng.random() for _ in range(700)])
            for n in (1, 3, 8, 90):
                rng = Random(seed)
                expected = []
                for _ in range(5):
                    expected += rng.sample(range(n), min(8, n))
                self.assertEqual(spikebrain_engine._random_stream(seed, "sample", 5, n), [float(v) for v in expected])

    def test_lockstep_parity_for_every_configuration(self):
        for config in CONFIGS:
            with self.subTest(config=config):
                reference, candidate = run_both(config, 29, 160)
                self.assertSameState(reference, candidate)

    def test_interventions_match_reference(self):
        operations = list(workload(5, 120))
        cut = len(operations) // 3
        for config, interventions in (("full", ("ablate_sequences", "ablate_associations", "ablate_context")),
                                      ("aversive-competitive-context", ("start_episode", "ablate_context",
                                                                        "reset_action_recency"))):
            with self.subTest(config=config):
                reference, candidate = run_both(config, 5, 0, operations[:cut])
                for name in interventions:
                    getattr(reference, name)()
                    getattr(candidate, name)()
                    reference.cancel_pending_credit()
                    candidate.cancel_pending_credit()
                    self.assertSameState(reference, candidate)
                last = [None, None]
                for operation in operations[cut:]:
                    last[0] = apply(reference, operation, last[0])
                    last[1] = apply(candidate, operation, last[1])
                    self.assertEqual(last[0], last[1])
                self.assertSameState(reference, candidate)

    def test_compact_sleep_retires_and_regrows_like_reference(self):
        operations = list(workload(11, 90))
        reference, candidate = run_both("plain", 11, 0, operations)
        reference.advance(MENUS[0], 50, learn=True)
        candidate.advance(MENUS[0], 50, learn=True)
        options = {"compact": True, "min_idle_ticks": 20, "max_weight": 0.65, "max_channels": 5}
        report = reference.sleep(**options)
        self.assertGreater(report["retired_channels"], 0)
        self.assertEqual(candidate.sleep(**options), report)
        self.assertSameState(reference, candidate)
        last = [None, None]
        for operation in list(workload(12, 40)):
            last[0] = apply(reference, operation, last[0])
            last[1] = apply(candidate, operation, last[1])
            self.assertEqual(last[0], last[1])
        self.assertEqual(size(reference), size(candidate))

    def test_invalid_options_are_rejected_like_reference(self):
        cases = ({"systems": ("bogus",)}, {"relay_copies": 0}, {"conjunctions": True},
                 {"associative": True, "recurrent_context": True}, {"plasticity": "value"},
                 {"systems": ("reward",), "novelty_gain": 0.5}, {"memory_release_scope": "local"},
                 {"context_mode": "sideways"}, {"readout_decay": 0.5})
        for options in cases:
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    SpikingBrain(MENUS, 1, **options)
                with self.assertRaises(ValueError):
                    RustSpikingBrain(MENUS, 1, **options)

    def test_deepcopy_and_reseeded_probes_match_reference(self):
        reference, candidate = run_both("full", 8, 80)
        probes = deepcopy(reference), deepcopy(candidate)
        for probe in probes:
            probe.rng.seed(123)
        for _ in range(25):
            choices = [probe.choose(frozenset({"f1", "f9"}), MENUS[0], learn=True) for probe in probes]
            self.assertEqual(choices[0], choices[1])
        self.assertSameState(*probes)
        # The originals are untouched by learning in their copies.
        self.assertSameState(reference, candidate)
        self.assertNotEqual(candidate.snapshot()["clock"], probes[1].snapshot()["clock"])

    def test_factory_defaults_to_rust_and_honours_explicit_engine(self):
        with patch.dict(os.environ, {"SPIKEBRAIN_ENGINE": ""}):
            self.assertIsInstance(create_brain(MENUS, 1), RustSpikingBrain)
        with patch.dict(os.environ, {"SPIKEBRAIN_ENGINE": "python"}):
            self.assertIsInstance(create_brain(MENUS, 1), SpikingBrain)
            self.assertIsInstance(create_brain(MENUS, 1, engine="rust"), RustSpikingBrain)
        with self.assertRaises(ValueError):
            create_brain(MENUS, 1, engine="fortran")

    def test_neural_state_is_private_and_snapshots_are_copies(self):
        brain = RustSpikingBrain(MENUS, 3, systems=("reward",))
        brain.choose(frozenset({"a", "b"}), MENUS[0], learn=True)
        with self.assertRaises(AttributeError):
            brain.lattice
        state = snapshot(brain)
        edge = next(iter(state["links"]))
        state["links"][edge]["weight"] = 99.0
        self.assertNotEqual(brain.snapshot()["links"][edge]["weight"], 99.0)
        self.assertEqual(size(brain), (len(state["nodes"]), len(state["links"])))
        with self.assertRaises(TypeError):
            brain.sense(frozenset({("not", "a", "string")}), MENUS[0], learn=True)


if __name__ == "__main__":
    unittest.main()
