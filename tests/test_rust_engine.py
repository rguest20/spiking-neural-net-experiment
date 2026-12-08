"""Software regression checks for the Rust brain engine and its research interface."""

import os
import unittest
from random import Random
from unittest.mock import patch

from brain import RustSpikingBrain, create_brain
from brain.diagnostics import size, snapshot
from experiments.engine_regression import MENUS, compare, load_traces, normalise, scenarios

import spikebrain_engine


class RustEngineTest(unittest.TestCase):
    def test_decision_noise_generator_matches_cpython_random(self):
        # Decision noise converts to and from ``random.Random`` state (rng.to_random/from_random).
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

    def test_engine_reproduces_its_recorded_traces(self):
        reference = load_traces()
        fresh = normalise(scenarios(RustSpikingBrain))
        self.assertEqual(set(fresh), set(reference))
        for name, recorded in reference.items():
            with self.subTest(scenario=name):
                self.assertEqual(compare(recorded, fresh[name]), [])

    def test_invalid_options_are_rejected(self):
        cases = ({"systems": ("bogus",)}, {"relay_copies": 0}, {"conjunctions": True},
                 {"associative": True, "recurrent_context": True}, {"plasticity": "value"},
                 {"systems": ("reward",), "novelty_gain": 0.5}, {"memory_release_scope": "local"},
                 {"context_mode": "sideways"}, {"readout_decay": 0.5})
        for options in cases:
            with self.subTest(options=options), self.assertRaises(ValueError):
                RustSpikingBrain(MENUS, 1, **options)

    def test_raw_engine_rejects_invalid_configuration_and_indices(self):
        """The extension boundary reports invalid use as ValueError, never a Rust panic."""
        from brain.engine import resolve_options
        base = resolve_options(MENUS, 1)
        for overrides in ({"menus": []}, {"menus": [0]}, {"relay_copies": 0}, {"plasticity": "bogus"},
                          {"systems": ["reward"], "associative": False},
                          {"associative": True, "systems": ["short-term"], "sensory_memory": 4}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                spikebrain_engine.Engine({**base, **overrides})
        engine = spikebrain_engine.Engine(base)
        for call in (lambda: engine.sense(["x"], 5, True), lambda: engine.choose(["x"], 2, True),
                     lambda: engine.motor_step(9, True), lambda: engine.motors(3),
                     lambda: engine.register_action_group(0), lambda: engine.advance(-1, True),
                     lambda: engine.r_set_continuous(4, True)):
            with self.assertRaises(ValueError):
                call()

    def test_factory_builds_rust_brains(self):
        with patch.dict(os.environ, {"SPIKEBRAIN_ENGINE": ""}):
            self.assertIsInstance(create_brain(MENUS, 1), RustSpikingBrain)
        with self.assertRaises(ValueError):
            create_brain(MENUS, 1, engine="fortran")

    def test_neural_state_is_private_and_views_are_read_only(self):
        brain = RustSpikingBrain(MENUS, 3, systems=("reward",))
        brain.choose(frozenset({"a", "b"}), MENUS[0], learn=True)
        with self.assertRaises(AttributeError):
            brain.lattice
        state = snapshot(brain)
        edge = next(iter(state["links"]))
        state["links"][edge]["weight"] = 99.0
        self.assertNotEqual(brain.snapshot()["links"][edge]["weight"], 99.0)
        self.assertEqual(size(brain), (len(state["nodes"]), len(state["links"])))
        link = brain.research.link(*edge)
        with self.assertRaises(AttributeError):
            link.weight = 1.0
        with self.assertRaises(TypeError):
            brain.sense(frozenset({("not", "a", "string")}), MENUS[0], learn=True)

    def test_decision_noise_state_reproduces_choices(self):
        brain = RustSpikingBrain(MENUS, 4)
        for index in range(10):
            brain.choose(frozenset({f"f{index % 3}"}), MENUS[0], learn=True)
        state = brain.rng.getstate()
        observation = frozenset({"f1"})
        first = [brain.choose(observation, MENUS[0], learn=False) for _ in range(12)]
        brain.rng.setstate(state)
        self.assertEqual([brain.choose(observation, MENUS[0], learn=False) for _ in range(12)], first)

    def test_explicit_interventions_change_only_what_they_name(self):
        brain = RustSpikingBrain(MENUS, 5)
        brain.choose(frozenset({"x"}), MENUS[0], learn=True)
        research = brain.research
        sensor = research.receptor(MENUS[0], ("x",))
        relay = research.relay(sensor)
        motor = research.motors(MENUS[0])[0]
        before = research.link(relay, motor)
        research.set_link(relay, motor, labile=0.3, refresh=True)
        self.assertEqual(research.link(relay, motor).weight, 0.3)
        self.assertEqual(research.link(relay, motor).stable, before.stable)
        self.assertIsNone(research.receptor(MENUS[0], ("unseen",)))
        research.preallocate(("unseen",))
        self.assertIsNotNone(research.receptor(MENUS[1], ("unseen",)))


if __name__ == "__main__":
    unittest.main()
