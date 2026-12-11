"""Software regression checks for the Rust brain engine and its research interface."""

import os
from copy import deepcopy
from pathlib import Path
import tempfile
import tomllib
import unittest
from random import Random
from unittest.mock import patch

from brain import RustSpikingBrain, create_brain
from brain.diagnostics import size, snapshot
from brain.engine import resolve_options
from brain.options import (INTEGRATED_DEFAULT, INTEGRATED_OPTIONS, INTEGRATED_PREVIOUS_OPTIONS,
                           PREVIOUS_DEFAULTS, STABILITY_PREVIOUS, load_config)
from experiments.engine_regression import MENUS, compare, load_traces, normalise, scenarios
from experiments.game_retention import CONDITIONS
from experiments.knowledge_stability import FULL

import spikebrain_engine


class RustEngineTest(unittest.TestCase):
    def test_endogenous_boundary_counter_is_exposed_in_research_views(self):
        brain = RustSpikingBrain(MENUS, 7, **load_config("autonomous_continuous"))
        self.assertEqual(brain.counters()["endogenous_boundaries"], 0)
        self.assertEqual(brain._native.r_brain()["endogenous_boundaries"], 0)
        self.assertIn("endogenous_peak_drop_boundaries", brain.counters())
        self.assertIn("endogenous_consecutive_omission_boundaries", brain.counters())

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

    def test_legacy_trace_comparison_only_accepts_inert_added_conflict_cells(self):
        state = {"clock": 0, "spikes": [], "eligibility": [], "nodes": [], "links": [], "counters": {}}
        reference = {"actions": [], "spikes": [], "state": state}
        candidate = deepcopy(reference)
        position = [-14, 0]
        monitor = {"kind": "conflict", "inhibitory": False, "threshold": 1.0,
                   "potential": 0.0, "refractory": 0, "adaptation": 0.0, "action_recency": 0.0}
        candidate["state"]["nodes"].append([position, monitor])
        self.assertEqual(compare(reference, candidate), [])
        for field in ("potential", "refractory", "adaptation", "threshold"):
            altered = deepcopy(candidate)
            altered["state"]["nodes"][0][1][field] += 1
            self.assertTrue(compare(reference, altered), field)
        connected = deepcopy(candidate)
        connected["state"]["links"].append([position, [1, 0], {}])
        self.assertTrue(compare(reference, connected))
        fired = deepcopy(candidate)
        fired["state"]["spikes"].append(position)
        self.assertTrue(compare(reference, fired))

    def test_invalid_options_are_rejected(self):
        cases = ({"systems": ("bogus",)}, {"relay_copies": 0}, {"conjunctions": True},
                 {"associative": True, "recurrent_context": True}, {"plasticity": "value"},
                 {"systems": ("reward",), "novelty_gain": 0.5}, {"memory_release_scope": "local"},
                 {"context_mode": "sideways"}, {"readout_decay": 0.5}, {"tonic_motor_drive": 1},
                 {"spiking_vte": True, "vte_lookahead": False}, {"spiking_vte": "yes"},
                 {"vte_rollout_depth": 0}, {"vte_rollout_depth": 13}, {"vte_rollout_depth": True})
        for options in cases:
            with self.subTest(options=options), self.assertRaises(ValueError):
                RustSpikingBrain(MENUS, 1, **options)

    def test_theta_sweep_options_validate_and_round_trip(self):
        for value in (0, 13, -1, True, 1.5):
            with self.subTest(depth=value), self.assertRaises(ValueError):
                RustSpikingBrain(MENUS, 1, vte_max_depth=value)
        for value in (1, 6, 12):
            config = resolve_options(MENUS, 1, vte_max_depth=value)
            self.assertEqual(config["vte_max_depth"], value)
        for value in (1, "yes", None):
            with self.subTest(reset=value), self.assertRaises(ValueError):
                RustSpikingBrain(MENUS, 1, failed_action_clear_on_reward=value)
        with self.assertRaises(ValueError):
            RustSpikingBrain(MENUS, 1, failed_action_clear_on_reward=True)
        brain = RustSpikingBrain(MENUS, 29, **load_config("vte_referee"))
        config = tomllib.loads(brain.config_toml())
        self.assertEqual(config["vte_max_depth"], 6)
        self.assertEqual(config["failed_action_decay"], 0.985)
        self.assertTrue(config["failed_action_clear_on_reward"])

    def test_vte_stall_uncertainty_is_opt_in_boolean_and_round_trips(self):
        self.assertIs(resolve_options(MENUS, 29)["vte_stall_uncertainty"], False)
        for value in (1, "yes", None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                RustSpikingBrain(MENUS, 29, vte_stall_uncertainty=value)
        config = tomllib.loads(RustSpikingBrain(
            MENUS, 29, vte_stall_uncertainty=True,
        ).config_toml())
        self.assertIs(config["vte_stall_uncertainty"], True)

    def test_vte_rollout_depth_defaults_to_one_and_round_trips(self):
        defaults = resolve_options(MENUS, 29)
        self.assertEqual(defaults["vte_rollout_depth"], 1)
        for depth in (1, 2, 6):
            parsed = tomllib.loads(RustSpikingBrain(MENUS, 29, vte_rollout_depth=depth).config_toml())
            self.assertEqual(parsed["vte_rollout_depth"], depth)

    def test_dendritic_competence_threshold_defaults_validates_and_round_trips(self):
        self.assertEqual(resolve_options(MENUS, 29)["dendritic_competence_threshold"], 0.0)
        for value in (-0.01, 1.01, float("nan"), "bad"):
            with self.subTest(threshold=value), self.assertRaises(ValueError):
                RustSpikingBrain(MENUS, 29, dendritic_competence_threshold=value)
        parsed = tomllib.loads(RustSpikingBrain(
            MENUS, 29, systems=FULL, associative=True, dendritic_branches=2,
            dendritic_competence_threshold=0.20,
        ).config_toml())
        self.assertEqual(parsed["dendritic_competence_threshold"], 0.20)

    def test_dendritic_require_volatility_defaults_validates_and_round_trips(self):
        self.assertIs(resolve_options(MENUS, 29)["dendritic_require_volatility"], False)
        with self.assertRaises(ValueError):
            RustSpikingBrain(MENUS, 29, dendritic_require_volatility=1)
        parsed = tomllib.loads(RustSpikingBrain(
            MENUS, 29, systems=FULL, associative=True, dendritic_branches=3,
            dendritic_competence_threshold=0.20, dendritic_require_volatility=True,
        ).config_toml())
        self.assertIs(parsed["dendritic_require_volatility"], True)

    def test_dendritic_brain_matches_single_branch_until_its_first_regime_shift(self):
        from experiments import seasonal_foraging
        from experiments.generalization_tournament import resolve_candidate

        def run(candidate):
            _, preset, overrides = resolve_candidate(candidate)
            brain = create_brain((seasonal_foraging.MENU,), 17, **load_config(preset, overrides))
            actions, choose = [], type(brain).choose

            def recording_choose(self, features, menu, *, learn):
                actions.append((choose(self, features, menu, learn=learn), learn))
                return actions[-1][0]

            # Five 60-day seasons of cued foraging (with frozen probes); vol_dendritic_3 first shifts in season 6.
            with patch.object(type(brain), "choose", recording_choose):
                report = seasonal_foraging.run(17, brain=brain, seasons=5, cue_reliability=0.8)
            counters = brain.counters()
            return brain, actions, report, counters, brain._native.r_nodes()

        _, control_actions, control_report, control_counters, control_nodes = run("single_branch_62")
        branched, actions, report, counters, nodes = run("vol_dendritic_3")
        self.assertEqual(branched.research.reward["regime_belief"], [1.0, 0.0, 0.0])
        self.assertEqual(len(actions), 5 * (60 + 24))
        self.assertEqual(actions, control_actions)
        self.assertEqual(report["net"], control_report["net"])
        self.assertEqual(report["seasons"], control_report["seasons"])
        self.assertEqual(counters, control_counters)
        self.assertEqual(nodes, control_nodes, "weights must be bit-identical before any regime shift")

    def test_vte_referee_is_default_for_associative_reward_prediction_brains(self):
        defaults = resolve_options(MENUS, 29, systems=FULL, associative=True)
        referee = load_config("vte_referee")
        for key in ("vte_lookahead", "vte_max_depth", "vte_value_gain", "vte_change_gain",
                    "forward_model_rate", "vte_habit_attenuation", "vte_rollout_depth", "failed_action_decay",
                    "failed_action_clear_on_reward"):
            self.assertEqual(defaults[key], referee[key], key)
        self.assertFalse(defaults["spiking_vte"], "the implicit constructor remains on the legacy control")
        self.assertTrue(referee["spiking_vte"], "the named promoted preset enables dendritic VTE")

        reward_only = resolve_options(MENUS, 29, systems=("reward",), associative=True)
        self.assertFalse(reward_only["vte_lookahead"])
        self.assertEqual(reward_only["failed_action_decay"], 0.90)
        self.assertFalse(reward_only["failed_action_clear_on_reward"])

        explicit_off = resolve_options(MENUS, 29, systems=FULL, associative=True,
                                       vte_lookahead=False, failed_action_decay=0.90,
                                       failed_action_clear_on_reward=False)
        self.assertFalse(explicit_off["vte_lookahead"])
        self.assertEqual(explicit_off["failed_action_decay"], 0.90)

    def test_cue_replay_options_validate_and_round_trip(self):
        for value in (0, 17, True):
            with self.subTest(ticks=value), self.assertRaises(ValueError):
                RustSpikingBrain(MENUS, 1, cue_replay_ticks=value)
        for value in (0, -1, True):
            with self.subTest(cooldown=value), self.assertRaises(ValueError):
                RustSpikingBrain(MENUS, 1, cue_replay_cooldown=value)
        for value in (-0.1, float("nan"), "bad"):
            with self.subTest(stabilization=value), self.assertRaises(ValueError):
                RustSpikingBrain(MENUS, 1, cue_replay_stabilization=value)
        for value in (-0.1, float("nan"), "bad"):
            with self.subTest(omission_threshold=value), self.assertRaises(ValueError):
                RustSpikingBrain(MENUS, 1, endogenous_omission_threshold=value)
        for value in (-0.1, float("nan"), "bad"):
            with self.subTest(peak_drop_threshold=value), self.assertRaises(ValueError):
                RustSpikingBrain(MENUS, 1, endogenous_peak_drop_threshold=value)
        for value in (-1, 1.5, True, 2**32):
            with self.subTest(consecutive_omissions=value), self.assertRaises(ValueError):
                RustSpikingBrain(MENUS, 1, endogenous_consecutive_omissions=value)
        with self.assertRaises(ValueError):
            RustSpikingBrain(MENUS, 1, cue_triggered_replay=True)
        config = resolve_options(MENUS, 1, systems=FULL, associative=True,
                                 cue_triggered_replay=True)
        self.assertEqual(config["cue_replay_ticks"], 4)
        brain = RustSpikingBrain(MENUS, 29, **load_config("cue_replay"))
        self.assertTrue(tomllib.loads(brain.config_toml())["cue_triggered_replay"])

    def test_raw_engine_rejects_invalid_configuration_and_indices(self):
        """The extension boundary reports invalid use as ValueError, never a Rust panic."""
        base = resolve_options(MENUS, 1)
        for overrides in ({"menus": []}, {"menus": [0]}, {"relay_copies": 0}, {"plasticity": "bogus"},
                          {"endogenous_omission_threshold": -0.1},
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

    def test_toml_presets_match_legacy_python_construction(self):
        configs = Path(__file__).resolve().parents[1] / "configs"
        pre_spiking = {**INTEGRATED_DEFAULT, "spiking_vte": False,
                       "ignore_terminal_flag": False, "endogenous_omission_threshold": 0.0,
                       "endogenous_consecutive_omissions": 0}
        pre_spiking["vte_rollout_depth"] = 1
        pre_spiking.update(dendritic_branches=1, dendritic_competence_threshold=0.0,
                           dendritic_require_volatility=False)
        pre_spiking["vte_stall_uncertainty"] = False
        pre_spiking["endogenous_omissions_require_same_action"] = False
        cases = {
            "baseline": {"systems": ("reward",), **PREVIOUS_DEFAULTS},
            "integrated_previous": {"systems": FULL, **INTEGRATED_PREVIOUS_OPTIONS},
            "integrated_default": {**INTEGRATED_DEFAULT},
            "autonomous_continuous": {**INTEGRATED_DEFAULT, "ignore_terminal_flag": True,
                                      "endogenous_omission_threshold": 0.15},
            "spiking_vte": {**pre_spiking, "spiking_vte": True},
            "vte_referee": {**INTEGRATED_DEFAULT, "vte_lookahead": True, "spiking_vte": True, "vte_value_gain": 1.0,
                            "vte_change_gain": 0.5, "forward_model_rate": 0.15, "vte_habit_attenuation": 0.7,
                            "vte_max_depth": 6, "failed_action_decay": 0.985, "failed_action_clear_on_reward": True,
                            "reward_td": True, "td_discount": 1.0},
            "cue_replay": {**pre_spiking, "exploration": "standard", "tonic_motor_drive": False,
                           "reward_td": False, "vte_lookahead": True, "vte_value_gain": 1.0,
                           "vte_change_gain": 0.5, "forward_model_rate": 0.15, "vte_habit_attenuation": 0.7,
                           "vte_max_depth": 6, "failed_action_decay": 0.985,
                           "failed_action_clear_on_reward": True, "cue_triggered_replay": True,
                           "cue_replay_ticks": 4, "cue_replay_cooldown": 16, "cue_replay_stabilization": 0.002},
            "subgoal_referee": {**pre_spiking, "exploration": "standard", "tonic_motor_drive": False,
                                 "subgoal_dopamine_gain": 0.35},
            "vte_referee_td": {**pre_spiking, "exploration": "standard"},
            "td_brake_no_vte": {**pre_spiking, "exploration": "standard", "tonic_motor_drive": False,
                                "vte_lookahead": False, "vte_habit_attenuation": 0.0},
            "biological_64": {"systems": FULL, **STABILITY_PREVIOUS, **CONDITIONS["full-biological-64"]},
            "dungeon_brake_3_5": {"systems": FULL, **STABILITY_PREVIOUS, **CONDITIONS["d2-nogo-brake-3.5"]},
            "vte_lookahead": {"systems": FULL, **STABILITY_PREVIOUS, **CONDITIONS["full-biological-64"],
                              "vte_lookahead": True, "vte_value_gain": 2.0, "vte_change_gain": 1.2,
                              "forward_model_rate": 0.15},
            "vte_brake": {"systems": FULL, **STABILITY_PREVIOUS, **CONDITIONS["d2-nogo-brake-3.5"],
                          "vte_lookahead": True, "vte_value_gain": 2.0, "vte_change_gain": 1.2,
                          "forward_model_rate": 0.15},
        }
        for preset, options in cases.items():
            with self.subTest(preset=preset):
                expected = RustSpikingBrain(MENUS, 29, **options).config_toml()
                self.assertEqual(RustSpikingBrain(MENUS, 29, **load_config(preset)).config_toml(), expected)
                native = spikebrain_engine.Engine.from_toml(str(configs / f"{preset}.toml"),
                                                            {"seed": 29, "menus": list(map(len, MENUS))})
                self.assertEqual(native.config_toml(), expected)

    def test_reward_enabled_brains_default_to_the_vte_referee_options(self):
        promoted = RustSpikingBrain(MENUS, 29, associative=True, systems=FULL).config_toml()
        # The named presets are promoted independently; the implicit constructor
        # continues to use the unchanged INTEGRATED_OPTIONS fallback.
        self.assertTrue(tomllib.loads(
            RustSpikingBrain(MENUS, 29, **load_config("vte_referee")).config_toml())["reward_td"])
        implicit_options = {**INTEGRATED_DEFAULT, "spiking_vte": False, "reward_td": False,
                            "vte_stall_uncertainty": False,
                            "ignore_terminal_flag": False, "endogenous_omission_threshold": 0.0,
                            "endogenous_consecutive_omissions": 0,
                            "exploration": "standard", "tonic_motor_drive": False,
                            "dendritic_branches": 1, "dendritic_competence_threshold": 0.0,
                            "dendritic_require_volatility": False}
        self.assertEqual(promoted, RustSpikingBrain(MENUS, 29, **implicit_options).config_toml())
        self.assertEqual(INTEGRATED_OPTIONS["failed_action_brake"], 3.5)
        # The named integrated preset is frozen and remains suitable as a comparison arm.
        integrated = RustSpikingBrain(MENUS, 29, **load_config("integrated_default")).config_toml()
        integrated_expected = RustSpikingBrain(MENUS, 29, **INTEGRATED_DEFAULT).config_toml()
        self.assertEqual(integrated, integrated_expected)
        self.assertEqual(tomllib.loads(integrated)["dendritic_branches"], 3, "#80 is promoted into the presets")
        self.assertEqual(tomllib.loads(promoted)["dendritic_branches"], 1, "the implicit constructor is unchanged")
        previous = RustSpikingBrain(MENUS, 29, associative=True, systems=FULL, **INTEGRATED_PREVIOUS_OPTIONS)
        self.assertEqual(previous.config_toml(),
                         RustSpikingBrain(MENUS, 29, **load_config("integrated_previous")).config_toml())
        # Without reward, every omitted option keeps its previous (disabled) value.
        self.assertEqual(RustSpikingBrain(MENUS, 29, systems=("short-term",)).config_toml(),
                         RustSpikingBrain(MENUS, 29, systems=("short-term",), **PREVIOUS_DEFAULTS).config_toml())
        # Explicit choices that the promoted gates would invalidate keep those gates off.
        asymmetric = tomllib.loads(RustSpikingBrain(MENUS, 29, systems=FULL, synaptic_asymmetry=True).config_toml())
        self.assertEqual((asymmetric["temporal_context"], asymmetric["uncertainty_pause"],
                          asymmetric["context_gated_plasticity"], asymmetric["synaptic_inertia"]),
                         (False, False, False, 64.0))
        no_context = tomllib.loads(RustSpikingBrain(MENUS, 29, systems=FULL, temporal_context=False).config_toml())
        self.assertFalse(no_context["context_gated_plasticity"])
        self.assertTrue(no_context["uncertainty_pause"])

    def test_toml_file_overrides_and_resolved_snapshot_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "custom.toml"
            path.write_text("associative = true\n[probe]\nticks = 8\n", encoding="utf-8")
            options = load_config(str(path), {"probe.ticks": 12, "failed_action_brake": 3.5})
            self.assertEqual(options, {"associative": True, "probe": {"ticks": 12}, "failed_action_brake": 3.5})
            with self.assertRaisesRegex(ValueError, "not a table"):
                load_config(str(path), {"associative.enabled": False})

            path.write_text("reward_pairing_decay = 0.2\n", encoding="utf-8")
            overrides = {"seed": 2**100, "reward_pairing_decay": None}
            engine = spikebrain_engine.Engine.from_toml(str(path), overrides)
            resolved = engine.config_toml()
            self.assertEqual(tomllib.loads(resolved)["seed"], str(overrides["seed"]))
            path.write_text(resolved, encoding="utf-8")
            self.assertEqual(spikebrain_engine.Engine.from_toml(str(path)).config_toml(), resolved)
            self.assertIsNone(load_config(str(path))["reward_pairing_decay"])
            with self.assertRaisesRegex(ValueError, "unknown engine option"):
                spikebrain_engine.Engine.from_toml(str(path), {"typo": True})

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
