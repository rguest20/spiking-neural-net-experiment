import json
import unittest
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from brain import RustSpikingBrain
from experiments.games import demonstrations
from experiments import observed_lifetime as observed_lifetime_module
from experiments.games.demonstrations import (
    COURTYARD, DUNGEON_DEMOS, GATE_ACTIONS, GET_KEY, HALLWAY, OPEN_VAULT, PROBES,
    frozen_dungeon_shared,
    play_dungeon_observation_shared, play_foraging_observation_shared,
    play_inspection_observation_shared, play_three_gates_shared,
)
from experiments.fixed_sensory_budget import FixedSensoryBrain
from experiments.games.dungeon import ACTIONS as DUNGEON_ACTIONS
from experiments.games.diagnostics import decision_trace
from experiments.games.foraging import FORAGE_ACTIONS
from experiments.games.inspection import INSPECTION_ACTIONS, KEYS, VIEWS, PlaqueWorld, shared_visit
from experiments.observation_transfer import run as observation_transfer
from experiments.observed_lifetime import run as observed_lifetime


class DungeonDemonstrationTest(unittest.TestCase):
    def test_demonstration_cli_uses_shared_brain(self):
        with patch.object(demonstrations, "run_dungeon_shared", return_value=["neural"]) as neural, \
                patch("sys.stdout", new_callable=StringIO) as output:
            with patch("sys.argv", ["demonstrations", "dungeon", "--seeds", "17"]):
                demonstrations.main()
        neural.assert_called_once_with(17, False)
        self.assertIn("neural", output.getvalue())

    def test_shared_observer_uses_sensory_experience_without_motor_credit(self):
        prior = ("earlier:left", "earlier:right")
        brain = FixedSensoryBrain((prior, GATE_ACTIONS), 17, channels=199, plasticity="aversive")
        cells = tuple(brain.research.nodes)
        reward_updates = brain.reward_updates
        with patch.object(brain, "sense", wraps=brain.sense) as sense:
            result = play_three_gates_shared(19, brain=brain, coverage=2, repeats=3)
        self.assertEqual(tuple(brain.research.nodes), cells)
        self.assertEqual(result["nodes_before"], result["nodes_after"])
        self.assertEqual(result["lessons"], 9)
        self.assertEqual(brain.reward_updates, reward_updates)
        self.assertEqual(sense.call_count, 18)
        sensations = [call.args[0] for call in sense.call_args_list]
        self.assertTrue(any("observed_action:" in feature for sample in sensations for feature in sample))
        self.assertTrue(any("observed_outcome:rejected" in sample for sample in sensations))
        self.assertEqual(result["after"]["trials"], 3 * PROBES)

    def test_default_demo_uses_spiking_brain_and_reuses_its_lattice(self):
        created = []

        class TrackingBrain(RustSpikingBrain):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.sensed_networks = []
                created.append(self)

            def sense(self, features, menu, *, learn):
                self.sensed_networks.append((self.research.clock, frozenset(self.research.nodes)))
                return super().sense(features, menu, learn=learn)

        with patch.object(demonstrations, "create_brain", TrackingBrain):
            play_foraging_observation_shared(19, repeats=1)

        brain = created[0]
        self.assertIsInstance(brain, RustSpikingBrain)
        self.assertTrue(brain.sensed_networks)
        # One persistent network: its clock never restarts and no cell is ever replaced.
        clocks = [clock for clock, _ in brain.sensed_networks]
        self.assertEqual(clocks, sorted(clocks))
        final = frozenset(brain.research.nodes)
        self.assertTrue(all(cells <= final for _, cells in brain.sensed_networks))
        self.assertEqual(brain.reward_updates, 0)
        self.assertTrue(any(
            node.self_recurrence is not None and node.self_recurrence in node.links
            for node in brain.research.nodes.values()
        ))

    def test_frozen_dungeon_probe_does_not_change_brain_state(self):
        class ProbeTrackingBrain(RustSpikingBrain):
            learn_modes = []

            def choose(self, *args, **kwargs):
                self.__class__.learn_modes.append(kwargs.get("learn"))
                return super().choose(*args, **kwargs)

        brain = ProbeTrackingBrain((DUNGEON_ACTIONS,), 17)
        brain.sense(frozenset({"room:hallway", "scent:iron"}), DUNGEON_ACTIONS, learn=True)

        def state():
            return (
                tuple(brain.research.nodes),
                tuple((source, target, link.weight)
                      for source, node in brain.research.nodes.items()
                      for target, link in node.links.items()),
                tuple(sorted(brain.research.state.receptors.items())),
                brain.rng.getstate(),
            )

        before = state()
        result = frozen_dungeon_shared(brain, COURTYARD, 29)
        self.assertEqual(result["timeout"] + result["treasure"] + result["quiet"], result["trials"])
        self.assertTrue(ProbeTrackingBrain.learn_modes)
        self.assertEqual(set(ProbeTrackingBrain.learn_modes), {False})
        self.assertEqual(state(), before)

    def test_shared_demonstration_validates_coverage_and_compares_random(self):
        result = play_three_gates_shared(17, coverage=0, repeats=1)
        self.assertEqual(result["before"], result["after"])
        self.assertEqual(result["random"]["trials"], 3 * PROBES)
        with self.assertRaises(ValueError):
            play_three_gates_shared(17, coverage=3)

    def test_shared_dungeon_observes_clips_without_training_actions(self):
        brain = FixedSensoryBrain((DUNGEON_ACTIONS,), 17, channels=199, plasticity="aversive")
        cells = tuple(brain.research.nodes)
        reward_updates = brain.reward_updates
        with patch.object(brain, "sense", wraps=brain.sense) as sense:
            result = play_dungeon_observation_shared(19, DUNGEON_DEMOS["Full route"], brain=brain, repeats=2)
        self.assertEqual(tuple(brain.research.nodes), cells)
        self.assertEqual(brain.reward_updates, reward_updates)
        self.assertEqual(result["observed_actions"], 12)
        self.assertEqual(sense.call_count, 24)
        self.assertEqual(result["successful_clips"], 2)
        self.assertEqual(result["nodes_before"], result["nodes_after"])
        self.assertEqual(result["after"]["courtyard"]["trials"], PROBES)
        self.assertEqual(result["random"]["hallway"]["trials"], PROBES)

    def test_incomplete_dungeon_demonstration_has_no_terminal_success(self):
        records = []
        result = play_dungeon_observation_shared(17, ((COURTYARD, GET_KEY),), repeats=1,
                                                diagnostics=records.append)
        self.assertEqual(result["successful_clips"], 0)
        self.assertNotEqual(records[0]["terminal_outcome"], "treasure")
        self.assertEqual(records[0]["sensory_observations"], 2 * len(records[0]["steps"]))
        self.assertTrue(all("action_sensation" in step and "outcome_sensation" in step
                            for step in records[0]["steps"]))
        with self.assertRaises(ValueError):
            play_dungeon_observation_shared(17, (), repeats=0)

    def test_decision_trace_reads_actual_motor_drives(self):
        brain = FixedSensoryBrain((DUNGEON_ACTIONS,), 17, channels=199)
        cue = frozenset({"room:hallway"})
        action = brain.choose(cue, DUNGEON_ACTIONS, learn=False)
        trace = decision_trace(brain, DUNGEON_ACTIONS, cue, action, random_policy=False)
        motors = brain.research.motors(DUNGEON_ACTIONS)
        last_drive = brain.research.lattice.last_drive
        self.assertEqual(trace["net_motor_drive"], {
            name: last_drive.get(motor, 0.0)
            for name, motor in zip(DUNGEON_ACTIONS, motors, strict=True)
        })
        self.assertNotIn("net_motor_drive", decision_trace(
            brain, DUNGEON_ACTIONS, cue, action, random_policy=True))

    def test_shared_foraging_observes_only_revealed_meal_outcomes(self):
        brain = FixedSensoryBrain((FORAGE_ACTIONS,), 17, channels=199, plasticity="aversive")
        reward_updates = brain.reward_updates
        with patch.object(brain, "sense", wraps=brain.sense) as sense:
            result = play_foraging_observation_shared(19, biased=True, brain=brain, repeats=4)
        self.assertEqual(brain.reward_updates, reward_updates)
        self.assertEqual(result["demonstrations"], 12)
        self.assertEqual(sense.call_count, 2 * result["demonstrations"])
        sensations = [call.args[0] for call in sense.call_args_list]
        self.assertTrue(any("observed_action:ignore" in sample for sample in sensations))
        self.assertTrue(any("observed_action:eat" in sample for sample in sensations))
        self.assertTrue(any("observed_outcome:ignored" in sample for sample in sensations))
        self.assertEqual(result["nodes_before"], result["nodes_after"])
        self.assertEqual(sum(result["after"].values()), 144)
        with self.assertRaises(ValueError):
            play_foraging_observation_shared(19, repeats=0)

    def test_shared_inspection_presents_actions_and_outcomes_without_reward(self):
        brain = FixedSensoryBrain((INSPECTION_ACTIONS, KEYS), 17, channels=199, plasticity="aversive")
        reward_updates = brain.reward_updates
        with patch.object(brain, "sense", wraps=brain.sense) as sense:
            result = play_inspection_observation_shared(19, brain=brain, repetitions=2)
        self.assertEqual(brain.reward_updates, reward_updates)
        self.assertEqual(result["demonstrations"], 16)
        self.assertEqual(sense.call_count, 2 * result["demonstrations"] + result["looked"])
        self.assertEqual(result["nodes_before"], result["nodes_after"])
        self.assertEqual(result["after"]["agreeing_trials"], 32)
        self.assertEqual(result["after"]["conflicting_trials"], 32)
        with self.assertRaises(ValueError):
            play_inspection_observation_shared(19, repetitions=0)

    def test_sigil_ablation_applies_to_both_inspection_frames(self):
        world = PlaqueWorld(17)
        visit = world.visits(1, (False,))[0]
        brain = FixedSensoryBrain((INSPECTION_ACTIONS, KEYS), 17, channels=199)
        with patch.object(brain, "choose", side_effect=[VIEWS[0], KEYS[0]]) as choose:
            shared_visit(world, brain, visit, learn=False, ablate_sigil=True)
        self.assertEqual(choose.call_count, 2)
        self.assertTrue(all(call.args[0].isdisjoint(world.sigil[visit.door]) for call in choose.call_args_list))

    def test_observed_lifetime_keeps_one_growing_brain_across_games(self):
        result = observed_lifetime(17, "off", "dungeon-first", foraging_repeats=1,
                                   dungeon_repeats=1, inspection_repetitions=1)
        self.assertGreater(result["nodes"], result["initial_nodes"])
        self.assertEqual(tuple(result["snapshots"]), ("before", "dungeon", "foraging", "inspection"))
        self.assertEqual(result["training"]["foraging"]["demonstrations"], 3)
        self.assertEqual(result["training"]["inspection"]["demonstrations"], 8)
        self.assertEqual(result["snapshots"]["inspection"]["dungeon_courtyard"]["trials"], PROBES)
        with self.assertRaises(ValueError):
            observed_lifetime(17, "off", "invalid")

    def test_lifetime_diagnostics_preserve_frozen_results_and_explain_outcomes(self):
        options = dict(foraging_repeats=1, dungeon_repeats=1, inspection_repetitions=1)
        records = []
        logged = observed_lifetime(17, "off", "dungeon-first", diagnostics=records.append, **options)
        plain = observed_lifetime(17, "off", "dungeon-first", **options)
        for key in ("training", "snapshots", "changed_weights", "nodes"):
            self.assertEqual(logged[key], plain[key])
        for phase in logged["snapshots"]:
            phase_records = [record for record in records if record["phase"] == phase]
            self.assertTrue(all(record["seed"] == 17 and record["order"] == "dungeon-first"
                                for record in phase_records))
            for name in ("dungeon_courtyard", "dungeon_hallway"):
                episodes = [record for record in phase_records if record["probe"] == name]
                self.assertEqual(len(episodes), PROBES)
                self.assertEqual(sum(record["result"] == "treasure" for record in episodes),
                                 logged["snapshots"][phase][name]["treasure"])
                self.assertTrue(all(record["steps"] and "net_motor_drive" in record["steps"][0]
                                    for record in episodes))
            patches = [record for record in phase_records if record["probe"] == "foraging"]
            self.assertEqual(len(patches), 144)
            for event in ("energy_up", "sick", "ignored", "quiet"):
                self.assertEqual(sum(record["event"] == event for record in patches),
                                 logged["snapshots"][phase]["foraging"][event])
            visits = [record for record in phase_records if record["probe"] == "inspection_no_sigil"]
            self.assertEqual(len(visits), 64)
            self.assertTrue(all(record["steps"] for record in visits))
        clips = [record for record in records if record["probe"] == "dungeon_training"]
        self.assertEqual(len(clips), 1)
        self.assertEqual(clips[0]["terminal_outcome"], "treasure")
        self.assertEqual([step["action"] for step in clips[0]["steps"]], list(GET_KEY + OPEN_VAULT))
        self.assertTrue(all(f"observed_action:{step['action']}" in step["action_sensation"]
                            for step in clips[0]["steps"]))
        self.assertTrue(all(f"observed_outcome:{step['event']}" in step["outcome_sensation"]
                            for step in clips[0]["steps"]))

    def test_diagnostics_cli_writes_jsonl_without_overwriting(self):
        def fake_run(seed, mode, order, *, diagnostics):
            diagnostics({"seed": seed, "event": "quiet"})
            return {"seed": seed, "mode": mode, "order": order}

        with TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            args = ["observed_lifetime", "--seeds", "17", "--orders", "dungeon-first",
                    "--diagnostics", str(path)]
            with patch.object(observed_lifetime_module, "run", side_effect=fake_run), \
                    patch("sys.argv", args), patch("sys.stdout", new_callable=StringIO):
                observed_lifetime_module.main()
                with self.assertRaises(FileExistsError):
                    observed_lifetime_module.main()
            self.assertEqual([json.loads(line) for line in path.read_text().splitlines()],
                             [{"seed": 17, "event": "quiet"}])

    def test_observation_transfer_reports_untrained_and_trained_controls(self):
        result = observation_transfer(17, target_repeats=8)
        self.assertEqual(result["target_probe_trials"], 64)
        self.assertEqual(result["target_trials"], 64)
        self.assertEqual(set(result["results"]), {"fresh", "aligned", "mismatched"})
        for condition in result["results"].values():
            self.assertEqual(set(condition["target"]), {0, 16, 64})
            self.assertGreater(condition["nodes"], condition["initial_nodes"])
