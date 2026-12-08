import unittest
from copy import deepcopy
from contextlib import ExitStack
from random import Random
from unittest.mock import patch

from brain import RustSpikingBrain, create_brain
from brain.diagnostics import snapshot
from experiments import learner_curriculum as curriculum


class LearnerCurriculumTests(unittest.TestCase):
    def test_smoke_run_uses_only_ordinary_environment_protocol(self):
        forbidden = ("sleep", "start_episode", "ablate_context", "ablate_associations",
                     "ablate_sequences", "register_action_group")
        with ExitStack() as stack:
            for name in forbidden:
                stack.enter_context(patch.object(RustSpikingBrain, name, side_effect=AssertionError(name)))
            result = curriculum.run(17, trials=1, condition="baseline")

        self.assertEqual(result["systems"], ())
        self.assertEqual(result["trials_per_stage"], 1)
        self.assertEqual(set(result["stages"]), set(curriculum.PHASES))
        for stage in result["stages"].values():
            self.assertIn("pre", stage)
            self.assertIn("post_before_rest", stage)
            self.assertIn("post", stage)
            self.assertIn("training", stage)
            self.assertIn("ticks", stage["training"])
        self.assertEqual(set(result["stages"]["immediate_reversal"]["retention"]),
                         set(curriculum.PHASES[:-1]))
        for index, phase in enumerate(curriculum.PHASES):
            self.assertEqual(set(result["stages"][phase]["retention"]),
                             set(curriculum.PHASES[:index]))
        self.assertEqual(set(result["random_controls"]), set(curriculum.PHASES))

    def test_frozen_panel_does_not_change_the_supplied_learner(self):
        brain = create_brain(curriculum.MENUS, 23, associative=True)
        brain.choose(frozenset({"light:on:0"}), curriculum.REPORT_MENU, learn=True)
        brain.feedback(1.0, terminal=True)
        frozen_before = deepcopy(brain)
        clock = brain.research.clock
        decisions = brain.decisions
        feedback_updates = brain.reward_updates
        rng_state = brain.rng.getstate()

        report = curriculum.evaluate_panel("immediate_report", brain, 401)

        self.assertEqual(brain.research.clock, clock)
        self.assertEqual(brain.decisions, decisions)
        self.assertEqual(brain.reward_updates, feedback_updates)
        self.assertEqual(brain.rng.getstate(), rng_state)
        self.assertEqual(snapshot(brain), snapshot(frozen_before))
        self.assertEqual(report["unseen_masks"]["trials"], len(curriculum.UNSEEN_MASKS))

    def test_condition_system_sets_are_exact_and_validate_budget(self):
        self.assertEqual(curriculum.SYSTEMS["full"],
                         ("short-term", "reward", "replay", "prediction"))
        for omitted in ("short-term", "reward", "replay", "prediction"):
            condition = f"no-{omitted}"
            self.assertNotIn(omitted, curriculum.SYSTEMS[condition])
            self.assertEqual(len(curriculum.SYSTEMS[condition]), 3)
        with self.assertRaises(ValueError):
            curriculum.run(1, trials=0)
        with self.assertRaises(ValueError):
            curriculum.run(1, trials=1, rest_ticks=-1)

    def test_rest_only_advances_time_and_is_accounted_separately(self):
        calls = []
        original = RustSpikingBrain.advance

        def advance(brain, menu, ticks, *, learn):
            if ticks == 3 and learn:
                calls.append(menu)
            return original(brain, menu, ticks, learn=learn)

        brains = []
        original_lesion = RustSpikingBrain.ablate_sequences

        def make_brain(*args, **kwargs):
            brain = create_brain(*args, **kwargs)
            brains.append(brain)
            return brain

        def lesion(brain):
            self.assertIsNot(brain, brains[0])
            return original_lesion(brain)

        forbidden = ("sleep", "start_episode", "ablate_context", "ablate_associations")
        with ExitStack() as stack:
            stack.enter_context(patch.object(RustSpikingBrain, "advance", advance))
            stack.enter_context(patch.object(RustSpikingBrain, "ablate_sequences", lesion))
            stack.enter_context(patch.object(curriculum, "create_brain", make_brain))
            for name in forbidden:
                stack.enter_context(patch.object(RustSpikingBrain, name, side_effect=AssertionError(name)))
            result = curriculum.run(17, trials=1, condition="full", rest_ticks=3)

        self.assertEqual(calls, list(curriculum.PHASE_MENUS))
        self.assertEqual(result["rest_ticks"], 3 * len(curriculum.PHASES))
        self.assertEqual(result["training_ticks"], result["active_training_ticks"] + result["rest_ticks"])
        for stage in result["stages"].values():
            self.assertEqual(stage["rest"], {"requested_ticks": 3, "ticks": 3})
            self.assertEqual(set(stage["replay_diagnostics"]),
                             {"before_training", "before_rest", "after_rest"})

    def test_simple_consequence_uses_raw_cues_and_own_motor_feedback(self):
        events = []

        class Recorder:
            def choose(self, features, menu, *, learn):
                events.append(("choice", features, menu, learn))
                return menu[0]

            def feedback(self, reward, *, terminal):
                events.append(("feedback", reward, terminal))

        curriculum._train_simple(Recorder(), 17, 12)
        choices = events[::2]
        feedback = events[1::2]
        self.assertEqual(len(choices), 12)
        self.assertEqual(set(curriculum.SIMPLE_MENU), {"press:left", "press:right"})
        lights = set()
        for choice, reward in zip(choices, feedback, strict=True):
            _, features, menu, learn = choice
            self.assertEqual(menu, curriculum.SIMPLE_MENU)
            self.assertTrue(learn)
            present = set(features) & set(curriculum.SIMPLE_LIGHTS)
            self.assertEqual(len(present), 1)
            light, = present
            lights.add(light)
            self.assertEqual(len(features), 2)
            self.assertEqual(reward, ("feedback", 1.0 if light == curriculum.SIMPLE_LIGHTS[0]
                                      else -1.0, True))
        self.assertEqual(lights, set(curriculum.SIMPLE_LIGHTS))
        self.assertTrue(set(curriculum.SIMPLE_LIGHTS).isdisjoint(curriculum.LIGHT_FEATURES))

    def test_simple_panel_holds_out_nuisance_and_preserves_learner(self):
        observations = []

        class Recorder(curriculum.RandomPolicy):
            def choose(self, features, menu, *, learn):
                observations.append((features, menu, learn))
                return self.rng.choice(menu)

            def feedback(self, reward, *, terminal):
                pass

        brain = Recorder(1)
        curriculum._train_simple(brain, 17, 20)
        training = {feature for cue, _, _ in observations for feature in cue
                    if feature.startswith("simple:background:")}
        observations.clear()
        before = brain.rng.getstate()
        scores = curriculum.evaluate_panel("simple_consequence", brain, 23)
        evaluated = {feature for cue, _, _ in observations for feature in cue
                     if feature.startswith("simple:background:")}
        heldout = {f"simple:background:{index}" for index in range(4, 8)}
        self.assertTrue(training)
        self.assertTrue(training.isdisjoint(heldout))
        self.assertTrue(heldout.issubset(evaluated))
        self.assertEqual(brain.rng.getstate(), before)
        self.assertTrue(all(not learn and menu == curriculum.SIMPLE_MENU
                            for _, menu, learn in observations))
        self.assertEqual(scores["familiar_nuisance"]["trials"], 8)
        self.assertEqual(scores["heldout_nuisance"]["trials"], 8)

    def test_random_controls_are_environment_only(self):
        with patch.object(curriculum, "create_brain", side_effect=AssertionError("learner created")):
            controls = curriculum.random_controls(17)
        self.assertEqual(set(controls), set(curriculum.PHASES))
        self.assertEqual(controls["tone_transition"]["spike_coverage"], {})
        policy = curriculum.RandomPolicy(1)
        with self.assertRaises(ValueError):
            policy.choose(frozenset(), curriculum.REPORT_MENU, learn=True)

    def test_reversal_scores_same_actions_against_both_conflicting_rules(self):
        scores = curriculum.evaluate_panel("immediate_reversal", curriculum.RandomPolicy(8), 27)
        for group in scores.values():
            self.assertEqual(group["old_correct"] + group["new_correct"] + group["other_or_silent"],
                             group["trials"])
        self.assertEqual(scores["trained_masks"]["trials"], len(curriculum.TRAIN_MASKS))
        self.assertTrue(set(curriculum.TRAIN_MASKS).isdisjoint(curriculum.UNSEEN_MASKS))

    def test_training_and_panel_keep_heldout_sites_and_clutter_separate(self):
        observations = []

        class RecordingLearner(curriculum.RandomPolicy):
            def choose(self, features, menu, *, learn):
                observations.append((learn, features))
                return self.rng.choice(menu)

            def feedback(self, reward, *, terminal):
                pass

        learner = RecordingLearner(7)
        curriculum._train_foraging(learner, 7, 100)
        curriculum._forage_panel(learner, 19)
        training_sites = {feature for learn, cue in observations if learn
                          for feature in cue if feature.startswith("site:")}
        heldout_sites = {feature for learn, cue in observations if not learn
                         for feature in cue if feature.startswith("site:")}
        self.assertTrue(training_sites and heldout_sites)
        self.assertTrue(training_sites.isdisjoint(heldout_sites))

        observations.clear()
        curriculum._train_dungeon(learner, 7, 2)
        curriculum._dungeon_panel(learner, 19)
        training_cues = set().union(*(cue for learn, cue in observations if learn))
        evaluation_cues = set().union(*(cue for learn, cue in observations if not learn))
        self.assertTrue(any(cue.startswith("shiny_pebble:") for cue in training_cues))
        self.assertFalse(any(cue.startswith("fools_gold:") for cue in training_cues))
        self.assertTrue(any(cue.startswith("fools_gold:") for cue in evaluation_cues))

    def test_heldout_delays_are_only_unpracticed_delays(self):
        with patch.object(curriculum, "_report_trial", return_value=None) as trial:
            scores = curriculum._report_panel(curriculum.RandomPolicy(7), 11, delayed=True)
        self.assertEqual(scores["heldout_delays"]["trials"],
                         len(curriculum.TRAIN_MASKS) + len(curriculum.UNSEEN_MASKS))
        self.assertIn(8, {call.args[2] for call in trial.call_args_list})

    def test_tone_observation_follows_action_and_six_quiet_ticks(self):
        events = []

        class FakeResearch:
            spikes = frozenset()
            prediction = None

            def receptor(self, menu, key):
                return None

        class FakeBrain:
            def __init__(self):
                self.rng = Random(7)
                self.research = FakeResearch()

            def sense(self, features, menu, *, learn):
                events.append(("sense", features))

            def motor_step(self, menu, *, learn):
                events.append(("action", curriculum.TONE_MENU[0]))
                return curriculum.TONE_MENU[0]

            def advance(self, menu, ticks, *, learn):
                events.append(("advance", ticks))

        seed = 25
        panel = curriculum._tone_panel(FakeBrain(), seed)
        self.assertEqual(len(events), 24 * 9)
        for offset in range(0, len(events), 9):
            segment = events[offset:offset + 9]
            self.assertEqual(segment[0][0], "sense")
            self.assertEqual(segment[1], ("action", curriculum.TONE_MENU[0]))
            self.assertEqual(segment[2:8], [("advance", 1)] * 6)
            current, = segment[0][1]
            tone = int(current.split(":")[1])
            expected = (tone - 1 + 1 + seed % 2) % curriculum.TONE_COUNT
            self.assertEqual(segment[8], ("sense", frozenset({f"tone:{expected}"})))
        coverage = panel["spike_coverage"]["sensory_relays"]["post_action_6_ticks"]
        self.assertEqual(coverage["missing_target"], 24)
        self.assertEqual(coverage["complete_channels"], 0)

    def test_tone_sequence_lesion_is_frozen_and_readout_reports_raw_counts(self):
        brain = create_brain(curriculum.MENUS, 17, systems=curriculum.SYSTEMS["full"])
        for tone in range(curriculum.TONE_COUNT):
            brain.sense(frozenset({f"tone:{tone}"}), curriculum.TONE_MENU, learn=True)
        curriculum._train_tones(brain, 17, 8)
        before = deepcopy(brain)
        clock, rng_state = brain.research.clock, brain.rng.getstate()
        normal = curriculum._tone_panel(brain, 31)
        lesion = curriculum._tone_panel(brain, 31, lesion=True)
        self.assertEqual(brain.research.clock, clock)
        self.assertEqual(brain.rng.getstate(), rng_state)
        self.assertEqual(snapshot(brain), snapshot(before))
        for panel in (normal, lesion):
            self.assertIn("fast_sequence_cells", panel["spike_coverage"])
            for counts in panel["spike_coverage"].values():
                for window in counts.values():
                    self.assertEqual(window["target_channel_present"] + window["missing_target"],
                                     panel["observed_transitions"])
                    self.assertLessEqual(window["exact_selective"], window["complete_channels"])
        baseline = create_brain(curriculum.MENUS, 17, associative=True)
        self.assertIsNone(curriculum._tone_panel(baseline, 31, lesion=True))

    def test_tone_readout_counts_selectivity_and_missing_channels(self):
        positions = {tone: (-1, tone) for tone in range(curriculum.TONE_COUNT)}
        counts = curriculum._tone_counts()
        curriculum._count_tone_spikes(counts, positions, {positions[2]}, 2)
        curriculum._count_tone_spikes(counts, positions, {positions[2], positions[0]}, 2)
        curriculum._count_tone_spikes(counts, {0: positions[0]}, {positions[0]}, 2)
        self.assertEqual(counts["target_fired"], 2)
        self.assertEqual(counts["target_channel_present"], 2)
        self.assertEqual(counts["missing_target"], 1)
        self.assertEqual(counts["off_target_fired"], 2)
        self.assertEqual(counts["off_target_opportunities"], 9)
        self.assertEqual(counts["complete_channels"], 2)
        self.assertEqual(counts["exact_selective"], 1)

    def test_reversal_training_keeps_observations_and_changes_only_reward_rule(self):
        class FeedbackRecorder:
            def __init__(self):
                self.rewards = []

            def feedback(self, reward, *, terminal):
                self.rewards.append((reward, terminal))

        old, revised = FeedbackRecorder(), FeedbackRecorder()
        with patch.object(curriculum, "_report_trial", return_value=curriculum.REPORT_MENU[0]) as trial:
            curriculum._train_reports(old, 17, 40, delayed=False)
            old_masks = [call.args[1] for call in trial.call_args_list]
        with patch.object(curriculum, "_report_trial", return_value=curriculum.REPORT_MENU[0]) as trial:
            curriculum._train_reports(revised, 17, 40, delayed=False, reversed_rule=True)
            revised_masks = [call.args[1] for call in trial.call_args_list]
        self.assertEqual(old_masks, revised_masks)
        self.assertTrue(set(old_masks).issubset(curriculum.TRAIN_MASKS))
        for mask, (old_reward, _), (new_reward, _) in zip(
                old_masks, old.rewards, revised.rewards, strict=True):
            self.assertEqual(old_reward, 1.0 if mask == 0 else -1.0)
            self.assertEqual(new_reward, 1.0 if mask == 15 else -1.0)


if __name__ == "__main__":
    unittest.main()
