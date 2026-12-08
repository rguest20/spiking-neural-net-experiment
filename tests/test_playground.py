import itertools
import unittest
from copy import deepcopy
from unittest.mock import patch

from brain.cooperative import CooperativeBrain
from experiments.games.curiosity import ACTIONS as CURIOSITY_ACTIONS
from experiments.games.curiosity import World as CuriosityWorld
from experiments.games.curiosity import frozen_accuracy
from experiments.games.playground import (
    ACTIVITIES, BASIC_TRAINING_STAGES, ENTRIES, GROVE_ACTIONS, MENUS, SIGNALS, STATIONS,
    VAULT_ACTIONS, Channel, Config, Outcome, Rules, Spotlight, Turn, World, pair,
)
from experiments.games.playground_report import balanced, directional_summary, game, recovery, run_condition, score, swap
from experiments.games.playground_report import (
    _FinalPulseChannel, individual_stations, prisoners_interventions, prisoners_probe, prisoners_summary,
)
from experiments.games.prisoners_choice import ACTIONS as PRISONERS_ACTIONS, STATION as PRISONERS_STATION, Match


def synapses(brain):
    return {
        (source, target): vars(link).copy()
        for source, node in brain.lattice.nodes.items()
        for target, link in node.links.items()
    }


class PlaygroundEnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.rules = Rules("spotted", "striped", VAULT_ACTIONS)
        self.world = World(17, self.rules)

    def test_lobby_mismatch_depletion_and_recovery(self):
        self.assertEqual(self.world.commit(ENTRIES[:2], (False, False)).event, "alone_failed")
        self.assertIsNone(self.world.station)
        for _ in range(6):
            self.assertTrue(self.world.commit(("enter:grove",) * 2, (False, False)).success)
            trial = self.world.trial("grove", "spotted")
            self.assertEqual(self.world.resolve(trial, "eat"), Outcome("food_shared", 1, True))
            self.assertIsNone(self.world.station)
        self.assertIn("grove:depleted", self.world.statuses())
        self.assertIn("vault:ready", self.world.statuses())
        for _ in range(12):
            self.assertEqual(self.world.commit(("enter:grove",) * 2, (False, False)).event, "station_depleted")
        self.assertIn("grove:ready", self.world.statuses())
        self.assertEqual(self.world.wins["grove"], 0)
        self.assertTrue(self.world.commit(("enter:grove",) * 2, (False, False)).success)

    def test_outcomes_roles_and_private_observations(self):
        grove = self.world.trial("grove", "spotted")
        self.assertEqual(grove.informed, 0)
        self.assertEqual(self.world.resolve(grove, "ignore"),
                         Outcome("ignored", -0.20, False, "safe_missed"))
        self.assertEqual(self.world.resolve(grove, None),
                         Outcome("no_action", -0.20, False, "safe_missed"))
        self.world.reversed = True
        toxic = self.world.trial("grove", "spotted")
        self.assertEqual(self.world.resolve(toxic, "eat").reward, -1)
        self.assertEqual(self.world.resolve(toxic, "ignore").diagnostic, "toxic_avoided")
        self.assertEqual(self.world.wins["grove"], 1)
        vault = self.world.trial("vault", "alpha")
        self.assertEqual(vault.informed, 1)
        self.assertEqual(self.world.resolve(vault, "use:red").event, "door_open")
        self.assertEqual(self.world.resolve(vault, "use:blue").event, "door_locked")
        bench = self.world.trial("bench", "diff")
        self.assertEqual(sum(mark.count(":") == 2 and mark.startswith("clutter:")
                             for mark in bench.observation), 2)
        self.assertEqual(self.world.resolve(bench, "gate:moon").event, "sorted_ok")
        self.assertEqual(self.world.resolve(bench, "gate:sun").event, "sorted_wrong")
        for trial, prefix in zip((grove, vault, bench), ("species:", "rune:", "traveler:")):
            self.assertTrue(any(cue.startswith(prefix) for cue in trial.observation))
            self.assertFalse(any(cue.startswith(prefix) for cue in trial.receiver_base))
        with self.assertRaises(ValueError):
            self.world.resolve(vault, "eat")

    def test_entry_and_missed_harvest_rewards_can_be_varied_independently(self):
        for scheme, entry, missed in (
            ("legacy", 0.25, 0), ("neutral-entry", 0, 0),
            ("missed-harvest", 0.25, -0.20), ("task-outcome", 0, -0.20),
        ):
            with self.subTest(scheme=scheme):
                world = World(17, self.rules, rewards=scheme)
                self.assertEqual(world.commit(("enter:grove",) * 2, (False, False)),
                                 Outcome("entered:grove", entry, True))
                trial = world.trial("grove", "spotted")
                self.assertEqual(world.resolve(trial, "ignore").reward, missed)
                self.assertEqual(world.commit(("enter:grove", "enter:vault"), (False, False)).reward, -0.25)

    def test_spotlight_alternates_between_agents_and_only_pays_for_productive_completion(self):
        world = World(17, self.rules, spotlight=True)
        world.ready_at["grove"] = 10
        first, second = world.offer_spotlight(), world.offer_spotlight()
        self.assertEqual((first.informed, second.informed), (0, 1))
        self.assertTrue(all(offer.station in ("vault", "bench") for offer in (first, second)))
        spotlight = Spotlight("vault", 0)
        self.assertEqual(world.commit(("enter:vault",) * 2, (False, False), spotlight=spotlight).reward, 0.0)
        self.assertEqual(world.resolve(world.trial("vault", "alpha"), "use:blue").reward, -1.0)
        self.assertIsNone(world.pending_spotlight)
        world.commit(("enter:vault",) * 2, (False, False), spotlight=spotlight)
        self.assertEqual(world.resolve(world.trial("vault", "alpha"), "use:red"),
                         Outcome("door_open", 1.25, True, spotlight_bonus=0.25))
        world.commit(("enter:bench",) * 2, (False, False), spotlight=spotlight)
        self.assertEqual(world.resolve(world.trial("bench", "same"), "gate:sun").reward, 1.0)
        world.ready_at["grove"] = 0
        world.commit(("enter:grove",) * 2, (False, False), spotlight=Spotlight("grove", 1))
        ignored = world.resolve(world.trial("grove", "starry"), "ignore")
        self.assertEqual(ignored, Outcome("ignored", 0.0, True, "toxic_avoided"))

    def test_correct_neutral_grove_outcomes_count_towards_depletion(self):
        for _ in range(6):
            self.assertTrue(self.world.commit(("enter:grove",) * 2, (False, False)).success)
            trial = self.world.trial("grove", "starry")
            self.assertEqual(self.world.resolve(trial, "ignore"), Outcome("ignored", 0, True, "toxic_avoided"))
        self.assertFalse(self.world.ready("grove"))

    def test_configured_depletion_duration(self):
        world = World(17, self.rules, depletion_turns=24)
        for _ in range(6):
            world.commit(("enter:grove",) * 2, (False, False))
            world.resolve(world.trial("grove", "spotted"), "eat")
        for _ in range(24):
            self.assertEqual(world.commit(("enter:grove",) * 2, (False, False)).event, "station_depleted")
        self.assertTrue(world.ready("grove"))
        with self.assertRaises(ValueError):
            Config(depletion_turns=0)

    def test_raw_travelers_have_no_comparison_cue(self):
        world = World(17, self.rules)
        for state in ("same", "diff"):
            trial = world.trial("bench", state)
            marks = [mark for mark in trial.observation if mark.startswith("traveler:")]
            hair = [mark.split(":")[-1] for mark in marks if ":hair:" in mark]
            self.assertEqual(len(marks), 8)
            self.assertEqual(hair[0] == hair[1], state == "same")
            self.assertFalse(any(mark.startswith("pair:") for mark in trial.observation | trial.receiver_base))

    def test_channel_timing_silence_and_controls(self):
        normal = Channel("normal", 17)
        disconnected = Channel("disconnected", 17)
        shuffled = Channel("shuffled", 17)
        self.assertIsNone(normal.deliver("silent", 1))
        self.assertEqual(normal.deliver("emit:2", 0), "heard:2")
        self.assertIsNone(disconnected.deliver("emit:2", 0))
        self.assertEqual(Channel("mute-a", 17).exchange(("emit:1", "emit:2"), (False, False)), ("heard:2", None))
        self.assertEqual(Channel("mute-b", 17).exchange(("emit:1", "emit:2"), (False, False)), (None, "heard:1"))
        self.assertEqual(normal.exchange(("emit:1", "emit:2"), (False, True)), (None, None))
        draws = [shuffled.deliver("emit:2", 0) for _ in range(20)]
        self.assertIn("heard:2", draws)
        self.assertGreater(len(set(draws)), 1)
        self.assertIsNone(shuffled.deliver("silent", 0))
        simulator = game(17, Config(rounds=20, sleep_every=0), condition="random")
        observed_senders = set()
        for turn in simulator.run(100):
            previous = (None, None)
            for frame in turn.conversation:
                for i in range(2):
                    old = {previous[i]} if previous[i] else set()
                    self.assertEqual({cue for cue in frame.observations[i] if cue.startswith("heard:")}, old)
                    self.assertEqual(frame.heard[i], normal.deliver(frame.signals[1 - i], i))
                previous = frame.heard
            for i in range(2):
                last = {previous[i]} if previous[i] else set()
                self.assertEqual({cue for cue in turn.observations[i] if cue.startswith("heard:")}, last)
            if turn.station != "lobby":
                sender = ACTIVITIES[turn.station][0]
                observed_senders.add(sender)
                self.assertIsNone(turn.actions[sender])
        self.assertEqual(observed_senders, {0, 1})


class PrisonersChoiceTests(unittest.TestCase):
    def simulator(self, **options):
        return game(17, Config(prisoners_choice=True, sleep_every=0, **options))

    def choices(self, player, cue, menu):
        return (f"emit:{player + 1}" if menu == SIGNALS else PRISONERS_ACTIONS[player]), 0, 0

    def test_exact_payoffs_and_three_round_totals(self):
        payoffs = (
            (("cooperate", "cooperate"), (1, 1)),
            (("betray", "cooperate"), (3, 0)),
            (("cooperate", "betray"), (0, 3)),
            (("betray", "betray"), (0, 0)),
        )
        for actions, points in payoffs:
            with self.subTest(actions=actions):
                match = Match()
                for number in range(1, 4):
                    result = match.resolve(actions, (None, None), (None, None))
                    self.assertEqual(result.points, points)
                    self.assertEqual(result.totals, tuple(point * number for point in points))
                    self.assertEqual(result.completed_match, number == 3)
                with self.assertRaisesRegex(ValueError, "exactly three"):
                    match.resolve(actions, (None, None), (None, None))
        with self.assertRaisesRegex(ValueError, "cooperate or betray"):
            Match().resolve(("eat", "betray"), (None, None), (None, None))
        with self.assertRaisesRegex(ValueError, "not correct-action trials"):
            self.simulator().world.trial(PRISONERS_STATION)

    def test_simultaneous_declarations_choices_and_individual_credit(self):
        simulator = self.simulator(signal_ticks=7, spotlight=True)
        a, b = simulator.agents
        simulator.world.commit((f"enter:{PRISONERS_STATION}",) * 2, (False, False),
                               spotlight=Spotlight(PRISONERS_STATION, 0))
        seen = []

        def choose(player, cue, menu):
            seen.append((player, menu, cue))
            return self.choices(player, cue, menu)

        with patch.object(simulator, "_choose", side_effect=choose), \
                patch.object(a, "feedback", wraps=a.feedback) as a_credit, \
                patch.object(b, "feedback", wraps=b.feedback) as b_credit, \
                patch.object(a, "sense", wraps=a.sense) as a_sense, \
                patch.object(b, "sense", wraps=b.sense) as b_sense:
            turn = simulator.step()
        self.assertEqual([item[:2] for item in seen],
                         [(0, SIGNALS), (1, SIGNALS), (0, PRISONERS_ACTIONS), (1, PRISONERS_ACTIONS)])
        self.assertTrue(all(not any(mark.startswith("previous:") for mark in item[2]) for item in seen))
        self.assertTrue(all(not any(mark.startswith("heard:") for mark in item[2]) for item in seen[:2]))
        self.assertEqual(len(turn.conversation), 1)
        self.assertEqual(turn.heard, ("heard:2", "heard:1"))
        self.assertEqual(turn.prisoners_round.points, (0, 3))
        self.assertEqual(turn.credit, (0, 3))
        a_credit.assert_called_once_with(0.0, terminal=True)
        b_credit.assert_called_once_with(3.0, terminal=True)
        self.assertIn("previous:other:betray", a_sense.call_args.args[0])
        self.assertIn("previous:points:self:3", b_sense.call_args.args[0])
        self.assertEqual(simulator.world.station, PRISONERS_STATION)

    def test_longer_conversation_allows_replies_and_records_the_final_declaration(self):
        simulator = self.simulator(prisoners_signal_ticks=3)
        seen = []

        def choose(player, cue, menu):
            tick = len(seen) // 2 + 1
            seen.append((player, menu, cue))
            return (f"emit:{(tick + player) % 4}" if menu == SIGNALS else PRISONERS_ACTIONS[player]), 0, 0

        with patch.object(simulator, "_choose", side_effect=choose):
            turn = simulator._activity(PRISONERS_STATION, 0, (False, False), (False, False), persistent=False)
        self.assertEqual([menu for _, menu, _ in seen], [SIGNALS] * 6 + [PRISONERS_ACTIONS] * 2)
        self.assertIn("heard:2", seen[2][2])
        self.assertIn("heard:1", seen[3][2])
        self.assertEqual(turn.prisoners_round.signals, ("emit:3", "emit:0"))
        self.assertEqual(turn.prisoners_round.heard, ("heard:0", "heard:3"))
        self.assertEqual(turn.prisoners_round.points, (0, 3))
        self.assertEqual(len(turn.conversation), 3)
        with self.assertRaisesRegex(ValueError, "signal ticks must be positive"):
            Config(prisoners_signal_ticks=0)

    def test_final_pulse_control_preserves_earlier_pulses_other_listener_and_silence(self):
        channel = _FinalPulseChannel(17, 3, 0, "heard:0")
        self.assertEqual(channel.exchange(("emit:1", "emit:2"), (False, False)), ("heard:2", "heard:1"))
        self.assertEqual(channel.exchange(("emit:1", "emit:2"), (False, False)), ("heard:2", "heard:1"))
        self.assertEqual(channel.exchange(("emit:1", "emit:2"), (False, False)), ("heard:0", "heard:1"))
        for _ in range(3):
            heard = channel.exchange(("emit:1", "silent"), (False, False))
        self.assertEqual(heard, (None, "heard:1"))
        mute = _FinalPulseChannel(17, 1, 1, None)
        self.assertEqual(mute.exchange(("emit:1", "emit:2"), (False, False)), ("heard:2", None))

    def test_match_feedback_delays_credit_without_changing_or_double_counting_points(self):
        simulator = self.simulator(prisoners_feedback="match")
        a, b = simulator.agents
        with patch.object(simulator, "_choose", side_effect=self.choices), \
                patch.object(a, "feedback", wraps=a.feedback) as a_credit, \
                patch.object(b, "feedback", wraps=b.feedback) as b_credit:
            first = simulator._activity(PRISONERS_STATION, 0, (False, False), (False, False), persistent=False)
            second = simulator._activity(PRISONERS_STATION, 1, (False, False), (False, False), persistent=False)
            a_credit.assert_not_called()
            b_credit.assert_not_called()
            third = simulator._activity(PRISONERS_STATION, 2, (False, False), (False, False), persistent=False)
        self.assertEqual([turn.prisoners_round.points for turn in (first, second, third)], [(0, 3)] * 3)
        self.assertEqual([turn.credit for turn in (first, second, third)], [(None, None), (None, None), (0, 9)])
        a_credit.assert_called_once_with(0.0, terminal=True)
        b_credit.assert_called_once_with(9.0, terminal=True)
        with self.assertRaisesRegex(ValueError, "prisoner feedback must be"):
            Config(prisoners_feedback="invalid")

    def test_isolated_prisoner_practice_uses_the_actual_sleep_clock(self):
        config = Config(prisoners_choice=True, prisoners_feedback="match", rounds=3,
                        sleep_every=4, sleep_offsets=(0, 2), sleep_turns=1)
        primaries = []

        def create(*args, **kwargs):
            simulator = game(*args, **kwargs)
            if not kwargs.get("frozen"):
                primaries.append(simulator)
            return simulator

        with patch("experiments.games.playground_report.game", side_effect=create):
            individual_stations(17, config)
        self.assertEqual([len(sim.history) for sim in primaries[:3]], [3, 3, 3])
        prisoner = primaries[-1]
        self.assertEqual([turn.number for turn in prisoner.history], [0, 1, 2, 3])
        self.assertEqual(prisoner.history[2].outcome.event, "practice_interrupted")
        self.assertEqual([turn.prisoners_round.number for turn in prisoner.history
                          if turn.prisoners_round is not None], [1, 2, 3])
        self.assertEqual(tuple(brain.sleeps for brain in prisoner.agents), (0, 1))
        with self.assertRaisesRegex(ValueError, "no shared awake time for prisoner practice"):
            individual_stations(17, Config(prisoners_choice=True, rounds=3, sleep_every=1, sleep_offsets=(0, 0)))

    def test_substitution_reports_actual_choice_and_point_effects_without_training(self):
        simulator = self.simulator(prisoners_signal_ticks=3)
        states = [(synapses(brain), brain.rng.getstate()) for brain in simulator.agents]

        def choose(_brain, features, menu, *, learn):
            return "emit:1" if menu == SIGNALS else "betray" if "heard:0" in features else "cooperate"

        with patch.object(CooperativeBrain, "choose", choose):
            lines = prisoners_interventions(47, simulator.config, simulator.world.rules, simulator.agents)
        self.assertIn("rollout listener choices changed 36/36; first-round choices changed 12/12; "
                      "mean points/match delta A +6.00, B -3.00", lines[0])
        self.assertIn("rollout listener choices changed 0/36", lines[1])
        self.assertEqual(states, [(synapses(brain), brain.rng.getstate()) for brain in simulator.agents])

    def test_channel_controls_never_leak_emitted_declarations_through_outcomes(self):
        for mode, heard in (("normal", ("heard:2", "heard:1")), ("disconnected", (None, None)),
                            ("mute-a", ("heard:2", None)), ("mute-b", (None, "heard:1"))):
            with self.subTest(mode=mode):
                simulator = game(17, Config(prisoners_choice=True, sleep_every=0), condition=mode)
                with patch.object(simulator, "_choose", side_effect=self.choices):
                    turns = [simulator._activity(PRISONERS_STATION, number, (False, False), (False, False),
                                                 persistent=False) for number in range(3)]
                self.assertEqual([turn.heard for turn in turns], [heard] * 3)
                for turn in turns:
                    for player, cue in enumerate(turn.observations):
                        self.assertEqual({mark for mark in cue if mark.startswith("heard:")},
                                         {heard[player]} if heard[player] else set())
                        self.assertFalse(any(mark.startswith("emit:") for mark in cue))
                self.assertIn("previous:other:betray", turns[1].observations[0])
                self.assertEqual(turns[-1].prisoners_round.totals, (0, 9))

    def test_sleep_pauses_match_then_round_three_returns_to_lobby(self):
        simulator = game(17, Config(prisoners_choice=True, sleep_every=4, sleep_offsets=(0, 2), sleep_turns=1))
        simulator.world.commit((f"enter:{PRISONERS_STATION}",) * 2, (False, False))
        match = simulator.world.prisoners
        with patch.object(simulator, "_choose", side_effect=self.choices), \
                patch.object(simulator.agents[0], "feedback", wraps=simulator.agents[0].feedback) as a_credit, \
                patch.object(simulator.agents[1], "feedback", wraps=simulator.agents[1].feedback) as b_credit:
            turns = [simulator._step(number) for number in range(1, 6)]
        self.assertEqual(a_credit.call_count, 3)
        self.assertEqual(b_credit.call_count, 3)
        self.assertEqual([turn.prisoners_round.number for turn in turns if turn.prisoners_round is not None],
                         [1, 2, 3])
        self.assertEqual([turn.outcome.event for turn in turns[1::2]], ["prisoners_waiting"] * 2)
        self.assertEqual([turn.actions for turn in turns[1::2]], [(None, None)] * 2)
        self.assertEqual([turn.sleep_start for turn in turns[1::2]], [(False, True), (True, False)])
        self.assertEqual(match.history[-1].totals, (0, 9))
        self.assertEqual(tuple(brain.sleeps for brain in simulator.agents), (1, 1))
        self.assertIsNone(simulator.world.station)
        self.assertIsNone(simulator.world.prisoners)
        self.assertEqual(simulator.world.wins[PRISONERS_STATION], 1)

    def test_matches_deplete_regardless_of_strategy_and_lobby_baseline_uses_four_doors(self):
        simulator = self.simulator()
        with patch.object(simulator, "_choose", side_effect=lambda _player, _cue, menu:
                          ("silent" if menu == SIGNALS else "betray", 0, 0)):
            for _ in range(6):
                simulator.world.commit((f"enter:{PRISONERS_STATION}",) * 2, (False, False))
                for number in range(3):
                    simulator._activity(PRISONERS_STATION, number, (False, False), (False, False))
        self.assertFalse(simulator.world.ready(PRISONERS_STATION))
        for _ in range(12):
            self.assertEqual(simulator.world.commit((f"enter:{PRISONERS_STATION}",) * 2,
                                                   (False, False)).event, "station_depleted")
        self.assertTrue(simulator.world.ready(PRISONERS_STATION))
        lobby = self.simulator()
        with patch.object(lobby, "_choose", side_effect=lambda player, cue, menu:
                          ("silent" if menu == SIGNALS else f"enter:{PRISONERS_STATION}", 0, 0)):
            turn = lobby.step()
        self.assertEqual(score([turn])["expected"], 4 / 16)
        self.assertEqual(lobby.world.station, PRISONERS_STATION)

    def test_quiet_readout_is_explicit_and_does_not_become_a_game_action(self):
        simulator = self.simulator()
        with patch.object(simulator, "_choose", side_effect=lambda player, cue, menu:
                          ("silent" if menu == SIGNALS else None if player == 0 else "betray", 0, 0)):
            turn = simulator._activity(PRISONERS_STATION, 0, (False, False), (False, False), persistent=False)
        self.assertEqual(turn.outcome.event, "prisoners_no_action")
        self.assertEqual(turn.actions, (None, "betray"))
        self.assertEqual(turn.credit, (0, 0))
        self.assertIn("no-action rounds 1", prisoners_summary([turn]))

    def test_curriculum_preserves_independence_clock_and_complete_matches(self):
        simulator = game(17, Config(prisoners_choice=True, basic_training_rounds=2, rounds=1,
                                   sleep_every=10, sleep_offsets=(0, 5), sleep_turns=2))
        agents = simulator.agents
        simulator.run(0)
        rounds = [turn.prisoners_round for turn in simulator.warmup_history if turn.prisoners_round is not None]
        self.assertEqual([result.number for result in rounds], [1, 2, 3] * 2)
        self.assertIs(simulator.agents, agents)
        self.assertIsNot(agents[0].lattice.nodes, agents[1].lattice.nodes)
        self.assertIsNot(agents[0].eligibility, agents[1].eligibility)
        self.assertIsNot(agents[0].rng, agents[1].rng)
        self.assertIsNone(simulator.world.prisoners)
        self.assertEqual(simulator.world.lobby_turn, 0)
        simulator.run()
        self.assertEqual(simulator.history[0].number, len(simulator.warmup_history))
        self.assertEqual(tuple(brain.sleeps for brain in agents),
                         tuple(sum(turn.sleep_start[player] for turn in simulator.warmup_history + simulator.history)
                               for player in range(2)))
        staged = self.simulator(warmup_rounds=60)
        staged.warmup()
        self.assertEqual([turn.station for turn in staged.warmup_history],
                         [station for station in staged.config.stations for _ in range(15)])
        self.assertEqual(sum(turn.prisoners_round is not None and turn.prisoners_round.completed_match
                             for turn in staged.warmup_history), 5)

    def test_frozen_rounds_and_probes_do_not_train_or_mutate_original_agents(self):
        config = Config(prisoners_choice=True, sleep_every=0)
        simulator = game(17, config, frozen=True)
        before = [synapses(brain) for brain in simulator.agents]
        for number in range(3):
            simulator._activity(PRISONERS_STATION, number, (False, False), (False, False), persistent=False)
        self.assertEqual(before, [synapses(brain) for brain in simulator.agents])
        states = [(synapses(brain), brain.rng.getstate(), brain.reward_updates)
                  for brain in simulator.agents]
        prisoners_probe(47, config, simulator.world.rules, simulator.agents, "disconnected")
        self.assertEqual(states, [(synapses(brain), brain.rng.getstate(), brain.reward_updates)
                                  for brain in simulator.agents])

    def test_reports_keep_competitive_points_separate_and_include_connected_control(self):
        config = Config(prisoners_choice=True, basic_training_rounds=1, rounds=3, sleep_every=0)
        _, probes, lines = run_condition(17, config, "disconnected")
        self.assertEqual(set(probes["hits"]), set(STATIONS))
        self.assertTrue(any(line.startswith("mutual:prisoners-choice: 1 completed matches") for line in lines))
        self.assertTrue(any(line.startswith("frozen prisoners-choice normal:") for line in lines))
        self.assertTrue(any(line.startswith("untrained frozen prisoners-choice disconnected:") for line in lines))


class PlaygroundLearningTests(unittest.TestCase):
    def test_basic_training_covers_levels_and_both_agents_without_restarting_the_clock(self):
        config = Config(rounds=3, basic_training_rounds=2, sleep_every=10,
                        sleep_offsets=(0, 5), sleep_turns=2)
        simulator = game(17, config)
        agents = simulator.agents
        simulator.run(0)
        practiced = [turn for turn in simulator.warmup_history if turn.station != "warmup"]
        expected = [f"{level}:{station}" for level, station in BASIC_TRAINING_STAGES
                    for _ in range(2 * (2 if level == "public" else 1))]
        self.assertEqual([turn.practice_level for turn in practiced], expected)
        for station in STATIONS:
            public = [turn for turn in practiced if turn.practice_level == f"public:{station}"]
            self.assertEqual([tuple(action is not None for action in turn.actions) for turn in public],
                             [(True, False), (False, True)] * 2)
        self.assertIs(simulator.agents, agents)
        self.assertIsNot(agents[0].lattice.nodes, agents[1].lattice.nodes)
        self.assertIsNot(agents[0].motor_bias, agents[1].motor_bias)
        self.assertEqual(simulator.world.wins, dict.fromkeys(STATIONS, 0))
        self.assertEqual(simulator.world.lobby_turn, 0)
        before = len(simulator.warmup_history)
        simulator.run()
        self.assertEqual([turn.number for turn in simulator.history], list(range(before, before + 3)))
        self.assertEqual(tuple(brain.sleeps for brain in agents),
                         tuple(sum(turn.sleep_start[i] for turn in simulator.warmup_history + simulator.history)
                               for i in range(2)))
        with self.assertRaises(ValueError):
            simulator.basic_training()

    def test_basic_training_exposes_observations_not_raw_comparison_answers(self):
        simulator = game(17, Config(rounds=1, basic_training_rounds=2, sleep_every=0))
        for turn in simulator.basic_training():
            if turn.practice_level.startswith("public:"):
                prefix = {"grove": "species:", "vault": "rune:", "bench": "traveler:"}[turn.station]
                self.assertTrue(all(any(mark.startswith(prefix) for mark in cue)
                                    for cue in turn.signal_observations))
            elif turn.practice_level == "private:bench":
                self.assertFalse(any(mark.startswith("pair:") for cue in turn.signal_observations for mark in cue))
                self.assertEqual(sum(mark.startswith("traveler:") for mark in turn.signal_observations[0]), 8)
                self.assertFalse(any(mark.startswith("traveler:") for mark in turn.signal_observations[1]))
            elif turn.station == "introduction":
                self.assertTrue(any(mark.startswith("spotlight:")
                                    for mark in turn.signal_observations[turn.spotlight.informed]))
                self.assertFalse(any(mark.startswith("spotlight:")
                                     for mark in turn.signal_observations[1 - turn.spotlight.informed]))
        self.assertEqual([turn.spotlight.informed for turn in simulator.warmup_history
                          if turn.station == "introduction"], [0, 1])

    def test_basic_training_never_trains_frozen_probes_or_restarts_supplied_adults(self):
        config = Config(rounds=3, basic_training_rounds=2)
        frozen = game(17, config, frozen=True)
        before = deepcopy([synapses(brain) for brain in frozen.agents])
        frozen.run()
        self.assertFalse(frozen.warmup_history)
        self.assertEqual([synapses(brain) for brain in frozen.agents], before)
        adult = game(17, config)
        adult.run()
        resumed = game(19, config, agents=adult.agents)
        resumed.run(0)
        self.assertFalse(resumed.warmup_history)

    def test_basic_training_reports_impossible_sleep_schedule_and_restores_inputs(self):
        simulator = game(17, Config(rounds=1, basic_training_rounds=2,
                                   sleep_every=1, sleep_offsets=(0, 0)))
        with self.assertRaisesRegex(ValueError, "no shared awake time"):
            simulator.basic_training()
        with self.assertRaises(ValueError):
            Config(basic_training_rounds=-1)
        with self.assertRaises(ValueError):
            Config(basic_training_rounds=2, warmup_rounds=45)

    def test_staged_practice_preserves_independent_agents_and_schedule(self):
        config = Config(rounds=10, warmup_rounds=45, sleep_every=10, sleep_offsets=(0, 5), sleep_turns=2)
        simulator = game(17, config)
        a, b = simulator.agents
        warmup = simulator.warmup()
        practiced = [turn for turn in warmup if turn.station in STATIONS]
        self.assertEqual([turn.station for turn in practiced],
                         [station for station in STATIONS for _ in range(15)])
        self.assertEqual([turn.number for turn in warmup if turn.sleep_start[0]],
                         list(range(10, len(warmup), 10)))
        self.assertEqual([turn.number for turn in warmup if turn.sleep_start[1]],
                         list(range(5, len(warmup), 10)))
        self.assertTrue(all(turn.station == "warmup" and turn.actions == (None, None)
                            for turn in warmup if any(turn.asleep)))
        self.assertEqual(set(turn.station for turn in warmup if not any(turn.asleep)), set(STATIONS))
        self.assertIsNot(a.lattice.nodes, b.lattice.nodes)
        self.assertIsNot(a.eligibility, b.eligibility)
        self.assertTrue(set(map(id, a.lattice.nodes.values())).isdisjoint(map(id, b.lattice.nodes.values())))
        self.assertGreater(a.reward_updates, 0)
        self.assertGreater(b.reward_updates, 0)
        simulator.run()
        end = len(warmup) + config.rounds
        self.assertEqual([turn.number for turn in simulator.history], list(range(len(warmup), end)))
        self.assertEqual([turn.number for turn in simulator.history if turn.sleep_start[1]],
                         [number for number in range(len(warmup), end) if number % 10 == 5])
        self.assertEqual([turn.number for turn in simulator.history if turn.sleep_start[0]],
                         [number for number in range(len(warmup), end) if number > 0 and number % 10 == 0])
        self.assertEqual(tuple(brain.sleeps for brain in simulator.agents),
                         tuple(sum(turn.sleep_start[i] for turn in warmup + simulator.history) for i in range(2)))
        with self.assertRaises(ValueError):
            simulator.warmup()

    def test_warmup_interleaves_equal_blocks_without_depletion(self):
        simulator = game(17, Config(rounds=1, warmup_rounds=90, sleep_every=0), condition="disconnected")
        turns = simulator.warmup()
        self.assertEqual([turn.station for turn in turns],
                         [station for station in STATIONS * 2 for _ in range(15)])
        self.assertTrue(all(pulse is None for turn in turns for frame in turn.conversation for pulse in frame.heard))
        self.assertEqual(simulator.world.wins, dict.fromkeys(STATIONS, 0))
        self.assertEqual(simulator.world.lobby_turn, 0)

    def test_warmup_rejects_sleep_schedule_without_shared_awake_time(self):
        simulator = game(17, Config(rounds=1, warmup_rounds=2, sleep_every=1, sleep_offsets=(0, 0)))
        with self.assertRaisesRegex(ValueError, "no shared awake time"):
            simulator.warmup()

    def test_depleted_entry_penalty_contradicts_high_hit_eligible_relays(self):
        simulator = game(17, Config(rounds=1, sleep_every=0, signal_ticks=1, plasticity="combined"))
        edges = []
        for brain in simulator.agents:
            while True:
                brain.eligibility.clear()
                if brain.choose(frozenset({"station:lobby", "grove:depleted"}), ENTRIES, learn=True) == "enter:grove":
                    break
            edge = next(iter(brain.eligibility))
            node = brain.lattice.nodes[edge[0]]
            node.hits = 100_000
            link = node.links[edge[1]]
            link.labile = link.stable = 0.3
            link.refresh_weight()
            edges.append(link)
        simulator.world.ready_at["grove"] = 24
        with patch.object(simulator, "_choose", side_effect=[
            ("silent", False, False), ("silent", False, False),
            ("enter:grove", False, False), ("enter:grove", False, False),
        ]):
            turn = simulator.step(reversal=False)
        self.assertEqual(turn.outcome.event, "station_depleted")
        self.assertEqual(turn.credit, (-0.25, -0.25))
        self.assertTrue(all(link.contradictions == 1 for link in edges))
        self.assertTrue(all(not brain.eligibility for brain in simulator.agents))

    def test_private_spotlight_and_delayed_completion_credit(self):
        config = Config(rounds=20, sleep_every=0, signal_ticks=1, spotlight=True, plasticity="combined")
        simulator = game(17, config, rules=Rules("spotted", "striped", VAULT_ACTIONS))
        traced = []
        for brain in simulator.agents:
            with patch.object(brain.rng, "random", return_value=0.75):
                brain.choose(frozenset(), SIGNALS, learn=True)
            self.assertTrue(brain.eligibility)
            traced.append(brain.eligibility.copy())
        weights = [synapses(brain) for brain in simulator.agents]
        offer = Spotlight("vault", 1)
        with (patch.object(simulator.world, "offer_spotlight", return_value=offer),
              patch.object(simulator, "_choose", side_effect=[
                  ("silent", False, False), ("emit:1", False, False),
                  ("enter:vault", False, False), ("enter:vault", False, False),
              ])):
            lobby = simulator.step(reversal=False)
        self.assertNotIn("spotlight:vault", lobby.signal_observations[0])
        self.assertIn("spotlight:vault", lobby.signal_observations[1])
        self.assertNotIn("spotlight:vault", lobby.observations[0])
        self.assertEqual(lobby.credit, (0.0, 0.0))
        for brain, before, edges in zip(simulator.agents, weights, traced):
            after = synapses(brain)
            self.assertTrue(all(after[edge] == before[edge] for edge in edges))
        self.assertEqual([brain.eligibility for brain in simulator.agents], traced)
        trial = simulator.world.trial("vault", "alpha")
        with (patch.object(simulator.world, "trial", return_value=trial),
              patch.object(simulator, "_choose", side_effect=[
                  ("silent", False, False), ("emit:1", False, False), ("use:red", False, False),
              ])):
            activity = simulator.step(reversal=False)
        self.assertEqual(activity.credit, (1.25, 1.25))
        for before, brain, edges in zip(weights, simulator.agents, traced):
            after = synapses(brain)
            self.assertTrue(all(after[edge]["labile"] > before[edge]["labile"] for edge in edges))
            self.assertFalse(brain.eligibility)

    def test_same_seed_and_independent_lattices(self):
        config = Config(rounds=46)
        first, second = game(17, config), game(17, config)
        self.assertEqual(first.run(), second.run())
        a, b = first.agents
        self.assertIsNot(a.rng, b.rng)
        self.assertIsNot(a.lattice.nodes, b.lattice.nodes)
        self.assertIsNot(a.eligibility, b.eligibility)
        self.assertIsNot(a.dirty, b.dirty)
        self.assertTrue(set(map(id, a.lattice.nodes.values())).isdisjoint(map(id, b.lattice.nodes.values())))
        self.assertEqual(synapses(a), synapses(second.agents[0]))

    def test_signal_observations_enter_shared_recurrent_lattice(self):
        a, b = pair(17)
        a.sense(frozenset({"heard:2"}), SIGNALS, learn=True)
        receptor = a.receptors[SIGNALS, ("heard:2",)]
        relay, = a.lattice.nodes[receptor].neighbours
        self.assertIn(relay, a.lattice.spikes)
        self.assertNotIn(("heard:2",), b._shared_receptors)
        self.assertFalse(hasattr(a, "incoming_activity"))
        a.sleep()
        self.assertFalse(a.lattice.spikes)

    def test_agents_can_reply_in_both_directions_before_task_action(self):
        config = Config(rounds=20, sleep_every=0, signal_ticks=3)
        simulator = game(17, config)
        simulator.world.station = "vault"

        def choose(i, cue, menu):
            if menu == VAULT_ACTIONS:
                self.assertEqual(i, 0)
                self.assertNotIn("recent:1", cue)
                self.assertIn("heard:3", cue)
                return "use:red", False, False
            if i == 0:
                self.assertFalse(any(mark.startswith("rune:") for mark in cue))
                reply = "emit:2" if "heard:1" in cue else "emit:0"
            else:
                self.assertTrue(any(mark.startswith("rune:") for mark in cue))
                reply = "emit:3" if "heard:2" in cue else "emit:1"
            return reply, False, False

        with patch.object(simulator, "_choose", side_effect=choose):
            turn = simulator.step(reversal=False)
        self.assertEqual([frame.signals for frame in turn.conversation],
                         [("emit:0", "emit:1"), ("emit:2", "emit:1"), ("emit:2", "emit:3")])
        self.assertEqual(turn.actions, ("use:red", None))

    def test_original_protocol_keeps_station_signaling_one_way(self):
        config = Config(rounds=20, sleep_every=0, protocol="original")
        simulator = game(17, config)
        simulator.world.station = "vault"
        for brain in simulator.agents:
            brain.sense(frozenset({"heard:0"}), SIGNALS, learn=True)
        with patch.object(simulator, "_choose", side_effect=[
            ("emit:3", False, False), ("use:red", False, False),
        ]) as choose:
            turn = simulator.step(reversal=False)
        self.assertEqual([call.args[0] for call in choose.call_args_list], [1, 0])
        self.assertEqual(len(turn.conversation), 1)
        self.assertEqual(turn.signals, (None, "emit:3"))
        self.assertEqual(turn.heard, ("heard:3", None))
        self.assertIn("heard:3", turn.observations[0])
        self.assertFalse(any("heard:0" in cue for cue in turn.observations))

    def test_terminal_feedback_updates_earlier_signals_and_final_action(self):
        brain = CooperativeBrain(MENUS, 17)
        brain.choose(frozenset({"cue:earlier"}), SIGNALS, learn=True)
        signal_edges = brain.eligibility.copy()
        brain.feedback(0.25, terminal=False)
        self.assertTrue(signal_edges)
        self.assertEqual(brain.eligibility, signal_edges)
        brain.choose(frozenset({"cue:later"}), VAULT_ACTIONS, learn=True)
        self.assertTrue(all(brain.eligibility[edge] < value for edge, value in signal_edges.items()))
        later = set(brain.eligibility) - set(signal_edges)
        before = synapses(brain)
        brain.feedback(1.0, terminal=True)
        after = synapses(brain)
        self.assertFalse(brain.eligibility)
        self.assertTrue(later)
        self.assertTrue(all(after[edge]["labile"] > before[edge]["labile"]
                            for edge in itertools.chain(signal_edges, later)))

    def test_habituation_redistributes_credit_within_the_same_budget(self):
        brain = CooperativeBrain(MENUS, 17, plasticity="habituation")
        brain._encode(frozenset({"mark"}), SIGNALS, grow=True)
        bias = brain.lattice.nodes[brain.receptors[SIGNALS, ()]].neighbours[0]
        rare = brain.lattice.nodes[brain.receptors[SIGNALS, ("mark",)]].neighbours[0]
        target = brain.controllers[SIGNALS].motors[0]
        bias_node, rare_node = brain.lattice.nodes[bias], brain.lattice.nodes[rare]
        bias_node.hits = 16
        rare_node.hits = 1
        before = [node.links[target].labile for node in (bias_node, rare_node)]
        brain.eligibility = {(bias, target): 1.0, (rare, target): 1.0}
        brain.feedback(1.0, terminal=True)
        changes = [node.links[target].labile - previous for node, previous in zip((bias_node, rare_node), before)]
        self.assertAlmostEqual(changes[1], 4 * changes[0])
        self.assertAlmostEqual(sum(changes), 0.42)

    def test_prediction_error_keeps_feedback_horizons_separate(self):
        brain = CooperativeBrain(MENUS, 17, plasticity="prediction-error")
        source = brain.lattice.nodes[brain.receptors[SIGNALS, ()]].neighbours[0]
        node = brain.lattice.nodes[source]
        first, second, *_ = brain.controllers[SIGNALS].motors
        brain.eligibility = {(source, first): 1.0, (source, second): 1.0}
        brain.feedback(0.25, terminal=False)
        self.assertAlmostEqual(node.intermediate_reward, 0.025)
        self.assertEqual(node.terminal_reward, 0.0)
        brain.feedback(1.0, terminal=True)
        self.assertAlmostEqual(node.intermediate_reward, 0.025)
        self.assertAlmostEqual(node.terminal_reward, 0.1)
        before = node.links[first].labile
        brain.eligibility = {(source, first): 1.0}
        brain.feedback(0.0, terminal=True)
        self.assertLess(node.links[first].labile, before)
        self.assertAlmostEqual(node.terminal_reward, 0.09)

    def test_local_progress_reacts_to_improving_prediction_not_constant_error(self):
        menu = ("first", "second")

        def experiment(rewards):
            brain = CooperativeBrain((menu,), 17, curiosity="progress")
            source = brain.lattice.nodes[brain.receptors[menu, ()]].neighbours[0]
            target = brain.controllers[menu].motors[0]
            increments = []
            for reward in rewards:
                previous = brain.curiosity_total
                brain.eligibility = {(source, target): 1.0}
                brain.feedback(reward, terminal=True)
                increments.append(brain.curiosity_total - previous)
            return brain, increments

        _, improving = experiment([1, -1] * 100 + [1] * 100)
        steady_brain, steady = experiment([1, -1] * 150)
        self.assertGreater(sum(improving[-50:]), sum(steady[-50:]) + 0.5)
        self.assertEqual(steady_brain.curiosity_outcomes, 300)
        node = steady_brain.lattice.nodes[steady_brain.receptors[menu, ()]].neighbours[0]
        self.assertEqual(steady_brain.lattice.nodes[node].curiosity_observations, 300)

    def test_action_credit_learns_distinct_outcomes_on_same_relay(self):
        menu = ("first", "second")
        brain = CooperativeBrain((menu,), 17, credit="action", curiosity="progress")
        source = brain.lattice.nodes[brain.receptors[menu, ()]].neighbours[0]
        node = brain.lattice.nodes[source]
        targets = brain.controllers[menu].motors
        for n in range(600):
            target = targets[n % 2]
            brain.eligibility = {(source, target): 1.0}
            brain.feedback(1.0 if n % 2 == 0 else -1.0, terminal=True)
        first, second = [node.links[target].prediction for target in targets]
        self.assertGreater(first.terminal_reward, 0.999)
        self.assertLess(second.terminal_reward, -0.999)
        self.assertLess(first.fast_error, 0.001)
        self.assertLess(second.fast_error, 0.001)
        self.assertEqual(first.curiosity_observations, 300)
        self.assertEqual(second.curiosity_observations, 300)
        self.assertEqual(node.terminal_reward, 0.0)
        brain.eligibility = {(source, targets[0]): 1.0}
        brain.feedback(0.25, terminal=False)
        self.assertAlmostEqual(first.intermediate_reward, 0.025)
        self.assertEqual(second.intermediate_reward, 0.0)

    def test_action_credit_and_broad_exploration_remain_independent_when_frozen(self):
        config = Config(rounds=20, credit="action", exploration="broad",
                        curiosity="progress", plasticity="aversive")
        simulator = game(17, config)
        simulator.run()
        agents = deepcopy(simulator.agents)
        before = deepcopy([synapses(brain) for brain in agents])
        game(19, config, agents=agents, frozen=True).run()
        self.assertEqual([synapses(brain) for brain in agents], before)
        for a_node, b_node in zip(*[list(brain.lattice.nodes.values()) for brain in agents]):
            for a_link, b_link in zip(a_node.links.values(), b_node.links.values()):
                if hasattr(a_link, "prediction") and hasattr(b_link, "prediction"):
                    self.assertIsNot(a_link.prediction, b_link.prediction)

    def test_symmetric_feedback_preserves_frequent_noisy_success_and_weakens_failures(self):
        menu = ("first", "second")
        for mode in ("aversive", "symmetric"):
            brain = CooperativeBrain((menu,), 17, credit="action", plasticity=mode)
            source = brain.lattice.nodes[brain.receptors[menu, ()]].neighbours[0]
            node = brain.lattice.nodes[source]
            node.hits = 10_000
            target = brain.controllers[menu].motors[0]
            link = node.links[target]
            link.labile = 0.4
            link.refresh_weight()
            for n in range(1000):
                brain.eligibility = {(source, target): 1.0}
                brain.feedback(-1.0 if n % 4 == 3 else 1.0, terminal=True)
            if mode == "aversive":
                self.assertLess(link.labile, 0.02)
            else:
                self.assertGreater(link.labile, 0.2)
                for _ in range(20):
                    brain.eligibility = {(source, target): 1.0}
                    brain.feedback(-0.25, terminal=True)
                self.assertLess(link.labile, 0.02)

    def test_broad_exploration_samples_weak_motors_without_sharing_noise(self):
        menu = ("first", "second", "third")
        weak_counts = {}
        for mode in ("standard", "broad"):
            brain = CooperativeBrain((menu,), 17, exploration=mode)
            brain.decisions = 10_000
            source = brain.lattice.nodes[brain.receptors[menu, ()]].neighbours[0]
            for index, target in enumerate(brain.controllers[menu].motors):
                link = brain.lattice.nodes[source].links[target]
                link.labile = 0.65 if index == 0 else 0.012
                link.refresh_weight()
            choices = [brain.choose(frozenset(), menu, learn=True) for _ in range(1000)]
            weak_counts[mode] = sum(choice in menu[1:] for choice in choices)
        self.assertGreater(weak_counts["broad"], 150)
        self.assertLess(weak_counts["standard"], 50)

    def test_motor_homeostasis_reopens_weak_actions_and_freezes_with_the_brain(self):
        menu = ("first", "second", "third")
        brain = CooperativeBrain((menu,), 17, exploration="homeostatic")
        brain.decisions = 10_000
        source = brain.lattice.nodes[brain.receptors[menu, ()]].neighbours[0]
        for index, target in enumerate(brain.controllers[menu].motors):
            link = brain.lattice.nodes[source].links[target]
            link.labile = 0.65 if index == 0 else 0.012
            link.refresh_weight()
        choices = [brain.choose(frozenset(), menu, learn=True) for _ in range(2000)]
        self.assertTrue(all(choices[-1000:].count(action) > 250 for action in menu))
        self.assertAlmostEqual(sum(brain.motor_bias.values()), 0.0)
        before = brain.motor_bias.copy()
        brain.sleep()
        for _ in range(100):
            brain.choose(frozenset(), menu, learn=False)
        self.assertEqual(brain.motor_bias, before)
        simulator = game(17, Config(rounds=20, exploration="homeostatic"))
        simulator.run()
        agents = deepcopy(simulator.agents)
        biases = [agent.motor_bias.copy() for agent in agents]
        game(19, simulator.config, agents=agents, frozen=True).run()
        self.assertEqual([agent.motor_bias for agent in agents], biases)

    def test_action_recency_reopens_weak_actions_only_during_learning(self):
        menu = ("first", "second", "third")
        brain = CooperativeBrain((menu,), 17, exploration="action-recency",
                                 action_recency_gain=1.0, action_recency_decay=0.9)
        brain.decisions = 10_000
        source = brain.lattice.nodes[brain.receptors[menu, ()]].neighbours[0]
        for index, target in enumerate(brain.controllers[menu].motors):
            link = brain.lattice.nodes[source].links[target]
            link.labile = 0.65 if index == 0 else 0.012
            link.refresh_weight()
        choices = [brain.choose(frozenset(), menu, learn=True) for _ in range(2000)]
        self.assertTrue(all(choices[-1000:].count(action) > 50 for action in menu))
        recency = {motor: brain.lattice.nodes[motor].action_recency
                   for motor in brain.controllers[menu].motors}
        for _ in range(20):
            self.assertEqual(brain.choose(frozenset(), menu, learn=False), "first")
        self.assertEqual(
            recency,
            {motor: brain.lattice.nodes[motor].action_recency
             for motor in brain.controllers[menu].motors},
        )
        brain.reset_action_recency()
        self.assertTrue(all(value == 0.0 for motor, value in {
            motor: brain.lattice.nodes[motor].action_recency
            for motor in brain.controllers[menu].motors
        }.items()))
        for options in ({"action_recency_gain": 0.0}, {"action_recency_gain": float("inf")},
                        {"action_recency_decay": 0.0}, {"action_recency_decay": 1.0}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                CooperativeBrain((menu,), 17, exploration="action-recency", **options)

    def test_reward_homeostasis_preserves_productive_repetition_and_neutral_outcomes(self):
        menu = ("first", "second", "third")
        brain = CooperativeBrain((menu,), 17, exploration="reward-homeostatic")
        brain.decisions = 10_000
        source = brain.lattice.nodes[brain.receptors[menu, ()]].neighbours[0]
        for index, target in enumerate(brain.controllers[menu].motors):
            link = brain.lattice.nodes[source].links[target]
            link.labile = 0.65 if index == 0 else 0.012
            link.refresh_weight()
        first_choices = 0
        with patch.object(brain, "_reward", return_value=False):
            for _ in range(1000):
                first_choices += brain.choose(frozenset(), menu, learn=True) == "first"
                brain.feedback(1.0, terminal=True)
        self.assertGreater(first_choices, 950)
        self.assertTrue(all(bias == 0 for bias in brain.motor_bias.values()))
        brain.choose(frozenset(), menu, learn=True)
        brain.feedback(0.0, terminal=True)
        self.assertTrue(all(bias == 0 for bias in brain.motor_bias.values()))
        self.assertFalse(brain.eligibility)

    def test_terminal_homeostasis_matches_feedback_timing_without_reward_sign(self):
        menu = ("first", "second", "third")
        brain = CooperativeBrain((menu,), 17, exploration="terminal-homeostatic")
        brain.choose(frozenset(), menu, learn=True)
        self.assertTrue(all(bias == 0 for bias in brain.motor_bias.values()))
        brain.feedback(1.0, terminal=False)
        self.assertTrue(all(bias == 0 for bias in brain.motor_bias.values()))
        eligibility = brain.eligibility.copy()
        brain.feedback(0.0, terminal=True)
        self.assertTrue(all(bias == 0 for bias in brain.motor_bias.values()))
        for reward in (-1.0, 1.0):
            brain.motor_bias = dict.fromkeys(brain.motor_bias, 0.0)
            brain.eligibility = eligibility.copy()
            with patch.object(brain, "_reward", return_value=False):
                brain.feedback(reward, terminal=True)
            if reward < 0:
                negative = brain.motor_bias.copy()
        self.assertEqual(brain.motor_bias, negative)
        self.assertAlmostEqual(max(negative.values()), 0.01 * 2 / 3)
        self.assertAlmostEqual(sum(negative.values()), 0.0)

    def test_leaky_homeostasis_discount_applies_only_during_active_choices(self):
        menu = ("first", "second")
        brain = CooperativeBrain((menu,), 17, exploration="leaky-homeostatic")
        first, second = brain.controllers[menu].motors
        brain.motor_bias.update({first: 0.5, second: -0.5})
        brain.choose(frozenset(), menu, learn=False)
        self.assertEqual(brain.motor_bias, {first: 0.5, second: -0.5})
        action = brain.choose(frozenset(), menu, learn=True)
        delta = 0.01 * (float(action == "first") - 0.5)
        self.assertAlmostEqual(brain.motor_bias[first], 0.995 * 0.5 + delta)
        self.assertAlmostEqual(brain.motor_bias[second], 0.995 * -0.5 - delta)

    def test_precision_aversive_slow_weights_can_still_change_after_contradictions(self):
        menu = ("first",)
        brain = CooperativeBrain((menu,), 17, plasticity="precision-aversive")
        brain._encode(frozenset({"cue"}), menu, grow=True)
        motor, = brain.controllers[menu].motors
        sources = [brain.lattice.nodes[brain.receptors[menu, key]].neighbours[0] for key in ((), ("cue",))]
        for source, hits in zip(sources, (100, 1), strict=True):
            node = brain.lattice.nodes[source]
            node.hits = hits
            node.links[motor].stable = 0.6
            node.links[motor].contradictions = 2
            brain.eligibility[source, motor] = 1.0
        brain.feedback(-1.0, terminal=True)
        common, rare = [brain.lattice.nodes[source].links[motor] for source in sources]
        self.assertAlmostEqual(common.stable, 0.6 * (1 - 0.004))
        self.assertAlmostEqual(rare.stable, 0.6 * (1 - 0.04))

    def test_local_homeostasis_only_adapts_the_contacts_that_contributed(self):
        menu = ("first", "second")
        brain = CooperativeBrain((menu,), 17, exploration="local-homeostatic")
        first, second = brain.controllers[menu].motors
        brain._encode(frozenset({"cue", "other"}), menu, grow=True)
        receptor = brain.lattice.nodes[brain.receptors[menu, ("cue",)]]
        active = brain.lattice.nodes[receptor.neighbours[0]].links
        receptor = brain.lattice.nodes[brain.receptors[menu, ("other",)]]
        inactive = brain.lattice.nodes[receptor.neighbours[0]].links
        active[first].motor_inhibition = 0.5
        active[second].motor_inhibition = -0.5
        self.assertEqual(brain.choose(frozenset({"cue"}), menu, learn=False), "second")
        self.assertEqual(active[first].motor_inhibition, 0.5)
        action = brain.choose(frozenset({"cue"}), menu, learn=True)
        delta = 0.01 * (float(action == "first") - 0.5)
        self.assertAlmostEqual(active[first].motor_inhibition, 0.995 * 0.5 + delta)
        self.assertAlmostEqual(active[second].motor_inhibition, 0.995 * -0.5 - delta)
        self.assertTrue(all(link.motor_inhibition == 0 for link in inactive.values()))
        self.assertTrue(all(bias == 0 for bias in brain.motor_bias.values()))

    def test_reward_homeostasis_uses_delayed_firing_and_relaxes_successful_inhibition(self):
        first_menu, second_menu = ("first", "second"), ("third", "fourth")
        brain = CooperativeBrain((first_menu, second_menu), 17, exploration="reward-homeostatic")
        first = brain.choose(frozenset(), first_menu, learn=True)
        first_motor = brain.controllers[first_menu].motors[first_menu.index(first)]
        brain.feedback(0.0, terminal=False)
        second = brain.choose(frozenset(), second_menu, learn=True)
        second_motor = brain.controllers[second_menu].motors[second_menu.index(second)]
        brain.feedback(-1.0, terminal=True)
        self.assertGreater(brain.motor_bias[first_motor], 0)
        self.assertGreater(brain.motor_bias[second_motor], 0)
        self.assertTrue(all(bias < 0 for motor, bias in brain.motor_bias.items()
                            if motor not in (first_motor, second_motor)))
        source = brain.lattice.nodes[brain.receptors[first_menu, ()]].neighbours[0]
        before = brain.motor_bias.copy()
        brain.eligibility = {(source, first_motor): 1.0}
        brain.feedback(0.0, terminal=True)
        self.assertEqual(brain.motor_bias, before)
        brain.eligibility = {(source, first_motor): 1.0}
        brain.feedback(1.0, terminal=True)
        self.assertLess(brain.motor_bias[first_motor], before[first_motor])
        self.assertEqual(brain.motor_bias[second_motor], before[second_motor])
        brain.sleep()
        frozen = brain.motor_bias.copy()
        for _ in range(20):
            brain.choose(frozenset(), first_menu, learn=False)
        self.assertEqual(brain.motor_bias, frozen)

    def test_reward_homeostasis_does_not_adapt_from_witnessing_or_frozen_play(self):
        menu = ("first", "second")
        brain = CooperativeBrain((menu,), 17, exploration="reward-homeostatic")
        brain.sense(frozenset({"saw:first", "result:failed"}), menu, learn=True)
        self.assertTrue(all(bias == 0 for bias in brain.motor_bias.values()))
        config = Config(rounds=20, exploration="reward-homeostatic", plasticity="aversive")
        simulator = game(17, config)
        simulator.run()
        agents = deepcopy(simulator.agents)
        before = deepcopy([synapses(agent) for agent in agents])
        biases = [agent.motor_bias.copy() for agent in agents]
        game(19, config, agents=agents, frozen=True).run()
        self.assertEqual([synapses(agent) for agent in agents], before)
        self.assertEqual([agent.motor_bias for agent in agents], biases)

    def test_covariance_tags_inactive_motors_and_credits_deviations(self):
        menu = ("first", "second", "third")
        brain = CooperativeBrain((menu,), 17, plasticity="covariance")
        action = brain.choose(frozenset(), menu, learn=True)
        self.assertIn(action, menu)
        source = brain.lattice.nodes[brain.receptors[menu, ()]].neighbours[0]
        controller = brain.controllers[menu]
        target = controller.motors[menu.index(action)]
        self.assertAlmostEqual(sum(brain.eligibility.values()), 0.0)
        self.assertGreater(brain.eligibility[source, target], 0.0)
        self.assertTrue(all(value < 0 for (s, t), value in brain.eligibility.items() if t != target))
        before = {t: brain.lattice.nodes[source].links[t].labile for t in controller.motors}
        brain.feedback(1.0, terminal=True)
        self.assertGreater(brain.lattice.nodes[source].links[target].labile, before[target])
        self.assertTrue(all(brain.lattice.nodes[source].links[t].labile < before[t]
                            for t in controller.motors if t != target))
        self.assertFalse(brain.eligibility)
        with self.assertRaises(ValueError):
            Config(plasticity="covariance", credit="action")

    def test_covariance_firing_history_is_frozen(self):
        config = Config(rounds=20, plasticity="covariance")
        trained = game(17, config)
        trained.run()
        agents = deepcopy(trained.agents)
        before = deepcopy([synapses(brain) for brain in agents])
        game(19, config, agents=agents, frozen=True).run()
        self.assertEqual([synapses(brain) for brain in agents], before)

    def test_value_plasticity_encodes_predicted_return_and_retains_delayed_credit(self):
        with self.assertRaises(ValueError):
            Config(plasticity="value")
        menu = ("first", "second")
        brain = CooperativeBrain((menu,), 17, plasticity="value", credit="action")
        source = brain.lattice.nodes[brain.receptors[menu, ()]].neighbours[0]
        first, second = brain.controllers[menu].motors
        node = brain.lattice.nodes[source]
        brain.eligibility = {(source, first): 1.0}
        before = node.links[first].labile
        brain.feedback(0.0, terminal=False)
        self.assertEqual(node.links[first].labile, before)
        self.assertTrue(brain.eligibility)
        for _ in range(100):
            brain.eligibility = {(source, first): 1.0}
            brain.feedback(1.0, terminal=True)
            brain.eligibility = {(source, second): 1.0}
            brain.feedback(-1.0, terminal=True)
        self.assertAlmostEqual(node.links[first].labile, 0.24, places=4)
        self.assertEqual(node.links[second].labile, 0.012)
        brain.sleep()
        stable = node.links[first].stable
        for _ in range(100):
            brain.eligibility = {(source, first): 1.0}
            brain.feedback(-1.0, terminal=True)
        self.assertLess(node.links[first].stable, stable)
        self.assertLess(node.links[first].weight, 0.03)

    def test_curiosity_counts_once_per_relay_and_skips_intermediate_feedback(self):
        menu = ("first", "second")
        brain = CooperativeBrain((menu,), 17, curiosity="novelty")
        source = brain.lattice.nodes[brain.receptors[menu, ()]].neighbours[0]
        first, second = brain.controllers[menu].motors
        node = brain.lattice.nodes[source]
        brain.eligibility = {(source, first): 1.0, (source, second): 1.0}
        brain.feedback(0.0, terminal=False)
        self.assertEqual(node.curiosity_observations, 0)
        brain.feedback(0.0, terminal=True)
        self.assertEqual(node.curiosity_observations, 1)
        self.assertAlmostEqual(brain.curiosity_total, 0.08)
        self.assertFalse(brain.eligibility)

    def test_progress_changes_eligible_synapse_without_changing_reward_prediction(self):
        menu = ("first", "second")
        for mode in ("none", "progress"):
            brain = CooperativeBrain((menu,), 17, plasticity="prediction-error", curiosity=mode)
            source = brain.lattice.nodes[brain.receptors[menu, ()]].neighbours[0]
            node = brain.lattice.nodes[source]
            target = brain.controllers[menu].motors[0]
            node.curiosity_observations = 1
            node.fast_error, node.slow_error = 0.1, 0.5
            before = node.links[target].labile
            brain.eligibility = {(source, target): 1.0}
            brain.feedback(0.0, terminal=True)
            self.assertEqual(node.terminal_reward, 0.0)
            if mode == "progress":
                self.assertGreater(node.links[target].labile, before)
            else:
                self.assertEqual(node.links[target].labile, before)

    def test_curiosity_is_independent_and_frozen_probes_do_not_train_it(self):
        config = Config(rounds=25, curiosity="progress", plasticity="aversive")
        simulator = game(17, config)
        a, b = simulator.agents
        source = a.lattice.nodes[a.receptors[ENTRIES, ()]].neighbours[0]
        a.eligibility = {(source, a.controllers[ENTRIES].motors[0]): 1.0}
        a.feedback(1.0, terminal=True)
        self.assertEqual(b.curiosity_outcomes, 0)
        simulator.run()
        agents = deepcopy(simulator.agents)
        before = [(synapses(brain), [(node.curiosity_prediction, node.fast_error, node.slow_error,
                                     node.curiosity_observations)
                                    for node in brain.lattice.nodes.values() if hasattr(node, "curiosity_prediction")])
                  for brain in agents]
        game(19, config, agents=agents, frozen=True).run()
        after = [(synapses(brain), [(node.curiosity_prediction, node.fast_error, node.slow_error,
                                    node.curiosity_observations)
                                   for node in brain.lattice.nodes.values() if hasattr(node, "curiosity_prediction")])
                 for brain in agents]
        self.assertEqual(after, before)
    def test_curiosity_control_outcomes_and_frozen_holdout(self):
        world = CuriosityWorld(17)
        twin = deepcopy(world)
        for state in (0, 1):
            self.assertEqual(world.outcome("familiar", state, CURIOSITY_ACTIONS[0]), 1.0)
            correct = CURIOSITY_ACTIONS[state ^ world.rules[0]]
            wrong = CURIOSITY_ACTIONS[1 - CURIOSITY_ACTIONS.index(correct)]
            self.assertEqual(world.outcome("learnable", state, correct), 1.0)
            self.assertEqual(world.outcome("learnable", state, wrong), -1.0)
        for _ in range(30):
            self.assertEqual(world.outcome("noisy", 0, CURIOSITY_ACTIONS[0]),
                             twin.outcome("noisy", 1, CURIOSITY_ACTIONS[1]))
        learner = CooperativeBrain((CURIOSITY_ACTIONS,), 17, curiosity="progress")
        before = synapses(learner), learner.rng.getstate(), learner.curiosity_outcomes
        self.assertEqual(frozen_accuracy(learner, world, "transfer")[1], 8)
        self.assertEqual((synapses(learner), learner.rng.getstate(), learner.curiosity_outcomes), before)

    def test_aversive_feedback_weakens_frequent_expected_negative_outcomes(self):
        brain = CooperativeBrain(MENUS, 17, plasticity="aversive")
        source = brain.lattice.nodes[brain.receptors[ENTRIES, ()]].neighbours[0]
        node = brain.lattice.nodes[source]
        target = brain.controllers[ENTRIES].motors[0]
        link = node.links[target]
        node.hits = 100_000
        node.terminal_reward = -0.5
        link.labile = link.stable = 0.4
        link.refresh_weight()
        for _ in range(3):
            brain.eligibility = {(source, target): 1.0}
            brain.feedback(-0.25, terminal=True)
        self.assertLess(link.labile, 0.4)
        self.assertLess(link.stable, 0.4)
        self.assertLess(link.weight, 0.4)
        self.assertEqual(link.contradictions, 3)
        self.assertFalse(brain.eligibility)

    def test_competitive_credit_changes_alternatives_only_in_opted_in_mode(self):
        for mode in ("combined", "competitive"):
            with self.subTest(mode=mode):
                brain = CooperativeBrain(MENUS, 17, plasticity=mode)
                source = brain.lattice.nodes[brain.receptors[ENTRIES, ()]].neighbours[0]
                node = brain.lattice.nodes[source]
                chosen, *others = brain.controllers[ENTRIES].motors
                before = {target: node.links[target].labile for target in node.neighbours}
                brain.eligibility = {(source, chosen): 1.0}
                brain.feedback(1.0, terminal=True)
                self.assertGreater(node.links[chosen].labile, before[chosen])
                for target in others:
                    if mode == "competitive":
                        self.assertLess(node.links[target].labile, before[target])
                    else:
                        self.assertEqual(node.links[target].labile, before[target])

    def test_competitive_negative_feedback_weakens_choice_and_strengthens_alternatives(self):
        brain = CooperativeBrain(MENUS, 17, plasticity="competitive")
        source = brain.lattice.nodes[brain.receptors[VAULT_ACTIONS, ()]].neighbours[0]
        node = brain.lattice.nodes[source]
        chosen, *others = brain.controllers[VAULT_ACTIONS].motors
        before = {target: node.links[target].labile for target in node.neighbours}
        brain.eligibility = {(source, chosen): 1.0}
        brain.feedback(-0.25, terminal=True)
        self.assertLess(node.links[chosen].labile, before[chosen])
        self.assertTrue(all(node.links[target].labile > before[target] for target in others))

    def test_experimental_plasticity_does_not_change_partner(self):
        for mode in ("aversive", "competitive", "aversive-competitive"):
            with self.subTest(mode=mode):
                a, b = pair(17, plasticity=mode)
                before = synapses(b)
                source = a.lattice.nodes[a.receptors[ENTRIES, ()]].neighbours[0]
                a.eligibility = {(source, a.controllers[ENTRIES].motors[0]): 1.0}
                a.feedback(-0.25, terminal=True)
                self.assertEqual(synapses(b), before)

    def test_accumulation_caps_repeated_contacts_and_decays_inactive_ones(self):
        acting, later = ("act",), ("later",)
        brain = CooperativeBrain((acting, later), 17, plasticity="accumulation")
        with patch.object(brain.rng, "random", return_value=0.75):
            brain.choose(frozenset(), acting, learn=True)
            edge, = brain.eligibility
            self.assertEqual(brain.eligibility[edge], 1.0)
            brain.choose(frozenset(), acting, learn=True)
            self.assertEqual(brain.eligibility[edge], 1.5)
            brain.choose(frozenset(), later, learn=True)
            self.assertAlmostEqual(brain.eligibility[edge], 1.5 * 0.82)

    def test_frozen_combined_mode_preserves_local_learning_history(self):
        config = Config(rounds=20, plasticity="combined")
        learner = game(17, config)
        learner.run()
        agents = deepcopy(learner.agents)

        def history(brain):
            return [(node.hits, node.intermediate_reward, node.terminal_reward)
                    for node in brain.lattice.nodes.values() if hasattr(node, "hits")]

        before = [history(brain) for brain in agents]
        self.assertTrue(any(hits for hits, _, _ in before[0]))
        game(19, config, agents=agents, frozen=True).run()
        self.assertEqual([history(brain) for brain in agents], before)

    def test_new_modes_leave_weights_unchanged_when_frozen(self):
        for mode in ("aversive", "competitive", "aversive-competitive"):
            with self.subTest(mode=mode):
                config = Config(rounds=12, plasticity=mode)
                trained = game(17, config)
                trained.run()
                agents = deepcopy(trained.agents)
                before = [synapses(brain) for brain in agents]
                game(19, config, agents=agents, frozen=True).run()
                self.assertEqual([synapses(brain) for brain in agents], before)

    def test_witnessed_failure_does_not_directly_credit_an_effector(self):
        a, b = pair(19)
        b_before = synapses(b)
        sample = frozenset({"public:cue"})
        a.sense(sample | {"saw:eat", "result:sick"}, GROVE_ACTIONS, learn=True)
        self.assertFalse(a.eligibility)
        self.assertEqual(synapses(b), b_before)
        self.assertEqual(a.reward_updates, 0)

    def test_witnessed_station_action_reaches_next_decision_without_private_inputs(self):
        config = Config(rounds=20, sleep_every=0, signal_ticks=1)
        for condition in ("normal", "disconnected", "no-observation"):
            with self.subTest(condition=condition):
                simulator = game(17, config, condition=condition)
                simulator.world.station = "vault"
                with patch.object(simulator, "_choose", side_effect=[
                    ("silent", False, False), ("emit:3", False, False), ("use:red", False, False),
                ]), patch.object(simulator.agents[1], "sense", wraps=simulator.agents[1].sense) as sensed:
                    turn = simulator.step(reversal=False)
                observed = frozenset() if condition == "no-observation" else frozenset({
                    "saw:use:red", f"result:{turn.outcome.event}",
                })
                self.assertEqual(turn.witnessed, (frozenset(), observed))
                self.assertEqual(turn.heard[0], None if condition == "disconnected" else "heard:3")
                presented = [call.args[0] for call in sensed.call_args_list]
                self.assertIn(frozenset({f"result:{turn.outcome.event}"}), presented)
                if observed:
                    self.assertIn(observed, presented)
                next_turn = simulator.step(reversal=False)
                for i, cue in enumerate(next_turn.signal_observations):
                    self.assertFalse(any(mark.startswith(("saw:", "result:")) for mark in cue))

    def test_witnessing_success_preserves_own_eligibility(self):
        brain = CooperativeBrain(MENUS, 17)
        sample = frozenset({"public:cue"})
        brain.choose(sample, SIGNALS, learn=True)
        own_trace = brain.eligibility.copy()
        brain.sense(sample | {"saw:use:red", "result:door_open"}, VAULT_ACTIONS, learn=True)
        self.assertEqual(brain.eligibility, own_trace)
        self.assertEqual(brain.reward_updates, 0)

    def test_sleep_has_offsets_and_leaves_partner_active(self):
        config = Config(rounds=30, sleep_every=10, sleep_offsets=(0, 5), sleep_turns=2)
        simulator = game(31, config)
        result = simulator.run()
        self.assertEqual([turn.number for turn in result if turn.sleep_start[0]], [10, 20])
        self.assertEqual([turn.number for turn in result if turn.sleep_start[1]], [5, 15, 25])
        for turn in result:
            if any(turn.asleep):
                self.assertEqual(turn.station, "lobby")
                sleeper = turn.asleep.index(True)
                self.assertIsNone(turn.actions[sleeper])
                self.assertIsNone(turn.credit[sleeper])
                self.assertIsNotNone(turn.actions[1 - sleeper])
                self.assertFalse(turn.outcome.success)
        self.assertEqual(score(result)["sleep_turns"], (4, 6))
        self.assertEqual(tuple(brain.sleeps for brain in simulator.agents), (2, 3))

    def test_frozen_leaves_neural_weights_and_graph_unchanged(self):
        config = Config(rounds=50)
        trained = game(17, config)
        trained.run()
        agents = deepcopy(trained.agents)
        before = [synapses(brain) for brain in agents]
        control = game(19, config, agents=agents, frozen=True, condition="shuffled", heldout=True)
        control.run()
        self.assertEqual([synapses(brain) for brain in control.agents], before)
        self.assertTrue(all(turn.credit == (None, None) for turn in control.history))
        probes = balanced(19, agents, config, trained.world.rules, lexicon=True)
        self.assertEqual([probes["hits"][station][1] for station in STATIONS], [36, 36, 24])
        self.assertEqual([synapses(brain) for brain in control.agents], before)

    def test_stable_partner_remains_frozen_while_new_agent_learns(self):
        config = Config(rounds=40)
        reference = game(17, config)
        reference.run()
        partner = deepcopy(reference.agents[1])
        before = synapses(partner)
        learner = pair(17)[0]
        control = game(17, config, condition="stable", agents=(learner, partner))
        control.run()
        self.assertGreater(learner.decisions, 0)
        self.assertEqual(synapses(partner), before)
        self.assertTrue(all(turn.credit[1] is None for turn in control.history))

    def test_swap_keeps_original_agents_and_uses_matched_rules(self):
        config = Config(rounds=25)
        references, strangers, _ = swap([17, 29], config, budget=20, rules_seed=911)
        rules = Rules.generate(911)
        for reference, stranger, seed in zip(references, strangers, (17, 29)):
            original = game(seed, config, rules=rules)
            original.run()
            self.assertEqual([synapses(brain) for brain in reference.agents],
                             [synapses(brain) for brain in original.agents])
            self.assertEqual(reference.world.rules, stranger.world.rules)
            self.assertIsNot(reference.agents[0], stranger.agents[0])
            self.assertIsNone(recovery(stranger.history, dict.fromkeys((*STATIONS, "lobby"), 0.85)))

    def test_swap_trains_each_reference_with_staged_warmup(self):
        config = Config(rounds=5, warmup_rounds=45, sleep_every=0)
        references, _, _ = swap([17, 29], config, budget=2, rules_seed=910)
        for reference, seed in zip(references, (17, 29)):
            original = game(seed, config, rules=Rules.generate(910))
            original.warmup()
            original.run()
            self.assertEqual(len(reference.warmup_history), 45)
            self.assertEqual([synapses(brain) for brain in reference.agents],
                             [synapses(brain) for brain in original.agents])

    def test_directional_summary_uses_fixed_action_grove_baseline(self):
        result = {"hits": {"grove": (24, 36), "vault": (13, 36), "bench": (13, 24)}}
        self.assertIn("all three False", directional_summary(result))
        result["hits"]["grove"] = (25, 36)
        self.assertIn("all three True", directional_summary(result))

    def test_staged_report_includes_old_rule_directional_controls(self):
        config = Config(rounds=2, warmup_rounds=3, sleep_every=0, signal_ticks=1)
        _, _, lines = run_condition(17, config, "normal")
        for stage in ("post-warmup", "final"):
            for mode in ("mute-a", "mute-b", "disconnected", "shuffled"):
                self.assertTrue(any(line.startswith(f"{stage} {mode} balanced (old grove rule):")
                                    for line in lines))

    def test_recovery_requires_grove_food_and_station_coverage(self):
        outcomes = [("lobby", Outcome("entered:grove", 0.25, True))] * 164
        outcomes += [("grove", Outcome("ignored", 0, True, "toxic_avoided"))] * 12
        outcomes += [("vault", Outcome("door_open", 1, True))] * 12
        outcomes += [("bench", Outcome("sorted_ok", 1, True))] * 12
        turns = [Turn(number, station, outcome) for number, (station, outcome) in enumerate(outcomes)]
        target = dict.fromkeys((*STATIONS, "lobby"), 0.85)
        self.assertIsNone(recovery(turns, target))
        turns[164].outcome = Outcome("food_shared", 1, True)
        self.assertEqual(recovery(turns, target), 200)
        self.assertIsNone(recovery(turns[:-1], target))
