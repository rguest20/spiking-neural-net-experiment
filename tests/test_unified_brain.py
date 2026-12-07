import unittest
from copy import deepcopy
from io import StringIO
from unittest.mock import patch

from brain import SpikingBrain
from experiments.fixed_sensory_budget import FixedSensoryBrain
from experiments.games import __main__ as games_cli, dungeon, foraging
from experiments.games.context_doors import (
    DOOR, KEYS as DOOR_KEYS, Trial, play_shared as play_doors, shared_trial as door_trial,
)
from experiments.games.curiosity import ACTIONS as CURIOSITY_ACTIONS, VISITS, experiment as run_curiosity
from experiments.games.delayed_coordination import delayed_choice
from experiments.games.distractors import TASKS as DISTRACTOR_TASKS, SensoryWorld, play_shared as play_distractors
from experiments.games.distractors import shared_visit as distractor_visit
from experiments.games.dungeon import ACTIONS as DUNGEON_ACTIONS, frozen_shared as frozen_dungeon, play_shared as play_dungeon
from experiments.games.dungeon import step as dungeon_step
from experiments.games.foraging import FORAGE_ACTIONS, frozen_shared, play_shared
from experiments.games.inspection import (
    INSPECTION_ACTIONS, KEYS as INSPECTION_KEYS, PlaqueWorld,
    frozen_shared as frozen_inspection, play_shared as play_inspection,
)
from experiments.games.inspection_transfer import play_shared as play_inspection_transfer
from experiments.games.playground import Config, ENTRIES, SIGNALS, Rules, pair
from experiments.games.playground_report import balanced, details, game
from experiments.games.signaling import CHIRPS, frozen_shared as frozen_signaling, play_shared as play_signaling
from experiments.games.shells import CUPS, play_shared as play_shells, shared_round as shell_round
from experiments.fixed_lifetime import MAX_NODES, run as run_fixed_lifetime
from experiments.unified_brain import run
from experiments.unified_temporal import run as run_temporal
from experiments.unified_lifetime import run as run_lifetime


class UnifiedBrainTests(unittest.TestCase):
    def test_game_cli_defaults_to_shared(self):
        self.assertIs(games_cli.GAMES["foraging"], foraging.run_shared)
        self.assertIs(games_cli.GAMES["dungeon"], dungeon.run_shared)
        self.assertIs(games_cli.GAMES["dungeon-shared"], dungeon.run_shared)
        self.assertNotIn("dungeon-legacy", games_cli.GAMES)
        self.assertNotIn("dungeon-shared", games_cli.PRIMARY_GAMES)
        self.assertNotIn("dungeon-legacy", games_cli.PRIMARY_GAMES)

        with patch.dict(games_cli.GAMES, {"dungeon": lambda seed, trace: ["shared game"]}), \
                patch("sys.argv", ["games", "dungeon", "--seeds", "17"]), \
                patch("sys.stdout", new_callable=StringIO) as output:
            games_cli.main()
        self.assertIn("shared game", output.getvalue())

    def test_all_games_skips_aliases_and_legacy_controls(self):
        calls = []
        games = {name: (lambda *args, name=name: calls.append(name) or [])
                 for name in games_cli.GAMES}
        with patch.dict(games_cli.GAMES, games, clear=True), \
                patch("sys.argv", ["games", "all", "--seeds", "17", "--rounds", "1"]), \
                patch("sys.stdout", new_callable=StringIO):
            games_cli.main()
        self.assertEqual(tuple(calls), games_cli.PRIMARY_GAMES)

    def test_sensory_relays_are_shared_and_unavailable_motors_do_not_fire(self):
        first, second = ("a", "b"), ("x", "y")
        brain = SpikingBrain((first, second), 17)
        brain.choose(frozenset({"cue"}), first, learn=True)
        position = brain.receptors[first, ("cue",)]
        self.assertEqual(position, brain.receptors[second, ("cue",)])
        relay = brain.lattice.nodes[position].neighbours[0]
        self.assertTrue(set(brain.controllers[first].motors + brain.controllers[second].motors)
                        <= brain.lattice.nodes[relay].links.keys())
        self.assertTrue(brain.lattice.spikes.isdisjoint(brain.controllers[second].motors))
        brain.feedback(1, terminal=True)
        before = len(brain.lattice.nodes)
        brain.choose(frozenset({"cue"}), second, learn=False)
        self.assertEqual(len(brain.lattice.nodes), before)
        self.assertTrue(brain.lattice.spikes.isdisjoint(brain.controllers[first].motors))

    def test_competitive_credit_does_not_update_unavailable_actions(self):
        first, second = ("a", "b"), ("x", "y")
        brain = SpikingBrain((first, second), 17, plasticity="competitive")
        brain.choose(frozenset({"cue"}), first, learn=True)
        relay = brain.lattice.nodes[brain.receptors[first, ("cue",)]].neighbours[0]
        links = brain.lattice.nodes[relay].links
        before = {motor: links[motor].labile for motor in brain.controllers[second].motors}
        brain.feedback(-1, terminal=True)
        self.assertEqual(before, {motor: links[motor].labile for motor in before})

    def test_both_action_groups_learn_on_the_same_relay(self):
        first, second = ("a", "b"), ("x", "y")
        brain = SpikingBrain((first, second), 17)
        first_action = brain.choose(frozenset({"cue"}), first, learn=True)
        relay = brain.lattice.nodes[brain.receptors[first, ("cue",)]].neighbours[0]
        links = brain.lattice.nodes[relay].links
        first_motor = brain.controllers[first].motors[first.index(first_action)]
        first_before = links[first_motor].labile
        brain.feedback(1, terminal=True)
        first_learned = links[first_motor].labile
        self.assertGreater(first_learned, first_before)

        second_action = brain.choose(frozenset({"cue"}), second, learn=True)
        second_motor = brain.controllers[second].motors[second.index(second_action)]
        second_before = links[second_motor].labile
        brain.feedback(1, terminal=True)
        self.assertGreater(links[second_motor].labile, second_before)
        self.assertEqual(links[first_motor].labile, first_learned)

    def test_own_actions_receive_delayed_terminal_credit(self):
        menu = ("left", "right")
        brain = SpikingBrain((menu,), 17, plasticity="aversive")
        cues = (frozenset({"first"}), frozenset({"second"}))
        actions = [brain.choose(cue, menu, learn=True) for cue in cues]
        self.assertNotIn(None, actions)
        edges = []
        for cue, action in zip(cues, actions, strict=True):
            receptor = brain.receptors[menu, (next(iter(cue)),)]
            relay, = brain.lattice.nodes[receptor].neighbours
            motor = brain.controllers[menu].motors[menu.index(action)]
            edges.append(brain.lattice.nodes[relay].links[motor])
        before = [link.labile for link in edges]
        brain.feedback(1, terminal=True)
        self.assertTrue(all(link.labile > old for link, old in zip(edges, before, strict=True)))
        self.assertFalse(brain.eligibility)

    def test_frozen_observation_does_not_create_credit_or_channels(self):
        menu = ("left", "right")
        brain = SpikingBrain((menu,), 17)
        before = set(brain.lattice.nodes)
        brain.sense(frozenset({"unseen", "saw:left"}), menu, learn=False)
        self.assertEqual(set(brain.lattice.nodes), before)
        self.assertFalse(brain.eligibility)

    def test_interrupted_experience_discards_credit_without_fabricating_reward(self):
        menu = ("left",)
        brain = SpikingBrain((menu,), 17)
        brain.choose(frozenset({"cue"}), menu, learn=True)
        self.assertTrue(brain.eligibility)
        links = {position: deepcopy(node.links) for position, node in brain.lattice.nodes.items()}
        brain.cancel_pending_credit()
        brain.reset_activity()
        self.assertFalse(brain.eligibility)
        self.assertFalse(brain.lattice.spikes)
        self.assertEqual(brain.reward_updates, 0)
        self.assertEqual(links, {position: node.links for position, node in brain.lattice.nodes.items()})

    def test_negative_outcome_updates_own_tagged_contacts(self):
        menu = ("left",)
        brain = SpikingBrain((menu,), 17, plasticity="aversive", context_mode="full")
        brain.choose(frozenset({"cue"}), menu, learn=True)
        receptor = brain.receptors[menu, ("cue",)]
        relay, = brain.lattice.nodes[receptor].neighbours
        motor = brain.controllers[menu].motors[0]
        link = brain.lattice.nodes[relay].links[motor]
        before = link.labile
        brain.feedback(-1, terminal=True)
        self.assertLess(link.labile, before)
        after = link.labile
        brain.feedback(1, terminal=True)
        self.assertEqual(link.labile, after)

    def test_register_group_preserves_state_and_shared_channels(self):
        first, second = ("a", "b"), ("x", "y")
        brain = SpikingBrain((first,), 17)
        brain.choose(frozenset({"cue"}), first, learn=True)
        brain.feedback(1, terminal=True)
        receptor = brain.receptors[first, ("cue",)]
        relay, = brain.lattice.nodes[receptor].neighbours
        before = deepcopy(brain.lattice.nodes[relay].links)
        lattice = brain.lattice
        brain.register_action_group(second)
        self.assertIs(brain.lattice, lattice)
        self.assertEqual(brain.receptors[second, ("cue",)], receptor)
        for motor, link in before.items():
            self.assertEqual(brain.lattice.nodes[relay].links[motor], link)
        self.assertIsNotNone(brain.choose(frozenset({"cue"}), second, learn=True))
        brain.feedback(1, terminal=True)
        nodes = len(brain.lattice.nodes)
        brain.register_action_group(second)
        self.assertEqual(len(brain.lattice.nodes), nodes)
        for invalid in ((), ("x", "x")):
            with self.assertRaises(ValueError):
                brain.register_action_group(invalid)

    def test_frozen_probes_do_not_create_channels_or_change_weights(self):
        brain = SpikingBrain((("a", "b"), ("x", "y")), 17)
        brain.choose(frozenset({"known"}), ("a", "b"), learn=True)
        brain.feedback(1, terminal=True)
        before = deepcopy(brain.lattice.nodes)
        brain.choose(frozenset({"unknown"}), ("x", "y"), learn=False)
        brain.feedback(-1, terminal=True)
        self.assertEqual(set(brain.lattice.nodes), set(before))
        for position, node in before.items():
            self.assertEqual(node.links, brain.lattice.nodes[position].links)

    def test_foraging_sleep_can_be_independently_ablated(self):
        for interval, expected in ((4, 1), (0, 0)):
            brain = SpikingBrain((FORAGE_ACTIONS,), 17)
            with patch.object(brain, "sleep", wraps=brain.sleep) as sleep:
                play_shared(17, False, brain=brain, seasons=(4,), sleep_every=interval)
            self.assertEqual(sleep.call_count, expected)
        with self.assertRaises(ValueError):
            play_shared(17, False, seasons=(1,), sleep_every=-1)

    def test_temporal_context_silences_all_motors_on_the_shared_lattice(self):
        first, second = ("a", "b"), ("x", "y")
        brain = SpikingBrain((first, second), 17, recurrent_context=True)
        motors = set(brain.controllers[first].motors + brain.controllers[second].motors)
        bias_relay, = brain.lattice.nodes[brain.receptors[first, ()]].neighbours
        brain.lattice.nodes[bias_relay].links[brain.controllers[second].motors[0]].weight = 200
        tick = brain.lattice.tick
        fired = []

        def record_tick(*args, **kwargs):
            spikes = tick(*args, **kwargs)
            fired.append(spikes)
            return spikes

        with patch.object(brain.lattice, "tick", record_tick):
            brain.sense(frozenset({"event"}), first, learn=True)
            brain.advance(first, 3, learn=True)
        self.assertTrue(any(spikes for spikes in fired))
        self.assertTrue(all(spikes.isdisjoint(motors) for spikes in fired))
        brain.motor_step(first, learn=True)
        brain.feedback(1, terminal=True)
        brain.choose(frozenset({"event"}), second, learn=True)
        brain.feedback(1, terminal=True)

    def test_sensory_lifecycle_preserves_existing_temporal_behavior(self):
        menu = ("left", "right")
        for recurrent in (False, True):
            brain = SpikingBrain((menu,), 17, recurrent_context=recurrent)
            control = deepcopy(brain)
            cue = frozenset({"sign"})
            if recurrent:
                control.lattice.reset_activity()
            controller = control.controllers[menu]
            controller._sense(control._encode(cue, menu, grow=True), learning=True)
            for _ in range(3):
                control.lattice.tick(learning=recurrent, currents=control._context_motor_gate(menu))
            brain.start_episode()
            brain.sense(cue, menu, learn=True)
            brain.advance(menu, 3, learn=True)
            self.assertEqual(brain.lattice.nodes, control.lattice.nodes)
            self.assertEqual(brain.lattice.spikes, control.lattice.spikes)
            self.assertEqual(brain.choose(frozenset({"door"}), menu, learn=True),
                             control.choose(frozenset({"door"}), menu, learn=True))
            for invalid in (-1, 1.5, True):
                with self.assertRaises(ValueError):
                    brain.advance(menu, invalid, learn=True)

    def test_playground_opt_in_and_multienvironment_smoke(self):
        simulator = game(17, Config(rounds=2, sleep_every=0))
        self.assertTrue(all(isinstance(brain, SpikingBrain) for brain in simulator.agents))
        simulator.run(2)
        lines = details(simulator.history, simulator.agents)
        for name, brain in zip("AB", simulator.agents):
            grown = len(set(brain.receptors.values())) - 1
            self.assertTrue(any(line.startswith(f"{name}:") and f"{grown} sensory pathways grown" in line
                                for line in lines))
        for isolated in (False, True):
            for order in ("crossing-first", "vault-first"):
                scores = run(17, 3, isolated=isolated, order=order)
                self.assertEqual(set(scores), {"random", "untrained", "after_crossing", "after_vault",
                                               "after_interleaving"})
                for score in scores.values():
                    self.assertEqual(score["crossing_total"], 64)
                    self.assertEqual(score["vault_total"], 36)

    def test_invalid_menus_are_rejected(self):
        for menus in ((), ((),), (("a", "a"),), (("a",), ("a",))):
            with self.subTest(menus=menus), self.assertRaises(ValueError):
                SpikingBrain(menus, 17)

    def test_wider_brain_uses_each_relay_and_registers_new_motors(self):
        first, second = ("a", "b"), ("x", "y")
        brain = SpikingBrain((first,), 17, relay_copies=3)
        action = brain.choose(frozenset({"cue"}), first, learn=True)
        receptor = brain.receptors[first, ("cue",)]
        copies = brain._receptor_copies[receptor]
        self.assertEqual(len(copies), 3)
        relays = [brain.lattice.nodes[position].neighbours[0] for position in copies]
        motor = brain.controllers[first].motors[first.index(action)]
        before = [brain.lattice.nodes[relay].links[motor].labile for relay in relays]
        brain.feedback(1, terminal=True)
        for relay, previous in zip(relays, before):
            self.assertGreater(brain.lattice.nodes[relay].links[motor].labile, previous)
        brain.register_action_group(second)
        for relay in relays:
            self.assertTrue(set(brain.controllers[second].motors) <= brain.lattice.nodes[relay].links.keys())
        before = len(brain.lattice.nodes)
        brain.choose(frozenset({"unknown"}), second, learn=False)
        self.assertEqual(len(brain.lattice.nodes), before)

    def test_invalid_relay_counts_are_rejected(self):
        for count in (0, -1, 1.5, True):
            with self.subTest(count=count), self.assertRaises(ValueError):
                SpikingBrain((("a", "b"),), 17, relay_copies=count)

    def test_delayed_signal_uses_brain_lifecycle_without_frozen_growth_or_learning(self):
        brain = SpikingBrain((SIGNALS, ENTRIES), 17, relay_copies=2, recurrent_context=True)
        pulse, cue = "heard:0", frozenset({"room:first"})
        for menu in (SIGNALS, ENTRIES):
            brain._encode(frozenset({pulse, *cue}), menu, grow=True)
        nodes = len(brain.lattice.nodes)
        weights = {(source, target): link.weight
                   for source, node in brain.lattice.nodes.items()
                   for target, link in node.links.items()}

        with patch.object(brain, "sense", wraps=brain.sense) as sense, \
                patch.object(brain, "advance", wraps=brain.advance) as advance, \
                patch.object(brain, "motor_step", wraps=brain.motor_step) as motor_step:
            delayed_choice(brain, pulse, cue, 12, learn=False)

        self.assertEqual([call.args[:2] for call in sense.call_args_list],
                         [(frozenset({pulse}), SIGNALS), (cue, ENTRIES)])
        advance.assert_called_once_with(SIGNALS, 12, learn=False)
        motor_step.assert_called_once_with(ENTRIES, learn=False)
        self.assertEqual(len(brain.lattice.nodes), nodes)
        self.assertEqual(weights, {(source, target): link.weight
                                   for source, node in brain.lattice.nodes.items()
                                   for target, link in node.links.items()})

    def test_delayed_activity_reset_is_an_explicit_control(self):
        brain = SpikingBrain((SIGNALS, ENTRIES), 17, recurrent_context=True)
        pulse = "heard:0"
        events = []
        original_reset = brain.lattice.reset_activity
        original_sense = brain.sense
        original_advance = brain.advance

        def sense(features, menu, *, learn):
            events.append(("sense", menu))
            return original_sense(features, menu, learn=learn)

        def reset():
            events.append(("reset",))
            return original_reset()

        def advance(menu, ticks, *, learn):
            events.append(("advance", menu, ticks))
            return original_advance(menu, ticks, learn=learn)

        with patch.object(brain, "sense", side_effect=sense), \
                patch.object(brain.lattice, "reset_activity", side_effect=reset), \
                patch.object(brain, "advance", side_effect=advance):
            delayed_choice(brain, pulse, frozenset({"room:first"}), 3, learn=False, reset_activity=True)

        self.assertEqual(events, [
            ("reset",), ("sense", SIGNALS), ("reset",), ("advance", SIGNALS, 3), ("sense", ENTRIES),
        ])

    def test_seeded_social_probe_does_not_depend_on_agent_rng_state(self):
        agents = pair(17, relay_copies=2)
        config, rules = Config(rounds=2, sleep_every=0), Rules.generate(18)
        before = balanced(19, agents, config, rules, season=False, probe_seed=20)["hits"]
        for agent in agents:
            agent.rng.seed(999)
        states = [agent.rng.getstate() for agent in agents]
        after = balanced(19, agents, config, rules, season=False, probe_seed=20)["hits"]
        self.assertEqual(before, after)
        self.assertEqual(states, [agent.rng.getstate() for agent in agents])

    def test_temporal_multienvironment_smoke(self):
        for isolated in (False, True):
            scores = run_temporal(17, 2, isolated=isolated)
            self.assertEqual(set(scores), {"random", "untrained", "after_temporal", "after_vault",
                                           "after_interleaving", "context_reset"})
            for score in scores.values():
                self.assertEqual(score["temporal_total"], 48)
                self.assertEqual(score["vault_total"], 36)

    def test_lifetime_can_continue_into_relational_games(self):
        result = run_lifetime(17, 2, 2, 2, relational_trials=2, refresh_trials=2,
                              relay_copies=2)
        self.assertIn("after_relational", result["scores"])
        self.assertIn("after_refresh", result["scores"])
        self.assertEqual(result["matching_after_delayed"][1], 64)
        self.assertIn("social_after_relational", result)
        self.assertEqual(result["matching_after_refresh"][1], 64)

    def test_foraging_uses_the_supplied_brain_and_frozen_probes_do_not_train(self):
        menu = ("a", "b")
        brain = SpikingBrain((menu,), 17)
        action = brain.choose(frozenset({"prior"}), menu, learn=True)
        brain.feedback(1, terminal=True)
        brain.sleep()
        receptor = brain.receptors[menu, ("prior",)]
        relay, = brain.lattice.nodes[receptor].neighbours
        motor = brain.controllers[menu].motors[menu.index(action)]
        prior = deepcopy(brain.lattice.nodes[relay].links[motor])
        lattice = brain.lattice
        result = play_shared(19, False, brain=brain, seasons=(4, 4))
        self.assertIs(brain.lattice, lattice)
        self.assertIn(FORAGE_ACTIONS, brain.controllers)
        self.assertEqual(len(result["seasons"]), 2)
        for report in result["seasons"]:
            self.assertEqual(sum(report["training"][key] for key in ("energy_up", "sick", "ignored", "quiet")), 4)
            self.assertEqual(sum(report["current"].values()), 144)
        self.assertEqual(prior, brain.lattice.nodes[relay].links[motor])
        before = deepcopy(brain.lattice.nodes)
        frozen_shared(brain, 0, 20)
        self.assertEqual(before, brain.lattice.nodes)

    def test_lifetime_can_continue_into_shared_foraging(self):
        result = run_lifetime(17, 2, 2, 2, include_foraging=True)
        self.assertIn("after_foraging", result["scores"])
        self.assertEqual(len(result["foraging"]["seasons"]), 6)
        self.assertEqual(result["network_nodes"]["foraging"], result["network_nodes"]["crossing"])

    def test_curiosity_can_reuse_a_shared_brain(self):
        menu = ("a", "b")
        brain = SpikingBrain((menu,), 17, plasticity="aversive")
        brain.choose(frozenset({"prior"}), menu, learn=True)
        brain.feedback(1, terminal=True)
        lattice = brain.lattice
        before = brain.decisions
        shared = run_curiosity(19, "none", 8, 2, "balanced", brain=brain)
        self.assertIs(brain.lattice, lattice)
        self.assertGreater(brain.decisions, before)
        self.assertIn(VISITS, brain.controllers)
        self.assertIn(CURIOSITY_ACTIONS, brain.controllers)
        self.assertEqual(shared["learned"][1], 8)
        with self.assertRaises(ValueError):
            run_curiosity(19, "progress", 8, 2, "balanced", brain=brain)

    def test_dungeon_reuses_shared_brain_and_frozen_probe_is_read_only(self):
        menu = ("a", "b")
        brain = SpikingBrain((menu,), 17, plasticity="aversive")
        brain.choose(frozenset({"prior"}), menu, learn=True)
        brain.feedback(1, terminal=True)
        lattice = brain.lattice
        result = play_dungeon(19, False, brain=brain, episodes=2)
        self.assertIs(brain.lattice, lattice)
        self.assertIn(DUNGEON_ACTIONS, brain.controllers)
        self.assertEqual(result["training"][1], 2)
        for key in ("before", "random", "frozen", "changed_lock",
                    "before_changed_lock", "random_changed_lock"):
            self.assertEqual(result[key][1], 30)
        before = deepcopy(brain.lattice.nodes)
        frozen_dungeon(brain, 20, "red")
        self.assertEqual(before, brain.lattice.nodes)
        with self.assertRaises(ValueError):
            play_dungeon(19, False, brain=brain, episodes=0)

    def test_adaptive_dungeon_uses_adaptive_environment_for_training_and_probes(self):
        brain = SpikingBrain((DUNGEON_ACTIONS,), 17)
        with patch("experiments.games.dungeon.step", wraps=dungeon_step) as step:
            play_dungeon(19, False, brain=brain, episodes=1, adaptive=True)
        self.assertTrue(step.call_args_list)
        self.assertTrue(all(call.kwargs["adaptive"] for call in step.call_args_list))

    def test_lifetime_continues_from_foraging_into_dungeon(self):
        for isolated in (False, True):
            result = run_lifetime(17, 2, 2, 2, isolated=isolated, relational_trials=2,
                                  include_foraging=True, dungeon_episodes=2,
                                  inspection_repetitions=1)
            self.assertIn("after_dungeon", result["scores"])
            self.assertEqual(result["dungeon"]["training"][1], 2)
            self.assertEqual(sum(result["foraging_after_dungeon"]["first"].values()), 144)
            self.assertIn("after_inspection", result["scores"])
            self.assertEqual(result["inspection"]["training_trials"], 12)
            self.assertEqual(result["dungeon_after_inspection"][1], 30)
            if not isolated:
                self.assertEqual(result["network_nodes"]["dungeon"], result["network_nodes"]["crossing"])

    def test_inspection_uses_supplied_brain_and_evaluation_is_frozen(self):
        menu = ("a", "b")
        brain = SpikingBrain((menu,), 17, plasticity="aversive")
        brain.choose(frozenset({"prior"}), menu, learn=True)
        brain.feedback(1, terminal=True)
        lattice = brain.lattice
        result = play_inspection(19, False, brain=brain, key_repetitions=1, inspection_repetitions=1)
        self.assertIs(brain.lattice, lattice)
        self.assertIn(INSPECTION_ACTIONS, brain.controllers)
        self.assertIn(INSPECTION_KEYS, brain.controllers)
        self.assertEqual(result["training_trials"], 12)
        for key in ("before", "after", "random", "remounted"):
            self.assertEqual(result[key]["agreeing_trials"], 32)
            self.assertEqual(result[key]["conflicting_trials"], 32)
        world = PlaqueWorld(21)
        before = deepcopy(brain.lattice.nodes)
        frozen_inspection(world, brain, world.visits(1, (False, True)), 22)
        self.assertEqual(before, brain.lattice.nodes)
        with self.assertRaises(ValueError):
            play_inspection(19, False, brain=brain, key_repetitions=0)

    def test_signaling_reuses_shared_brain_and_freezes_evaluation(self):
        brain = SpikingBrain((("a", "b"),), 17, plasticity="aversive")
        lattice = brain.lattice
        result = play_signaling(19, False, brain=brain, trials=4)
        self.assertIs(brain.lattice, lattice)
        self.assertIn(CHIRPS, brain.controllers)
        for key in ("before", "random", "trained", "switched", "random_switched", "adapted", "retained"):
            self.assertEqual(result[key]["trials"], 128)
        before = deepcopy(brain.lattice.nodes)
        frozen_signaling(brain, dict(zip(CHIRPS, ("amber", "blue", "none"))), 20)
        self.assertEqual(before, brain.lattice.nodes)
        with self.assertRaises(ValueError):
            play_signaling(19, False, brain=brain, trials=0)

    def test_fixed_lifetime_runs_multiple_environments_without_node_growth(self):
        result = run_fixed_lifetime(17, "off", 2, 2, 2, 1, door_rounds=1)
        self.assertLessEqual(result["nodes"], MAX_NODES)
        self.assertEqual(result["crossing"]["after_inspection"][1], 64)
        self.assertEqual(result["signaling_after_inspection"]["trials"], 128)
        self.assertEqual(result["dungeon_after_inspection"][1], 30)
        self.assertEqual(result["inspection"]["training_trials"], 12)
        self.assertEqual(result["crossing"]["after_doors"][1], 64)

    def test_fixed_lifetime_accepts_experimental_recurrence(self):
        result = run_fixed_lifetime(17, "off", 2, 2, 2, 1, door_rounds=1, recurrent_context=True)
        self.assertTrue(result["recurrent_context"])
        self.assertLessEqual(result["nodes"], MAX_NODES)
        self.assertEqual(result["crossing"]["after_doors"][1], 64)

    def test_delayed_door_does_not_repeat_the_sign_at_decision(self):
        brain = SpikingBrain((DOOR_KEYS,), 17)
        trial = Trial(0, 2, frozenset({"clutter"}))
        with patch.object(brain, "choose", wraps=brain.choose) as choose:
            door_trial(brain, trial, frozenset({"sign:1"}), DOOR_KEYS[0], learn=True)
        self.assertEqual(choose.call_args.args[0], DOOR | trial.clutter)
        self.assertEqual(choose.call_count, 1)
        report = play_doors(19, False, brain=brain, practice_rounds=1, reversal_rounds=1)
        for key in ("before", "random", "trained", "switched", "adapted", "retained"):
            self.assertEqual(report[key]["door_0_trials"], 48)
            self.assertEqual(report[key]["door_1_trials"], 48)

    def test_recurrent_door_episode_resets_and_learns_only_in_training(self):
        brain = SpikingBrain((DOOR_KEYS,), 17, recurrent_context=True)
        trial = Trial(0, 2, frozenset({"clutter"}))
        for learn in (True, False):
            with patch.object(brain.lattice, "reset_activity", wraps=brain.lattice.reset_activity) as reset, \
                    patch.object(brain.lattice, "tick", wraps=brain.lattice.tick) as tick:
                door_trial(brain, trial, frozenset({"sign:1"}), DOOR_KEYS[0], learn=learn)
            reset.assert_called_once()
            self.assertEqual([call.kwargs["learning"] for call in tick.call_args_list[2:4]], [learn, learn])

    def test_door_context_ablation_is_frozen_and_reported(self):
        brain = SpikingBrain((DOOR_KEYS,), 17, recurrent_context=True)
        report = play_doors(19, False, brain=brain, practice_rounds=1, reversal_rounds=1,
                            ablate_context=True)
        self.assertEqual(report["trained_reset"]["door_0_trials"], 48)
        self.assertEqual(report["adapted_reset"]["door_1_trials"], 48)

    def test_shell_game_presents_only_visible_cups_at_decision(self):
        from random import Random

        brain = SpikingBrain((CUPS,), 17)
        with patch.object(brain, "choose", wraps=brain.choose) as choose:
            shell_round(brain, Random(19), 3, 0, learn=True)
        cue = choose.call_args.args[0]
        self.assertTrue(all(mark.startswith("slot:") for mark in cue))
        self.assertNotIn("prize_here", cue)
        result = play_shells(19, False, brain=brain, rounds=1)
        for condition, stats in result["after"].items():
            self.assertEqual(stats["trials"], 20)
            self.assertEqual(result["training"][condition]["trials"], 1)

    def test_inspection_transfer_uses_fixed_shared_lattice(self):
        brain = FixedSensoryBrain((INSPECTION_ACTIONS, INSPECTION_KEYS), 17, channels=4)
        count = len(brain.lattice.nodes)
        result = play_inspection_transfer(19, False, brain=brain)
        self.assertEqual(len(brain.lattice.nodes), count)
        self.assertGreater(result["before"]["conflicting_trials"], 0)
        self.assertGreater(result["unfamiliar"]["agreeing_trials"], 0)
        self.assertEqual(result["nodes"], count)

    def test_distractor_scenes_are_not_repeated_at_decision(self):
        task = DISTRACTOR_TASKS[0]
        brain = SpikingBrain((task.actions,), 17)
        visit = SensoryWorld("test").visits(1, agreement=0)[0]
        with patch.object(brain, "choose", wraps=brain.choose) as choose:
            distractor_visit(brain, task, visit, task.actions[0], learn=True)
        self.assertEqual(choose.call_args.args[0], task.state)
        result = play_distractors(19, False, repetitions=1)
        self.assertEqual(len(result["tasks"]), 2)
        self.assertEqual(result["first_after_second"]["trials"], 48)

    def test_one_lifetime_exercises_crossing_temporal_and_playground(self):
        for isolated in (False, True):
            result = run_lifetime(17, 2, 2, 2, isolated=isolated)
            self.assertEqual(set(result["scores"]), {"untrained", "after_crossing", "after_temporal",
                                                     "after_playground", "context_reset"})
            for scores in result["scores"].values():
                self.assertEqual(scores["crossing"][1], 64)
                self.assertEqual(scores["temporal"][1], 48)
            self.assertEqual(set(result["social_after"]), {"grove", "vault", "bench"})
