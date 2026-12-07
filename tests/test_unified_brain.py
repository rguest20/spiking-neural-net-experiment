import unittest
from copy import deepcopy
from unittest.mock import patch

from brain import SpikingBrain
from brain.temporal_context import TemporalReservoir
from experiments.games.delayed_coordination import PULSES, attach
from experiments.games.playground import Config, ENTRIES, Rules, pair
from experiments.games.playground_report import balanced, details, game
from experiments.unified_brain import run
from experiments.unified_temporal import run as run_temporal
from experiments.unified_lifetime import run as run_lifetime


class UnifiedBrainTests(unittest.TestCase):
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

    def test_register_group_preserves_state_and_shared_channels_with_an_attached_reservoir(self):
        first, second = ("a", "b"), ("x", "y")
        brain = SpikingBrain((first,), 17)
        brain.choose(frozenset({"cue"}), first, learn=True)
        brain.feedback(1, terminal=True)
        reservoir = TemporalReservoir.attach(brain, first, 18)
        receptor = brain.receptors[first, ("cue",)]
        relay, = brain.lattice.nodes[receptor].neighbours
        before = deepcopy(brain.lattice.nodes[relay].links)
        lattice = brain.lattice
        brain.register_action_group(second)
        self.assertIs(brain.lattice, lattice)
        self.assertEqual(brain.receptors[second, ("cue",)], receptor)
        self.assertTrue(set(reservoir.cells).isdisjoint(brain.controllers[second].motors))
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

    def test_temporal_context_silences_all_motors_on_the_shared_lattice(self):
        first, second = ("a", "b"), ("x", "y")
        brain = SpikingBrain((first, second), 17)
        reservoir = TemporalReservoir.attach(brain, first, 18)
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
            reservoir.present(brain, first, frozenset({"event"}), gap=3)
        self.assertTrue(any(spikes.intersection(reservoir.cells) for spikes in fired))
        self.assertTrue(all(spikes.isdisjoint(motors) for spikes in fired))
        brain.motor_step(first, learn=True)
        brain.feedback(1, terminal=True)
        brain.choose(frozenset({"event"}), second, learn=True)
        brain.feedback(1, terminal=True)
        self.assertTrue(set(reservoir.cells).issubset(brain.lattice.nodes))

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
        reservoir = TemporalReservoir.attach(brain, first, 18)
        reservoir.present(brain, first, frozenset({"cue"}), learn=True)
        for relay in relays:
            self.assertTrue(set(brain.lattice.nodes[relay].links).intersection(reservoir.cells))
        before = len(brain.lattice.nodes)
        brain.choose(frozenset({"unknown"}), second, learn=False)
        self.assertEqual(len(brain.lattice.nodes), before)

    def test_invalid_relay_counts_are_rejected(self):
        for count in (0, -1, 1.5, True):
            with self.subTest(count=count), self.assertRaises(ValueError):
                SpikingBrain((("a", "b"),), 17, relay_copies=count)

    def test_wider_brain_connects_signal_memory_to_existing_and_new_copies(self):
        brain = SpikingBrain((ENTRIES,), 17, relay_copies=2)
        pulse = PULSES[0]
        brain.choose(frozenset({pulse}), ENTRIES, learn=True)
        brain.feedback(1, terminal=True)
        memory = attach(brain)
        receptor = brain.receptors[ENTRIES, (pulse,)]
        self.assertTrue(set(brain._receptor_positions(receptor)) <= brain.lattice.nodes[memory.outputs[pulse]].links.keys())
        brain.choose_recalled_signal(frozenset({pulse, "context"}), ENTRIES, memory, learn=True)
        receptor = brain.receptors[ENTRIES, tuple(sorted((pulse, "context")))]
        self.assertTrue(set(brain._receptor_positions(receptor)) <= brain.lattice.nodes[memory.outputs[pulse]].links.keys())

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
                                           "after_interleaving", "reservoir_inputs_cut"})
            for score in scores.values():
                self.assertEqual(score["temporal_total"], 48)
                self.assertEqual(score["vault_total"], 36)

    def test_lifetime_can_continue_into_relational_games(self):
        result = run_lifetime(17, 2, 2, 2, relational_trials=2, refresh_trials=2,
                              relay_copies=2, reservoir_cells=8)
        self.assertIn("after_relational", result["scores"])
        self.assertIn("after_refresh", result["scores"])
        self.assertEqual(result["matching_after_delayed"][1], 64)
        self.assertIn("social_after_relational", result)
        self.assertEqual(result["matching_after_refresh"][1], 64)

    def test_one_lifetime_exercises_crossing_temporal_and_playground(self):
        for isolated in (False, True):
            result = run_lifetime(17, 2, 2, 2, isolated=isolated)
            self.assertEqual(set(result["scores"]), {"untrained", "after_crossing", "after_temporal",
                                                     "after_playground", "reservoir_inputs_cut"})
            for scores in result["scores"].values():
                self.assertEqual(scores["crossing"][1], 64)
                self.assertEqual(scores["temporal"][1], 48)
            self.assertEqual(set(result["social_after"]), {"grove", "vault", "bench"})
