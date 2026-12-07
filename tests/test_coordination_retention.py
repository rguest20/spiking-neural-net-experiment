from collections import Counter
from copy import deepcopy
from random import Random
from unittest import TestCase

from experiments.games.coordination_retention import (
    ROTATED, evaluate, practice, probe_checkpoint, probe_scenes, relay_contacts, scene, scores,
    with_original_inhibition, with_original_shared_excitation,
)
from experiments.games.playground import Config, STATIONS
from experiments.games.playground_report import game


class CoordinationRetentionTests(TestCase):
    def test_cue_is_private_and_probe_panels_cover_each_direction(self):
        examples = probe_scenes(17, 2, annex=True)
        self.assertEqual(Counter((example.cue, example.informed) for example in examples),
                         Counter({(goal, informed): 2 for goal in range(3) for informed in range(2)}))
        for example in examples:
            cues = example.observations()
            private = f"spotlight:{STATIONS[example.cue]}"
            self.assertIn(private, cues[example.informed])
            self.assertNotIn(private, cues[1 - example.informed])
            for cue in cues:
                self.assertIn("room:annex", cue)
                self.assertTrue(all(int(mark.split(":")[1]) >= 8 for mark in cue if mark.startswith("clutter:")))
        known = scene(Random(17), 0, 1)
        self.assertTrue(all(int(mark.split(":")[1]) < 8 for marks in known.clutter for mark in marks))
        marked = scene(Random(17), 0, 1, room_cues="marked")
        self.assertTrue(all("room:main" in cue for cue in marked.observations()))
        self.assertTrue(all("room:main" not in cue for cue in known.observations()))
        main = scene(Random(17), 0, 1, room_cues="distinct").observations()
        other = scene(Random(17), 0, 1, room_cues="distinct", annex=True).observations()
        self.assertTrue(all(mark.startswith(("spotlight:", "clutter:")) for mark in main[1] & other[1]))

    def test_frozen_and_historical_partner_probes_leave_training_states_intact(self):
        config = Config(exploration="homeostatic")
        sim = game(17, config)
        practice(sim, Random(17), 0, 6, sleep_every=2)
        reference = deepcopy(sim.agents)
        practice(sim, Random(29), 6, 4, sleep_every=2, phase="interleaved")
        before = [(brain.rng.getstate(), brain.motor_bias.copy(), brain.decisions) for brain in sim.agents]
        examples = probe_scenes(17, 1)
        early, transcript = evaluate(reference, config, examples, 17)
        result = probe_checkpoint(reference, sim.agents, config, examples, 17, early, transcript)
        self.assertEqual(set(result["pairs"]), {
            "current", "old-a", "old-b", "old-bias", "disconnected", "shuffled", "mute-a", "mute-b",
        })
        self.assertEqual(result["roles"]["A"]["receiver_total"], 15)
        self.assertEqual(before, [(brain.rng.getstate(), brain.motor_bias, brain.decisions) for brain in sim.agents])

    def test_retention_counts_previously_correct_probes_and_scorer_can_change_mapping(self):
        config = Config()
        examples = probe_scenes(17, 1)
        originals = [(True, True)] + [(False, True)] * 5
        current = [(False, True), (True, True)] + [(False, True)] * 4
        cells = scores(examples, current, originals)
        self.assertEqual(cells["A:grove"]["old_correct"], 1)
        self.assertEqual(cells["A:grove"]["retained"], 0)
        self.assertEqual(cells["A:vault"]["joint"], 1)
        self.assertEqual(cells["A:vault"]["retained"], 0)
        pair = game(17, config).agents
        direct, frames = evaluate(pair, config, examples, 17)
        rotated, rotated_frames = evaluate(pair, config, examples, 17, mapping=ROTATED)
        self.assertEqual(frames, rotated_frames)
        self.assertNotEqual(direct, rotated)

    def test_frozen_local_inhibition_intervention_leaves_excitatory_weights_alone(self):
        config = Config(exploration="local-homeostatic")
        reference = game(17, config).agents
        current = deepcopy(reference)
        for agents, keys in ((reference, ("first", "second")), (current, ("second", "first", "extra"))):
            brain = agents[0]
            menu = next(iter(brain.controllers))
            for key in keys:
                brain._encode(frozenset({key}), menu, grow=True)

        def contact(agents, key):
            brain = agents[0]
            menu = next(iter(brain.controllers))
            receptor = brain.receptors[menu, (key,)]
            relay, = brain.lattice.nodes[receptor].neighbours
            return brain.lattice.nodes[relay].links[brain.controllers[menu].motors[0]]

        contact(reference, "first").motor_inhibition = 0.5
        contact(current, "first").motor_inhibition = -0.2
        contact(current, "first").weight = 0.65
        contact(current, "extra").motor_inhibition = 0.3
        restored = with_original_inhibition(reference, current)
        self.assertEqual(contact(restored, "first").motor_inhibition, 0.5)
        self.assertEqual(contact(restored, "first").weight, 0.65)
        self.assertEqual(contact(restored, "extra").motor_inhibition, 0.0)
        self.assertEqual(contact(current, "first").motor_inhibition, -0.2)

    def test_shared_excitation_intervention_leaves_room_specific_contacts_alone(self):
        reference = game(17, Config()).agents
        current = deepcopy(reference)
        menu = next(iter(current[0].controllers))
        target = current[0].controllers[menu].motors[0]
        common = menu, ("shared",)
        room = menu, ("room:annex",)
        recent = menu, ("new_shared",)
        for brain in (reference[0], current[0]):
            brain._encode(frozenset(common[1] + room[1]), menu, grow=True)
        current[0]._encode(frozenset(recent[1]), menu, grow=True)
        relay_contacts(reference[0], common)[target].weight = 0.5
        relay_contacts(reference[0], room)[target].weight = 0.4
        for key in (common, room, recent):
            relay_contacts(current[0], key)[target].weight = 0.2
        restored = with_original_shared_excitation(reference, current, "marked")
        self.assertEqual(relay_contacts(restored[0], common)[target].weight, 0.5)
        self.assertEqual(relay_contacts(restored[0], room)[target].weight, 0.2)
        self.assertEqual(relay_contacts(restored[0], recent)[target].weight, 0.0)
        self.assertEqual(relay_contacts(current[0], common)[target].weight, 0.2)


class DelayedCoordinationTests(TestCase):
    def test_synaptic_component_probe_changes_only_a_frozen_copy(self):
        from experiments.games.delayed_coordination import retaining_only

        agents = game(17, Config()).agents
        menu = next(iter(agents[0].controllers))
        target = agents[0].controllers[menu].motors[0]
        key = menu, ()
        link = relay_contacts(agents[0], key)[target]
        link.stable, link.labile = 0.5, 0.15
        link.refresh_weight()
        retained = retaining_only(agents, "labile")
        self.assertEqual(relay_contacts(retained[0], key)[target].weight, 0.15)
        self.assertEqual(link.weight, 0.5)

    def test_delayed_probes_compare_recurrent_and_activity_reset_controls_without_training(self):
        from experiments.games.delayed_coordination import delayed_probes

        config = Config(exploration="leaky-homeostatic")
        sim = game(17, config)
        practice(sim, Random(17), 0, 6, sleep_every=2)
        examples = probe_scenes(17, 2)
        before = [(agent.rng.getstate(), len(agent.lattice.nodes),
                   tuple((source, target, link.weight)
                         for source, node in agent.lattice.nodes.items()
                         for target, link in node.links.items()))
                  for agent in sim.agents]
        results = delayed_probes(sim.agents, config, examples, 19, (12,))
        self.assertEqual(set(results["delays"][12]),
                         {"recurrent", "recurrent_same_choice", "activity_reset", "activity_reset_same_choice"})
        self.assertTrue(all(0 <= results["delays"][12][name] <= len(examples)
                            for name in ("recurrent_same_choice", "activity_reset_same_choice")))
        self.assertEqual(before, [(agent.rng.getstate(), len(agent.lattice.nodes),
                                   tuple((source, target, link.weight)
                                         for source, node in agent.lattice.nodes.items()
                                         for target, link in node.links.items()))
                                  for agent in sim.agents])

    def test_task_specific_signal_memory_circuit_api_is_removed(self):
        import importlib.util
        from brain.cooperative import CooperativeBrain
        from experiments.games import delayed_coordination

        self.assertFalse(hasattr(CooperativeBrain, "choose_recalled_signal"))
        self.assertFalse(hasattr(delayed_coordination, "attach"))
        self.assertIsNone(importlib.util.find_spec("brain.signal_memory"))

    def test_delayed_training_runs_through_recurrent_signal_presentation(self):
        from experiments.games.delayed_coordination import train_delayed_actions

        config = Config(exploration="leaky-homeostatic")
        sim = game(17, config)
        choose = train_delayed_actions(sim.agents, 2)
        practice(sim, Random(18), 0, 2, sleep_every=0, choose_actions=choose)
