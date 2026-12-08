from collections import Counter
from copy import deepcopy
from random import Random
from unittest import TestCase

from experiments.games.coordination_retention import (
    ROTATED, evaluate, practice, probe_checkpoint, probe_scenes, receptor_relay, relay_contacts, scene, scores,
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
        before = [(brain.rng.getstate(), brain.research.state.motor_bias, brain.decisions) for brain in sim.agents]
        examples = probe_scenes(17, 1)
        early, transcript = evaluate(reference, config, examples, 17)
        result = probe_checkpoint(reference, sim.agents, config, examples, 17, early, transcript)
        self.assertEqual(set(result["pairs"]), {
            "current", "old-a", "old-b", "old-bias", "disconnected", "shuffled", "mute-a", "mute-b",
        })
        self.assertEqual(result["roles"]["A"]["receiver_total"], 15)
        self.assertEqual(before, [(brain.rng.getstate(), brain.research.state.motor_bias, brain.decisions)
                                  for brain in sim.agents])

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
            for key in keys:
                brain.research.encode(frozenset({key}), brain.menus[0], grow=True)

        def edge(agents, key):
            brain = agents[0]
            receptor = brain.research.receptor(brain.menus[0], (key,))
            relay, = brain.research.nodes[receptor].neighbours
            return relay, brain.research.motors(brain.menus[0])[0]

        def contact(agents, key):
            return agents[0].research.link(*edge(agents, key))

        reference[0].research.set_link(*edge(reference, "first"), motor_inhibition=0.5)
        current[0].research.set_link(*edge(current, "first"), motor_inhibition=-0.2, weight=0.65)
        current[0].research.set_link(*edge(current, "extra"), motor_inhibition=0.3)
        restored = with_original_inhibition(reference, current)
        self.assertEqual(contact(restored, "first").motor_inhibition, 0.5)
        self.assertEqual(contact(restored, "first").weight, 0.65)
        self.assertEqual(contact(restored, "extra").motor_inhibition, 0.0)
        self.assertEqual(contact(current, "first").motor_inhibition, -0.2)

    def test_shared_excitation_intervention_leaves_room_specific_contacts_alone(self):
        reference = game(17, Config()).agents
        current = deepcopy(reference)
        menu = current[0].menus[0]
        target = current[0].research.motors(menu)[0]
        common = 0, ("shared",)
        room = 0, ("room:annex",)
        recent = 0, ("new_shared",)
        for brain in (reference[0], current[0]):
            brain.research.encode(frozenset(common[1] + room[1]), menu, grow=True)
        current[0].research.encode(frozenset(recent[1]), menu, grow=True)
        reference[0].research.set_link(receptor_relay(reference[0], common), target, weight=0.5)
        reference[0].research.set_link(receptor_relay(reference[0], room), target, weight=0.4)
        for key in (common, room, recent):
            current[0].research.set_link(receptor_relay(current[0], key), target, weight=0.2)
        restored = with_original_shared_excitation(reference, current, "marked")
        self.assertEqual(relay_contacts(restored[0], common)[target].weight, 0.5)
        self.assertEqual(relay_contacts(restored[0], room)[target].weight, 0.2)
        self.assertEqual(relay_contacts(restored[0], recent)[target].weight, 0.0)
        self.assertEqual(relay_contacts(current[0], common)[target].weight, 0.2)


class DelayedCoordinationTests(TestCase):
    def test_synaptic_component_probe_changes_only_a_frozen_copy(self):
        from experiments.games.delayed_coordination import retaining_only

        agents = game(17, Config()).agents
        target = agents[0].research.motors(agents[0].menus[0])[0]
        key = 0, ()
        agents[0].research.set_link(receptor_relay(agents[0], key), target, stable=0.5, labile=0.15, refresh=True)
        retained = retaining_only(agents, "labile")
        self.assertEqual(relay_contacts(retained[0], key)[target].weight, 0.15)
        self.assertEqual(relay_contacts(agents[0], key)[target].weight, 0.5)

    def test_delayed_probes_compare_recurrent_and_activity_reset_controls_without_training(self):
        from experiments.games.delayed_coordination import delayed_probes

        config = Config(exploration="leaky-homeostatic")
        sim = game(17, config)
        practice(sim, Random(17), 0, 6, sleep_every=2)
        examples = probe_scenes(17, 2)
        def state(agent):
            return (agent.rng.getstate(), len(agent.research.nodes),
                    tuple((source, target, link.weight)
                          for source, node in agent.research.nodes.items()
                          for target, link in node.links.items()))

        before = [state(agent) for agent in sim.agents]
        results = delayed_probes(sim.agents, config, examples, 19, (12,))
        self.assertEqual(set(results["delays"][12]),
                         {"recurrent", "recurrent_same_choice", "activity_reset", "activity_reset_same_choice"})
        self.assertTrue(all(0 <= results["delays"][12][name] <= len(examples)
                            for name in ("recurrent_same_choice", "activity_reset_same_choice")))
        self.assertEqual(before, [state(agent) for agent in sim.agents])

    def test_task_specific_signal_memory_circuit_api_is_removed(self):
        import importlib.util
        from brain import RustSpikingBrain
        from experiments.games import delayed_coordination

        self.assertFalse(hasattr(RustSpikingBrain, "choose_recalled_signal"))
        self.assertFalse(hasattr(delayed_coordination, "attach"))
        self.assertIsNone(importlib.util.find_spec("brain.signal_memory"))

    def test_delayed_training_runs_through_recurrent_signal_presentation(self):
        from experiments.games.delayed_coordination import train_delayed_actions

        config = Config(exploration="leaky-homeostatic")
        sim = game(17, config)
        choose = train_delayed_actions(sim.agents, 2)
        practice(sim, Random(18), 0, 2, sleep_every=0, choose_actions=choose)
