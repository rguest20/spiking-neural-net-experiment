import unittest
from copy import deepcopy
from unittest.mock import patch

from brain import RustSpikingBrain, create_brain
from brain.research import Research
from experiments.associative_memory import (
    MENU,
    PAIRED_SLOTS,
    PROBE_TICKS,
    STIMULI,
    UNPAIRED_SLOTS,
    anatomy,
    channel_counts,
    familiarize,
    frozen_probe,
    game_comparison,
    new_brain,
    raw_features,
    recurrent_weights,
    run_seed,
    schedule_exposures,
    train_schedule,
    _probe_direct,
)


def receptors(brain):
    """Grown sensory channels as (action group, key) pairs."""
    return {(brain.menus[menu], key) for menu, key in brain.research.state.receptors}


def nodes(brain):
    return brain.research.nodes.items()


def link_state(brain):
    return {
        source: {
            target: (link.weight, link.plastic, link.labile, link.stable, link.fast, link.contradictions)
            for target, link in node.links.items()
        }
        for source, node in nodes(brain)
    }


class AssociativeMemoryControlTests(unittest.TestCase):
    def test_paired_and_unpaired_budgets_match_without_requiring_recall(self):
        repeats = 2
        self.assertEqual(len(PAIRED_SLOTS), len(UNPAIRED_SLOTS))
        self.assertEqual(
            schedule_exposures(PAIRED_SLOTS, repeats),
            schedule_exposures(UNPAIRED_SLOTS, repeats),
        )
        self.assertEqual(len(raw_features(("A", "B"))), 6)
        self.assertTrue(all(len(features) == 3 for features in STIMULI.values()))

        initial = new_brain(17)
        initial_nodes = set(initial.research.nodes)
        initial_receptors = receptors(initial)
        self.assertEqual(len(initial_nodes), 5)  # includes one fixed conflict monitor
        self.assertEqual(initial_receptors, {(MENU, ())})
        self.assertEqual(channel_counts(initial), {"singletons": 0, "pairs": 0, "total": 1})
        familiarization = familiarize(initial)
        self.assertEqual(familiarization["slots"], 4)
        self.assertEqual(familiarization["neural_ticks"], 20)
        self.assertEqual(channel_counts(initial)["singletons"], 12)
        self.assertGreater(len(initial.research.nodes), len(initial_nodes))
        self.assertGreater(len(receptors(initial)), len(initial_receptors))
        self.assertFalse(any(key == ("E:0",) for _, key in receptors(initial)))
        self.assertFalse(any(key == ("E:0", "F:0") for _, key in receptors(initial)))

        paired = deepcopy(initial)
        unpaired = deepcopy(initial)
        familiarized_receptors = receptors(paired)
        self.assertEqual(receptors(unpaired), familiarized_receptors)
        self.assertEqual(set(unpaired.research.nodes), set(paired.research.nodes))
        self.assertEqual(recurrent_weights(unpaired), recurrent_weights(paired))
        novel = frozen_probe(initial, "E")
        self.assertEqual(novel["missing_cue_features"], ["E:0", "E:1"])
        self.assertEqual(novel["coverage"]["E"]["available"], 0)
        self.assertIsNone(novel["coverage"]["E"]["fraction"])
        self.assertEqual(novel["frozen_growth"]["new_receptors"], 0)
        self.assertEqual(novel["frozen_growth"]["new_nodes"], 0)
        train_schedule(paired, PAIRED_SLOTS, repeats)
        train_schedule(unpaired, UNPAIRED_SLOTS, repeats)
        self.assertEqual(receptors(paired) & familiarized_receptors, familiarized_receptors)
        self.assertEqual(receptors(unpaired) & familiarized_receptors, familiarized_receptors)

        result = run_seed(17, repeats)

        self.assertTrue(result["controls"]["paired_unpaired_raw_exposures_match"])
        self.assertEqual(result["shape"]["singleton_coverage_cells"], 16)
        self.assertEqual(
            result["probes"]["natural_carried_state"]["paired"]["A"]["window_ticks"],
            PROBE_TICKS,
        )
        novel_report = result["probes"]["natural_carried_state"]["paired_novel_E_before_interference"]
        self.assertEqual(novel_report["missing_cue_features"], ["E:0", "E:1"])
        self.assertEqual(novel_report["frozen_growth"]["new_receptors"], 0)
        self.assertEqual(novel_report["frozen_growth"]["new_nodes"], 0)
        cleared_novel = result["probes"]["context_cleared"]["paired_novel_E_before_interference"]
        self.assertTrue(cleared_novel["clear_context"])
        training = result["timings"]["training"]
        self.assertEqual(training["paired"]["slots"], training["unpaired"]["slots"])
        self.assertEqual(training["paired"]["neural_ticks"], training["unpaired"]["neural_ticks"])
        self.assertIn("pairs", training["paired"]["channel_growth"])
        interference = result["timings"]["interference_training"]
        self.assertEqual(interference["channel_growth"]["singletons"], 6)

    def test_frozen_probe_does_not_change_trained_synapses_or_topology(self):
        brain = new_brain(29)
        familiarize(brain)
        train_schedule(brain, PAIRED_SLOTS, 1)
        before_nodes = set(brain.research.nodes)
        before_receptors = receptors(brain)
        before_weights = recurrent_weights(brain)
        before_links = link_state(brain)
        before_anatomy = anatomy(brain)
        lattice = brain.research.lattice
        before_state = {
            "clock": lattice.clock,
            "context_generation": lattice.context_generation,
            "spikes": brain.research.spikes,
            "nodes": {
                position: (node.potential, node.refractory, node.adaptation, node.threshold)
                for position, node in nodes(brain)
            },
        }

        frozen_probe(brain, "A")

        lattice = brain.research.lattice
        self.assertEqual(set(brain.research.nodes), before_nodes)
        self.assertEqual(receptors(brain), before_receptors)
        self.assertEqual(recurrent_weights(brain), before_weights)
        self.assertEqual(link_state(brain), before_links)
        self.assertEqual(anatomy(brain), before_anatomy)
        self.assertEqual(lattice.clock, before_state["clock"])
        self.assertEqual(lattice.context_generation, before_state["context_generation"])
        self.assertEqual(brain.research.spikes, before_state["spikes"])
        self.assertEqual(
            {
                position: (node.potential, node.refractory, node.adaptation, node.threshold)
                for position, node in nodes(brain)
            },
            before_state["nodes"],
        )

        probe_clone = deepcopy(brain)
        probe_weights = link_state(probe_clone)
        probe_thresholds = {position: node.threshold for position, node in nodes(probe_clone)}
        probe_inhibitory_activity = {position: node.target_activity for position, node in nodes(probe_clone)}
        probe_association_dirty = {position: set(node.association_dirty) for position, node in nodes(probe_clone)}
        probe_lattice = probe_clone.research.lattice
        probe_wake_activity = probe_lattice.wake_activity
        probe_reference_thresholds = probe_lattice.reference_thresholds
        _probe_direct(probe_clone, "A")
        self.assertEqual(link_state(probe_clone), probe_weights)
        self.assertEqual({position: node.threshold for position, node in nodes(probe_clone)}, probe_thresholds)
        self.assertEqual({position: node.target_activity for position, node in nodes(probe_clone)},
                         probe_inhibitory_activity)
        self.assertEqual({position: set(node.association_dirty) for position, node in nodes(probe_clone)},
                         probe_association_dirty)
        probe_lattice = probe_clone.research.lattice
        self.assertEqual(probe_lattice.wake_activity, probe_wake_activity)
        self.assertEqual(probe_lattice.reference_thresholds, probe_reference_thresholds)
        self.assertFalse(probe_lattice.intrinsic_learning)

    def test_natural_and_context_cleared_probes_are_separate_clones(self):
        brain = new_brain(29)
        familiarize(brain)
        train_schedule(brain, PAIRED_SLOTS, 1)
        original_context = brain.research.lattice.context_generation
        ablated_clones = []
        ablate_context = RustSpikingBrain.ablate_context

        def record_ablation(clone):
            ablated_clones.append(clone)
            return ablate_context(clone)

        with (
            patch.object(RustSpikingBrain, "start_episode", side_effect=AssertionError),
            patch.object(RustSpikingBrain, "ablate_context", record_ablation),
        ):
            natural = frozen_probe(brain, "A", clear_context=False)
            self.assertEqual(ablated_clones, [])
            cleared = frozen_probe(brain, "A", clear_context=True)

        self.assertFalse(natural["clear_context"])
        self.assertTrue(cleared["clear_context"])
        self.assertEqual(len(ablated_clones), 1)
        self.assertIsNot(ablated_clones[0], brain)
        self.assertEqual(brain.research.lattice.context_generation, original_context)

    def test_gap_tick_budget_is_applied_to_every_schedule(self):
        gap_ticks = 12
        result = run_seed(17, 1, gap_ticks=gap_ticks)
        expected_ticks = 4 * (2 + gap_ticks)
        self.assertEqual(result["gap_ticks"], gap_ticks)
        self.assertEqual(result["timings"]["familiarization"]["neural_ticks"], expected_ticks)
        for condition in ("unpaired", "AB_only", "paired"):
            self.assertEqual(result["timings"]["training"][condition]["neural_ticks"], expected_ticks)
        self.assertEqual(result["timings"]["interference_training"]["neural_ticks"], expected_ticks)

    def test_ordinary_training_and_game_adapter_do_not_call_external_resets_or_sleep(self):
        forbidden = AssertionError("ordinary experience must not reset or sleep")
        with (
            patch.object(RustSpikingBrain, "start_episode", side_effect=forbidden),
            patch.object(RustSpikingBrain, "ablate_context", side_effect=forbidden),
            patch.object(RustSpikingBrain, "sleep", side_effect=forbidden),
            patch.object(RustSpikingBrain, "reset_activity", side_effect=forbidden),
            patch.object(Research, "reset_activity", side_effect=forbidden),
            patch.object(Research, "reset_context", side_effect=forbidden),
        ):
            brain = new_brain(47)
            familiarize(brain)
            train_schedule(brain, PAIRED_SLOTS, 1)

        with (
            patch.object(RustSpikingBrain, "start_episode", side_effect=forbidden),
            patch.object(RustSpikingBrain, "ablate_context", side_effect=forbidden),
            patch.object(RustSpikingBrain, "sleep", side_effect=forbidden),
        ):
            result = game_comparison(47, 1)
        self.assertTrue(result["schedule_matched"])


if __name__ == "__main__":
    unittest.main()


class EvidenceAndReadoutTests(unittest.TestCase):
    MENU = ("a", "b")

    def _trained(self, predictive):
        brain = create_brain((self.MENU,), 17, associative=True, predictive_associations=predictive)
        for _ in range(12):
            brain.sense(frozenset({"x1", "x2", "y"}), self.MENU, learn=True)
            brain.advance(self.MENU, 3, learn=True)
        cues = [(-1, brain.research.receptor(self.MENU, (label,))[1]) for label in ("x1", "x2")]
        target = (-1, brain.research.receptor(self.MENU, ("y",))[1])
        return brain, cues, target

    def _completion(self, predictive):
        brain, cues, target = self._trained(predictive)
        weight = lambda: sum(brain.research.link(cue, target).weight for cue in cues
                             if brain.research.link(cue, target) is not None)
        before, completions = weight(), 0
        for _ in range(12):
            brain.sense(frozenset({"x1", "x2"}), self.MENU, learn=True)
            for _ in range(3):
                brain.advance(self.MENU, 1, learn=True)
                completions += target in brain.research.spikes
        return before, weight(), completions

    def test_unsupported_completion_during_observation_weakens_its_contacts(self):
        before, after, completions = self._completion(False)
        self.assertEqual(after, before)
        self.assertGreater(completions, 6)
        before, after, completions = self._completion(True)
        self.assertGreater(before, 0)
        self.assertLess(after, before)
        self.assertLess(completions, 6)

    def test_quiet_time_does_not_potentiate_evidence_gated_associations(self):
        brain, cues, target = self._trained(True)
        before = [brain.research.link(cue, target).weight for cue in cues]
        brain.advance(self.MENU, 40, learn=True)
        self.assertTrue(all(brain.research.link(cue, target).weight <= weight
                            for cue, weight in zip(cues, before)))

    def test_slow_readout_current_and_its_context_lesion(self):
        for decay in (None, 0.5):
            brain = create_brain((self.MENU,), 17, associative=True, readout_decay=decay)
            brain.sense(frozenset({"light"}), self.MENU, learn=True)
            brain.sense(frozenset({"bell"}), self.MENU, learn=True)
            light = (-1, brain.research.receptor(self.MENU, ("light",))[1])
            self.assertNotIn(light, brain.research.spikes)
            sources = brain.research.state.readout_sources
            if decay is None:
                self.assertNotIn(light, sources)
            else:
                self.assertTrue(0 < sources[light] < 1)
                clone = deepcopy(brain)
                clone.ablate_context()
                self.assertNotIn(light, clone.research.state.readout_sources)
        with self.assertRaises(ValueError):
            create_brain((self.MENU,), 17, associative=True, readout_decay=1.0)
        with self.assertRaises(ValueError):
            create_brain((self.MENU,), 17, readout_decay=0.5)
