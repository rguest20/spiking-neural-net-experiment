"""Developing-brain behaviour through create_brain and read-only research views.

Mechanism tests that need hand-built circuits or privileged state without a
research intervention (conjunction growth statistics, reward-system option
plumbing, absolute surprise, action expectations, association consolidation
tags and the prediction circuit) live in engine/tests/developing_brain.rs.
"""

import copy
import unittest

from brain import create_brain
from brain.options import SYSTEMS


MENU = ("left", "right")


def relay(brain, label, menu=MENU):
    return (-1, brain.research.receptor(menu, (label,))[1])


def channel_keys(brain):
    return {key for key, _ in brain.research.channels()}


def persistent_state(brain):
    # Effective weight includes the transient fast component, which the
    # scientific context lesion clears; learned components are compared instead.
    return {
        source: (
            node.threshold, node.membrane_retention, node.potentiation_rate,
            tuple((target, None if link.kind == "credit" else link.weight, link.labile,
                   link.stable, link.contradictions)
                  for target, link in node.links.items()),
        )
        for source, node in brain.research.nodes.items()
    }


class DevelopingBrainTests(unittest.TestCase):
    def test_options_and_experience_driven_growth(self):
        for invalid in (("unknown",), ("reward", "reward"), ["reward"]):
            with self.subTest(systems=invalid), self.assertRaises(ValueError):
                create_brain((MENU,), 17, systems=invalid)
        with self.assertRaises(ValueError):
            create_brain((MENU,), 17, systems=SYSTEMS, recurrent_context=True)
        brain = create_brain((MENU,), 17, systems=SYSTEMS)
        self.assertEqual(channel_keys(brain), {()})
        brain.sense(frozenset({"A", "B"}), MENU, learn=True)
        self.assertEqual(channel_keys(brain), {(), ("A",), ("B",)})
        self.assertEqual(len(brain.research.prediction.feature_nodes), 2)
        brain.register_action_group(("inspect", "pass"))
        self.assertEqual(len(brain.research.prediction.motor_nodes), 4)
        self.assertIn(brain.choose(frozenset({"A"}), ("inspect", "pass"), learn=True),
                      ("inspect", "pass"))

    def test_reward_credit_defaults_and_legacy_comparison(self):
        for options in ({"reward_pairing_decay": 1.5}, {"reward_pairing_decay": True},
                        {"reward_tag_capture": -0.1}, {"reward_tag_capture": float("nan")}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                create_brain((MENU,), 17, systems=SYSTEMS, **options)
        # The resolved reward-system constants are checked in engine/tests/developing_brain.rs.
        with self.assertRaises(ValueError):
            create_brain((MENU,), 17, systems=SYSTEMS, reward_reconsolidation=None)

    def test_bias_credit_and_inhibitory_readout_growth(self):
        brain = create_brain((MENU,), 17, systems=("reward",), inhibitory_readout=True)
        reward = brain.research.reward
        bias = (-1, brain.research.receptor(MENU, ())[1])
        self.assertIn(bias, reward.sources)
        self.assertNotIn(reward.positive, brain.research.nodes[bias].links)
        self.assertNotIn(bias, create_brain((MENU,), 17, systems=("reward",),
                                            bias_credit=False).research.reward.sources)
        self.assertFalse(brain.research.state.interneurons)
        brain.sense(frozenset({"A"}), MENU, learn=True)
        interneuron = (-7, brain.research.receptor(MENU, ("A",))[1])
        self.assertIn(interneuron, brain.research.state.interneurons)
        self.assertIn(interneuron, brain.research.spikes)
        self.assertTrue(all(link.weight == 0.0 for link in brain.research.nodes[interneuron].links.values()))
        brain.register_action_group(("inspect", "pass"))
        self.assertEqual(len(brain.research.nodes[interneuron].links), len(MENU) + 2)
        with self.assertRaises(ValueError):
            create_brain((MENU,), 17, systems=("replay",), inhibitory_readout=True)

    def test_surprise_scaled_exploration_tracks_unexpected_errors(self):
        brain = create_brain((MENU,), 17, systems=("reward",), surprise_exploration=3.0)
        self.assertEqual(brain.research.state.exploration_scale, 1.0)
        for _ in range(4):
            brain.choose(frozenset({"A"}), MENU, learn=True)
            brain.feedback(-1.0, terminal=True)
        surprised = brain.research.state.exploration_scale
        self.assertGreater(surprised, 1.0)
        self.assertAlmostEqual(surprised, 1.0 + 3.0 * brain.research.reward.volatility)
        # Absolute surprise needs an injected fast surprise: see engine/tests/developing_brain.rs.
        clone = copy.deepcopy(brain)
        clone.ablate_context()
        self.assertEqual(clone.research.state.exploration_scale, 1.0)
        self.assertEqual(create_brain((MENU,), 17, systems=("reward",)).research.state.exploration_scale, 1.0)
        for options in ({"surprise_exploration": -1.0}, {"surprise_exploration": 1.0, "surprise_mode": "x"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                create_brain((MENU,), 17, systems=("reward",), **options)
        with self.assertRaises(ValueError):
            create_brain((MENU,), 17, systems=("replay",), surprise_exploration=1.0)

    def test_conjunction_cells_grow_from_consistent_error_and_need_both_parents(self):
        # Pair statistics of ConjunctionGrowth are unit-tested in engine/tests/developing_brain.rs.
        # A and B alone are rewarded but together punished: additive predictions keep failing on the pair.
        brain = create_brain((MENU,), 17, systems=("reward",), conjunctions=True)
        for _ in range(40):
            for features, reward in (({"A"}, 1.0), ({"B"}, 1.0), ({"A", "B"}, -1.0)):
                brain.choose(frozenset(features), MENU, learn=True)
                brain.feedback(reward, terminal=True)
                brain.advance(MENU, 4, learn=True)
        self.assertEqual(len(brain.research.state.conjunction_cells), 1)
        cell = brain.research.state.conjunction_cells[0]
        self.assertIn(cell, brain.research.reward.sources)
        before = brain.research.lattice.last_spike_ticks.get(cell, -1)
        both = copy.deepcopy(brain)
        both.sense(frozenset({"A", "B"}), MENU, learn=False)
        self.assertGreater(both.research.lattice.last_spike_ticks.get(cell, -1), before)
        single = copy.deepcopy(brain)
        single.sense(frozenset({"A"}), MENU, learn=False)
        self.assertEqual(single.research.lattice.last_spike_ticks.get(cell, -1), before)
        with self.assertRaises(ValueError):
            create_brain((MENU,), 17, systems=("replay",), conjunctions=True)

    def test_frustration_mode_options_are_validated(self):
        # Shortfall-driven growth and attention-weighted pair statistics are tested in
        # engine/tests/developing_brain.rs.
        for options in ({"frustration_mode": "unknown"},
                        {"frustration_gain": 1.0, "frustration_mode": "attention", "conjunctions": False}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                create_brain((MENU,), 17, systems=("reward",), reward_td=True, **options)

    def test_sensory_memory_holds_observed_evidence_and_clears_on_action(self):
        def held(reset, ticks, *, lesion=False):
            brain = create_brain((MENU,), 17, systems=("reward",), sensory_memory=6,
                                 memory_action_reset=reset, inhibitory_readout=True)
            brain.sense(frozenset({"light"}), MENU, learn=True)
            column = brain.research.receptor(MENU, ("light",))[1]
            cells = {(-9, column), (-10, column)}
            brain.advance(MENU, ticks, learn=True)
            if lesion:
                brain.ablate_context()
                brain.advance(MENU, 1, learn=False)
            return cells, brain

        cells, brain = held(False, 3)
        self.assertEqual(cells & brain.research.spikes, cells)
        self.assertTrue(all(brain.research.nodes[cell].remaining > 0 for cell in cells))
        cells, brain = held(False, 9)
        self.assertFalse(cells & brain.research.spikes)
        cells, brain = held(False, 2, lesion=True)
        self.assertFalse(cells & brain.research.spikes)
        self.assertTrue(all(brain.research.nodes[cell].remaining == 0 for cell in cells))

        cells, brain = held(True, 1)
        brain.choose(frozenset({"bell"}), MENU, learn=True)
        brain.advance(MENU, 1, learn=True)
        self.assertFalse(cells & brain.research.spikes)
        self.assertIn(cells.pop(), brain.research.nodes[brain.research.motors(MENU)[0]].links)
        brain.register_action_group(("inspect", "pass"))
        excitatory = brain.research.state.memory_cells[0]
        self.assertEqual(sum(target[0] > 0 for target in brain.research.nodes[excitatory].links), 4)
        for options in ({"sensory_memory": -1}, {"sensory_memory": True}, {"memory_action_reset": 1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                create_brain((MENU,), 17, systems=("reward",), **options)
        with self.assertRaises(ValueError):
            create_brain((MENU,), 17, systems=("replay",), sensory_memory=4)

    def test_learned_release_competes_during_decision_and_receives_reward_credit(self):
        brain = create_brain((MENU,), 17, systems=("reward",), learned_memory_release=True)
        research = brain.research
        keep, release = research.lattice.memory_gate
        brain.sense(frozenset({"light"}), MENU, learn=True)
        column = research.receptor(MENU, ("light",))[1]
        memory = {(-9, column), (-10, column)}
        self.assertTrue(memory <= research.spikes)
        self.assertFalse({keep, release} & research.spikes)

        relay = (-1, column)
        research.set_link(relay, release, labile=0.65, refresh=True)
        brain.motor_step(MENU, learn=True)
        self.assertEqual(research.spikes & {keep, release}, {release})
        self.assertIn((relay, release), research.reward.eligibility)
        brain.feedback(-1.0, terminal=True)
        self.assertLess(research.link(relay, release).weight, 0.65)

        brain.advance(MENU, 1, learn=False)
        self.assertFalse(memory & research.spikes)
        self.assertFalse({keep, release} & research.spikes)
        self.assertTrue(all(research.nodes[position].remaining == 0 for position in memory))
        self.assertTrue(all(research.link(release, position).weight == -2.0 for position in memory))
        self.assertTrue(all(release not in research.nodes[motor].links for motor in research.motors(MENU)))

    def test_frozen_keep_gate_preserves_memory_without_learning(self):
        brain = create_brain((MENU,), 17, systems=("reward",), learned_memory_release=True)
        brain.sense(frozenset({"light"}), MENU, learn=True)
        research = brain.research
        keep, release = research.lattice.memory_gate
        column = research.receptor(MENU, ("light",))[1]
        self.assertIsNotNone(research.link((-1, column), keep))
        brain.motor_step(MENU, learn=False)
        self.assertEqual(research.spikes & {keep, release}, {keep})
        brain.advance(MENU, 1, learn=False)
        self.assertIn((-9, column), research.spikes)
        self.assertEqual(research.link((-1, column), keep).weight, 0.12)

    def test_keep_refresh_extends_active_memory_and_expires_during_quiet_time(self):
        for refresh in (False, True):
            with self.subTest(refresh=refresh):
                brain = create_brain((MENU,), 17, systems=("reward",), sensory_memory=4,
                                     learned_memory_release=True, memory_keep_refresh=refresh)
                brain.sense(frozenset({"other"}), MENU, learn=True)
                brain.ablate_context()
                brain.sense(frozenset({"light"}), MENU, learn=True)
                active = (-9, brain.research.receptor(MENU, ("light",))[1])
                inactive = (-9, brain.research.receptor(MENU, ("other",))[1])
                for _ in range(4):
                    brain.choose(frozenset(), MENU, learn=False)
                    self.assertNotIn(inactive, brain.research.spikes)
                self.assertEqual(active in brain.research.spikes, refresh)
                brain.advance(MENU, 8, learn=False)
                self.assertNotIn(active, brain.research.spikes)

        with self.assertRaises(ValueError):
            create_brain((MENU,), 17, systems=("reward",), memory_keep_refresh=True)

    def test_local_gates_can_release_one_memory_and_keep_another(self):
        brain = create_brain((MENU,), 17, systems=("reward",), learned_memory_release=True,
                             memory_release_scope="local")
        cards = frozenset({"first", "second"})
        brain.sense(cards, MENU, learn=True)
        brain.choose(frozenset({"context"}), MENU, learn=True)
        research = brain.research
        first, second = (research.receptor(MENU, (card,))[1] for card in ("first", "second"))
        context = (-1, research.receptor(MENU, ("context",))[1])
        gates = research.lattice
        first_keep, first_release = gates.local_memory_gates[-9, first]
        second_keep, second_release = gates.local_memory_gates[-9, second]
        self.assertFalse(gates.memory_gate)
        winning_gates = research.spikes & {first_keep, first_release, second_keep, second_release}
        self.assertEqual(len(winning_gates), 2)
        self.assertTrue({(context, position) for position in winning_gates} <= research.reward.eligibility.keys())
        self.assertEqual(set(research.nodes[second_release].links), {(-9, second), (-10, second)})

        for position in (first_keep, second_release):
            research.set_link(context, position, labile=0.65, refresh=True)
        brain.ablate_context()
        brain.sense(cards, MENU, learn=False)
        brain.choose(frozenset({"context"}), MENU, learn=False)
        self.assertEqual(research.spikes & {first_keep, first_release, second_keep, second_release},
                         {first_keep, second_release})
        brain.advance(MENU, 1, learn=False)
        self.assertTrue({(-9, first), (-10, first)} <= research.spikes)
        self.assertFalse(research.spikes & {(-9, second), (-10, second)})

    def test_novelty_habituates_and_enters_the_td_error(self):
        brain = create_brain((MENU,), 17, systems=("reward",), reward_td=True, novelty_gain=1.0)
        errors = []
        for _ in range(12):
            brain.choose(frozenset({"A"}), MENU, learn=True)
            errors.append(brain.research.reward.last_td_error)
        self.assertGreater(errors[1], errors[-1])
        self.assertEqual(brain.research.state.exposures[relay(brain, "A")], 12)
        for options in ({"novelty_gain": 0.5}, {"reward_td": True, "novelty_gain": -1.0},
                        {"reward_td": True, "td_discount": 2.0}, {"frustration_gain": 1.0},
                        {"reward_td": True, "frustration_gain": -1.0},
                        {"reward_td": True, "frustration_gain": 1.0, "frustration_decay": 1.0}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                create_brain((MENU,), 17, systems=("reward",), **options)
        with self.assertRaises(ValueError):
            create_brain((MENU,), 17, systems=("replay",), reward_td=True)

    def test_continuous_state_and_outcome_credit(self):
        def tagged_brain():
            brain = create_brain((MENU,), 17, systems=SYSTEMS)
            brain.choose(frozenset({"A"}), MENU, learn=True)
            brain.sense(frozenset({"B"}), MENU, learn=True)
            return brain

        brain = tagged_brain()
        research = brain.research
        traces = research.reward.eligibility
        self.assertTrue(traces)
        spikes = research.spikes
        brain.feedback(0.0, terminal=True)
        self.assertEqual(research.reward.eligibility, traces)
        brain.feedback(1.0, terminal=True)
        self.assertFalse(research.reward.eligibility)
        self.assertEqual(research.spikes, spikes)
        brain.advance(MENU, 8, learn=True)
        self.assertFalse(research.state.eligibility)
        self.assertGreater(research.reward.reward_updates, 0)
        # Tag capture depends on the outcome, not on the episode label.
        intermediate = tagged_brain()
        intermediate.feedback(1.0, terminal=False)
        self.assertFalse(intermediate.research.reward.eligibility)

    def test_frozen_physiology_without_persistent_learning(self):
        brain = create_brain((MENU,), 29, systems=SYSTEMS)
        for _ in range(8):
            brain.choose(frozenset({"A"}), MENU, learn=True)
            brain.feedback(1.0, terminal=True)
            brain.sense(frozenset({"B"}), MENU, learn=True)
            brain.advance(MENU, 8, learn=True)
        before = persistent_state(brain)
        dynamics = brain.research.lattice.dynamics
        for _ in range(3):
            brain.choose(frozenset({"A"}), MENU, learn=False)
            brain.feedback(-1.0, terminal=True)
            brain.advance(MENU, 12, learn=False)
        self.assertEqual(persistent_state(brain), before)
        self.assertNotEqual(brain.research.lattice.dynamics, dynamics)

    def test_actual_motor_copy_not_witnessed_action_encoding(self):
        brain = create_brain((MENU,), 17, systems=("prediction",))
        motor_nodes = brain.research.prediction.motor_nodes
        brain.sense(frozenset({"witnessed:left"}), MENU, learn=False)
        self.assertFalse(set(motor_nodes.values()) & brain.research.spikes)
        action = brain.choose(frozenset({"witnessed:left"}), MENU, learn=True)
        motor = brain.research.motors(MENU)[MENU.index(action)]
        self.assertIn(motor, brain.research.spikes)
        brain.advance(MENU, 1, learn=False)
        self.assertIn(motor_nodes[motor], brain.research.spikes)

    def test_scientific_context_lesion_clears_all_transients_not_weights(self):
        brain = create_brain((MENU,), 17, systems=SYSTEMS)
        for _ in range(4):
            brain.choose(frozenset({"A", "B"}), MENU, learn=True)
            brain.feedback(1.0, terminal=True)
        before = persistent_state(brain)
        brain.ablate_context()
        self.assertEqual(persistent_state(brain), before)
        research = brain.research
        self.assertFalse(research.spikes)
        self.assertFalse(research.prediction.pre_traces)
        self.assertFalse(research.reward.eligibility)
        self.assertEqual(research.reward.predicted_reward, 0)
        # Dynamics views are (tau_f, tau_r, U, facilitation, resources, last_tick).
        self.assertTrue(all(state[4] == 1.0 and state[3] == 0.0
                            for state in research.lattice.dynamics.values()))
        brain.ablate_sequences()
        brain.ablate_associations()
        for _ in range(64):
            brain.choose(frozenset({"A", "B"}), MENU, learn=True)
            brain.feedback(1.0, terminal=True)

    def test_internal_replay_keeps_motors_quiet_and_consolidates_cortex(self):
        brain = create_brain((MENU,), 47, systems=("replay",))
        for _ in range(8):
            brain.sense(frozenset({"A", "B"}), MENU, learn=True)
            brain.advance(MENU, 4, learn=True)
        research = brain.research
        before = research.prediction.replay_ticks
        motors = set(research.lattice.motors)
        for _ in range(256):
            brain.advance(MENU, 1, learn=True)
            self.assertFalse(motors & research.spikes)
        self.assertGreater(research.prediction.replay_ticks, before)
        self.assertGreater(research.prediction.replayed_edges, 0)
        cortical = [research.nodes[position] for position in research.state.association_relays]
        # Only replay (consolidating) synapses carry a stable component.
        self.assertTrue(any(link.stable > 0 for node in cortical for link in node.links.values()))
        frozen_ticks = research.prediction.replay_ticks
        brain.advance(MENU, 256, learn=False)
        self.assertEqual(research.prediction.replay_ticks, frozen_ticks)

    def test_readout_consolidation_survives_neural_reward_omission(self):
        brain = create_brain((MENU,), 17, systems=("prediction",))
        action = brain.choose(frozenset({"A"}), MENU, learn=True)
        brain.feedback(1.0, terminal=True)
        motor = brain.research.motors(MENU)[MENU.index(action)]
        source, = brain.research.state.association_relays
        self.assertEqual(brain.research.link(source, motor).stable, 0.0)
        brain.advance(MENU, 64, learn=True)
        self.assertGreater(brain.research.link(source, motor).stable, 0.0)

    def test_fast_critic_discriminates_without_shortening_actor_credit(self):
        brain = create_brain((MENU,), 17, systems=("reward",))
        for _ in range(64):
            for cue, reward in (("positive", 1.0), ("negative", -1.0)):
                brain.sense(frozenset({cue}), MENU, learn=True)
                brain.advance(MENU, 8, learn=True)
                brain.feedback(reward, terminal=True)
                brain.advance(MENU, 32, learn=True)
        peaks = []
        for cue in ("positive", "negative"):
            probe = copy.deepcopy(brain)
            probe.sense(frozenset({cue}), MENU, learn=False)
            response = []
            for _ in range(8):
                probe.advance(MENU, 1, learn=False)
                response.append(probe.research.reward.predicted_reward)
            peaks.append(response)
        self.assertGreater(max(peaks[0]), 0.9)
        self.assertLess(min(peaks[1]), -0.9)


if __name__ == "__main__":
    unittest.main()
