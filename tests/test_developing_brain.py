import copy
import unittest
from unittest.mock import patch

from brain import SpikingBrain
from brain.cooperative import CreditRelay
from brain.developing import SYSTEMS
from brain.neuromodulation import POSITIVE_REWARD
from brain.lattice import SpikingLattice
from brain.prediction import PredictionCircuit
from brain.sleep_replay import ReplaySynapse


MENU = ("left", "right")


def persistent_state(brain):
    # Effective weight includes the transient fast component, which the
    # scientific context lesion clears; learned components are compared instead.
    return {
        source: (
            node.threshold, node.membrane_retention, node.potentiation_rate,
            tuple((target, None if hasattr(link, "fast") else link.weight, getattr(link, "labile", None),
                   getattr(link, "stable", None), getattr(link, "contradictions", None))
                  for target, link in node.links.items()),
        )
        for source, node in brain.lattice.nodes.items()
    }


class DevelopingBrainTests(unittest.TestCase):
    def test_options_and_experience_driven_growth(self):
        for invalid in (("unknown",), ("reward", "reward"), ["reward"]):
            with self.subTest(systems=invalid), self.assertRaises(ValueError):
                SpikingBrain((MENU,), 17, systems=invalid)
        with self.assertRaises(ValueError):
            SpikingBrain((MENU,), 17, systems=SYSTEMS, recurrent_context=True)
        brain = SpikingBrain((MENU,), 17, systems=SYSTEMS)
        self.assertEqual(set(brain._shared_receptors), {()})
        brain.sense(frozenset({"A", "B"}), MENU, learn=True)
        self.assertEqual(set(brain._shared_receptors), {(), ("A",), ("B",)})
        self.assertEqual(len(brain.lattice.prediction.feature_nodes), 2)
        brain.register_action_group(("inspect", "pass"))
        self.assertEqual(len(brain.lattice.prediction.motor_nodes), 4)
        self.assertIn(brain.choose(frozenset({"A"}), ("inspect", "pass"), learn=True),
                      ("inspect", "pass"))

    def test_reward_credit_defaults_and_legacy_comparison(self):
        for options in ({"reward_pairing_decay": 1.5}, {"reward_pairing_decay": True},
                        {"reward_tag_capture": -0.1}, {"reward_tag_capture": float("nan")}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                SpikingBrain((MENU,), 17, systems=SYSTEMS, **options)
        reward = SpikingBrain((MENU,), 17, systems=SYSTEMS).lattice.reward_system
        self.assertEqual((reward.pairing_decay, reward.tag_capture, reward.reconsolidate, reward.decay),
                         (0.5, 1.0, True, 0.99))
        legacy = SpikingBrain((MENU,), 17, systems=SYSTEMS, reward_pairing_decay=None,
                              reward_tag_capture=0.0, reward_reconsolidation=False).lattice.reward_system
        self.assertEqual((legacy.pairing_decay, legacy.tag_capture, legacy.reconsolidate), (0.99, 0.0, False))
        with self.assertRaises(ValueError):
            SpikingBrain((MENU,), 17, systems=SYSTEMS, reward_reconsolidation=None)

    def test_bias_credit_and_inhibitory_readout_growth(self):
        brain = SpikingBrain((MENU,), 17, systems=("reward",), inhibitory_readout=True)
        reward = brain.lattice.reward_system
        bias = (-1, brain.receptors[MENU, ()][1])
        self.assertIn(bias, reward.sources)
        self.assertNotIn(POSITIVE_REWARD, brain.lattice.nodes[bias].links)
        self.assertNotIn(bias, SpikingBrain((MENU,), 17, systems=("reward",),
                                            bias_credit=False).lattice.reward_system.sources)
        self.assertFalse(brain._interneurons)
        brain.sense(frozenset({"A"}), MENU, learn=True)
        interneuron = (-7, brain.receptors[MENU, ("A",)][1])
        self.assertIn(interneuron, brain._interneurons)
        self.assertIn(interneuron, brain.lattice.spikes)
        self.assertTrue(all(link.weight == 0.0 for link in brain.lattice.nodes[interneuron].links.values()))
        brain.register_action_group(("inspect", "pass"))
        self.assertEqual(len(brain.lattice.nodes[interneuron].links), len(MENU) + 2)
        with self.assertRaises(ValueError):
            SpikingBrain((MENU,), 17, systems=("replay",), inhibitory_readout=True)

    def test_surprise_scaled_exploration_tracks_unexpected_errors(self):
        brain = SpikingBrain((MENU,), 17, systems=("reward",), surprise_exploration=3.0)
        self.assertEqual(brain._exploration_scale(), 1.0)
        reward = brain.lattice.reward_system
        for _ in range(4):
            brain.choose(frozenset({"A"}), MENU, learn=True)
            brain.feedback(-1.0, terminal=True)
        surprised = brain._exploration_scale()
        self.assertGreater(surprised, 1.0)
        self.assertAlmostEqual(surprised, 1.0 + 3.0 * reward.volatility)
        absolute = SpikingBrain((MENU,), 17, systems=("reward",), surprise_exploration=3.0,
                                surprise_mode="absolute")
        absolute.lattice.reward_system.surprise_fast = 0.5
        self.assertAlmostEqual(absolute._exploration_scale(), 2.5)
        clone = copy.deepcopy(brain)
        clone.ablate_context()
        self.assertEqual(clone._exploration_scale(), 1.0)
        self.assertEqual(SpikingBrain((MENU,), 17, systems=("reward",))._exploration_scale(), 1.0)
        for options in ({"surprise_exploration": -1.0}, {"surprise_exploration": 1.0, "surprise_mode": "x"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                SpikingBrain((MENU,), 17, systems=("reward",), **options)
        with self.assertRaises(ValueError):
            SpikingBrain((MENU,), 17, systems=("replay",), surprise_exploration=1.0)

    def test_conjunction_cells_grow_from_consistent_error_and_need_both_parents(self):
        from brain.conjunctions import ConjunctionGrowth
        growth = ConjunctionGrowth(minimum=3)
        a, b, c = (-1, 1), (-1, 2), (-1, 3)
        for _ in range(3):
            self.assertIsNone(growth.observe([a, b], -1.0))
        self.assertEqual(growth.observe([a, b, c], -1.0), (a, b))
        mixed = ConjunctionGrowth(minimum=3)
        for error in (1.0, -1.0, 1.0, -1.0, 1.0, -1.0):
            self.assertIsNone(mixed.observe([a, b], error))

        # A and B alone are rewarded but together punished: additive predictions keep failing on the pair.
        brain = SpikingBrain((MENU,), 17, systems=("reward",), conjunctions=True)
        for _ in range(40):
            for features, reward in (({"A"}, 1.0), ({"B"}, 1.0), ({"A", "B"}, -1.0)):
                brain.choose(frozenset(features), MENU, learn=True)
                brain.feedback(reward, terminal=True)
                brain.advance(MENU, 4, learn=True)
        self.assertEqual(len(brain._conjunction_cells), 1)
        cell = brain._conjunction_cells[0]
        self.assertIn(cell, brain.lattice.reward_system.sources)
        before = brain.lattice.last_spike_ticks.get(cell, -1)
        both = copy.deepcopy(brain)
        both.sense(frozenset({"A", "B"}), MENU, learn=False)
        self.assertGreater(both.lattice.last_spike_ticks.get(cell, -1), before)
        single = copy.deepcopy(brain)
        single.sense(frozenset({"A"}), MENU, learn=False)
        self.assertEqual(single.lattice.last_spike_ticks.get(cell, -1), before)
        with self.assertRaises(ValueError):
            SpikingBrain((MENU,), 17, systems=("replay",), conjunctions=True)

    def test_shortfalls_grow_conjunctions_for_the_previous_decision(self):
        brain = SpikingBrain((MENU,), 17, systems=("reward",), reward_td=True,
                             frustration_gain=1.0, frustration_mode="growth")
        reward = brain.lattice.reward_system
        for _ in range(8):
            brain.choose(frozenset({"a", "b"}), MENU, learn=True)
            for edge in brain._decision_edges:
                reward.action_expectation[edge] = 0.5
            brain.choose(frozenset({"c", "d"}), MENU, learn=True)
        parents = tuple((-1, brain.receptors[MENU, (cue,)][1]) for cue in ("a", "b"))
        self.assertEqual(set(brain._frustration_growth.grown), {parents})
        self.assertFalse(reward.frustration)
        self.assertEqual(len(brain._conjunction_cells), 1)
        brain.feedback(-1, terminal=True)
        self.assertFalse(brain._decision_drive)
        before = copy.deepcopy(brain._frustration_growth.pairs)
        brain.choose(frozenset({"a", "b"}), MENU, learn=False)
        self.assertEqual(brain._frustration_growth.pairs, before)

    def test_attention_shortfall_prefers_pair_with_unequal_drive(self):
        from brain.conjunctions import ConjunctionGrowth
        growth = ConjunctionGrowth(rate=1.0, minimum=1)
        a, b, c = (-1, 1), (-1, 2), (-1, 3)
        active = {a: 1.0, b: 0.9, c: 0.25}
        self.assertEqual(growth.observe(active, 1.0, relative_drive=active), (a, c))
        self.assertEqual(growth.observe(active, 1.0, relative_drive=active, existing={(a, c)}), (b, c))
        for options in ({"frustration_mode": "unknown"},
                        {"frustration_gain": 1.0, "frustration_mode": "attention", "conjunctions": False}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                SpikingBrain((MENU,), 17, systems=("reward",), reward_td=True, **options)

    def test_sensory_memory_holds_observed_evidence_and_clears_on_action(self):
        def held(reset, ticks, *, lesion=False):
            brain = SpikingBrain((MENU,), 17, systems=("reward",), sensory_memory=6,
                                 memory_action_reset=reset, inhibitory_readout=True)
            brain.sense(frozenset({"light"}), MENU, learn=True)
            column = brain.receptors[MENU, ("light",)][1]
            cells = {(-9, column), (-10, column)}
            brain.advance(MENU, ticks, learn=True)
            if lesion:
                brain.ablate_context()
                brain.advance(MENU, 1, learn=False)
            return cells, brain

        cells, brain = held(False, 3)
        self.assertEqual(cells & brain.lattice.spikes, cells)
        self.assertTrue(all(brain.lattice.nodes[cell].remaining > 0 for cell in cells))
        cells, brain = held(False, 9)
        self.assertFalse(cells & brain.lattice.spikes)
        cells, brain = held(False, 2, lesion=True)
        self.assertFalse(cells & brain.lattice.spikes)
        self.assertTrue(all(brain.lattice.nodes[cell].remaining == 0 for cell in cells))

        cells, brain = held(True, 1)
        brain.choose(frozenset({"bell"}), MENU, learn=True)
        brain.advance(MENU, 1, learn=True)
        self.assertFalse(cells & brain.lattice.spikes)
        self.assertIn(cells.pop(), brain.lattice.nodes[brain.controllers[MENU].motors[0]].links)
        brain.register_action_group(("inspect", "pass"))
        excitatory = brain._memory_cells[0]
        self.assertEqual(sum(target[0] > 0 for target in brain.lattice.nodes[excitatory].links), 4)
        for options in ({"sensory_memory": -1}, {"sensory_memory": True}, {"memory_action_reset": 1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                SpikingBrain((MENU,), 17, systems=("reward",), **options)
        with self.assertRaises(ValueError):
            SpikingBrain((MENU,), 17, systems=("replay",), sensory_memory=4)

    def test_learned_release_competes_during_decision_and_receives_reward_credit(self):
        brain = SpikingBrain((MENU,), 17, systems=("reward",), learned_memory_release=True)
        keep, release = brain.lattice.memory_gate
        brain.sense(frozenset({"light"}), MENU, learn=True)
        column = brain.receptors[MENU, ("light",)][1]
        memory = {(-9, column), (-10, column)}
        self.assertTrue(memory <= brain.lattice.spikes)
        self.assertFalse({keep, release} & brain.lattice.spikes)

        relay = (-1, column)
        synapse = brain.lattice.nodes[relay].links[release]
        synapse.labile = 0.65
        synapse.refresh_weight()
        brain.motor_step(MENU, learn=True)
        self.assertEqual(brain.lattice.spikes & {keep, release}, {release})
        self.assertIn((relay, release), brain.lattice.reward_system.eligibility)
        brain.feedback(-1.0, terminal=True)
        self.assertLess(synapse.weight, 0.65)

        brain.advance(MENU, 1, learn=False)
        self.assertFalse(memory & brain.lattice.spikes)
        self.assertFalse({keep, release} & brain.lattice.spikes)
        self.assertTrue(all(brain.lattice.nodes[position].remaining == 0 for position in memory))
        self.assertTrue(all(brain.lattice.nodes[release].links[position].weight == -2.0 for position in memory))
        self.assertTrue(all(release not in brain.lattice.nodes[motor].links
                            for motor in brain.controllers[MENU].motors))

    def test_frozen_keep_gate_preserves_memory_without_learning(self):
        brain = SpikingBrain((MENU,), 17, systems=("reward",), learned_memory_release=True)
        brain.sense(frozenset({"light"}), MENU, learn=True)
        keep, release = brain.lattice.memory_gate
        column = brain.receptors[MENU, ("light",)][1]
        link = brain.lattice.nodes[(-1, column)].links[keep]
        brain.motor_step(MENU, learn=False)
        self.assertEqual(brain.lattice.spikes & {keep, release}, {keep})
        brain.advance(MENU, 1, learn=False)
        self.assertIn((-9, column), brain.lattice.spikes)
        self.assertEqual(link.weight, 0.12)

    def test_keep_refresh_extends_active_memory_and_expires_during_quiet_time(self):
        for refresh in (False, True):
            with self.subTest(refresh=refresh):
                brain = SpikingBrain((MENU,), 17, systems=("reward",), sensory_memory=4,
                                     learned_memory_release=True, memory_keep_refresh=refresh)
                brain.sense(frozenset({"other"}), MENU, learn=True)
                brain.ablate_context()
                brain.sense(frozenset({"light"}), MENU, learn=True)
                active = (-9, brain.receptors[MENU, ("light",)][1])
                inactive = (-9, brain.receptors[MENU, ("other",)][1])
                for _ in range(4):
                    brain.choose(frozenset(), MENU, learn=False)
                    self.assertNotIn(inactive, brain.lattice.spikes)
                self.assertEqual(active in brain.lattice.spikes, refresh)
                brain.advance(MENU, 8, learn=False)
                self.assertNotIn(active, brain.lattice.spikes)

        with self.assertRaises(ValueError):
            SpikingBrain((MENU,), 17, systems=("reward",), memory_keep_refresh=True)

    def test_local_gates_can_release_one_memory_and_keep_another(self):
        brain = SpikingBrain((MENU,), 17, systems=("reward",), learned_memory_release=True,
                             memory_release_scope="local")
        cards = frozenset({"first", "second"})
        brain.sense(cards, MENU, learn=True)
        brain.choose(frozenset({"context"}), MENU, learn=True)
        lattice = brain.lattice
        first, second = (brain.receptors[MENU, (card,)][1] for card in ("first", "second"))
        context = (-1, brain.receptors[MENU, ("context",)][1])
        first_keep, first_release = lattice.local_memory_gates[-9, first]
        second_keep, second_release = lattice.local_memory_gates[-9, second]
        self.assertFalse(lattice.memory_gate)
        winning_gates = lattice.spikes & {first_keep, first_release, second_keep, second_release}
        self.assertEqual(len(winning_gates), 2)
        self.assertTrue({(context, position) for position in winning_gates} <= lattice.reward_system.eligibility.keys())
        self.assertEqual(set(lattice.nodes[second_release].links), {(-9, second), (-10, second)})

        for position in (first_keep, second_release):
            link = lattice.nodes[context].links[position]
            link.labile = 0.65
            link.refresh_weight()
        brain.ablate_context()
        brain.sense(cards, MENU, learn=False)
        brain.choose(frozenset({"context"}), MENU, learn=False)
        self.assertEqual(lattice.spikes & {first_keep, first_release, second_keep, second_release},
                         {first_keep, second_release})
        brain.advance(MENU, 1, learn=False)
        self.assertTrue({(-9, first), (-10, first)} <= lattice.spikes)
        self.assertFalse(lattice.spikes & {(-9, second), (-10, second)})

    def test_novelty_habituates_and_enters_the_td_error(self):
        brain = SpikingBrain((MENU,), 17, systems=("reward",), reward_td=True, novelty_gain=1.0)
        reward = brain.lattice.reward_system
        errors = []
        for _ in range(12):
            brain.choose(frozenset({"A"}), MENU, learn=True)
            errors.append(reward.last_td_error)
        self.assertGreater(errors[1], errors[-1])
        relay = (-1, brain.receptors[MENU, ("A",)][1])
        self.assertEqual(brain._exposures[relay], 12)
        for options in ({"novelty_gain": 0.5}, {"reward_td": True, "novelty_gain": -1.0},
                        {"reward_td": True, "td_discount": 2.0}, {"frustration_gain": 1.0},
                        {"reward_td": True, "frustration_gain": -1.0},
                        {"reward_td": True, "frustration_gain": 1.0, "frustration_decay": 1.0}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                SpikingBrain((MENU,), 17, systems=("reward",), **options)
        with self.assertRaises(ValueError):
            SpikingBrain((MENU,), 17, systems=("replay",), reward_td=True)

    def test_continuous_state_and_outcome_credit(self):
        def tagged_brain():
            brain = SpikingBrain((MENU,), 17, systems=SYSTEMS)
            brain.choose(frozenset({"A"}), MENU, learn=True)
            brain.sense(frozenset({"B"}), MENU, learn=True)
            return brain

        brain = tagged_brain()
        with patch.object(brain.lattice, "reset_activity", wraps=brain.lattice.reset_activity) as reset:
            reward = brain.lattice.reward_system
            self.assertTrue(reward.eligibility)
            traces = reward.eligibility.copy()
            spikes = brain.lattice.spikes.copy()
            brain.feedback(0.0, terminal=True)
            self.assertEqual(reward.eligibility, traces)
            brain.feedback(1.0, terminal=True)
            self.assertFalse(reward.eligibility)
            self.assertEqual(brain.lattice.spikes, spikes)
            brain.advance(MENU, 8, learn=True)
            self.assertEqual(reset.call_count, 0)
        self.assertFalse(brain.eligibility)
        self.assertGreater(reward.reward_updates, 0)
        # Tag capture depends on the outcome, not on the episode label.
        intermediate = tagged_brain()
        intermediate.feedback(1.0, terminal=False)
        self.assertFalse(intermediate.lattice.reward_system.eligibility)

    def test_frozen_physiology_without_persistent_learning(self):
        brain = SpikingBrain((MENU,), 29, systems=SYSTEMS)
        for _ in range(8):
            brain.choose(frozenset({"A"}), MENU, learn=True)
            brain.feedback(1.0, terminal=True)
            brain.sense(frozenset({"B"}), MENU, learn=True)
            brain.advance(MENU, 8, learn=True)
        before = persistent_state(brain)
        dynamics = copy.deepcopy(brain.lattice.dynamics)
        for _ in range(3):
            brain.choose(frozenset({"A"}), MENU, learn=False)
            brain.feedback(-1.0, terminal=True)
            brain.advance(MENU, 12, learn=False)
        self.assertEqual(persistent_state(brain), before)
        self.assertNotEqual(brain.lattice.dynamics, dynamics)

    def test_actual_motor_copy_not_witnessed_action_encoding(self):
        brain = SpikingBrain((MENU,), 17, systems=("prediction",))
        circuit = brain.lattice.prediction
        brain.sense(frozenset({"witnessed:left"}), MENU, learn=False)
        self.assertFalse(set(circuit.motor_nodes.values()) & brain.lattice.spikes)
        action = brain.choose(frozenset({"witnessed:left"}), MENU, learn=True)
        motor = brain.controllers[MENU].motors[MENU.index(action)]
        self.assertIn(motor, brain.lattice.spikes)
        brain.advance(MENU, 1, learn=False)
        self.assertIn(circuit.motor_nodes[motor], brain.lattice.spikes)

    def test_scientific_context_lesion_clears_all_transients_not_weights(self):
        brain = SpikingBrain((MENU,), 17, systems=SYSTEMS)
        for _ in range(4):
            brain.choose(frozenset({"A", "B"}), MENU, learn=True)
            brain.feedback(1.0, terminal=True)
        before = persistent_state(brain)
        brain.ablate_context()
        self.assertEqual(persistent_state(brain), before)
        self.assertFalse(brain.lattice.spikes)
        self.assertFalse(brain.lattice.prediction.pre_traces)
        self.assertFalse(brain.lattice.reward_system.eligibility)
        self.assertEqual(brain.lattice.reward_system.predicted_reward, 0)
        self.assertTrue(all(state.resources == 1.0 and state.facilitation == 0.0
                            for state in brain.lattice.dynamics.values()))
        brain.ablate_sequences()
        brain.ablate_associations()
        for _ in range(64):
            brain.choose(frozenset({"A", "B"}), MENU, learn=True)
            brain.feedback(1.0, terminal=True)

    def test_internal_replay_keeps_motors_quiet_and_consolidates_cortex(self):
        brain = SpikingBrain((MENU,), 47, systems=("replay",))
        for _ in range(8):
            brain.sense(frozenset({"A", "B"}), MENU, learn=True)
            brain.advance(MENU, 4, learn=True)
        circuit = brain.lattice.prediction
        before = circuit.replay_ticks
        for _ in range(256):
            brain.advance(MENU, 1, learn=True)
            self.assertFalse(brain.lattice.motors & brain.lattice.spikes)
        self.assertGreater(circuit.replay_ticks, before)
        self.assertGreater(circuit.replayed_edges, 0)
        cortical = [brain.lattice.nodes[position] for position in brain._association_relays]
        self.assertTrue(any(isinstance(link, ReplaySynapse) and link.stable > 0
                            for node in cortical for link in node.links.values()))
        frozen_ticks = circuit.replay_ticks
        brain.advance(MENU, 256, learn=False)
        self.assertEqual(circuit.replay_ticks, frozen_ticks)

    def test_rewarded_associations_are_not_consolidated_twice(self):
        brain = SpikingBrain((MENU,), 17, systems=("reward",))
        brain.sense(frozenset({"A", "B"}), MENU, learn=True)
        a, b = brain._association_relays
        owner = brain.lattice.nodes[a]
        link = owner.links[b]
        link.labile, link.stable = 0.5, 0.0
        link.refresh_weight()
        owner.association_dirty.add(b)
        brain.lattice.reward_dirty.add((a, b))
        brain.lattice.learning_ticks = 63
        brain.advance(MENU, 1, learn=True)
        self.assertAlmostEqual(link.stable, 0.45 * link.labile)
        self.assertFalse(brain.lattice.reward_dirty)

    def test_readout_consolidation_survives_neural_reward_omission(self):
        brain = SpikingBrain((MENU,), 17, systems=("prediction",))
        action = brain.choose(frozenset({"A"}), MENU, learn=True)
        brain.feedback(1.0, terminal=True)
        motor = brain.controllers[MENU].motors[MENU.index(action)]
        relay, = brain._association_relays
        link = brain.lattice.nodes[relay].links[motor]
        self.assertEqual(link.stable, 0.0)
        brain.advance(MENU, 64, learn=True)
        self.assertGreater(link.stable, 0.0)

    def test_fast_critic_discriminates_without_shortening_actor_credit(self):
        brain = SpikingBrain((MENU,), 17, systems=("reward",))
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
                response.append(probe.lattice.reward_system.predicted_reward)
            peaks.append(response)
        self.assertGreater(max(peaks[0]), 0.9)
        self.assertLess(min(peaks[1]), -0.9)

    def test_local_directional_learning_and_sequence_lesion(self):
        lattice = SpikingLattice(nodes={})
        for position in ((-1, 0), (-1, 1)):
            lattice.add_node(position, CreditRelay(()))
        circuit = PredictionCircuit(lattice, 17, replay=False, efference=False)
        circuit.register_relay((-1, 0))
        circuit.register_relay((-1, 1))
        a, b = circuit.feature_nodes.values()
        circuit.observe_tick(set(), {a}, 1, learning=True)
        circuit.observe_tick({a}, {b}, 2, learning=True)
        self.assertGreater(lattice.nodes[a].links[b].weight, lattice.nodes[b].links[a].weight)
        before = lattice.nodes[a].links[b].weight
        circuit.observe_tick({a}, {b}, 3, learning=False)
        self.assertEqual(lattice.nodes[a].links[b].weight, before)
        circuit.ablate_sequences()
        self.assertNotIn(b, lattice.nodes[a].links)
        self.assertNotIn(a, lattice.nodes[b].links)

    def test_replay_interrupted_by_sensory_input_and_final_tick_counted(self):
        lattice = SpikingLattice(nodes={})
        lattice.add_node((-1, 0), CreditRelay(()))
        circuit = PredictionCircuit(lattice, 17, replay=True, efference=False)
        circuit.register_relay((-1, 0))
        for tick in range(1, 128):
            circuit.currents(tick, observed=False, learning=True)
        self.assertTrue(circuit.currents(128, observed=False, learning=True))
        self.assertTrue(circuit.replay_active)
        self.assertFalse(circuit.currents(129, observed=True, learning=True))
        self.assertEqual(circuit.replay_remaining, 0)
        circuit.replay_remaining = 1
        circuit.currents(130, observed=False, learning=False)
        self.assertTrue(circuit.replay_active)
        self.assertEqual(circuit.replay_remaining, 0)


if __name__ == "__main__":
    unittest.main()
