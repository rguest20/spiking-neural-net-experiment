import math
import unittest
from copy import deepcopy

from brain.associative import AssociativeRelay
from brain.cooperative import CreditRelay
from brain.lattice import SpikingLattice, SpikingNode
from brain.neuromodulation import (
    NEGATIVE_REWARD, POSITIVE_REWARD, NeuralRewardSystem,
)


SOURCE = (-1, 0)
PEER = (-1, 1)
MOTOR = (1, 0)
OTHER_MOTOR = (1, 1)


class NeuralRewardSystemTest(unittest.TestCase):
    def circuit(self, **options):
        source = AssociativeRelay((PEER, MOTOR, OTHER_MOTOR), refractory_ticks=0)
        peer = CreditRelay((), refractory_ticks=0)
        nodes = {
            SOURCE: source,
            PEER: peer,
            MOTOR: SpikingNode((), threshold=0.1, refractory_ticks=0, fixed_infrastructure=True),
            OTHER_MOTOR: SpikingNode((), threshold=0.1, refractory_ticks=0, fixed_infrastructure=True),
        }
        source.association_targets = (PEER,)
        for target in source.neighbours:
            source.forge_link(target, 0.3)
        lattice = SpikingLattice(nodes=nodes, sparse=True)
        dirty = set()
        system = NeuralRewardSystem(lattice, motors={MOTOR, OTHER_MOTOR}, dirty=dirty, **options)
        system.register_source(SOURCE)
        system.register_source(PEER)
        return lattice, system, dirty

    def step(self, lattice, system, *, stimulus=None, currents=None, learning=True):
        tick = lattice.context_clock + 1
        previous = lattice.spikes.copy()
        merged = dict(currents or {})
        for target, current in system.pending_currents(tick).items():
            merged[target] = merged.get(target, 0.0) + current
        fired = lattice.tick(stimulus, currents=merged)
        system.observe_tick(previous, fired, tick, learning)
        return fired

    def pair(self, lattice, system):
        self.step(lattice, system, stimulus={SOURCE})
        return self.step(lattice, system, currents={
            PEER: 2, OTHER_MOTOR: -2,
        })

    def test_delayed_causal_credit_recurrent_and_motor_not_witness(self):
        lattice, system, dirty = self.circuit()
        fired = self.pair(lattice, system)
        self.assertIn(MOTOR, fired)
        self.assertIn(PEER, fired)
        self.assertNotIn(OTHER_MOTOR, fired)
        self.step(lattice, system)
        before = {p: lattice.nodes[SOURCE].links[p].weight for p in (PEER, MOTOR, OTHER_MOTOR)}
        self.assertGreater(system.feedback(1, lattice.context_clock), 0)
        self.assertGreater(lattice.nodes[SOURCE].links[PEER].weight, before[PEER])
        self.assertGreater(lattice.nodes[SOURCE].links[MOTOR].weight, before[MOTOR])
        self.assertEqual(lattice.nodes[SOURCE].links[OTHER_MOTOR].weight, before[OTHER_MOTOR])
        self.assertIn((SOURCE, MOTOR), dirty)
        self.assertIn(PEER, lattice.nodes[SOURCE].association_dirty)
        self.assertIn((SOURCE, MOTOR), system.eligibility)

    def test_eligibility_decays_with_elapsed_ticks_and_survives_feedback(self):
        def credit(delay):
            lattice, system, _ = self.circuit()
            self.pair(lattice, system)
            for _ in range(delay):
                self.step(lattice, system)
            link = lattice.nodes[SOURCE].links[MOTOR]
            old = link.weight
            system.feedback(1, lattice.context_clock)
            first = link.weight - old
            self.assertIn((SOURCE, MOTOR), system.eligibility)
            system.feedback(1, lattice.context_clock)
            self.assertGreater(link.weight, old + first)
            return first

        self.assertGreater(credit(0), credit(10))

    def test_negative_revisions_overcome_stable_component_without_sign_flip(self):
        lattice, system, dirty = self.circuit()
        self.pair(lattice, system)
        link = lattice.nodes[SOURCE].links[MOTOR]
        link.stable = 0.5
        link.labile = 0.3
        link.refresh_weight()
        for _ in range(50):
            system.feedback(-1, lattice.context_clock)
        self.assertLess(link.stable, 0.5)
        self.assertGreaterEqual(link.weight, 0)
        self.assertEqual(link.weight, max(link.stable, link.labile))
        self.assertIn((SOURCE, MOTOR), dirty)

    def test_fixed_and_inhibitory_contacts_cannot_receive_credit(self):
        lattice, system, _ = self.circuit()
        inhibitor = (-2, 0)
        sensor = (0, 0)
        lattice.add_node(inhibitor, SpikingNode((), inhibitory=True))
        lattice.add_node(sensor, SpikingNode((), fixed_infrastructure=True))
        source = lattice.nodes[SOURCE]
        source.neighbours += (inhibitor, sensor)
        source.forge_link(inhibitor, 0.2)
        source.forge_link(sensor, 0.2)
        self.step(lattice, system, stimulus={SOURCE})
        self.step(lattice, system, currents={inhibitor: 2, sensor: 2})
        system.feedback(1, lattice.context_clock)
        self.assertEqual(source.links[inhibitor].weight, 0.2)
        self.assertEqual(source.links[sensor].weight, 0.2)

    def test_positive_and_negative_prediction_are_firing_cells_and_learning_can_freeze(self):
        for reward, expected, opposite in (
            (1, POSITIVE_REWARD, NEGATIVE_REWARD),
            (-1, NEGATIVE_REWARD, POSITIVE_REWARD),
        ):
            with self.subTest(reward=reward):
                lattice, system, _ = self.circuit()
                for _ in range(12):
                    self.step(lattice, system, stimulus={SOURCE})
                    self.step(lattice, system, currents={MOTOR: -2, OTHER_MOTOR: -2})
                    system.feedback(reward, lattice.context_clock)
                    self.step(lattice, system)
                self.step(lattice, system, stimulus={SOURCE}, learning=False)
                fired = self.step(lattice, system, currents={MOTOR: -2, OTHER_MOTOR: -2}, learning=False)
                self.assertIn(expected, fired)
                self.assertNotIn(opposite, fired)
                self.assertGreater(reward * system.predicted_reward, 0)
                weights = [(l.labile, l.stable) for l in lattice.nodes[SOURCE].links.values()]
                self.assertEqual(system.feedback(-reward, lattice.context_clock), 0)
                self.assertEqual(weights, [(l.labile, l.stable) for l in lattice.nodes[SOURCE].links.values()])
                self.assertEqual(system.pending_currents(lattice.context_clock + 1), {})

    def test_teacher_spikes_do_not_become_predictions(self):
        lattice, system, _ = self.circuit()
        self.step(lattice, system, stimulus={SOURCE})
        system.feedback(1, lattice.context_clock)
        fired = self.step(lattice, system)
        self.assertIn(POSITIVE_REWARD, fired)
        self.assertEqual(system.predicted_reward, 0)
        self.assertNotIn((SOURCE, POSITIVE_REWARD), system.eligibility)

    def test_reward_predictor_reverses_with_changed_outcomes(self):
        lattice, system, _ = self.circuit()
        for reward in (1, -1):
            for _ in range(60):
                self.step(lattice, system, stimulus={SOURCE})
                self.step(lattice, system, currents={MOTOR: -2, OTHER_MOTOR: -2})
                system.feedback(reward, lattice.context_clock)
                self.step(lattice, system)
            self.step(lattice, system, stimulus={SOURCE}, learning=False)
            fired = self.step(lattice, system, currents={MOTOR: -2, OTHER_MOTOR: -2}, learning=False)
            self.assertIn(POSITIVE_REWARD if reward > 0 else NEGATIVE_REWARD, fired)
            self.assertGreater(reward * system.predicted_reward, 0)

    def test_independent_critic_clock_discriminates_alternating_cues(self):
        lattice = SpikingLattice(nodes={
            SOURCE: CreditRelay((), refractory_ticks=0),
            PEER: CreditRelay((), refractory_ticks=0),
        }, sparse=True)
        system = NeuralRewardSystem(lattice, decay=0.99, critic_decay=0.9)
        for source in (SOURCE, PEER):
            system.register_source(source)
        for index in range(128):
            source, reward = ((SOURCE, 1) if index % 2 == 0 else (PEER, -1))
            self.step(lattice, system, stimulus={source})
            for _ in range(8):
                self.step(lattice, system)
            system.feedback(reward, lattice.context_clock)
            before_teacher = system.predicted_reward
            teacher_fired = self.step(lattice, system)
            self.assertIn(POSITIVE_REWARD if reward > 0 else NEGATIVE_REWARD, teacher_fired)
            self.assertAlmostEqual(system.predicted_reward, before_teacher * system.prediction_decay)
            for _ in range(31):
                self.step(lattice, system)
        for source, expected, other in (
            (SOURCE, POSITIVE_REWARD, NEGATIVE_REWARD),
            (PEER, NEGATIVE_REWARD, POSITIVE_REWARD),
        ):
            clone, critic = deepcopy((lattice, system))
            self.step(clone, critic, stimulus={source}, learning=False)
            fired = self.step(clone, critic, learning=False)
            self.assertIn(expected, fired)
            self.assertNotIn(other, fired)
            self.assertGreater((1 if expected == POSITIVE_REWARD else -1) * critic.predicted_reward, 0)

    def test_fast_critic_expiry_does_not_remove_slow_actor_pretrace(self):
        lattice, system, _ = self.circuit(decay=0.99, critic_decay=0.9)
        self.step(lattice, system, stimulus={SOURCE})
        for _ in range(150):
            self.step(lattice, system, currents={MOTOR: -2, OTHER_MOTOR: -2, PEER: -2})
        system.feedback(0, lattice.context_clock)
        self.step(lattice, system, stimulus={MOTOR}, currents={PEER: -2, OTHER_MOTOR: -2})
        self.assertIn((SOURCE, MOTOR), system.eligibility)
        before = lattice.nodes[SOURCE].links[MOTOR].weight
        system.feedback(1, lattice.context_clock)
        self.assertGreater(lattice.nodes[SOURCE].links[MOTOR].weight, before)

    def test_slow_critic_trace_survives_short_actor_pretrace(self):
        lattice, system, _ = self.circuit(decay=0.9, critic_decay=0.99)
        self.step(lattice, system, stimulus={SOURCE})
        for _ in range(150):
            self.step(lattice, system, currents={MOTOR: -2, OTHER_MOTOR: -2, PEER: -2})
        self.step(lattice, system, stimulus={MOTOR}, currents={PEER: -2, OTHER_MOTOR: -2})
        self.assertNotIn((SOURCE, MOTOR), system.eligibility)
        link = lattice.nodes[SOURCE].links[POSITIVE_REWARD]
        system.feedback(1, lattice.context_clock)
        self.assertGreater(link.weight, 0)

    def test_critic_decay_validation_and_default(self):
        _, system, _ = self.circuit(decay=0.99)
        self.assertEqual(system.critic_decay, system.decay)
        for value in (float("nan"), float("inf"), -0.01, 1.01):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.circuit(critic_decay=value)
        for value in (0, 1):
            self.assertEqual(self.circuit(critic_decay=value)[1].critic_decay, value)

    def test_short_pairing_window_excludes_stale_presynaptic_spikes(self):
        def tagged_after_gap(**options):
            lattice, system, _ = self.circuit(decay=0.99, critic_decay=0.9, **options)
            self.step(lattice, system, stimulus={SOURCE})
            for _ in range(8):
                self.step(lattice, system, currents={MOTOR: -2, OTHER_MOTOR: -2, PEER: -2})
            self.step(lattice, system, stimulus={MOTOR}, currents={PEER: -2, OTHER_MOTOR: -2})
            return system.eligibility.get((SOURCE, MOTOR), (0.0, 0))[0]

        self.assertGreater(tagged_after_gap(), 0.9)
        self.assertLess(tagged_after_gap(pairing_decay=0.5), 0.01)

    def test_short_pairing_keeps_long_tag_lifetime_for_delayed_outcomes(self):
        lattice, system, _ = self.circuit(decay=0.99, critic_decay=0.9, pairing_decay=0.5)
        self.pair(lattice, system)
        for _ in range(60):
            self.step(lattice, system, currents={MOTOR: -2, OTHER_MOTOR: -2, PEER: -2})
        link = lattice.nodes[SOURCE].links[MOTOR]
        before = link.weight
        system.feedback(1, lattice.context_clock)
        self.assertGreater(link.weight, before)
        self.assertEqual(lattice.nodes[SOURCE].links[OTHER_MOTOR].weight, 0.3)

    def test_outcomes_capture_tags_in_proportion_to_their_magnitude(self):
        lattice, system, _ = self.circuit(decay=0.99, critic_decay=0.9, pairing_decay=0.5, tag_capture=1.0)
        self.pair(lattice, system)
        edge = SOURCE, MOTOR
        tag = system.eligibility[edge][0]
        system.feedback(0.0, lattice.context_clock)
        self.assertAlmostEqual(system.eligibility[edge][0], tag)
        system.feedback(0.5, lattice.context_clock)
        self.assertAlmostEqual(system.eligibility[edge][0], tag / 2)
        link = lattice.nodes[SOURCE].links[MOTOR]
        before = link.weight
        system.feedback(-1.0, lattice.context_clock)
        self.assertLess(link.weight, before)
        self.assertNotIn(edge, system.eligibility)
        # A consumed tag is not credited again by a later, unrelated outcome.
        after = link.weight
        system.feedback(1.0, lattice.context_clock)
        self.assertEqual(link.weight, after)
        for value in (float("nan"), -0.1, 1.1, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.circuit(tag_capture=value)

    def test_reconsolidation_revises_only_reactivated_consolidated_contacts(self):
        def punished(reconsolidate):
            lattice, system, _ = self.circuit(decay=0.99, critic_decay=0.9, pairing_decay=0.5,
                                              reconsolidate=reconsolidate)
            for target in (MOTOR, OTHER_MOTOR):
                link = lattice.nodes[SOURCE].links[target]
                link.labile, link.stable = 0.1, 0.5
                link.refresh_weight()
            self.pair(lattice, system)
            system.feedback(-1, lattice.context_clock)
            return [lattice.nodes[SOURCE].links[target] for target in (MOTOR, OTHER_MOTOR)]

        used, unused = punished(True)
        self.assertLess(used.stable, 0.45)
        self.assertEqual(used.weight, max(used.labile, used.stable))
        self.assertEqual(unused.stable, 0.5)
        legacy_used, _ = punished(False)
        self.assertEqual(legacy_used.stable, 0.5)
        with self.assertRaises(ValueError):
            self.circuit(reconsolidate=1)

    def test_inhibitory_readout_obeys_dales_law_and_learns_against_punished_actions(self):
        from brain.inhibitory_readout import ReadoutInterneuron
        lattice, system, _ = self.circuit(decay=0.99, critic_decay=0.9, pairing_decay=0.5, tag_capture=1.0)
        interneuron_position = (-7, 0)
        interneuron = ReadoutInterneuron((), inhibitory=True, refractory_ticks=0)
        lattice.add_node(interneuron_position, interneuron)
        for motor in (MOTOR, OTHER_MOTOR):
            interneuron.connect_motor(motor)
        system.register_actor_source(interneuron_position)
        self.assertNotIn(POSITIVE_REWARD, interneuron.links)
        link = interneuron.links[MOTOR]
        for reward in (-1, -1, 1):
            self.step(lattice, system, stimulus={SOURCE, interneuron_position})
            self.step(lattice, system, currents={MOTOR: 2, OTHER_MOTOR: -2, PEER: -2})
            before = link.weight
            system.feedback(reward, lattice.context_clock)
            self.assertLessEqual(link.weight, 0.0)
            if reward < 0:
                self.assertLess(link.weight, before)
            else:
                self.assertGreater(link.weight, before)
        self.assertEqual(interneuron.links[OTHER_MOTOR].weight, 0.0)
        with self.assertRaises(ValueError):
            system.register_actor_source(MOTOR)

    def test_alarm_amplifies_only_unexpected_punishment_and_is_transient(self):
        def change(alarm_gain, reward, alarm=0.0):
            lattice, system, _ = self.circuit(decay=0.99, critic_decay=0.9, pairing_decay=0.5,
                                              alarm_gain=alarm_gain)
            system.alarm = alarm
            self.pair(lattice, system)
            link = lattice.nodes[SOURCE].links[MOTOR]
            before = link.weight
            system.feedback(reward, lattice.context_clock)
            return link.weight - before, system

        plain, _ = change(0.0, -1)
        alarmed, system = change(2.0, -1, alarm=0.5)
        self.assertLess(alarmed, plain)
        self.assertGreater(system.alarm, 0.5)
        self.assertAlmostEqual(change(2.0, 1, alarm=0.5)[0], change(0.0, 1)[0])
        system.reset_activity()
        self.assertEqual(system.alarm, 0.0)
        for value in (-0.1, float("nan"), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.circuit(alarm_gain=value)

    def test_fast_component_follows_recent_outcomes_and_decays_only_while_learning(self):
        lattice, system, _ = self.circuit(decay=0.99, critic_decay=0.9, pairing_decay=0.5, fast_gain=10.0)
        link = lattice.nodes[SOURCE].links[MOTOR]
        slow_before = max(link.labile, link.stable)
        self.pair(lattice, system)
        system.feedback(-1, lattice.context_clock)
        self.assertLess(link.fast, 0)
        self.assertAlmostEqual(link.weight, max(0.0, max(link.labile, link.stable) + link.fast))
        self.assertLess(link.weight, slow_before)
        fast = link.fast
        self.step(lattice, system, learning=False)
        self.assertEqual(link.fast, fast)
        for _ in range(10):
            self.step(lattice, system, currents={MOTOR: -2, OTHER_MOTOR: -2, PEER: -2})
        self.assertGreater(link.fast, fast)
        self.assertEqual(lattice.nodes[SOURCE].links[PEER].fast, 0.0)
        system.reset_activity()
        self.assertEqual(link.fast, 0.0)
        self.assertEqual(link.weight, max(link.labile, link.stable))
        for options in ({"fast_gain": -1.0}, {"fast_decay": 1.0}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.circuit(**options)

    def test_volatility_gated_fast_memory_is_quiet_without_surprise(self):
        def fast_after(volatility):
            lattice, system, _ = self.circuit(decay=0.99, critic_decay=0.9, pairing_decay=0.5,
                                              fast_gain=10.0, fast_volatility=True)
            system.surprise_fast, system.surprise_slow = volatility, 0.0
            self.pair(lattice, system)
            system.feedback(-1, lattice.context_clock)
            return lattice.nodes[SOURCE].links[MOTOR].fast

        quiet, alarmed = fast_after(0.0), fast_after(1.0)
        self.assertLess(alarmed, quiet)
        self.assertGreater(abs(alarmed), 0)
        with self.assertRaises(ValueError):
            self.circuit(fast_volatility=1)

    def test_attention_favours_contacts_with_consistent_outcomes(self):
        lattice, system, _ = self.circuit(attention=True)
        steady, conflicting = (SOURCE, MOTOR), (PEER, MOTOR)
        for index in range(40):
            mean, square = system.outcome_stats.get(steady, (0.0, 0.0))
            system.outcome_stats[steady] = mean + 0.05 * (1 - mean), square + 0.05 * (1 - square)
            outcome = 1.0 if index % 2 else -1.0
            mean, square = system.outcome_stats.get(conflicting, (0.0, 0.0))
            system.outcome_stats[conflicting] = (mean + 0.05 * (outcome - mean),
                                                 square + 0.05 * (1 - square))
        self.assertGreater(system._reliability(steady), 2 * system._reliability(conflicting))
        self.assertLess(system._reliability(conflicting), 0.3)
        self.assertEqual(system._reliability((OTHER_MOTOR, MOTOR)), 1.0)
        with self.assertRaises(ValueError):
            self.circuit(attention=1)

    def test_fast_consolidation_moves_fast_memory_only_for_registered_sources(self):
        lattice, system, _ = self.circuit(decay=0.99, critic_decay=0.9, pairing_decay=0.5,
                                          fast_gain=10.0, fast_consolidation=0.5)
        system.consolidating_sources.add(SOURCE)
        link = lattice.nodes[SOURCE].links[MOTOR]
        labile_before = link.labile
        self.pair(lattice, system)
        system.feedback(1, lattice.context_clock)
        self.assertGreater(link.fast, 0)
        self.assertGreater(link.labile - labile_before, system.rate * 0.1)
        for value in (-0.1, 1.5, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.circuit(fast_consolidation=value)

    def test_td_bootstrap_chains_values_and_outcomes_close_the_chain(self):
        lattice, system, _ = self.circuit(decay=0.99, critic_decay=0.9, pairing_decay=0.5, td=True,
                                          td_discount=1.0)
        lattice.nodes[PEER].links[POSITIVE_REWARD].weight = 0.6
        self.step(lattice, system, stimulus={SOURCE})
        system.bootstrap(lattice.context_clock, {SOURCE})
        self.assertEqual(system._td_value, 0.0)
        self.step(lattice, system, currents={MOTOR: 2, OTHER_MOTOR: -2, PEER: -2})
        link = lattice.nodes[SOURCE].links[MOTOR]
        before = link.weight
        system.bootstrap(lattice.context_clock, {PEER})
        self.assertAlmostEqual(system.last_td_error, 0.6)
        self.assertGreater(link.weight, before)
        system.feedback(0.0, lattice.context_clock)
        self.assertAlmostEqual(system.last_prediction_error, -0.6)
        self.assertIsNone(system._td_value)
        system.bootstrap(lattice.context_clock, {PEER}, intrinsic=0.3)
        self.assertEqual(system.td_updates, 1)
        system.reset_activity()
        self.assertIsNone(system._td_value)
        for options in ({"td": 1}, {"td_discount": 1.5}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.circuit(**options)

    def test_frustration_suppresses_contacts_that_fall_short_of_their_expectation(self):
        _, system, _ = self.circuit(td=True, frustration_gain=1.0, frustration_decay=0.5)
        edge = (SOURCE, MOTOR)
        self.assertEqual(system._frustrate([edge], 0.0, 0), 0.0)
        self.assertNotIn(edge, system.frustration)
        for tick in range(1, 30):
            system._frustrate([edge], 1.0, tick)
        shortfall = system._frustrate([edge], 0.0, 30)
        self.assertGreater(shortfall, 0.9)
        self.assertGreater(system.suppression(edge, 30), 0.8)
        self.assertLess(system.suppression(edge, 32), system.suppression(edge, 30) * 0.3)
        decayed = system.suppression(edge, 33)
        system._frustrate([edge], 1.0, 33)
        self.assertLess(system.suppression(edge, 33), decayed)
        system.reset_activity()
        self.assertEqual(system.suppression(edge, 33), 0.0)
        for value in (0.0, 1.0, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.circuit(td=True, frustration_decay=value)

    def test_pairing_decay_validation_and_default(self):
        _, system, _ = self.circuit(decay=0.99)
        self.assertEqual(system.pairing_decay, system.decay)
        for value in (float("nan"), float("inf"), -0.01, 1.01):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.circuit(pairing_decay=value)

    def test_negative_replay_contact_is_not_modified(self):
        lattice, system, _ = self.circuit()
        link = lattice.nodes[SOURCE].links[MOTOR]
        link.weight = link.labile = -0.3
        self.step(lattice, system, stimulus={SOURCE})
        self.step(lattice, system, currents={MOTOR: 2})
        system.feedback(1, lattice.context_clock)
        self.assertEqual(link.weight, -0.3)
        self.assertNotIn((SOURCE, MOTOR), system.eligibility)

    def test_removed_contact_is_safe_at_tick_and_feedback(self):
        lattice, system, dirty = self.circuit()
        self.pair(lattice, system)
        system.feedback(1, lattice.context_clock)
        edge = SOURCE, PEER
        self.assertIn(edge, system.eligibility)
        self.assertIn(edge, dirty)
        del lattice.nodes[SOURCE].links[PEER]
        self.step(lattice, system, stimulus={SOURCE, PEER})
        system.feedback(1, lattice.context_clock)
        self.assertNotIn(edge, system.eligibility)
        self.assertNotIn(edge, dirty)
        self.assertNotIn(PEER, lattice.nodes[SOURCE].association_dirty)

    def test_ablation_can_discard_shared_dirty_before_feedback_or_sleep(self):
        lattice, system, dirty = self.circuit()
        self.pair(lattice, system)
        system.feedback(1, lattice.context_clock)
        edge = SOURCE, PEER
        with self.assertRaises(ValueError):
            system.discard_removed_contacts([edge])
        self.assertIn(edge, dirty)
        del lattice.nodes[SOURCE].links[PEER]
        system.discard_removed_contacts([edge])
        self.assertNotIn(edge, system.eligibility)
        self.assertNotIn(edge, dirty)
        self.assertNotIn(PEER, lattice.nodes[SOURCE].association_dirty)

    def test_explicit_activity_lesion_preserves_weights_and_counters(self):
        lattice, system, dirty = self.circuit()
        self.pair(lattice, system)
        self.step(lattice, system, stimulus={POSITIVE_REWARD})
        self.assertGreater(system.predicted_reward, 0)
        system.feedback(1, lattice.context_clock)
        weights = {
            (source, target): (link.weight, link.labile, link.stable, link.contradictions)
            for source, node in lattice.nodes.items()
            for target, link in node.links.items()
        }
        counters = (system.feedback_count, system.reward_updates, system.critic_updates,
                    system.last_prediction_error)
        dirty_before = dirty.copy()
        lattice.reset_activity()
        system.reset_activity()
        self.assertEqual(system.predicted_reward, 0)
        self.assertEqual(system.eligibility, {})
        self.assertEqual(system.pending_currents(lattice.context_clock + 1), {})
        self.assertEqual(counters, (system.feedback_count, system.reward_updates,
                                    system.critic_updates, system.last_prediction_error))
        self.assertEqual(dirty_before, dirty)
        self.assertEqual(weights, {
            (source, target): (link.weight, link.labile, link.stable, link.contradictions)
            for source, node in lattice.nodes.items()
            for target, link in node.links.items()
        })
        self.step(lattice, system, stimulus={MOTOR})
        self.assertEqual(system.feedback(1, lattice.context_clock), 0)

    def test_target_normalization_limits_shared_updates(self):
        lattice, system, _ = self.circuit()
        peer = lattice.nodes[PEER]
        peer.neighbours += (MOTOR,)
        peer.forge_link(MOTOR, 0.3)
        self.step(lattice, system, stimulus={SOURCE, PEER})
        self.step(lattice, system, currents={OTHER_MOTOR: -2})
        before = sum(lattice.nodes[p].links[MOTOR].weight for p in (SOURCE, PEER))
        system.feedback(1, lattice.context_clock)
        after = sum(lattice.nodes[p].links[MOTOR].weight for p in (SOURCE, PEER))
        self.assertAlmostEqual(after - before, system.rate)

    def test_invalid_feedback_and_time_leave_weights_unchanged(self):
        lattice, system, _ = self.circuit()
        self.pair(lattice, system)
        before = lattice.nodes[SOURCE].links[MOTOR].weight
        for reward in (math.nan, math.inf, -math.inf, 1.01, -1.01):
            with self.subTest(reward=reward), self.assertRaises(ValueError):
                system.feedback(reward, lattice.context_clock)
        with self.assertRaises(ValueError):
            system.feedback(1, lattice.context_clock - 1)
        with self.assertRaises(ValueError):
            system.observe_tick(set(), set(), lattice.context_clock, True)
        self.assertEqual(lattice.nodes[SOURCE].links[MOTOR].weight, before)


if __name__ == "__main__":
    unittest.main()
