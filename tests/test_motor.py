import random
import unittest
from unittest.mock import patch

from brain import MotorController, SpikingLattice, SpikingNode


class MotorMechanismsTest(unittest.TestCase):
    def test_a_witnessed_failure_weakens_only_its_motor_path(self):
        cue, relay = (0, 0), (1, 0)
        motors = ((2, 0), (2, 1), (2, 2))
        nodes = {motor: SpikingNode(()) for motor in motors}
        nodes[cue] = SpikingNode((relay,))
        nodes[cue].forge_link(relay, 1.0, plastic=False)
        nodes[relay] = SpikingNode(motors)
        for motor in motors:
            nodes[relay].forge_link(motor, 0.3)
        controller = MotorController(SpikingLattice(nodes=nodes, sparse=True), motors, random.Random(17))
        rng = controller.rng.getstate()

        controller.watch({cue}, 1)
        self.assertEqual(controller.lattice.spikes, {relay})
        self.assertEqual(controller.eligibility, {(relay, motors[1]): 1.0})
        controller.feedback(-1.0)
        self.assertAlmostEqual(nodes[relay].links[motors[1]].weight, 0.18)
        self.assertEqual(nodes[relay].links[motors[0]].weight, 0.3)
        self.assertEqual(nodes[relay].links[motors[2]].weight, 0.3)
        self.assertEqual(controller.rng.getstate(), rng)

    def inhibitory_circuit(self, learn_inhibitory: bool) -> tuple[MotorController, tuple[int, int]]:
        sensory, excitatory, inhibitory = (0, 0), (1, 0), (1, 1)
        motors = ((2, 0), (2, 1))
        nodes = {
            sensory: SpikingNode((excitatory, inhibitory)),
            excitatory: SpikingNode((motors[0],)),
            inhibitory: SpikingNode((motors[0],)),
            motors[0]: SpikingNode((), threshold=0.04),
            motors[1]: SpikingNode((), threshold=0.04),
        }
        nodes[sensory].forge_link(excitatory, 1.0, plastic=False)
        nodes[sensory].forge_link(inhibitory, 1.0, plastic=False)
        nodes[excitatory].forge_link(motors[0], 0.5)
        nodes[inhibitory].forge_link(motors[0], -0.25)
        controller = MotorController(SpikingLattice(nodes=nodes, sparse=True), motors, random.Random(1),
                                     exploration=0.0, learn_inhibitory=learn_inhibitory)
        return controller, sensory

    def test_reward_updates_inhibitory_eligible_link_without_changing_polarity(self):
        controller, sensory = self.inhibitory_circuit(True)
        self.assertEqual(controller.act({sensory}, learning=True), 0)
        edge = ((1, 1), (2, 0))
        self.assertIn(edge, controller.eligibility)
        link = controller.lattice.nodes[edge[0]].links[edge[1]]
        controller.feedback(1.0)
        self.assertAlmostEqual(link.weight, -0.13)
        controller.eligibility[edge] = 100.0
        controller.feedback(1.0)
        self.assertEqual(link.weight, -0.04)
        controller.eligibility[edge] = 100.0
        controller.feedback(-1.0)
        self.assertEqual(link.weight, -1.0)

    def test_inhibitory_learning_is_disabled_by_default(self):
        controller, sensory = self.inhibitory_circuit(False)
        self.assertEqual(controller.act({sensory}, learning=True), 0)
        edge = ((1, 1), (2, 0))
        self.assertNotIn(edge, controller.eligibility)
        controller.feedback(1.0)
        self.assertEqual(controller.lattice.nodes[edge[0]].links[edge[1]].weight, -0.25)

    def test_extra_exploration_current_competes_neurally_and_is_off_during_evaluation(self):
        sensory = (0, 0)
        hidden = tuple((1, index) for index in range(4))
        motors = ((2, 0), (2, 1))

        def controller(extra: float, *, avoid: bool = False, blocked: bool = False,
                       all_blocked: bool = False) -> MotorController:
            nodes = {sensory: SpikingNode(hidden)}
            nodes.update({cell: SpikingNode((motors[0],)) for cell in hidden})
            nodes.update({motor: SpikingNode((), threshold=0.04) for motor in motors})
            if blocked or all_blocked:
                nodes[motors[1]].refractory = 3
            if all_blocked:
                nodes[motors[0]].refractory = 3
            for cell in hidden:
                nodes[sensory].forge_link(cell, 1.0, plastic=False)
                nodes[cell].forge_link(motors[0], 1.0)
            return MotorController(SpikingLattice(nodes=nodes, sparse=True), motors, random.Random(1),
                                   exploration=1.0, rate=0.0, continuous=True,
                                   exploration_current=extra, explore_available=avoid)

        self.assertEqual(controller(0.0).act({sensory}, learning=True), 0)
        self.assertEqual(controller(10.0).act({sensory}, learning=True), 1)
        self.assertEqual(controller(10.0).act({sensory}, learning=False), 0)
        for extra in (-1.0, float("inf"), float("nan")):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                controller(extra)

        available = controller(10.0, avoid=True, blocked=True)
        with patch.object(available.lattice, "tick", wraps=available.lattice.tick) as tick:
            self.assertEqual(available.act({sensory}, learning=True), 0)
        self.assertEqual(tick.call_args_list[-1].args[0], {motors[0]})
        self.assertEqual(tick.call_args_list[-1].kwargs["currents"], {motors[0]: 10.0})

        blocked = controller(10.0, avoid=True, all_blocked=True)
        with patch.object(blocked.lattice, "tick", wraps=blocked.lattice.tick) as tick:
            self.assertIsNone(blocked.act({sensory}, learning=True))
        self.assertIsNone(tick.call_args_list[-1].args[0])
