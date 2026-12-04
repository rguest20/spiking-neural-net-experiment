import random
import unittest
from unittest.mock import patch

from brain import MotorController
from experiments.sensorimotor_detour import CUES, make_brain


class DetourCueLatchTest(unittest.TestCase):
    def test_retains_and_resets_cue_outside_the_motor_controller(self):
        controller = make_brain(random.Random(17), memory=True)
        observation = (1, 0)
        with patch.object(MotorController, "act", return_value=0) as act:
            controller.act({observation, CUES[0]}, learning=False)
            controller.act({observation}, learning=False)
            self.assertEqual(act.call_args.args[0], {observation, CUES[0]})
            controller.act({observation, CUES[1]}, learning=False)
            self.assertEqual(act.call_args.args[0], {observation, CUES[1]})
            controller.reset()
            controller.act({observation}, learning=False)
            self.assertEqual(act.call_args.args[0], {observation})
