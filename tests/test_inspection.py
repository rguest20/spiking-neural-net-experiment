import random
import unittest

from experiments.scaffolding.inspection import Inspection, InspectionPolicy
from experiments.scaffolding.inspection_transfer import InspectionTransfer


class InspectionPolicyTest(unittest.TestCase):
    def test_unseen_mount_can_transfer_then_override_its_prior(self):
        rng = random.Random(42)
        options = (Inspection("left", 0.2), Inspection("right", 0.2))
        transfer = InspectionTransfer()
        policy = InspectionPolicy(exploration=1, transfer=transfer)

        def view(context: frozenset[str], *, learning: bool = False) -> str | None:
            choice = policy.choose(context, False, options, rng, learning=learning)
            return choice.action if choice else None

        for side in ("left", "right"):
            for paint in ("white", "yellow"):
                context = frozenset({f"offset:{side}", f"paint:{paint}"})
                for _ in range(100):
                    policy.feedback(view(context, learning=True) == side)
        policy.consolidate()
        self.assertEqual(transfer.features[False], {"offset:left", "offset:right"})

        novel = frozenset({"offset:left", "paint:green"})
        self.assertEqual(view(novel), "left")
        for _ in range(48):
            policy.feedback(view(novel, learning=True) == "right")
        self.assertEqual(view(novel), "right")
        self.assertEqual(view(frozenset({"offset:left", "paint:white"})), "left")

    def test_false_alarm_preserves_estimates_and_allows_later_revision(self):
        rng = random.Random(17)
        options = (Inspection("left", 0.2), Inspection("right", 0.2))
        arch = frozenset({"arch"})
        bracket = frozenset({"bracket"})
        policy = InspectionPolicy(exploration=1)

        def choose(context: frozenset[str], *, learning: bool = False) -> str | None:
            view = policy.choose(context, False, options, rng, learning=learning)
            return view.action if view else None

        for context, useful in ((arch, "left"), (bracket, "right")):
            for _ in range(200):
                policy.feedback(choose(context, learning=True) == useful)
        policy.exploration = 0

        for misses in range(3):
            self.assertEqual(choose(arch, learning=True), "left")
            policy.feedback(False)
            self.assertEqual(policy.rechecks, int(misses == 2))
        self.assertEqual(choose(arch), "left")

        for _ in range(10):
            policy.feedback(choose(arch, learning=True) == "left")
        self.assertEqual(policy.revisions, 0)
        self.assertEqual(choose(arch), "left")

        for _ in range(30):
            policy.feedback(choose(arch, learning=True) == "right")
        self.assertEqual(policy.rechecks, 2)
        self.assertEqual(policy.revisions, 1)
        self.assertEqual(choose(arch), "right")
        self.assertEqual(choose(bracket), "right")
