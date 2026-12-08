import unittest
from dataclasses import replace
from unittest.mock import patch

import tisa
from examples.gemmini.goal import matmul as gemmini_matmul
from examples.gemmini.hardware_mapping import chip, gemmini, gemmini_timing, mapping
from examples.gemmini.schedule import matmul_output_stationary, matmul_weight_stationary
from examples.sample.goal import matmul as sample_matmul
from examples.sample.hardware import sample_timing
from examples.sample.run import chip as sample_chip, sample, mapping as sample_mapping
from examples.sample.schedule import matmul_tiled
from tisa.goal_achiever import GoalAchiever
from tisa.goals.library.matmul import matmul as portable_matmul
from tisa.nodes import Comparison, Constant, Name
from tisa.verifier import VerificationInconclusive


schedule_verifier = tisa.ScheduleVerifier()


class SelectionTest(unittest.TestCase):
    def setUp(self):
        self.sample = sample.map_hardware(sample_chip, mapping=sample_mapping, timing=sample_timing)
        self.gemmini_hw = gemmini.map_hardware(
            chip, mapping=mapping, timing=gemmini_timing
        )

    def test_targets_select_schedules_for_their_matmul_goal(self):
        shape = {"M": 3, "K": 3, "N": 3}
        self.assertIs(matmul_tiled.goal, sample_matmul)
        self.assertIs(gemmini_matmul.isa, gemmini)
        self.assertEqual(gemmini_matmul.postconditions, sample_matmul.postconditions)
        self.assertIs(matmul_weight_stationary.goal, gemmini_matmul)
        self.assertIs(matmul_output_stationary.goal, gemmini_matmul)
        self.assertIn(matmul_weight_stationary, self.gemmini_hw.schedules(portable_matmul))
        self.assertIn(matmul_output_stationary, self.gemmini_hw.schedules(portable_matmul))
        self.assertIs(self.sample.select(replace(portable_matmul), shape=shape).winner.schedule, matmul_tiled)
        goal = gemmini_matmul
        result = GoalAchiever.achieve(
            self.gemmini_hw, goal, self.gemmini_hw.schedules(goal), shape=shape
        )
        self.assertEqual(result, self.gemmini_hw.select(goal, shape=shape))
        self.assertIs(result.winner.schedule, matmul_weight_stationary)
        estimates = {item.schedule.name: item.estimate.cycles for item in result.candidates}
        self.assertEqual(estimates[matmul_weight_stationary.name], 250)
        self.assertEqual(estimates[matmul_output_stationary.name], 264)
        self.assertIs(
            self.gemmini_hw.select(
                gemmini_matmul, shape={"M": 2, "K": 2, "N": 2}
            ).winner.schedule,
            matmul_output_stationary,
        )

    def test_shape_limits_belong_to_schedules_and_can_prompt_fallback(self):
        shape = {"M": 5, "K": 2, "N": 2}
        result = self.gemmini_hw.select(gemmini_matmul, shape=shape)
        self.assertIsNone(result.winner)
        self.assertEqual({item.status for item in result.candidates}, {"inapplicable"})
        self.assertIn("M <= 4", result.candidates[0].reason)
        with self.assertRaisesRegex(ValueError, "M <= 4"):
            schedule_verifier.verify(matmul_weight_stationary, shape=shape)
        self.assertIs(self.sample.select(portable_matmul, shape=shape).winner.schedule, matmul_tiled)
        result = self.sample.select(portable_matmul, shape={"M": 100, "K": 2, "N": 2})
        self.assertIsNone(result.winner)
        self.assertIn("capacity", result.candidates[0].reason)

    def test_conflicting_definition_and_invalid_shape_are_request_errors(self):
        with self.assertRaisesRegex(ValueError, "conflicting definitions"):
            self.sample.select(
                replace(portable_matmul, requirements=(Comparison(Name("M"), "==", Constant(1)),)),
                shape={"M": 1, "K": 1, "N": 1},
            )
        with self.assertRaisesRegex(ValueError, "exactly these goal dimensions"):
            self.sample.select(portable_matmul, shape={"M": 1})
        other_goal = replace(portable_matmul, name="vendor.other_matmul", calls=())
        self.assertEqual(self.sample.schedules(other_goal), ())

    def test_cheapest_incorrect_candidate_cannot_win(self):
        broken = replace(matmul_tiled, name="broken", body=())
        with patch.dict(sample._schedules, broken=broken):
            result = self.sample.select(portable_matmul, shape={"M": 2, "K": 2, "N": 2})
        self.assertIs(result.winner.schedule, matmul_tiled)
        rejection = next(item for item in result.candidates if item.schedule is broken)
        self.assertEqual(rejection.status, "invalid")
        self.assertIn("counterexample", rejection.reason)

    def test_reject_unproven_and_over_budget_candidates(self):
        shape = {"M": 1, "K": 1, "N": 1}
        with patch.object(tisa.ScheduleVerifier, "verify", side_effect=VerificationInconclusive("timeout")):
            result = self.sample.select(portable_matmul, shape=shape)
        self.assertIsNone(result.winner)
        self.assertEqual(result.candidates[0].status, "inconclusive")

        result = self.sample.select(portable_matmul, shape=shape, max_cycles=0)
        self.assertIsNone(result.winner)
        self.assertEqual(result.candidates[0].status, "over_budget")
        self.assertGreater(result.candidates[0].estimate.cycles, 0)

        incomplete_timing = replace(sample_timing, operations={
            name: rule for name, rule in sample_timing.operations.items() if name != "mma"
        })
        target = sample.map_hardware(sample_chip, mapping=sample_mapping, timing=incomplete_timing)
        result = target.select(portable_matmul, shape=shape)
        self.assertIsNone(result.winner)
        self.assertEqual(result.candidates[0].status, "unpriced")
        self.assertIn("mma: no operation in target timing model", result.candidates[0].reason)
