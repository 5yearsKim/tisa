import unittest

import tisa
from examples.gemmini.goal import conv2d as gemmini_conv2d
from examples.gemmini.hardware_mapping import chip, gemmini, gemmini_timing, mapping
from examples.gemmini.schedule import conv2d_weight_stationary
from tisa.goals.evaluation import GoalEvaluation
from tisa.goals.library.conv2d import conv2d
from tisa.instructions.simulation import Simulation
from tisa.schedules.evaluation import validate_goal_shape


class PortableConv2dTest(unittest.TestCase):
    def test_gemmini_refines_portable_convolution(self):
        self.assertIsNone(conv2d.isa)
        self.assertEqual(conv2d.name, "tisa.conv2d")
        for tensor in (*conv2d.inputs, *conv2d.outputs):
            self.assertEqual(tensor.layout.dtype, tisa.Numeric)
            self.assertIsNone(tensor.bank)
        self.assertEqual(gemmini_conv2d.calls, (conv2d,))
        self.assertEqual(gemmini_conv2d.requirements, conv2d.requirements)
        self.assertEqual(gemmini_conv2d.formula.dtype, tisa.i8)
        self.assertEqual(gemmini_conv2d.formula.overflow, "saturate")
        self.assertEqual(
            [
                tensor.bank
                for tensor in (*gemmini_conv2d.inputs, *gemmini_conv2d.outputs)
            ],
            ["dram_i8", "dram_i8", "dram_i8"],
        )
        target = gemmini.map_hardware(chip, mapping=mapping, timing=gemmini_timing)
        result = target.select(conv2d, shape=dict(H=3, W=4, K=2, OH=2, OW=3))
        self.assertIs(result.winner.schedule, conv2d_weight_stationary)

    def test_integer_outputs_saturate_and_filter_is_cross_correlated(self):
        @tisa.portable_goal("test.integer_conv2d")
        def integer_conv2d(X: tisa.i32[2, 3], F: tisa.i32[2, 2], *, Y: tisa.i8[1, 2]):
            conv2d(X, F, Y=Y)

        cases = (
            ([[1000, -1000, 1000], [0, 0, 0]], [[1, 0], [0, 0]], [[127, -128]]),
            ([[1, 2, 3], [4, 5, 6]], [[1, 2], [3, 4]], [[37, 47]]),
        )
        for image, kernel, output in cases:
            with self.subTest(image=image):
                values = GoalEvaluation(
                    Simulation({}), {"X": image, "F": kernel, "Y": output}
                )
                self.assertTrue(
                    all(
                        expected == actual
                        for _, expected, actual in values.checks(integer_conv2d, {})
                    )
                )

    def test_float_outputs_round_after_exact_accumulation(self):
        @tisa.portable_goal("test.float_conv2d")
        def float_conv2d(X: tisa.f32[3, 3], F: tisa.f32[3, 3], *, Y: tisa.f32[1, 1]):
            conv2d(X, F, Y=Y)

        values = GoalEvaluation(
            Simulation({}),
            {
                "X": [[2.0**24, 1.0, -(2.0**24)], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                "F": [[1.0] * 3 for _ in range(3)],
                "Y": [[1.0]],
            },
        )
        self.assertEqual(float_conv2d.formula.dtype, tisa.f32)
        self.assertEqual(float_conv2d.formula.overflow, "round")
        self.assertEqual(
            [
                (expected, actual)
                for _, expected, actual in values.checks(float_conv2d, {})
            ],
            [(1.0, 1.0)],
        )

    def test_geometry_and_conversion_policy_are_checked(self):
        with self.assertRaisesRegex(ValueError, "requires"):
            validate_goal_shape(conv2d, dict(H=2, W=2, K=2, OH=2, OW=1))
        with self.assertRaisesRegex(ValueError, "inconsistent dimension K"):

            @tisa.portable_goal("test.nonsquare_conv2d")
            def nonsquare_conv2d(
                X: tisa.i8[2, 3], F: tisa.i8[1, 2], *, Y: tisa.i8[2, 2]
            ):
                conv2d(X, F, Y=Y)

        with self.assertRaisesRegex(ValueError, "either overflow or integer_overflow"):

            @tisa.portable_goal("test.conflicting_conversion")
            def conflicting_conversion(X: tisa.i8[1], *, Y: tisa.i8[1]):
                tisa.ensure(
                    Y[0]
                    == tisa.cast(
                        X[0],
                        dtype=Y.dtype,
                        overflow="wrap",
                        integer_overflow="saturate",
                    )
                )
