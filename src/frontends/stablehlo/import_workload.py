# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["jaxlib==0.5.3"]
# ///
"""Read verified StableHLO workload signatures."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from jaxlib.mlir import ir
from jaxlib.mlir._mlir_libs import register_jax_dialects
from jaxlib.mlir.dialects import stablehlo

if TYPE_CHECKING:
    from tisa.goal_achiever import SelectionResult
    from tisa.goals.definition import GoalDefinition
    from tisa.hardwares.cost import Target


@dataclass(frozen=True)
class Contraction:
    name: str
    lhs_shape: tuple[int, int]
    rhs_shape: tuple[int, int]
    lhs_axis: int
    rhs_axis: int
    accumulate: bool = False

    @property
    def output_shape(self) -> tuple[int, int]:
        return (self.lhs_shape[1 - self.lhs_axis], self.rhs_shape[1 - self.rhs_axis])


@dataclass(frozen=True)
class Convolution:
    name: str
    image_shape: tuple[int, int]
    filter_shape: tuple[int, int]
    output_shape: tuple[int, int]


def tensor_shape(value: ir.Value, element: str, rank: int) -> tuple[int, ...]:
    if not ir.RankedTensorType.isinstance(value.type):
        raise ValueError("expected a ranked tensor")
    tensor = ir.RankedTensorType(value.type)
    if tensor.rank != rank or str(tensor.element_type) != element:
        raise ValueError(f"expected a rank-{rank} {element} tensor, got {tensor}")
    if not tensor.has_static_shape or any(size <= 0 for size in tensor.shape):
        raise ValueError("expected a static, nonempty tensor")
    if tensor.encoding is not None:
        raise ValueError("tensor encodings are unsupported")
    return tuple(tensor.shape)


def check_precision(op: stablehlo.DotGeneralOp) -> None:
    if "precision_config" in op.attributes and any(
        str(value) != "#stablehlo<precision DEFAULT>" for value in op.precision_config
    ):
        name = op.operation.name.removeprefix("stablehlo.")
        raise ValueError(f"expected default {name} precision")


def read_contraction(
    name: str,
    shapes: Sequence[tuple[int, ...]],
    dot: stablehlo.DotGeneralOp,
    extra: Sequence[stablehlo.AddOp],
    block: ir.Block,
) -> Contraction:
    allowed = {"dot_dimension_numbers", "precision_config"}
    if {attr.name for attr in dot.attributes} - allowed:
        raise ValueError("unsupported dot_general attribute")
    check_precision(dot)
    dims = stablehlo.DotDimensionNumbers(dot.dot_dimension_numbers)
    lhs_axes = dims.lhs_contracting_dimensions
    rhs_axes = dims.rhs_contracting_dimensions
    if (
        dims.lhs_batching_dimensions
        or dims.rhs_batching_dimensions
        or len(lhs_axes) != 1
        or len(rhs_axes) != 1
    ):
        raise ValueError("expected one contraction axis per input and no batch axes")
    lhs_axis, rhs_axis = lhs_axes[0], rhs_axes[0]
    workload = Contraction(name, *shapes, lhs_axis, rhs_axis, bool(extra))
    if tensor_shape(dot.result, "i32", 2) != workload.output_shape:
        raise ValueError("matmul result shape does not match the free axes")
    if extra:
        (add,) = extra
        initial = block.arguments[2]
        if (
            list(add.operands) not in ([dot.result, initial], [initial, dot.result])
            or tensor_shape(initial, "i32", 2) != workload.output_shape
        ):
            raise ValueError("expected to add the initial accumulator to the matmul")
    return workload


def read_convolution(
    name: str, shapes: Sequence[tuple[int, ...]], op: stablehlo.ConvolutionOp
) -> Convolution:
    allowed = {
        "dimension_numbers",
        "window_strides",
        "padding",
        "lhs_dilation",
        "rhs_dilation",
        "window_reversal",
        "batch_group_count",
        "feature_group_count",
        "precision_config",
    }
    if {attr.name for attr in op.attributes} - allowed:
        raise ValueError("unsupported convolution attribute")
    check_precision(op)
    dims = stablehlo.ConvDimensionNumbers(op.dimension_numbers)
    if (
        dims.input_batch_dimension != 0
        or dims.input_feature_dimension != 3
        or list(dims.input_spatial_dimensions) != [1, 2]
        or dims.kernel_input_feature_dimension != 2
        or dims.kernel_output_feature_dimension != 3
        or list(dims.kernel_spatial_dimensions) != [0, 1]
        or dims.output_batch_dimension != 0
        or dims.output_feature_dimension != 3
        or list(dims.output_spatial_dimensions) != [1, 2]
    ):
        raise ValueError("expected NHWC input and output and HWIO filter")

    for attribute in ("window_strides", "lhs_dilation", "rhs_dilation"):
        value = getattr(op, attribute)
        if value is not None and list(value) != [1, 1]:
            raise ValueError(f"expected unit {attribute}")
    if op.padding is not None:
        padding = ir.DenseIntElementsAttr(op.padding)
        if not padding.is_splat or ir.IntegerAttr(padding.get_splat_value()).value != 0:
            raise ValueError("expected zero padding")
    if op.window_reversal is not None and any(op.window_reversal):
        raise ValueError("expected a filter without reversal")
    image, kernel = shapes
    output = tensor_shape(op.result, "i32", 4)
    if (
        op.batch_group_count.value != 1
        or op.feature_group_count.value != 1
        or image[0] != 1
        or image[3] != 1
        or kernel[2:] != (1, 1)
    ):
        raise ValueError("expected one batch and one input and output channel")
    return Convolution(name, image[1:3], kernel[:2], output[1:3])


def import_workload(source: str | bytes) -> Contraction | Convolution:
    registry = ir.DialectRegistry()
    register_jax_dialects.register_dialects(registry)
    with ir.Context() as context:
        context.append_dialect_registry(registry)
        stablehlo.register_dialect(context)
        module = ir.Module.parse(source)
        module.operation.verify()
        functions = list(module.body.operations)
        if len(functions) != 1 or functions[0].operation.name != "func.func":
            raise ValueError("expected one workload function")
        function = functions[0]
        if len(function.body.blocks) != 1:
            raise ValueError("expected one function body block")
        block = function.body.blocks[0]
        operations = list(block.operations)
        names = [op.operation.name for op in operations]
        prefix = ["stablehlo.convert", "stablehlo.convert"]
        dot = prefix + ["stablehlo.dot_general"]
        conv = prefix + ["stablehlo.convolution"]
        if names == dot + ["stablehlo.add", "func.return"]:
            rank, num_inputs = 2, 3
        elif names == dot + ["func.return"]:
            rank, num_inputs = 2, 2
        elif names == conv + ["func.return"]:
            rank, num_inputs = 4, 2
        else:
            raise ValueError(
                "expected two converts followed by a supported computation and return"
            )
        if len(block.arguments) != num_inputs:
            raise ValueError(f"expected {num_inputs} workload inputs")
        inputs = list(block.arguments)[:2]
        shapes = [tensor_shape(arg, "i8", rank) for arg in inputs]
        first, second, operation, *tail = operations
        conversions = {op.operands[0]: op.result for op in (first, second)}
        for arg, shape in zip(inputs, shapes):
            if (
                arg not in conversions
                or tensor_shape(conversions[arg], "i32", rank) != shape
            ):
                raise ValueError(
                    "expected a shape-preserving i8 to i32 conversion for each input"
                )
        if list(operation.operands) != [conversions[arg] for arg in inputs]:
            raise ValueError(
                "computation must consume the converted inputs in argument order"
            )
        if list(tail[-1].operands) != [operations[-2].result]:
            raise ValueError("function must return the computed result")
        name = function.name.value
        if rank == 4:
            return read_convolution(name, shapes, operation)
        return read_contraction(name, shapes, operation, tail[:-1], block)


def import_contraction(source: str | bytes) -> Contraction:
    workload = import_workload(source)
    if not isinstance(workload, Contraction) or workload.accumulate:
        raise ValueError("expected a standalone dot_general")
    return workload


def select_matmul(
    source: str | bytes,
    target: Target,
    *,
    goal: GoalDefinition | None = None,
    max_cycles: int | None = None,
) -> SelectionResult | None:
    """Select a kernel for a standard static i8 matmul, or defer to the compiler.

    Pass the target's goal if it defines its own signed i8 to i32 matmul.
    Returns None for unsupported workloads. A selection with no winner reports
    why the target could not supply a kernel for an otherwise supported workload.
    """
    try:
        workload = import_contraction(source)
    except ValueError:
        return None
    if (workload.lhs_axis, workload.rhs_axis) != (1, 0):
        return None
    m, k = workload.lhs_shape
    _, n = workload.rhs_shape
    if goal is None:
        from tisa.goals.library.matmul import matmul

        goal = matmul
    from tisa import i8, i32
    from tisa.goal_achiever import GoalAchiever

    candidates = tuple(
        schedule
        for schedule in target.schedules(goal)
        if tuple(tensor.layout.dtype for tensor in schedule.goal.inputs) == (i8, i8)
        and tuple(tensor.layout.dtype for tensor in schedule.goal.outputs) == (i32,)
    )
    return GoalAchiever.achieve(
        target,
        goal,
        candidates,
        shape={"M": m, "K": k, "N": n},
        max_cycles=max_cycles,
    )
