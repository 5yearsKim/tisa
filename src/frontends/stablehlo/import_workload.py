# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["jaxlib==0.5.3"]
# ///
"""Read verified StableHLO workloads and pass matmul contractions to TISA Core."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys

from jaxlib.mlir import ir
from jaxlib.mlir._mlir_libs import register_jax_dialects
from jaxlib.mlir.dialects import stablehlo


@dataclass(frozen=True)
class Contraction:
    name: str
    lhs_shape: tuple[int, int]
    rhs_shape: tuple[int, int]
    lhs_axis: int
    rhs_axis: int
    accumulate: bool = False

    @property
    def output_shape(self):
        return (self.lhs_shape[1 - self.lhs_axis], self.rhs_shape[1 - self.rhs_axis])

    def compiler_arguments(self):
        dims = (*self.lhs_shape, *self.rhs_shape, self.lhs_axis, self.rhs_axis)
        return [self.name, *map(str, dims)]


@dataclass(frozen=True)
class Convolution:
    name: str
    image_shape: tuple[int, int]
    filter_shape: tuple[int, int]
    output_shape: tuple[int, int]


def tensor_shape(value, element, rank):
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


def check_precision(op):
    if "precision_config" in op.attributes and any(
        str(value) != "#stablehlo<precision DEFAULT>" for value in op.precision_config
    ):
        name = op.operation.name.removeprefix("stablehlo.")
        raise ValueError(f"expected default {name} precision")


def read_contraction(name, shapes, dot, extra, block):
    allowed = {"dot_dimension_numbers", "precision_config"}
    if {attr.name for attr in dot.attributes} - allowed:
        raise ValueError("unsupported dot_general attribute")
    check_precision(dot)
    dims = stablehlo.DotDimensionNumbers(dot.dot_dimension_numbers)
    lhs_axes = dims.lhs_contracting_dimensions
    rhs_axes = dims.rhs_contracting_dimensions
    if (dims.lhs_batching_dimensions or dims.rhs_batching_dimensions
            or len(lhs_axes) != 1 or len(rhs_axes) != 1):
        raise ValueError("expected one contraction axis per input and no batch axes")
    lhs_axis, rhs_axis = lhs_axes[0], rhs_axes[0]
    workload = Contraction(name, *shapes, lhs_axis, rhs_axis, bool(extra))
    if tensor_shape(dot.result, "i32", 2) != workload.output_shape:
        raise ValueError("matmul result shape does not match the free axes")
    if extra:
        add, = extra
        initial = block.arguments[2]
        if (list(add.operands) not in ([dot.result, initial], [initial, dot.result])
                or tensor_shape(initial, "i32", 2) != workload.output_shape):
            raise ValueError("expected to add the initial accumulator to the matmul")
    return workload


def read_convolution(name, shapes, op):
    allowed = {"dimension_numbers", "window_strides", "padding", "lhs_dilation",
               "rhs_dilation", "window_reversal", "batch_group_count",
               "feature_group_count", "precision_config"}
    if {attr.name for attr in op.attributes} - allowed:
        raise ValueError("unsupported convolution attribute")
    check_precision(op)
    dims = stablehlo.ConvDimensionNumbers(op.dimension_numbers)
    if (dims.input_batch_dimension != 0 or dims.input_feature_dimension != 3
            or list(dims.input_spatial_dimensions) != [1, 2]
            or dims.kernel_input_feature_dimension != 2
            or dims.kernel_output_feature_dimension != 3
            or list(dims.kernel_spatial_dimensions) != [0, 1]
            or dims.output_batch_dimension != 0 or dims.output_feature_dimension != 3
            or list(dims.output_spatial_dimensions) != [1, 2]):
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
    if (op.batch_group_count.value != 1 or op.feature_group_count.value != 1
            or image[0] != 1 or image[3] != 1 or kernel[2:] != (1, 1)):
        raise ValueError("expected one batch and one input and output channel")
    return Convolution(name, image[1:3], kernel[:2], output[1:3])


def import_workload(source):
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
            raise ValueError("expected two converts followed by a supported computation and return")
        if len(block.arguments) != num_inputs:
            raise ValueError(f"expected {num_inputs} workload inputs")
        inputs = list(block.arguments)[:2]
        shapes = [tensor_shape(arg, "i8", rank) for arg in inputs]
        first, second, operation, *tail = operations
        conversions = {op.operands[0]: op.result for op in (first, second)}
        for arg, shape in zip(inputs, shapes):
            if arg not in conversions or tensor_shape(conversions[arg], "i32", rank) != shape:
                raise ValueError("expected a shape-preserving i8 to i32 conversion for each input")
        if list(operation.operands) != [conversions[arg] for arg in inputs]:
            raise ValueError("computation must consume the converted inputs in argument order")
        if list(tail[-1].operands) != [operations[-2].result]:
            raise ValueError("function must return the computed result")
        name = function.name.value
        if rank == 4:
            return read_convolution(name, shapes, operation)
        return read_contraction(name, shapes, operation, tail[:-1], block)


def import_contraction(source):
    workload = import_workload(source)
    if not isinstance(workload, Contraction) or workload.accumulate:
        raise ValueError("expected a standalone dot_general")
    return workload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", type=Path)
    parser.add_argument("--isa", type=Path, required=True)
    parser.add_argument("--compiler", type=Path, default=Path("bazel-bin/tisa-compile"))
    args = parser.parse_args()
    try:
        contraction = import_contraction(args.workload.read_text())
        return subprocess.run([
            args.compiler.resolve(), args.isa, *contraction.compiler_arguments()
        ], check=False).returncode
    except (ir.MLIRError, OSError, ValueError) as error:
        print(f"{args.workload}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
