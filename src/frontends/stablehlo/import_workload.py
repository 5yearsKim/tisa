# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["jaxlib==0.5.3"]
# ///
"""Read a verified StableHLO matmul and pass its contraction to TISA Core."""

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

    def compiler_arguments(self):
        dims = (*self.lhs_shape, *self.rhs_shape, self.lhs_axis, self.rhs_axis)
        return [self.name, *map(str, dims)]


def tensor_shape(value, element):
    if not ir.RankedTensorType.isinstance(value.type):
        raise ValueError("expected a ranked tensor")
    tensor = ir.RankedTensorType(value.type)
    if tensor.rank != 2 or str(tensor.element_type) != element:
        raise ValueError(f"expected a rank-two {element} tensor, got {tensor}")
    if not tensor.has_static_shape or any(size <= 0 for size in tensor.shape):
        raise ValueError("expected a static, nonempty tensor")
    if tensor.encoding is not None:
        raise ValueError("tensor encodings are unsupported")
    return tuple(tensor.shape)


def import_contraction(source):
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
        if len(block.arguments) != 2:
            raise ValueError("expected two matmul inputs")
        input_shapes = [tensor_shape(arg, "i8") for arg in block.arguments]
        lhs_shape, rhs_shape = input_shapes
        operations = list(block.operations)
        expected = [
            "stablehlo.convert",
            "stablehlo.convert",
            "stablehlo.dot_general",
            "func.return",
        ]
        if [operation.operation.name for operation in operations] != expected:
            raise ValueError("expected two converts, one dot_general, and one return")
        first, second, dot, ret = operations
        conversions = {op.operands[0]: op.result for op in (first, second)}
        for arg, shape in zip(block.arguments, input_shapes):
            if arg not in conversions or tensor_shape(conversions[arg], "i32") != shape:
                raise ValueError(
                    "expected a shape-preserving i8 to i32 conversion for each input"
                )
        if list(dot.operands) != [conversions[arg] for arg in block.arguments]:
            raise ValueError("dot_general must consume the converted inputs in argument order")
        if list(ret.operands) != [dot.result]:
            raise ValueError("function must return the dot_general result")
        allowed_attributes = {"dot_dimension_numbers", "precision_config"}
        if {attr.name for attr in dot.attributes} - allowed_attributes:
            raise ValueError("unsupported dot_general attribute")
        if "precision_config" in dot.attributes:
            precision = dot.attributes["precision_config"]
            if any(str(value) != "#stablehlo<precision DEFAULT>" for value in precision):
                raise ValueError("expected default dot_general precision")
        dims = stablehlo.DotDimensionNumbers(dot.dot_dimension_numbers)
        lhs_axes = dims.lhs_contracting_dimensions
        rhs_axes = dims.rhs_contracting_dimensions
        if (dims.lhs_batching_dimensions or dims.rhs_batching_dimensions
                or len(lhs_axes) != 1 or len(rhs_axes) != 1):
            raise ValueError("expected one contraction axis per input and no batch axes")
        lhs_axis, rhs_axis = lhs_axes[0], rhs_axes[0]
        result_shape = tensor_shape(dot.result, "i32")
        if result_shape != (lhs_shape[1 - lhs_axis], rhs_shape[1 - rhs_axis]):
            raise ValueError("matmul result shape does not match the free axes")
        return Contraction(function.name.value, lhs_shape, rhs_shape, lhs_axis, rhs_axis)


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
