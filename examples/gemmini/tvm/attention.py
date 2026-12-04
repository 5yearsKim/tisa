"""Run the four-token quantized attention example through the TVM Relax VM."""

import argparse
import json
import logging
from pathlib import Path
import tempfile

import numpy as np
import tvm

from ..layers.reference import fixtures
from .matmul_relu import GEMMINI_TARGET


def make_graph(*, approximate_softmax=False):
    """Build causal attention with Q7 weights and signed int32 output."""
    from tvm import relax

    builder = relax.BlockBuilder()
    q = relax.Var("Q", relax.TensorType((4, 4), "int8"))
    k = relax.Var("K", relax.TensorType((4, 4), "int8"))
    v = relax.Var("V", relax.TensorType((4, 2), "int8"))
    op = relax.op

    with builder.function("main", [q, k, v]):
        with builder.dataflow():
            keys = builder.emit(op.permute_dims(k, axes=[1, 0]))
            scores = builder.emit(op.matmul(q, keys, out_dtype="int32"))
            if approximate_softmax:
                weights = _softmax_prefixes(builder, scores)
            else:
                causal = relax.const(np.tri(4, dtype=np.bool_))
                masked_scores = builder.emit(op.where(causal, scores, relax.const(-2**31, "int32")))
                peak = builder.emit(op.max(masked_scores, axis=1, keepdims=True))
                centered = builder.emit(op.subtract(scores, peak))
                logits = builder.emit(
                    op.multiply(op.astype(centered, "float64"), relax.const(0.5, "float64"))
                )
                masked_logits = builder.emit(op.where(causal, logits, relax.const(-np.inf, "float64")))
                exponentials = builder.emit(op.exp(masked_logits))
                total = builder.emit(op.sum(exponentials, axis=1, keepdims=True))

                # Match the scalar reference order: multiply by 127, divide, and round half up.
                scaled = builder.emit(op.multiply(exponentials, relax.const(127.0, "float64")))
                rounded = builder.emit(op.add(op.divide(scaled, total), relax.const(0.5, "float64")))
                weights = builder.emit(op.astype(rounded, "int8"))
            output = builder.emit_output(op.matmul(weights, v, out_dtype="int32"))
        builder.emit_func_output(output)
    return builder.get()


def _softmax_prefixes(builder, scores):
    from tvm import relax

    op = relax.op
    rows = []
    for row in range(4):
        length = row + 1
        prefix = builder.emit(op.strided_slice(scores, (0, 1), (row, 0), (row + 1, length), (1, 1)))
        logits = builder.emit(op.multiply(op.astype(prefix, "float64"), relax.const(0.5, "float64")))
        probabilities = builder.emit(op.nn.softmax(logits, axis=-1))
        scaled = builder.emit(op.multiply(probabilities, relax.const(127.0, "float64")))
        weights = builder.emit(op.astype(op.add(scaled, relax.const(0.5, "float64")), "int8"))
        if length < 4:
            padding = relax.const(np.zeros((1, 4 - length), dtype=np.int8))
            weights = builder.emit(op.concat((weights, padding), axis=1))
        rows.append(weights)
    return builder.emit(op.concat(rows, axis=0))


def check_attention(executable, *, approximate_softmax=False):
    from tvm.runtime.vm import VirtualMachine

    vm = VirtualMachine(executable, tvm.cpu())
    goals = Path(__file__).resolve().parents[1] / "layers" / "goals.json"
    goal = json.loads(goals.read_text())["attention"]
    cases = list(fixtures(goal))
    for case, (inputs, expected) in enumerate(cases, start=1):
        arrays = [np.array(tensor.data, dtype=np.int8).reshape(tensor.shape) for tensor in inputs]
        result = vm["main"](*(tvm.runtime.tensor(array) for array in arrays)).numpy()
        reference = np.array(expected.data, dtype=np.int32).reshape(expected.shape)
        if approximate_softmax:
            # Each visible weight may differ from its ideal scaled value by one.
            q, k, v = (array.astype(np.int32) for array in arrays)
            scores = q @ k.T
            for row, (output, prefix) in enumerate(zip(result, scores)):
                logits = prefix[:row + 1] * 0.5
                exp = np.exp(logits - logits.max())
                ideal = (127 * exp / exp.sum()) @ v[:row + 1]
                bound = np.abs(v[:row + 1]).sum(axis=0)
                if not np.all(np.abs(output - ideal) <= bound + 1e-10):
                    raise AssertionError(
                        f"Attention fixture {case}, row {row}: {output} is outside {ideal} ± {bound}"
                    )
        else:
            np.testing.assert_array_equal(result, reference, err_msg=f"Attention fixture {case}")
    if approximate_softmax:
        print(f"TVM attention passed the Q7 tolerance on all {len(cases)} fixtures.")
    else:
        print(f"TVM attention matched all {len(cases)} reference fixtures.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, help="export a Gemmini-enabled RV64 Linux library")
    mode.add_argument("--run", type=Path, help="run an exported library on RV64 Gemmini")
    parser.add_argument("--cc", default="riscv64-unknown-linux-gnu-g++")
    parser.add_argument("--checker", type=Path, help="path to tisa-check")
    parser.add_argument("--package", type=Path, help="TISA target package TOML")
    parser.add_argument("--approximate-softmax", action="store_true",
                        help="allow one count of error per Q7 softmax weight")
    args = parser.parse_args()

    if args.run is not None:
        check_attention(tvm.runtime.load_module(str(args.run.resolve())),
                        approximate_softmax=args.approximate_softmax)
        return

    from tvm import relax

    graph = make_graph(approximate_softmax=args.approximate_softmax)
    if args.output is None and not args.approximate_softmax:
        check_attention(relax.build(graph, target="llvm"))
        return

    from tvm.support import cc

    from tisa_byoc import partition_for_tisa, run_codegen
    from tisa_byoc.target import DEFAULT_TARGET, REPO

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    default_package = DEFAULT_TARGET if args.output else REPO / "examples/sample/tvm/attention.toml"
    lowered = run_codegen(partition_for_tisa(
        graph, package=args.package or default_package, checker=args.checker,
        allow_approximate_softmax=args.approximate_softmax,
    ))
    if args.output is None:
        with tempfile.TemporaryDirectory() as temp:
            library = str(Path(temp) / "attention.so")
            relax.build(lowered, target="llvm").export_library(library)
            check_attention(tvm.runtime.load_module(library), approximate_softmax=True)
        return
    executable = relax.build(lowered, target=tvm.target.Target(GEMMINI_TARGET))
    compiler = cc.cross_compiler(args.cc, options=["-O2", "-march=rv64gc", "-mabi=lp64d"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    executable.export_library(args.output, fcompile=compiler)
    print(f"Exported {args.output}")


if __name__ == "__main__":
    main()
