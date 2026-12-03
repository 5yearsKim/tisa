"""Run the four-token quantized attention example through the TVM Relax VM."""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import tvm

from ..layers.reference import fixtures
from .matmul_relu import GEMMINI_TARGET


def make_graph():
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


def check_attention(executable):
    from tvm.runtime.vm import VirtualMachine

    vm = VirtualMachine(executable, tvm.cpu())
    goals = Path(__file__).resolve().parents[1] / "layers" / "goals.json"
    goal = json.loads(goals.read_text())["attention"]
    cases = list(fixtures(goal))
    for case, (inputs, expected) in enumerate(cases, start=1):
        arrays = [np.array(tensor.data, dtype=np.int8).reshape(tensor.shape) for tensor in inputs]
        result = vm["main"](*(tvm.runtime.tensor(array) for array in arrays)).numpy()
        reference = np.array(expected.data, dtype=np.int32).reshape(expected.shape)
        np.testing.assert_array_equal(result, reference, err_msg=f"Attention fixture {case}")
    print(f"TVM attention matched all {len(cases)} reference fixtures.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, help="export a Gemmini-enabled RV64 Linux library")
    mode.add_argument("--run", type=Path, help="run an exported library on RV64 Gemmini")
    parser.add_argument("--cc", default="riscv64-unknown-linux-gnu-g++")
    parser.add_argument("--checker", type=Path, help="path to tisa-check")
    parser.add_argument("--package", type=Path, help="TISA target package TOML")
    args = parser.parse_args()

    if args.run is not None:
        check_attention(tvm.runtime.load_module(str(args.run.resolve())))
        return

    from tvm import relax

    graph = make_graph()
    if args.output is None:
        check_attention(relax.build(graph, target="llvm"))
        return

    from tvm.support import cc

    from tisa_byoc import partition_for_tisa, run_codegen
    from tisa_byoc.target import DEFAULT_TARGET

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    lowered = run_codegen(partition_for_tisa(
        graph, package=args.package or DEFAULT_TARGET, checker=args.checker
    ))
    executable = relax.build(lowered, target=tvm.target.Target(GEMMINI_TARGET))
    compiler = cc.cross_compiler(args.cc, options=["-O2", "-march=rv64gc", "-mabi=lp64d"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    executable.export_library(args.output, fcompile=compiler)
    print(f"Exported {args.output}")


if __name__ == "__main__":
    main()
