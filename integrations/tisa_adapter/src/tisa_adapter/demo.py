"""Generate two patterns and execute Torch and native Relax models on Gemmini."""

import argparse
from pathlib import Path

import numpy as np
import torch
import tvm
from tvm import relax

from . import TensorSpec, generate, load_module, pattern
from .gemmini import Gemmini


@pattern
def mm(a, b):
    return torch.matmul(a, b)


@pattern
def conv_bias_relu(x, weight, bias):
    y = torch.nn.functional.conv2d(x, weight, bias=None, stride=1, padding=0)
    return torch.relu(torch.add(y, bias))


def signatures():
    return [
        dict(a=TensorSpec((2, 2)), b=TensorSpec((2, 2))),
        dict(
            x=TensorSpec((1, 1, 3, 3)),
            weight=TensorSpec((1, 1, 2, 2)),
            bias=TensorSpec((1, 1, 1, 1)),
        ),
    ]


def model(a, b, x, weight, bias):
    return torch.add(mm(a, b), conv_bias_relu(x, weight, bias).reshape(2, 2))


def tvm_model():
    builder = relax.BlockBuilder()
    variables = [
        relax.Var(name, relax.TensorType(shape, "int8"))
        for name, shape in [
            ("a", (2, 2)),
            ("b", (2, 2)),
            ("x", (1, 1, 3, 3)),
            ("weight", (1, 1, 2, 2)),
            ("bias", (1, 1, 1, 1)),
        ]
    ]
    a, b, x, weight, bias = variables
    with builder.function("main", variables):
        with builder.dataflow():
            m = builder.emit(relax.op.matmul(a, b, out_dtype="int8"))
            c = builder.emit(relax.op.nn.conv2d(x, weight, out_dtype="int8"))
            v = builder.emit(relax.op.add(c, bias))
            r = builder.emit(relax.op.nn.relu(v))
            reshaped = builder.emit(relax.op.reshape(r, (2, 2)))
            out = builder.emit_output(relax.op.add(m, reshaped))
        builder.emit_func_output(out)
    return builder.get()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", type=Path, required=True)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--params", type=Path, required=True)
    parser.add_argument("--simulator", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("build/tisa_adapter"))
    args = parser.parse_args()
    vendor = Gemmini(
        compiler=args.compiler,
        sdk=args.sdk,
        params=args.params,
        simulator=args.simulator,
        work_dir=args.output / "vendor",
    )
    generated = generate(
        [mm, conv_bias_relu], signatures(), ["torch", "tvm"], args.output / "generated"
    )
    torch_backend = load_module(generated / "torch_adapter.py").install(vendor)
    compiled = torch.compile(model, backend=torch_backend, fullgraph=True)
    tvm_partition = load_module(generated / "tvm_adapter.py").install(vendor)
    partitioned = tvm_partition(tvm_model())
    vm = relax.VirtualMachine(relax.build(partitioned, target="llvm"), tvm.cpu())
    for seed in (4, 9):
        rng = np.random.default_rng(seed)
        shapes = [(2, 2), (2, 2), (1, 1, 3, 3), (1, 1, 2, 2), (1, 1, 1, 1)]
        arrays = [rng.integers(-128, 128, shape, dtype=np.int8) for shape in shapes]
        tensors = [torch.from_numpy(a) for a in arrays]
        expected = model(*tensors).numpy()
        np.testing.assert_array_equal(compiled(*tensors).numpy(), expected)
        result = vm["main"](*(tvm.runtime.tensor(a) for a in arrays)).numpy()
        np.testing.assert_array_equal(result, expected)
        print(f"seed={seed}: Torch and TVM outputs match the original model")
    print("Torch decisions:", torch_backend.bundle.report)
    print("TVM decisions:", tvm_partition.bundle.report)
    if vendor.completed != 8:
        raise RuntimeError(
            f"expected eight delegated region executions, got {vendor.completed}"
        )
    print(f"Gemmini completed {vendor.completed} delegated region executions")


if __name__ == "__main__":
    main()
