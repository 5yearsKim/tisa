"""Compile a Torch or TVM model with external accelerator calls."""

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import torch
import tvm
from tvm import relax

from tisa_adapter import TensorGraph, load_module

from .generate_contract import DEFAULT_WORK_DIR, PATTERNS
from .reference_schedule import create_reference_implementation


def torch_conv_bias_relu(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    return torch.relu(torch.nn.functional.conv2d(x, weight) + bias)


def torch_model(
    a: torch.Tensor,
    b: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    return torch.matmul(a, b) + torch_conv_bias_relu(x, weight, bias).reshape(2, 2)


def tvm_model() -> tvm.IRModule:
    builder = relax.BlockBuilder()
    variables = [
        relax.Var(name, relax.TensorType(spec.shape, spec.dtype))
        for pattern in PATTERNS
        for name, spec in pattern.inputs.items()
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


def check_external_calls(externals: dict[str, dict]) -> None:
    offloaded = {record["name"] for record in externals.values()}
    missing = {pattern.name for pattern in PATTERNS} - offloaded
    if missing:
        raise RuntimeError(f"expected external calls for {', '.join(sorted(missing))}")


def compile_torch(backend: Callable, path: Path) -> None:
    inputs = tuple(
        torch.empty(spec.shape, dtype=getattr(torch, spec.dtype))
        for pattern in PATTERNS
        for spec in pattern.inputs.values()
    )
    graph = torch._dynamo.export(torch_model, assume_static_by_default=True)(
        *inputs
    ).graph_module
    backend(graph, list(inputs))
    check_external_calls(backend.bundle.externals)
    program = torch.export.export(graph, inputs)
    torch._inductor.aoti_compile_and_package(program, package_path=str(path))
    path.with_suffix(".fx.py").write_text(program.graph_module.code, encoding="utf-8")


def compile_tvm(partition: Callable[[tvm.IRModule], tvm.IRModule], path: Path) -> None:
    partitioned = partition(tvm_model())
    check_external_calls(partition.bundle.externals)
    executable = relax.build(partitioned, target="llvm")
    executable.export_library(str(path))
    path.with_suffix(".relax.py").write_text(partitioned.script(), encoding="utf-8")


def write_manifest(path: Path, compiler: str, externals: dict[str, dict]) -> None:
    calls = []
    for symbol, record in externals.items():
        tensors = [
            {key: node[key] for key in ("name", "shape", "dtype")}
            for node in record["nodes"]
        ]
        calls.append(
            {
                "symbol": symbol,
                "pattern": record["name"],
                "contract": record["contract"],
                "inputs": [
                    spec
                    for node, spec in zip(record["nodes"], tensors, strict=True)
                    if node["op"] == "input"
                ],
                "output": tensors[-1],
            }
        )
    manifest = {"model": path.name, "compiler": compiler, "externals": calls}
    path.with_name("externals.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", choices=("torch", "tvm"), required=True)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    args = parser.parse_args()

    adapter_path = args.work_dir / f"{args.compiler}_adapter.py"
    if not (args.work_dir / "contracts.py").is_file():
        parser.error(
            f"{args.work_dir / 'contracts.py'} is missing. Run generate_contract first."
        )
    if not adapter_path.is_file():
        parser.error(
            f"{adapter_path} is missing. Run generate_adapter --compiler {args.compiler} first."
        )
    output = args.work_dir / "compiled" / args.compiler
    output.mkdir(parents=True, exist_ok=True)
    implementation = create_reference_implementation(
        (TensorGraph(pattern) for pattern in PATTERNS),
        work_dir=output / "schedules",
    )
    transform = load_module(adapter_path).install(implementation)
    if args.compiler == "torch":
        path = output / "model.pt2"
        compile_torch(transform, path)
    else:
        path = output / "model.so"
        compile_tvm(transform, path)
    write_manifest(path, args.compiler, transform.bundle.externals)
    print(f"Compiled {path}")
    print(f"External calls and tensor signatures in {output / 'externals.json'}")


if __name__ == "__main__":
    main()
