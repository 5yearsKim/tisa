"""Export a TVM Relax matmul + ReLU graph with the matmul offloaded to Gemmini."""

import argparse
import logging
from pathlib import Path
import subprocess

import numpy as np
import tvm


GEMMINI_TARGET = {
    "kind": "llvm",
    "mtriple": "riscv64-unknown-linux-gnu",
    "mcpu": "generic-rv64",
    "mattr": ["+m", "+a", "+f", "+d", "+c"],
    "mabi": "lp64d",
}


def make_graph(m=4, k=4, n=2, dtype="int8", out_dtype="int32"):
    from tvm import relax

    builder = relax.BlockBuilder()
    a = relax.Var("A", relax.TensorType((m, k), dtype))
    b = relax.Var("B", relax.TensorType((k, n), dtype))
    with builder.function("main", [a, b]):
        with builder.dataflow():
            c = builder.emit(relax.op.matmul(a, b, out_dtype=out_dtype))
            output = builder.emit_output(relax.op.nn.relu(c))
        builder.emit_func_output(output)
    return builder.get()


def run_model(library):
    from tvm.runtime.vm import VirtualMachine

    vm = VirtualMachine(tvm.runtime.load_module(str(library.resolve())), tvm.cpu())
    a = np.arange(-8, 8, dtype=np.int8).reshape(4, 4)
    b = np.array([[1, -2], [3, -4], [5, -6], [7, -8]], dtype=np.int8)
    expected = np.maximum(a.astype(np.int32) @ b.astype(np.int32), 0)
    result = vm["main"](tvm.runtime.tensor(a), tvm.runtime.tensor(b)).numpy()
    np.testing.assert_array_equal(result, expected)
    print(result)


def run_chipyard(executable, output, compiler, simulator):
    harness = Path(__file__).with_name("matmul_relu_chipyard.cc")

    def link_elf(path, objects, options):
        subprocess.run(
            [compiler, "-specs=htif.specs", "-O2", "-march=rv64gc", "-mabi=lp64d",
             "-ffunction-sections", "-fdata-sections", "-Wl,--gc-sections",
             *options, *objects, harness, "-o", path],
            check=True,
        )

    executable.export_library(output, fcompile=link_elf)
    simulator = simulator.resolve()
    output = output.resolve()
    result = subprocess.run(
        [simulator, "+permissive", "+max-cycles=1000000", f"+loadmem={output}",
         "+permissive-off", output],
        cwd=simulator.parent,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    print(result.stdout, end="")
    if result.returncode or "TVM Gemmini matmul + ReLU passed" not in result.stdout:
        raise RuntimeError(f"Chipyard verification failed\n{result.stderr}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checker", type=Path, help="path to tisa-check")
    parser.add_argument("--package", type=Path, help="TISA target package TOML")
    parser.add_argument("--cc", help="RISC-V C++ cross compiler")
    parser.add_argument("--simulator", type=Path, help="link a bare-metal ELF and run it on Chipyard")
    parser.add_argument("--run", type=Path, metavar="LIBRARY", help="run an exported library on RV64 Gemmini")
    args = parser.parse_args()

    if args.run is not None:
        run_model(args.run)
        return

    from tvm import relax

    from tisa_byoc import partition_for_tisa, run_codegen
    from tisa_byoc.target import DEFAULT_TARGET

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    partitioned = partition_for_tisa(
        make_graph(), package=args.package or DEFAULT_TARGET, checker=args.checker
    )
    print(partitioned.script())
    lowered = run_codegen(partitioned)
    executable = relax.build(lowered, target=tvm.target.Target(GEMMINI_TARGET))
    output = args.output or Path("matmul_relu.elf" if args.simulator else "matmul_relu.so")
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.simulator:
        run_chipyard(executable, output, args.cc or "riscv64-unknown-elf-g++", args.simulator)
    else:
        from tvm.support import cc

        compiler = cc.cross_compiler(
            args.cc or "riscv64-unknown-linux-gnu-g++", options=["-O2", "-march=rv64gc", "-mabi=lp64d"]
        )
        executable.export_library(output, fcompile=compiler)
    print(f"Exported {output}")


if __name__ == "__main__":
    main()
