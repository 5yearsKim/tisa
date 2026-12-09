"""Build and run the TVM and TISA Gemmini sample on Chipyard."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

from .chipyard import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chipyard", action="store_true", help=argparse.SUPPRESS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--kernel-only", action="store_true", help="test the Gemmini C kernel alone")
    mode.add_argument("--conv2d", action="store_true", help="test the TVM convolution path (--shape H W K)")
    mode.add_argument("--report-only", action="store_true", help="print the TVM offload report as JSON")
    parser.add_argument("--shape", type=int, nargs=3, metavar="DIM", help="M K N for matmul, H W K for convolution")
    parser.add_argument("--cc", default="riscv64-unknown-elf-gcc", help="bare-metal RISC-V C compiler")
    parser.add_argument("--cxx", default="riscv64-unknown-elf-g++", help="bare-metal RISC-V C++ compiler")
    parser.add_argument("--gemmini-sdk", type=Path, help="gemmini-rocc-tests root")
    parser.add_argument("--params", type=Path, help="generated DIM=2 parameter header")
    parser.add_argument("--simulator", type=Path, help="DIM=2 Verilator simulator")
    parser.add_argument("--output", type=Path, help="path for the verified ELF")
    parser.add_argument("--timeout", type=float, default=120, help="simulator timeout in seconds")
    args = parser.parse_args()
    args.shape = tuple(args.shape or ((3, 3, 2) if args.conv2d else (2, 2, 2)))
    if any(size <= 0 for size in args.shape):
        parser.error("Shape dimensions must be positive")
    if args.conv2d and args.shape[2] > min(args.shape[:2]):
        parser.error("The convolution filter must fit the input")
    if args.report_only:
        from .backend import partition_with_report
        from .model import make_graph

        _, report = partition_with_report(make_graph(*args.shape))
        print(json.dumps(report, indent=2))
        return
    if args.simulator is None:
        parser.error("--simulator is required for execution")
    args.simulator = args.simulator.resolve()
    if args.output is None:
        filename = "conv2d.elf" if args.conv2d else "matmul_relu.elf"
        args.output = Path("build") / ("gemmini_kernel.elf" if args.kernel_only else filename)
    for compiler in (args.cc, args.cxx):
        if shutil.which(compiler) is None:
            parser.error(f"Compiler is missing or not executable: {compiler}")
    if args.kernel_only and args.shape != (2, 2, 2):
        parser.error("--kernel-only uses the fixed 2 x 2 smoke test")
    if args.gemmini_sdk is None or not (args.gemmini_sdk / "include/gemmini.h").is_file():
        parser.error("Execution requires --gemmini-sdk with include/gemmini.h")
    if args.params is None or not args.params.is_file():
        parser.error("Execution requires a DIM=2 parameter header via --params")
    args.gemmini_sdk = args.gemmini_sdk.resolve()
    args.params = args.params.resolve()
    if not args.simulator.is_file() or not os.access(args.simulator, os.X_OK):
        parser.error(f"Simulator is missing or not executable: {args.simulator}")
    if args.timeout <= 0:
        parser.error("Simulator timeout must be positive")
    try:
        run(args)
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
