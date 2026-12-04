"""Build and run the direct Gemmini sample on a Chipyard HTIF simulator."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess

from .chipyard import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chipyard", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--kernel-only", action="store_true", help="test the Gemmini C kernel alone")
    parser.add_argument("--cc", default="riscv64-unknown-elf-gcc", help="bare-metal RISC-V C compiler")
    parser.add_argument("--cxx", default="riscv64-unknown-elf-g++", help="bare-metal RISC-V C++ compiler")
    parser.add_argument("--gemmini-sdk", required=True, type=Path, help="gemmini-rocc-tests root")
    parser.add_argument("--params", required=True, type=Path, help="generated DIM=2 parameter header")
    parser.add_argument("--simulator", required=True, type=Path, help="DIM=2 Verilator simulator")
    parser.add_argument("--output", type=Path, help="path for the verified ELF")
    parser.add_argument("--timeout", type=float, default=120, help="simulator timeout in seconds")
    args = parser.parse_args()
    args.gemmini_sdk = args.gemmini_sdk.resolve()
    args.params = args.params.resolve()
    args.simulator = args.simulator.resolve()
    if args.output is None:
        args.output = Path("build") / ("gemmini_kernel.elf" if args.kernel_only else "matmul_relu.elf")
    for compiler in (args.cc, args.cxx):
        if shutil.which(compiler) is None:
            parser.error(f"Compiler is missing or not executable: {compiler}")
    if not (args.gemmini_sdk / "include/gemmini.h").is_file():
        parser.error(f"Missing Gemmini SDK include/gemmini.h in {args.gemmini_sdk}")
    if not args.params.is_file():
        parser.error(f"Missing Gemmini parameter header: {args.params}")
    if not args.simulator.is_file() or not os.access(args.simulator, os.X_OK):
        parser.error(f"Simulator is missing or not executable: {args.simulator}")
    if args.timeout <= 0:
        parser.error("Simulator timeout must be positive")
    try:
        run(args)
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{error}\n")
