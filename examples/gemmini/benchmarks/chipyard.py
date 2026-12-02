"""Paths and subprocess helpers shared by the Gemmini benchmarks."""

import os
from pathlib import Path
import subprocess

GEMMINI = Path(__file__).resolve().parents[1]
MATMUL = GEMMINI / "schedules" / "matmul"
MATMUL_ADD = GEMMINI / "schedules" / "matmul_add"


def add_chipyard_arguments(parser):
    parser.add_argument("--checker", type=Path, default=Path("bazel-bin/tisa-check"))
    parser.add_argument("--simulator", type=Path, default=Path(
        "../chipyard/sims/verilator/simulator-chipyard.harness-HwisaGemminiDim2Config"
    ))
    parser.add_argument("--cc", default=os.getenv("RISCV_CC", "riscv64-unknown-elf-gcc"))


def resolve_chipyard_paths(args):
    args.checker = args.checker.resolve()
    args.simulator = args.simulator.resolve()
    if "/" in args.cc:
        args.cc = Path(args.cc).resolve()


def run(*command, cwd=None):
    result = subprocess.run(
        command, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, timeout=120, check=False,
    )
    if result.returncode:
        raise RuntimeError(f"{' '.join(map(str, command))}\n{result.stdout}")
    return result.stdout


def run_simulator(simulator, elf, max_cycles):
    return run(simulator, "+permissive", f"+max-cycles={max_cycles}",
               f"+loadmem={elf}", "+permissive-off", elf, cwd=simulator.parent)
