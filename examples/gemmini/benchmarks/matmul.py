#!/usr/bin/env python3
"""Verify, export, and time each eligible schedule on the Chipyard RTL."""

import argparse
import csv
from pathlib import Path
import re
import statistics
import sys
import tempfile

from .chipyard import MATMUL, MATMUL_ADD, add_chipyard_arguments, resolve_chipyard_paths
from .chipyard import run, run_simulator


def measure(cc, simulator, kernel, benchmark, m, k, n, defines):
    elf = kernel.with_suffix(".elf")
    run(cc, "-specs=htif.specs", "-O2", "-march=rv64gc", "-mabi=lp64d",
        f"-DGEMMINI_M={m}", f"-DGEMMINI_K={k}", f"-DGEMMINI_N={n}",
        *defines, kernel, benchmark, "-o", elf)
    output = run_simulator(simulator, elf, max_cycles=1000000)
    match = re.search(r"^kernel cycles:((?: \d+){8})$", output, re.M)
    if match is None:
        raise RuntimeError(output)
    cold, *warm = map(int, match[1].split())
    return cold, statistics.median(warm), min(warm), max(warm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_chipyard_arguments(parser)
    parser.add_argument("--matmul-add", action="store_true",
                        help="benchmark fused i32 addend and a separate CPU add")
    args = parser.parse_args()
    resolve_chipyard_paths(args)
    checker, simulator, cc = args.checker, args.simulator, args.cc
    benchmark = Path(__file__).with_suffix(".c")
    if args.matmul_add:
        goal, n, max_m = "matmul_add", 4, 2
        directory = MATMUL_ADD
        schedules = ["matmul_add_seeded", "matmul_add_looper", "matmul_add_post"]
        defines = ["-DGEMMINI_ADD"]
    else:
        goal, n, max_m = "matmul", 2, 4
        directory = MATMUL
        schedules = ["matmul_schedule", "matmul_grouped", "matmul_split_k", "matmul_slab"]
        defines = []
    modules = [directory / (schedule + ".tisa") for schedule in schedules]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["M", "K", "N", "schedule", "selected", "predicted",
                     "rocc_commands", "cold", "warm_median", "warm_min", "warm_max"])
    with tempfile.TemporaryDirectory(prefix="tisa-gemmini-") as directory:
        work = Path(directory)
        for m in range(1, max_m + 1):
            for k in range(1, 5):
                shape = f"M={m},K={k},N={n}"
                options = ["--shape", shape]
                index = ["--index", work / "schedules.json", "--select", goal,
                         "--emit-gemmini-asm"]
                selection = run(checker, *index, *options, *modules)
                selected = re.search(r"^Selected (.+)#\w+ \(", selection, re.M)
                if selected is None:
                    raise RuntimeError(selection)
                selected_module = Path(selected[1])
                for module in modules:
                    if f"{module}#" not in selection:
                        raise RuntimeError(f"Missing candidate {module} at {shape}")
                    candidate = rf"^{re.escape(str(module))}#\w+"
                    estimate = re.search(candidate + r" = (\d+) cycles$", selection, re.M)
                    if estimate is None:
                        if re.search(candidate + r" skipped: .*requires failed",
                                     selection, re.M):
                            continue
                        raise RuntimeError(selection)
                    asm = run(checker, module, *options, "--emit-gemmini-asm")
                    kernel = work / "kernel.S"
                    kernel.write_text(asm)
                    cycles = measure(cc, simulator, kernel, benchmark, m, k, n, defines)
                    writer.writerow([m, k, n, module.stem, int(module == selected_module),
                                     int(estimate[1]), asm.count("  .word "), *cycles])
                    sys.stdout.flush()
                if args.matmul_add:
                    asm = run(checker, MATMUL_ADD / "matmul_add_product.tisa", *options,
                              "--emit-gemmini-asm")
                    kernel.write_text(asm)
                    cycles = measure(cc, simulator, kernel, benchmark, m, k, n,
                                     [*defines, "-DGEMMINI_HOST_ADD"])
                    writer.writerow([m, k, n, "gemmini_plus_cpu_add", "", "",
                                     asm.count("  .word "), *cycles])
                    sys.stdout.flush()


if __name__ == "__main__":
    main()
