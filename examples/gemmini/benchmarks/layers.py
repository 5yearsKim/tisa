#!/usr/bin/env python3
"""Find the fastest verified example layer schedule on Chipyard Verilator."""

import argparse
import json
from pathlib import Path
import re
import shutil
import statistics
import tempfile

from ..layers.reference import fixtures
from .chipyard import GEMMINI, MATMUL, add_chipyard_arguments, resolve_chipyard_paths
from .chipyard import run, run_simulator

MODULES = [MATMUL / f"matmul_{name}.tisa"
           for name in ("schedule", "grouped", "split_k", "slab")]
SIGNATURES = {
    "attention": (
        {"Q": ["i8", 4, 4], "K": ["i8", 4, 4], "V": ["i8", 4, 2]},
        ("i32", (4, 2)), "tisa_attention",
    ),
    "resnet": (
        {"X": ["i8", 4, 4, 2], "W1": ["i8", 3, 3, 2, 2], "W2": ["i8", 3, 3, 2, 2]},
        ("i8", (4, 4, 2)), "tisa_resnet_block",
    ),
}
C_TYPE = {"i8": "int8_t", "i32": "int32_t"}


def export_matmul(checker, work, rows, depth):
    symbol = f"gemmini_m{rows}_k{depth}"
    assembly = work / f"{symbol}.S"
    result = run(checker, "--index", work / "matmul-index.json", "--select", "matmul",
                 "--shape", f"M={rows},K={depth},N=2", "--emit-gemmini-asm", *MODULES)
    selected = re.search(r"^Selected .+#(\w+) \((\d+) cycles\)$", result, re.M)
    if selected is None:
        raise RuntimeError(result)
    # Keep proof diagnostics separate from the assembly in the output file.
    text = result[result.index(".text\n"):]
    assembly.write_text(re.sub(r"\btisa_matmul\b", symbol, text))
    return {
        "name": selected[1], "cycles": int(selected[2]),
        "symbol": symbol, "file": assembly,
    }


def write_fixtures(directory, layer, goal):
    input_types, output_type, _ = SIGNATURES[layer]
    if list(goal["inputs"].items()) != list(input_types.items()):
        raise ValueError(f"{layer} kernel template expects inputs {input_types}")
    cases = list(fixtures(goal))
    for _, output in cases:
        if (output.dtype, output.shape) != output_type:
            raise ValueError(f"{layer} kernel template expects output {output_type}")

    def array(name, dtype, tensors):
        length = len(tensors[0].data)
        rows = ",\n".join("  {" + ", ".join(map(str, tensor.data)) + "}"
                           for tensor in tensors)
        return (f"_Alignas(64) static const {C_TYPE[dtype]} "
                f"{name}[FIXTURE_COUNT][{length}] = {{\n{rows}\n}};\n")

    output_arrays = [output for _, output in cases]
    text = (f"#define FIXTURE_COUNT {len(cases)}\n"
            f"#define OUTPUT_ELEMENTS {len(output_arrays[0].data)}\n")
    for index in range(len(input_types)):
        text += array(f"input{index}", "i8", [inputs[index] for inputs, _ in cases])
    text += array("expected", output_type[0], output_arrays)
    (directory / "layer_fixtures.h").write_text(text)


def write_gather_offsets(directory, shape):
    height, width, channels = shape
    rows = []
    for y in range(height):
        for x in range(width):
            offsets = []
            for iy in range(y - 1, y + 2):
                for ix in range(x - 1, x + 2):
                    for channel in range(channels):
                        offset = (iy * width + ix) * channels + channel
                        offsets.append(offset if 0 <= iy < height and 0 <= ix < width else -1)
            rows.append("  {" + ", ".join(map(str, offsets)) + "}")
    text = (f"static const int8_t input_offsets[{height * width}][{9 * channels}] = {{\n"
            + ",\n".join(rows) + "\n};\n")
    (directory / "layer_gather.h").write_text(text)
    return height * width * 9 * channels


def plan(layer, goal, schedule):
    rows = schedule["rows"]
    if rows not in (1, 2, 4):
        raise ValueError("tile rows must be 1, 2 or 4 on this profile")
    attention = layer == "attention"
    _, _, entry = SIGNATURES[layer]
    macros = {
        "LAYER_ATTENTION": int(attention), "TILE_ROWS": rows, "LAYER_ENTRY": entry,
    }
    if attention:
        macros["SOFTMAX_SCALE"] = next(node["scale"] for node in goal["nodes"]
                                       if node["op"] == "causal_softmax_q7")
        skip_masked = schedule.get("skip_masked", False)
        trim_masked = schedule.get("trim_masked", False)
        if trim_masked and (rows != 4 or skip_masked):
            raise ValueError("causal trimming requires all rows in one batch")
        macros.update(SKIP_MASKED=int(skip_masked), TRIM_MASKED=int(trim_masked))
        if trim_masked:
            calls = {(4, 4): 2, (2, 4): 1}
        else:
            calls = {(rows, 4): sum(1 + ((first + rows + 1) // 2 if skip_masked else 2)
                                    for first in range(0, 4, rows))}
        # Packed keys, score tile, staged scores, probabilities and softmax scratch.
        workspace = 16 + 28 * rows + 32
    else:
        depth = schedule["depth"]
        if depth not in (2, 3, 4) or schedule["im2col"] not in (
            "materialized", "tile", "gather"
        ):
            raise ValueError("invalid ResNet im2col schedule")
        materialized = schedule["im2col"] == "materialized"
        first, second = [node["divisor"] for node in goal["nodes"]
                         if node["op"] == "relu_requant"]
        macros.update(TILE_DEPTH=depth, MATERIALIZE=int(materialized),
                      GATHER_IM2COL=int(schedule["im2col"] == "gather"),
                      FIRST_DIVISOR=first, SECOND_DIVISOR=second)
        blocks = 2 * (16 // rows)  # Two convolutions over all 16 pixels.
        calls = {(rows, depth): blocks * (18 // depth)}
        if 18 % depth:
            calls[rows, 18 % depth] = blocks
        # Hidden activation, im2col panel, i32 partial product and reduction sum.
        workspace = 32 + (16 * 18 if materialized else rows * depth) + 16 * rows
    dma_bytes = sum(count * (rows * depth + 2 * depth + 8 * rows)
                    for (rows, depth), count in calls.items())
    return macros, calls, workspace, dma_bytes


def measure_plan(layer, goal, schedule, args, work, kernels):
    macros, calls, workspace, dma_bytes = plan(layer, goal, schedule)
    if args.workspace_limit is not None and workspace > args.workspace_limit:
        return None
    directory = work / (layer + "-" + schedule["name"])
    directory.mkdir()
    write_fixtures(directory, layer, goal)
    metadata = 0
    if macros.get("GATHER_IM2COL"):
        metadata = write_gather_offsets(directory, goal["inputs"]["X"][1:])

    for key in calls:
        if key not in kernels:
            kernels[key] = export_matmul(args.checker, work, *key)
    used = [kernels[key] for key in calls]
    macros["GEMMINI_MAIN"] = used[0]["symbol"]
    if len(used) > 1:
        macros["GEMMINI_TRIM" if layer == "attention" else "GEMMINI_TAIL"] = used[1]["symbol"]
    header = "\n".join(f"#define {name} {value}" for name, value in macros.items())
    header += f"\ntypedef {C_TYPE[SIGNATURES[layer][1][0]]} LayerOutput;\n"
    (directory / "layer_plan.h").write_text(header)
    elf = directory / "layer.elf"
    run(args.cc, "-specs=htif.specs", "-O2", "-ffp-contract=off", "-march=rv64gc",
        "-mabi=lp64d", "-I", directory, GEMMINI / "layers" / "kernels.c",
        Path(__file__).with_suffix(".c"), *(kernel["file"] for kernel in used),
        "-lm", "-o", elf)
    output = run_simulator(args.simulator, elf, max_cycles=2000000)
    match = re.search(r"^layer cycles:((?: \d+){5})$", output, re.M)
    if match is None or "Verilog $finish" not in output:
        raise RuntimeError(output)
    cold, *warm = map(int, match[1].split())
    result = {
        "schedule": schedule["name"], "cold_cycles": cold,
        "warm_cycles": statistics.median(warm), "warm_range": [min(warm), max(warm)],
        "kernel_cycles_estimate": sum(count * kernels[key]["cycles"]
                                      for key, count in calls.items()),
        "gemmini_calls": sum(calls.values()), "gemmini_payload_bytes": dma_bytes,
        "workspace_bytes": workspace, "read_only_metadata_bytes": metadata,
        "kernels": {f"M={m},K={k},N=2": kernels[m, k]["name"] for m, k in calls},
    }
    return result, directory, used


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layer", choices=["attention", "resnet", "both"], default="both")
    add_chipyard_arguments(parser)
    parser.add_argument("--workspace-limit", type=int,
                        help="only consider schedules with at most this many scratch bytes")
    parser.add_argument("--output", type=Path,
                        help="save the winning ELF, assembly, plan and measurements per layer")
    args = parser.parse_args()
    resolve_chipyard_paths(args)
    goals = json.loads((GEMMINI / "layers" / "goals.json").read_text())
    layers = goals if args.layer == "both" else [args.layer]
    with tempfile.TemporaryDirectory(prefix="tisa-gemmini-layer-") as temporary:
        work = Path(temporary)
        kernels = {}
        for layer in layers:
            goal = goals[layer]
            if goal["minimize"] != "cycles":
                raise ValueError("layer benchmark requires a cycle objective")
            measured = []
            for schedule in goal["schedules"]:
                result = measure_plan(layer, goal, schedule, args, work, kernels)
                if result is not None:
                    print(json.dumps({"layer": layer, **result[0]}), flush=True)
                    measured.append(result)
            if not measured:
                parser.error(f"no feasible schedules for {layer} under the workspace limit")
            winner, directory, used = min(measured, key=lambda item: (
                item[0]["warm_cycles"], item[0]["workspace_bytes"], item[0]["schedule"]))
            print(json.dumps({"layer": layer, "selected": winner["schedule"]}), flush=True)
            if args.output is not None:
                destination = args.output / layer
                destination.mkdir(parents=True, exist_ok=True)
                for path in [*directory.iterdir(), *(kernel["file"] for kernel in used)]:
                    shutil.copy2(path, destination / path.name)
                report = {"selected": winner["schedule"],
                          "assembly": [kernel["file"].name for kernel in used],
                          "candidates": [item[0] for item in measured]}
                (destination / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
