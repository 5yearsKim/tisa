"""Extract Gemmini command timing from a Verilator VCD and probe stdout."""

import argparse
import json
from collections import defaultdict, deque
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

ACC = 1 << 31
FULL_WIDTH = 1 << 29
CONFIG_LOAD = 1
LOAD, STORE, COMPUTE, REUSE, PRELOAD = range(2, 7)
LOAD2, LOAD3 = 1, 14
TRACKED_OPCODES = (LOAD, LOAD2, LOAD3, STORE, COMPUTE, REUSE, PRELOAD)
CONTROLLERS = {
    "load": "load_controller",
    "store": "store_controller",
    "execute": "ex_controller",
}
COMMAND_FIELDS = ("inst_funct", "rs1", "rs2")
REQUIRED = {
    ("gemmini",): ("clock", "reset"),
    ("reservation_station",): (
        "io_alloc_valid",
        "io_alloc_ready",
        "io_completed_valid",
        "io_completed_bits",
        *(f"io_alloc_bits_cmd_{field}" for field in COMMAND_FIELDS),
    ),
    **{
        (controller,): (
            "io_cmd_valid",
            "io_cmd_ready",
            "io_cmd_bits_rob_id_bits",
            *(f"io_cmd_bits_cmd_{field}" for field in COMMAND_FIELDS),
        )
        for controller in CONTROLLERS.values()
    },
    **{
        (controller, "cmd_tracker"): (
            "io_alloc_valid",
            "io_alloc_ready",
            "io_alloc_bits_tag_rob_id",
        )
        for controller in (CONTROLLERS["load"], CONTROLLERS["store"])
    },
    ("ex_controller", "cmd_q"): (
        "io_deq_bits_0_rob_id_bits",
        "io_deq_bits_1_rob_id_bits",
    ),
}
REQUIRED[("ex_controller",)] += (
    "control_state",
    "performing_single_preload",
    "performing_single_mul",
    "performing_mul_pre",
)


def samples(path: Path) -> Iterator[tuple[dict[tuple[str, ...], str], dict[str, int]]]:
    """Yield sampled signals immediately before each Gemmini rising edge."""
    signals = {}
    with path.open() as source:
        scopes = []
        for line in source:
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "$scope":
                scopes.append(fields[2])
            elif fields[0] == "$upscope":
                scopes.pop()
            elif fields[0] == "$var" and "gemmini" in scopes:
                _, _, _, code, name, *_ = fields
                for scope, names in REQUIRED.items():
                    if tuple(scopes[-len(scope) :]) == scope and name in names:
                        signals[(*scope, name)] = code
            elif fields[0] == "$enddefinitions":
                break
        missing = {
            (*scope, name) for scope, names in REQUIRED.items() for name in names
        } - signals.keys()
        if missing:
            raise ValueError(f"VCD is missing Gemmini signals: {sorted(missing)}")
        clock = signals["gemmini", "clock"]
        reset = signals["gemmini", "reset"]
        tracked = set(signals.values())
        values: dict[str, int] = {}
        updates: dict[str, int] = {}
        for line in source:
            if line.startswith("#"):
                if (
                    updates.get(clock) == 1
                    and values.get(clock) == 0
                    and values.get(reset) == 0
                ):
                    yield signals, values
                values.update(updates)
                updates.clear()
            elif line.startswith(("0", "1")):
                code = line[1:].rstrip()
                if code in tracked:
                    updates[code] = int(line[0])
            elif line.startswith("b"):
                bits, code = line[1:].split()
                if code in tracked and bits[0] in "01":
                    updates[code] = int(bits, 2)


@dataclass
class Command:
    opcode: int
    rs1: int
    rs2: int
    accepted: int
    start: int | None = None
    finish: int | None = None

    @property
    def tile(self) -> tuple[int, int]:
        return self.rs2 >> 48, (self.rs2 >> 32) & 0xFFFF

    @property
    def latency(self) -> int:
        if self.start is None or self.finish is None or self.finish <= self.start:
            raise ValueError(f"missing or invalid command timestamps: {self}")
        return self.finish - self.start


def commands(path: Path) -> list[Command]:
    accepted = defaultdict(deque)
    outstanding = {}
    records = []
    for cycle, (signals, values) in enumerate(samples(path)):

        def value(*signal: str) -> int:
            return values.get(signals[signal], 0)

        if value("reservation_station", "io_completed_valid"):
            command = outstanding.pop(
                value("reservation_station", "io_completed_bits"), None
            )
            if command is not None:
                command.finish = cycle
        if value("reservation_station", "io_alloc_valid") and value(
            "reservation_station", "io_alloc_ready"
        ):
            key = tuple(
                value("reservation_station", f"io_alloc_bits_cmd_{field}")
                for field in COMMAND_FIELDS
            )
            opcode, rs1, rs2 = key
            if opcode in TRACKED_OPCODES:
                command = Command(opcode, rs1, rs2, cycle)
                accepted[key].append(command)
                records.append(command)
            elif opcode == 0 and rs1 & 3 == CONFIG_LOAD:
                records.append(Command(opcode, rs1, rs2, cycle))

        for controller in CONTROLLERS.values():
            if value(controller, "io_cmd_valid") and value(controller, "io_cmd_ready"):
                key = tuple(
                    value(controller, f"io_cmd_bits_cmd_{field}")
                    for field in COMMAND_FIELDS
                )
                if key[0] in TRACKED_OPCODES:
                    command = accepted[key].popleft()
                    outstanding[value(controller, "io_cmd_bits_rob_id_bits")] = command

        for controller in (CONTROLLERS["load"], CONTROLLERS["store"]):
            scope = (controller, "cmd_tracker")
            if value(*scope, "io_alloc_valid") and value(*scope, "io_alloc_ready"):
                command = outstanding[value(*scope, "io_alloc_bits_tag_rob_id")]
                command.start = cycle

        ex = CONTROLLERS["execute"]
        if value(ex, "control_state") == 0:
            if (
                value(ex, "performing_single_preload")
                or value(ex, "performing_single_mul")
                or value(ex, "performing_mul_pre")
            ):
                command = outstanding[value(ex, "cmd_q", "io_deq_bits_0_rob_id_bits")]
                command.start = cycle
                if value(ex, "performing_mul_pre"):
                    command = outstanding[
                        value(ex, "cmd_q", "io_deq_bits_1_rob_id_bits")
                    ]
                    command.start = cycle
    if outstanding or any(accepted.values()):
        raise ValueError("VCD ended with unfinished Gemmini commands")
    return records


def compute_pair(
    execute: Iterator[Command], rows: int, cols: int, depth: int, opcode: int
) -> tuple[Command, Command]:
    preload, compute = next(execute), next(execute)
    if preload.opcode != PRELOAD or compute.opcode != opcode:
        raise ValueError("expected a preload/compute pair")
    if preload.tile != (rows, cols) or (
        compute.rs1 >> 48,
        (compute.rs1 >> 32) & 0xFFFF,
    ) != (rows, depth):
        raise ValueError("execute probe and VCD disagree on tile dimensions")
    if any(
        command.start is None or command.finish is None
        for command in (preload, compute)
    ):
        raise ValueError(f"missing execute timestamps: {preload}, {compute}")
    return preload, compute


def dma_probes(stream: Iterator[Command], burst_size: int) -> list[dict[str, object]]:
    cases = (
        (rows, cols, stride, offset)
        for rows in (1, 2)
        for cols in (1, 2)
        for stride in range(cols, 5)
        for offset in (0, 1)
    )
    data = []
    for rows, cols, stride, offset in cases:
        warm, isolated = next(stream), next(stream)
        burst = [next(stream) for _ in range(burst_size)]
        if any(command.tile != (rows, cols) for command in (warm, isolated, *burst)):
            raise ValueError("DMA probe and VCD disagree on tile dimensions")
        intervals = [
            after.start - before.start
            for before, after in pairwise(burst)
            if after.accepted <= before.start
        ]
        data.append(
            {
                "rows": rows,
                "cols": cols,
                "stride_elements": stride,
                "offset_elements": offset,
                "latency": isolated.latency,
                "queue_wait": isolated.start - isolated.accepted,
                "queued_start_intervals": intervals,
            }
        )
    return data


def summarize(records: list[Command], output: str) -> dict[str, object]:
    if "Gemmini timing probes passed" not in output:
        raise ValueError("probe did not pass numerical validation")
    loads = iter(c for c in records if c.opcode == LOAD and not c.rs2 & ACC)
    stores = iter(c for c in records if c.opcode == STORE and c.rs2 & FULL_WIDTH)
    execute = iter(c for c in records if c.opcode in (PRELOAD, COMPUTE, REUSE))
    compute_data = []
    for rows in (1, 2):
        for cols in (1, 2):
            for depth in (1, 2):
                for mode, opcode in (
                    ("preloaded", COMPUTE),
                    ("reused", REUSE),
                    ("preloaded_add", COMPUTE),
                    ("reused_add", REUSE),
                ):
                    preload, compute = compute_pair(execute, rows, cols, depth, opcode)
                    start = min(preload.start, compute.start)
                    finish = max(preload.finish, compute.finish)
                    compute_data.append(
                        {
                            "rows": rows,
                            "cols": cols,
                            "depth": depth,
                            "mode": mode,
                            "latency": finish - start,
                            "queue_wait": start
                            - max(preload.accepted, compute.accepted),
                        }
                    )
    if next(execute, None) is not None:
        raise ValueError("unexpected additional execute commands in probe")
    return {
        "load": dma_probes(loads, burst_size=8),
        "store": dma_probes(stores, burst_size=4),
        "compute": compute_data,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("waveform", type=Path)
    parser.add_argument("probe_log", type=Path)
    args = parser.parse_args()
    measurements = summarize(commands(args.waveform), args.probe_log.read_text())
    print(json.dumps(measurements, indent=2))


if __name__ == "__main__":
    main()
