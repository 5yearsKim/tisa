"""Verify and estimate a Gemmini schedule, and optionally export a kernel."""

import argparse
from pathlib import Path

from tisa.schedule_selection import ScheduleSelector

from .contract import conv2d, matmul
from .hardware_mapping import chip, gemmini, gemmini_timing, mapping
from .schedule import matmul_candidates


def get_args(parser: argparse.ArgumentParser) -> argparse.Namespace:
    parser.add_argument("--op", choices=("matmul", "conv2d"), default="matmul")
    parser.add_argument(
        "--shape",
        type=int,
        nargs=3,
        metavar="DIM",
        help="M K N for matmul, H W K for conv2d",
    )
    parser.add_argument(
        "--emit-c", type=Path, metavar="FILE", help="write the Gemmini SDK kernel"
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="verify and compare generated matmul schedules",
    )
    parser.add_argument(
        "--schedule",
        metavar="NAME",
        help="select a named candidate from the matmul comparison",
    )
    args = parser.parse_args()
    if args.op == "conv2d" and (args.compare or args.schedule is not None):
        parser.error("--compare and --schedule are available for matmul")
    return args


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    args = get_args(parser)
    if args.op == "conv2d":
        h, w, k = args.shape or (3, 3, 2)
        shape = dict(H=h, W=w, K=k, OH=h - k + 1, OW=w - k + 1)
        contract = conv2d
    else:
        shape = dict(zip(("M", "K", "N"), args.shape or (3, 3, 3)))
        contract = matmul
    gemmini_hw = gemmini.map_hardware(chip, mapping=mapping, timing=gemmini_timing)

    if args.compare or args.schedule is not None:
        from .schedule_tile_ir import matmul_weight_stationary_tile_ir

        selection = ScheduleSelector.select(
            gemmini_hw,
            contract,
            (*matmul_candidates(), matmul_weight_stationary_tile_ir),
            shape=shape,
        )
    else:
        selection = gemmini_hw.select(contract, shape=shape)

    print("Using Gemmini engine timings")
    if args.compare:
        for item in selection.candidates:
            if item.status == "eligible":
                loads = item.estimate.by_instruction["mvin"].count
                print(
                    f"{item.schedule.name}: {item.estimate.cycles} estimated cycles, {loads} tile loads"
                )
            else:
                print(f"{item.schedule.name}: {item.status} ({item.reason})")

    chosen = selection.winner
    if args.schedule is not None:
        by_name = {item.schedule.name: item for item in selection.candidates}
        chosen = by_name.get(args.schedule)
        if chosen is None:
            parser.error(
                f"unknown schedule {args.schedule!r}; choose from {', '.join(by_name)}"
            )
        if chosen.status != "eligible":
            parser.error(f"{args.schedule}: {chosen.status} ({chosen.reason})")
    if chosen is None:
        reasons = ", ".join(
            f"{item.schedule.name} ({item.reason})" for item in selection.candidates
        )
        parser.error(f"no verified Gemmini {args.op} schedule available ({reasons})")
    schedule = chosen.schedule
    dimensions = ",".join(f"{name}={value}" for name, value in shape.items())
    print(f"Verified {schedule.name} for {dimensions}")
    result = chosen.estimate
    print(f"Estimated cycles: {result.cycles}")
    if args.op == "matmul":
        print("Operation latencies overlap. Each preload/compute pair is charged to compute.")

    for name, cost in result.by_instruction.items():
        print(f"  {name}: {cost.count} calls, {cost.cycles} cycles")

    if args.emit_c:
        schedule.export(args.emit_c, shape=selection.shape, symbol=f"gemmini_{args.op}")


if __name__ == "__main__":
    main()
