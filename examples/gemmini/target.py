"""Bind the Gemmini ISA and registered schedules to the example chip."""

from collections.abc import Mapping
from pathlib import Path

from tisa_adapter.native import NativeMatmulBackend

from tisa.hardwares.cost import Target
from tisa.schedules.definition import ScheduleDefinition

from . import schedule as _schedule  # Register the vendor's schedules.
from .goal import matmul
from .hardware import GemminiDim2 as chip
from .instructions import gemmini

mapping = {
    **{
        name: chip.control
        for name in gemmini.state.__tisa_fields__
        if name.startswith("conv_")
    },
    "loop_conv_ws": chip.mesh,
    "dram_i8": chip.dram,
    "dram_i32": chip.dram,
    "spad": chip.scratchpad,
    "acc": chip.accumulator,
    "weights": chip.weights,
    "preload_weights": chip.weights,
    "output_row": chip.control,
    "output_rows": chip.control,
    "output_cols": chip.control,
    "output_mode": chip.control,
    "load_stride": chip.control,
    "accumulate": chip.control,
    "matmul_compute_preloaded": chip.mesh,
    "matmul_compute_accumulated": chip.mesh,
}


def make_target() -> Target:
    return gemmini.map_hardware(chip, mapping=mapping)


def _export_matmul(
    schedule: ScheduleDefinition, shape: Mapping[str, int], directory: Path, symbol: str
) -> tuple[Path, ...]:
    path = directory / f"{symbol}.c"
    schedule.export(path, shape=shape, symbol=symbol)
    return (path,)


def make_backend() -> NativeMatmulBackend:
    return NativeMatmulBackend("gemmini", make_target(), _export_matmul, goal=matmul)
