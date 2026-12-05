"""Bind the Gemmini ISA and registered schedules to the example chip."""

from tisa_adapter.native import NativeMatmulBackend

from . import schedule as _schedule  # Register the vendor's schedules.
from .export import write_gemmini_asm
from .hardware import GemminiDim2 as chip
from .instructions import gemmini
from .lowering import lower_gemmini


mapping = {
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


def make_target():
    return gemmini.map_hardware(chip, mapping=mapping)


def _export_matmul(schedule, shape, directory, symbol):
    path = directory / f"{symbol}.S"
    write_gemmini_asm(lower_gemmini(schedule, shape=shape), path, symbol=symbol)
    return (path,)


def make_backend():
    return NativeMatmulBackend("gemmini", make_target(), _export_matmul)
