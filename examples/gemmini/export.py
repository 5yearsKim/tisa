"""Configure TISA C export for Gemmini."""

from collections.abc import Iterable, Iterator, Mapping

from tisa.exporter import (
    CExporter,
    ExpandedCall,
    ExportCall,
    Pointer,
    slot_address,
    tensor_pointer,
)
from tisa.schedules.definition import ScheduleDefinition
from tisa.schedules.evaluation import PlacedTensor

from .state import GARBAGE, SLOT_STRIDES, TILE_SIZE


def export_operands(
    schedule: ScheduleDefinition,
    placements: Mapping[str, PlacedTensor],
    calls: Iterable[ExpandedCall],
) -> Iterator[ExportCall]:
    """Prepare addresses for C export of a verified Gemmini schedule."""
    fields = schedule.isa.state_fields
    outputs = {tensor.name for tensor in schedule.contract.outputs}
    load_strides = {}
    conv_kernel = conv_width = conv_input = conv_weights = None
    # Each scratchpad row records how many columns were actually loaded.
    scratchpad = {}

    def _loaded(row: int, rows: int, cols: int) -> bool:
        return all(scratchpad.get(r, 0) >= cols for r in range(row, row + rows))

    def conv_pointer(
        address: int, rows: int = 1, cols: int = 1, stride: int = 1
    ) -> Pointer:
        return tensor_pointer(
            placements, fields, "dram_i8", address, rows=rows, cols=cols, stride=stride
        )

    for name, args in calls:
        if name == "loop_conv_ws_config_2":
            conv_kernel, _ = args
        elif name == "loop_conv_ws_config_3":
            _, conv_width = args
        elif name == "loop_conv_ws_config_5":
            conv_weights, dest = args
            dest = conv_pointer(dest)
            if dest.tensor not in outputs:
                raise ValueError("convolution destination must be writable")
            args = conv_pointer(conv_weights), dest
        elif name == "loop_conv_ws_config_6":
            (conv_input,) = args
            args = (conv_pointer(conv_input),)
        elif name == "loop_conv_ws":
            if None in (conv_kernel, conv_width, conv_input, conv_weights):
                raise ValueError("missing convolution dimensions or addresses")
            # Dimensions and pointers can be programmed in any order. Check
            # the final DMA rectangles against tensor ownership at launch.
            conv_pointer(conv_input, conv_kernel, conv_kernel, conv_width)
            conv_pointer(conv_weights, conv_kernel, conv_kernel, conv_kernel)
            scratchpad.clear()
            load_strides.clear()
            conv_kernel = conv_width = conv_input = conv_weights = None
        elif name == "config_mvin":
            stride, channel = args
            load_strides[channel] = stride
        elif name == "mvin":
            address, dst, rows, cols, channel = args
            if channel not in load_strides:
                raise ValueError("mvin requires a configured load channel")
            row = slot_address(dst, "spad", fields, stride=SLOT_STRIDES["spad"])
            source = tensor_pointer(
                placements,
                fields,
                "dram_i8",
                address,
                rows=rows,
                cols=cols,
                stride=load_strides[channel],
            )
            # Partial DMA does not materialize the TISA model's zero padding.
            for offset in range(TILE_SIZE):
                scratchpad[row + offset] = cols if offset < rows else 0
            args = source, row, rows, cols, channel
        elif name == "matmul_preload":
            src, rows, cols, *_ = args
            if src != GARBAGE and not _loaded(src, rows, cols):
                raise ValueError("preload reads uninitialized scratchpad data")
        elif name in ("matmul_compute_preloaded", "matmul_compute_accumulated"):
            slot, depth, rows, cols = args
            row = slot_address(slot, "spad", fields, stride=SLOT_STRIDES["spad"])
            if not _loaded(row, rows, depth):
                raise ValueError("compute reads uninitialized scratchpad data")
            args = row, depth, rows, cols
        elif name == "mvout":
            address, stride, src, rows, cols = args
            row = slot_address(src, "acc", fields, stride=SLOT_STRIDES["acc"])
            dest = tensor_pointer(
                placements,
                fields,
                "dram_i32",
                address,
                rows=rows,
                cols=cols,
                stride=stride,
            )
            if dest.tensor not in outputs:
                raise ValueError(
                    f"mvout requires a writable output tensor, got {dest.tensor!r}"
                )
            args = dest, stride, row, rows, cols
        yield name, args


# The SDK uses a separate macro for each load channel.
C_LOAD_HELPER = """\
static inline void move_in(const uint8_t *src, uint32_t dst, int cols, int rows, int channel) {
    switch (channel) {
    case 0: gemmini_extended_mvin(src, dst, cols, rows); break;
    case 1: gemmini_extended_mvin2(src, dst, cols, rows); break;
    case 2: gemmini_extended_mvin3(src, dst, cols, rows); break;
    }
}"""


GEMMINI_C_EXPORTER = CExporter(
    preamble=(
        '#include "include/gemmini.h"\n\n'
        f'_Static_assert(DIM == {TILE_SIZE}, "Gemmini SDK header must match the tile size");\n\n'
        + C_LOAD_HELPER
    ),
    prologue=(
        'asm volatile ("fence" ::: "memory");',
        "gemmini_config_ex(WEIGHT_STATIONARY, NO_ACTIVATION, 0);",
        "uint32_t store_stride = 0;",
    ),
    epilogue=('asm volatile ("fence" ::: "memory");',),
    prepare_calls=export_operands,
)
