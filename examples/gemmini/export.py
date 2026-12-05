"""Write a lowered Gemmini matmul as a callable C or RV64 function."""

from pathlib import Path

from tisa.syntax import validate_identifier

from .lowering import (
    Compute, ConfigLoad, ConfigStore, ConfigWS, MoveIn, MoveOut, Pointer, Preload,
)
from .state import TILE_SIZE


def _c_pointer(ptr):
    qualifier = "" if ptr.tensor == "C" else "const "
    return f"(({qualifier}uint8_t *){ptr.tensor} + {ptr.byte_offset})"


def _c_command(command):
    match command:
        case ConfigWS():
            return "gemmini_config_ex(WEIGHT_STATIONARY, NO_ACTIVATION, 0)"
        case ConfigLoad(stride, channel):
            return f"gemmini_extended4_config_ld({stride}, MVIN_SCALE_IDENTITY, false, {TILE_SIZE}, {channel})"
        case ConfigStore(stride):
            return f"gemmini_config_st({stride})"
        case MoveIn(ptr, tile, channel):
            macro = ("mvin", "mvin2", "mvin3")[channel]
        case MoveOut(ptr, tile):
            macro = "mvout"
        case Preload(first, second):
            macro = "preload"
        case Compute(first, second, reuse):
            macro = "compute_accumulated" if reuse else "compute_preloaded"
        case _:
            raise ValueError(f"unsupported command {command!r}")

    if isinstance(command, (MoveIn, MoveOut)):
        args = f"{_c_pointer(ptr)}, {tile.address:#x}, {tile.cols}, {tile.rows}"
    else:
        args = (f"{first.address:#x}, {second.address:#x}, {first.cols}, {first.rows}, "
                f"{second.cols}, {second.rows}")
    return f"gemmini_extended_{macro}({args})"


def write_gemmini_c(commands, path):
    """Write the SDK version of void gemmini_matmul(A, B, C)."""
    lines = [
        '#include "include/gemmini.h"', "",
        "void gemmini_matmul(const int8_t *A, const int8_t *B, int32_t *C) {",
        '    asm volatile ("fence" ::: "memory");',
    ]
    lines.extend(f"    {_c_command(command)};" for command in commands)
    lines.extend(['    asm volatile ("fence" ::: "memory");', "}", ""])
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def _pack(tile):
    return (tile.rows << 48) | (tile.cols << 32) | tile.address


def _rocc(command):
    # FP32 identity scaling, unit A/C strides and one pixel per load.
    identity = 0x3f800000 << 32
    match command:
        case ConfigWS():
            return 0, identity | (1 << 16) | (1 << 2), 1 << 48
        case ConfigLoad(stride, channel):
            return 0, identity | (TILE_SIZE << 16) | (1 << 8) | (channel << 3) | 1, stride
        case ConfigStore(stride):
            return 0, 2, identity | stride
        case MoveIn(source, dest, channel):
            return (2, 1, 14)[channel], source, _pack(dest)
        case MoveOut(dest, source):
            return 3, dest, _pack(source)
        case Preload(weights, output):
            return 6, _pack(weights), _pack(output)
        case Compute(a, bias, reuse):
            return (5 if reuse else 4), _pack(a), _pack(bias)
        case _:
            raise ValueError(f"unsupported command {command!r}")


def write_gemmini_asm(commands, path, *, symbol="gemmini_matmul"):
    """Write the direct RV64 custom-3 version of void gemmini_matmul(A, B, C)."""
    validate_identifier(symbol)
    registers = {"A": "a0", "B": "a1", "C": "a2"}
    lines = [".text", ".balign 4", f".globl {symbol}",
             f".type {symbol}, @function", f"{symbol}:", "    fence"]
    for cmd in commands:
        funct, first, second = _rocc(cmd)
        if isinstance(first, Pointer):
            # All byte offsets in this example's buffers fit an RV64 addi.
            lines.append(f"    addi t0, {registers[first.tensor]}, {first.byte_offset}")
        else:
            lines.append(f"    li t0, {first:#x}")
        lines.extend([f"    li t1, {second:#x}",
                      f"    .insn r 0x7b, 3, {funct}, x0, t0, t1"])
    lines.extend(["    fence", "    ret", f".size {symbol}, .-{symbol}", ""])
    Path(path).write_text("\n".join(lines), encoding="utf-8")
