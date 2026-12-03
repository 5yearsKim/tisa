"""Wrap a matmul kernel that accepts host pointers for the TVM packed ABI."""

from importlib.resources import files
import json
import re
from string import Template


_TEMPLATE = Template(files(__package__).joinpath("matmul_host_wrapper.cc.in").read_text())


def supports(lhs, rhs, output):
    return all(
        info.vdevice is None or info.vdevice.target.kind.name in ("llvm", "c")
        for info in (lhs, rhs, output)
    )


def module_source(symbol, dimensions, kernel_source, kernel_format):
    if re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", symbol) is None:
        raise ValueError(f"Invalid TVM external function symbol {symbol!r}")
    kernel_symbol = f"tisa_kernel_{symbol}"
    kernel_source = re.sub(r"\btisa_matmul\b", kernel_symbol, kernel_source)
    if kernel_format == "assembly":
        # Keep assembler labels distinct from labels the C++ compiler creates.
        assembly = re.sub(
            r"(?<![\w.])\.L[\w.$]+",
            lambda match: f".L{kernel_symbol}_{match[0][2:]}",
            kernel_source,
        )
        assembly_literal = json.dumps(assembly + "\n.text\n")
        kernel_source = f"__asm__({assembly_literal});"
    elif kernel_format != "c++":
        raise ValueError(f"Unsupported host matmul kernel format {kernel_format!r}")
    m, k, n = dimensions
    return _TEMPLATE.substitute(
        symbol=symbol,
        kernel_symbol=kernel_symbol,
        kernel_source=kernel_source,
        m=m,
        k=k,
        n=n,
    )
