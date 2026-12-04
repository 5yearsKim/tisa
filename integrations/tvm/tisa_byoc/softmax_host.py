"""Match and wrap row-wise Q7 softmax for the host-pointer ABI."""

from importlib.resources import files
import re
from string import Template

from tvm.relax.dpl import is_const, is_op, wildcard

from .matmul_host import _BUFFER_HELPERS, supports


_TEMPLATE = Template(files(__package__).joinpath("softmax_host_wrapper.cc.in").read_text())


def pattern():
    logits = wildcard()
    half, scale, round_offset = is_const(), is_const(), is_const()
    cast = is_op("relax.astype")(logits)
    scaled = is_op("relax.multiply")(cast, half)
    probabilities = is_op("relax.nn.softmax")(scaled)
    scaled_weights = is_op("relax.multiply")(probabilities, scale)
    rounded = is_op("relax.add")(scaled_weights, round_offset)
    root = is_op("relax.astype")(rounded)
    return root, {
        "root": root, "logits": logits, "cast": cast,
        "softmax": probabilities, "half": half, "scale": scale, "round": round_offset,
    }


def matches(expressions):
    cast = expressions["cast"]
    if str(cast.ty.dtype.dtype) != "float64":
        return False
    axis = int(expressions["softmax"].attrs.axis)
    if axis not in (-1, 1):
        return False
    for name, expected in (("half", 0.5), ("scale", 127.0), ("round", 0.5)):
        tensor = expressions[name].value
        if not hasattr(tensor, "numpy"):
            return False
        value = tensor.numpy()
        if value.ndim != 0 or value.item() != expected:
            return False
    return True


def module_source(symbol, dimensions, kernel_source, kernel_format):
    if re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", symbol) is None:
        raise ValueError(f"Invalid TVM external function symbol {symbol!r}")
    if kernel_format != "c++":
        raise ValueError(f"Unsupported host softmax kernel format {kernel_format!r}")
    kernel_symbol = f"tisa_kernel_{symbol}"
    rows, cols = dimensions
    return _TEMPLATE.substitute(
        symbol=symbol, kernel_symbol=kernel_symbol,
        kernel_source=re.sub(r"\btisa_softmax_q7\b", kernel_symbol, kernel_source),
        buffer_helpers=_BUFFER_HELPERS, rows=rows, cols=cols,
    )
