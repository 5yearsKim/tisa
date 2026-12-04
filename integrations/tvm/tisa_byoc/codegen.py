"""Attach kernels selected by the TISA partitioner as TVM external modules."""

import logging

from tvm import relax
from tvm_ffi import get_global_func, register_global_func

from . import conv2d_host, softmax_host
from .partition import conv2d_shapes, matmul_dimensions, softmax_dimensions
from .target import ADAPTERS, DEFAULT_ABI


_LOG = logging.getLogger(__name__)
_OPERATOR_ABIS = {
    "softmax_host": (softmax_host, softmax_dimensions),
    "conv2d_host": (conv2d_host, conv2d_shapes),
}


@register_global_func("relax.ext.tisa")
def _compile(functions, _options, _constant_names):
    create_module = get_global_func("runtime.CSourceModuleCreate")
    modules = []
    for function in functions:
        symbol = str(function.attrs["global_symbol"])
        kernel = function.attrs.get("tisa.kernel")
        if kernel is None:
            raise ValueError(f"Missing TISA kernel for {symbol}. Use partition_for_tisa first.")
        _LOG.info("%s uses %s (%s estimated cycles)", symbol, kernel["schedule"], kernel["cycles"])
        abi = str(kernel.get("abi", DEFAULT_ABI))
        if abi in _OPERATOR_ABIS:
            adapter, dimensions_for = _OPERATOR_ABIS[abi]
        else:
            adapter, dimensions_for = ADAPTERS[abi], matmul_dimensions
        dimensions = dimensions_for(*(param.ty for param in function.params), function.ret_ty)
        kernel_source = kernel["source"] if "source" in kernel else kernel["assembly"]
        source = adapter.module_source(
            symbol, dimensions, str(kernel_source), str(kernel.get("format", "assembly"))
        )
        modules.append(create_module(source, "cc", [symbol], []))
    return modules


def run_codegen(mod):
    """Attach the kernels selected during partitioning to the Relax graph."""
    return relax.transform.RunCodegen({})(mod)
