"""Attach kernels selected by the TISA partitioner as TVM external modules."""

import logging

from tvm import relax
from tvm_ffi import get_global_func, register_global_func

from .partition import matmul_dimensions
from .target import ADAPTERS, DEFAULT_ABI


_LOG = logging.getLogger(__name__)


@register_global_func("relax.ext.tisa")
def _compile(functions, _options, _constant_names):
    create_module = get_global_func("runtime.CSourceModuleCreate")
    modules = []
    for function in functions:
        symbol = str(function.attrs["global_symbol"])
        kernel = function.attrs.get("tisa.kernel")
        if kernel is None:
            raise ValueError(f"Missing TISA kernel for {symbol}. Use partition_for_tisa first.")
        lhs, rhs = function.params
        dimensions = matmul_dimensions(lhs.ty, rhs.ty, function.ret_ty)
        _LOG.info("%s uses %s (%s estimated cycles)", symbol, kernel["schedule"], kernel["cycles"])
        adapter = ADAPTERS[str(kernel.get("abi", DEFAULT_ABI))]
        kernel_source = kernel["source"] if "source" in kernel else kernel["assembly"]
        source = adapter.module_source(
            symbol, dimensions, str(kernel_source), str(kernel.get("format", "assembly"))
        )
        modules.append(create_module(source, "cc", [symbol], []))
    return modules


def run_codegen(mod):
    """Attach the kernels selected during partitioning to the Relax graph."""
    return relax.transform.RunCodegen({})(mod)
