"""Offload one 2-by-2 int8 matmul tile to Gemmini."""

from importlib.resources import files
from string import Template

from tvm import relax, tirx
from tvm.relax.backend.patterns import make_matmul_pattern
from tvm_ffi import get_global_func, register_global_func


def _is_tile(info, dtype):
    return (
        isinstance(info, relax.TensorType)
        and info.dtype is not None
        and str(info.dtype.dtype) == dtype
        and isinstance(info.shape, relax.ShapeExpr)
        and len(info.shape.values) == 2
        and all(isinstance(dim, tirx.IntImm) and int(dim) == 2 for dim in info.shape.values)
        and (info.vdevice is None or info.vdevice.target.kind.name == "llvm")
    )


def _supports(context):
    expr = context.annotated_expr
    lhs, rhs = expr["lhs"], expr["rhs"]
    return (
        not lhs.same_as(rhs)
        and _is_tile(lhs.ty, "int8")
        and _is_tile(rhs.ty, "int8")
        and _is_tile(expr["root"].ty, "int32")
    )


def partition(mod):
    pattern, annotations = make_matmul_pattern()
    return relax.transform.FuseOpsByPattern(
        [("gemmini.matmul", pattern, annotations, _supports)],
        bind_constants=False,
        annotate_codegen=True,
    )(mod)


@register_global_func("relax.ext.gemmini")
def _compile(functions, _options, _constant_names):
    template = Template(
        files(__package__).joinpath("native", "packed_matmul.cc.in").read_text(encoding="utf-8")
    )
    c_module = get_global_func("runtime.CSourceModuleCreate")
    modules = []
    for function in functions:
        symbol = str(function.attrs["global_symbol"])
        if not symbol.isascii() or not symbol.isidentifier():
            raise ValueError(f"Invalid Gemmini function symbol {symbol!r}")
        modules.append(c_module(template.substitute(symbol=symbol), "cc", [symbol], []))
    return modules


def lower(mod):
    return relax.transform.RunCodegen({})(mod)
