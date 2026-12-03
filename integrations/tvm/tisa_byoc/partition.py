"""Translate Relax matmul and partition it when TISA has a kernel."""

from tvm import relax, tirx
from tvm.relax.backend.patterns import make_matmul_pattern

from . import target


MATMUL_GOAL = target.REPO / "examples" / "goals" / "matmul.tisa"


def _shape(info, dtype):
    if not isinstance(info, relax.TensorType) or info.dtype is None:
        return None
    if str(info.dtype.dtype) != dtype:
        return None
    if not isinstance(info.shape, relax.ShapeExpr) or len(info.shape.values) != 2:
        return None
    dims = []
    for dim in info.shape.values:
        if not isinstance(dim, tirx.IntImm):
            return None
        dims.append(int(dim))
    return tuple(dims)


def matmul_dimensions(lhs, rhs, output):
    a, b, c = _shape(lhs, "int8"), _shape(rhs, "int8"), _shape(output, "int32")
    if a is None or b is None or c is None:
        return None
    m, k = a
    bk, n = b
    if k == bk and c == (m, n) and min(m, k, n) > 0:
        return m, k, n
    return None


def partition_for_tisa(mod, *, package=target.DEFAULT_TARGET, checker=None):
    """Translate matmuls to the shared goal and select kernels for one target."""
    if not isinstance(package, target.TargetPackage):
        package = target.TargetPackage.load(package)
    adapter = target.ADAPTERS.get(package.abi)
    if adapter is None:
        raise ValueError(f"Unsupported TVM kernel ABI {package.abi!r}")
    kernels = {}

    def supported(context):
        expressions = context.annotated_expr
        lhs, rhs = expressions["lhs"], expressions["rhs"]
        types = (lhs.ty, rhs.ty, expressions["root"].ty)
        dimensions = matmul_dimensions(*types)
        if dimensions is None or lhs.same_as(rhs) or not adapter.supports(*types):
            return False
        if dimensions not in kernels:
            shape = dict(zip(("M", "K", "N"), dimensions))
            kernels[dimensions] = target.select_kernel(
                MATMUL_GOAL, "matmul", shape, package, checker
            )
        return kernels[dimensions] is not None

    pattern, annotations = make_matmul_pattern()
    partitioned = relax.transform.FuseOpsByPattern(
        [("tisa.matmul", pattern, annotations, supported)],
        bind_constants=False,
        annotate_codegen=True,
    )(mod)
    for name, function in partitioned.functions.items():
        if not isinstance(function, relax.Function) or function.attrs.get("Codegen") != "tisa":
            continue
        if function.attrs.get("tisa.kernel") is not None:
            raise ValueError("Select a TISA target on the original Relax module")
        lhs, rhs = function.params
        dimensions = matmul_dimensions(lhs.ty, rhs.ty, function.ret_ty)
        kernel = kernels[dimensions]
        partitioned.update_func(name, function.with_attr("tisa.kernel", {
            "schedule": kernel.schedule,
            "cycles": str(kernel.cycles),
            "source": kernel.source,
            "format": kernel.format,
            "abi": package.abi,
        }))
    return partitioned
