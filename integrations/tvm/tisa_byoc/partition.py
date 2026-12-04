"""Partition Relax operators that have a verified TISA kernel."""

from tvm import relax, tirx
from tvm.relax.backend.patterns import make_matmul_pattern
from tvm.relax.dpl import is_op, wildcard

from . import conv2d_host, softmax_host, target


GOALS = target.REPO / "examples" / "goals"
MATMUL_GOAL = GOALS / "matmul.tisa"


def _shape(info, dtype, rank=2):
    if not isinstance(info, relax.TensorType) or info.dtype is None:
        return None
    if str(info.dtype.dtype) != dtype:
        return None
    if not isinstance(info.shape, relax.ShapeExpr) or len(info.shape.values) != rank:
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


def softmax_dimensions(logits, output):
    dimensions = _shape(logits, "int32")
    if dimensions and min(dimensions) > 0 and dimensions == _shape(output, "int8"):
        return dimensions
    return None


def conv2d_shapes(image, weights, output):
    return (_shape(image, "int8", 4), _shape(weights, "int8", 4),
            _shape(output, "int32", 4))


def _conv2d_parameters(call):
    attrs = call.attrs
    if (str(attrs.data_layout), str(attrs.kernel_layout), str(attrs.out_layout)) != (
        "NHWC", "HWIO", "NHWC",
    ):
        return None
    image, weights, output = conv2d_shapes(*(arg.ty for arg in call.args), call.ty)
    if any(shape is None or min(shape) <= 0 for shape in (image, weights, output)):
        return None
    batch, height, width, channels = image
    kh, kw, ic, outputs = weights
    out_batch, oh, ow, out_channels = output
    groups = int(attrs.groups)
    if (groups <= 0 or channels != groups * ic or outputs % groups
            or out_batch != batch or out_channels != outputs):
        return None
    sh, sw = map(int, attrs.strides)
    pt, pl, pb, pr = map(int, attrs.padding)
    dh, dw = map(int, attrs.dilation)
    if min(sh, sw, dh, dw) <= 0 or min(pt, pl, pb, pr) < 0:
        return None
    if (oh, ow) != ((height + pt + pb - (kh - 1) * dh - 1) // sh + 1,
                    (width + pl + pr - (kw - 1) * dw - 1) // sw + 1):
        return None
    return dict(zip(
        ("B", "H", "W", "KH", "KW", "IC", "OC", "G", "OH", "OW",
         "SH", "SW", "PT", "PL", "PB", "PR", "DH", "DW"),
        (batch, height, width, kh, kw, ic, outputs // groups, groups, oh, ow,
         sh, sw, pt, pl, pb, pr, dh, dw),
    ))


def _attach_kernels(mod, kernels, key_for, abi):
    for name, function in mod.functions.items():
        if not isinstance(function, relax.Function) or function.attrs.get("Codegen") != "tisa":
            continue
        if function.attrs.get("tisa.kernel") is not None:
            continue
        kernel = kernels[key_for(function)]
        mod.update_func(name, function.with_attr("tisa.kernel", {
            "schedule": kernel.schedule,
            "cycles": str(kernel.cycles),
            "source": kernel.source,
            "format": kernel.format,
            "abi": abi,
        }))
    return mod


def _tensor_key(dimensions_for):
    return lambda function: dimensions_for(
        *(param.ty for param in function.params), function.ret_ty,
    )


def _partition_conv2d(mod, package, checker):
    kernels = {}

    def supported(context):
        call = context.annotated_expr["root"]
        image, weights = call.args
        params = _conv2d_parameters(call)
        if params is None or image.same_as(weights) or not conv2d_host.supports(
            image.ty, weights.ty, call.ty,
        ):
            return False
        key = tuple(params.values())
        if key not in kernels:
            kernels[key] = target.select_kernel(
                GOALS / "conv2d.tisa", "conv2d", params, package, checker,
            )
        return kernels[key] is not None

    def key_for(function):
        calls = []

        def visit(expr):
            if isinstance(expr, relax.Call) and getattr(expr.op, "name", None) == "relax.nn.conv2d":
                calls.append(expr)

        relax.analysis.post_order_visit(function.body, visit)
        root, = calls
        return tuple(_conv2d_parameters(root).values())

    pattern = is_op("relax.nn.conv2d")(wildcard(), wildcard())
    partitioned = relax.transform.FuseOpsByPattern(
        [("tisa.conv2d", pattern, {"root": pattern}, supported)],
        bind_constants=False,
        annotate_codegen=True,
    )(mod)
    return _attach_kernels(partitioned, kernels, key_for, "conv2d_host")


def _partition_softmax(mod, package, checker):
    kernels = {}

    def supported(context):
        expressions = context.annotated_expr
        types = (expressions["logits"].ty, expressions["root"].ty)
        dimensions = softmax_dimensions(*types)
        if (
            dimensions is None
            or not softmax_host.supports(*types)
            or not softmax_host.matches(expressions)
        ):
            return False
        if dimensions not in kernels:
            rows, cols = dimensions
            kernels[dimensions] = target.select_kernel(
                GOALS / "softmax_q7.tisa", "softmax_q7",
                {"R": rows, "N": cols, "D": 2}, package, checker,
            )
        return kernels[dimensions] is not None

    pattern, annotations = softmax_host.pattern()
    partitioned = relax.transform.FuseOpsByPattern(
        [("tisa.softmax_q7", pattern, annotations, supported)],
        bind_constants=True,
        annotate_codegen=True,
    )(mod)
    return _attach_kernels(partitioned, kernels, _tensor_key(softmax_dimensions), "softmax_host")


def partition_for_tisa(
    mod, *, package=target.DEFAULT_TARGET, checker=None, allow_approximate_softmax=False
):
    """Select verified kernels. Q7 softmax offload permits one count of error."""
    if any(
        isinstance(function, relax.Function) and function.attrs.get("Codegen") == "tisa"
        for function in mod.functions.values()
    ):
        raise ValueError("Select a TISA target on the original Relax module")
    if not isinstance(package, target.TargetPackage):
        package = target.TargetPackage.load(package)
    adapter = target.ADAPTERS.get(package.abi)
    if adapter is None:
        raise ValueError(f"Unsupported TVM kernel ABI {package.abi!r}")
    mod = _partition_conv2d(mod, package, checker)
    if allow_approximate_softmax:
        mod = _partition_softmax(mod, package, checker)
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
    return _attach_kernels(partitioned, kernels, _tensor_key(matmul_dimensions), package.abi)
