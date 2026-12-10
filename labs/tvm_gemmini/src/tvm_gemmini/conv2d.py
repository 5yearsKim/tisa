"""Offload a saturated, single-channel Relax convolution to the Gemmini loop."""

from pathlib import Path

from gemmini.contract import conv2d
from gemmini.hardware_mapping import chip, gemmini, gemmini_timing, mapping
from tvm import relax, tirx
from tvm.relax.dpl import is_op, rewrite_call, wildcard
from tvm.script import tirx as T


def _static_shape(expr, dtype):
    ty = expr.ty
    if (
        not isinstance(ty, relax.TensorType)
        or ty.dtype is None
        or str(ty.dtype.dtype) != dtype
    ):
        return None
    if ty.vdevice is not None and ty.vdevice.target.kind.name != "llvm":
        return None
    if not isinstance(ty.shape, relax.ShapeExpr) or not all(
        isinstance(n, tirx.IntImm) and int(n) > 0 for n in ty.shape.values
    ):
        return None
    return tuple(map(int, ty.shape.values))


def _wrapper(symbol, image_shape, filter_shape, output_shape):
    @T.prim_func(private=True)
    def invoke(
        x: T.Buffer(image_shape, "int8", offset_factor=1),
        f: T.Buffer(filter_shape, "int8", offset_factor=1),
        y: T.Buffer(output_shape, "int8", offset_factor=1),
    ):
        T.evaluate(
            T.call_extern(
                "void",
                symbol,
                T.address_of(x[0, 0, 0, 0]),
                T.address_of(f[0, 0, 0, 0]),
                T.address_of(y[0, 0, 0, 0]),
            )
        )

    return invoke


def offload_conv2d(mod, directory):
    """Rewrite supported conv2d → clip → cast regions and return their C link inputs."""
    image, weights, lo, hi = (wildcard() for _ in range(4))
    conv = is_op("relax.nn.conv2d")(image, weights)
    pattern = is_op("relax.astype")(is_op("relax.clip")(conv, lo, hi))
    builder = relax.BlockBuilder(mod)
    directory = Path(directory)
    wrappers = {}
    sources = []
    gemmini_hw = gemmini.map_hardware(chip, mapping=mapping, timing=gemmini_timing)

    def rewrite(original, match):
        x, f, op = match[image], match[weights], match[conv]
        attrs = op.attrs
        if (
            attrs.data_layout != "NCHW"
            or attrs.kernel_layout != "OIHW"
            or attrs.out_layout not in ("", "NCHW")
            or int(attrs.groups) != 1
            or tuple(attrs.strides) != (1, 1)
            or tuple(attrs.dilation) != (1, 1)
            or any(int(p) for p in attrs.padding)
        ):
            return original
        for bound, expected in ((match[lo], -128), (match[hi], 127)):
            if not isinstance(bound, tirx.IntImm) or int(bound) != expected:
                return original
        xs, fs = _static_shape(x, "int8"), _static_shape(f, "int8")
        ys = _static_shape(original, "int8")
        if (
            xs is None
            or fs is None
            or ys is None
            or len(xs) != 4
            or len(fs) != 4
            or xs[:2] != (1, 1)
            or fs[:2] != (1, 1)
            or fs[2] != fs[3]
            or _static_shape(op, "int32") != ys
        ):
            return original
        h, w = xs[2:]
        k = fs[2]
        oh, ow = h - k + 1, w - k + 1
        if ys != (1, 1, oh, ow):
            return original
        key = h, w, k
        if key not in wrappers:
            shape = dict(H=h, W=w, K=k, OH=oh, OW=ow)
            selection = gemmini_hw.select(conv2d, shape=shape)
            if selection.winner is None:
                return original
            symbol = f"tisa_gemmini_conv2d_{h}_{w}_{k}"
            source = directory / f"{symbol}.c"
            directory.mkdir(parents=True, exist_ok=True)
            selection.winner.schedule.export(source, shape=shape, symbol=symbol)
            sources.append(source)
            wrappers[key] = builder.add_func(
                _wrapper(symbol, xs, fs, ys), f"invoke_{symbol}"
            )
        return relax.call_tir(wrappers[key], (x, f), out_ty=original.ty)

    for gv, func in mod.functions.items():
        if isinstance(func, relax.Function) and not (
            func.attrs and func.attrs.get("Codegen")
        ):
            builder.update_func(gv, rewrite_call(pattern, rewrite, func))
    return builder.get(), tuple(sources)
