"""Generate Relax graph patterns and synchronous external calls."""

import uuid

import tvm
from tvm import relax
from tvm.relax.dpl import is_op, rewrite_call, wildcard
from tvm_ffi import register_global_func


def compatible(expr, spec):
    ty = expr.ty
    return (
        isinstance(ty, relax.TensorType)
        and (ty.vdevice is None or ty.vdevice.target.kind.name == "llvm")
        and ty.dtype is not None
        and str(ty.dtype.dtype) == spec["dtype"]
        and isinstance(ty.shape, relax.ShapeExpr)
        and all(isinstance(n, tvm.tirx.IntImm) for n in ty.shape.values)
        and list(map(int, ty.shape.values)) == spec["shape"]
    )


def region_users(function):
    definitions, users = {}, {}
    if not isinstance(function.body, relax.SeqExpr):
        return definitions, users
    for block in function.body.blocks:
        for binding in block.bindings:
            if not isinstance(binding, relax.VarBinding):
                continue
            definitions[binding.value] = binding.var

            def record_use(expr):
                if isinstance(expr, relax.Var):
                    users.setdefault(expr, []).append(binding.value)

            relax.analysis.post_order_visit(binding.value, record_use)

    def output_use(expr):
        if isinstance(expr, relax.Var):
            users.setdefault(expr, []).append(None)

    relax.analysis.post_order_visit(function.body.body, output_use)
    return definitions, users


def integrate(bundle):
    operations = dict(
        matmul="relax.matmul",
        conv2d="relax.nn.conv2d",
        add="relax.add",
        relu="relax.nn.relu",
    )
    records = sorted(
        bundle.records, key=lambda r: -sum(n["op"] != "input" for n in r["nodes"])
    )
    callbacks = {}

    def partition(mod):
        for record in records:
            patterns = {}
            for spec in record["nodes"]:
                patterns[spec["name"]] = (
                    wildcard()
                    if spec["op"] == "input"
                    else is_op(operations[spec["op"]])(
                        *(patterns[n] for n in spec["inputs"])
                    )
                )
            symbol = "tisa_unified_" + uuid.uuid4().hex

            def callback(*args, record=record):
                *inputs, output = args
                result = bundle.execute(record, [value.numpy() for value in inputs])
                output.copyfrom(result)

            register_global_func(symbol, callback)
            callbacks[symbol] = callback
            definitions, users = {}, {}

            def rewrite(original, matched):
                matched_calls = {
                    matched[patterns[n["name"]]]
                    for n in record["nodes"]
                    if n["op"] != "input"
                }
                for call in matched_calls:
                    if call.same_as(original):
                        continue
                    variable = definitions.get(call)
                    if variable is not None and any(
                        user is None or user not in matched_calls
                        for user in users.get(variable, [])
                    ):
                        return original
                for spec in record["nodes"]:
                    expr = matched[patterns[spec["name"]]]
                    if not compatible(expr, spec):
                        return original
                    if spec["op"] == "conv2d":
                        a = expr.attrs
                        if (
                            a.data_layout != "NCHW"
                            or a.kernel_layout != "OIHW"
                            or a.out_layout not in ("", "NCHW")
                            or tuple(a.strides) != (1, 1)
                            or tuple(a.dilation) != (1, 1)
                            or any(int(v) for v in a.padding)
                            or int(a.groups) != 1
                        ):
                            return original
                if bundle.select(record) is None:
                    return original
                inputs = [
                    matched[patterns[n["name"]]]
                    for n in record["nodes"]
                    if n["op"] == "input"
                ]
                return relax.call_dps_packed(
                    symbol, relax.Tuple(inputs), out_ty=original.ty
                )

            builder = relax.BlockBuilder(mod)
            for gv, function in mod.functions.items():
                if isinstance(function, relax.Function):
                    definitions, users = region_users(function)
                    builder.update_func(
                        gv, rewrite_call(patterns[record["output"]], rewrite, function)
                    )
            mod = builder.get()
        return mod

    partition.bundle = bundle
    partition.callbacks = callbacks
    return partition
