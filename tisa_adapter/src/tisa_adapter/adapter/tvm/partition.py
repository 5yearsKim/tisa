"""Generate Relax graph patterns and synchronous external calls."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Mapping

import tvm
from tvm import relax
from tvm.relax.dpl import DFPattern, is_op, rewrite_call, wildcard
from tvm_ffi import register_global_func

from ...runtime import Bundle


def compatible(expr: relax.Expr, spec: dict) -> bool:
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


def region_users(
    function: relax.Function,
) -> tuple[dict[relax.Expr, relax.Var], dict[relax.Var, list[relax.Expr | None]]]:
    definitions, users = {}, {}
    if not isinstance(function.body, relax.SeqExpr):
        return definitions, users
    for block in function.body.blocks:
        for binding in block.bindings:
            if not isinstance(binding, relax.VarBinding):
                continue
            definitions[binding.value] = binding.var

            def record_use(expr: relax.Expr) -> None:
                if isinstance(expr, relax.Var):
                    users.setdefault(expr, []).append(binding.value)

            relax.analysis.post_order_visit(binding.value, record_use)

    def output_use(expr: relax.Expr) -> None:
        if isinstance(expr, relax.Var):
            users.setdefault(expr, []).append(None)

    relax.analysis.post_order_visit(function.body.body, output_use)
    return definitions, users


def create_partition(
    bundle: Bundle, records: list[dict]
) -> Callable[[tvm.IRModule], tvm.IRModule]:
    operations = dict(
        matmul="relax.matmul",
        conv2d="relax.nn.conv2d",
        add="relax.add",
        relu="relax.nn.relu",
    )

    def partition(mod: tvm.IRModule) -> tvm.IRModule:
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
            registered = False

            def callback(*args: tvm.runtime.Tensor, record: dict = record) -> None:
                *inputs, output = args
                result = bundle.execute(record, [value.numpy() for value in inputs])
                output.copyfrom(result)

            definitions, users = {}, {}

            def rewrite(
                original: relax.Call, matched: Mapping[DFPattern, relax.Expr]
            ) -> relax.Expr:
                nonlocal registered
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
                        attrs = spec["attrs"]
                        if (
                            a.data_layout != "NCHW"
                            or a.kernel_layout != "OIHW"
                            or a.out_layout not in ("", "NCHW")
                            or tuple(a.strides) != (attrs["stride"],) * 2
                            or tuple(a.dilation) != (attrs["dilation"],) * 2
                            or any(int(v) != attrs["padding"] for v in a.padding)
                            or int(a.groups) != attrs["groups"]
                        ):
                            return original
                kernel = bundle.select(record)
                if kernel is None:
                    return original
                target = symbol
                if kernel.run is None:
                    target = bundle.external_symbol(record, ".")
                elif not registered:
                    register_global_func(symbol, callback)
                    registered = True
                inputs = [
                    matched[patterns[n["name"]]]
                    for n in record["nodes"]
                    if n["op"] == "input"
                ]
                return relax.call_dps_packed(
                    target, relax.Tuple(inputs), out_ty=original.ty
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
    return partition
