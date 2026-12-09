"""Build the Relax graph used by the host and Chipyard tests."""

from tvm import relax


def make_graph(m=2, k=2, n=2, dtype="int8", out_dtype="int32"):
    builder = relax.BlockBuilder()
    lhs = relax.Var("A", relax.TensorType((m, k), dtype))
    rhs = relax.Var("B", relax.TensorType((k, n), dtype))
    with builder.function("main", [lhs, rhs]):
        with builder.dataflow():
            product = builder.emit(relax.op.matmul(lhs, rhs, out_dtype=out_dtype))
            output = builder.emit_output(relax.op.nn.relu(product))
        builder.emit_func_output(output)
    return builder.get()


def make_conv2d_graph(h=3, w=3, kernel=2):
    builder = relax.BlockBuilder()
    image = relax.Var("X", relax.TensorType((1, 1, h, w), "int8"))
    weights = relax.Var("F", relax.TensorType((1, 1, kernel, kernel), "int8"))
    with builder.function("main", [image, weights]):
        with builder.dataflow():
            conv = builder.emit(relax.op.nn.conv2d(image, weights, out_dtype="int32"))
            clipped = builder.emit(relax.op.clip(conv, -128, 127))
            output = builder.emit_output(relax.op.astype(clipped, "int8"))
        builder.emit_func_output(output)
    return builder.get()
