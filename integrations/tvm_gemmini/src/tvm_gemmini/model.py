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
