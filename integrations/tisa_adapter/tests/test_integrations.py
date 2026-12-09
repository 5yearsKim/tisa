"""Exercise generated contracts, graph boundaries, and actual compiler callbacks."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch
import tvm
from tisa_adapter import (
    GraphPattern,
    Kernel,
    TensorGraph,
    TensorSpec,
    generate_bundle,
    generate_portable_goals,
    load_module,
)
from tisa_adapter.adapter.torch import TorchAdapter
from tisa_adapter.adapter.tvm import TVMAdapter
from tisa_adapter.graph.records import compiler_pattern_records
from tisa_adapter.ops import matmul, nn
from tisa_adapter.ops.nn.relu import Relu
from tvm import relax
from tvm_ffi import get_global_func

from integrations.tisa_adapter.examples.compile_model import (
    torch_conv_bias_relu,
    torch_model,
    tvm_model,
)
from integrations.tisa_adapter.examples.generate_goal import (
    CONV_BIAS_RELU_PATTERN,
    MM_PATTERN,
)
from integrations.tisa_adapter.examples.reference_schedule import (
    create_reference_implementation,
)

DEMO_GRAPHS = (TensorGraph(MM_PATTERN), TensorGraph(CONV_BIAS_RELU_PATTERN))
PARTIAL_MM_PATTERN = replace(
    MM_PATTERN, inputs={"a": TensorSpec((1, 2)), "b": TensorSpec((2, 3))}
)
CONVOLUTION_PATTERN = GraphPattern(
    "convolution",
    nn.conv2d,
    {name: CONV_BIAS_RELU_PATTERN.inputs[name] for name in ("x", "weight")},
)


class ReferenceImplementation:
    """Use scalar Torch operations to isolate compiler plumbing from the device."""

    def __init__(self, graphs, directory, missing=()):
        graphs = tuple(graphs)
        self.records = {
            record["contract"]: record for record in compiler_pattern_records(graphs)
        }
        self.reference = create_reference_implementation(
            graphs, work_dir=directory / "schedules"
        )
        self.missing = missing
        self.launches = []

    def __call__(self, goal):
        record = self.records[goal.name]
        if record["name"] in self.missing:
            return None
        kernel = self.reference(goal)
        assert kernel is not None

        def run(arrays):
            self.launches.append(record["name"])
            values = iter(torch.from_numpy(a) for a in arrays)
            table = {}
            for n in record["nodes"]:
                args = [table[k] for k in n["inputs"]]
                if n["op"] == "input":
                    value = next(values)
                elif n["op"] == "matmul":
                    value = torch.matmul(*args)
                elif n["op"] == "conv2d":
                    value = torch.nn.functional.conv2d(*args)
                elif n["op"] == "add":
                    value = torch.add(*args)
                else:
                    value = torch.relu(*args)
                table[n["name"]] = value
            return table[record["output"]].numpy()

        return Kernel(kernel.schedule, run)


@pytest.fixture
def generated(tmp_path):
    goals = load_module(
        generate_portable_goals(DEMO_GRAPHS, path=tmp_path / "goals.py")
    )
    TorchAdapter.generate(DEMO_GRAPHS, path=tmp_path / "torch_adapter.py", goals=goals)
    TVMAdapter.generate(DEMO_GRAPHS, path=tmp_path / "tvm_adapter.py", goals=goals)
    return tmp_path


def test_both_compilers_multiple_patterns_and_integer_boundaries(generated):
    implementation = ReferenceImplementation(DEMO_GRAPHS, generated)
    torch_backend = load_module(generated / "torch_adapter.py").install(implementation)
    compiled = torch.compile(torch_model, backend=torch_backend, fullgraph=True)
    partition = load_module(generated / "tvm_adapter.py").install(implementation)
    vm = relax.VirtualMachine(
        relax.build(partition(tvm_model()), target="llvm"), tvm.cpu()
    )
    for seed in (4, 9):
        rng = np.random.default_rng(seed)
        arrays = [
            rng.integers(-128, 128, shape, dtype=np.int8)
            for shape in [(2, 2), (2, 2), (1, 1, 3, 3), (1, 1, 2, 2), (1, 1, 1, 1)]
        ]
        args = [torch.from_numpy(a) for a in arrays]
        expected = torch_model(*args).numpy()
        np.testing.assert_array_equal(compiled(*args).numpy(), expected)
        np.testing.assert_array_equal(
            vm["main"](*(tvm.runtime.tensor(a) for a in arrays)).numpy(), expected
        )
    assert sorted(implementation.launches) == ["conv_bias_relu"] * 4 + ["mm"] * 4


def test_generate_bundle_from_tensor_graph(tmp_path):
    def fused(a, b):
        return nn.relu(matmul(a, b))

    graph = TensorGraph(
        GraphPattern(
            "fused", fused, {"a": TensorSpec((2, 1, 2)), "b": TensorSpec((2, 1))}
        )
    )
    generated = generate_bundle(
        [graph], compilers=["torch", "tvm"], output_dir=tmp_path
    )
    # The new adapters carry their generated matcher records in the module.
    (generated / "patterns.json").unlink()
    implementation = ReferenceImplementation([graph], generated)
    backend = load_module(generated / "torch_adapter.py").install(implementation)
    partition = load_module(generated / "tvm_adapter.py").install(implementation)

    def torch_model(a, b):
        return torch.relu(torch.matmul(a, b))

    a = torch.tensor([[[100, 100]], [[3, 4]]], dtype=torch.int8)
    b = torch.tensor([[1], [1]], dtype=torch.int8)
    expected = torch_model(a, b)
    torch.testing.assert_close(
        torch.compile(torch_model, backend=backend, fullgraph=True)(a, b), expected
    )

    builder = relax.BlockBuilder()
    lhs = relax.Var("a", relax.TensorType(tuple(a.shape), "int8"))
    rhs = relax.Var("b", relax.TensorType(tuple(b.shape), "int8"))
    with builder.function("main", [lhs, rhs]):
        with builder.dataflow():
            product = builder.emit(relax.op.matmul(lhs, rhs, out_dtype="int8"))
            out = builder.emit_output(relax.op.nn.relu(product))
        builder.emit_func_output(out)
    vm = relax.VirtualMachine(
        relax.build(partition(builder.get()), target="llvm"), tvm.cpu()
    )
    np.testing.assert_array_equal(
        vm["main"](
            tvm.runtime.tensor(a.numpy()), tvm.runtime.tensor(b.numpy())
        ).numpy(),
        expected.numpy(),
    )
    assert implementation.launches == ["fused", "fused"]
    assert backend.bundle.report[0]["goal"] == partition.bundle.report[0]["goal"]


def test_missing_schedule_falls_back_in_both_compilers(generated):
    implementation = ReferenceImplementation(
        DEMO_GRAPHS, generated, missing=("mm", "conv_bias_relu")
    )
    backend = load_module(generated / "torch_adapter.py").install(implementation)
    compiled = torch.compile(torch_model, backend=backend, fullgraph=True)
    args = [
        torch.zeros(spec.shape, dtype=torch.int8)
        for pattern in (MM_PATTERN, CONV_BIAS_RELU_PATTERN)
        for spec in pattern.inputs.values()
    ]
    torch.testing.assert_close(compiled(*args), torch_model(*args))
    partition = load_module(generated / "tvm_adapter.py").install(implementation)
    vm = relax.VirtualMachine(
        relax.build(partition(tvm_model()), target="llvm"), tvm.cpu()
    )
    np.testing.assert_array_equal(
        vm["main"](*(tvm.runtime.tensor(a.numpy()) for a in args)).numpy(),
        torch_model(*args).numpy(),
    )
    assert implementation.launches == []
    assert all(
        d["status"] == "fallback"
        for d in backend.bundle.report + partition.bundle.report
    )


def test_changed_contract_has_new_identity(tmp_path):
    path = generate_bundle(
        [TensorGraph(MM_PATTERN)], compilers=["torch"], output_dir=tmp_path
    )
    first = json.loads((path / "patterns.json").read_text())[0]["contract"]
    old_adapter = path / "old_torch_adapter.py"
    old_adapter.write_text((path / "torch_adapter.py").read_text())
    with pytest.raises(ValueError, match="matcher and goal have different contracts"):
        TorchAdapter.generate(
            [TensorGraph(PARTIAL_MM_PATTERN)],
            path=path / "torch_adapter.py",
            goals=load_module(path / "goals.py"),
        )
    assert (path / "torch_adapter.py").read_text() == old_adapter.read_text()
    path = generate_bundle(
        [TensorGraph(PARTIAL_MM_PATTERN)], compilers=["torch"], output_dir=tmp_path
    )
    second = json.loads((path / "patterns.json").read_text())[0]["contract"]
    assert first != second
    stale_bundle = load_module(old_adapter).install(lambda goal: None).bundle
    with pytest.raises(ValueError, match="matcher and goal have different contracts"):
        stale_bundle.select(stale_bundle.records[0])


def test_partial_shape_and_unsupported_shape(tmp_path):
    graphs = [TensorGraph(PARTIAL_MM_PATTERN)]
    path = generate_bundle(graphs, compilers=["torch"], output_dir=tmp_path)
    implementation = ReferenceImplementation(graphs, path)
    backend = load_module(path / "torch_adapter.py").install(implementation)
    compiled = torch.compile(torch.matmul, backend=backend, fullgraph=True)
    for m, n in [(1, 3), (4, 4)]:
        a = torch.arange(m * 2, dtype=torch.int8).reshape(m, 2)
        b = torch.arange(2 * n, dtype=torch.int8).reshape(2, n)
        torch.testing.assert_close(compiled(a, b), torch.matmul(a, b))
    assert implementation.launches == ["mm"]


def test_unsupported_operator_is_rejected(tmp_path):
    class UnsupportedRelu(Relu):
        pass

    graph = TensorGraph(
        GraphPattern("bad", UnsupportedRelu, {"value": TensorSpec((2, 2))})
    )
    with pytest.raises(
        ValueError, match="unsupported compiler operator UnsupportedRelu"
    ):
        generate_bundle([graph], compilers=["torch"], output_dir=tmp_path)


def test_bundle_preserves_function_input_order(tmp_path):
    graph = TensorGraph(
        replace(
            PARTIAL_MM_PATTERN,
            inputs=dict(reversed(tuple(PARTIAL_MM_PATTERN.inputs.items()))),
        )
    )
    path = generate_bundle([graph], compilers=["torch"], output_dir=tmp_path)
    (record,) = json.loads((path / "patterns.json").read_text())
    assert [node["name"] for node in record["nodes"] if node["op"] == "input"] == [
        "a",
        "b",
    ]


def test_overlap_falls_back_to_shorter_pattern(tmp_path):
    sig = CONV_BIAS_RELU_PATTERN.inputs
    graphs = [TensorGraph(CONV_BIAS_RELU_PATTERN), TensorGraph(CONVOLUTION_PATTERN)]
    path = generate_bundle(graphs, compilers=["torch", "tvm"], output_dir=tmp_path)
    implementation = ReferenceImplementation(graphs, path, missing=("conv_bias_relu",))
    backend = load_module(path / "torch_adapter.py").install(implementation)
    args = [torch.full(spec.shape, 3, dtype=torch.int8) for spec in sig.values()]
    fn = torch.compile(torch_conv_bias_relu, backend=backend, fullgraph=True)
    torch.testing.assert_close(fn(*args), torch_conv_bias_relu(*args))
    partition = load_module(path / "tvm_adapter.py").install(implementation)
    vm = relax.VirtualMachine(
        relax.build(partition(tvm_model()), target="llvm"), tvm.cpu()
    )
    a = torch.ones((2, 2), dtype=torch.int8)
    expected = torch_model(a, a, *args).numpy()
    np.testing.assert_array_equal(
        vm["main"](*(tvm.runtime.tensor(v.numpy()) for v in [a, a, *args])).numpy(),
        expected,
    )
    assert implementation.launches == ["convolution", "convolution"]


def shared_conv(x, weight, bias):
    c = torch.nn.functional.conv2d(x, weight)
    return torch.relu(c + bias), c


def test_shared_intermediate_declines_fusion_in_both_compilers(tmp_path):
    sig = CONV_BIAS_RELU_PATTERN.inputs
    graphs = [TensorGraph(CONV_BIAS_RELU_PATTERN)]
    path = generate_bundle(graphs, compilers=["torch", "tvm"], output_dir=tmp_path)
    implementation = ReferenceImplementation(graphs, path)
    backend = load_module(path / "torch_adapter.py").install(implementation)
    args = [torch.zeros(spec.shape, dtype=torch.int8) for spec in sig.values()]
    torch.testing.assert_close(
        torch.compile(shared_conv, backend=backend, fullgraph=True)(*args),
        shared_conv(*args),
    )
    builder = relax.BlockBuilder()
    x, w, b = [
        relax.Var(name, relax.TensorType(spec.shape, spec.dtype))
        for name, spec in sig.items()
    ]
    with builder.function("main", [x, w, b]):
        with builder.dataflow():
            c = builder.emit(relax.op.nn.conv2d(x, w, out_dtype="int8"))
            r = builder.emit(relax.op.nn.relu(builder.emit(relax.op.add(c, b))))
            out = builder.emit_output(relax.Tuple([r, c]))
        builder.emit_func_output(out)
    partition = load_module(path / "tvm_adapter.py").install(implementation)
    mod = partition(builder.get())
    assert "call_dps_packed" not in mod.script()
    assert implementation.launches == []


def test_larger_eligible_region_wins_over_shorter_pattern(tmp_path):
    sig = CONV_BIAS_RELU_PATTERN.inputs
    graphs = [TensorGraph(CONV_BIAS_RELU_PATTERN), TensorGraph(CONVOLUTION_PATTERN)]
    path = generate_bundle(graphs, compilers=["torch", "tvm"], output_dir=tmp_path)
    implementation = ReferenceImplementation(graphs, path)
    backend = load_module(path / "torch_adapter.py").install(implementation)
    args = [torch.zeros(spec.shape, dtype=torch.int8) for spec in sig.values()]
    result = torch.compile(torch_conv_bias_relu, backend=backend, fullgraph=True)(*args)
    torch.testing.assert_close(result, torch_conv_bias_relu(*args))
    partition = load_module(path / "tvm_adapter.py").install(implementation)
    mod = partition(tvm_model())
    vm = relax.VirtualMachine(relax.build(mod, target="llvm"), tvm.cpu())
    a = torch.zeros((2, 2), dtype=torch.int8)
    vm["main"](*(tvm.runtime.tensor(v.numpy()) for v in [a, a, *args]))
    assert implementation.launches == ["conv_bias_relu", "conv_bias_relu"]


def test_inconclusive_schedule_proof_falls_back(generated):
    from tisa.verifier.symbolic_execution import VerificationInconclusive

    def implementation(goal):
        raise VerificationInconclusive("timeout")

    bundle = load_module(generated / "tvm_adapter.py").install(implementation).bundle
    assert bundle.select(bundle.records[0]) is None
    assert bundle.report[0]["reason"] == "timeout"


def changed_convolution(x, weight, bias):
    return torch.relu(torch.nn.functional.conv2d(x, weight, stride=2, padding=1) + bias)


def test_same_output_shape_with_different_convolution_attributes_falls_back(generated):
    implementation = ReferenceImplementation(DEMO_GRAPHS, generated)
    backend = load_module(generated / "torch_adapter.py").install(implementation)
    sig = CONV_BIAS_RELU_PATTERN.inputs
    args = [
        torch.arange(np.prod(spec.shape), dtype=torch.int8).reshape(spec.shape)
        for spec in sig.values()
    ]
    torch.testing.assert_close(
        torch.compile(changed_convolution, backend=backend, fullgraph=True)(*args),
        changed_convolution(*args),
    )
    builder = relax.BlockBuilder()
    x, w, b = [
        relax.Var(name, relax.TensorType(spec.shape, spec.dtype))
        for name, spec in sig.items()
    ]
    with builder.function("main", [x, w, b]):
        with builder.dataflow():
            c = builder.emit(
                relax.op.nn.conv2d(x, w, strides=2, padding=1, out_dtype="int8")
            )
            r = builder.emit_output(relax.op.nn.relu(builder.emit(relax.op.add(c, b))))
        builder.emit_func_output(r)
    partition = load_module(generated / "tvm_adapter.py").install(implementation)
    mod = partition(builder.get())
    assert "call_dps_packed" not in mod.script()
    vm = relax.VirtualMachine(relax.build(mod, target="llvm"), tvm.cpu())
    np.testing.assert_array_equal(
        vm["main"](*(tvm.runtime.tensor(v.numpy()) for v in args)).numpy(),
        changed_convolution(*args).numpy(),
    )
    assert implementation.launches == []


def test_tvm_partial_shape_and_unsupported_shape(tmp_path):
    graphs = [TensorGraph(PARTIAL_MM_PATTERN)]
    path = generate_bundle(graphs, compilers=["tvm"], output_dir=tmp_path)
    implementation = ReferenceImplementation(graphs, path)
    partition = load_module(path / "tvm_adapter.py").install(implementation)
    for m, n in [(1, 3), (4, 4)]:
        builder = relax.BlockBuilder()
        a = relax.Var("a", relax.TensorType((m, 2), "int8"))
        b = relax.Var("b", relax.TensorType((2, n), "int8"))
        with builder.function("main", [a, b]):
            with builder.dataflow():
                out = builder.emit_output(relax.op.matmul(a, b, out_dtype="int8"))
            builder.emit_func_output(out)
        vm = relax.VirtualMachine(
            relax.build(partition(builder.get()), target="llvm"), tvm.cpu()
        )
        av = np.arange(m * 2, dtype=np.int8).reshape(m, 2)
        bv = np.arange(2 * n, dtype=np.int8).reshape(2, n)
        np.testing.assert_array_equal(
            vm["main"](tvm.runtime.tensor(av), tvm.runtime.tensor(bv)).numpy(), av @ bv
        )
    assert implementation.launches == ["mm"]


def test_reference_implementation_accepts_configured_concrete_goals(tmp_path):
    def relu(isa):
        return nn.relu(isa)

    activation = TensorGraph(
        GraphPattern("activation", relu, {"isa": TensorSpec((65,), "int32")})
    )
    other = TensorGraph(GraphPattern("other", nn.relu, {"value": TensorSpec((1,))}))
    path = generate_bundle(
        [activation, other], compilers=["torch"], output_dir=tmp_path / "generated"
    )
    work_dir = tmp_path / "schedules"
    implementation = create_reference_implementation([activation], work_dir=work_dir)
    bundle = load_module(path / "torch_adapter.py").install(implementation).bundle
    activation_record, other_record = bundle.records
    kernel = bundle.select(activation_record)
    assert kernel.schedule.goal == bundle.goals.activation
    assert kernel.run is None
    assert bundle.select(other_record) is None
    (source,) = work_dir.glob("*/schedule.py")
    assert "tisa.i32[65]" in source.read_text()


def test_schedule_only_models_keep_external_calls(generated):
    patterns = (MM_PATTERN, CONV_BIAS_RELU_PATTERN)
    implementation = create_reference_implementation(
        DEMO_GRAPHS, work_dir=generated / "schedules"
    )
    partition = load_module(generated / "tvm_adapter.py").install(implementation)
    relaxed = partition(tvm_model()).script()
    assert len(partition.bundle.externals) == 2
    assert all(symbol in relaxed for symbol in partition.bundle.externals)
    assert all(
        get_global_func(symbol, allow_missing=True) is None
        for symbol in partition.bundle.externals
    )

    backend = load_module(generated / "torch_adapter.py").install(implementation)
    inputs = tuple(
        torch.empty(spec.shape, dtype=torch.int8)
        for pattern in patterns
        for spec in pattern.inputs.values()
    )
    graph = torch._dynamo.export(torch_model, assume_static_by_default=True)(
        *inputs
    ).graph_module
    backend(graph, list(inputs))
    exported = torch.export.export(graph, inputs)
    assert len(backend.bundle.externals) == 2
    assert all(
        symbol.replace("::", ".") in exported.graph_module.code
        for symbol in backend.bundle.externals
    )
