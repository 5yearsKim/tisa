"""Exercise generated contracts, graph boundaries, and actual compiler callbacks."""

import json

import numpy as np
import pytest
import torch
import tvm
from tisa_integrations import (
    GraphPattern,
    TensorGraph,
    TensorSpec,
    generate,
    generate_bundle,
    load_module,
    pattern,
)
from tisa_integrations.demo import conv_bias_relu, mm, model, signatures, tvm_model
from tisa_integrations.gemmini import vendor_source
from tisa_integrations.ops import matmul, nn
from tisa_integrations.runtime import Bundle, Kernel
from tvm import relax


class ReferenceVendor:
    """Use scalar Torch operations to isolate compiler plumbing from the device."""

    def __init__(self, directory, missing=()):
        self.directory = directory
        self.missing = missing
        self.launches = []

    def prepare(self, record, goal):
        if record["name"] in self.missing:
            return None
        source = self.directory / (record["name"] + "_schedule.py")
        source.write_text(vendor_source(record))
        module = load_module(source)
        module.bind(goal)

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

        return Kernel(record, module.schedule, run)


@pytest.fixture
def generated(tmp_path):
    return generate([mm, conv_bias_relu], signatures(), ["torch", "tvm"], tmp_path)


def test_both_compilers_multiple_patterns_and_integer_boundaries(generated):
    vendor = ReferenceVendor(generated)
    torch_backend = load_module(generated / "torch_adapter.py").install(vendor)
    compiled = torch.compile(model, backend=torch_backend, fullgraph=True)
    partition = load_module(generated / "tvm_adapter.py").install(vendor)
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
        expected = model(*args).numpy()
        np.testing.assert_array_equal(compiled(*args).numpy(), expected)
        np.testing.assert_array_equal(
            vm["main"](*(tvm.runtime.tensor(a) for a in arrays)).numpy(), expected
        )
    assert sorted(vendor.launches) == ["conv_bias_relu"] * 4 + ["mm"] * 4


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
    vendor = ReferenceVendor(generated)
    backend = load_module(generated / "torch_adapter.py").install(vendor)
    partition = load_module(generated / "tvm_adapter.py").install(vendor)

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
    assert vendor.launches == ["fused", "fused"]
    assert backend.bundle.report[0]["goal"] == partition.bundle.report[0]["goal"]


def test_missing_schedule_falls_back_in_both_compilers(generated):
    vendor = ReferenceVendor(generated, missing=("mm", "conv_bias_relu"))
    backend = load_module(generated / "torch_adapter.py").install(vendor)
    compiled = torch.compile(model, backend=backend, fullgraph=True)
    args = [spec.empty() for sig in signatures() for spec in sig.values()]
    torch.testing.assert_close(compiled(*args), model(*args))
    partition = load_module(generated / "tvm_adapter.py").install(vendor)
    vm = relax.VirtualMachine(
        relax.build(partition(tvm_model()), target="llvm"), tvm.cpu()
    )
    np.testing.assert_array_equal(
        vm["main"](*(tvm.runtime.tensor(a.numpy()) for a in args)).numpy(),
        model(*args).numpy(),
    )
    assert vendor.launches == []
    assert all(
        d["status"] == "fallback"
        for d in backend.bundle.report + partition.bundle.report
    )


def test_changed_contract_has_new_identity(tmp_path):
    path = generate([mm], [signatures()[0]], ["torch"], tmp_path)
    first = json.loads((path / "patterns.json").read_text())[0]["contract"]
    old_adapter = path / "old_torch_adapter.py"
    old_adapter.write_text((path / "torch_adapter.py").read_text())
    path = generate(
        [mm], [dict(a=TensorSpec((1, 2)), b=TensorSpec((2, 3)))], ["torch"], tmp_path
    )
    second = json.loads((path / "patterns.json").read_text())[0]["contract"]
    assert first != second
    stale_bundle = load_module(old_adapter).install(vendor=None).bundle
    with pytest.raises(ValueError, match="matcher and goal have different contracts"):
        stale_bundle.select(stale_bundle.records[0])


def test_partial_shape_and_unsupported_shape(tmp_path):
    path = generate(
        [mm], [dict(a=TensorSpec((1, 2)), b=TensorSpec((2, 3)))], ["torch"], tmp_path
    )
    vendor = ReferenceVendor(path)
    backend = load_module(path / "torch_adapter.py").install(vendor)
    compiled = torch.compile(mm, backend=backend, fullgraph=True)
    for m, n in [(1, 3), (4, 4)]:
        a = torch.arange(m * 2, dtype=torch.int8).reshape(m, 2)
        b = torch.arange(2 * n, dtype=torch.int8).reshape(2, n)
        torch.testing.assert_close(compiled(a, b), mm(a, b))
    assert vendor.launches == ["mm"]


def test_unsupported_operator_is_rejected(tmp_path):
    @pattern
    def bad(a):
        return torch.sin(a)

    with pytest.raises(ValueError):
        generate([bad], [dict(a=TensorSpec((2, 2)))], ["torch"], tmp_path)


def test_signature_rejects_unordered_inputs(tmp_path):
    with pytest.raises(ValueError, match="input order"):
        generate(
            [mm],
            [dict(b=TensorSpec((2, 2)), a=TensorSpec((2, 2)))],
            ["torch"],
            tmp_path,
        )


@pattern
def convolution(x, weight):
    return torch.nn.functional.conv2d(x, weight)


def test_overlap_falls_back_to_shorter_pattern(tmp_path):
    sig = signatures()[1]
    path = generate(
        [conv_bias_relu, convolution],
        [sig, dict(x=sig["x"], weight=sig["weight"])],
        ["torch", "tvm"],
        tmp_path,
    )
    vendor = ReferenceVendor(path, missing=("conv_bias_relu",))
    backend = load_module(path / "torch_adapter.py").install(vendor)
    args = [torch.full(spec.shape, 3, dtype=torch.int8) for spec in sig.values()]
    fn = torch.compile(conv_bias_relu, backend=backend, fullgraph=True)
    torch.testing.assert_close(fn(*args), conv_bias_relu(*args))
    partition = load_module(path / "tvm_adapter.py").install(vendor)
    vm = relax.VirtualMachine(
        relax.build(partition(tvm_model()), target="llvm"), tvm.cpu()
    )
    a = torch.ones((2, 2), dtype=torch.int8)
    expected = model(a, a, *args).numpy()
    np.testing.assert_array_equal(
        vm["main"](*(tvm.runtime.tensor(v.numpy()) for v in [a, a, *args])).numpy(),
        expected,
    )
    assert vendor.launches == ["convolution", "convolution"]


def shared_conv(x, weight, bias):
    c = torch.nn.functional.conv2d(x, weight)
    return torch.relu(c + bias), c


def test_shared_intermediate_declines_fusion_in_both_compilers(tmp_path):
    sig = signatures()[1]
    path = generate([conv_bias_relu], [sig], ["torch", "tvm"], tmp_path)
    vendor = ReferenceVendor(path)
    backend = load_module(path / "torch_adapter.py").install(vendor)
    args = [spec.empty() for spec in sig.values()]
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
    partition = load_module(path / "tvm_adapter.py").install(vendor)
    mod = partition(builder.get())
    assert "call_dps_packed" not in mod.script()
    assert vendor.launches == []


def test_larger_eligible_region_wins_over_shorter_pattern(tmp_path):
    sig = signatures()[1]
    path = generate(
        [conv_bias_relu, convolution],
        [sig, dict(x=sig["x"], weight=sig["weight"])],
        ["torch", "tvm"],
        tmp_path,
    )
    vendor = ReferenceVendor(path)
    backend = load_module(path / "torch_adapter.py").install(vendor)
    args = [spec.empty() for spec in sig.values()]
    result = torch.compile(conv_bias_relu, backend=backend, fullgraph=True)(*args)
    torch.testing.assert_close(result, conv_bias_relu(*args))
    partition = load_module(path / "tvm_adapter.py").install(vendor)
    mod = partition(tvm_model())
    vm = relax.VirtualMachine(relax.build(mod, target="llvm"), tvm.cpu())
    a = torch.zeros((2, 2), dtype=torch.int8)
    vm["main"](*(tvm.runtime.tensor(v.numpy()) for v in [a, a, *args]))
    assert vendor.launches == ["conv_bias_relu", "conv_bias_relu"]


def test_inconclusive_vendor_proof_falls_back(generated):
    from tisa.verifier.symbolic_execution import VerificationInconclusive

    class Vendor:
        def prepare(self, record, goal):
            raise VerificationInconclusive("timeout")

    bundle = Bundle(generated, Vendor())
    assert bundle.select(bundle.records[0]) is None
    assert bundle.report[0]["reason"] == "timeout"


def changed_convolution(x, weight, bias):
    return torch.relu(torch.nn.functional.conv2d(x, weight, stride=2, padding=1) + bias)


def test_same_output_shape_with_different_convolution_attributes_falls_back(generated):
    vendor = ReferenceVendor(generated)
    backend = load_module(generated / "torch_adapter.py").install(vendor)
    sig = signatures()[1]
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
    partition = load_module(generated / "tvm_adapter.py").install(vendor)
    mod = partition(builder.get())
    assert "call_dps_packed" not in mod.script()
    vm = relax.VirtualMachine(relax.build(mod, target="llvm"), tvm.cpu())
    np.testing.assert_array_equal(
        vm["main"](*(tvm.runtime.tensor(v.numpy()) for v in args)).numpy(),
        changed_convolution(*args).numpy(),
    )
    assert vendor.launches == []


def test_tvm_partial_shape_and_unsupported_shape(tmp_path):
    path = generate(
        [mm], [dict(a=TensorSpec((1, 2)), b=TensorSpec((2, 3)))], ["tvm"], tmp_path
    )
    vendor = ReferenceVendor(path)
    partition = load_module(path / "tvm_adapter.py").install(vendor)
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
    assert vendor.launches == ["mm"]


def test_gemmini_declines_regions_without_hardware_products(tmp_path):
    from tisa_integrations.gemmini import Gemmini

    @pattern
    def activation(x):
        return torch.relu(x)

    path = generate(
        [activation], [dict(x=TensorSpec((2, 2)))], ["torch"], tmp_path / "generated"
    )
    vendor = Gemmini(
        compiler=tmp_path / "cc",
        sdk=tmp_path / "sdk",
        params=tmp_path / "params",
        simulator=tmp_path / "simulator",
        work_dir=tmp_path / "vendor",
    )
    bundle = Bundle(path, vendor)
    assert bundle.select(bundle.records[0]) is None
    assert vendor.launches == 0
