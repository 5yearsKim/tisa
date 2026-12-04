import shutil

import numpy as np
import pytest
import tvm
from tvm import relax

from tisa_byoc import partition_for_tisa, run_codegen, target


SAMPLE_TARGET = target.REPO / "examples/sample/tvm/conv2d.toml"


def make_graph(image_shape, filter_shape, **attrs):
    builder = relax.BlockBuilder()
    image = relax.Var("image", relax.TensorType(image_shape, "int8"))
    weights = relax.Var("weights", relax.TensorType(filter_shape, "int8"))
    options = {"data_layout": "NHWC", "kernel_layout": "HWIO", "out_dtype": "int32"}
    options.update(attrs)
    with builder.function("main", [image, weights]):
        with builder.dataflow():
            output = builder.emit_output(relax.op.nn.conv2d(image, weights, **options))
        builder.emit_func_output(output)
    return builder.get()


def kernels(mod):
    return [fn.attrs["tisa.kernel"] for fn in mod.functions.values()
            if fn.attrs.get("tisa.kernel") is not None]


@pytest.mark.parametrize("image_shape,filter_shape,attrs", [
    ((1, 4, 4, 1), (3, 3, 1, 1), {}),
    ((2, 2, 4, 2), (2, 2, 2, 3), {"strides": (2, 2)}),
    ((1, 4, 4, 2), (2, 2, 1, 2), {
        "strides": (2, 2), "padding": (1, 1, 0, 0), "dilation": (2, 1), "groups": 2,
    }),
    ((1, 1, 1, 1), (1, 1, 1, 1), {"padding": (1, 1)}),
])
def test_sample_conv2d_matches_tvm(tmp_path, image_shape, filter_shape, attrs):
    if not shutil.which("g++"):
        pytest.skip("a host g++ is required to link the emitted kernel")
    graph = make_graph(image_shape, filter_shape, **attrs)
    partitioned = partition_for_tisa(graph, package=SAMPLE_TARGET)
    kernel, = kernels(partitioned)
    assert str(kernel["schedule"]).endswith("#sample_conv2d")
    assert str(kernel["abi"]) == "conv2d_host"

    library = str(tmp_path / "conv2d.so")
    relax.build(run_codegen(partitioned), target="llvm").export_library(library)
    actual = relax.VirtualMachine(tvm.runtime.load_module(library), tvm.cpu())
    reference = relax.VirtualMachine(relax.build(graph, target="llvm"), tvm.cpu())

    rng = np.random.default_rng(1)
    image = rng.integers(-100, 101, image_shape, dtype=np.int8)
    weights = rng.integers(-100, 101, filter_shape, dtype=np.int8)
    inputs = tuple(tvm.runtime.tensor(tensor) for tensor in (image, weights))
    expected = reference["main"](*inputs).numpy()
    assert np.any(np.abs(expected) > 127)
    np.testing.assert_array_equal(actual["main"](*inputs).numpy(), expected)


@pytest.mark.parametrize("image_shape,filter_shape,strides", [
    ((1, 3, 4, 1), (3, 3, 1, 2), (1, 1)),
    ((1, 4, 4, 1), (2, 2, 1, 2), (2, 2)),
])
def test_gemmini_conv2d_exports_same_schedule(image_shape, filter_shape, strides):
    graph = make_graph(image_shape, filter_shape, strides=strides)
    mod = partition_for_tisa(graph)
    kernel, = kernels(mod)
    assert str(kernel["schedule"]).endswith("#gemmini_conv2d")
    assert str(kernel["format"]) == "assembly"
    assert "R.call_dps_packed" in run_codegen(mod)["main"].script()


@pytest.mark.parametrize("package,image_shape,attrs", [
    (target.DEFAULT_TARGET, (1, 4, 4, 1), {"padding": (1, 1)}),
    (SAMPLE_TARGET, (1, 8, 8, 1), {}),
])
def test_conv2d_falls_back_outside_schedule_coverage(package, image_shape, attrs):
    mod = partition_for_tisa(make_graph(image_shape, (2, 2, 1, 2), **attrs), package=package)
    assert not kernels(mod)
    assert "R.nn.conv2d" in mod["main"].script()


def test_conv2d_leaves_other_layouts_with_tvm():
    graph = make_graph(
        (1, 1, 3, 3), (2, 1, 2, 2), data_layout="NCHW", kernel_layout="OIHW",
    )
    mod = partition_for_tisa(graph, package=SAMPLE_TARGET)
    assert not kernels(mod)
    assert "R.nn.conv2d" in mod["main"].script()


def test_conv2d_selection_distinguishes_padding_with_identical_shapes():
    builder = relax.BlockBuilder()
    image = relax.Var("image", relax.TensorType((1, 3, 3, 1), "int8"))
    weights = relax.Var("weights", relax.TensorType((1, 1, 1, 1), "int8"))
    with builder.function("main", [image, weights]):
        with builder.dataflow():
            outputs = [
                builder.emit(relax.op.nn.conv2d(
                    image, weights, data_layout="NHWC", kernel_layout="HWIO",
                    out_dtype="int32", padding=padding,
                ))
                for padding in ((1, 0, 0, 0), (0, 0, 1, 0))
            ]
            result = builder.emit_output(relax.Tuple(outputs))
        builder.emit_func_output(result)
    mod = partition_for_tisa(builder.get(), package=SAMPLE_TARGET)
    first, second = kernels(mod)
    assert str(first["source"]) != str(second["source"])


def test_conv2d_verifier_rejects_shifted_filter_read(tmp_path):
    package = target.TargetPackage.load(SAMPLE_TARGET)
    source = package.schedules[-1]
    broken = tmp_path / "broken.tisa"
    broken.write_text(
        source.read_text()
        .replace("../../goals/conv2d.tisa", str(target.REPO / "examples/goals/conv2d.tisa"))
        .replace("../hardware.tisa", str(package.hardware))
        .replace("base(filter) + weights", "base(filter) + weights + 1")
    )
    package = target.TargetPackage(package.hardware, (broken,), package.emitter)
    graph = make_graph((1, 4, 4, 1), (3, 3, 1, 1))
    with pytest.raises(RuntimeError, match="counterexample"):
        partition_for_tisa(graph, package=package)
