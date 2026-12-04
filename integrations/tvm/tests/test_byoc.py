import shutil
import subprocess

import numpy as np
import pytest
import tvm
from tvm import relax, tirx
from tvm.support import cc

from examples.gemmini.tvm.attention import make_graph as make_attention
from examples.gemmini.tvm.matmul_relu import make_graph
from tisa_byoc import partition_for_tisa, run_codegen
from tisa_byoc import target


SAMPLE_TARGET = target.REPO / "examples" / "sample" / "tvm" / "matmul.toml"


def test_partition_supported_matmul():
    mod = partition_for_tisa(make_graph())
    assert '"Codegen": "tisa"' in mod.script()
    assert "R.nn.relu" in mod["main"].script()
    assert "R.matmul" not in mod["main"].script()


@pytest.mark.parametrize(
    "shape,dtype,out_dtype",
    [
        ((4, 4, 3), "int8", "int32"),
        ((4, 5, 2), "int8", "int32"),
        ((4, 4, 2), "float32", "float32"),
        ((4, 4, 2), "int8", "int8"),
        ((tirx.Var("m", "int64"), 4, 2), "int8", "int32"),
    ],
)
def test_partition_leaves_other_matmuls_with_tvm(shape, dtype, out_dtype):
    mod = partition_for_tisa(make_graph(*shape, dtype, out_dtype))
    assert "R.matmul" in mod["main"].script()
    assert "Codegen" not in mod.script()


@pytest.mark.parametrize(
    "package,emitter,kernel_format,source_marker",
    [
        (target.DEFAULT_TARGET, "gemmini", "assembly", "tisa_matmul:"),
        (SAMPLE_TARGET, "sample", "c++", "auto mma"),
    ],
)
def test_mixed_graph_with_two_external_kernels(
    tmp_path, monkeypatch, package, emitter, kernel_format, source_marker,
):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("a host g++ is required to test external module linking")

    selected = []
    real_select = target.select_kernel

    def select(goal_file, goal, shape, package, checker):
        kernel = real_select(goal_file, goal, shape, package, checker)
        if kernel is None:
            return None
        # Inspect the actual export for both targets before simulating Gemmini
        # on the host. The sample C++ runs as emitted.
        assert f"#{emitter}_matmul" in kernel.schedule
        assert kernel.format == kernel_format
        assert source_marker in kernel.source
        m, k, n = (shape[axis] for axis in ("M", "K", "N"))
        selected.append((m, k, n))
        if emitter == "sample":
            return kernel
        source = tmp_path / "kernel.c"
        assembly = tmp_path / "kernel.s"
        source.write_text(f"""
void tisa_matmul(const signed char* a, const signed char* b, int* c) {{
  for (int i = 0; i < {m}; ++i)
    for (int j = 0; j < {n}; ++j) {{
      int sum = 0;
      for (int r = 0; r < {k}; ++r)
        sum += (int)a[i * {k} + r] * (int)b[r * {n} + j];
      c[i * {n} + j] = sum;
    }}
}}
""")
        subprocess.run([compiler, "-x", "c", "-O2", "-S", source, "-o", assembly], check=True)
        return target.Kernel(kernel.schedule, kernel.cycles, assembly.read_text())

    monkeypatch.setattr(target, "select_kernel", select)

    builder = relax.BlockBuilder()
    a = relax.Var("A", relax.TensorType((4, 3), "int8"))
    b = relax.Var("B", relax.TensorType((3, 2), "int8"))
    d = relax.Var("D", relax.TensorType((3, 3), "int8"))
    e = relax.Var("E", relax.TensorType((3, 5), "int8"))
    with builder.function("main", [a, b, d, e]):
        with builder.dataflow():
            whole = builder.emit(relax.op.matmul(a, b, out_dtype="int32"))
            partial = builder.emit(relax.op.matmul(d, b, out_dtype="int32"))
            fallback = builder.emit(relax.op.matmul(a, e, out_dtype="int32"))
            outputs = builder.emit_output(
                relax.Tuple([relax.op.nn.relu(whole), partial, fallback])
            )
        builder.emit_func_output(outputs)

    mod = run_codegen(partition_for_tisa(builder.get(), package=package))
    assert sorted(selected) == [(3, 3, 2), (4, 3, 2)]
    assert mod["main"].script().count("R.call_dps_packed") == 2

    executable = relax.build(mod, target="llvm")
    library = tmp_path / "model.so"
    executable.export_library(library, fcompile=cc.cross_compiler(compiler))
    vm = relax.VirtualMachine(tvm.runtime.load_module(str(library)), tvm.cpu())
    lhs = np.arange(-6, 6, dtype=np.int8).reshape(4, 3)
    rhs = np.array([[1, -2], [3, -4], [5, -6]], dtype=np.int8)
    wide_rhs = np.arange(-7, 8, dtype=np.int8).reshape(3, 5)
    result = vm["main"](*(tvm.runtime.tensor(x) for x in (lhs, rhs, lhs[:3], wide_rhs)))
    np.testing.assert_array_equal(result[0].numpy(), np.maximum(lhs.astype("int32") @ rhs, 0))
    np.testing.assert_array_equal(result[1].numpy(), lhs[:3].astype("int32") @ rhs)
    np.testing.assert_array_equal(result[2].numpy(), lhs.astype("int32") @ wide_rhs)


def test_attention_offload_follows_target_package():
    graph = make_attention()
    for manifest, expected in (
        (target.DEFAULT_TARGET, ["gemmini_matmul"]),
        (target.DEFAULT_TARGET.with_name("gemmini-wide.toml"),
         ["gemmini_matmul", "gemmini_matmul_wide"]),
    ):
        mod = partition_for_tisa(graph, package=manifest)
        schedules = sorted(
            str(function.attrs["tisa.kernel"]["schedule"]).split("#")[-1]
            for function in mod.functions.values()
            if function.attrs.get("tisa.kernel") is not None
        )
        assert schedules == expected
        assert run_codegen(mod)["main"].script().count("R.call_dps_packed") == len(expected)


def test_attention_offloads_verified_softmax_prefixes(tmp_path):
    graph = make_attention(approximate_softmax=True)
    matmul_only = partition_for_tisa(
        graph, package=SAMPLE_TARGET, allow_approximate_softmax=True,
    )
    assert matmul_only["main"].script().count("R.nn.softmax") == 4

    mod = partition_for_tisa(
        graph, package=SAMPLE_TARGET.with_name("attention.toml"),
        allow_approximate_softmax=True,
    )
    kernels = [
        function.attrs["tisa.kernel"]
        for function in mod.functions.values()
        if function.attrs.get("tisa.kernel") is not None
    ]
    assert sorted(str(kernel["abi"]) for kernel in kernels) == [
        "matmul_host", "matmul_host", *["softmax_host"] * 4,
    ]
    library = str(tmp_path / "attention.so")
    relax.build(run_codegen(mod), target="llvm").export_library(library)
    vm = relax.VirtualMachine(tvm.runtime.load_module(library), tvm.cpu())

    # One-hot columns in V expose each of the four weights independently.
    q = np.tile(np.array([1, 0, 0, 0], dtype=np.int8), (4, 1))
    k = np.zeros((4, 4), dtype=np.int8)
    k[:, 0] = [0, -1, -3, -18]
    q, k = tvm.runtime.tensor(q), tvm.runtime.tensor(k)
    v = np.eye(4, dtype=np.int8)
    weights = np.concatenate([
        vm["main"](q, k, tvm.runtime.tensor(v[:, start:start + 2].copy())).numpy()
        for start in (0, 2)
    ], axis=1)
    for row in range(4):
        prefix = np.exp(np.array([0, -1, -3, -18])[:row + 1] / 2)
        assert np.all(np.abs(weights[row, :row + 1] - 127 * prefix / prefix.sum()) <= 1)
        np.testing.assert_array_equal(weights[row, row + 1:], 0)


def test_invalid_eligible_schedule_reports_an_error(tmp_path):
    package = target.TargetPackage.load(target.DEFAULT_TARGET)
    source = package.schedules[0]
    schedule = tmp_path / "broken.tisa"
    schedule.write_text(source.read_text()
                        .replace("../../hardware/hardware.tisa", str(package.hardware))
                        .replace("../../../goals/matmul.tisa",
                                 str(target.REPO / "examples/goals/matmul.tisa"))
                        .replace(">> config_ex", ">> missing_instruction"))
    broken = target.TargetPackage(package.hardware, (schedule,), package.emitter)
    with pytest.raises(RuntimeError, match="unknown TISA instruction"):
        partition_for_tisa(make_graph(), package=broken)
