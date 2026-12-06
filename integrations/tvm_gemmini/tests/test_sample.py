import json
import shutil
import subprocess
import sys

from gemmini.goal import matmul
from gemmini.hardware_mapping import chip, gemmini, gemmini_timing, mapping
import numpy as np
import pytest
import tvm
from tisa_adapter.native import NativeMatmulBackend
from tvm import relax, tirx

from tvm_gemmini.backend import CODEGEN, emit_kernels, lower, partition, partition_with_report
from tvm_gemmini.model import make_graph


def check_host(mod, lhs, rhs, *, executable=None):
    expected = np.maximum(lhs.astype(np.int32) @ rhs.astype(np.int32), 0)
    if executable is None:
        executable = relax.build(mod, target="llvm")
    vm = relax.VirtualMachine(executable, tvm.cpu())
    result = vm["main"](tvm.runtime.tensor(lhs), tvm.runtime.tensor(rhs)).numpy()
    assert result.dtype == np.int32
    np.testing.assert_array_equal(result, expected)


def test_host_baseline():
    lhs = np.array([[16, -3], [-20, 4]], dtype=np.int8)
    rhs = np.array([[12, -9], [2, 5]], dtype=np.int8)
    check_host(make_graph(), lhs, rhs)


@pytest.mark.parametrize(("shape", "schedule"), [
    ((2, 2, 2), "matmul_output_stationary"),
    ((3, 3, 3), "matmul_weight_stationary"),
    ((1, 2, 3), "matmul_output_stationary"),
])
def test_offloads_only_matmul(shape, schedule, tmp_path):
    mod = partition(make_graph(*shape))
    partitions = [
        func for func in mod.functions.values()
        if isinstance(func, relax.Function) and func.attrs.get("Codegen") == CODEGEN
    ]
    assert len(partitions) == 1
    assert partitions[0].attrs["tisa_schedule"] == schedule
    source, = emit_kernels(mod, tmp_path)
    dimensions = "_".join(map(str, shape))
    symbol = f"tisa_gemmini_{schedule}_{dimensions}"
    assert source.name == f"{symbol}.c"
    code = source.read_text()
    assert f"void {symbol}(const int8_t *A, const int8_t *B, int32_t *C)" in code
    assert "gemmini_extended_compute_preloaded(" in code
    assert "R.nn.relu" in mod["main"].script()
    main = lower(mod)["main"].script()
    assert main.count("R.call_dps_packed") == 1
    assert "R.nn.relu" in main


def test_unsupported_shape_runs_on_host(tmp_path):
    partitioned, (decision,) = partition_with_report(make_graph(m=5))
    assert decision["shape"] == {"M": 5, "K": 2, "N": 2}
    assert decision["status"] == "fallback"
    assert all(item["status"] == "inapplicable" and "M <= 4" in item["reason"]
               for item in decision["candidates"])
    assert emit_kernels(partitioned, tmp_path) == ()
    mod = lower(partitioned)
    assert "R.matmul" in mod["main"].script()
    lhs = np.array([[16, -3], [-20, 4], [7, 11], [-3, -4], [0, 1]], dtype=np.int8)
    rhs = np.array([[12, -9], [2, 5]], dtype=np.int8)
    check_host(mod, lhs, rhs)


def test_distinct_shapes_export_separate_device_symbols(tmp_path):
    builder = relax.BlockBuilder()
    a = relax.Var("A", relax.TensorType((2, 2), "int8"))
    b = relax.Var("B", relax.TensorType((2, 2), "int8"))
    c = relax.Var("C", relax.TensorType((3, 2), "int8"))
    with builder.function("main", [a, b, c]):
        with builder.dataflow():
            first = builder.emit(relax.op.matmul(a, b, out_dtype="int32"))
            second = builder.emit(relax.op.matmul(c, b, out_dtype="int32"))
            output = builder.emit_output(relax.Tuple([first, second]))
        builder.emit_func_output(output)

    partitioned, report = partition_with_report(builder.get())
    assert [item["matmul"] for item in report] == [1, 2]
    assert {item["shape"]["M"] for item in report} == {2, 3}
    assert all(item["status"] == "offloaded" and item["candidates"] for item in report)
    sources = emit_kernels(partitioned, tmp_path)
    assert len(sources) == 2
    for source in sources:
        assert source.suffix == ".c"
        assert f"void {source.stem}(" in source.read_text()
    assert lower(partitioned)["main"].script().count("R.call_dps_packed") == 2


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"dtype": "float32", "out_dtype": "float32"}, "left input expected int8 elements"),
        ({"out_dtype": "int8"}, "output expected int32 elements"),
        ({"m": tirx.Var("m", "int64")}, "left input requires static dimensions"),
    ],
)
def test_unsupported_types_stay_with_tvm(kwargs, reason):
    mod, (decision,) = partition_with_report(make_graph(**kwargs))
    assert decision["status"] == "fallback"
    assert decision["reason"] == reason
    assert "R.matmul" in lower(mod)["main"].script()


def test_report_cli_without_simulator():
    result = subprocess.run(
        [sys.executable, "-m", "tvm_gemmini.cli", "--report-only", "--shape", "5", "2", "2"],
        check=True, capture_output=True, text=True,
    )
    decision, = json.loads(result.stdout)
    assert decision["status"] == "fallback"
    assert decision["backend"] == "gemmini"
    assert decision["candidates"]


def test_vendor_hook_links_and_runs_through_tvm(tmp_path):
    cc, cxx = shutil.which("cc"), shutil.which("c++")
    if cc is None or cxx is None:
        pytest.skip("the vendor link test needs host C and C++ compilers")

    def export(schedule, shape, directory, symbol):
        assert schedule.name == "matmul_output_stationary"
        assert shape == {"M": 2, "K": 2, "N": 2}
        assert symbol.startswith("tisa_host_sdk_")
        source = directory / "sdk.c"
        source.write_text(f"""#include <stdint.h>
void {symbol}(const int8_t* a, const int8_t* b, int32_t* c) {{
    for (int row = 0; row < 2; ++row) {{
        for (int col = 0; col < 2; ++col) {{
            c[row * 2 + col] = a[row * 2] * b[col] + a[row * 2 + 1] * b[2 + col];
        }}
    }}
}}
""")
        output = source.with_suffix(".o")
        subprocess.run([cc, "-fPIC", "-c", source, "-o", output], check=True)
        return (output,)

    gemmini_hw = gemmini.map_hardware(chip, mapping=mapping, timing=gemmini_timing)
    backend = NativeMatmulBackend("host_sdk", gemmini_hw, export, goal=matmul)
    mod = partition(make_graph(), backend=backend)
    with pytest.raises(ValueError, match="partition expects backend"):
        emit_kernels(mod, tmp_path)
    inputs = emit_kernels(mod, tmp_path, backend=backend)
    executable = relax.build(lower(mod), target="llvm")
    library = tmp_path / "offload.so"

    def link(output, objects, options):
        subprocess.run([cxx, "-shared", "-fPIC", *options, *objects, *inputs, "-o", output], check=True)

    executable.export_library(library, fcompile=link)
    lhs = np.array([[16, -3], [-20, 4]], dtype=np.int8)
    rhs = np.array([[12, -9], [2, 5]], dtype=np.int8)
    check_host(mod, lhs, rhs, executable=tvm.runtime.load_module(str(library)))
