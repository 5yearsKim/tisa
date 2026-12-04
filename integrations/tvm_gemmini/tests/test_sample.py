import numpy as np
import pytest
import tvm
from tvm import relax, tirx

from tvm_gemmini.backend import lower, partition
from tvm_gemmini.model import make_graph


def check_host(mod, rhs):
    lhs = np.array([[16, -3], [-20, 4]], dtype=np.int8)
    expected = np.maximum(lhs.astype(np.int32) @ rhs.astype(np.int32), 0)
    vm = relax.VirtualMachine(relax.build(mod, target="llvm"), tvm.cpu())
    result = vm["main"](tvm.runtime.tensor(lhs), tvm.runtime.tensor(rhs)).numpy()
    assert result.dtype == np.int32
    np.testing.assert_array_equal(result, expected)


def test_host_baseline():
    rhs = np.array([[12, -9], [2, 5]], dtype=np.int8)
    check_host(make_graph(), rhs)


def test_offloads_only_matmul():
    mod = partition(make_graph())
    partitions = [
        func for func in mod.functions.values()
        if isinstance(func, relax.Function) and func.attrs.get("Codegen") == "gemmini"
    ]
    assert len(partitions) == 1
    assert "R.nn.relu" in mod["main"].script()
    main = lower(mod)["main"].script()
    assert main.count("R.call_dps_packed") == 1
    assert "R.nn.relu" in main


def test_unsupported_shape_runs_on_host():
    mod = lower(partition(make_graph(n=3)))
    assert "R.matmul" in mod["main"].script()
    rhs = np.array([[12, -9, 11], [2, 5, -4]], dtype=np.int8)
    check_host(mod, rhs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dtype": "float32", "out_dtype": "float32"},
        {"out_dtype": "int8"},
        {"m": tirx.Var("m", "int64")},
    ],
)
def test_unsupported_types_stay_with_tvm(kwargs):
    mod = lower(partition(make_graph(**kwargs)))
    assert "R.matmul" in mod["main"].script()
