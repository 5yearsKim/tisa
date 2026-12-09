import numpy as np
import pytest
import tvm
from tvm import relax

from tvm_gemmini.conv2d import offload_conv2d
from tvm_gemmini.model import make_conv2d_graph


def test_conv2d_links_the_exported_symbol(tmp_path):
    module, (source,) = offload_conv2d(make_conv2d_graph(3, 4, 2), tmp_path)
    assert "R.call_tir" in module["main"].script()
    assert "R.nn.conv2d" not in module["main"].script()
    assert f'"{source.stem}"' in module.script()
    assert f"void {source.stem}(" in source.read_text()
    assert "k_LOOP_CONV_WS);" in source.read_text()
    assert relax.build(module, target="llvm") is not None


def test_large_filter_falls_back_and_runs(tmp_path):
    mod, sources = offload_conv2d(make_conv2d_graph(4, 4, 3), tmp_path)
    assert sources == ()
    assert "R.nn.conv2d" in mod["main"].script()
    image = np.arange(-8, 8, dtype=np.int8).reshape(1, 1, 4, 4)
    filt = np.array([4, 7, 2, 1, 15, 3, 6, 1, 5], dtype=np.int8).reshape(1, 1, 3, 3)
    windows = np.lib.stride_tricks.sliding_window_view(
        image[0, 0].astype("int32"), (3, 3)
    )
    expected = np.clip((windows * filt[0, 0]).sum(axis=(-1, -2)), -128, 127).astype(
        "int8"
    )
    vm = relax.VirtualMachine(relax.build(mod, target="llvm"), tvm.cpu())
    result = vm["main"](tvm.runtime.tensor(image), tvm.runtime.tensor(filt))
    np.testing.assert_array_equal(result.numpy()[0, 0], expected)


@pytest.mark.parametrize("clip_range", [None, (0, 127), (-127, 127)])
def test_different_output_semantics_stay_in_relax(clip_range, tmp_path):
    builder = relax.BlockBuilder()
    x = relax.Var("x", relax.TensorType((1, 1, 3, 3), "int8"))
    f = relax.Var("f", relax.TensorType((1, 1, 2, 2), "int8"))
    with builder.function("main", [x, f]):
        with builder.dataflow():
            value = builder.emit(relax.op.nn.conv2d(x, f, out_dtype="int32"))
            if clip_range is not None:
                value = builder.emit(relax.op.clip(value, *clip_range))
            out = builder.emit_output(relax.op.astype(value, "int8"))
        builder.emit_func_output(out)
    mod, sources = offload_conv2d(builder.get(), tmp_path)
    assert sources == ()
    assert "R.nn.conv2d" in mod["main"].script()
