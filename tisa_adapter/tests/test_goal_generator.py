"""Check symbolic goal generation, arithmetic, and ISA registration."""

import sys
from dataclasses import replace
from importlib import import_module
from types import ModuleType

import pytest
import torch
from tisa_adapter import (
    GoalGenerator,
    GraphPattern,
    TensorGraph,
    TensorSpec,
    generate_bundle,
    generate_goals,
    load_module,
)
from tisa_adapter.ops import add, matmul, nn

import tisa
from tisa.goals.evaluation import GoalEvaluation
from tisa.instructions.simulation import Simulation


def matmul_relu(a, b):
    return nn.relu(matmul(a, b))


@pytest.fixture
def goal_vendor(monkeypatch):
    vendor = ModuleType("symbolic_goal_test_vendor")
    vendor.accelerator = tisa.ISA("test_isa")
    monkeypatch.setitem(sys.modules, vendor.__name__, vendor)
    return vendor


@pytest.mark.parametrize(
    ("weight_shape", "weights", "expected"),
    [
        (("B", "K", "N"), [[[1], [1]], [[2], [3]]], [[[0]], [[18]]]),
        (("K", "N"), [[1], [1]], [[[0]], [[7]]]),
    ],
)
def test_symbolic_batched_matmul_relu(
    tmp_path, monkeypatch, goal_vendor, weight_shape, weights, expected
):
    path = tmp_path / "build" / f"symbolic_goals_rank_{len(weight_shape)}.py"
    pattern = GraphPattern(
        "fused",
        matmul_relu,
        {"a": TensorSpec(("B", "M", "K")), "b": TensorSpec(weight_shape)},
    )
    generator = GoalGenerator(isa_import="symbolic_goal_test_vendor:accelerator")
    assert generator.generate([pattern], path=path) == path
    monkeypatch.syspath_prepend(str(path.parent))
    goal = import_module(path.stem).fused
    assert goal.isa is goal_vendor.accelerator
    assert goal.dimensions == ("B", "M", "K", "N")
    B, M, K, N = tisa.dims("B M K N")
    assert goal.inputs[0].layout == tisa.i8[B, M, K]
    assert goal.output.layout == tisa.i8[B, M, N]

    # The first batch sums to 200, which wraps to -56 before ReLU.
    values = GoalEvaluation(
        Simulation({}), {"a": [[[100, 100]], [[3, 4]]], "b": weights, "Y": expected}
    )
    checks = values.checks(goal, {"B": 2, "M": 1, "K": 2, "N": 1})
    assert [(want, got) for _, want, got in checks] == [
        (batch[0][0], batch[0][0]) for batch in expected
    ]


def test_fused_convolution_has_same_arithmetic_in_both_goal_formats(
    tmp_path, monkeypatch, goal_vendor
):
    def conv_bias_relu(x, weight, bias):
        return nn.relu(add(nn.conv2d(x, weight), bias))

    def torch_conv_bias_relu(x, weight, bias):
        return torch.relu(torch.nn.functional.conv2d(x, weight) + bias)

    pattern = GraphPattern(
        "conv_bias_relu",
        conv_bias_relu,
        {
            "x": TensorSpec(("B", "C", 3, 3)),
            "weight": TensorSpec(("O", "C", 2, 2)),
            "bias": TensorSpec(("O", 1, 1), "int32"),
        },
    )
    path = tmp_path / "symbolic_convolution.py"
    GoalGenerator(isa_import="symbolic_goal_test_vendor:accelerator").generate(
        [TensorGraph(pattern)], path=path
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    symbolic = import_module(path.stem).conv_bias_relu
    assert symbolic.isa is goal_vendor.accelerator

    x = torch.arange(18, dtype=torch.int8).reshape(1, 2, 3, 3)
    weight = torch.tensor([[[[2, 0], [-1, 1]], [[0, 1], [1, 0]]]], dtype=torch.int8)
    bias = torch.tensor([[[-30]]], dtype=torch.int32)
    output = torch_conv_bias_relu(x, weight, bias)
    concrete_inputs = dict(
        x=TensorSpec(tuple(x.shape)),
        weight=TensorSpec(tuple(weight.shape)),
        bias=TensorSpec(tuple(bias.shape), "int32"),
    )
    generated = generate_bundle(
        [TensorGraph(replace(pattern, inputs=concrete_inputs))],
        compilers=["torch"],
        output_dir=tmp_path / "portable",
    )
    portable = load_module(generated / "goals.py").conv_bias_relu

    values = GoalEvaluation(
        Simulation({}),
        {
            "x": x.tolist(),
            "weight": weight.tolist(),
            "bias": bias.tolist(),
            "Y": output.tolist(),
        },
    )
    expected = [(v, v) for v in output.flatten().tolist()]
    for goal, sizes in ((symbolic, {"B": 1, "C": 2, "O": 1}), (portable, {})):
        assert goal.output.layout.dtype == tisa.i32
        assert [(want, got) for _, want, got in values.checks(goal, sizes)] == expected


def test_relu_lowers_direct_input_over_its_axes():
    pattern = GraphPattern("relu_goal", nn.relu, {"value": TensorSpec(("M", "N"))})
    graph = TensorGraph(pattern)
    loop_nest = graph.root.lower()

    assert loop_nest.axes == ("M", "N")
    assert "value[i,j]" in loop_nest.element(("i", "j"), iter(()))


def test_graph_visits_shared_nodes_once_and_keeps_signature_order():
    def double_matmul(a, b):
        product = matmul(a, b)
        return add(product, product)

    graph = TensorGraph(
        GraphPattern(
            "double_matmul",
            double_matmul,
            {"b": TensorSpec(("K", "N")), "a": TensorSpec(("M", "K"))},
        )
    )
    product, repeated = graph.root.operands
    assert product is repeated
    assert tuple(graph.inputs) == ("a", "b")
    assert graph.dimensions == ("M", "K", "N")
    assert list(graph.walk()) == [graph.root, product, *graph.inputs.values()]


def test_matmul_rejects_incompatible_dimensions(tmp_path):
    pattern = GraphPattern(
        "bad",
        matmul_relu,
        {"a": TensorSpec(("B", "M", "K")), "b": TensorSpec(("L", "N"))},
    )
    path = tmp_path / "goals.py"
    with pytest.raises(ValueError, match="matmul reduction dimensions must match"):
        generate_goals([pattern], isa_import="vendor:accelerator", path=path)
    assert not path.exists()


def test_generate_preserves_file_if_duplicate_goal_is_rejected(tmp_path):
    pattern = GraphPattern("relu_goal", nn.relu, {"value": TensorSpec(("N",))})
    path = tmp_path / "goals.py"
    # The ISA module only needs to be available when the generated file is imported.
    generate_goals([pattern], isa_import="not_installed_vendor:isa", path=path)
    original = path.read_text()

    with pytest.raises(ValueError, match="unique, nonreserved Python goal names"):
        generate_goals(
            [pattern, pattern], isa_import="not_installed_vendor:isa", path=path
        )
    assert path.read_text() == original


def test_generate_rejects_invalid_isa_import(tmp_path):
    pattern = GraphPattern("relu_goal", nn.relu, {"value": TensorSpec(("N",))})
    path = tmp_path / "goals.py"
    with pytest.raises(
        ValueError, match="isa_import must be a Python module and attribute"
    ):
        generate_goals([pattern], isa_import="gemmini.instructions", path=path)
    assert not path.exists()
