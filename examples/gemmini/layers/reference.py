"""Scalar evaluation of the typed Gemmini example layer graphs."""

from dataclasses import dataclass
from math import exp, floor, prod
import random


@dataclass(frozen=True)
class Tensor:
    dtype: str
    shape: tuple
    data: list

    def __post_init__(self):
        if self.dtype not in {"i8", "i32"} or prod(self.shape) != len(self.data):
            raise ValueError(f"invalid tensor {self.dtype}{self.shape}")

    def at(self, *indices):
        if len(indices) != len(self.shape):
            raise IndexError(indices)
        offset = 0
        for index, extent in zip(indices, self.shape):
            if not 0 <= index < extent:
                raise IndexError(indices)
            offset = offset * extent + index
        return self.data[offset]


def dot(a, b, transpose):
    if a.dtype != "i8" or b.dtype != "i8":
        raise ValueError("dot expects i8 operands")
    m, k = a.shape
    n, other_k = b.shape if transpose else b.shape[::-1]
    if k != other_k:
        raise ValueError("dot contracting dimensions differ")
    return Tensor("i32", (m, n), [
        sum(a.at(i, d) * (b.at(j, d) if transpose else b.at(d, j))
            for d in range(k))
        for i in range(m) for j in range(n)
    ])


def causal_softmax(scores, scale):
    m, n = scores.shape
    if scores.dtype != "i32" or m != n or scale <= 0:
        raise ValueError("causal softmax expects square i32 logits and positive scale")
    data = []
    for row in range(m):
        active = scores.data[row * n:row * n + row + 1]
        peak = max(active)
        weights = [exp((score - peak) * scale) for score in active]
        total = sum(weights)
        data.extend(floor(127 * weight / total + 0.5) for weight in weights)
        data.extend([0] * (n - len(active)))
    return Tensor("i8", scores.shape, data)


def conv3x3(x, weights):
    h, w, channels = x.shape
    kh, kw, in_channels, out_channels = weights.shape
    if x.dtype != "i8" or weights.dtype != "i8" or (kh, kw, in_channels) != (3, 3, channels):
        raise ValueError("convolution expects i8 NHWC input and matching 3x3 HWIO weights")
    return Tensor("i32", (h, w, out_channels), [
        sum(x.at(iy, ix, c) * weights.at(iy - y + 1, ix - x_pos + 1, c, out)
            for iy in range(max(0, y - 1), min(h, y + 2))
            for ix in range(max(0, x_pos - 1), min(w, x_pos + 2))
            for c in range(channels))
        for y in range(h) for x_pos in range(w) for out in range(out_channels)
    ])


def requantize(product, divisor, skip=None):
    if product.dtype != "i32" or not isinstance(divisor, int) or divisor <= 0:
        raise ValueError("requantization expects an i32 product and positive integer divisor")
    if skip is not None and (skip.shape != product.shape or skip.dtype != "i8"):
        raise ValueError("skip tensor must match the requantized output")
    return Tensor("i8", product.shape, [
        max(0, min(127, (abs(value) // divisor) * (-1 if value < 0 else 1)
                   + (skip.data[i] if skip is not None else 0)))
        for i, value in enumerate(product.data)
    ])


def evaluate(goal, inputs):
    for name, (dtype, *shape) in goal["inputs"].items():
        if inputs[name].dtype != dtype or inputs[name].shape != tuple(shape):
            raise ValueError(f"input {name} has the wrong type or shape")
    values = dict(inputs)
    for node in goal["nodes"]:
        name = node["out"]
        if name in values:
            raise ValueError(f"duplicate tensor {name}")
        args = [values[input_name] for input_name in node["inputs"]]
        op = node["op"]
        if op in {"dot", "dot_rhs_transposed"}:
            result = dot(*args, transpose=op == "dot_rhs_transposed")
        elif op == "causal_softmax_q7":
            result = causal_softmax(*args, scale=node["scale"])
        elif op == "conv3x3_same":
            result = conv3x3(*args)
        elif op == "relu_requant":
            result = requantize(args[0], node["divisor"], *args[1:])
        else:
            raise ValueError(f"unsupported layer operation {op}")
        values[name] = result
    return values[goal["output"]]


def fixtures(goal):
    rng = random.Random(2026)
    for case in range(5):
        inputs = {}
        for index, (name, (dtype, *shape)) in enumerate(goal["inputs"].items()):
            if case == 0 and index == 0:
                data = [0] * prod(shape)
            else:
                limit = 127 if case == 4 else 8
                data = [rng.randint(-limit, limit) for _ in range(prod(shape))]
            inputs[name] = Tensor(dtype, tuple(shape), data)
        yield list(inputs.values()), evaluate(goal, inputs)
