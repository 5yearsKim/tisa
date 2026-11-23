#include "src/core/matmul.h"

#include <stdexcept>
#include <utility>

namespace tisa::core {
namespace {

Value Term(const std::string& name, TensorType type, unsigned axis,
           unsigned output_index) {
  const auto row = Var(axis == 0 ? 2 : output_index);
  const auto col = Var(axis == 1 ? 2 : output_index);
  auto offset = Compute(
      Op::kAdd, {Compute(Op::kMultiply, {row, Constant(type.shape[1])}), col});
  return Compute(Op::kSignExtendI8, {Load(name, std::move(offset))});
}

Value MatmulBody(const std::array<std::string, 2>& names,
                 const std::array<TensorType, 2>& inputs,
                 ContractionAxes axes) {
  return Compute(Op::kWrapI32,
                 {ReduceSum({2, Constant(0), Constant(inputs[0].shape[axes[0]]),
                             inputs[0].shape[axes[0]]},
                            Compute(Op::kMultiply,
                                    {Term(names[0], inputs[0], axes[0], 0),
                                     Term(names[1], inputs[1], axes[1], 1)}))});
}

bool ValidInputs(const std::array<TensorType, 2>& inputs,
                 ContractionAxes axes) {
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    if (axes[i] > 1 || inputs[i].element != Element::kI8 ||
        inputs[i].shape[0] == 0 || inputs[i].shape[1] == 0) {
      return false;
    }
  }
  return inputs[0].shape[axes[0]] == inputs[1].shape[axes[1]];
}

}  // namespace

Workload SignedMatmul(std::string name, std::array<TensorType, 2> inputs,
                      ContractionAxes axes) {
  if (!ValidInputs(inputs, axes)) {
    throw std::invalid_argument(
        "expected two rank-two i8 tensors with matching reduction dimensions");
  }
  std::array<std::string, 2> names{"a", "b"};
  return {std::move(name),
          names,
          inputs,
          {Element::kI32,
           {inputs[0].shape[1 - axes[0]], inputs[1].shape[1 - axes[1]]}},
          MatmulBody(names, inputs, axes)};
}

ContractionAxes MatchSignedMatmul(const Workload& workload) {
  const auto& inputs = workload.input_types;
  if (workload.output_type.element == Element::kI32 &&
      workload.inputs[0] != workload.inputs[1]) {
    for (unsigned lhs_axis : {0u, 1u}) {
      for (unsigned rhs_axis : {0u, 1u}) {
        const ContractionAxes axes{lhs_axis, rhs_axis};
        const std::array<std::size_t, 2> shape{inputs[0].shape[1 - lhs_axis],
                                               inputs[1].shape[1 - rhs_axis]};
        if (ValidInputs(inputs, axes) && workload.output_type.shape == shape &&
            Equal(workload.body, MatmulBody(workload.inputs, inputs, axes))) {
          return axes;
        }
      }
    }
  }
  throw std::invalid_argument(
      "Gemmini code generation expects a signed i8 matmul with i32 output");
}

}  // namespace tisa::core
