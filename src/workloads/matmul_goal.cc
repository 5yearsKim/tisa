#include "src/workloads/matmul_goal.h"

#include <stdexcept>
#include <utility>

#include "src/core/matmul.h"

namespace tisa::codegen {

SynthesisGoal make_matmul_goal(TensorBinding lhs, TensorBinding rhs,
                               TensorBinding output, bool accumulate) {
  const auto workload =
      core::make_signed_matmul("matmul", {lhs.type, rhs.type}, {1, 0});
  if (output.type.element != workload.output_type.element ||
      output.type.shape != workload.output_type.shape) {
    throw std::invalid_argument(
        "synthesis output must match the matmul result");
  }
  SynthesisGoal goal{{{workload.inputs[0], std::move(lhs)},
                      {workload.inputs[1], std::move(rhs)}},
                     std::move(output),
                     workload.body};
  if (accumulate) {
    goal.inputs.emplace("c", goal.output);
    const auto offset = core::compute(
        core::Op::kAdd,
        {core::compute(core::Op::kMultiply,
                       {core::make_variable(0),
                        core::make_constant(goal.output.type.shape[1])}),
         core::make_variable(1)});
    goal.body = core::compute(
        core::Op::kWrapI32,
        {core::compute(core::Op::kAdd,
                       {core::load("c", offset), workload.body})});
  }
  return goal;
}

}  // namespace tisa::codegen
