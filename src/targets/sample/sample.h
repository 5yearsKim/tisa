#ifndef TISA_TARGETS_SAMPLE_SAMPLE_H_
#define TISA_TARGETS_SAMPLE_SAMPLE_H_

#include <string>
#include <string_view>
#include <vector>

#include "src/verification/verify.h"

namespace tisa::codegen {

// Exports the sample ISA's matmul instructions as a portable host function.
std::string emit_sample_cpp(
    const verification::TensorBinding& lhs,
    const verification::TensorBinding& rhs,
    const verification::TensorBinding& output,
    const std::vector<verification::VerificationStep>& steps,
    std::string_view symbol = "tisa_matmul");

std::string emit_sample_softmax_cpp(
    const verification::TensorBinding& logits,
    const verification::TensorBinding& weights,
    const std::vector<verification::VerificationStep>& steps);

}  // namespace tisa::codegen

#endif  // TISA_TARGETS_SAMPLE_SAMPLE_H_
