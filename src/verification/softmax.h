#ifndef TISA_VERIFICATION_SOFTMAX_H_
#define TISA_VERIFICATION_SOFTMAX_H_

#include <vector>

#include "src/verification/verify.h"
#include "z3++.h"

namespace tisa::verification {

struct SoftmaxCheck {
  z3::expr sufficient;
  z3::expr necessary;
};

// Construct enclosing intervals for ideal real probabilities using only
// integer arithmetic. A gap between the two checks means proof uncertainty.
std::vector<SoftmaxCheck> bound_softmax_row(
    const SoftmaxContract& contract, core::Element input_type,
    const std::vector<z3::expr>& logits, const std::vector<z3::expr>& outputs);

}  // namespace tisa::verification
#endif  // TISA_VERIFICATION_SOFTMAX_H_
