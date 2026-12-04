#ifndef TISA_VERIFICATION_VERIFY_H_
#define TISA_VERIFICATION_VERIFY_H_

#include <optional>

#include "src/core/ir.h"

namespace tisa::verification {

struct TensorBinding {
  std::string storage;
  std::size_t offset;  // Element offset into the flattened state bank.
  core::TensorType type;
};

// Logits represent exact rational numbers in units of 1 / units_per_logit.
struct SoftmaxContract {
  std::size_t units_per_logit;
  int output_scale;
  int tolerance;
};

struct Goal {
  std::map<std::string, TensorBinding> inputs;
  TensorBinding output;
  // Evaluated on initial inputs with variables 0 and 1 bound to output indices.
  core::Value body;
  std::optional<SoftmaxContract> softmax = std::nullopt;
};

using VerificationStep = core::InstructionStep;

struct Clobber {
  std::string storage;
  std::size_t offset, size;
};

enum class VerificationStatus { kVerified, kRejected, kInconclusive };

struct VerificationResult {
  VerificationStatus status;
  std::string message;
  std::optional<std::size_t> step = std::nullopt;
};

// Checks an explicit sequence from arbitrary initial state and preserves
// storage outside the output and clobbers. The output is always checked.
// A rejected sequence has invalid operands or a counterexample.
VerificationResult verify_sequence(
    const std::map<std::string, core::Region>& layout, const Goal& goal,
    const std::vector<VerificationStep>& steps,
    const std::vector<Clobber>& clobbers = {});

}  // namespace tisa::verification

#endif  // TISA_VERIFICATION_VERIFY_H_
