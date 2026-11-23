#ifndef TISA_CODEGEN_SYNTHESIZE_H_
#define TISA_CODEGEN_SYNTHESIZE_H_

#include <optional>

#include "src/core/ir.h"

namespace tisa::codegen {

struct TensorBinding {
  std::string storage;
  std::size_t offset;  // Element offset into the flattened state bank.
  core::TensorType type;
};

struct SynthesisGoal {
  std::map<std::string, TensorBinding> inputs;
  TensorBinding output;
  // Evaluated on initial inputs with variables 0 and 1 bound to output indices.
  core::Value body;
};

// Binds a signed i8 matmul with an i32 result to resident tiles.
SynthesisGoal make_matmul_goal(TensorBinding lhs, TensorBinding rhs,
                               TensorBinding output, bool accumulate);

struct Invocation {
  std::string instruction;
  std::vector<Integer> operands;
};

// Search sequences of up to two instructions using the supplied immediate
// values. The result is legal for all initial states and preserves all state
// outside the goal's output. Searches operand-resolved rectangles and ranges.
// Returns nullopt if no candidate in this search can be proved correct.
std::optional<std::vector<Invocation>> synthesize(
    const std::vector<core::Transition>& instructions,
    const SynthesisGoal& goal, const std::vector<Integer>& immediates);

}  // namespace tisa::codegen

#endif  // TISA_CODEGEN_SYNTHESIZE_H_
