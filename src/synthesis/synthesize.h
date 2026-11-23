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

// Uses the full effect of a reference transition as the goal. Its operands
// are fixed by the caller, independently of the candidate immediate domain.
// The reference must share the ISA layout and be legal for all initial states
// that agree with the supplied scalar bank values.
std::optional<std::vector<Invocation>> synthesize(
    const std::vector<core::Transition>& instructions,
    const core::Transition& goal, const std::vector<Integer>& goal_operands,
    const std::vector<Integer>& immediates,
    const std::map<std::string, std::int32_t>& initial_scalars = {});

}  // namespace tisa::codegen

#endif  // TISA_CODEGEN_SYNTHESIZE_H_
