#ifndef TISA_CODEGEN_SYNTHESIZE_H_
#define TISA_CODEGEN_SYNTHESIZE_H_

#include <optional>
#include <set>

#include "src/core/command.h"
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
  // By default the whole state is compared. With a frame, compare these banks
  // and always compare the entire output bank.
  std::optional<std::set<std::string>> frame = std::nullopt;
};

using StateLocation = std::pair<std::string, std::size_t>;

struct StagedSearch {
  std::map<Buffer, Integer> buffer_addresses;
  // Proposed terminal configuration. Reads of these locations become setup
  // goals. The final replay starts with none of these values assumed.
  std::map<StateLocation, Argument> configuration;
  std::vector<Integer> immediates;
  std::size_t budget;
};

// Search for an output-producing instruction under the proposed configuration,
// then synthesize its setup from state-independent ISA effects. Return only
// sequences proved from an arbitrary entry state. Throws on budget exhaustion.
std::optional<std::vector<Command>> synthesize_staged(
    const std::vector<core::Transition>& instructions,
    const SynthesisGoal& goal, const StagedSearch& search);

// Search sequences of up to two instructions using the supplied immediate
// values. The result is legal for all initial states and preserves the goal's
// frame outside the output. Searches operand-resolved views and ranges.
// Returns nullopt if no candidate in this search can be proved correct.
std::optional<std::vector<Command>> synthesize(
    const std::vector<core::Transition>& instructions,
    const SynthesisGoal& goal, const std::vector<Integer>& immediates);

// Uses the full effect of a reference transition as the goal. Its operands
// are fixed by the caller, independently of the candidate immediate domain.
// The reference must share the ISA layout and be legal for all initial states
// that agree with the supplied scalar bank values.
std::optional<std::vector<Command>> synthesize(
    const std::vector<core::Transition>& instructions,
    const core::Transition& goal, const std::vector<Integer>& goal_operands,
    const std::vector<Integer>& immediates,
    const std::map<std::string, std::int32_t>& initial_scalars = {});

}  // namespace tisa::codegen

#endif  // TISA_CODEGEN_SYNTHESIZE_H_
