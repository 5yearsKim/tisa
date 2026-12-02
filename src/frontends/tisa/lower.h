#ifndef TISA_FRONTENDS_TISA_LOWER_H_
#define TISA_FRONTENDS_TISA_LOWER_H_

#include <string_view>

#include "src/core/ir.h"
#include "src/isa/semantics.h"

namespace tisa {

std::map<std::string, core::Region> lower_state_layout(
    const ValidatedProgram& program);

// Lowers tile equations, scalar effects, and bounded loops. Unsupported
// instructions throw std::invalid_argument with the instruction name.
core::Transition lower_instruction(const ValidatedProgram& program,
                                   std::string_view name);

}  // namespace tisa

#endif  // TISA_FRONTENDS_TISA_LOWER_H_
