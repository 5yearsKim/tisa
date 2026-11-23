#ifndef TISA_CODEGEN_GEMMINI_H_
#define TISA_CODEGEN_GEMMINI_H_

#include <optional>

#include "src/core/command.h"
#include "src/core/ir.h"
#include "src/isa/semantics.h"

namespace tisa::codegen {

using BufferSizes = std::array<std::size_t, 3>;

BufferSizes gemmini_buffer_sizes(const core::Workload& workload);

// Synthesize and prove a host-memory matmul for the Gemmini 2x2 profile.
std::vector<Command> synthesize_gemmini_matmul(const ValidatedProgram& isa,
                                               const core::Workload& workload);

// The emitted function has RV64 C ABI:
// void tisa_matmul(const int8_t* a, const int8_t* b, int32_t* c).
// With buffer sizes, invalid pointer ranges return before issuing commands.
std::string emit_gemmini_assembly(
    const ValidatedProgram& isa, const std::vector<Command>& commands,
    std::optional<BufferSizes> buffer_sizes = std::nullopt);

// Map the caller's dense buffers into the profile's modeled host memory.
std::vector<std::int32_t> simulate_gemmini(const ValidatedProgram& isa,
                                           const std::vector<Command>& commands,
                                           const core::Workload& workload,
                                           const core::Storage& inputs);

}  // namespace tisa::codegen

#endif  // TISA_CODEGEN_GEMMINI_H_
