#ifndef TISA_CODEGEN_GEMMINI_H_
#define TISA_CODEGEN_GEMMINI_H_

#include <array>
#include <optional>
#include <string_view>

#include "src/core/command.h"
#include "src/core/ir.h"
#include "src/isa/semantics.h"

namespace tisa::codegen {

// The optional fourth entry is the byte size of the i32 addend.
using BufferSizes = std::array<std::size_t, 4>;

BufferSizes gemmini_buffer_sizes(const core::Workload& workload);

// Byte base of a host bank in the modeled Gemmini ISA.
std::optional<std::uint64_t> gemmini_host_base(std::string_view bank);

// Checks the DMA ranges of a matmul schedule against its individual C buffers.
void validate_gemmini_matmul_buffers(const std::vector<Command>& commands,
                                     const BufferSizes& sizes);

// By default, the emitted RV64 C ABI is tisa_matmul(a, b, c) or
// tisa_matmul_add(a, b, c, d) when an i32 addend is present.
// With buffer sizes, invalid pointer ranges return before issuing commands.
std::string emit_gemmini_assembly(
    const ValidatedProgram& isa, const std::vector<Command>& commands,
    std::optional<BufferSizes> buffer_sizes = std::nullopt,
    std::string_view symbol = {});

// Map the caller's dense buffers into the profile's modeled host memory.
std::vector<std::int32_t> simulate_gemmini(const ValidatedProgram& isa,
                                           const std::vector<Command>& commands,
                                           const core::Workload& workload,
                                           const core::Storage& inputs);

}  // namespace tisa::codegen

#endif  // TISA_CODEGEN_GEMMINI_H_
