#ifndef TISA_CODEGEN_GEMMINI_H_
#define TISA_CODEGEN_GEMMINI_H_

#include "src/core/ir.h"
#include "src/isa/semantics.h"

namespace tisa::codegen {

enum class Buffer { kA, kB, kC };
using Argument = std::variant<Integer, Buffer>;

struct Command {
  std::string instruction;
  std::vector<Argument> operands;
};

struct GemminiKernel {
  std::vector<Command> commands;
  std::map<std::string, core::Transition> transitions;
};

// Selects the Gemmini loop_ws template for a single output tile and at most
// two reduction tiles in the example 2x2 configuration.
GemminiKernel generate_gemmini_kernel(const ValidatedProgram& isa,
                                      const core::Workload& workload);

// The emitted function has RV64 C ABI:
// void tisa_matmul(const int8_t* a, const int8_t* b, int32_t* c).
std::string emit_gemmini_assembly(const ValidatedProgram& isa,
                                  const GemminiKernel& kernel);

// Map the caller's dense buffers into the profile's modeled host memory.
std::vector<std::int32_t> simulate_gemmini(const ValidatedProgram& isa,
                                           const GemminiKernel& kernel,
                                           const core::Workload& workload,
                                           const core::Storage& inputs);

}  // namespace tisa::codegen

#endif  // TISA_CODEGEN_GEMMINI_H_
