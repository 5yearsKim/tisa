#ifndef TISA_FRONTENDS_SCHEDULE_COST_H_
#define TISA_FRONTENDS_SCHEDULE_COST_H_

#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "src/core/ir.h"

namespace tisa::schedule {

struct InstructionCost {
  std::size_t count = 0;
  Integer cycles = 0;
};

struct MemoryCost {
  Integer host_bytes = 0;
  Integer peak_scratchpad_bytes = 0;
  Integer peak_accumulator_bytes = 0;
};

struct CommandTiming {
  std::string instruction;
  Integer issue, start, finish;
};

struct CostEstimate {
  std::string hardware;
  std::map<std::string, InstructionCost> instructions;
  Integer cycles = 0;
  Integer kernel_overhead = 0;
  std::optional<MemoryCost> memory;
  std::vector<CommandTiming> timeline;
};

struct Memory {
  Integer capacity;
  std::optional<Integer> read_latency, write_latency, bandwidth;
  bool merge_contiguous = false;
};

struct GemminiMatmulTiming {
  Integer kernel, load_row, store_row, accumulator_update;
  Integer loop_start, loop_tile, loop_accumulate;
  Integer loop_bias = 0;
};

struct GemminiResources {
  Integer issue_interval, macs_per_cycle;
};

struct HardwareProfile {
  std::filesystem::path path;
  std::string name;
  std::map<std::string, Memory> memories;
  std::map<std::string, std::string> mapping;
  std::map<std::string, Integer> instruction_cycles;
  std::optional<GemminiMatmulTiming> gemmini_matmul;
  std::optional<GemminiResources> gemmini_resources;
};

Integer memory_access_cycles(const Memory& memory, const Integer& rows,
                             const Integer& row_bytes,
                             const Integer& stride_bytes, bool write);

CostEstimate estimate_gemmini_resources(
    const HardwareProfile& profile,
    const std::vector<core::InstructionStep>& steps);

struct ViewCopy {
  const core::View& source;
  const core::View& destination;
};

// Matches a direct view copy, including padded reads and cropped writes.
std::optional<ViewCopy> find_view_copy(const core::Transition& instruction);

CostEstimate estimate_cost(const HardwareProfile& profile,
                           const std::vector<core::InstructionStep>& steps);

}  // namespace tisa::schedule

#endif  // TISA_FRONTENDS_SCHEDULE_COST_H_
