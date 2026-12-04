#include "src/frontends/schedule/cost.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace tisa::schedule {
Integer memory_access_cycles(const Memory& memory, const Integer& rows,
                             const Integer& row_bytes,
                             const Integer& stride_bytes, bool write) {
  if (!memory.bandwidth || rows == 0 || row_bytes == 0) return 0;
  Integer requests = rows;
  Integer bytes = row_bytes;
  if (memory.merge_contiguous && stride_bytes == row_bytes) {
    bytes *= requests;
    requests = 1;
  }
  const auto& latency = write ? *memory.write_latency : *memory.read_latency;
  return requests *
         (latency + (bytes + *memory.bandwidth - 1) / *memory.bandwidth);
}

namespace {

Integer transfer_cycles(const Memory& memory, core::Span span,
                        core::Element element, bool write) {
  const Integer width = element == core::Element::kI8 ? 1 : 4;
  return memory_access_cycles(memory, span.rows, width * span.cols,
                              width * span.stride, write);
}

bool is_variable(const core::Value& value, std::size_t id) {
  const auto* var = std::get_if<core::Variable>(&value->node);
  return var && var->id == id;
}

// The DIM=2 looper can load all adjacent tile columns in a single block.
// Count DMA row requests and executed tiles from the target command stream.
class GemminiMatmulCost {
 public:
  explicit GemminiMatmulCost(const GemminiMatmulTiming& timing)
      : timing_(timing) {}

  Integer estimate_extra(const core::InstructionStep& step) {
    const auto& name = step.instruction.name;
    const auto& args = step.operands;
    if (name.compare(0, 8, "loop_ws_") != 0 && name != "loop_ws") {
      loop_started_ = false;
    }
    if (name == "mvin" || name == "mvin2" || name == "mvin3" ||
        name == "mvin3_accumulate") {
      return timing_.load_row * args.at(2);
    }
    if (name == "mvout") return timing_.store_row * args.at(2);
    if (name == "matmul_preload") {
      const auto& destination = args.at(3);
      if (destination >= 0xc0000000 && destination != 0xffffffff) {
        return timing_.accumulator_update;
      }
    }
    if (name == "loop_ws_config_bounds") {
      bounds_ = {args.at(0), args.at(1), args.at(2)};
      m_ = 2 * args.at(0) - args.at(3);
      k_ = 2 * args.at(2) - args.at(5);
      n_ = 2 * args.at(1) - args.at(4);
    } else if (name == "loop_ws_config_addrs_ab") {
      ab_ = {args.at(0) != 0, args.at(1) != 0};
    } else if (name == "loop_ws_config_addrs_dc") {
      dc_ = {args.at(0) != 0, args.at(1) != 0};
    } else if (name == "loop_ws") {
      if (!bounds_ || !ab_ || !dc_) {
        throw std::invalid_argument(
            "configure loop bounds and addresses before loop_ws");
      }
      Integer loads = 0;
      if ((*ab_)[0]) loads += args.at(1) == 0 ? m_ : k_;
      if ((*ab_)[1]) loads += args.at(2) == 0 ? k_ : n_;
      if ((*dc_)[0]) loads += m_;
      Integer stores = 0;
      if ((*dc_)[1]) stores = m_ * (*bounds_)[1];
      Integer cycles = timing_.load_row * loads + timing_.store_row * stores +
                       timing_.loop_tile * (*bounds_)[0] * (*bounds_)[1] *
                           (*bounds_)[2];
      // The looper's second slot overlaps issue for consecutive launches.
      // A split reduction also has to wait for the earlier partial sum.
      if (!loop_started_) cycles += timing_.loop_start;
      if (args.at(0) != 0) cycles += timing_.loop_accumulate;
      if ((*dc_)[0]) cycles += timing_.loop_bias;
      loop_started_ = true;
      return cycles;
    }
    return 0;
  }

 private:
  const GemminiMatmulTiming& timing_;
  std::optional<std::array<Integer, 3>> bounds_;
  std::optional<std::array<bool, 2>> ab_, dc_;
  Integer m_, k_, n_;
  bool loop_started_ = false;
};

Integer estimate_instruction(const HardwareProfile& profile,
                             const core::InstructionStep& step) {
  const auto& instruction = step.instruction;
  const auto timing = profile.instruction_cycles.find(instruction.name);
  if (timing != profile.instruction_cycles.end()) {
    return timing->second;
  }
  const auto copy = find_view_copy(instruction);
  if (!copy) {
    throw std::invalid_argument(
        "cannot infer timing for " + instruction.name +
        ": provide a matching compute unit or a fixed cost");
  }
  const auto& src = copy->source;
  const auto& dst = copy->destination;
  const auto& source_memory =
      profile.memories.at(profile.mapping.at(src.storage));
  const auto& destination_memory =
      profile.memories.at(profile.mapping.at(dst.storage));
  if (!source_memory.bandwidth && !destination_memory.bandwidth) {
    throw std::invalid_argument("no timed memory for " + instruction.name +
                                ": provide a fixed cost or memory timing");
  }
  const auto& source_region = instruction.state.at(src.storage);
  const auto& destination_region = instruction.state.at(dst.storage);
  core::Span source, destination;
  try {
    source = core::resolve_operand_view(src, source_region.size, step.operands);
    destination =
        core::resolve_operand_view(dst, destination_region.size, step.operands);
  } catch (const std::invalid_argument& error) {
    throw std::invalid_argument("cannot infer transfer for " +
                                instruction.name + ": " + error.what() +
                                ". Provide a fixed cost");
  }
  // Cropping limits source traffic. Padded lanes only occupy the destination.
  source.rows = std::min(source.rows, destination.rows);
  source.cols = std::min(source.cols, destination.cols);
  return transfer_cycles(source_memory, source, source_region.element, false) +
         transfer_cycles(destination_memory, destination,
                         destination_region.element, true);
}

}  // namespace

std::optional<ViewCopy> find_view_copy(const core::Transition& instruction) {
  const auto* update =
      instruction.effects.size() == 1
          ? std::get_if<core::Update>(&instruction.effects[0].node)
          : nullptr;
  const auto* read =
      update ? std::get_if<core::ViewRead>(&update->value->node) : nullptr;
  if (!read || !is_variable(read->row, update->row) ||
      !is_variable(read->col, update->col)) {
    return std::nullopt;
  }
  return ViewCopy{read->view, update->destination};
}

CostEstimate estimate_cost(const HardwareProfile& profile,
                           const std::vector<core::InstructionStep>& steps) {
  try {
    if (profile.gemmini_resources)
      return estimate_gemmini_resources(profile, steps);
    CostEstimate result;
    result.hardware = profile.name;
    std::optional<GemminiMatmulCost> gemmini;
    if (profile.gemmini_matmul && !steps.empty()) {
      gemmini.emplace(*profile.gemmini_matmul);
      result.kernel_overhead = profile.gemmini_matmul->kernel;
      result.cycles = result.kernel_overhead;
    }
    for (const auto& step : steps) {
      auto& item = result.instructions[step.instruction.name];
      Integer cycles = estimate_instruction(profile, step);
      if (gemmini) cycles += gemmini->estimate_extra(step);
      ++item.count;
      item.cycles += cycles;
      result.cycles += cycles;
    }
    return result;
  } catch (const std::invalid_argument& error) {
    throw std::invalid_argument(profile.path.string() + ": " + error.what());
  }
}

}  // namespace tisa::schedule
