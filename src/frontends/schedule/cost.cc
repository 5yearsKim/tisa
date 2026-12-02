#include "src/frontends/schedule/cost.h"

#include <algorithm>
#include <stdexcept>

namespace tisa::schedule {
namespace {

Integer transfer_cycles(const Memory& memory, core::Span span,
                        core::Element element, bool write) {
  if (!memory.bandwidth || span.rows == 0 || span.cols == 0) {
    return 0;
  }
  Integer requests = span.rows;
  Integer bytes = Integer(span.cols) * (element == core::Element::kI8 ? 1 : 4);
  if (memory.merge_contiguous && span.stride == span.cols) {
    bytes *= requests;
    requests = 1;
  }
  const auto& latency = write ? *memory.write_latency : *memory.read_latency;
  return requests *
         (latency + (bytes + *memory.bandwidth - 1) / *memory.bandwidth);
}

bool is_variable(const core::Value& value, std::size_t id) {
  const auto* var = std::get_if<core::Variable>(&value->node);
  return var && var->id == id;
}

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
    CostEstimate result;
    result.hardware = profile.name;
    for (const auto& step : steps) {
      auto& item = result.instructions[step.instruction.name];
      const auto cycles = estimate_instruction(profile, step);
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
