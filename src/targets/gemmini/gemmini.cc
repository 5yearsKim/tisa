#include "src/targets/gemmini/gemmini.h"

#include <algorithm>
#include <array>
#include <limits>
#include <sstream>
#include <stdexcept>

#include "src/core/matmul.h"
#include "src/frontends/tisa/lower.h"
#include "src/synthesis/synthesize.h"

namespace tisa::codegen {
namespace {

constexpr unsigned kCustom3 = 0x7b;
constexpr unsigned kT0 = 5;
constexpr unsigned kT1 = 6;
constexpr std::size_t kSearchBudget = 8192;
constexpr std::array<unsigned, 3> kAddresses{0x1000, 0x1010, 0x2000};
constexpr std::size_t kBOffset = kAddresses[1] - kAddresses[0];
constexpr std::array<const char*, 3> kRegisters{"a0", "a1", "a2"};
constexpr std::array<const char*, 3> kEndRegisters{"t0", "t1", "t2"};

std::size_t get_buffer_index(Buffer buffer) {
  return static_cast<std::size_t>(buffer);
}

std::vector<Integer> bind(const Command& command, bool simulation) {
  std::vector<Integer> result;
  for (const auto& operand : command.operands) {
    if (const auto* constant = std::get_if<Integer>(&operand)) {
      result.push_back(*constant);
    } else {
      result.push_back(simulation ? kAddresses.at(get_buffer_index(
                                        std::get<Buffer>(operand)))
                                  : 0);
    }
  }
  return result;
}

void emit_register_load(std::ostream& out, const char* reg, std::uint64_t value,
                        const std::optional<Buffer>& buffer) {
  if (buffer) {
    out << "  mv " << reg << ", " << kRegisters.at(get_buffer_index(*buffer))
        << '\n';
  } else {
    out << "  li " << reg << ", 0x" << std::hex << value << std::dec << '\n';
  }
}

void emit_buffer_checks(std::ostream& out, const BufferSizes& sizes) {
  for (std::size_t i = 0; i < sizes.size(); ++i) {
    const auto* start = kRegisters[i];
    const auto* end = kEndRegisters[i];
    if (sizes[i] == 0) {
      throw std::invalid_argument("Gemmini buffers must be nonempty");
    }
    out << "  beqz " << start << ", .Lmatmul_return\n"
        << "  li t3, " << sizes[i] << '\n'
        << "  add " << end << ", " << start << ", t3\n"
        << "  bltu " << end << ", " << start << ", .Lmatmul_return\n";
  }
  out << "  andi t3, a2, 3\n  bnez t3, .Lmatmul_return\n";
  for (std::size_t i = 0; i < sizes.size(); ++i) {
    for (std::size_t j = i + 1; j < sizes.size(); ++j) {
      out << "  bgeu " << kRegisters[i] << ", " << kEndRegisters[j] << ", 1f\n"
          << "  bltu " << kRegisters[j] << ", " << kEndRegisters[i]
          << ", .Lmatmul_return\n1:\n";
    }
  }
}

void check_profile(const ValidatedProgram& isa) {
  const auto& banks = isa.program().banks;
  for (const auto* name : {"spad", "acc", "dram_i8", "dram_i32"}) {
    const auto found =
        std::find_if(banks.begin(), banks.end(),
                     [&](const Bank& bank) { return bank.name == name; });
    if (found == banks.end() || !found->type.tile ||
        *found->type.tile != TileShape{2, 2}) {
      throw std::invalid_argument("expected the Gemmini 2x2 tile profile");
    }
  }
}

void copy_input(const std::vector<std::int32_t>& input, core::TensorType type,
                std::vector<std::int32_t>& host, std::size_t offset) {
  const auto [rows, cols] = type.shape;
  if (rows == 0 || cols == 0 || cols > host.size() / rows ||
      input.size() != rows * cols || offset > host.size() ||
      input.size() > host.size() - offset) {
    throw std::invalid_argument(
        "input buffer has the wrong size for Gemmini simulation");
  }
  std::copy(input.begin(), input.end(), host.begin() + offset);
}

}  // namespace

BufferSizes gemmini_buffer_sizes(const core::Workload& workload) {
  const auto [a_rows, a_cols] = workload.input_types[0].shape;
  const auto [b_rows, b_cols] = workload.input_types[1].shape;
  const auto [m, n] = workload.output_type.shape;
  return {a_rows * a_cols, b_rows * b_cols, sizeof(std::int32_t) * m * n};
}

std::vector<Command> synthesize_gemmini_matmul(const ValidatedProgram& isa,
                                               const core::Workload& workload) {
  check_profile(isa);
  const auto axes = core::match_signed_matmul(workload);
  const auto [m, n] = workload.output_type.shape;
  const auto& a_shape = workload.input_types[0].shape;
  const auto& b_shape = workload.input_types[1].shape;
  const auto k = a_shape[axes[0]];
  const unsigned transpose_a = axes[0] == 0;
  const unsigned transpose_b = axes[1] == 1;
  if (m > 2 || n > 2 || k > 4 || transpose_a + transpose_b > 1) {
    throw std::invalid_argument(
        "synthesis does not support this Gemmini workload. Expected one 2x2 "
        "output tile, up to two reduction tiles, and at most one transposed "
        "input");
  }
  const auto k_tiles = (k + 1) / 2;
  const SynthesisGoal goal{
      {{workload.inputs[0], {"dram_i8", 0, workload.input_types[0]}},
       {workload.inputs[1], {"dram_i8", kBOffset, workload.input_types[1]}}},
      {"dram_i32", 0, workload.output_type},
      workload.body,
      std::set<std::string>{"dram_i8", "dram_i32"}};
  // Tile geometry and dense strides specify a proposed configuration for the
  // terminal search. ISA effects determine how to establish it.
  std::map<StateLocation, Argument> configuration{
      {{"weight_stationary", 0}, 1},
      {{"transpose_a", 0}, transpose_a},
      {{"transpose_b", 0}, transpose_b},
      {{"loop_i", 0}, 1},
      {{"loop_j", 0}, 1},
      {{"loop_k", 0}, k_tiles},
      {{"loop_pad_i", 0}, 2 - m},
      {{"loop_pad_j", 0}, 2 - n},
      {{"loop_pad_k", 0}, 2 * k_tiles - k},
      {{"loop_a", 0}, Buffer::kA},
      {{"loop_b", 0}, Buffer::kB},
      {{"loop_d", 0}, 0},
      {{"loop_c", 0}, Buffer::kC},
      {{"loop_a_stride", 0}, a_shape[1]},
      {{"loop_b_stride", 0}, b_shape[1]},
      {{"loop_d_stride", 0}, 0},
      {{"loop_c_stride", 0}, n},
      {{"load_stride", 0}, a_shape[1]},
      {{"load_stride", 1}, b_shape[1]},
      {{"load_stride", 2}, 0},
      {{"store_stride", 0}, sizeof(std::int32_t) * n},
  };
  const StagedSearch search{{{Buffer::kA, kAddresses[0]},
                             {Buffer::kB, kAddresses[1]},
                             {Buffer::kC, kAddresses[2]}},
                            std::move(configuration),
                            {0, 1, 2},
                            kSearchBudget};
  std::vector<core::Transition> instructions;
  for (const auto& instruction : isa.program().instructions) {
    if (!instruction.encoding) {
      continue;
    }
    try {
      auto transition = lower_instruction(isa, instruction.name);
      for (const auto& field : instruction.encoding->fields) {
        const auto* operand = std::get_if<std::string>(&field.value);
        if (!operand) {
          continue;
        }
        const auto declaration = std::find_if(
            instruction.operands.begin(), instruction.operands.end(),
            [&](const Operand& parameter) {
              return parameter.name == *operand;
            });
        auto& width = transition.operand_widths.at(
            std::distance(instruction.operands.begin(), declaration));
        width = std::min<std::size_t>(width, field.end - field.begin);
      }
      instructions.push_back(std::move(transition));
    } catch (const std::invalid_argument&) {
      // The search can only consider instructions expressible in Core.
    }
  }
  auto commands = synthesize_staged(instructions, goal, search);
  if (!commands) {
    throw std::invalid_argument(
        "synthesis found no proved Gemmini command sequence for this workload");
  }
  return std::move(*commands);
}

std::string emit_gemmini_assembly(const ValidatedProgram& isa,
                                  const std::vector<Command>& commands,
                                  std::optional<BufferSizes> buffer_sizes) {
  std::ostringstream out;
  out << ".text\n.p2align 2\n.globl tisa_matmul\n"
      << ".type tisa_matmul, @function\ntisa_matmul:\n";
  if (buffer_sizes) {
    emit_buffer_checks(out, *buffer_sizes);
  }
  out << "  fence\n";
  for (const auto& command : commands) {
    const auto operands = bind(command, false);
    const auto encoded = encode(isa, command.instruction, operands);
    std::optional<Buffer> rs1;
    std::optional<Buffer> rs2;
    for (std::size_t i = 0; i < command.operands.size(); ++i) {
      const auto* buffer = std::get_if<Buffer>(&command.operands[i]);
      if (!buffer) {
        continue;
      }
      auto probe = operands;
      constexpr auto kAllBits = std::numeric_limits<std::uint64_t>::max();
      probe[i] = kAllBits;
      const auto patched = encode(isa, command.instruction, probe);
      if (!rs1 && encoded.rs1 == 0 && patched.rs1 == kAllBits &&
          patched.rs2 == encoded.rs2) {
        rs1 = *buffer;
      } else if (!rs2 && encoded.rs2 == 0 && patched.rs2 == kAllBits &&
                 patched.rs1 == encoded.rs1) {
        rs2 = *buffer;
      } else {
        throw std::invalid_argument(
            "buffer address must occupy a full RoCC source register");
      }
    }
    emit_register_load(out, "t0", encoded.rs1, rs1);
    emit_register_load(out, "t1", encoded.rs2, rs2);
    out << "  .word 0x" << std::hex
        << encoded.encode_instruction_word(kCustom3, kT0, kT1) << std::dec
        << "  # " << command.instruction << '\n';
  }
  out << "  fence\n";
  if (buffer_sizes) {
    out << ".Lmatmul_return:\n";
  }
  out << "  ret\n.size tisa_matmul, .-tisa_matmul\n"
      << ".section .note.GNU-stack,\"\",@progbits\n";
  return out.str();
}

std::vector<std::int32_t> simulate_gemmini(const ValidatedProgram& isa,
                                           const std::vector<Command>& commands,
                                           const core::Workload& workload,
                                           const core::Storage& inputs) {
  State state;
  for (const auto& bank : isa.program().banks) {
    state[bank.name].resize(bank.size * bank.elements_per_slot());
  }
  state.at("preload_row").at(0) = -1;
  state.at("output_c").at(0) = -1;
  auto& host_inputs = state.at("dram_i8");
  auto& host_output = state.at("dram_i32");
  copy_input(inputs.at(workload.inputs[0]), workload.input_types[0],
             host_inputs, 0);
  copy_input(inputs.at(workload.inputs[1]), workload.input_types[1],
             host_inputs, kBOffset);
  std::fill(host_output.begin(), host_output.end(), 0x12345678);
  const auto original_inputs = host_inputs;
  auto lowered_state = state;
  std::map<std::string, core::Transition> transitions;
  for (const auto& command : commands) {
    auto decoded =
        decode(isa, encode(isa, command.instruction, bind(command, true)));
    const auto result =
        execute(isa, decoded.instruction, decoded.operands, state);
    if (!result) {
      throw std::invalid_argument(command.instruction + ": " + result.message);
    }
    auto transition = transitions.find(decoded.instruction);
    if (transition == transitions.end()) {
      transition = transitions
                       .emplace(decoded.instruction,
                                lower_instruction(isa, decoded.instruction))
                       .first;
    }
    core::execute(transition->second, decoded.operands, lowered_state);
    if (lowered_state != state) {
      throw std::invalid_argument(command.instruction +
                                  ": Core and TISA state differ");
    }
  }
  const auto [m, n] = workload.output_type.shape;
  if (m == 0 || n == 0 || n > host_output.size() / m) {
    throw std::invalid_argument(
        "output buffer has the wrong size for Gemmini simulation");
  }
  const auto end = host_output.begin() + m * n;
  if (host_inputs != original_inputs ||
      !std::all_of(end, host_output.end(),
                   [](auto value) { return value == 0x12345678; })) {
    throw std::invalid_argument(
        "generated kernel modified memory outside the output buffer");
  }
  return {host_output.begin(), end};
}

}  // namespace tisa::codegen
