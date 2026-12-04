#include "src/targets/gemmini/gemmini.h"

#include <algorithm>
#include <array>
#include <limits>
#include <sstream>
#include <stdexcept>

#include "src/frontends/tisa/lower.h"

namespace tisa::codegen {
namespace {

constexpr unsigned kCustom3 = 0x7b;
constexpr unsigned kT0 = 5;
constexpr unsigned kT1 = 6;
constexpr std::array<unsigned, 3> kAddresses{0x1000, 0x1010, 0x2000};
constexpr std::size_t kBOffset = kAddresses[1] - kAddresses[0];
constexpr std::array<const char*, 4> kRegisters{"a0", "a1", "a2", "a3"};
constexpr std::array<const char*, 4> kEndRegisters{"t0", "t1", "t2", "t4"};

std::size_t get_buffer_index(Buffer buffer) {
  return static_cast<std::size_t>(buffer);
}

std::vector<Integer> bind(const Command& command, bool simulation) {
  std::vector<Integer> result;
  for (const auto& operand : command.operands) {
    if (const auto* constant = std::get_if<Integer>(&operand)) {
      result.push_back(*constant);
    } else {
      const auto address = buffer_address(operand).value();
      result.push_back(simulation ? Integer(kAddresses.at(
                                        get_buffer_index(address.buffer))) +
                                        address.byte_offset
                                  : Integer(0));
    }
  }
  return result;
}

void emit_register_load(std::ostream& out, const char* reg, std::uint64_t value,
                        const std::optional<BufferAddress>& address) {
  if (!address) {
    out << "  li " << reg << ", 0x" << std::hex << value << std::dec << '\n';
    return;
  }
  const auto* base = kRegisters.at(get_buffer_index(address->buffer));
  if (address->byte_offset == 0) {
    out << "  mv " << reg << ", " << base << '\n';
  } else if (address->byte_offset <= 2047) {
    out << "  addi " << reg << ", " << base << ", " << address->byte_offset
        << '\n';
  } else {
    out << "  li t3, 0x" << std::hex << address->byte_offset << std::dec
        << '\n';
    out << "  add " << reg << ", " << base << ", t3\n";
  }
}

void emit_buffer_checks(std::ostream& out, const BufferSizes& sizes) {
  const bool has_addend = sizes.back() != 0;
  const std::size_t count = has_addend ? sizes.size() : sizes.size() - 1;
  for (std::size_t i = 0; i < count; ++i) {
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
  if (has_addend) out << "  andi t3, a3, 3\n  bnez t3, .Lmatmul_return\n";
  for (std::size_t i = 0; i < count; ++i) {
    for (std::size_t j = i + 1; j < count; ++j) {
      out << "  bgeu " << kRegisters[i] << ", " << kEndRegisters[j] << ", 1f\n"
          << "  bltu " << kRegisters[j] << ", " << kEndRegisters[i]
          << ", .Lmatmul_return\n1:\n";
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

std::optional<std::uint64_t> gemmini_host_base(std::string_view bank) {
  if (bank == "dram_i8") return kAddresses[0];
  if (bank == "dram_i32") return kAddresses[2];
  return std::nullopt;
}

BufferSizes gemmini_buffer_sizes(const core::Workload& workload) {
  const auto [a_rows, a_cols] = workload.input_types[0].shape;
  const auto [b_rows, b_cols] = workload.input_types[1].shape;
  const auto [m, n] = workload.output_type.shape;
  return {a_rows * a_cols, b_rows * b_cols, sizeof(std::int32_t) * m * n};
}

std::string emit_gemmini_assembly(const ValidatedProgram& isa,
                                  const std::vector<Command>& commands,
                                  std::optional<BufferSizes> buffer_sizes,
                                  std::string_view symbol) {
  std::ostringstream out;
  if (symbol.empty()) {
    symbol = buffer_sizes && buffer_sizes->back() != 0 ? "tisa_matmul_add"
                                                       : "tisa_matmul";
  }
  out << ".text\n.p2align 2\n.globl " << symbol << "\n.type " << symbol
      << ", @function\n" << symbol << ":\n";
  if (buffer_sizes) {
    emit_buffer_checks(out, *buffer_sizes);
  }
  out << "  fence\n";
  for (const auto& command : commands) {
    const auto operands = bind(command, false);
    const auto encoded = encode(isa, command.instruction, operands);
    std::optional<BufferAddress> rs1;
    std::optional<BufferAddress> rs2;
    for (std::size_t i = 0; i < command.operands.size(); ++i) {
      const auto buffer = buffer_address(command.operands[i]);
      if (!buffer) {
        continue;
      }
      if (buffer->buffer == Buffer::kD &&
          (!buffer_sizes || buffer_sizes->back() == 0)) {
        throw std::invalid_argument("Gemmini addend requires a fourth buffer");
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
  out << "  ret\n.size " << symbol << ", .-" << symbol << '\n'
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
