#include "src/targets/gemmini/gemmini.h"

#include <algorithm>
#include <array>
#include <limits>
#include <sstream>
#include <stdexcept>

#include "src/core/matmul.h"
#include "src/frontends/tisa/lower.h"

namespace tisa::codegen {
namespace {

constexpr unsigned kCustom3 = 0x7b;
constexpr unsigned kT0 = 5;
constexpr unsigned kT1 = 6;
constexpr std::array<unsigned, 3> kAddresses{0x1000, 0x1010, 0x2000};
constexpr std::array<const char*, 3> kRegisters{"a0", "a1", "a2"};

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

GemminiKernel generate_gemmini_kernel(const ValidatedProgram& isa,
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
        "Gemmini template supports one 2x2 output tile, up to two reduction "
        "tiles, and at most one transposed input");
  }
  const auto k_tiles = (k + 1) / 2;
  GemminiKernel kernel{
      {
          {"config_ex", {1, transpose_a, transpose_b}},
          {"config_mvin", {a_shape[1], 0}},
          {"config_mvin", {b_shape[1], 1}},
          {"config_mvout", {4 * n}},
          {"loop_ws_config_bounds",
           {1, 1, k_tiles, 2 - m, 2 - n, 2 * k_tiles - k}},
          {"loop_ws_config_addrs_ab", {Buffer::kA, Buffer::kB}},
          {"loop_ws_config_addrs_dc", {0, Buffer::kC}},
          {"loop_ws_config_strides_ab", {a_shape[1], b_shape[1]}},
          {"loop_ws_config_strides_dc", {0, n}},
          {"loop_ws", {0, transpose_a, transpose_b}},
      },
      {}};
  for (const auto& command : kernel.commands) {
    if (kernel.transitions.count(command.instruction) == 0) {
      kernel.transitions.emplace(command.instruction,
                                 lower_instruction(isa, command.instruction));
    }
  }
  const core::Storage zeros{
      {workload.inputs[0], std::vector<std::int32_t>(a_shape[0] * a_shape[1])},
      {workload.inputs[1], std::vector<std::int32_t>(b_shape[0] * b_shape[1])},
  };
  if (simulate_gemmini(isa, kernel, workload, zeros) !=
      core::evaluate(workload, zeros)) {
    throw std::invalid_argument(
        "Gemmini template does not implement the workload on zero inputs");
  }
  return kernel;
}

std::string emit_gemmini_assembly(const ValidatedProgram& isa,
                                  const GemminiKernel& kernel) {
  std::ostringstream out;
  out << ".text\n.p2align 2\n.globl tisa_matmul\n"
      << ".type tisa_matmul, @function\ntisa_matmul:\n  fence\n";
  for (const auto& command : kernel.commands) {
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
  out << "  fence\n  ret\n.size tisa_matmul, .-tisa_matmul\n"
      << ".section .note.GNU-stack,\"\",@progbits\n";
  return out.str();
}

std::vector<std::int32_t> simulate_gemmini(const ValidatedProgram& isa,
                                           const GemminiKernel& kernel,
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
             host_inputs, kAddresses[1] - kAddresses[0]);
  std::fill(host_output.begin(), host_output.end(), 0x12345678);
  const auto original_inputs = host_inputs;
  auto lowered_state = state;
  for (const auto& command : kernel.commands) {
    auto decoded =
        decode(isa, encode(isa, command.instruction, bind(command, true)));
    const auto result =
        execute(isa, decoded.instruction, decoded.operands, state);
    if (!result) {
      throw std::invalid_argument(command.instruction + ": " + result.message);
    }
    core::execute(kernel.transitions.at(decoded.instruction), decoded.operands,
                  lowered_state);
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
