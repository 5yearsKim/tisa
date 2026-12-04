#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/matmul.h"
#include "src/frontends/schedule/check.h"
#include "src/frontends/tisa/lower.h"
#include "src/parser/parser.h"
#include "src/targets/gemmini/gemmini.h"

namespace {

using tisa::core::Element;
using tisa::core::TensorType;
namespace codegen = tisa::codegen;

void check(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void test_sample(const tisa::ValidatedProgram& isa) {
  const auto zero = tisa::lower_instruction(isa, "zero");
  const auto mma = tisa::lower_instruction(isa, "mma");
  const auto copy = tisa::lower_instruction(isa, "slice_copy");
  const auto max = std::numeric_limits<std::int32_t>::max();
  tisa::State state{{"spad", {1, 2, -3, 4, 1, -1, 0, 1}},
                    {"acc", {42, 42, 42, 42, max, max, max, max}},
                    {"buf", {10, 20, 30, 40, 50, 60}},
                    {"host_i8", std::vector<std::int32_t>(64)},
                    {"softmax_scratch", std::vector<std::int32_t>(4)},
                    {"host_i32", std::vector<std::int32_t>(64)}};
  auto reference = state;
  const auto run = [&](const tisa::core::Transition& transition,
                       const std::vector<tisa::Integer>& operands) {
    tisa::core::execute(transition, operands, state);
    const auto result =
        tisa::execute(isa, transition.name, operands, reference);
    check(static_cast<bool>(result), result.message);
    check(state == reference, "Core and TISA differ for " + transition.name);
  };
  run(zero, {0});
  check(state.at("acc") ==
            std::vector<std::int32_t>{0, 0, 0, 0, max, max, max, max},
        "zero must preserve the other accumulator tile");
  run(mma, {0, 0, 1});
  const auto tile = tisa::core::make_signed_matmul(
      "tile",
      {TensorType{Element::kI8, {2, 2}}, TensorType{Element::kI8, {2, 2}}},
      {1, 0});
  const auto value =
      tisa::core::evaluate(tile, {{"a", {1, 2, -3, 4}}, {"b", {1, -1, 0, 1}}});
  check(value == std::vector<std::int32_t>{1, 1, -3, 7},
        "incorrect reference matmul result");
  check(std::vector<std::int32_t>(state.at("acc").begin(),
                                  state.at("acc").begin() + 4) == value,
        "zero followed by mma must implement matmul");

  run(mma, {1, 0, 1});
  check(state.at("acc")[4] == std::numeric_limits<std::int32_t>::min(),
        "Core mma did not wrap i32 overflow");
  run(copy, {1, 0, 4});
  check(state.at("buf") == std::vector<std::int32_t>{10, 10, 20, 30, 40, 60},
        "overlapping copy must read the pre-state");

  bool rejected = false;
  try {
    tisa::core::execute(mma, {2, 0, 1}, state);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  check(rejected && state == reference,
        "invalid Core instruction modified state");

  state.at("host_i8")[63] = reference.at("host_i8")[63] = -7;
  run(tisa::lower_instruction(isa, "load"), {0, 63, 4, 1, 1});
  run(tisa::lower_instruction(isa, "store"), {1, 62, 3, 1, 2});
}

void test_gemmini_stride_assembly(const tisa::ValidatedProgram& isa) {
  const auto assembly = codegen::emit_gemmini_assembly(
      isa, {{"loop_ws_config_strides_ab", {4, 4}},
            {"loop_ws_config_strides_dc", {4, 4}}});
  const auto first = assembly.find(
      "li t0, 0x4\n  li t1, 0x4\n  .word 0x1862b07b  # "
      "loop_ws_config_strides_ab");
  const auto second = assembly.find(
      "li t0, 0x4\n  li t1, 0x4\n  .word 0x1a62b07b  # "
      "loop_ws_config_strides_dc");
  check(first != std::string::npos && second != std::string::npos &&
            first < second,
        "the emitter did not encode the stride setup in order");
}

void test_gemmini(const tisa::ValidatedProgram& isa, const char* schedule) {
  const auto workload = tisa::core::make_signed_matmul(
      "matmul",
      {TensorType{Element::kI8, {2, 4}}, TensorType{Element::kI8, {4, 2}}},
      {1, 0});
  const tisa::core::Storage inputs{{"a", {1, 2, 3, 4, -1, 0, 1, 2}},
                                   {"b", {1, 0, 0, 1, 2, 1, 1, -1}}};
  const std::vector<std::int32_t> expected{11, 1, 3, -1};
  check(tisa::core::evaluate(workload, inputs) == expected,
        "Core returned the wrong matrix");
  const std::vector<codegen::Command> commands{
      {"config_ex", {1, 0, 0}},
      {"config_mvin", {4, 0}},
      {"config_mvin", {2, 1}},
      {"config_mvout", {8}},
      {"mvin2", {codegen::Buffer::kB, 8, 2, 2, 0}},
      {"mvin", {codegen::Buffer::kA, 0, 2, 2, 0}},
      {"matmul_preload", {8, 2, 2, 0x80000000, 2, 2}},
      {"matmul_compute_preloaded", {0, 2, 2, 0xffffffff, 2, 2}},
      {"mvin2", {codegen::BufferAddress{codegen::Buffer::kB, 4}, 10, 2, 2, 0}},
      {"mvin", {codegen::BufferAddress{codegen::Buffer::kA, 2}, 2, 2, 2, 0}},
      {"matmul_preload", {10, 2, 2, 0xc0000000, 2, 2}},
      {"matmul_compute_preloaded", {2, 2, 2, 0xffffffff, 2, 2}},
      {"mvout", {codegen::Buffer::kC, 0, 2, 2, 1, 1}},
  };
  check(codegen::simulate_gemmini(isa, commands, workload, inputs) == expected,
        "explicit commands did not combine both reduction tiles");
  const auto assembly = codegen::emit_gemmini_assembly(
      isa, commands, codegen::gemmini_buffer_sizes(workload));
  check(
      assembly.find("mv t0, a0") != std::string::npos &&
          assembly.find("mv t0, a1") != std::string::npos &&
          assembly.find("mv t0, a2") != std::string::npos &&
          assembly.find("fence\n.Lmatmul_return:\n  ret") != std::string::npos,
      "generated kernel must bind caller addresses and fence before returning");
  check(tisa::schedule::emit_gemmini_file(
            schedule, {{"M", 2}, {"K", 4}, {"N", 2}}, std::nullopt) == assembly,
        "schedule export differs from the reference Gemmini command sequence");

  const auto transposed = tisa::core::make_signed_matmul(
      "transposed",
      {TensorType{Element::kI8, {2, 3}}, TensorType{Element::kI8, {1, 3}}},
      {1, 1});
  const tisa::core::Storage transposed_inputs{{"a", {1, 2, 3, -1, 0, 1}},
                                              {"b", {2, 1, -1}}};
  const std::vector<std::int32_t> partial_expected{1, -3};
  check(tisa::core::evaluate(transposed, transposed_inputs) == partial_expected,
        "Core used the wrong contraction axes with transposed input");

  const std::vector<codegen::Command> partial_commands{
      {"config_ex", {1, 0, 1}},
      {"config_mvin", {3, 0}},
      {"config_mvin", {3, 1}},
      {"config_mvin", {0, 2}},
      {"config_mvout", {4}},
      {"loop_ws_config_bounds", {1, 1, 2, 0, 1, 1}},
      {"loop_ws_config_addrs_ab", {codegen::Buffer::kA, codegen::Buffer::kB}},
      {"loop_ws_config_addrs_dc", {0, codegen::Buffer::kC}},
      {"loop_ws_config_strides_ab", {3, 3}},
      {"loop_ws_config_strides_dc", {0, 1}},
      {"loop_ws", {0, 0, 1}},
  };
  check(codegen::simulate_gemmini(isa, partial_commands, transposed,
                                  transposed_inputs) == partial_expected,
        "generated kernel returned the wrong cropped result with transposed "
        "input");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    check(argc == 4, "expected sample ISA, Gemmini ISA, and schedule paths");
    const auto sample = tisa::validate(tisa::load_program(argv[1]));
    test_sample(sample);
    const auto gemmini = tisa::validate(tisa::load_program(argv[2]));
    test_gemmini_stride_assembly(gemmini);
    test_gemmini(gemmini, argv[3]);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
