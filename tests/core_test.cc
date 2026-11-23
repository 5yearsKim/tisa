#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/core/matmul.h"
#include "src/frontends/tisa/lower.h"
#include "src/parser/parser.h"
#include "src/synthesis/synthesize.h"
#include "src/targets/gemmini/gemmini.h"
#include "src/workloads/matmul_goal.h"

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
                    {"buf", {10, 20, 30, 40, 50, 60}}};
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
}

std::vector<tisa::core::Transition> lower_instructions(
    const tisa::ValidatedProgram& isa) {
  std::vector<tisa::core::Transition> instructions;
  for (const auto& instruction : isa.program().instructions) {
    instructions.push_back(tisa::lower_instruction(isa, instruction.name));
  }
  return instructions;
}

void check_sequence(const std::optional<std::vector<codegen::Command>>& result,
                    const std::vector<codegen::Command>& expected) {
  check(result && result->size() == expected.size(),
        "synthesis returned an unexpected sequence length");
  for (std::size_t i = 0; i < expected.size(); ++i) {
    check((*result)[i].instruction == expected[i].instruction &&
              (*result)[i].operands == expected[i].operands,
          "synthesis selected an unexpected instruction or operand");
  }
}

void test_matmul_synthesis(const tisa::ValidatedProgram& sample) {
  const codegen::TensorBinding a{"spad", 0, {Element::kI8, {2, 2}}};
  const codegen::TensorBinding b{"spad", 4, {Element::kI8, {2, 2}}};
  const codegen::TensorBinding c{"acc", 0, {Element::kI32, {2, 2}}};
  const auto multiply = codegen::make_matmul_goal(a, b, c, false);
  const auto accumulate = codegen::make_matmul_goal(a, b, c, true);
  const auto search = [](const tisa::ValidatedProgram& isa,
                         const codegen::SynthesisGoal& goal) {
    return codegen::synthesize(lower_instructions(isa), goal, {0, 1});
  };

  check_sequence(search(sample, multiply), {{"zero", {0}}, {"mma", {0, 0, 1}}});
  const auto sum = search(sample, accumulate);
  check_sequence(sum, {{"mma", {0, 0, 1}}});
  tisa::State state{
      {"spad", {1, 2, -3, 4, 1, -1, 0, 1}},
      {"acc", {std::numeric_limits<std::int32_t>::max(), 2, 3, 4, 5, 6, 7, 8}},
      {"buf", {1, 2, 3, 4, 5, 6}}};
  auto expected_state = state;
  expected_state.at("acc") = {
      std::numeric_limits<std::int32_t>::min(), 3, 0, 11, 5, 6, 7, 8};
  const auto& call = sum->front();
  std::vector<tisa::Integer> operands;
  for (const auto& operand : call.operands) {
    operands.push_back(std::get<tisa::Integer>(operand));
  }
  const auto executed =
      tisa::execute(sample, call.instruction, operands, state);
  check(executed && state == expected_state,
        "the synthesized accumulation failed with signed overflow");

  const std::string renamed = R"(
    state {
      spad: Tile<i8, 2, 2>[2]
      acc: Tile<i32, 2, 2>[2]
      flag: i8
    }

    instruction clear_tile(d: u32) {
      requires d < 2
      reads none
      writes $acc[d]
      ensures $acc'[d] = [[0, 0], [0, 0]]
    }

    instruction product(l: u32, r: u32, d: u32) {
      requires d < 2 && l < 2 && r < 2
      reads $spad[l], $spad[r], $acc[d]
      writes $acc[d]
      ensures $acc'[d] = wrap_i32($acc[d] + matmul_int($spad[l], $spad[r]))
    }
  )";
  const auto renamed_isa = tisa::validate(tisa::parse(renamed));
  check_sequence(search(renamed_isa, multiply),
                 {{"clear_tile", {0}}, {"product", {0, 1, 0}}});
  check_sequence(search(renamed_isa, accumulate), {{"product", {0, 1, 0}}});

  const auto replace = [](std::string& source, const std::string& from,
                          const std::string& to) {
    const auto offset = source.find(from);
    check(offset != std::string::npos, "missing synthesis test fixture text");
    source.replace(offset, from.size(), to);
  };
  auto overwrite = renamed;
  replace(overwrite, "$spad[r], $acc[d]", "$spad[r]");
  replace(overwrite, "wrap_i32($acc[d] + matmul_int($spad[l], $spad[r]))",
          "matmul_int($spad[l], $spad[r])");
  check_sequence(search(tisa::validate(tisa::parse(overwrite)), multiply),
                 {{"product", {0, 1, 0}}});

  auto guarded = overwrite;
  replace(guarded, "r < 2", "r < 2 && $flag <= 126");
  replace(guarded, "$spad[l], $spad[r]", "$spad[l], $spad[r], $flag");
  check(!search(tisa::validate(tisa::parse(guarded)), multiply),
        "an instruction that fails for some initial states was accepted");

  auto clobber = overwrite;
  replace(clobber, "writes $acc[d]\n      ensures $acc'[d] = matmul_int",
          "writes $acc[d], $flag\n      ensures $flag' = scalar(0)\n"
          "      ensures $acc'[d] = matmul_int");
  check(!search(tisa::validate(tisa::parse(clobber)), multiply),
        "an instruction that clobbers live state was accepted");
}

void test_staged_synthesis() {
  const auto isa = tisa::validate(tisa::parse(R"(
    state {
      x: i8
      y: i8
      input: i8
      output: i8
    }
    instruction set_x() {
      requires 0 == 0
      reads none
      writes $x
      ensures $x' = scalar(1)
    }
    instruction set_y() {
      requires 0 == 0
      reads none
      writes $x, $y
      ensures $x' = scalar(0)
      ensures $y' = scalar(1)
    }
    instruction publish() {
      requires $x == 1 && $y == 1
      reads $x, $y, $input
      writes $output
      ensures $output' = $input
    }
  )"));
  const TensorType scalar{Element::kI8, {1, 1}};
  const codegen::SynthesisGoal goal{
      {{"input", {"input", 0, scalar}}},
      {"output", 0, scalar},
      tisa::core::load("input", tisa::core::make_constant(0)),
      std::set<std::string>{"input"}};
  const auto instructions = lower_instructions(isa);
  codegen::StagedSearch search{{}, {{{"x", 0}, 1}, {{"y", 0}, 1}}, {}, 32};
  check_sequence(codegen::synthesize_staged(instructions, goal, search),
                 {{"set_y", {}}, {"set_x", {}}, {"publish", {}}});

  search.budget = 1;
  bool exhausted = false;
  try {
    codegen::synthesize_staged(instructions, goal, search);
  } catch (const std::invalid_argument& error) {
    exhausted =
        std::string(error.what()) == "synthesis search budget exhausted";
  }
  check(exhausted, "the staged search did not report budget exhaustion");
}

void test_gemmini_stride_assembly(const tisa::ValidatedProgram& isa) {
  // The reference transition expresses workloads/gemmini_strides.json.
  auto ab = tisa::lower_instruction(isa, "loop_ws_config_strides_ab");
  auto dc = tisa::lower_instruction(isa, "loop_ws_config_strides_dc");
  auto goal = ab;
  goal.effects.insert(goal.effects.end(), dc.effects.begin(), dc.effects.end());
  const auto result = codegen::synthesize({ab, dc}, goal, {4, 4}, {4});
  check_sequence(result, {{"loop_ws_config_strides_ab", {4, 4}},
                          {"loop_ws_config_strides_dc", {4, 4}}});
  const auto assembly = codegen::emit_gemmini_assembly(isa, *result);
  const auto first = assembly.find(
      "li t0, 0x4\n  li t1, 0x4\n  .word 0x1862b07b  # "
      "loop_ws_config_strides_ab");
  const auto second = assembly.find(
      "li t0, 0x4\n  li t1, 0x4\n  .word 0x1a62b07b  # "
      "loop_ws_config_strides_dc");
  check(first != std::string::npos && second != std::string::npos &&
            first < second,
        "the emitter did not encode the proved stride setup in order");
}

void test_gemmini(const tisa::ValidatedProgram& isa) {
  const auto workload = tisa::core::make_signed_matmul(
      "matmul",
      {TensorType{Element::kI8, {2, 4}}, TensorType{Element::kI8, {4, 2}}},
      {1, 0});
  const tisa::core::Storage inputs{{"a", {1, 2, 3, 4, -1, 0, 1, 2}},
                                   {"b", {1, 0, 0, 1, 2, 1, 1, -1}}};
  const std::vector<std::int32_t> expected{11, 1, 3, -1};
  check(tisa::core::evaluate(workload, inputs) == expected,
        "Core returned the wrong matrix");
  const auto commands = codegen::synthesize_gemmini_matmul(isa, workload);
  check(codegen::simulate_gemmini(isa, commands, workload, inputs) == expected,
        "synthesized commands did not combine both reduction tiles");
  const auto assembly = codegen::emit_gemmini_assembly(
      isa, commands, codegen::gemmini_buffer_sizes(workload));
  check(
      assembly.find("mv t0, a0") != std::string::npos &&
          assembly.find("mv t1, a1") != std::string::npos &&
          assembly.find("mv t1, a2") != std::string::npos &&
          assembly.find("fence\n.Lmatmul_return:\n  ret") != std::string::npos,
      "generated kernel must bind caller addresses and fence before returning");

  const auto transposed = tisa::core::make_signed_matmul(
      "transposed",
      {TensorType{Element::kI8, {2, 3}}, TensorType{Element::kI8, {1, 3}}},
      {1, 1});
  const tisa::core::Storage transposed_inputs{{"a", {1, 2, 3, -1, 0, 1}},
                                              {"b", {2, 1, -1}}};
  const std::vector<std::int32_t> partial_expected{1, -3};
  check(tisa::core::evaluate(transposed, transposed_inputs) == partial_expected,
        "Core used the wrong contraction axes with transposed input");

  auto renamed = isa.program();
  for (auto& instruction : renamed.instructions) {
    if (instruction.name == "loop_ws_config_bounds") {
      instruction.name = "setup_bounds";
    } else if (instruction.name == "loop_ws") {
      instruction.name = "launch_matmul";
    }
  }
  const auto renamed_isa = tisa::validate(std::move(renamed));
  const auto partial_commands =
      codegen::synthesize_gemmini_matmul(renamed_isa, transposed);
  check(codegen::simulate_gemmini(renamed_isa, partial_commands, transposed,
                                  transposed_inputs) == partial_expected,
        "generated kernel returned the wrong cropped result with transposed "
        "input");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    check(argc == 3, "expected sample and Gemmini ISA paths");
    const auto sample = tisa::validate(tisa::load_program(argv[1]));
    test_sample(sample);
    test_matmul_synthesis(sample);
    test_staged_synthesis();
    const auto gemmini = tisa::validate(tisa::load_program(argv[2]));
    test_gemmini_stride_assembly(gemmini);
    test_gemmini(gemmini);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
