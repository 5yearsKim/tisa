#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/codegen/gemmini.h"
#include "src/core/matmul.h"
#include "src/frontends/tisa/lower.h"
#include "src/parser/parser.h"

namespace {

using tisa::core::Element;
using tisa::core::TensorType;

void Check(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void TestSample(const tisa::ValidatedProgram& isa) {
  const auto zero = tisa::LowerInstruction(isa, "zero");
  const auto mma = tisa::LowerInstruction(isa, "mma");
  const auto copy = tisa::LowerInstruction(isa, "slice_copy");
  const auto max = std::numeric_limits<std::int32_t>::max();
  tisa::State state{{"spad", {1, 2, -3, 4, 1, -1, 0, 1}},
                    {"acc", {42, 42, 42, 42, max, max, max, max}},
                    {"buf", {10, 20, 30, 40, 50, 60}}};
  auto reference = state;
  const auto run = [&](const tisa::core::Transition& transition,
                       const std::vector<tisa::Integer>& operands) {
    tisa::core::Execute(transition, operands, state);
    const auto result =
        tisa::Execute(isa, transition.name, operands, reference);
    Check(static_cast<bool>(result), result.message);
    Check(state == reference, "Core and TISA differ for " + transition.name);
  };
  run(zero, {0});
  Check(state.at("acc") ==
            std::vector<std::int32_t>{0, 0, 0, 0, max, max, max, max},
        "zero must preserve the other accumulator tile");
  run(mma, {0, 0, 1});
  const auto tile = tisa::core::SignedMatmul(
      "tile",
      {TensorType{Element::kI8, {2, 2}}, TensorType{Element::kI8, {2, 2}}},
      {1, 0});
  const auto value =
      tisa::core::Evaluate(tile, {{"a", {1, 2, -3, 4}}, {"b", {1, -1, 0, 1}}});
  Check(value == std::vector<std::int32_t>{1, 1, -3, 7},
        "incorrect reference matmul result");
  Check(std::vector<std::int32_t>(state.at("acc").begin(),
                                  state.at("acc").begin() + 4) == value,
        "zero followed by mma must implement matmul");

  run(mma, {1, 0, 1});
  Check(state.at("acc")[4] == std::numeric_limits<std::int32_t>::min(),
        "Core mma did not wrap i32 overflow");
  run(copy, {1, 0, 4});
  Check(state.at("buf") == std::vector<std::int32_t>{10, 10, 20, 30, 40, 60},
        "overlapping copy must read the pre-state");

  bool rejected = false;
  try {
    tisa::core::Execute(mma, {2, 0, 1}, state);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  Check(rejected && state == reference,
        "invalid Core instruction modified state");
}

void TestGemmini(const tisa::ValidatedProgram& isa) {
  const auto workload = tisa::core::SignedMatmul(
      "matmul",
      {TensorType{Element::kI8, {2, 4}}, TensorType{Element::kI8, {4, 2}}},
      {1, 0});
  const tisa::core::Storage inputs{{"a", {1, 2, 3, 4, -1, 0, 1, 2}},
                                   {"b", {1, 0, 0, 1, 2, 1, 1, -1}}};
  const std::vector<std::int32_t> expected{11, 1, 3, -1};
  Check(tisa::core::Evaluate(workload, inputs) == expected,
        "Core returned the wrong matrix");
  const auto kernel = tisa::codegen::GenerateGemmini(isa, workload);
  Check(
      tisa::codegen::SimulateGemmini(isa, kernel, workload, inputs) == expected,
      "generated kernel did not combine both reduction tiles");
  const auto assembly = tisa::codegen::EmitGemminiAssembly(isa, kernel);
  Check(
      assembly.find("mv t0, a0") != std::string::npos &&
          assembly.find("mv t1, a1") != std::string::npos &&
          assembly.find("mv t1, a2") != std::string::npos &&
          assembly.find("fence\n  ret") != std::string::npos,
      "generated kernel must bind caller addresses and fence before returning");

  const auto transposed = tisa::core::SignedMatmul(
      "transposed",
      {TensorType{Element::kI8, {2, 3}}, TensorType{Element::kI8, {1, 3}}},
      {1, 1});
  const tisa::core::Storage transposed_inputs{{"a", {1, 2, 3, -1, 0, 1}},
                                              {"b", {2, 1, -1}}};
  const std::vector<std::int32_t> partial_expected{1, -3};
  Check(tisa::core::Evaluate(transposed, transposed_inputs) == partial_expected,
        "Core used the wrong contraction axes with transposed input");
  const auto partial_kernel = tisa::codegen::GenerateGemmini(isa, transposed);
  Check(tisa::codegen::SimulateGemmini(isa, partial_kernel, transposed,
                                       transposed_inputs) == partial_expected,
        "generated kernel returned the wrong cropped result with transposed "
        "input");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    Check(argc == 3, "expected sample and Gemmini ISA paths");
    TestSample(tisa::Validate(tisa::LoadProgram(argv[1])));
    TestGemmini(tisa::Validate(tisa::LoadProgram(argv[2])));
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
