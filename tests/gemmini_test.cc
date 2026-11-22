#include <algorithm>
#include <cstdint>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/parser.h"
#include "src/semantics.h"

namespace {

void Check(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void SetTile(tisa::State& state, const std::string& bank, std::size_t tile,
             std::initializer_list<std::int32_t> values) {
  std::copy(values.begin(), values.end(), state.at(bank).begin() + 4 * tile);
}

void TestGemmini(const tisa::ValidatedProgram& program) {
  tisa::State initial;
  for (const auto& bank : program.program().banks) {
    initial[bank.name].resize(bank.size * bank.ElementsPerSlot());
  }
  initial.at("preload_b")[0] = -1;
  initial.at("output_c")[0] = -1;
  SetTile(initial, "dram_i8", 0, {1, 2, -3, 4});
  SetTile(initial, "dram_i8", 1, {5, -6, 7, 8});
  SetTile(initial, "dram_i8", 2, {1, -2, 3, -4});
  SetTile(initial, "dram_i32", 0, {100, 100, 100, 100});
  SetTile(initial, "dram_i32", 1, {2147483640, -4, 7, -20});

  tisa::State state = initial;
  auto result =
      tisa::Execute(program, "matmul_compute_preloaded", {0, 0, 0}, state);
  Check(result.fault == tisa::Fault::kPrecondition && state == initial,
        "compute before preload must preserve state");

  const auto step = [&](const std::string& name,
                        std::vector<tisa::Integer> args) {
    const auto outcome = tisa::Execute(program, name, args, state);
    Check(static_cast<bool>(outcome), outcome.message);
  };
  step("mvin", {0, 4});
  step("mvin", {2, 6});
  step("mvin_acc", {0, 2});
  step("matmul_preload", {5, 2, 0});

  tisa::State expected = initial;
  SetTile(expected, "spad", 4, {1, 2, -3, 4});
  SetTile(expected, "spad", 6, {1, -2, 3, -4});
  SetTile(expected, "acc", 2, {100, 100, 100, 100});
  expected.at("preload_b")[0] = 5;
  expected.at("output_c")[0] = 2;
  Check(state == expected,
        "preload should save addresses without reading weights");

  step("mvin", {1, 5});
  step("matmul_compute_preloaded", {4, 6, 1});
  SetTile(expected, "spad", 5, {5, -6, 7, 8});
  SetTile(expected, "weights", 0, {5, -6, 7, 8});
  SetTile(expected, "acc", 2, {20, 8, 16, 46});
  expected.at("weights_ready")[0] = 1;
  Check(state == expected, "compute should load B and overwrite C with A*B+D");

  step("matmul_preload", {6, 2, 1});
  step("matmul_compute_accumulated", {4, 6, 0});
  step("mvout", {2, 3});
  step("mvout_spad", {4, 7});
  expected.at("preload_b")[0] = 6;
  expected.at("accumulate")[0] = 1;
  SetTile(expected, "acc", 2, {39, 18, 29, 96});
  SetTile(expected, "dram_i32", 3, {39, 18, 29, 96});
  SetTile(expected, "dram_i8", 7, {1, 2, -3, 4});
  Check(state == expected,
        "compute should reuse B, accumulate, and support readback");

  step("mvin_acc", {1, 3});
  step("matmul_preload", {5, 3, 1});
  step("matmul_compute_preloaded", {4, 0, 0});
  expected.at("preload_b")[0] = 5;
  expected.at("output_c")[0] = 3;
  SetTile(expected, "acc", 3, {-2147483637, 6, 20, 30});
  Check(state == expected, "accumulation should wrap at the i32 boundary");

  result = tisa::Execute(program, "matmul_preload", {0, 4, 0}, state);
  Check(result.fault == tisa::Fault::kPrecondition && state == expected,
        "invalid destinations must preserve state");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    Check(argc == 2, "expected the Gemmini instruction file");
    TestGemmini(tisa::Validate(tisa::LoadProgram(argv[1])));
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
