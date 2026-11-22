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

void RunEncoded(const tisa::ValidatedProgram& program, tisa::State& state,
                const std::string& name,
                const std::vector<tisa::Integer>& args) {
  const auto decoded = tisa::Decode(program, tisa::Encode(program, name, args));
  Check(decoded.instruction == name && decoded.operands == args,
        "encoded command did not round trip: " + name);
  const auto result =
      tisa::Execute(program, decoded.instruction, decoded.operands, state);
  Check(static_cast<bool>(result), result.message);
}

tisa::State EmptyState(const tisa::ValidatedProgram& program) {
  tisa::State initial;
  for (const auto& bank : program.program().banks) {
    initial[bank.name].resize(bank.size * bank.ElementsPerSlot());
  }
  initial.at("preload_row")[0] = -1;
  initial.at("output_c")[0] = -1;
  RunEncoded(program, initial, "config_mvin", {2});
  RunEncoded(program, initial, "config_mvout", {2});
  RunEncoded(program, initial, "config_ex", {1, 0, 0});
  return initial;
}

void TestPartialTransfers(const tisa::ValidatedProgram& program) {
  auto state = EmptyState(program);
  SetTile(state, "dram_i8", 0, {1, 2, 3, 4});
  SetTile(state, "dram_i8", 1, {5, 6, 7, 8});
  SetTile(state, "spad", 0, {9, 9, 9, 9});
  SetTile(state, "spad", 1, {8, 8, 8, 8});
  auto expected = state;

  auto result = tisa::Execute(program, "mvin", {0x1002, 1, 2, 1, 0}, state);
  Check(static_cast<bool>(result), result.message);
  SetTile(expected, "spad", 0, {9, 9, 3, 9});
  SetTile(expected, "spad", 1, {5, 8, 8, 8});
  Check(state == expected,
        "partial mvin must preserve neighboring rows and columns");

  result = tisa::Execute(program, "mvout", {0x1000, 1, 2, 1, 0, 0}, state);
  Check(static_cast<bool>(result), result.message);
  SetTile(expected, "dram_i8", 0, {3, 2, 5, 4});
  Check(state == expected,
        "partial mvout must preserve neighboring host values");

  result = tisa::Execute(program, "mvin", {0x1000, 15, 2, 1, 0}, state);
  Check(result.fault == tisa::Fault::kPrecondition && state == expected,
        "out-of-bounds partial mvin must preserve state");
}

void TestEncoding(const tisa::ValidatedProgram& program) {
  auto state = EmptyState(program);
  SetTile(state, "dram_i8", 0, {1, 2, 3, 4});
  SetTile(state, "dram_i32", 0, {1000, 2000, 3000, 4000});
  SetTile(state, "dram_i8", 2, {0, 0, 0, 55});
  SetTile(state, "dram_i8", 3, {0, 66, 0, 0});
  SetTile(state, "dram_i32", 1, {0, 0, 0, 4444});
  SetTile(state, "dram_i32", 2, {0, 5555, 0, 0});
  auto expected = state;

  const std::vector<tisa::Integer> scratch_args{0x1000, 3, 2, 1, 0};
  const auto scratch = tisa::Encode(program, "mvin", scratch_args);
  Check(scratch.funct == 2 && scratch.rs1 == 0x1000 &&
            scratch.rs2 == 0x0002000100000003ULL &&
            scratch.InstructionWord(0x7b, 11, 12) == 0x04c5b07b,
        "scratchpad mvin must match RoCC word and operand layout");
  const auto decoded_scratch = tisa::Decode(program, scratch);
  Check(decoded_scratch.instruction == "mvin" &&
            decoded_scratch.operands == scratch_args,
        "scratchpad operands must round trip");
  auto result = tisa::Execute(program, decoded_scratch.instruction,
                              decoded_scratch.operands, state);
  SetTile(expected, "spad", 1, {0, 0, 1, 0});
  SetTile(expected, "spad", 2, {3, 0, 0, 0});
  Check(static_cast<bool>(result) && state == expected,
        "decoded scratchpad command must update only its selected region");

  RunEncoded(program, state, "config_mvin", {8});
  expected.at("load_stride")[0] = 8;
  const std::vector<tisa::Integer> acc_args{0x2000, 3, 2, 1, 1};
  auto acc = tisa::Encode(program, "mvin", acc_args);
  Check(acc.rs1 == 0x2000 && acc.rs2 == 0x0002000180000003ULL &&
            acc.InstructionWord(0x7b, 11, 12) ==
                scratch.InstructionWord(0x7b, 11, 12),
        "accumulator mvin must select bit 31 with the same instruction word");
  const auto decoded_acc = tisa::Decode(program, acc);
  Check(decoded_acc.instruction == "mvin" && decoded_acc.operands == acc_args,
        "accumulator operands must round trip");
  result = tisa::Execute(program, decoded_acc.instruction, decoded_acc.operands,
                         state);
  SetTile(expected, "acc", 1, {0, 0, 1000, 0});
  SetTile(expected, "acc", 2, {3000, 0, 0, 0});
  Check(static_cast<bool>(result) && state == expected,
        "decoded accumulator command must update only its selected region");

  const std::vector<tisa::Integer> scratch_store_args{0x100a, 3, 2, 1, 0, 0};
  const auto scratch_store = tisa::Encode(program, "mvout", scratch_store_args);
  Check(scratch_store.funct == 3 && scratch_store.rs1 == 0x100a &&
            scratch_store.rs2 == 0x0002000100000003ULL &&
            scratch_store.InstructionWord(0x7b, 11, 12) == 0x06c5b07b,
        "scratchpad mvout must match RoCC word and operand layout");
  const auto decoded_scratch_store = tisa::Decode(program, scratch_store);
  Check(decoded_scratch_store.instruction == "mvout" &&
            decoded_scratch_store.operands == scratch_store_args,
        "scratchpad store operands must round trip");
  result = tisa::Execute(program, decoded_scratch_store.instruction,
                         decoded_scratch_store.operands, state);
  SetTile(expected, "dram_i8", 2, {0, 0, 1, 55});
  SetTile(expected, "dram_i8", 3, {3, 66, 0, 0});
  Check(static_cast<bool>(result) && state == expected,
        "decoded scratchpad store must preserve neighboring host values");

  RunEncoded(program, state, "config_mvout", {8});
  expected.at("store_stride")[0] = 8;
  const std::vector<tisa::Integer> acc_store_args{0x2018, 3, 2, 1, 1, 1};
  auto acc_store = tisa::Encode(program, "mvout", acc_store_args);
  Check(acc_store.funct == 3 && acc_store.rs1 == 0x2018 &&
            acc_store.rs2 == 0x00020001a0000003ULL &&
            acc_store.InstructionWord(0x7b, 11, 12) ==
                scratch_store.InstructionWord(0x7b, 11, 12),
        "full-width accumulator mvout must set bits 29 and 31");
  const auto decoded_acc_store = tisa::Decode(program, acc_store);
  Check(decoded_acc_store.instruction == "mvout" &&
            decoded_acc_store.operands == acc_store_args,
        "accumulator store operands must round trip");
  result = tisa::Execute(program, decoded_acc_store.instruction,
                         decoded_acc_store.operands, state);
  SetTile(expected, "dram_i32", 1, {0, 0, 1000, 4444});
  SetTile(expected, "dram_i32", 2, {3000, 5555, 0, 0});
  Check(static_cast<bool>(result) && state == expected,
        "decoded full-width store must preserve neighboring host values");

  acc_store.rs2 &= ~(1ULL << 29);
  const auto scaled_store = tisa::Decode(program, acc_store);
  result = tisa::Execute(program, scaled_store.instruction,
                         scaled_store.operands, state);
  Check(result.fault == tisa::Fault::kPrecondition && state == expected,
        "scaled accumulator readback is outside the profile");

  result = tisa::Execute(program, "mvin", {0x1000, 3, 2, 1, 1}, state);
  Check(result.fault == tisa::Fault::kPrecondition && state == expected,
        "selected branch must reject an address from the other region");
  result = tisa::Execute(program, "mvin", {0x2004, 3, 2, 1, 1}, state);
  Check(result.fault == tisa::Fault::kPrecondition && state == expected,
        "selected branch must reject an unaligned host address");

  acc.rs2 |= 1ULL << 30;
  try {
    tisa::Decode(program, acc);
  } catch (const std::invalid_argument&) {
    return;
  }
  Check(false, "overwrite-only profile must reject the accumulator-add flag");
}

void TestGemmini(const tisa::ValidatedProgram& program) {
  auto initial = EmptyState(program);
  SetTile(initial, "dram_i8", 0, {1, 2, -3, 4});
  SetTile(initial, "dram_i8", 1, {5, -6, 7, 8});
  SetTile(initial, "dram_i8", 2, {1, -2, 3, -4});
  SetTile(initial, "dram_i32", 0, {100, 100, 100, 100});
  SetTile(initial, "dram_i32", 1, {2147483640, -4, 7, -20});

  tisa::State state = initial;
  auto result = tisa::Execute(program, "matmul_compute_preloaded",
                              {0, 2, 2, 0, 2, 2}, state);
  Check(result.fault == tisa::Fault::kPrecondition && state == initial,
        "compute before preload must preserve state");

  const auto step = [&](const std::string& name,
                        std::vector<tisa::Integer> args) {
    RunEncoded(program, state, name, args);
  };
  step("mvin", {0x1000, 8, 2, 2, 0});
  step("mvin", {0x1008, 12, 2, 2, 0});
  step("config_mvin", {8});
  step("mvin", {0x2000, 4, 2, 2, 1});
  step("matmul_preload", {10, 2, 2, 0x80000004, 2, 2});

  tisa::State expected = initial;
  SetTile(expected, "spad", 4, {1, 2, -3, 4});
  SetTile(expected, "spad", 6, {1, -2, 3, -4});
  SetTile(expected, "acc", 2, {100, 100, 100, 100});
  expected.at("load_stride")[0] = 8;
  expected.at("preload_row")[0] = 10;
  expected.at("preload_rows")[0] = 2;
  expected.at("preload_cols")[0] = 2;
  expected.at("output_c")[0] = 4;
  expected.at("output_rows")[0] = 2;
  expected.at("output_cols")[0] = 2;
  Check(state == expected,
        "preload should save addresses without reading weights");

  step("config_mvin", {2});
  step("mvin", {0x1004, 10, 2, 2, 0});
  step("matmul_compute_preloaded", {8, 2, 2, 12, 2, 2});
  expected.at("load_stride")[0] = 2;
  SetTile(expected, "spad", 5, {5, -6, 7, 8});
  SetTile(expected, "weights", 0, {5, -6, 7, 8});
  SetTile(expected, "acc", 2, {20, 8, 16, 46});
  expected.at("weights_ready")[0] = 1;
  Check(state == expected, "compute should load B and overwrite C with A*B+D");

  step("matmul_preload", {12, 2, 2, 0xc0000004, 2, 2});
  step("matmul_compute_accumulated", {8, 2, 2, 0xffffffff, 2, 2});
  step("config_mvout", {8});
  step("mvout", {0x2030, 4, 2, 2, 1, 1});
  step("config_mvout", {2});
  step("mvout", {0x101c, 8, 2, 2, 0, 0});
  expected.at("preload_row")[0] = 12;
  expected.at("accumulate")[0] = 1;
  SetTile(expected, "acc", 2, {39, 18, 29, 96});
  SetTile(expected, "dram_i32", 3, {39, 18, 29, 96});
  SetTile(expected, "dram_i8", 7, {1, 2, -3, 4});
  Check(state == expected,
        "compute should reuse B, accumulate, and support readback");

  step("config_mvin", {8});
  step("mvin", {0x2010, 6, 2, 2, 1});
  step("matmul_preload", {10, 2, 2, 0xc0000006, 2, 2});
  step("matmul_compute_preloaded", {8, 2, 2, 0xffffffff, 2, 2});
  expected.at("load_stride")[0] = 8;
  expected.at("preload_row")[0] = 10;
  expected.at("output_c")[0] = 6;
  SetTile(expected, "acc", 3, {-2147483637, 6, 20, 30});
  Check(state == expected, "accumulation should wrap at the i32 boundary");

  result = tisa::Execute(program, "matmul_preload", {0, 2, 2, 0x80000008, 2, 2},
                         state);
  Check(result.fault == tisa::Fault::kPrecondition && state == expected,
        "invalid destinations must preserve state");
}

void TestConfiguration(const tisa::ValidatedProgram& program) {
  auto state = EmptyState(program);
  const auto load = tisa::Encode(program, "config_mvin", {4});
  const auto store = tisa::Encode(program, "config_mvout", {6});
  const auto execute = tisa::Encode(program, "config_ex", {1, 1, 0});
  Check(
      load.funct == 0 && load.rs1 == 0x3f80000000020101ULL && load.rs2 == 4 &&
          store.funct == 0 && store.rs1 == 2 &&
          store.rs2 == 0x3f80000000000006ULL && execute.funct == 0 &&
          execute.rs1 == 0x3f80000000010104ULL &&
          execute.rs2 == 0x0001000000000000ULL,
      "configuration commands must use the Gemmini selector and field layouts");

  SetTile(state, "dram_i8", 0, {1, 2, 99, 99});
  SetTile(state, "dram_i8", 1, {3, 4, 88, 88});
  SetTile(state, "dram_i8", 2, {5, 6, 7, 8});
  SetTile(state, "dram_i8", 3, {9, 10, 11, 12});
  auto expected = state;
  RunEncoded(program, state, "config_mvin", {4});
  RunEncoded(program, state, "mvin", {0x1000, 0, 2, 2, 0});
  RunEncoded(program, state, "config_mvout", {6});
  RunEncoded(program, state, "mvout", {0x1008, 0, 2, 1, 0, 0});
  expected.at("load_stride")[0] = 4;
  expected.at("store_stride")[0] = 6;
  SetTile(expected, "spad", 0, {1, 2, 3, 4});
  SetTile(expected, "dram_i8", 2, {1, 6, 7, 8});
  SetTile(expected, "dram_i8", 3, {9, 10, 3, 12});
  Check(state == expected,
        "load and store must use their independent configured byte strides");
}

void TestPartialMatmul(const tisa::ValidatedProgram& program) {
  auto state = EmptyState(program);
  SetTile(state, "spad", 0, {99, 99, 2, 12});
  SetTile(state, "spad", 1, {5, 13, 99, 99});
  SetTile(state, "spad", 2, {3, 14, 7, 15});
  SetTile(state, "acc", 0, {11, 22, 33, 44});
  RunEncoded(program, state, "config_ex", {1, 1, 0});

  const std::vector<tisa::Integer> preload_args{4, 1, 2, 0x80000001, 1, 1};
  const std::vector<tisa::Integer> compute_args{1, 2, 1, 0xffffffff, 2, 2};
  const auto preload = tisa::Encode(program, "matmul_preload", preload_args);
  const auto compute =
      tisa::Encode(program, "matmul_compute_preloaded", compute_args);
  const auto reuse =
      tisa::Encode(program, "matmul_compute_accumulated", compute_args);
  Check(
      preload.funct == 6 && preload.rs1 == 0x0002000100000004ULL &&
          preload.rs2 == 0x0001000180000001ULL && compute.funct == 4 &&
          compute.rs1 == 0x0001000200000001ULL &&
          compute.rs2 == 0x00020002ffffffffULL && reuse.funct == 5 &&
          reuse.rs1 == compute.rs1 && reuse.rs2 == compute.rs2,
      "preload and compute must pack dimensions and addresses as Gemmini does");

  RunEncoded(program, state, "matmul_preload", preload_args);
  auto expected = state;
  RunEncoded(program, state, "matmul_compute_preloaded", compute_args);
  SetTile(expected, "weights", 0, {3, 0, 7, 0});
  SetTile(expected, "acc", 0, {11, 22, 41, 44});
  expected.at("weights_ready")[0] = 1;
  Check(state == expected,
        "partial matmul must honor transpose, zero padding, and output shape");

  RunEncoded(program, state, "matmul_preload",
             {0xffffffff, 2, 2, 0xffffffff, 2, 2});
  expected = state;
  RunEncoded(program, state, "matmul_compute_preloaded", compute_args);
  SetTile(expected, "weights", 0, {0, 0, 0, 0});
  Check(
      state == expected,
      "zero preload and suppressed destination must preserve the accumulator");
}

void TestOutputStationary(const tisa::ValidatedProgram& program) {
  auto state = EmptyState(program);
  SetTile(state, "spad", 0, {1, 2, -3, 4});
  SetTile(state, "spad", 1, {5, -6, 7, 8});
  SetTile(state, "spad", 2, {1, -2, 3, -4});
  RunEncoded(program, state, "config_ex", {0, 0, 0});
  RunEncoded(program, state, "matmul_preload", {4, 2, 2, 0xffffffff, 2, 2});
  auto expected = state;

  RunEncoded(program, state, "matmul_compute_preloaded", {0, 2, 2, 2, 2, 2});
  SetTile(expected, "os_sums", 0, {20, 8, 16, 46});
  expected.at("os_ready")[0] = 1;
  Check(state == expected,
        "output-stationary compute must retain A*B+D when writeback is "
        "suppressed");

  RunEncoded(program, state, "matmul_preload",
             {0xffffffff, 2, 2, 0x80000002, 2, 2});
  expected = state;
  RunEncoded(program, state, "matmul_compute_accumulated", {0, 2, 2, 2, 2, 2});
  SetTile(expected, "os_sums", 0, {39, 18, 29, 96});
  SetTile(expected, "acc", 1, {39, 18, 29, 96});
  Check(
      state == expected,
      "output-stationary reuse must add to the retained sums and write back C");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    Check(argc == 2, "expected the Gemmini instruction file");
    const auto program = tisa::Validate(tisa::LoadProgram(argv[1]));
    TestGemmini(program);
    TestPartialTransfers(program);
    TestEncoding(program);
    TestConfiguration(program);
    TestPartialMatmul(program);
    TestOutputStationary(program);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
