#include <algorithm>
#include <cstdint>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/isa/semantics.h"
#include "src/parser/parser.h"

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
  RunEncoded(program, initial, "config_mvin", {2, 0});
  RunEncoded(program, initial, "config_mvout", {2});
  RunEncoded(program, initial, "config_ex", {1, 0, 0});
  return initial;
}

void TestFlush(const tisa::ValidatedProgram& program) {
  auto state = EmptyState(program);
  SetTile(state, "spad", 0, {1, 2, 3, 4});
  SetTile(state, "acc", 0, {15, 16, 17, 18});
  const auto before = state;

  for (unsigned skip : {0u, 1u}) {
    const auto command = tisa::Encode(program, "flush", {skip});
    Check(command.funct == 7 && command.rs1 == skip && command.rs2 == 0,
          "flush must pack skip into bit zero of rs1");
    RunEncoded(program, state, "flush", {skip});
    Check(state == before, "flush must preserve all modeled state");
  }

  const auto result = tisa::Execute(program, "flush", {2}, state);
  Check(result.fault == tisa::Fault::kPrecondition && state == before,
        "flush must reject skip values outside zero and one");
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

  RunEncoded(program, state, "config_mvin", {8, 0});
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
  step("config_mvin", {8, 0});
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

  step("config_mvin", {2, 0});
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

  step("config_mvin", {8, 0});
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

void TestLoadChannels(const tisa::ValidatedProgram& program) {
  auto state = EmptyState(program);
  SetTile(state, "dram_i8", 0, {11, 12, 21, 22});
  SetTile(state, "dram_i8", 1, {31, 32, 41, 42});
  SetTile(state, "dram_i8", 2, {51, 52, 61, 62});
  SetTile(state, "dram_i32", 0, {1000, 2000, 3000, 4000});
  SetTile(state, "dram_i32", 1, {5000, 6000, 7000, 8000});
  auto expected = state;

  const auto config2 = tisa::Encode(program, "config_mvin", {4, 1});
  const auto config3 = tisa::Encode(program, "config_mvin", {6, 2});
  Check(config2.funct == 0 && config2.rs1 == 0x3f80000000020109ULL &&
            config2.rs2 == 4 && config3.funct == 0 &&
            config3.rs1 == 0x3f80000000020111ULL && config3.rs2 == 6,
        "config_mvin must encode the channel in rs1 bits 3 and 4");
  RunEncoded(program, state, "config_mvin", {4, 1});
  RunEncoded(program, state, "config_mvin", {6, 2});
  expected.at("load_stride") = {2, 4, 6};

  const std::vector<tisa::Integer> args{0x1000, 0, 2, 2, 0};
  const auto primary = tisa::Encode(program, "mvin", args);
  const auto second = tisa::Encode(program, "mvin2", args);
  const auto third = tisa::Encode(program, "mvin3", args);
  Check(
      primary.funct == 2 && second.funct == 1 && third.funct == 14 &&
          primary.rs1 == second.rs1 && primary.rs1 == third.rs1 &&
          primary.rs2 == second.rs2 && primary.rs2 == third.rs2,
      "the load channels must share operand layout and use distinct functions");

  RunEncoded(program, state, "mvin", args);
  RunEncoded(program, state, "mvin2", {0x1000, 2, 2, 2, 0});
  RunEncoded(program, state, "mvin3", {0x1000, 4, 2, 2, 0});
  SetTile(expected, "spad", 0, {11, 12, 21, 22});
  SetTile(expected, "spad", 1, {11, 12, 31, 32});
  SetTile(expected, "spad", 2, {11, 12, 41, 42});
  Check(state == expected, "each load must use its own configured stride");

  RunEncoded(program, state, "config_mvin", {8, 1});
  RunEncoded(program, state, "config_mvin", {16, 2});
  RunEncoded(program, state, "mvin2", {0x1000, 6, 2, 2, 0});
  RunEncoded(program, state, "mvin3", {0x2000, 0, 2, 2, 1});
  expected.at("load_stride") = {2, 8, 16};
  SetTile(expected, "spad", 3, {11, 12, 51, 52});
  SetTile(expected, "acc", 0, {1000, 2000, 5000, 6000});
  Check(state == expected,
        "channel reconfiguration must preserve other strides and memory");

  const auto invalid = tisa::Execute(program, "config_mvin", {4, 3}, state);
  Check(invalid.fault == tisa::Fault::kPrecondition && state == expected,
        "unsupported channel selector must preserve state");
}

void TestConfiguration(const tisa::ValidatedProgram& program) {
  auto state = EmptyState(program);
  const auto load = tisa::Encode(program, "config_mvin", {4, 0});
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
  RunEncoded(program, state, "config_mvin", {4, 0});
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

void TestLoopWs(const tisa::ValidatedProgram& program) {
  auto state = EmptyState(program);
  SetTile(state, "dram_i8", 0, {1, 2, 3, 99});
  SetTile(state, "dram_i8", 1, {4, 5, 6, 99});
  SetTile(state, "dram_i8", 2, {7, 8, 9, 10});
  SetTile(state, "dram_i8", 3, {11, 12, 99, 99});
  SetTile(state, "dram_i32", 0, {1, 2, 3, 4});
  SetTile(state, "dram_i32", 2, {-1, -1, 91, -1});
  SetTile(state, "dram_i32", 3, {-1, 92, 93, 94});
  std::fill(state.at("spad").begin(), state.at("spad").end(), -7);

  const std::vector<tisa::Integer> bounds{1, 1, 2, 0, 0, 1};
  const std::vector<tisa::Integer> launch{1, 0, 0};
  const auto encoded_bounds =
      tisa::Encode(program, "loop_ws_config_bounds", bounds);
  const auto encoded_launch = tisa::Encode(program, "loop_ws", launch);
  Check(encoded_bounds.funct == 9 && encoded_bounds.rs1 == 0x100000000ULL &&
            encoded_bounds.rs2 == 0x200010001ULL && encoded_launch.funct == 8 &&
            encoded_launch.rs1 == 3 && encoded_launch.rs2 == 0,
        "loop bounds and launch should pack the documented Gemmini fields");
  Check(tisa::Encode(program, "loop_ws_config_addrs_ab", {0x1000, 0x1008})
                    .funct == 10 &&
            tisa::Encode(program, "loop_ws_config_addrs_dc", {0x2000, 0x2020})
                    .funct == 11 &&
            tisa::Encode(program, "loop_ws_config_strides_ab", {4, 2}).funct ==
                12 &&
            tisa::Encode(program, "loop_ws_config_strides_dc", {2, 3}).funct ==
                13,
        "loop address and stride setup must use their own function codes");

  RunEncoded(program, state, "config_mvin", {4, 0});
  RunEncoded(program, state, "config_mvin", {2, 1});
  RunEncoded(program, state, "config_mvin", {8, 2});
  RunEncoded(program, state, "config_mvout", {12});
  RunEncoded(program, state, "loop_ws_config_bounds", bounds);
  RunEncoded(program, state, "loop_ws_config_addrs_ab", {0x1000, 0x1008});
  RunEncoded(program, state, "loop_ws_config_addrs_dc", {0x2000, 0x2020});
  RunEncoded(program, state, "loop_ws_config_strides_ab", {4, 2});
  RunEncoded(program, state, "loop_ws_config_strides_dc", {2, 3});
  auto expected = state;
  RunEncoded(program, state, "loop_ws", launch);
  SetTile(expected, "spad", 0, {1, 2, 4, 5});
  SetTile(expected, "spad", 1, {3, -7, 6, -7});
  SetTile(expected, "spad", 2, {7, 8, 9, 10});
  SetTile(expected, "spad", 3, {11, 12, -7, -7});
  SetTile(expected, "acc", 0, {59, 66, 142, 158});
  SetTile(expected, "dram_i32", 2, {59, 66, 91, 142});
  SetTile(expected, "dram_i32", 3, {158, 92, 93, 94});
  SetTile(expected, "weights", 0, {11, 12, 0, 0});
  expected.at("weights_ready")[0] = 1;
  expected.at("preload_row")[0] = 6;
  expected.at("preload_rows")[0] = 1;
  expected.at("preload_cols")[0] = 2;
  expected.at("output_c")[0] = 0;
  expected.at("output_rows")[0] = 2;
  expected.at("output_cols")[0] = 2;
  expected.at("accumulate")[0] = 1;
  Check(state == expected,
        "loop_ws must accumulate across tiles, honor padding, and store C");

  RunEncoded(program, state, "config_mvout", {4});
  const auto overlapping = state;
  auto result = tisa::Execute(program, "loop_ws", launch, state);
  Check(result.fault == tisa::Fault::kPrecondition && state == overlapping,
        "overlapping host-grid stores must preserve all state");
  RunEncoded(program, state, "config_mvout", {12});

  RunEncoded(program, state, "loop_ws_config_addrs_dc", {0x2000, 0x2038});
  const auto before = state;
  result = tisa::Execute(program, "loop_ws", launch, state);
  Check(result.fault == tisa::Fault::kOutOfBounds && state == before,
        "late host store bounds fault must preserve all state");

  RunEncoded(program, state, "loop_ws_config_bounds", {2, 2, 2, 0, 0, 0});
  const auto oversized = state;
  result = tisa::Execute(program, "loop_ws", launch, state);
  Check(result.fault == tisa::Fault::kPrecondition && state == oversized,
        "loop tiles exceeding the buffer limits must preserve all state");
}

void TestLoopWsTransposed(const tisa::ValidatedProgram& program) {
  auto state = EmptyState(program);
  SetTile(state, "dram_i8", 0, {1, 0, 0, 1});
  SetTile(state, "dram_i8", 2, {1, 4, 2, 5});
  SetTile(state, "dram_i8", 3, {3, 6, 99, 99});
  SetTile(state, "acc", 1, {-1, 90, -1, 91});
  const auto host_before = state.at("dram_i32");
  RunEncoded(program, state, "config_ex", {1, 0, 1});
  RunEncoded(program, state, "config_mvin", {2, 1});
  RunEncoded(program, state, "loop_ws_config_bounds", {1, 2, 1, 0, 1, 0});
  RunEncoded(program, state, "loop_ws_config_addrs_ab", {0x1000, 0x1008});
  RunEncoded(program, state, "loop_ws_config_strides_ab", {2, 2});
  RunEncoded(program, state, "loop_ws", {0, 0, 1});
  Check(state.at("acc") == std::vector<std::int32_t>{1, 2, 4, 5, 3, 90, 6, 91,
                                                     0, 0, 0, 0, 0, 0, 0, 0} &&
            state.at("dram_i32") == host_before,
        "loop_ws must transpose B, limit the last tile, and suppress host "
        "output");

  RunEncoded(program, state, "loop_ws_config_addrs_ab", {0, 0});
  RunEncoded(program, state, "loop_ws", {1, 0, 1});
  Check(state.at("acc") == std::vector<std::int32_t>{2, 4, 8, 10, 6, 90, 12, 91,
                                                     0, 0, 0, 0, 0, 0, 0, 0},
        "loop_ws must support reusing staged A/B and accumulating into C");
}

void TestScratchpadStore(const tisa::ValidatedProgram& program) {
  auto state = EmptyState(program);
  std::fill(state.at("spad").begin(), state.at("spad").end(), 9);
  SetTile(state, "acc", 0, {200, 14, -300, 15});
  const auto command = tisa::Encode(program, "mvout_spad", {4, 2, 0, 2, 1, 1});
  Check(command.funct == 23 && command.rs1 == 0x0000000200000004ULL &&
            command.rs2 == 0x0002000180000000ULL,
        "scratchpad store must encode its destination stride and source bank");

  auto expected = state;
  expected.at("spad")[8] = 127;
  expected.at("spad")[12] = -128;
  RunEncoded(program, state, "mvout_spad", {4, 2, 0, 2, 1, 1});
  Check(state == expected,
        "scratchpad store must saturate accumulator values and preserve gaps");

  expected.at("spad")[10] = 127;
  expected.at("spad")[14] = 9;
  RunEncoded(program, state, "mvout_spad", {5, 2, 4, 2, 1, 0});
  Check(state == expected, "scratchpad copy must honor the destination stride");
  const auto fault =
      tisa::Execute(program, "mvout_spad", {15, 2, 0, 2, 1, 1}, state);
  Check(fault.fault == tisa::Fault::kPrecondition && state == expected,
        "out-of-bounds scratchpad store must leave state unchanged");
}

void TestLoopWsScratchpadChain(const tisa::ValidatedProgram& program) {
  auto state = EmptyState(program);
  SetTile(state, "spad", 1, {1, 2, 3, 4});
  SetTile(state, "spad", 3, {2, 1, 0, 2});
  SetTile(state, "spad", 6, {3, 0, 0, 2});
  auto expected_spad = state.at("spad");
  const auto host_before = state.at("dram_i8");

  const auto setup = tisa::Encode(program, "loop_ws_config_spad_ab", {2, 8});
  const auto launch = tisa::Encode(program, "loop_ws_spad", {0, 0, 0, 8});
  Check(setup.funct == 24 && setup.rs1 == 2 && setup.rs2 == 8 &&
            launch.funct == 8 && launch.rs1 == 0 &&
            launch.rs2 == 0x0000000800000238ULL,
        "scratchpad loop must use config 24 and the RoCC local launch bits");

  RunEncoded(program, state, "loop_ws_config_bounds", {1, 1, 1, 0, 0, 0});
  RunEncoded(program, state, "loop_ws_config_spad_ab", {2, 8});
  const auto before = state;
  const auto fault =
      tisa::Execute(program, "loop_ws_spad", {0, 0, 0, 15}, state);
  Check(fault.fault == tisa::Fault::kPrecondition && state == before,
        "an invalid C row must preserve both scratchpad and accumulator");
  RunEncoded(program, state, "loop_ws_spad", {0, 0, 0, 8});
  const std::vector<std::int32_t> intermediate{2, 5, 6, 11};
  std::copy(intermediate.begin(), intermediate.end(),
            expected_spad.begin() + 16);
  Check(state.at("spad") == expected_spad,
        "first matmul must write only to the explicit C rows");

  RunEncoded(program, state, "loop_ws_config_spad_ab", {8, 14});
  RunEncoded(program, state, "loop_ws_spad", {0, 0, 0, 14});
  const std::vector<std::int32_t> output{6, 10, 18, 22};
  std::copy(output.begin(), output.end(), expected_spad.begin() + 28);
  Check(state.at("spad") == expected_spad && state.at("dram_i8") == host_before,
        "second matmul must reuse the first result directly from scratchpad");
}

void TestLoopWsResidualAdd(const tisa::ValidatedProgram& program) {
  auto state = EmptyState(program);
  std::fill(state.at("dram_i8").begin(), state.at("dram_i8").end(), 19);
  SetTile(state, "dram_i8", 0, {100, 99, -100, 99});
  SetTile(state, "dram_i8", 2, {80, 99, -50, 99});
  SetTile(state, "acc", 0, {3, 9, 7, 9});
  RunEncoded(program, state, "loop_ws_config_bounds", {1, 1, 0, 0, 1, 0});
  RunEncoded(program, state, "loop_ws_config_addrs_ab", {0x1000, 0x1008});
  RunEncoded(program, state, "loop_ws_config_addrs_dc", {0, 0x1010});
  RunEncoded(program, state, "loop_ws_config_strides_ab", {1, 1});
  RunEncoded(program, state, "loop_ws_config_strides_dc", {0, 1});
  RunEncoded(program, state, "config_mvout", {3});
  const auto before = state;
  const auto fault = tisa::Execute(program, "loop_ws_resadd", {0}, state);
  Check(fault.fault == tisa::Fault::kPrecondition && state == before,
        "residual add requires i8 accumulator load configuration");
  const auto setup = tisa::Encode(program, "config_mvin_narrow", {2, 1});
  const auto launch = tisa::Encode(program, "loop_ws_resadd", {1});
  Check(setup.funct == 0 && setup.rs1 == 0x3f8000000002010dULL &&
            setup.rs2 == 2 && launch.funct == 8 && launch.rs1 == 0x100 &&
            launch.rs2 == 4,
        "residual add must use native narrow-load and launch fields");
  RunEncoded(program, state, "config_mvin_narrow", {2, 0});
  RunEncoded(program, state, "config_mvin_narrow", {2, 1});

  auto expected = state;
  expected.at("dram_i8")[16] = 127;
  expected.at("dram_i8")[19] = -128;
  SetTile(expected, "acc", 0, {180, 9, -150, 9});
  RunEncoded(program, state, "loop_ws_resadd", {0});
  Check(state == expected,
        "residual add must sum elementwise and saturate partial i8 writeback");

  RunEncoded(program, state, "config_mvout_relu", {3});
  expected.at("store_relu")[0] = 1;
  expected.at("dram_i8")[19] = 0;
  RunEncoded(program, state, "loop_ws_resadd", {1});
  Check(state == expected, "residual ReLU must affect only i8 writeback");
}

void TestLoopConvEncoding(const tisa::ValidatedProgram& program) {
  auto state = EmptyState(program);
  const auto check = [&](std::uint8_t funct, std::uint64_t rs1,
                         std::uint64_t rs2, const std::string& name,
                         const std::vector<tisa::Integer>& operands) {
    const auto decoded = tisa::Decode(program, {funct, rs1, rs2});
    Check(decoded.instruction == name && decoded.operands == operands,
          "wrong convolution field layout for " + name);
    const auto encoded = tisa::Encode(program, name, operands);
    Check(encoded.funct == funct && encoded.rs1 == rs1 && encoded.rs2 == rs2,
          "wrong convolution encoding for " + name);
  };
  check(15, 0x00090252, 0x0e, "loop_conv_ws",
        {0, 1, 0, 0, 1, 0, 1, 2, 1, 2, 0, 1, 1, 1});
  check(16, 0x0004000300020001ULL, 0x0908000700060005ULL,
        "loop_conv_ws_config_1", {1, 2, 3, 4, 5, 6, 7, 8, 9});
  check(17, 0x0005000400030201ULL, 0x0009000800070006ULL,
        "loop_conv_ws_config_2", {1, 2, 3, 4, 5, 6, 7, 8, 9});
  check(18, 0x0004000300020001ULL, 0x0009000807060005ULL,
        "loop_conv_ws_config_3", {1, 2, 3, 4, 5, 6, 7, 8, 9});
  check(19, 0x0005000480400601ULL, 0x0009000800070006ULL,
        "loop_conv_ws_config_4", {513, 1, 1026, 4, 5, 6, 7, 8, 9});
  check(20, 0xfedcba9876543210ULL, 0, "loop_conv_ws_config_5",
        {0xfedcba9876543210ULL, 0});
  check(21, 0x2000, 0x1000, "loop_conv_ws_config_6", {0x2000, 0x1000});
  RunEncoded(program, state, "loop_conv_ws_config_5",
             {0xfedcba9876543210ULL, 0x00000000ffffffffULL});
  Check(state.at("conv_weight_addr_hi")[0] == -19088744 &&
            state.at("conv_weight_addr_lo")[0] == 0x76543210 &&
            state.at("conv_output_addr_lo")[0] == -1,
        "configuration must preserve both halves of a 64-bit address");
}

void TestLoopConvPadded(const tisa::ValidatedProgram& program) {
  auto state = EmptyState(program);
  const std::vector<std::int32_t> inputs{1, 2, 3, 4, 5, 6, 7, 8, 9};
  const std::vector<std::int32_t> weights{1, 2, 3, 4};
  const std::vector<std::int32_t> sums{9,  16, 23, 14, 23, 42, 52, 26,
                                       41, 72, 82, 38, 19, 28, 31, 14};
  auto& dram = state.at("dram_i8");
  std::fill(dram.begin(), dram.end(), -7);
  std::copy(inputs.begin(), inputs.end(), dram.begin());
  std::copy(weights.begin(), weights.end(), dram.begin() + 9);
  state.at("dram_i32")[0] = 5;
  RunEncoded(program, state, "config_mvout", {1});
  RunEncoded(program, state, "loop_conv_ws_config_1",
             {1, 3, 1, 1, 4, 4, 4, 1, 1});
  RunEncoded(program, state, "loop_conv_ws_config_2",
             {0, 1, 1, 4, 2, 1, 4, 4, 1});
  RunEncoded(program, state, "loop_conv_ws_config_3",
             {1, 1, 2, 2, 3, 0, 1, 1, 1});
  RunEncoded(program, state, "loop_conv_ws_config_4",
             {1, 0, 0, 0, 4, 4, 1, 1, 1});
  RunEncoded(program, state, "loop_conv_ws_config_6", {0x2000, 0x1000});
  const std::vector<tisa::Integer> launch{0, 0, 0, 0, 0, 0, 0,
                                          1, 0, 0, 1, 0, 0, 0};

  RunEncoded(program, state, "loop_conv_ws_config_5", {0x1009, 0x1011});
  const auto before_fault = state;
  const auto fault = tisa::Execute(program, "loop_conv_ws", launch, state);
  Check(fault.fault == tisa::Fault::kOutOfBounds && state == before_fault,
        "late convolution write fault must roll back loads and outputs");

  RunEncoded(program, state, "loop_conv_ws_config_5", {0x1009, 0x1010});
  auto expected = state;
  std::copy(sums.begin(), sums.end(), expected.at("dram_i8").begin() + 16);
  expected.at("conv_half")[0] = 1;
  expected.at("conv_stage_half")[0] = 1;
  expected.at("load_stride") = {1, 1, 0};
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    expected.at("conv_input_tiles")[8 * (i / 3) + 2 * (i % 3)] = inputs[i];
  }
  for (std::size_t i = 0; i < weights.size(); ++i) {
    expected.at("conv_weight_tiles")[4 * i] = weights[i];
  }
  for (std::size_t i = 0; i < sums.size(); ++i) {
    expected.at("conv_sums")[2 * i] = sums[i];
  }
  RunEncoded(program, state, "loop_conv_ws", launch);
  Check(
      state == expected,
      "padded convolution must stage inputs, add bias, and preserve its frame");
}

void TestLoopConvStaged(const tisa::ValidatedProgram& program) {
  auto state = EmptyState(program);
  SetTile(state, "dram_i8", 0, {1, 3, 2, 4});
  SetTile(state, "dram_i8", 1, {5, 7, 6, 8});
  SetTile(state, "dram_i8", 2, {2, -1, 1, 3});
  RunEncoded(program, state, "config_mvout", {4});
  RunEncoded(program, state, "loop_conv_ws_config_1",
             {2, 1, 2, 2, 1, 1, 2, 1, 0});
  RunEncoded(program, state, "loop_conv_ws_config_2",
             {0, 1, 1, 2, 1, 2, 2, 1, 2});
  RunEncoded(program, state, "loop_conv_ws_config_3",
             {0, 2, 1, 1, 2, 0, 0, 0, 0});
  RunEncoded(program, state, "loop_conv_ws_config_4",
             {1, 0, 0, 0, 1, 2, 2, 2, 2});
  RunEncoded(program, state, "loop_conv_ws_config_5", {0x1008, 0});
  RunEncoded(program, state, "loop_conv_ws_config_6", {1, 0x1000});
  const std::vector<tisa::Integer> launch{1, 0, 1, 0, 1, 1, 0,
                                          0, 2, 2, 1, 0, 0, 0};
  const auto host_before = state.at("dram_i8");
  RunEncoded(program, state, "loop_conv_ws", launch);
  Check(state.at("dram_i8") == host_before && state.at("conv_half")[0] == 0 &&
            state.at("conv_sums")[0] == -3 && state.at("conv_sums")[33] == 24,
        "zero output address must retain the partial sums without writing host "
        "memory");

  RunEncoded(program, state, "loop_conv_ws_config_5", {0, 0x1010});
  RunEncoded(program, state, "loop_conv_ws_config_6", {0, 0});
  std::fill_n(state.at("dram_i8").begin(), 12, 99);
  RunEncoded(program, state, "loop_conv_ws", launch);
  const std::vector<std::int32_t> output{-6, 32, -2, 48, -4, 40, 0, 56};
  Check(std::equal(output.begin(), output.end(),
                   state.at("dram_i8").begin() + 16) &&
            state.at("conv_half")[0] == 1,
        "staged launches must reuse selected inputs and weights and accumulate "
        "with transposed output");
}

void TestLoopConvPool(const tisa::ValidatedProgram& program) {
  auto state = EmptyState(program);
  SetTile(state, "dram_i8", 0, {1, 2, 3, 4});
  state.at("dram_i8")[4] = -1;
  RunEncoded(program, state, "loop_conv_ws_config_1",
             {1, 2, 1, 1, 2, 3, 2, 1, 0});
  RunEncoded(program, state, "loop_conv_ws_config_2",
             {1, 1, 2, 3, 1, 1, 3, 3, 1});
  RunEncoded(program, state, "loop_conv_ws_config_3",
             {0, 1, 1, 1, 2, 1, 0, 0, 0});
  RunEncoded(program, state, "loop_conv_ws_config_4",
             {1, 1, 1, 1, 2, 2, 1, 1, 1});
  RunEncoded(program, state, "loop_conv_ws_config_5", {0x1004, 0x1010});
  RunEncoded(program, state, "loop_conv_ws_config_6", {1, 0x1000});
  std::vector<tisa::Integer> launch{1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0};
  RunEncoded(program, state, "loop_conv_ws", launch);
  const std::vector<std::int32_t> pooled{0, 0, 0, 0, -1, 0, 0, 0, 0};
  Check(
      std::equal(pooled.begin(), pooled.end(),
                 state.at("dram_i8").begin() + 16),
      "padded max pooling must compare negative values with zero at the edge");
  launch.back() = 1;
  RunEncoded(program, state, "loop_conv_ws", launch);
  Check(std::all_of(state.at("dram_i8").begin() + 16,
                    state.at("dram_i8").begin() + 25,
                    [](auto value) { return value == 0; }) &&
            state.at("conv_sums")[64] == -1 && state.at("store_relu")[0] == 1,
        "pooling must apply ReLU without changing the full-width sums");
}

void TestLoopConvDilation(const tisa::ValidatedProgram& program) {
  auto state = EmptyState(program);
  SetTile(state, "dram_i8", 0, {3, 4, 5, 0});
  SetTile(state, "dram_i8", 1, {100, -2, 0, 0});
  RunEncoded(program, state, "config_mvout", {1});
  RunEncoded(program, state, "loop_conv_ws_config_1",
             {1, 1, 1, 1, 1, 1, 1, 1, 0});
  RunEncoded(program, state, "loop_conv_ws_config_2",
             {0, 1, 1, 1, 2, 1, 1, 1, 1});
  RunEncoded(program, state, "loop_conv_ws_config_3",
             {0, 1, 2, 1, 3, 0, 0, 0, 0});
  RunEncoded(program, state, "loop_conv_ws_config_4",
             {2, 0, 0, 0, 1, 1, 1, 1, 1});
  RunEncoded(program, state, "loop_conv_ws_config_5", {0x1004, 0x1010});
  RunEncoded(program, state, "loop_conv_ws_config_6", {1, 0x1000});
  RunEncoded(program, state, "loop_conv_ws",
             {1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0});
  Check(state.at("conv_sums")[0] == 494 && state.at("dram_i8")[16] == 127,
        "rotated, dilated kernel must preserve its i32 sum and saturate "
        "writeback");

  SetTile(state, "dram_i8", 0, {2, 3, 0, 0});
  state.at("dram_i8")[4] = 2;
  RunEncoded(program, state, "loop_conv_ws_config_1",
             {1, 1, 1, 1, 1, 1, 3, 1, 0});
  RunEncoded(program, state, "loop_conv_ws_config_2",
             {0, 1, 1, 3, 1, 1, 3, 1, 1});
  RunEncoded(program, state, "loop_conv_ws_config_3",
             {0, 1, 1, 1, 2, 0, 0, 0, 0});
  RunEncoded(program, state, "loop_conv_ws_config_4",
             {1, 0, 0, 0, 1, 3, 1, 1, 1});
  RunEncoded(program, state, "loop_conv_ws",
             {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0});
  Check(state.at("dram_i8")[16] == 4 && state.at("dram_i8")[17] == 0 &&
            state.at("dram_i8")[18] == 6,
        "input dilation must insert zeros between input pixels");

  SetTile(state, "dram_i8", 0, {1, 9, 3, 9});
  SetTile(state, "dram_i8", 1, {9, 9, 9, 9});
  state.at("dram_i8")[8] = 2;
  RunEncoded(program, state, "loop_conv_ws_config_1",
             {1, 2, 1, 1, 1, 1, 2, 2, 0});
  RunEncoded(program, state, "loop_conv_ws_config_3",
             {0, 1, 1, 1, 4, 0, 0, 0, 0});
  RunEncoded(program, state, "loop_conv_ws_config_4",
             {1, 0, 0, 0, 1, 2, 1, 1, 1});
  RunEncoded(program, state, "loop_conv_ws_config_5", {0x1008, 0x1010});
  RunEncoded(program, state, "loop_conv_ws",
             {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0});
  Check(state.at("dram_i8")[16] == 2 && state.at("dram_i8")[17] == 6 &&
            state.at("dram_i8")[18] == 6 && state.at("load_stride")[0] == 2,
        "stride-two downsample must use even input coordinates");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    Check(argc == 2, "expected the Gemmini instruction file");
    const auto program = tisa::Validate(tisa::LoadProgram(argv[1]));
    TestGemmini(program);
    TestFlush(program);
    TestPartialTransfers(program);
    TestEncoding(program);
    TestConfiguration(program);
    TestLoadChannels(program);
    TestPartialMatmul(program);
    TestOutputStationary(program);
    TestLoopWs(program);
    TestLoopWsTransposed(program);
    TestScratchpadStore(program);
    TestLoopWsScratchpadChain(program);
    TestLoopWsResidualAdd(program);
    TestLoopConvEncoding(program);
    TestLoopConvPadded(program);
    TestLoopConvStaged(program);
    TestLoopConvPool(program);
    TestLoopConvDilation(program);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
