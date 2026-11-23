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

void check(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void set_tile(tisa::State& state, const std::string& bank, std::size_t tile,
              std::initializer_list<std::int32_t> values) {
  std::copy(values.begin(), values.end(), state.at(bank).begin() + 4 * tile);
}

void run_encoded(const tisa::ValidatedProgram& program, tisa::State& state,
                 const std::string& name,
                 const std::vector<tisa::Integer>& args) {
  const auto decoded = tisa::decode(program, tisa::encode(program, name, args));
  check(decoded.instruction == name && decoded.operands == args,
        "encoded command did not round trip: " + name);
  const auto result =
      tisa::execute(program, decoded.instruction, decoded.operands, state);
  check(static_cast<bool>(result), result.message);
}

tisa::State make_empty_state(const tisa::ValidatedProgram& program) {
  tisa::State initial;
  for (const auto& bank : program.program().banks) {
    initial[bank.name].resize(bank.size * bank.elements_per_slot());
  }
  initial.at("preload_row")[0] = -1;
  initial.at("output_c")[0] = -1;
  run_encoded(program, initial, "config_mvin", {2, 0});
  run_encoded(program, initial, "config_mvout", {2});
  run_encoded(program, initial, "config_ex", {1, 0, 0});
  return initial;
}

void test_flush(const tisa::ValidatedProgram& program) {
  auto state = make_empty_state(program);
  set_tile(state, "spad", 0, {1, 2, 3, 4});
  set_tile(state, "acc", 0, {15, 16, 17, 18});
  const auto before = state;

  for (unsigned skip : {0u, 1u}) {
    const auto command = tisa::encode(program, "flush", {skip});
    check(command.funct == 7 && command.rs1 == skip && command.rs2 == 0,
          "flush must pack skip into bit zero of rs1");
    run_encoded(program, state, "flush", {skip});
    check(state == before, "flush must preserve all modeled state");
  }

  const auto result = tisa::execute(program, "flush", {2}, state);
  check(result.fault == tisa::Fault::kPrecondition && state == before,
        "flush must reject skip values outside zero and one");
}

void test_partial_transfers(const tisa::ValidatedProgram& program) {
  auto state = make_empty_state(program);
  set_tile(state, "dram_i8", 0, {1, 2, 3, 4});
  set_tile(state, "dram_i8", 1, {5, 6, 7, 8});
  set_tile(state, "spad", 0, {9, 9, 9, 9});
  set_tile(state, "spad", 1, {8, 8, 8, 8});
  auto expected = state;

  auto result = tisa::execute(program, "mvin", {0x1002, 1, 2, 1, 0}, state);
  check(static_cast<bool>(result), result.message);
  set_tile(expected, "spad", 0, {9, 9, 3, 9});
  set_tile(expected, "spad", 1, {5, 8, 8, 8});
  check(state == expected,
        "partial mvin must preserve neighboring rows and columns");

  result = tisa::execute(program, "mvout", {0x1000, 1, 2, 1, 0, 0}, state);
  check(static_cast<bool>(result), result.message);
  set_tile(expected, "dram_i8", 0, {3, 2, 5, 4});
  check(state == expected,
        "partial mvout must preserve neighboring host values");

  result = tisa::execute(program, "mvin", {0x1000, 15, 2, 1, 0}, state);
  check(result.fault == tisa::Fault::kPrecondition && state == expected,
        "out-of-bounds partial mvin must preserve state");
}

void test_encoding(const tisa::ValidatedProgram& program) {
  auto state = make_empty_state(program);
  set_tile(state, "dram_i8", 0, {1, 2, 3, 4});
  set_tile(state, "dram_i32", 0, {1000, 2000, 3000, 4000});
  set_tile(state, "dram_i8", 2, {0, 0, 0, 55});
  set_tile(state, "dram_i8", 3, {0, 66, 0, 0});
  set_tile(state, "dram_i32", 1, {0, 0, 0, 4444});
  set_tile(state, "dram_i32", 2, {0, 5555, 0, 0});
  auto expected = state;

  const std::vector<tisa::Integer> scratch_args{0x1000, 3, 2, 1, 0};
  const auto scratch = tisa::encode(program, "mvin", scratch_args);
  check(scratch.funct == 2 && scratch.rs1 == 0x1000 &&
            scratch.rs2 == 0x0002000100000003ULL &&
            scratch.encode_instruction_word(0x7b, 11, 12) == 0x04c5b07b,
        "scratchpad mvin must match RoCC word and operand layout");
  const auto decoded_scratch = tisa::decode(program, scratch);
  check(decoded_scratch.instruction == "mvin" &&
            decoded_scratch.operands == scratch_args,
        "scratchpad operands must round trip");
  auto result = tisa::execute(program, decoded_scratch.instruction,
                              decoded_scratch.operands, state);
  set_tile(expected, "spad", 1, {0, 0, 1, 0});
  set_tile(expected, "spad", 2, {3, 0, 0, 0});
  check(static_cast<bool>(result) && state == expected,
        "decoded scratchpad command must update only its selected region");

  run_encoded(program, state, "config_mvin", {8, 0});
  expected.at("load_stride")[0] = 8;
  const std::vector<tisa::Integer> acc_args{0x2000, 3, 2, 1, 1};
  auto acc = tisa::encode(program, "mvin", acc_args);
  check(acc.rs1 == 0x2000 && acc.rs2 == 0x0002000180000003ULL &&
            acc.encode_instruction_word(0x7b, 11, 12) ==
                scratch.encode_instruction_word(0x7b, 11, 12),
        "accumulator mvin must select bit 31 with the same instruction word");
  const auto decoded_acc = tisa::decode(program, acc);
  check(decoded_acc.instruction == "mvin" && decoded_acc.operands == acc_args,
        "accumulator operands must round trip");
  result = tisa::execute(program, decoded_acc.instruction, decoded_acc.operands,
                         state);
  set_tile(expected, "acc", 1, {0, 0, 1000, 0});
  set_tile(expected, "acc", 2, {3000, 0, 0, 0});
  check(static_cast<bool>(result) && state == expected,
        "decoded accumulator command must update only its selected region");

  const std::vector<tisa::Integer> scratch_store_args{0x100a, 3, 2, 1, 0, 0};
  const auto scratch_store = tisa::encode(program, "mvout", scratch_store_args);
  check(scratch_store.funct == 3 && scratch_store.rs1 == 0x100a &&
            scratch_store.rs2 == 0x0002000100000003ULL &&
            scratch_store.encode_instruction_word(0x7b, 11, 12) == 0x06c5b07b,
        "scratchpad mvout must match RoCC word and operand layout");
  const auto decoded_scratch_store = tisa::decode(program, scratch_store);
  check(decoded_scratch_store.instruction == "mvout" &&
            decoded_scratch_store.operands == scratch_store_args,
        "scratchpad store operands must round trip");
  result = tisa::execute(program, decoded_scratch_store.instruction,
                         decoded_scratch_store.operands, state);
  set_tile(expected, "dram_i8", 2, {0, 0, 1, 55});
  set_tile(expected, "dram_i8", 3, {3, 66, 0, 0});
  check(static_cast<bool>(result) && state == expected,
        "decoded scratchpad store must preserve neighboring host values");

  run_encoded(program, state, "config_mvout", {8});
  expected.at("store_stride")[0] = 8;
  const std::vector<tisa::Integer> acc_store_args{0x2018, 3, 2, 1, 1, 1};
  auto acc_store = tisa::encode(program, "mvout", acc_store_args);
  check(acc_store.funct == 3 && acc_store.rs1 == 0x2018 &&
            acc_store.rs2 == 0x00020001a0000003ULL &&
            acc_store.encode_instruction_word(0x7b, 11, 12) ==
                scratch_store.encode_instruction_word(0x7b, 11, 12),
        "full-width accumulator mvout must set bits 29 and 31");
  const auto decoded_acc_store = tisa::decode(program, acc_store);
  check(decoded_acc_store.instruction == "mvout" &&
            decoded_acc_store.operands == acc_store_args,
        "accumulator store operands must round trip");
  result = tisa::execute(program, decoded_acc_store.instruction,
                         decoded_acc_store.operands, state);
  set_tile(expected, "dram_i32", 1, {0, 0, 1000, 4444});
  set_tile(expected, "dram_i32", 2, {3000, 5555, 0, 0});
  check(static_cast<bool>(result) && state == expected,
        "decoded full-width store must preserve neighboring host values");

  acc_store.rs2 &= ~(1ULL << 29);
  const auto scaled_store = tisa::decode(program, acc_store);
  result = tisa::execute(program, scaled_store.instruction,
                         scaled_store.operands, state);
  check(result.fault == tisa::Fault::kPrecondition && state == expected,
        "scaled accumulator readback is outside the profile");

  result = tisa::execute(program, "mvin", {0x1000, 3, 2, 1, 1}, state);
  check(result.fault == tisa::Fault::kPrecondition && state == expected,
        "selected branch must reject an address from the other region");
  result = tisa::execute(program, "mvin", {0x2004, 3, 2, 1, 1}, state);
  check(result.fault == tisa::Fault::kPrecondition && state == expected,
        "selected branch must reject an unaligned host address");

  acc.rs2 |= 1ULL << 30;
  try {
    tisa::decode(program, acc);
  } catch (const std::invalid_argument&) {
    return;
  }
  check(false, "overwrite-only profile must reject the accumulator-add flag");
}

void test_gemmini(const tisa::ValidatedProgram& program) {
  auto initial = make_empty_state(program);
  set_tile(initial, "dram_i8", 0, {1, 2, -3, 4});
  set_tile(initial, "dram_i8", 1, {5, -6, 7, 8});
  set_tile(initial, "dram_i8", 2, {1, -2, 3, -4});
  set_tile(initial, "dram_i32", 0, {100, 100, 100, 100});
  set_tile(initial, "dram_i32", 1, {2147483640, -4, 7, -20});

  tisa::State state = initial;
  auto result = tisa::execute(program, "matmul_compute_preloaded",
                              {0, 2, 2, 0, 2, 2}, state);
  check(result.fault == tisa::Fault::kPrecondition && state == initial,
        "compute before preload must preserve state");

  const auto step = [&](const std::string& name,
                        std::vector<tisa::Integer> args) {
    run_encoded(program, state, name, args);
  };
  step("mvin", {0x1000, 8, 2, 2, 0});
  step("mvin", {0x1008, 12, 2, 2, 0});
  step("config_mvin", {8, 0});
  step("mvin", {0x2000, 4, 2, 2, 1});
  step("matmul_preload", {10, 2, 2, 0x80000004, 2, 2});

  tisa::State expected = initial;
  set_tile(expected, "spad", 4, {1, 2, -3, 4});
  set_tile(expected, "spad", 6, {1, -2, 3, -4});
  set_tile(expected, "acc", 2, {100, 100, 100, 100});
  expected.at("load_stride")[0] = 8;
  expected.at("preload_row")[0] = 10;
  expected.at("preload_rows")[0] = 2;
  expected.at("preload_cols")[0] = 2;
  expected.at("output_c")[0] = 4;
  expected.at("output_rows")[0] = 2;
  expected.at("output_cols")[0] = 2;
  check(state == expected,
        "preload should save addresses without reading weights");

  step("config_mvin", {2, 0});
  step("mvin", {0x1004, 10, 2, 2, 0});
  step("matmul_compute_preloaded", {8, 2, 2, 12, 2, 2});
  expected.at("load_stride")[0] = 2;
  set_tile(expected, "spad", 5, {5, -6, 7, 8});
  set_tile(expected, "weights", 0, {5, -6, 7, 8});
  set_tile(expected, "acc", 2, {20, 8, 16, 46});
  expected.at("weights_ready")[0] = 1;
  check(state == expected, "compute should load B and overwrite C with A*B+D");

  step("matmul_preload", {12, 2, 2, 0xc0000004, 2, 2});
  step("matmul_compute_accumulated", {8, 2, 2, 0xffffffff, 2, 2});
  step("config_mvout", {8});
  step("mvout", {0x2030, 4, 2, 2, 1, 1});
  step("config_mvout", {2});
  step("mvout", {0x101c, 8, 2, 2, 0, 0});
  expected.at("preload_row")[0] = 12;
  expected.at("accumulate")[0] = 1;
  set_tile(expected, "acc", 2, {39, 18, 29, 96});
  set_tile(expected, "dram_i32", 3, {39, 18, 29, 96});
  set_tile(expected, "dram_i8", 7, {1, 2, -3, 4});
  check(state == expected,
        "compute should reuse B, accumulate, and support readback");

  step("config_mvin", {8, 0});
  step("mvin", {0x2010, 6, 2, 2, 1});
  step("matmul_preload", {10, 2, 2, 0xc0000006, 2, 2});
  step("matmul_compute_preloaded", {8, 2, 2, 0xffffffff, 2, 2});
  expected.at("load_stride")[0] = 8;
  expected.at("preload_row")[0] = 10;
  expected.at("output_c")[0] = 6;
  set_tile(expected, "acc", 3, {-2147483637, 6, 20, 30});
  check(state == expected, "accumulation should wrap at the i32 boundary");

  result = tisa::execute(program, "matmul_preload", {0, 2, 2, 0x80000008, 2, 2},
                         state);
  check(result.fault == tisa::Fault::kPrecondition && state == expected,
        "invalid destinations must preserve state");
}

void test_load_channels(const tisa::ValidatedProgram& program) {
  auto state = make_empty_state(program);
  set_tile(state, "dram_i8", 0, {11, 12, 21, 22});
  set_tile(state, "dram_i8", 1, {31, 32, 41, 42});
  set_tile(state, "dram_i8", 2, {51, 52, 61, 62});
  set_tile(state, "dram_i32", 0, {1000, 2000, 3000, 4000});
  set_tile(state, "dram_i32", 1, {5000, 6000, 7000, 8000});
  auto expected = state;

  const auto config2 = tisa::encode(program, "config_mvin", {4, 1});
  const auto config3 = tisa::encode(program, "config_mvin", {6, 2});
  check(config2.funct == 0 && config2.rs1 == 0x3f80000000020109ULL &&
            config2.rs2 == 4 && config3.funct == 0 &&
            config3.rs1 == 0x3f80000000020111ULL && config3.rs2 == 6,
        "config_mvin must encode the channel in rs1 bits 3 and 4");
  run_encoded(program, state, "config_mvin", {4, 1});
  run_encoded(program, state, "config_mvin", {6, 2});
  expected.at("load_stride") = {2, 4, 6};

  const std::vector<tisa::Integer> args{0x1000, 0, 2, 2, 0};
  const auto primary = tisa::encode(program, "mvin", args);
  const auto second = tisa::encode(program, "mvin2", args);
  const auto third = tisa::encode(program, "mvin3", args);
  check(
      primary.funct == 2 && second.funct == 1 && third.funct == 14 &&
          primary.rs1 == second.rs1 && primary.rs1 == third.rs1 &&
          primary.rs2 == second.rs2 && primary.rs2 == third.rs2,
      "the load channels must share operand layout and use distinct functions");

  run_encoded(program, state, "mvin", args);
  run_encoded(program, state, "mvin2", {0x1000, 2, 2, 2, 0});
  run_encoded(program, state, "mvin3", {0x1000, 4, 2, 2, 0});
  set_tile(expected, "spad", 0, {11, 12, 21, 22});
  set_tile(expected, "spad", 1, {11, 12, 31, 32});
  set_tile(expected, "spad", 2, {11, 12, 41, 42});
  check(state == expected, "each load must use its own configured stride");

  run_encoded(program, state, "config_mvin", {8, 1});
  run_encoded(program, state, "config_mvin", {16, 2});
  run_encoded(program, state, "mvin2", {0x1000, 6, 2, 2, 0});
  run_encoded(program, state, "mvin3", {0x2000, 0, 2, 2, 1});
  expected.at("load_stride") = {2, 8, 16};
  set_tile(expected, "spad", 3, {11, 12, 51, 52});
  set_tile(expected, "acc", 0, {1000, 2000, 5000, 6000});
  check(state == expected,
        "channel reconfiguration must preserve other strides and memory");

  const auto invalid = tisa::execute(program, "config_mvin", {4, 3}, state);
  check(invalid.fault == tisa::Fault::kPrecondition && state == expected,
        "unsupported channel selector must preserve state");
}

void test_configuration(const tisa::ValidatedProgram& program) {
  auto state = make_empty_state(program);
  const auto load = tisa::encode(program, "config_mvin", {4, 0});
  const auto store = tisa::encode(program, "config_mvout", {6});
  const auto execute = tisa::encode(program, "config_ex", {1, 1, 0});
  check(
      load.funct == 0 && load.rs1 == 0x3f80000000020101ULL && load.rs2 == 4 &&
          store.funct == 0 && store.rs1 == 2 &&
          store.rs2 == 0x3f80000000000006ULL && execute.funct == 0 &&
          execute.rs1 == 0x3f80000000010104ULL &&
          execute.rs2 == 0x0001000000000000ULL,
      "configuration commands must use the Gemmini selector and field layouts");

  set_tile(state, "dram_i8", 0, {1, 2, 99, 99});
  set_tile(state, "dram_i8", 1, {3, 4, 88, 88});
  set_tile(state, "dram_i8", 2, {5, 6, 7, 8});
  set_tile(state, "dram_i8", 3, {9, 10, 11, 12});
  auto expected = state;
  run_encoded(program, state, "config_mvin", {4, 0});
  run_encoded(program, state, "mvin", {0x1000, 0, 2, 2, 0});
  run_encoded(program, state, "config_mvout", {6});
  run_encoded(program, state, "mvout", {0x1008, 0, 2, 1, 0, 0});
  expected.at("load_stride")[0] = 4;
  expected.at("store_stride")[0] = 6;
  set_tile(expected, "spad", 0, {1, 2, 3, 4});
  set_tile(expected, "dram_i8", 2, {1, 6, 7, 8});
  set_tile(expected, "dram_i8", 3, {9, 10, 3, 12});
  check(state == expected,
        "load and store must use their independent configured byte strides");
}

void test_partial_matmul(const tisa::ValidatedProgram& program) {
  auto state = make_empty_state(program);
  set_tile(state, "spad", 0, {99, 99, 2, 12});
  set_tile(state, "spad", 1, {5, 13, 99, 99});
  set_tile(state, "spad", 2, {3, 14, 7, 15});
  set_tile(state, "acc", 0, {11, 22, 33, 44});
  run_encoded(program, state, "config_ex", {1, 1, 0});

  const std::vector<tisa::Integer> preload_args{4, 1, 2, 0x80000001, 1, 1};
  const std::vector<tisa::Integer> compute_args{1, 2, 1, 0xffffffff, 2, 2};
  const auto preload = tisa::encode(program, "matmul_preload", preload_args);
  const auto compute =
      tisa::encode(program, "matmul_compute_preloaded", compute_args);
  const auto reuse =
      tisa::encode(program, "matmul_compute_accumulated", compute_args);
  check(
      preload.funct == 6 && preload.rs1 == 0x0002000100000004ULL &&
          preload.rs2 == 0x0001000180000001ULL && compute.funct == 4 &&
          compute.rs1 == 0x0001000200000001ULL &&
          compute.rs2 == 0x00020002ffffffffULL && reuse.funct == 5 &&
          reuse.rs1 == compute.rs1 && reuse.rs2 == compute.rs2,
      "preload and compute must pack dimensions and addresses as Gemmini does");

  run_encoded(program, state, "matmul_preload", preload_args);
  auto expected = state;
  run_encoded(program, state, "matmul_compute_preloaded", compute_args);
  set_tile(expected, "weights", 0, {3, 0, 7, 0});
  set_tile(expected, "acc", 0, {11, 22, 41, 44});
  expected.at("weights_ready")[0] = 1;
  check(state == expected,
        "partial matmul must honor transpose, zero padding, and output shape");

  run_encoded(program, state, "matmul_preload",
              {0xffffffff, 2, 2, 0xffffffff, 2, 2});
  expected = state;
  run_encoded(program, state, "matmul_compute_preloaded", compute_args);
  set_tile(expected, "weights", 0, {0, 0, 0, 0});
  check(
      state == expected,
      "zero preload and suppressed destination must preserve the accumulator");
}

void test_output_stationary(const tisa::ValidatedProgram& program) {
  auto state = make_empty_state(program);
  set_tile(state, "spad", 0, {1, 2, -3, 4});
  set_tile(state, "spad", 1, {5, -6, 7, 8});
  set_tile(state, "spad", 2, {1, -2, 3, -4});
  run_encoded(program, state, "config_ex", {0, 0, 0});
  run_encoded(program, state, "matmul_preload", {4, 2, 2, 0xffffffff, 2, 2});
  auto expected = state;

  run_encoded(program, state, "matmul_compute_preloaded", {0, 2, 2, 2, 2, 2});
  set_tile(expected, "os_sums", 0, {20, 8, 16, 46});
  expected.at("os_ready")[0] = 1;
  check(state == expected,
        "output-stationary compute must retain A*B+D when writeback is "
        "suppressed");

  run_encoded(program, state, "matmul_preload",
              {0xffffffff, 2, 2, 0x80000002, 2, 2});
  expected = state;
  run_encoded(program, state, "matmul_compute_accumulated", {0, 2, 2, 2, 2, 2});
  set_tile(expected, "os_sums", 0, {39, 18, 29, 96});
  set_tile(expected, "acc", 1, {39, 18, 29, 96});
  check(
      state == expected,
      "output-stationary reuse must add to the retained sums and write back C");
}

void test_loop_ws(const tisa::ValidatedProgram& program) {
  auto state = make_empty_state(program);
  set_tile(state, "dram_i8", 0, {1, 2, 3, 99});
  set_tile(state, "dram_i8", 1, {4, 5, 6, 99});
  set_tile(state, "dram_i8", 2, {7, 8, 9, 10});
  set_tile(state, "dram_i8", 3, {11, 12, 99, 99});
  set_tile(state, "dram_i32", 0, {1, 2, 3, 4});
  set_tile(state, "dram_i32", 2, {-1, -1, 91, -1});
  set_tile(state, "dram_i32", 3, {-1, 92, 93, 94});
  std::fill(state.at("spad").begin(), state.at("spad").end(), -7);

  const std::vector<tisa::Integer> bounds{1, 1, 2, 0, 0, 1};
  const std::vector<tisa::Integer> launch{1, 0, 0};
  const auto encoded_bounds =
      tisa::encode(program, "loop_ws_config_bounds", bounds);
  const auto encoded_launch = tisa::encode(program, "loop_ws", launch);
  check(encoded_bounds.funct == 9 && encoded_bounds.rs1 == 0x100000000ULL &&
            encoded_bounds.rs2 == 0x200010001ULL && encoded_launch.funct == 8 &&
            encoded_launch.rs1 == 3 && encoded_launch.rs2 == 0,
        "loop bounds and launch should pack the documented Gemmini fields");
  check(tisa::encode(program, "loop_ws_config_addrs_ab", {0x1000, 0x1008})
                    .funct == 10 &&
            tisa::encode(program, "loop_ws_config_addrs_dc", {0x2000, 0x2020})
                    .funct == 11 &&
            tisa::encode(program, "loop_ws_config_strides_ab", {4, 2}).funct ==
                12 &&
            tisa::encode(program, "loop_ws_config_strides_dc", {2, 3}).funct ==
                13,
        "loop address and stride setup must use their own function codes");

  run_encoded(program, state, "config_mvin", {4, 0});
  run_encoded(program, state, "config_mvin", {2, 1});
  run_encoded(program, state, "config_mvin", {8, 2});
  run_encoded(program, state, "config_mvout", {12});
  run_encoded(program, state, "loop_ws_config_bounds", bounds);
  run_encoded(program, state, "loop_ws_config_addrs_ab", {0x1000, 0x1008});
  run_encoded(program, state, "loop_ws_config_addrs_dc", {0x2000, 0x2020});
  run_encoded(program, state, "loop_ws_config_strides_ab", {4, 2});
  run_encoded(program, state, "loop_ws_config_strides_dc", {2, 3});
  auto expected = state;
  run_encoded(program, state, "loop_ws", launch);
  set_tile(expected, "spad", 0, {1, 2, 4, 5});
  set_tile(expected, "spad", 1, {3, -7, 6, -7});
  set_tile(expected, "spad", 2, {7, 8, 9, 10});
  set_tile(expected, "spad", 3, {11, 12, -7, -7});
  set_tile(expected, "acc", 0, {59, 66, 142, 158});
  set_tile(expected, "dram_i32", 2, {59, 66, 91, 142});
  set_tile(expected, "dram_i32", 3, {158, 92, 93, 94});
  set_tile(expected, "weights", 0, {11, 12, 0, 0});
  expected.at("weights_ready")[0] = 1;
  expected.at("preload_row")[0] = 6;
  expected.at("preload_rows")[0] = 1;
  expected.at("preload_cols")[0] = 2;
  expected.at("output_c")[0] = 0;
  expected.at("output_rows")[0] = 2;
  expected.at("output_cols")[0] = 2;
  expected.at("accumulate")[0] = 1;
  check(state == expected,
        "loop_ws must accumulate across tiles, honor padding, and store C");

  run_encoded(program, state, "config_mvout", {4});
  const auto overlapping = state;
  auto result = tisa::execute(program, "loop_ws", launch, state);
  check(result.fault == tisa::Fault::kPrecondition && state == overlapping,
        "overlapping host-grid stores must preserve all state");
  run_encoded(program, state, "config_mvout", {12});

  run_encoded(program, state, "loop_ws_config_addrs_dc", {0x2000, 0x2038});
  const auto before = state;
  result = tisa::execute(program, "loop_ws", launch, state);
  check(result.fault == tisa::Fault::kOutOfBounds && state == before,
        "late host store bounds fault must preserve all state");

  run_encoded(program, state, "loop_ws_config_bounds", {2, 2, 2, 0, 0, 0});
  const auto oversized = state;
  result = tisa::execute(program, "loop_ws", launch, state);
  check(result.fault == tisa::Fault::kPrecondition && state == oversized,
        "loop tiles exceeding the buffer limits must preserve all state");
}

void test_loop_ws_transposed(const tisa::ValidatedProgram& program) {
  auto state = make_empty_state(program);
  set_tile(state, "dram_i8", 0, {1, 0, 0, 1});
  set_tile(state, "dram_i8", 2, {1, 4, 2, 5});
  set_tile(state, "dram_i8", 3, {3, 6, 99, 99});
  set_tile(state, "acc", 1, {-1, 90, -1, 91});
  const auto host_before = state.at("dram_i32");
  run_encoded(program, state, "config_ex", {1, 0, 1});
  run_encoded(program, state, "config_mvin", {2, 1});
  run_encoded(program, state, "loop_ws_config_bounds", {1, 2, 1, 0, 1, 0});
  run_encoded(program, state, "loop_ws_config_addrs_ab", {0x1000, 0x1008});
  run_encoded(program, state, "loop_ws_config_strides_ab", {2, 2});
  run_encoded(program, state, "loop_ws", {0, 0, 1});
  check(state.at("acc") == std::vector<std::int32_t>{1, 2, 4, 5, 3, 90, 6, 91,
                                                     0, 0, 0, 0, 0, 0, 0, 0} &&
            state.at("dram_i32") == host_before,
        "loop_ws must transpose B, limit the last tile, and suppress host "
        "output");

  run_encoded(program, state, "loop_ws_config_addrs_ab", {0, 0});
  run_encoded(program, state, "loop_ws", {1, 0, 1});
  check(state.at("acc") == std::vector<std::int32_t>{2, 4, 8, 10, 6, 90, 12, 91,
                                                     0, 0, 0, 0, 0, 0, 0, 0},
        "loop_ws must support reusing staged A/B and accumulating into C");
}

void test_scratchpad_store(const tisa::ValidatedProgram& program) {
  auto state = make_empty_state(program);
  std::fill(state.at("spad").begin(), state.at("spad").end(), 9);
  set_tile(state, "acc", 0, {200, 14, -300, 15});
  const auto command = tisa::encode(program, "mvout_spad", {4, 2, 0, 2, 1, 1});
  check(command.funct == 23 && command.rs1 == 0x0000000200000004ULL &&
            command.rs2 == 0x0002000180000000ULL,
        "scratchpad store must encode its destination stride and source bank");

  auto expected = state;
  expected.at("spad")[8] = 127;
  expected.at("spad")[12] = -128;
  run_encoded(program, state, "mvout_spad", {4, 2, 0, 2, 1, 1});
  check(state == expected,
        "scratchpad store must saturate accumulator values and preserve gaps");

  expected.at("spad")[10] = 127;
  expected.at("spad")[14] = 9;
  run_encoded(program, state, "mvout_spad", {5, 2, 4, 2, 1, 0});
  check(state == expected, "scratchpad copy must honor the destination stride");
  const auto fault =
      tisa::execute(program, "mvout_spad", {15, 2, 0, 2, 1, 1}, state);
  check(fault.fault == tisa::Fault::kPrecondition && state == expected,
        "out-of-bounds scratchpad store must leave state unchanged");
}

void test_loop_ws_scratchpad_chain(const tisa::ValidatedProgram& program) {
  auto state = make_empty_state(program);
  set_tile(state, "spad", 1, {1, 2, 3, 4});
  set_tile(state, "spad", 3, {2, 1, 0, 2});
  set_tile(state, "spad", 6, {3, 0, 0, 2});
  auto expected_spad = state.at("spad");
  const auto host_before = state.at("dram_i8");

  const auto setup = tisa::encode(program, "loop_ws_config_spad_ab", {2, 8});
  const auto launch = tisa::encode(program, "loop_ws_spad", {0, 0, 0, 8});
  check(setup.funct == 24 && setup.rs1 == 2 && setup.rs2 == 8 &&
            launch.funct == 8 && launch.rs1 == 0 &&
            launch.rs2 == 0x0000000800000238ULL,
        "scratchpad loop must use config 24 and the RoCC local launch bits");

  run_encoded(program, state, "loop_ws_config_bounds", {1, 1, 1, 0, 0, 0});
  run_encoded(program, state, "loop_ws_config_spad_ab", {2, 8});
  const auto before = state;
  const auto fault =
      tisa::execute(program, "loop_ws_spad", {0, 0, 0, 15}, state);
  check(fault.fault == tisa::Fault::kPrecondition && state == before,
        "an invalid C row must preserve both scratchpad and accumulator");
  run_encoded(program, state, "loop_ws_spad", {0, 0, 0, 8});
  const std::vector<std::int32_t> intermediate{2, 5, 6, 11};
  std::copy(intermediate.begin(), intermediate.end(),
            expected_spad.begin() + 16);
  check(state.at("spad") == expected_spad,
        "first matmul must write only to the explicit C rows");

  run_encoded(program, state, "loop_ws_config_spad_ab", {8, 14});
  run_encoded(program, state, "loop_ws_spad", {0, 0, 0, 14});
  const std::vector<std::int32_t> output{6, 10, 18, 22};
  std::copy(output.begin(), output.end(), expected_spad.begin() + 28);
  check(state.at("spad") == expected_spad && state.at("dram_i8") == host_before,
        "second matmul must reuse the first result directly from scratchpad");
}

void test_loop_ws_residual_add(const tisa::ValidatedProgram& program) {
  auto state = make_empty_state(program);
  std::fill(state.at("dram_i8").begin(), state.at("dram_i8").end(), 19);
  set_tile(state, "dram_i8", 0, {100, 99, -100, 99});
  set_tile(state, "dram_i8", 2, {80, 99, -50, 99});
  set_tile(state, "acc", 0, {3, 9, 7, 9});
  run_encoded(program, state, "loop_ws_config_bounds", {1, 1, 0, 0, 1, 0});
  run_encoded(program, state, "loop_ws_config_addrs_ab", {0x1000, 0x1008});
  run_encoded(program, state, "loop_ws_config_addrs_dc", {0, 0x1010});
  run_encoded(program, state, "loop_ws_config_strides_ab", {1, 1});
  run_encoded(program, state, "loop_ws_config_strides_dc", {0, 1});
  run_encoded(program, state, "config_mvout", {3});
  const auto before = state;
  const auto fault = tisa::execute(program, "loop_ws_resadd", {0}, state);
  check(fault.fault == tisa::Fault::kPrecondition && state == before,
        "residual add requires i8 accumulator load configuration");
  const auto setup = tisa::encode(program, "config_mvin_narrow", {2, 1});
  const auto launch = tisa::encode(program, "loop_ws_resadd", {1});
  check(setup.funct == 0 && setup.rs1 == 0x3f8000000002010dULL &&
            setup.rs2 == 2 && launch.funct == 8 && launch.rs1 == 0x100 &&
            launch.rs2 == 4,
        "residual add must use native narrow-load and launch fields");
  run_encoded(program, state, "config_mvin_narrow", {2, 0});
  run_encoded(program, state, "config_mvin_narrow", {2, 1});

  auto expected = state;
  expected.at("dram_i8")[16] = 127;
  expected.at("dram_i8")[19] = -128;
  set_tile(expected, "acc", 0, {180, 9, -150, 9});
  run_encoded(program, state, "loop_ws_resadd", {0});
  check(state == expected,
        "residual add must sum elementwise and saturate partial i8 writeback");

  run_encoded(program, state, "config_mvout_relu", {3});
  expected.at("store_relu")[0] = 1;
  expected.at("dram_i8")[19] = 0;
  run_encoded(program, state, "loop_ws_resadd", {1});
  check(state == expected, "residual ReLU must affect only i8 writeback");
}

void test_loop_conv_encoding(const tisa::ValidatedProgram& program) {
  auto state = make_empty_state(program);
  const auto check_encoding = [&](std::uint8_t funct, std::uint64_t rs1,
                                  std::uint64_t rs2, const std::string& name,
                                  const std::vector<tisa::Integer>& operands) {
    const auto decoded = tisa::decode(program, {funct, rs1, rs2});
    check(decoded.instruction == name && decoded.operands == operands,
          "wrong convolution field layout for " + name);
    const auto encoded = tisa::encode(program, name, operands);
    check(encoded.funct == funct && encoded.rs1 == rs1 && encoded.rs2 == rs2,
          "wrong convolution encoding for " + name);
  };
  check_encoding(15, 0x00090252, 0x0e, "loop_conv_ws",
                 {0, 1, 0, 0, 1, 0, 1, 2, 1, 2, 0, 1, 1, 1});
  check_encoding(16, 0x0004000300020001ULL, 0x0908000700060005ULL,
                 "loop_conv_ws_config_1", {1, 2, 3, 4, 5, 6, 7, 8, 9});
  check_encoding(17, 0x0005000400030201ULL, 0x0009000800070006ULL,
                 "loop_conv_ws_config_2", {1, 2, 3, 4, 5, 6, 7, 8, 9});
  check_encoding(18, 0x0004000300020001ULL, 0x0009000807060005ULL,
                 "loop_conv_ws_config_3", {1, 2, 3, 4, 5, 6, 7, 8, 9});
  check_encoding(19, 0x0005000480400601ULL, 0x0009000800070006ULL,
                 "loop_conv_ws_config_4", {513, 1, 1026, 4, 5, 6, 7, 8, 9});
  check_encoding(20, 0xfedcba9876543210ULL, 0, "loop_conv_ws_config_5",
                 {0xfedcba9876543210ULL, 0});
  check_encoding(21, 0x2000, 0x1000, "loop_conv_ws_config_6", {0x2000, 0x1000});
  run_encoded(program, state, "loop_conv_ws_config_5",
              {0xfedcba9876543210ULL, 0x00000000ffffffffULL});
  check(state.at("conv_weight_addr_hi")[0] == -19088744 &&
            state.at("conv_weight_addr_lo")[0] == 0x76543210 &&
            state.at("conv_output_addr_lo")[0] == -1,
        "configuration must preserve both halves of a 64-bit address");
}

void test_loop_conv_padded(const tisa::ValidatedProgram& program) {
  auto state = make_empty_state(program);
  const std::vector<std::int32_t> inputs{1, 2, 3, 4, 5, 6, 7, 8, 9};
  const std::vector<std::int32_t> weights{1, 2, 3, 4};
  const std::vector<std::int32_t> sums{9,  16, 23, 14, 23, 42, 52, 26,
                                       41, 72, 82, 38, 19, 28, 31, 14};
  auto& dram = state.at("dram_i8");
  std::fill(dram.begin(), dram.end(), -7);
  std::copy(inputs.begin(), inputs.end(), dram.begin());
  std::copy(weights.begin(), weights.end(), dram.begin() + 9);
  state.at("dram_i32")[0] = 5;
  run_encoded(program, state, "config_mvout", {1});
  run_encoded(program, state, "loop_conv_ws_config_1",
              {1, 3, 1, 1, 4, 4, 4, 1, 1});
  run_encoded(program, state, "loop_conv_ws_config_2",
              {0, 1, 1, 4, 2, 1, 4, 4, 1});
  run_encoded(program, state, "loop_conv_ws_config_3",
              {1, 1, 2, 2, 3, 0, 1, 1, 1});
  run_encoded(program, state, "loop_conv_ws_config_4",
              {1, 0, 0, 0, 4, 4, 1, 1, 1});
  run_encoded(program, state, "loop_conv_ws_config_6", {0x2000, 0x1000});
  const std::vector<tisa::Integer> launch{0, 0, 0, 0, 0, 0, 0,
                                          1, 0, 0, 1, 0, 0, 0};

  run_encoded(program, state, "loop_conv_ws_config_5", {0x1009, 0x1011});
  const auto before_fault = state;
  const auto fault = tisa::execute(program, "loop_conv_ws", launch, state);
  check(fault.fault == tisa::Fault::kOutOfBounds && state == before_fault,
        "late convolution write fault must roll back loads and outputs");

  run_encoded(program, state, "loop_conv_ws_config_5", {0x1009, 0x1010});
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
  run_encoded(program, state, "loop_conv_ws", launch);
  check(
      state == expected,
      "padded convolution must stage inputs, add bias, and preserve its frame");
}

void test_loop_conv_staged(const tisa::ValidatedProgram& program) {
  auto state = make_empty_state(program);
  set_tile(state, "dram_i8", 0, {1, 3, 2, 4});
  set_tile(state, "dram_i8", 1, {5, 7, 6, 8});
  set_tile(state, "dram_i8", 2, {2, -1, 1, 3});
  run_encoded(program, state, "config_mvout", {4});
  run_encoded(program, state, "loop_conv_ws_config_1",
              {2, 1, 2, 2, 1, 1, 2, 1, 0});
  run_encoded(program, state, "loop_conv_ws_config_2",
              {0, 1, 1, 2, 1, 2, 2, 1, 2});
  run_encoded(program, state, "loop_conv_ws_config_3",
              {0, 2, 1, 1, 2, 0, 0, 0, 0});
  run_encoded(program, state, "loop_conv_ws_config_4",
              {1, 0, 0, 0, 1, 2, 2, 2, 2});
  run_encoded(program, state, "loop_conv_ws_config_5", {0x1008, 0});
  run_encoded(program, state, "loop_conv_ws_config_6", {1, 0x1000});
  const std::vector<tisa::Integer> launch{1, 0, 1, 0, 1, 1, 0,
                                          0, 2, 2, 1, 0, 0, 0};
  const auto host_before = state.at("dram_i8");
  run_encoded(program, state, "loop_conv_ws", launch);
  check(state.at("dram_i8") == host_before && state.at("conv_half")[0] == 0 &&
            state.at("conv_sums")[0] == -3 && state.at("conv_sums")[33] == 24,
        "zero output address must retain the partial sums without writing host "
        "memory");

  run_encoded(program, state, "loop_conv_ws_config_5", {0, 0x1010});
  run_encoded(program, state, "loop_conv_ws_config_6", {0, 0});
  std::fill_n(state.at("dram_i8").begin(), 12, 99);
  run_encoded(program, state, "loop_conv_ws", launch);
  const std::vector<std::int32_t> output{-6, 32, -2, 48, -4, 40, 0, 56};
  check(std::equal(output.begin(), output.end(),
                   state.at("dram_i8").begin() + 16) &&
            state.at("conv_half")[0] == 1,
        "staged launches must reuse selected inputs and weights and accumulate "
        "with transposed output");
}

void test_loop_conv_pool(const tisa::ValidatedProgram& program) {
  auto state = make_empty_state(program);
  set_tile(state, "dram_i8", 0, {1, 2, 3, 4});
  state.at("dram_i8")[4] = -1;
  run_encoded(program, state, "loop_conv_ws_config_1",
              {1, 2, 1, 1, 2, 3, 2, 1, 0});
  run_encoded(program, state, "loop_conv_ws_config_2",
              {1, 1, 2, 3, 1, 1, 3, 3, 1});
  run_encoded(program, state, "loop_conv_ws_config_3",
              {0, 1, 1, 1, 2, 1, 0, 0, 0});
  run_encoded(program, state, "loop_conv_ws_config_4",
              {1, 1, 1, 1, 2, 2, 1, 1, 1});
  run_encoded(program, state, "loop_conv_ws_config_5", {0x1004, 0x1010});
  run_encoded(program, state, "loop_conv_ws_config_6", {1, 0x1000});
  std::vector<tisa::Integer> launch{1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0};
  run_encoded(program, state, "loop_conv_ws", launch);
  const std::vector<std::int32_t> pooled{0, 0, 0, 0, -1, 0, 0, 0, 0};
  check(
      std::equal(pooled.begin(), pooled.end(),
                 state.at("dram_i8").begin() + 16),
      "padded max pooling must compare negative values with zero at the edge");
  launch.back() = 1;
  run_encoded(program, state, "loop_conv_ws", launch);
  check(std::all_of(state.at("dram_i8").begin() + 16,
                    state.at("dram_i8").begin() + 25,
                    [](auto value) { return value == 0; }) &&
            state.at("conv_sums")[64] == -1 && state.at("store_relu")[0] == 1,
        "pooling must apply ReLU without changing the full-width sums");
}

void test_loop_conv_dilation(const tisa::ValidatedProgram& program) {
  auto state = make_empty_state(program);
  set_tile(state, "dram_i8", 0, {3, 4, 5, 0});
  set_tile(state, "dram_i8", 1, {100, -2, 0, 0});
  run_encoded(program, state, "config_mvout", {1});
  run_encoded(program, state, "loop_conv_ws_config_1",
              {1, 1, 1, 1, 1, 1, 1, 1, 0});
  run_encoded(program, state, "loop_conv_ws_config_2",
              {0, 1, 1, 1, 2, 1, 1, 1, 1});
  run_encoded(program, state, "loop_conv_ws_config_3",
              {0, 1, 2, 1, 3, 0, 0, 0, 0});
  run_encoded(program, state, "loop_conv_ws_config_4",
              {2, 0, 0, 0, 1, 1, 1, 1, 1});
  run_encoded(program, state, "loop_conv_ws_config_5", {0x1004, 0x1010});
  run_encoded(program, state, "loop_conv_ws_config_6", {1, 0x1000});
  run_encoded(program, state, "loop_conv_ws",
              {1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0});
  check(state.at("conv_sums")[0] == 494 && state.at("dram_i8")[16] == 127,
        "rotated, dilated kernel must preserve its i32 sum and saturate "
        "writeback");

  set_tile(state, "dram_i8", 0, {2, 3, 0, 0});
  state.at("dram_i8")[4] = 2;
  run_encoded(program, state, "loop_conv_ws_config_1",
              {1, 1, 1, 1, 1, 1, 3, 1, 0});
  run_encoded(program, state, "loop_conv_ws_config_2",
              {0, 1, 1, 3, 1, 1, 3, 1, 1});
  run_encoded(program, state, "loop_conv_ws_config_3",
              {0, 1, 1, 1, 2, 0, 0, 0, 0});
  run_encoded(program, state, "loop_conv_ws_config_4",
              {1, 0, 0, 0, 1, 3, 1, 1, 1});
  run_encoded(program, state, "loop_conv_ws",
              {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0});
  check(state.at("dram_i8")[16] == 4 && state.at("dram_i8")[17] == 0 &&
            state.at("dram_i8")[18] == 6,
        "input dilation must insert zeros between input pixels");

  set_tile(state, "dram_i8", 0, {1, 9, 3, 9});
  set_tile(state, "dram_i8", 1, {9, 9, 9, 9});
  state.at("dram_i8")[8] = 2;
  run_encoded(program, state, "loop_conv_ws_config_1",
              {1, 2, 1, 1, 1, 1, 2, 2, 0});
  run_encoded(program, state, "loop_conv_ws_config_3",
              {0, 1, 1, 1, 4, 0, 0, 0, 0});
  run_encoded(program, state, "loop_conv_ws_config_4",
              {1, 0, 0, 0, 1, 2, 1, 1, 1});
  run_encoded(program, state, "loop_conv_ws_config_5", {0x1008, 0x1010});
  run_encoded(program, state, "loop_conv_ws",
              {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0});
  check(state.at("dram_i8")[16] == 2 && state.at("dram_i8")[17] == 6 &&
            state.at("dram_i8")[18] == 6 && state.at("load_stride")[0] == 2,
        "stride-two downsample must use even input coordinates");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    check(argc == 2, "expected the Gemmini instruction file");
    const auto program = tisa::validate(tisa::load_program(argv[1]));
    test_gemmini(program);
    test_flush(program);
    test_partial_transfers(program);
    test_encoding(program);
    test_configuration(program);
    test_load_channels(program);
    test_partial_matmul(program);
    test_output_stationary(program);
    test_loop_ws(program);
    test_loop_ws_transposed(program);
    test_scratchpad_store(program);
    test_loop_ws_scratchpad_chain(program);
    test_loop_ws_residual_add(program);
    test_loop_conv_encoding(program);
    test_loop_conv_padded(program);
    test_loop_conv_staged(program);
    test_loop_conv_pool(program);
    test_loop_conv_dilation(program);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
