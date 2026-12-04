#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/isa/semantics.h"
#include "src/parser/parser.h"

namespace {

using tisa::execute;
using tisa::Fault;
using tisa::parse;
using tisa::State;
using tisa::validate;

void check(bool condition, std::string_view message) {
  if (!condition) {
    throw std::runtime_error(std::string(message));
  }
}

State make_example_state() {
  return {{"spad", {1, 2, -3, 4, 5, -6, 7, 8}},
          {"acc", {2147483640, -4, 7, -20, 1, 2, 3, 4}},
          {"buf", {10, 20, 30, 40, 50, 60}},
          {"host_i8", std::vector<std::int32_t>(64)},
          {"softmax_scratch", std::vector<std::int32_t>(4)},
          {"host_i32", std::vector<std::int32_t>(64)}};
}

void test_transfers(const tisa::ValidatedProgram& program) {
  State state = make_example_state();
  state.at("host_i8")[60] = -9;
  state.at("host_i8")[63] = 7;
  State expected = state;
  auto result = execute(program, "load", {1, 60, 3, 2, 1}, state);
  expected.at("spad") = {1, 2, -3, 4, -9, 0, 7, 0};
  check(result && state == expected, "load must pad a strided edge tile");

  result = execute(program, "store", {0, 60, 3, 2, 1}, state);
  expected.at("host_i32")[60] = 2147483640;
  expected.at("host_i32")[63] = 7;
  check(result && state == expected, "store must write only valid i32 lanes");

  for (const auto* op : {"load", "store"}) {
    result = execute(program, op, {0, 61, 3, 2, 1}, state);
    check(result.fault == Fault::kPrecondition && state == expected,
          "out-of-bounds transfers must fault before writing");
  }
}

void test_zero(const tisa::ValidatedProgram& program) {
  State before = make_example_state();
  before.at("acc") = {9, -2, 3, 4, 5, 6, -7, 8};
  State state = before;

  auto result = execute(program, "zero", {2}, state);
  check(result.fault == Fault::kPrecondition && state == before,
        "zero precondition fault must preserve state");

  result = execute(program, "zero", {-1}, state);
  check(result.fault == Fault::kInvalidOperands && state == before,
        "zero must reject an invalid u32 operand");

  result = execute(program, "zero", {}, state);
  check(result.fault == Fault::kInvalidOperands && state == before,
        "zero must reject the wrong number of operands");

  result = execute(program, "zero", {0}, state);
  check(static_cast<bool>(result), result.message);
  State expected = before;
  expected.at("acc") = {0, 0, 0, 0, 5, 6, -7, 8};
  check(state == expected, "zero must clear only the selected accumulator");

  result = execute(program, "mma", {0, 0, 1}, state);
  check(static_cast<bool>(result), result.message);
  expected.at("acc") = {19, 10, 13, 50, 5, 6, -7, 8};
  check(state == expected,
        "mma must accumulate into the tile zero initialized");
}

void test_mma(const tisa::ValidatedProgram& program) {
  const State before = make_example_state();
  State state = before;

  auto result = execute(program, "mma", {0, 2, 1}, state);
  check(result.fault == Fault::kPrecondition && state == before,
        "mma precondition fault must preserve state");

  result = execute(program, "mma", {0, 0, 1}, state);
  check(static_cast<bool>(result), result.message);
  State expected = before;
  expected.at("acc") = {-2147483637, 6, 20, 30, 1, 2, 3, 4};
  check(state == expected, "mma must wrap and preserve all other tiles");

  state = before;
  state.at("acc")[0] = -2147483648;
  result = execute(program, "mma", {0, 0, 0}, state);
  check(static_cast<bool>(result), result.message);
  expected.at("acc") = {2147483643, 6, -8, -10, 1, 2, 3, 4};
  check(state == expected,
        "mma must accept aliasing and wrap negative overflow");
}

void test_slice_copy(const tisa::ValidatedProgram& program) {
  const State before = make_example_state();
  State state = before;

  auto result = execute(program, "slice_copy", {3, 0, 4}, state);
  check(result.fault == Fault::kPrecondition && state == before,
        "out-of-bounds destination must fault without a write");

  result = execute(program, "slice_copy", {0, 4294967295u, 1}, state);
  check(result.fault == Fault::kPrecondition && state == before,
        "slice bounds arithmetic must not wrap");

  result = execute(program, "slice_copy", {6, 6, 0}, state);
  check(static_cast<bool>(result) && state == before,
        "empty slices are valid at the end of a buffer");

  result = execute(program, "slice_copy", {1, 0, 4}, state);
  check(static_cast<bool>(result), result.message);
  State expected = before;
  expected.at("buf") = {10, 10, 20, 30, 40, 60};
  check(state == expected,
        "overlapping copy must read the original slice and preserve its frame");
}

void reject(std::string_view source, std::string_view error) {
  try {
    validate(parse(source));
  } catch (const std::invalid_argument& exception) {
    check(std::string_view(exception.what()).find(error) !=
              std::string_view::npos,
          exception.what());
    return;
  }
  throw std::runtime_error("accepted invalid specification: " +
                           std::string(error));
}

void test_validation() {
  reject(R"(isa sample with state {
    instruction noop() { requires 0 < 1 reads none writes none }
  })",
         "line 1:12: 'with state' requires exactly one top-level state import (found 0)");
  reject(R"(import state from "first.tisa"
import state from "second.tisa"
isa sample with state {
    instruction noop() { requires 0 < 1 reads none writes none }
})",
         "line 3:12: 'with state' requires exactly one top-level state import (found 2)");

  reject(R"(
    state { acc: Tile<i32, 1, 1>[2] }
    instruction bad(c: u32) {
      requires c <= 2
      reads none
      writes $acc[c]
      ensures $acc'[c] = [[0]]
    }
  )",
         "out-of-bounds");

  reject(R"(
    state { buf: i8[6] }
    instruction bad(src: u32) {
      requires src < 2
      reads $buf[0 : 1]
      writes $buf[0 : 1]
      ensures $buf'[0 : 1] = $buf[src : src + 1]
    }
  )",
         "outside declared reads");

  reject(R"(
    state { buf: i8[6] }
    instruction bad() {
      requires 0 < 1
      reads $buf[0 : 1]
      writes $buf[0 : 2]
      ensures $buf'[0 : 1] = $buf[0 : 1]
    }
  )",
         "missing equation targets");

  reject(R"(
    state { buf: i8[6] }
    instruction bad() {
      requires 0 < 1
      reads $buf[0 : 3]
      writes $buf[0 : 3]
      ensures $buf'[0 : 2] = $buf[0 : 2]
      ensures $buf'[1 : 3] = $buf[1 : 3]
    }
  )",
         "overlapping equation targets");

  reject(R"(
    state { buf: i8[6] }
    instruction bad() {
      requires 0 < 1
      reads $buf[0 : 2]
      writes $buf[0 : 2]
      ensures $buf'[0 : 2] = $buf[0 : 1]
    }
  )",
         "slice length mismatch");

  reject("state { buf: i8[6] } @", "line 1:");

  reject(R"(
    state { bank: i32 }
    instruction bad(a: u32) {
      requires a < 2
      reads none
      writes $bank
      ensures $bank' = scalar(a)
      encoding {
        format rocc_rs1_rs2
        funct = 1
        rs1 = a
        rs2 = 0
        rs2[31:32] = 1
      }
    }
  )",
         "overlapping encoding fields");

  reject(R"(
    state { bank: i32 }
    instruction bad(a: u32) {
      requires a <= 2
      reads none
      writes $bank
      ensures $bank' = scalar(a)
      encoding {
        format rocc_rs1_rs2
        funct = 1
        rs1 = 0
        rs2[0:1] = a
        rs2[1:64] = 0
      }
    }
  )",
         "can exceed its encoding field");

  reject(R"(
    state { tiles: Tile<i8, 2, 2>[2] }
    instruction bad() {
      requires 0 < 1
      reads $tiles[0]
      writes $tiles[1]
      ensures $tiles'[1] = $tiles[1 : 3, 0 : 2]
    }
  )",
         "outside declared reads");

  reject(R"(
    state { tiles: Tile<i8, 2, 2>[2] }
    instruction bad() {
      requires 0 < 1
      reads $tiles[0]
      writes $tiles[1 : 3, 0 : 1]
      ensures $tiles'[1 : 3, 0 : 1] = $tiles[0 : 1, 0 : 2]
    }
  )",
         "rectangle shape mismatch");

  reject(R"(
    state { ptr: i32 acc: Tile<i32, 1, 1>[2] }
    instruction bad() {
      requires 0 <= $ptr && $ptr < 2
      reads none
      writes $acc[$ptr]
      ensures $acc'[$ptr] = [[0]]
    }
  )",
         "scalar read is outside declared reads");

  reject(R"(
    state { ptr: i32 acc: Tile<i32, 1, 1>[2] }
    instruction bad() {
      requires $ptr < 2
      reads $ptr
      writes $acc[$ptr]
      ensures $acc'[$ptr] = [[0]]
    }
  )",
         "out-of-bounds");

  reject(R"(
    state { ptr: i32 }
    instruction bad() {
      requires ptr < 2
      reads $ptr
      writes $ptr
      ensures $ptr' = scalar(0)
    }
  )",
         "unknown operand or local binding 'ptr'");
}

void test_state_names() {
  const auto program = validate(parse(R"(
    state { current: i32 saved: i32 }
    instruction copy_with_offset(current: u32) {
      let saved = $current + current
      requires current < 4
      reads $current
      writes $saved
      ensures $saved' = scalar(saved)
    }
  )"));
  State state{{"current", {10}}, {"saved", {21}}};
  const auto result = execute(program, "copy_with_offset", {3}, state);
  check(static_cast<bool>(result), result.message);
  check(state == State{{"current", {10}}, {"saved", {13}}},
        "state references, operands, and locals must resolve independently");
}

void test_bounded_loops() {
  const auto program = validate(parse(R"(
    state { tiles: Tile<i32, 1, 1>[2] }
    instruction add_sum(n: u32) {
      def tile_at(slot) { $tiles[slot] }
      requires n <= 2
      reads $tiles[0], $tiles[1]
      writes within $tiles[0], $tiles[1]
      for i in 0 : n limit 2 {
        ensures $tiles'[i] = tile_at(i) + sum k in 0 : n limit 2 { tile_at(k) }
      }
    }
    instruction reduce(n: u32) {
      requires n <= 2
      reads $tiles[0], $tiles[1]
      writes $tiles[0]
      ensures $tiles'[0] = sum k in 0 : n limit 2 { $tiles[k] }
    }
    instruction reduce_indexed() {
      requires 0 == 0
      reads $tiles[0], $tiles[1]
      writes $tiles[0]
      ensures $tiles'[0] = sum k in 0 : 2 limit 2 {
        let square = k * k
        $tiles[square]
      }
    }
  )"));
  const State before{{"tiles", {1, 4}}};
  auto state = before;
  auto result = execute(program, "add_sum", {0}, state);
  check(static_cast<bool>(result) && state == before,
        "an empty for must write nothing");
  result = execute(program, "add_sum", {2}, state);
  check(static_cast<bool>(result) && state == State{{"tiles", {6, 9}}},
        "each iteration and reduction must read the original tiles");
  result = execute(program, "reduce", {0}, state);
  check(static_cast<bool>(result) && state == State{{"tiles", {0, 9}}},
        "an empty sum must return a zero tile");
  result = execute(program, "reduce_indexed", {}, state);
  check(static_cast<bool>(result) && state == State{{"tiles", {9, 9}}},
        "reduction bounds must preserve proofs for enumerable index products");

  reject(R"(
    state { tile: Tile<i32, 1, 1>[1] }
    instruction duplicate() {
      requires 0 < 1
      reads none
      writes $tile[0]
      for i in 0 : 2 limit 2 {
        ensures $tile'[0] = [[0]]
      }
    }
  )",
         "overlapping equation targets");
  reject(R"(
    state { tile: Tile<i32, 1, 1>[3] }
    instruction unbounded(n: u32) {
      requires n <= 3
      reads none
      writes within $tile[0], $tile[1], $tile[2]
      for i in 0 : n limit 2 {
        ensures $tile'[i] = [[0]]
      }
    }
  )",
         "loop can exceed its declared limit");
  reject(R"(
    state { tile: Tile<i32, 1, 1>[1] }
    instruction empty_max(n: u32) {
      requires n <= 1
      reads none
      writes $tile[0]
      ensures $tile'[0] = max i in 0 : n limit 1 { [[-4]] }
    }
  )",
         "max requires a nonempty range");
}

void test_atomic_equations() {
  const auto program = validate(parse(R"(
    state { acc: Tile<i32, 1, 1>[2] }
    instruction swap() {
      requires 0 < 1
      reads $acc[0], $acc[1]
      writes $acc[0], $acc[1]
      ensures $acc'[0] = $acc[1]
      ensures $acc'[1] = $acc[0]
    }
    instruction fail() {
      requires 0 < 1
      reads none
      writes $acc[0], $acc[1]
      ensures $acc'[0] = [[5]]
      ensures $acc'[1] = [[18446744073709551620]]
    }
    instruction wrap() {
      requires 0 < 1
      reads none
      writes $acc[0]
      ensures $acc'[0] = wrap_i32([[18446744073709551620]])
    }
  )"));

  const State before{{"acc", {7, 31}}};
  State state = before;
  auto result = execute(program, "fail", {}, state);
  check(result.fault == Fault::kUnrepresentable && state == before,
        "a late assignment fault must leave every target untouched");

  result = execute(program, "swap", {}, state);
  check(static_cast<bool>(result) && state == State{{"acc", {31, 7}}},
        "all equations must read the pre-state");

  result = execute(program, "wrap", {}, state);
  check(static_cast<bool>(result) && state == State{{"acc", {4, 7}}},
        "mathematical integers can exceed host integer widths");
}

void test_guard_validation() {
  reject(R"(
    state { tiles: Tile<i8, 1, 1>[2] }
    instruction bad(i: u32) {
      requires i <= 2
      reads $tiles[0], $tiles[1]
      writes $tiles[0]
      ensures $tiles'[0] = if i <= 2 { $tiles[i] } else { [[0]] }
    }
  )",
         "out-of-bounds");

  reject(R"(
    state { tiles: Tile<i8, 1, 1>[1] }
    instruction bad(i: u32) {
      requires i <= 1
      reads none
      writes $tiles[0]
      ensures $tiles'[0] = if i == 0 { [[1]] } else { [[1, 2]] }
    }
  )",
         "same fixed tile shape");
}

void test_instruction_imports(const char* entry, const char* cycle) {
  const auto program = validate(tisa::load_program(entry));
  check(program.program().instructions.size() == 2,
        "a file reached by two import paths must be loaded once");
  State state{{"instructions", {0}}};
  const auto result = execute(program, "set_two", {}, state);
  check(static_cast<bool>(result) && state == State{{"instructions", {2}}},
        "a module variant can use a base instruction from a relative import");

  reject(R"(
    state { value: i32 }
    import instructions from "base.tisa"
  )",
         "instruction imports require loading a program file");

  try {
    tisa::load_program(cycle);
  } catch (const std::invalid_argument& error) {
    check(std::string_view(error.what()).find("cyclic instruction import") !=
              std::string_view::npos,
          error.what());
    return;
  }
  throw std::runtime_error("accepted a cyclic instruction import");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    check(argc == 4, "expected sample and import fixtures");
    const auto program = validate(tisa::load_program(argv[1]));
    test_zero(program);
    test_transfers(program);
    test_mma(program);
    test_slice_copy(program);
    test_validation();
    test_state_names();
    test_bounded_loops();
    test_atomic_equations();
    test_guard_validation();
    test_instruction_imports(argv[2], argv[3]);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
