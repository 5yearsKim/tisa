#include <algorithm>
#include <charconv>
#include <cstddef>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string_view>

#include "src/frontends/tisa/lower.h"
#include "src/parser/parser.h"
#include "src/synthesis/synthesize.h"

namespace {

std::size_t ParseUnsigned(std::string_view text) {
  std::size_t value = 0;
  const auto* end = text.data() + text.size();
  const auto result = std::from_chars(text.data(), end, value);
  if (result.ec != std::errc{} || result.ptr != end) {
    throw std::invalid_argument("expected an unsigned integer: " +
                                std::string(text));
  }
  return value;
}

tisa::codegen::TensorBinding BindTile(const tisa::Program& program,
                                      std::string_view bank_name,
                                      std::size_t slot,
                                      tisa::core::Element type) {
  const auto bank = std::find_if(
      program.banks.begin(), program.banks.end(),
      [&](const tisa::Bank& candidate) { return candidate.name == bank_name; });
  const auto element = type == tisa::core::Element::kI8
                           ? tisa::IntegerKind::kI8
                           : tisa::IntegerKind::kI32;
  if (bank == program.banks.end() || !bank->type.tile ||
      bank->type.element != element || slot >= bank->size) {
    throw std::invalid_argument("invalid tile binding in bank " +
                                std::string(bank_name));
  }
  const auto [rows, cols] = *bank->type.tile;
  return {bank->name, slot * bank->ElementsPerSlot(), {type, {rows, cols}}};
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const std::string_view mode = argc >= 3 ? argv[2] : "";
    if (argc < 6 || (mode != "matmul" && mode != "matmul-accumulate")) {
      std::cerr << "usage: tisa-synthesize ISA {matmul|matmul-accumulate} "
                   "A_SLOT B_SLOT C_SLOT [IMMEDIATE ...]\n";
      return 2;
    }
    const auto isa = tisa::Validate(tisa::LoadProgram(argv[1]));
    const auto& program = isa.program();
    const auto a = ParseUnsigned(argv[3]);
    const auto b = ParseUnsigned(argv[4]);
    const auto c = ParseUnsigned(argv[5]);
    using tisa::core::Element;
    const auto goal =
        tisa::codegen::MatmulGoal(BindTile(program, "spad", a, Element::kI8),
                                  BindTile(program, "spad", b, Element::kI8),
                                  BindTile(program, "acc", c, Element::kI32),
                                  mode == "matmul-accumulate");
    std::vector<tisa::Integer> immediates{a, b, c};
    for (int i = 6; i < argc; ++i) {
      immediates.emplace_back(ParseUnsigned(argv[i]));
    }
    std::vector<tisa::core::Transition> instructions;
    for (const auto& instruction : program.instructions) {
      try {
        instructions.push_back(tisa::LowerInstruction(isa, instruction.name));
      } catch (const std::invalid_argument& error) {
        std::cerr << "skipping " << instruction.name << ": " << error.what()
                  << '\n';
      }
    }
    const auto sequence =
        tisa::codegen::Synthesize(instructions, goal, immediates);
    if (!sequence) {
      std::cerr << "no proved sequence within the two-instruction search\n";
      return 1;
    }
    for (const auto& invocation : *sequence) {
      std::cout << invocation.instruction;
      for (const auto& operand : invocation.operands) {
        std::cout << ' ' << operand;
      }
      std::cout << '\n';
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "tisa-synthesize: " << error.what() << '\n';
    return 1;
  }
}
