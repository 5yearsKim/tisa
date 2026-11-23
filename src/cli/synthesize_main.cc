#include <charconv>
#include <cstdint>
#include <exception>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/frontends/tisa/lower.h"
#include "src/parser/parser.h"
#include "src/synthesis/synthesize.h"

namespace {

void print_state(const tisa::Program& isa) {
  for (const auto& bank : isa.banks) {
    std::cout << bank.name << ' '
              << (bank.type.element == tisa::IntegerKind::kI8 ? "i8" : "i32")
              << ' ' << bank.size << ' ' << bank.is_register << ' ';
    if (bank.type.tile) {
      std::cout << bank.type.tile->rows << ' ' << bank.type.tile->cols;
    } else {
      std::cout << "0 0";
    }
    std::cout << '\n';
  }
}

template <typename Number>
Number parse_number(std::string_view text) {
  Number value = 0;
  const auto* end = text.data() + text.size();
  const auto result = std::from_chars(text.data(), end, value);
  if (result.ec != std::errc{} || result.ptr != end) {
    throw std::invalid_argument("expected an integer: " + std::string(text));
  }
  return value;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 3 && std::string_view(argv[1]) == "--state") {
      print_state(tisa::load_program(argv[2]));
      return 0;
    }
    if (argc < 3) {
      std::cerr << "usage: tisa-synthesize ISA GOAL [--assume=BANK=VALUE] "
                   "[--instruction=NAME] [GOAL_OPERAND ...] "
                   "[-- IMMEDIATE ...]\n";
      return 2;
    }
    const auto isa = tisa::validate(tisa::load_program(argv[1]));
    const auto specification = tisa::validate(tisa::load_program(argv[2]));
    const auto& goal_instructions = specification.program().instructions;
    if (goal_instructions.size() != 1) {
      throw std::invalid_argument("the goal file must define one instruction");
    }
    const auto goal =
        tisa::lower_instruction(specification, goal_instructions.front().name);

    std::vector<tisa::Integer> goal_operands;
    std::map<std::string, std::int32_t> initial_scalars;
    std::set<std::string> selected_instructions;
    int i = 3;
    for (; i < argc && std::string_view(argv[i]) != "--"; ++i) {
      const std::string_view argument(argv[i]);
      if (argument.substr(0, 9) == "--assume=") {
        const auto assumption = argument.substr(9);
        const auto separator = assumption.find('=');
        if (separator == 0 || separator == std::string_view::npos) {
          throw std::invalid_argument("expected a BANK=VALUE assumption");
        }
        const std::string bank(assumption.substr(0, separator));
        const auto value =
            parse_number<std::int32_t>(assumption.substr(separator + 1));
        if (!initial_scalars.emplace(bank, value).second) {
          throw std::invalid_argument("duplicate initial scalar: " + bank);
        }
      } else if (argument.substr(0, 14) == "--instruction=") {
        selected_instructions.emplace(argument.substr(14));
      } else {
        goal_operands.emplace_back(parse_number<std::uint64_t>(argument));
      }
    }
    auto immediates = goal_operands;
    for (++i; i < argc; ++i) {
      immediates.emplace_back(parse_number<std::uint64_t>(argv[i]));
    }
    std::vector<tisa::core::Transition> instructions;
    for (const auto& instruction : isa.program().instructions) {
      if (!selected_instructions.empty() &&
          !selected_instructions.count(instruction.name)) {
        continue;
      }
      try {
        instructions.push_back(tisa::lower_instruction(isa, instruction.name));
      } catch (const std::invalid_argument& error) {
        std::cerr << "skipping " << instruction.name << ": " << error.what()
                  << '\n';
      }
    }
    if (!selected_instructions.empty() &&
        instructions.size() != selected_instructions.size()) {
      throw std::invalid_argument("selected instruction is missing or unsupported");
    }
    const auto sequence = tisa::codegen::synthesize(
        instructions, goal, goal_operands, immediates, initial_scalars);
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
