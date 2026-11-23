#include <cstdint>
#include <exception>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "CLI/CLI.hpp"
#include "src/cli/arguments.h"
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

std::map<std::string, std::int32_t> parse_assumptions(
    const std::vector<std::string>& assumptions) {
  std::map<std::string, std::int32_t> scalars;
  for (const std::string_view assumption : assumptions) {
    const auto separator = assumption.find('=');
    if (separator == 0 || separator == std::string_view::npos) {
      throw std::invalid_argument("expected a BANK=VALUE assumption");
    }
    const std::string bank(assumption.substr(0, separator));
    const auto value = tisa::cli::parse_integer<std::int32_t>(
        assumption.substr(separator + 1));
    if (!scalars.emplace(bank, value).second) {
      throw std::invalid_argument("duplicate initial scalar: " + bank);
    }
  }
  return scalars;
}

}  // namespace

int main(int argc, char** argv) {
  CLI::App app{"Synthesize a sequence of TISA instructions", "tisa-synthesize"};
  app.prefix_command(CLI::PrefixCommandMode::SeparatorOnly);
  app.usage(
      "tisa-synthesize ISA GOAL [OPTIONS] [GOAL_OPERAND...] [-- IMMEDIATE...]\n"
      "tisa-synthesize --state ISA");
  app.footer("Supply additional candidate immediates after --.");
  std::string isa_path, goal_path, state_path;
  std::vector<std::uint64_t> operands;
  std::vector<std::string> assumptions, instruction_names;
  auto* isa_arg = app.add_option("ISA", isa_path, "TISA instruction file");
  app.add_option("GOAL", goal_path, "TISA file defining the goal instruction");
  app.add_option("GOAL_OPERAND", operands, "Operands to the goal instruction")
      ->transform(tisa::cli::integer_argument<std::uint64_t>());
  auto* assume =
      app.add_option("--assume", assumptions, "Fix an initial scalar bank")
          ->type_name("BANK=VALUE")
          ->expected(1)
          ->allow_extra_args(false)
          ->take_all();
  auto* instruction = app.add_option("--instruction", instruction_names,
                                     "Restrict the candidate instructions")
                          ->type_name("NAME")
                          ->expected(1)
                          ->allow_extra_args(false)
                          ->take_all();
  const auto* state =
      app.add_option("--state", state_path, "Print the state layout of an ISA")
          ->type_name("ISA")
          ->excludes(isa_arg, assume, instruction);

  try {
    app.parse(argc, argv);
    const auto trailing = app.remaining();
    if (state->count()) {
      if (!trailing.empty()) {
        throw CLI::ExtrasError(trailing);
      }
      print_state(tisa::load_program(state_path));
      return 0;
    }
    if (isa_path.empty() || goal_path.empty()) {
      throw CLI::RequiredError("ISA and GOAL, or --state ISA");
    }
    const auto isa = tisa::validate(tisa::load_program(isa_path));
    const auto specification = tisa::validate(tisa::load_program(goal_path));
    const auto& goal_instructions = specification.program().instructions;
    if (goal_instructions.size() != 1) {
      throw std::invalid_argument("the goal file must define one instruction");
    }
    const auto goal =
        tisa::lower_instruction(specification, goal_instructions.front().name);

    const std::vector<tisa::Integer> goal_operands(operands.begin(),
                                                   operands.end());
    const auto initial_scalars = parse_assumptions(assumptions);
    const std::set<std::string> selected_instructions(instruction_names.begin(),
                                                      instruction_names.end());
    auto immediates = goal_operands;
    for (std::size_t i = 1; i < trailing.size(); ++i) {
      immediates.emplace_back(
          tisa::cli::parse_integer<std::uint64_t>(trailing[i]));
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
        std::cout << ' ' << std::get<tisa::Integer>(operand);
      }
      std::cout << '\n';
    }
    return 0;
  } catch (const CLI::ParseError& error) {
    return app.exit(error);
  } catch (const std::exception& error) {
    std::cerr << "tisa-synthesize: " << error.what() << '\n';
    return 1;
  }
}
