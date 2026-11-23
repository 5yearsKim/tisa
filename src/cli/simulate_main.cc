#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "CLI/CLI.hpp"
#include "src/cli/arguments.h"
#include "src/isa/semantics.h"
#include "src/parser/parser.h"

namespace {

std::vector<std::int32_t> parse_bank(std::string_view text) {
  std::vector<std::int32_t> values;
  if (text.empty()) {
    return values;
  }
  for (;;) {
    const auto comma = text.find(',');
    values.push_back(
        tisa::cli::parse_integer<std::int32_t>(text.substr(0, comma), true));
    if (comma == std::string_view::npos) {
      return values;
    }
    text.remove_prefix(comma + 1);
  }
}

int run_program(std::filesystem::path path, const std::string& instruction,
                const std::vector<tisa::Integer>& operands,
                const std::vector<std::string>& state_arguments) {
  // Bazel runs the binary from its runfiles tree.
  if (const char* cwd = std::getenv("BUILD_WORKING_DIRECTORY");
      cwd && path.is_relative()) {
    path = std::filesystem::path(cwd) / path;
  }
  const auto program = tisa::validate(tisa::load_program(path));

  tisa::State state;
  for (const std::string_view input : state_arguments) {
    const auto equals = input.find('=');
    if (equals == std::string_view::npos || equals == 0) {
      throw std::invalid_argument("expected BANK=VALUE,... in initial state");
    }
    auto name = std::string(input.substr(0, equals));
    if (!state.emplace(name, parse_bank(input.substr(equals + 1))).second) {
      throw std::invalid_argument("duplicate initial state bank '" + name +
                                  "'");
    }
  }
  const auto result = tisa::execute(program, instruction, operands, state);
  if (!result) {
    throw std::invalid_argument(result.message);
  }

  for (const auto& bank : program.program().banks) {
    std::cout << bank.name << '=';
    const auto& values = state.at(bank.name);
    for (std::size_t i = 0; i < values.size(); ++i) {
      if (i != 0) {
        std::cout << ',';
      }
      std::cout << values[i];
    }
    std::cout << '\n';
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  CLI::App app{"Execute one TISA instruction", "tisa"};
  app.prefix_command(CLI::PrefixCommandMode::SeparatorOnly);
  app.usage("tisa FILE INSTRUCTION [OPERAND ...] -- [BANK=VALUE,...] ...");
  app.footer("Supply the initial state after -- as BANK=v1,v2,... arguments.");
  std::string path, instruction;
  std::vector<std::uint64_t> operands;
  app.add_option("FILE", path, "TISA instruction file")->required();
  app.add_option("INSTRUCTION", instruction, "Instruction to execute")
      ->required();
  app.add_option("OPERAND", operands,
                 "Instruction operands in declaration order")
      ->transform(tisa::cli::integer_argument<std::uint64_t>(true));
  CLI11_PARSE(app, argc, argv);

  try {
    auto state_arguments = app.remaining();
    if (state_arguments.empty()) {
      throw std::invalid_argument("expected '--' before initial state");
    }
    state_arguments.erase(state_arguments.begin());
    return run_program(path, instruction, {operands.begin(), operands.end()},
                       state_arguments);
  } catch (const std::exception& error) {
    std::cerr << "tisa: " << error.what() << '\n';
    return 1;
  }
}
