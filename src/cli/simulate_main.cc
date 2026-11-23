#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "src/isa/semantics.h"
#include "src/parser/parser.h"

namespace {

template <typename T>
T parse_number(std::string_view text) {
  T value = 0;
  const auto input = text;
  int base = 10;
  if (text.substr(0, 2) == "0x" || text.substr(0, 2) == "0X") {
    text.remove_prefix(2);
    base = 16;
  }
  const auto result =
      std::from_chars(text.data(), text.data() + text.size(), value, base);
  if (result.ec != std::errc{} || result.ptr != text.data() + text.size()) {
    throw std::invalid_argument("invalid integer '" + std::string(input) + "'");
  }
  return value;
}

std::vector<std::int32_t> parse_bank(std::string_view text) {
  std::vector<std::int32_t> values;
  if (text.empty()) {
    return values;
  }
  for (;;) {
    const auto comma = text.find(',');
    values.push_back(parse_number<std::int32_t>(text.substr(0, comma)));
    if (comma == std::string_view::npos) {
      return values;
    }
    text.remove_prefix(comma + 1);
  }
}

int run_program(int argc, char** argv) {
  if (argc < 4) {
    throw std::invalid_argument(
        "usage: tisa FILE INSTRUCTION [OPERAND ...] -- BANK=v1,v2,... "
        "[BANK=...]");
  }

  std::filesystem::path path(argv[1]);
  // Bazel runs the binary from its runfiles tree.
  if (const char* cwd = std::getenv("BUILD_WORKING_DIRECTORY");
      cwd && path.is_relative()) {
    path = std::filesystem::path(cwd) / path;
  }
  const auto program = tisa::validate(tisa::load_program(path));

  std::vector<tisa::Integer> operands;
  int arg = 3;
  for (; arg < argc && std::string_view(argv[arg]) != "--"; ++arg) {
    operands.emplace_back(parse_number<std::uint64_t>(argv[arg]));
  }
  if (arg == argc) {
    throw std::invalid_argument("expected '--' before initial state");
  }

  tisa::State state;
  for (++arg; arg < argc; ++arg) {
    const std::string_view input(argv[arg]);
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
  const auto result = tisa::execute(program, argv[2], operands, state);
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
  try {
    return run_program(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << "tisa: " << error.what() << '\n';
    return 1;
  }
}
