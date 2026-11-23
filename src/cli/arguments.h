#ifndef TISA_CLI_ARGUMENTS_H_
#define TISA_CLI_ARGUMENTS_H_

#include <charconv>
#include <stdexcept>
#include <string>
#include <string_view>

#include "CLI/CLI.hpp"

namespace tisa::cli {

template <typename Number>
Number parse_integer(std::string_view input, bool allow_hex = false) {
  auto text = input;
  int base = 10;
  if (allow_hex && (text.substr(0, 2) == "0x" || text.substr(0, 2) == "0X")) {
    text.remove_prefix(2);
    base = 16;
  }
  Number value = 0;
  const auto* end = text.data() + text.size();
  const auto result = std::from_chars(text.data(), end, value, base);
  if (result.ec != std::errc{} || result.ptr != end) {
    throw std::invalid_argument("invalid integer '" + std::string(input) + "'");
  }
  return value;
}

// CLI11 normally infers the base from the prefix. Normalize the existing
// input syntax so that leading zeroes still denote decimal values.
template <typename Number>
CLI::Validator integer_argument(bool allow_hex = false) {
  return CLI::Validator(
      [allow_hex](std::string& text) -> std::string {
        try {
          text = std::to_string(parse_integer<Number>(text, allow_hex));
          return {};
        } catch (const std::invalid_argument& error) {
          return error.what();
        }
      },
      "");
}

}  // namespace tisa::cli

#endif  // TISA_CLI_ARGUMENTS_H_
