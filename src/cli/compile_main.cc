#include <charconv>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string_view>

#include "src/core/matmul.h"
#include "src/parser/parser.h"
#include "src/targets/gemmini/gemmini.h"

namespace {

unsigned parse_unsigned(std::string_view text) {
  unsigned value = 0;
  const auto end = text.data() + text.size();
  const auto result = std::from_chars(text.data(), end, value);
  if (result.ec != std::errc{} || result.ptr != end) {
    throw std::invalid_argument("expected an unsigned integer: " +
                                std::string(text));
  }
  return value;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 9) {
      std::cerr
          << "usage: tisa-compile ISA FUNCTION A_ROWS A_COLS B_ROWS B_COLS "
             "A_AXIS B_AXIS\n";
      return 2;
    }
    const auto isa = tisa::validate(tisa::load_program(argv[1]));
    using tisa::core::Element;
    using tisa::core::TensorType;
    const auto workload = tisa::core::make_signed_matmul(
        argv[2],
        {TensorType{Element::kI8,
                    {parse_unsigned(argv[3]), parse_unsigned(argv[4])}},
         TensorType{Element::kI8,
                    {parse_unsigned(argv[5]), parse_unsigned(argv[6])}}},
        {parse_unsigned(argv[7]), parse_unsigned(argv[8])});
    const auto kernel = tisa::codegen::generate_gemmini_kernel(isa, workload);
    std::cout << tisa::codegen::emit_gemmini_assembly(isa, kernel);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "tisa-compile: " << error.what() << '\n';
    return 1;
  }
}
