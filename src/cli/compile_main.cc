#include <charconv>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string_view>

#include "src/core/matmul.h"
#include "src/parser/parser.h"
#include "src/targets/gemmini/gemmini.h"

namespace {

unsigned ParseUnsigned(std::string_view text) {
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
    const auto isa = tisa::Validate(tisa::LoadProgram(argv[1]));
    using tisa::core::Element;
    using tisa::core::TensorType;
    const auto workload = tisa::core::SignedMatmul(
        argv[2],
        {TensorType{Element::kI8,
                    {ParseUnsigned(argv[3]), ParseUnsigned(argv[4])}},
         TensorType{Element::kI8,
                    {ParseUnsigned(argv[5]), ParseUnsigned(argv[6])}}},
        {ParseUnsigned(argv[7]), ParseUnsigned(argv[8])});
    const auto kernel = tisa::codegen::GenerateGemmini(isa, workload);
    std::cout << tisa::codegen::EmitGemminiAssembly(isa, kernel);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "tisa-compile: " << error.what() << '\n';
    return 1;
  }
}
