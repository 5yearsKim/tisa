#include <array>
#include <exception>
#include <iostream>
#include <string>

#include "CLI/CLI.hpp"
#include "src/cli/arguments.h"
#include "src/core/matmul.h"
#include "src/parser/parser.h"
#include "src/targets/gemmini/gemmini.h"

int main(int argc, char** argv) {
  CLI::App app{"Synthesize a Gemmini matmul and emit RV64 assembly",
               "tisa-compile"};
  std::string isa_path, function;
  std::array<unsigned, 2> a_shape{}, b_shape{};
  tisa::core::ContractionAxes axes{};
  const auto decimal = tisa::cli::integer_argument<unsigned>();
  const auto add_unsigned = [&](const char* name, unsigned& value,
                                const char* description) {
    app.add_option(name, value, description)->required()->transform(decimal);
  };
  app.add_option("ISA", isa_path, "TISA instruction file")->required();
  app.add_option("FUNCTION", function, "Workload function name")->required();
  add_unsigned("A_ROWS", a_shape[0], "Rows in A");
  add_unsigned("A_COLS", a_shape[1], "Columns in A");
  add_unsigned("B_ROWS", b_shape[0], "Rows in B");
  add_unsigned("B_COLS", b_shape[1], "Columns in B");
  add_unsigned("A_AXIS", axes[0], "Contraction axis in A");
  add_unsigned("B_AXIS", axes[1], "Contraction axis in B");
  CLI11_PARSE(app, argc, argv);

  try {
    const auto isa = tisa::validate(tisa::load_program(isa_path));
    using tisa::core::Element;
    using tisa::core::TensorType;
    const auto workload = tisa::core::make_signed_matmul(
        function,
        {TensorType{Element::kI8, {a_shape[0], a_shape[1]}},
         TensorType{Element::kI8, {b_shape[0], b_shape[1]}}},
        axes);
    const auto commands =
        tisa::codegen::synthesize_gemmini_matmul(isa, workload);
    std::cout << tisa::codegen::emit_gemmini_assembly(
        isa, commands, tisa::codegen::gemmini_buffer_sizes(workload));
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "tisa-compile: " << error.what() << '\n';
    return 1;
  }
}
