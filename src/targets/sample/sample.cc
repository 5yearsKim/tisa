#include "src/targets/sample/sample.h"

#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace tisa::codegen {
namespace {

std::size_t checked_size(const verification::TensorBinding& binding,
                         std::string_view bank, core::Element element) {
  const auto [rows, cols] = binding.type.shape;
  if (binding.storage != bank || binding.type.element != element || rows == 0 ||
      cols == 0 || binding.offset > 64 || cols > (64 - binding.offset) / rows) {
    throw std::invalid_argument("sample export requires host tensor bindings");
  }
  return rows * cols;
}

bool can_emit(const verification::VerificationStep& step) {
  const auto& name = step.instruction.name;
  const auto& args = step.operands;
  if (name == "load" || name == "store") {
    if (args.size() != 5) return false;
    const auto& slot = args[0];
    const auto& offset = args[1];
    const auto& stride = args[2];
    const auto& rows = args[3];
    const auto& cols = args[4];
    return slot >= 0 && slot < 2 && offset >= 0 && rows >= 1 && rows <= 2 &&
           cols >= 1 && cols <= 2 && stride >= cols && stride <= UINT32_MAX &&
           offset + (rows - 1) * stride + cols <= 64;
  }
  if ((name == "zero" && args.size() == 1) ||
      (name == "mma" && args.size() == 3)) {
    for (const auto& slot : args) {
      if (slot < 0 || slot >= 2) return false;
    }
    return true;
  }
  return false;
}

}  // namespace

std::string emit_sample_cpp(
    const verification::TensorBinding& lhs,
    const verification::TensorBinding& rhs,
    const verification::TensorBinding& output,
    const std::vector<verification::VerificationStep>& steps,
    std::string_view symbol) {
  const auto lhs_size = checked_size(lhs, "host_i8", core::Element::kI8);
  const auto rhs_size = checked_size(rhs, "host_i8", core::Element::kI8);
  const auto output_size = checked_size(output, "host_i32", core::Element::kI32);
  if (lhs.offset < rhs.offset + rhs_size && rhs.offset < lhs.offset + lhs_size) {
    throw std::invalid_argument("sample host input placements overlap");
  }
  std::ostringstream source;
  source << R"cpp(#include <stdint.h>
#include <string.h>

extern "C" void )cpp" << symbol << R"cpp((const int8_t* a, const int8_t* b, int32_t* c) {
  int8_t host_i8[64]{};
  uint32_t host_i32[64]{};
  int8_t spad[2][2][2]{};
  uint32_t acc[2][2][2]{};
  auto load = [&](uint32_t slot, uint32_t offset, uint32_t stride,
                  uint32_t rows, uint32_t cols) {
    for (unsigned i = 0; i < 2; ++i)
      for (unsigned j = 0; j < 2; ++j)
        spad[slot][i][j] =
            i < rows && j < cols ? host_i8[offset + i * stride + j] : 0;
  };
  auto store = [&](uint32_t slot, uint32_t offset, uint32_t stride,
                   uint32_t rows, uint32_t cols) {
    for (unsigned i = 0; i < rows; ++i)
      for (unsigned j = 0; j < cols; ++j)
        host_i32[offset + i * stride + j] = acc[slot][i][j];
  };
  auto zero = [&](unsigned slot) {
    for (auto& row : acc[slot])
      for (auto& cell : row) cell = 0;
  };
  auto mma = [&](unsigned dst, unsigned lhs, unsigned rhs) {
    for (unsigned i = 0; i < 2; ++i)
      for (unsigned j = 0; j < 2; ++j)
        for (unsigned k = 0; k < 2; ++k)
          acc[dst][i][j] += static_cast<uint32_t>(
              static_cast<int32_t>(spad[lhs][i][k]) * spad[rhs][k][j]);
  };
)cpp";
  source << "  memcpy(host_i8 + " << lhs.offset << ", a, " << lhs_size << ");\n"
         << "  memcpy(host_i8 + " << rhs.offset << ", b, " << rhs_size << ");\n";
  for (const auto& step : steps) {
    if (!can_emit(step)) {
      throw std::invalid_argument("cannot export sample instruction '" +
                                  step.instruction.name + "'");
    }
    source << "  " << step.instruction.name << '(';
    const char* separator = "";
    for (const auto& arg : step.operands) {
      source << separator << arg;
      separator = ", ";
    }
    source << ");\n";
  }
  source << "  memcpy(c, host_i32 + " << output.offset << ", "
         << output_size << " * sizeof(*c));\n}\n";
  return source.str();
}

std::string emit_sample_softmax_cpp(
    const verification::TensorBinding& logits,
    const verification::TensorBinding& weights,
    const std::vector<verification::VerificationStep>& steps) {
  const auto input_size = checked_size(logits, "host_i32", core::Element::kI32);
  const auto output_size = checked_size(weights, "host_i8", core::Element::kI8);
  std::ostringstream source;
  source << R"cpp(#include <stdint.h>
#include <string.h>

extern "C" void tisa_softmax_q7(const int32_t* logits, int8_t* weights) {
  int32_t host_i32[64]{};
  int8_t host_i8[64]{};
  int32_t scratch[4]{};
  auto softmax_exp = [&](unsigned src, unsigned count) {
    int64_t peak = host_i32[src];
    for (unsigned i = 1; i < count; ++i) {
      if (peak < host_i32[src + i]) peak = host_i32[src + i];
    }

    // Fixed-point exponentials from the sample ISA instruction.
    constexpr int32_t exp_half[] = {
        65536, 39750, 24109, 14623, 8869, 5380, 3263, 1979, 1200,
        728, 442, 268, 162, 99, 60, 36, 22,
    };
    constexpr int64_t table_size = sizeof(exp_half) / sizeof(*exp_half);
    for (unsigned i = 0; i < count; ++i) {
      const int64_t gap = peak - host_i32[src + i];
      scratch[i] = gap < table_size ? exp_half[gap] : 0;
    }
  };
  auto softmax_norm = [&](unsigned dst, unsigned count) {
    int32_t total = 0;
    for (unsigned i = 0; i < count; ++i) total += scratch[i];
    for (unsigned i = 0; i < count; ++i) {
      host_i8[dst + i] =
          static_cast<int8_t>((254 * scratch[i] + total) / (2 * total));
    }
  };
)cpp";
  source << "  memcpy(host_i32 + " << logits.offset << ", logits, "
         << input_size << " * sizeof(*logits));\n";
  for (const auto& step : steps) {
    const auto& name = step.instruction.name;
    const auto& args = step.operands;
    if ((name != "softmax_exp" && name != "softmax_norm") || args.size() != 2 ||
        args[0] < 0 || args[1] < 1 || args[1] > 4 || args[0] + args[1] > 64) {
      throw std::invalid_argument("cannot export sample softmax instruction '" +
                                  name + "'");
    }
    source << "  " << name << '(' << args[0] << ", " << args[1] << ");\n";
  }
  source << "  memcpy(weights, host_i8 + " << weights.offset << ", "
         << output_size << ");\n}\n";
  return source.str();
}

}  // namespace tisa::codegen
