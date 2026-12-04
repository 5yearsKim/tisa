#include <climits>
#include <stdexcept>
#include <vector>

#include "src/verification/softmax.h"

namespace {

void check_row(const std::vector<int>& scores, int units,
               const std::vector<int>& weights, bool within_tolerance) {
  z3::context ctx;
  std::vector<z3::expr> logits, outputs;
  for (int x : scores) logits.push_back(ctx.int_val(x));
  for (int w : weights) outputs.push_back(ctx.int_val(w));
  const auto checks = tisa::verification::bound_softmax_row(
      {static_cast<std::size_t>(units), 127, 1}, tisa::core::Element::kI32,
      logits, outputs);
  bool all_certified = true, any_outside = false;
  for (const auto& check : checks) {
    all_certified &= check.sufficient.is_true();
    any_outside |= check.necessary.is_false();
  }
  if (within_tolerance ? !all_certified : !any_outside) {
    throw std::runtime_error("unexpected Q7 softmax interval");
  }
}

}  // namespace

int main() {
  check_row({0, 0, -24, -24}, 2, {63, 63, 0, 0}, true);
  check_row({0, 0, -24, -24}, 2, {64, 64, 0, 0}, true);
  // Ideal scaled probabilities begin 92.263, 33.942, 0.622.
  check_row({10, 8, 0, -3, -6, -10}, 2, {92, 34, 1, 0, 0, 0}, true);
  check_row({10, 8, 0, -3, -6, -10}, 2, {91, 34, 1, 0, 0, 0}, false);
  check_row({INT_MIN, INT_MAX}, 1, {0, 127}, true);
  check_row({INT_MIN, INT_MAX}, 1, {-1, 127}, false);
  check_row({2, 2, 2, 2, 2}, 3, {26, 26, 25, 25, 25}, true);
}
