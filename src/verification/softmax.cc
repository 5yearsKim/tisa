#include "src/verification/softmax.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace tisa::verification {
namespace {

struct Interval {
  Integer lo, hi;
};

struct SymbolicInterval {
  z3::expr lo, hi;
};

z3::expr numeral(z3::context& ctx, const Integer& n) {
  return ctx.int_val(n.str().c_str());
}

// Taylor's alternating series for exp(-1/bins), with 0 < 1/bins <= 1.
// The odd partial sum is a lower bound, the following even sum an upper
// bound. Both are rounded outwards to a common integer denominator.
Interval bound_grid_step(unsigned bins, const Integer& unit) {
  Integer denominator = 1, numerator = 1, lower = 0;
  for (unsigned k = 1; k <= 16; ++k) {
    const unsigned factor = bins * k;
    denominator *= factor;
    numerator = numerator * factor + (k % 2 ? -1 : 1);
    if (k == 15) lower = unit * numerator / denominator;
  }
  return {lower, (unit * numerator + denominator - 1) / denominator};
}

SymbolicInterval select_interval(const z3::expr& index,
                                 const std::vector<Interval>& intervals,
                                 std::size_t begin, std::size_t end) {
  auto& ctx = index.ctx();
  if (end - begin == 1) {
    return {numeral(ctx, intervals[begin].lo),
            numeral(ctx, intervals[begin].hi)};
  }
  const auto mid = begin + (end - begin) / 2;
  const auto left = select_interval(index, intervals, begin, mid);
  const auto right = select_interval(index, intervals, mid, end);
  const auto below = index < numeral(ctx, mid);
  return {z3::ite(below, left.lo, right.lo), z3::ite(below, left.hi, right.hi)};
}

}  // namespace

std::vector<SoftmaxCheck> bound_softmax_row(
    const SoftmaxContract& contract, core::Element input_type,
    const std::vector<z3::expr>& logits, const std::vector<z3::expr>& outputs) {
  if (logits.empty() || logits.size() != outputs.size() ||
      contract.units_per_logit == 0) {
    throw std::invalid_argument("invalid softmax row or scale");
  }
  auto& ctx = logits.front().ctx();
  const Integer unit = Integer(1) << 40;
  const auto divisor = contract.units_per_logit;
  const unsigned bins = std::min<std::size_t>(64, divisor);
  const Integer max_gap =
      input_type == core::Element::kI8 ? UINT8_MAX : UINT32_MAX;
  const Integer last_bin = max_gap * bins / divisor;
  const auto limit =
      std::min<Integer>(last_bin, 24 * bins).convert_to<unsigned>();
  const auto step = bound_grid_step(bins, unit);
  // exp(-t) >= 1-t tightens the last partial bin for tightly scaled inputs.
  const Integer global_lower =
      divisor > max_gap ? Integer(unit * (divisor - max_gap) / divisor)
                        : Integer(0);
  std::vector<Interval> intervals;
  Interval current{unit, unit};
  for (unsigned k = 0; k <= limit; ++k) {
    Interval next{current.lo * step.lo / unit,
                  (current.hi * step.hi + unit - 1) / unit};
    // For off-grid arguments monotonicity encloses exp between adjacent bins.
    // All distances past our last stored bin share the tail [0, hi].
    Integer lower = divisor == bins ? current.lo : next.lo;
    if (k == limit && last_bin > limit) lower = 0;
    intervals.push_back({std::max(lower, global_lower), current.hi});
    current = std::move(next);
  }
  auto peak = logits.front();
  for (std::size_t j = 1; j < logits.size(); ++j) {
    peak = z3::ite(peak < logits[j], logits[j], peak);
  }

  auto total_lo = ctx.int_val(0), total_hi = ctx.int_val(0);
  std::vector<SymbolicInterval> exps;
  for (const auto& x : logits) {
    const auto gap = (peak - x).simplify();
    const auto index = gap * numeral(ctx, bins) / numeral(ctx, divisor);
    auto bounds = select_interval(index, intervals, 0, intervals.size());
    // exp(0) is exactly one even when the input is between grid points.
    if (divisor != bins)
      bounds.lo = z3::ite(gap == 0, numeral(ctx, unit), bounds.lo);
    total_lo = total_lo + bounds.lo;
    total_hi = total_hi + bounds.hi;
    exps.push_back(std::move(bounds));
  }

  std::vector<SoftmaxCheck> checks;
  for (std::size_t j = 0; j < outputs.size(); ++j) {
    const auto& w = outputs[j];
    const auto& e = exps[j];
    // p increases in its own exponential and decreases in each other term.
    const auto den_lo = e.lo + (total_hi - e.hi);
    const auto den_hi = e.hi + (total_lo - e.lo);
    const auto num_lo = contract.output_scale * e.lo;
    const auto num_hi = contract.output_scale * e.hi;
    const auto sufficient = [&](const z3::expr& weight) {
      const auto low = weight - contract.tolerance;
      const auto high = weight + contract.tolerance;
      return low * den_lo <= num_lo && high * den_hi >= num_hi;
    };
    const auto low = w - contract.tolerance;
    const auto high = w + contract.tolerance;
    const auto range = 0 <= w && w <= contract.output_scale;
    auto accuracy = range && sufficient(w);
    if (w.is_app() && w.decl().decl_kind() == Z3_OP_IDIV) {
      // Split a bounded quotient by output value. This removes products of
      // symbolic values from the accuracy inequalities.
      const auto numerator = w.arg(0);
      const auto denominator = w.arg(1);
      z3::expr_vector cases(ctx);
      for (int q = 0; q <= contract.output_scale; ++q) {
        const auto in_bin =
            q * denominator <= numerator && numerator < (q + 1) * denominator;
        cases.push_back(z3::implies(in_bin, sufficient(ctx.int_val(q))));
      }
      accuracy = denominator > 0 && 0 <= numerator &&
                 numerator < (contract.output_scale + 1) * denominator &&
                 z3::mk_and(cases);
    }
    checks.push_back({accuracy.simplify(), (range && low * den_hi <= num_hi &&
                                            high * den_lo >= num_lo)
                                               .simplify()});
  }
  return checks;
}

}  // namespace tisa::verification
