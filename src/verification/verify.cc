#include "src/verification/verify.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "src/verification/softmax.h"
#include "z3++.h"

namespace tisa::verification {
namespace {

using State = std::map<std::string, std::vector<z3::expr>>;
using Layout = std::map<std::string, core::Region>;
using StateLocation = std::pair<std::string, std::size_t>;
using Writes = std::map<StateLocation, z3::expr>;

// Symbolic execution cannot continue when, for example, an address
// depends on the unknown contents of a bank.
struct Unprovable {};

z3::expr make_integer(z3::context& context, const Integer& value) {
  return context.int_val(value.str().c_str());
}

z3::expr fits(const z3::expr& value, core::Element element) {
  const std::int32_t min = element == core::Element::kI8
                               ? -128
                               : std::numeric_limits<std::int32_t>::min();
  const std::int32_t max = element == core::Element::kI8
                               ? 127
                               : std::numeric_limits<std::int32_t>::max();
  const auto simplified = value.simplify();
  if (simplified.is_app() && simplified.decl().decl_kind() == Z3_OP_IDIV) {
    const auto numerator = simplified.arg(0);
    const auto denominator = simplified.arg(1);
    const auto upper = value.ctx().int_val(static_cast<int64_t>(max) + 1);
    return denominator > 0 &&
           value.ctx().int_val(min) * denominator <= numerator &&
           numerator < upper * denominator;
  }
  return value >= min && value <= max;
}

std::size_t count_bound_elements(const TensorBinding& binding,
                                 const Layout& layout) {
  const auto found = layout.find(binding.storage);
  const auto [rows, cols] = binding.type.shape;
  if (found == layout.end() || found->second.element != binding.type.element ||
      binding.offset > found->second.size ||
      (rows != 0 && cols > (found->second.size - binding.offset) / rows)) {
    throw std::invalid_argument("invalid tensor binding: " + binding.storage);
  }
  return rows * cols;
}

class Proof {
 public:
  explicit Proof(unsigned timeout_ms) : solver_(context) {
    solver_.set("timeout", timeout_ms);
  }

  State make_initial_state(const Layout& layout) {
    State result;
    for (const auto& [bank, region] : layout) {
      auto& values = result[bank];
      for (std::size_t i = 0; i < region.size; ++i) {
        auto value = context.int_const(
            ("initial_" + std::to_string(symbols_++)).c_str());
        solver_.add(fits(value, region.element));
        values.push_back(std::move(value));
      }
    }
    return result;
  }

  bool can_prove(const z3::expr& property,
                 std::optional<z3::model>* counterexample = nullptr) {
    const auto simplified = property.simplify();
    if (simplified.is_true()) {
      return true;
    }
    if (simplified.is_false() && !counterexample) {
      return false;
    }
    solver_.push();
    solver_.add(!simplified);
    const auto result = solver_.check();
    if (result == z3::sat && counterexample) {
      *counterexample = solver_.get_model();
    }
    solver_.pop();
    return result == z3::unsat;
  }

  z3::context context;

 private:
  z3::solver solver_;
  std::size_t symbols_ = 0;
};

struct Span {
  std::size_t offset, rows, cols, stride;
};

State apply_writes(const State& state, const Writes& writes) {
  State next = state;
  for (const auto& [location, value] : writes) {
    next.at(location.first).at(location.second) = value;
  }
  return next;
}

// Evaluates Core with concrete indices and symbolic integer tensor elements.
class Symbolic {
 public:
  Symbolic(Proof& proof, const State& state,
           std::optional<z3::model>* counterexample = nullptr)
      : proof_(proof), state_(state), counterexample_(counterexample) {}

  z3::expr evaluate_at(const core::Value& value, std::size_t row,
                       std::size_t col) {
    vars_.clear();
    bind(0, row);
    bind(1, col);
    return evaluate(value);
  }

  State apply_instruction(const core::Transition& instruction,
                          const std::vector<Integer>& operands) {
    return apply_writes(state_, stage_instruction(instruction, operands));
  }

  Writes stage_instruction(const core::Transition& instruction,
                           const std::vector<Integer>& operands) {
    for (std::size_t i = 0; i < operands.size(); ++i) {
      bind(i, operands[i]);
    }
    for (const auto& condition : instruction.preconditions) {
      require(evaluate(condition) != 0);
    }
    Writes writes;
    stage_effects(instruction.effects, instruction.state, writes);
    return writes;
  }

 private:
  void require(const z3::expr& property) {
    if (!proof_.can_prove(property, counterexample_)) {
      throw Unprovable{};
    }
  }

  void bind(std::size_t id, const Integer& value) {
    if (!vars_.emplace(id, make_integer(proof_.context, value)).second) {
      throw Unprovable{};
    }
  }

  Integer evaluate_concrete(const core::Value& expression) {
    const auto value = evaluate(expression);
    std::string number;
    if (!value.is_numeral(number)) {
      throw Unprovable{};
    }
    return Integer(number);
  }

  std::size_t check_offset(const core::Value& expression, std::size_t bound) {
    const auto value = evaluate_concrete(expression);
    if (value < 0 || value >= bound) {
      throw Unprovable{};
    }
    return value.convert_to<std::size_t>();
  }

  const std::vector<z3::expr>& get_bank(const std::string& storage) {
    const auto found = state_.find(storage);
    if (found == state_.end()) {
      throw Unprovable{};
    }
    return found->second;
  }

  Span resolve(const core::View& view) {
    const auto size = get_bank(view.storage).size();
    const auto* rect = std::get_if<core::Rectangle>(&view.layout);
    if (!rect) {
      const auto& grid = std::get<core::Grid>(view.layout);
      const auto rows = evaluate_concrete(grid.rows);
      const auto cols = evaluate_concrete(grid.cols);
      if (rows == 0 || cols == 0) {
        return {};
      }
      const auto offset = evaluate_concrete(grid.byte_offset);
      const auto stride =
          rows == 1 ? Integer(0) : evaluate_concrete(grid.byte_stride);
      const auto width = grid.element_bytes;
      if (!width || rows < 0 || cols < 0 || offset < 0 || stride < 0 ||
          offset % width != 0 || stride % width != 0 || rows * cols > size ||
          offset / width + (rows - 1) * (stride / width) + cols > size) {
        throw Unprovable{};
      }
      return {(offset / width).convert_to<std::size_t>(),
              rows.convert_to<std::size_t>(), cols.convert_to<std::size_t>(),
              (stride / width).convert_to<std::size_t>()};
    }
    const auto row = evaluate_concrete(rect->row_begin);
    const auto row_end = evaluate_concrete(rect->row_end);
    const auto col = evaluate_concrete(rect->col_begin);
    const auto col_end = evaluate_concrete(rect->col_end);
    if (row < 0 || row_end < row || row_end > rect->height || col < 0 ||
        col_end < col || col_end > rect->width ||
        Integer(rect->height) * rect->width > size) {
      throw Unprovable{};
    }
    if (row == row_end || col == col_end) {
      return {};
    }
    return {row.convert_to<std::size_t>() * rect->width +
                col.convert_to<std::size_t>(),
            (row_end - row).convert_to<std::size_t>(),
            (col_end - col).convert_to<std::size_t>(), rect->width};
  }

  template <typename Fn>
  void for_each(const core::Range& range, Fn visit) {
    const auto begin = evaluate_concrete(range.begin);
    const auto end = evaluate_concrete(range.end);
    if (end < begin || end - begin > range.limit) {
      throw Unprovable{};
    }
    for (Integer i = begin; i < end; ++i) {
      bind(range.iterator, i);
      visit();
      vars_.erase(range.iterator);
    }
  }

  void stage_effects(const std::vector<core::Effect>& effects,
                     const Layout& layout, Writes& writes) {
    for (const auto& effect : effects) {
      if (const auto* loop = std::get_if<core::Loop>(&effect.node)) {
        for_each(loop->range,
                 [&] { stage_effects(loop->body, layout, writes); });
        continue;
      }
      if (const auto* conditional =
              std::get_if<core::ConditionalEffect>(&effect.node)) {
        const auto condition = evaluate(conditional->condition) != 0;
        const auto* branch = &conditional->on_true;
        if (!proof_.can_prove(condition)) {
          if (!proof_.can_prove(!condition)) {
            throw Unprovable{};
          }
          branch = &conditional->on_false;
        }
        for (const auto& precondition : branch->preconditions) {
          require(evaluate(precondition) != 0);
        }
        stage_effects(branch->effects, layout, writes);
        continue;
      }
      const auto& update = std::get<core::Update>(effect.node);
      const auto& bank = update.destination.storage;
      const auto span = resolve(update.destination);
      for (std::size_t row = 0; row < span.rows; ++row) {
        bind(update.row, row);
        for (std::size_t col = 0; col < span.cols; ++col) {
          bind(update.col, col);
          auto value = evaluate(update.value);
          require(fits(value, layout.at(bank).element));
          const auto offset = span.offset + row * span.stride + col;
          if (!writes.emplace(StateLocation{bank, offset}, std::move(value))
                   .second) {
            throw Unprovable{};
          }
          vars_.erase(update.col);
        }
        vars_.erase(update.row);
      }
    }
  }

  z3::expr evaluate(const core::Value& value) {
    if (!value) {
      throw Unprovable{};
    }
    return std::visit([&](const auto& node) { return evaluate_node(node); },
                      value->node)
        .simplify();
  }

  z3::expr evaluate_node(const Integer& value) {
    return make_integer(proof_.context, value);
  }

  z3::expr evaluate_node(core::Variable var) {
    const auto found = vars_.find(var.id);
    if (found == vars_.end()) {
      throw Unprovable{};
    }
    return found->second;
  }

  z3::expr evaluate_node(const core::Read& read) {
    const auto offset =
        check_offset(read.offset, get_bank(read.storage).size());
    return get_bank(read.storage)[offset];
  }

  z3::expr evaluate_node(const core::ViewRead& read) {
    const auto span = resolve(read.view);
    const auto row = evaluate_concrete(read.row);
    const auto col = evaluate_concrete(read.col);
    if (row < 0 || col < 0) {
      throw Unprovable{};
    }
    if (row >= span.rows || col >= span.cols) {
      if (read.zero_pad) {
        return proof_.context.int_val(0);
      }
      throw Unprovable{};
    }
    const auto offset = span.offset +
                        row.convert_to<std::size_t>() * span.stride +
                        col.convert_to<std::size_t>();
    return get_bank(read.view.storage)[offset];
  }

  z3::expr evaluate_node(const core::Sum& sum) {
    auto result = proof_.context.int_val(0);
    for_each(sum.range, [&] { result = result + evaluate(sum.term); });
    return result;
  }

  z3::expr evaluate_node(const core::Apply& apply) {
    using core::Op;
    const auto lhs = evaluate(apply.args.at(0));
    const auto zero = proof_.context.int_val(0);
    const auto one = proof_.context.int_val(1);
    if (apply.op == Op::kSignExtendI8) {
      require(fits(lhs, core::Element::kI8));
      return lhs;
    }
    if (apply.op == Op::kWrapI32) {
      const auto sign = proof_.context.int_val("2147483648");
      const auto modulus = proof_.context.int_val("4294967296");
      return z3::mod(lhs + sign, modulus) - sign;
    }
    const auto rhs = evaluate(apply.args.at(1));
    switch (apply.op) {
      case Op::kAdd:
        return lhs + rhs;
      case Op::kSubtract:
        return lhs - rhs;
      case Op::kMultiply:
        return lhs * rhs;
      case Op::kDivide:
      case Op::kRemainder:
        require(rhs > 0);
        return apply.op == Op::kDivide ? lhs / rhs : z3::mod(lhs, rhs);
      case Op::kLess:
        return z3::ite(lhs < rhs, one, zero);
      case Op::kLessEqual:
        return z3::ite(lhs <= rhs, one, zero);
      case Op::kEqual:
        return z3::ite(lhs == rhs, one, zero);
      case Op::kSelectEqual: {
        const auto equal = (lhs == rhs).simplify();
        if (equal.is_true() || equal.is_false()) {
          return evaluate(apply.args.at(equal.is_true() ? 2 : 3));
        }
        return z3::ite(equal, evaluate(apply.args.at(2)),
                       evaluate(apply.args.at(3)));
      }
      case Op::kSignExtendI8:
      case Op::kWrapI32:
        break;
    }
    throw Unprovable{};
  }

  Proof& proof_;
  const State& state_;
  std::optional<z3::model>* counterexample_;
  std::map<std::size_t, z3::expr> vars_;
};

State build_expected_state(Proof& proof, const State& initial,
                           const Layout& layout, const Goal& goal) {
  State inputs;
  for (const auto& [name, binding] : goal.inputs) {
    const auto size = count_bound_elements(binding, layout);
    const auto first = initial.at(binding.storage).begin() + binding.offset;
    inputs.emplace(name, std::vector<z3::expr>(first, first + size));
  }
  const auto size = count_bound_elements(goal.output, layout);
  const auto cols = goal.output.type.shape[1];
  auto expected = initial;
  auto& output = expected.at(goal.output.storage);
  Symbolic evaluator(proof, inputs);
  for (std::size_t offset = 0; offset < size; ++offset) {
    z3::expr value =
        evaluator.evaluate_at(goal.body, offset / cols, offset % cols);
    if (!proof.can_prove(fits(value, goal.output.type.element))) {
      throw Unprovable{};
    }
    output[goal.output.offset + offset] = std::move(value);
  }
  return expected;
}

std::optional<VerificationResult> check_softmax_output(
    Proof& proof, const Layout& layout, const Goal& goal, const State& initial,
    const State& actual, State& expected, std::size_t output_end) {
  const auto& spec = *goal.softmax;
  if (goal.inputs.size() != 1 || goal.body || spec.units_per_logit == 0 ||
      spec.output_scale < 1 || spec.output_scale > 127 || spec.tolerance < 0 ||
      spec.tolerance > spec.output_scale ||
      goal.output.type.element != core::Element::kI8) {
    throw std::invalid_argument("invalid softmax contract");
  }
  const auto& [name, input] = *goal.inputs.begin();
  if (input.type.shape != goal.output.type.shape || input.type.shape[1] == 0) {
    throw std::invalid_argument("invalid softmax tensor shape");
  }
  count_bound_elements(input, layout);
  const auto cols = goal.output.type.shape[1];
  const auto& scores = initial.at(input.storage);
  const auto& weights = actual.at(goal.output.storage);
  for (std::size_t offset = goal.output.offset; offset < output_end;
       offset += cols) {
    const auto x =
        scores.begin() + input.offset + (offset - goal.output.offset);
    const auto w = weights.begin() + offset;
    const auto checks = bound_softmax_row(*goal.softmax, input.type.element,
                                          {x, x + cols}, {w, w + cols});
    for (std::size_t j = 0; j < cols; ++j) {
      if (proof.can_prove(checks[j].sufficient)) continue;
      std::optional<z3::model> witness;
      proof.can_prove(checks[j].necessary, &witness);
      if (!witness) {
        return VerificationResult{VerificationStatus::kInconclusive,
                                  "could not certify softmax accuracy"};
      }
      std::ostringstream msg;
      msg << "softmax accuracy counterexample at $" << goal.output.storage
          << " (element offset " << offset + j << "): got "
          << witness->eval(w[j], true) << " for " << name << " row [";
      for (std::size_t k = 0; k < cols; ++k) {
        if (k) msg << ", ";
        msg << witness->eval(x[k], true);
      }
      msg << ']';
      return VerificationResult{VerificationStatus::kRejected, msg.str()};
    }
    std::copy(w, w + cols, expected.at(goal.output.storage).begin() + offset);
  }
  return std::nullopt;
}

bool are_equivalent(Proof& proof, const State& actual, const State& expected,
                    std::optional<z3::model>* counterexample = nullptr) {
  z3::expr_vector properties(proof.context);
  for (const auto& [bank, values] : expected) {
    const auto& outputs = actual.at(bank);
    for (std::size_t i = 0; i < values.size(); ++i) {
      if (!z3::eq(outputs[i], values[i])) {
        properties.push_back(outputs[i] == values[i]);
      }
    }
  }
  return properties.empty() ||
         proof.can_prove(z3::mk_and(properties), counterexample);
}

void check_layout(const Layout& actual, const Layout& expected) {
  if (actual.size() != expected.size() ||
      !std::equal(actual.begin(), actual.end(), expected.begin(),
                  [](const auto& lhs, const auto& rhs) {
                    return lhs.first == rhs.first &&
                           lhs.second.element == rhs.second.element &&
                           lhs.second.size == rhs.second.size;
                  })) {
    throw std::invalid_argument(
        "instructions must share the verification state layout");
  }
}

}  // namespace

VerificationResult verify_sequence(const Layout& layout, const Goal& goal,
                                   const std::vector<VerificationStep>& steps,
                                   const std::vector<Clobber>& clobbers) {
  using Status = VerificationStatus;
  Proof proof(goal.softmax ? 15000u : 2000u);
  const auto initial = proof.make_initial_state(layout);
  State expected;
  try {
    expected = goal.softmax ? initial : build_expected_state(proof, initial, layout, goal);
  } catch (const Unprovable&) {
    return {Status::kInconclusive,
            "could not prove the goal is defined for every input"};
  }
  auto actual = initial;
  for (std::size_t i = 0; i < steps.size(); ++i) {
    const auto& [instruction, operands] = steps[i];
    check_layout(instruction.state, layout);
    if (operands.size() != instruction.operand_widths.size()) {
      return {Status::kRejected, "wrong number of operands", i};
    }
    for (std::size_t j = 0; j < operands.size(); ++j) {
      if (operands[j] < 0 ||
          operands[j] >= (Integer(1) << instruction.operand_widths[j])) {
        return {Status::kRejected,
                "operand " + std::to_string(j + 1) + " is out of range", i};
      }
    }
    std::optional<z3::model> witness;
    try {
      actual = Symbolic(proof, actual, &witness)
                   .apply_instruction(instruction, operands);
    } catch (const Unprovable&) {
      if (witness) {
        return {Status::kRejected,
                "instruction violates an ISA precondition or value constraint",
                i};
      }
      return {Status::kInconclusive,
              "could not prove instruction legality for every input", i};
    }
  }
  const auto output_end =
      goal.output.offset + count_bound_elements(goal.output, layout);
  if (goal.softmax) {
    if (auto failure = check_softmax_output(proof, layout, goal, initial,
                                            actual, expected, output_end)) {
      return *failure;
    }
  }
  for (const auto& [bank, offset, size] : clobbers) {
    const auto region = layout.find(bank);
    if (region == layout.end() || offset > region->second.size ||
        size > region->second.size - offset) {
      throw std::invalid_argument("invalid overwrite range: " + bank);
    }
    for (std::size_t i = offset; i < offset + size; ++i) {
      if (bank != goal.output.storage || i < goal.output.offset ||
          i >= output_end) {
        expected.at(bank)[i] = actual.at(bank)[i];
      }
    }
  }
  std::optional<z3::model> witness;
  if (are_equivalent(proof, actual, expected, &witness)) {
    return {Status::kVerified, {}};
  }
  if (!witness) {
    return {Status::kInconclusive,
            "solver could not prove final state equality"};
  }
  for (const auto& [bank, values] : expected) {
    for (std::size_t i = 0; i < values.size(); ++i) {
      const auto wanted = witness->eval(values[i], true);
      const auto got = witness->eval(actual.at(bank)[i], true);
      if (z3::eq(wanted, got)) {
        continue;
      }
      std::ostringstream message;
      message << "counterexample at $" << bank << " (element offset " << i
              << "): expected " << wanted << ", got " << got << '\n'
              << "  initial $" << bank << " (element offset " << i
              << ") = " << witness->eval(initial.at(bank)[i], true);
      for (const auto& [name, binding] : goal.inputs) {
        message << "\n  " << name << " = [";
        const auto count = count_bound_elements(binding, layout);
        for (std::size_t j = 0; j < count; ++j) {
          if (j != 0) {
            message << ", ";
          }
          message << witness->eval(
              initial.at(binding.storage)[binding.offset + j], true);
        }
        message << ']';
      }
      return {Status::kRejected, message.str()};
    }
  }
  return {Status::kInconclusive, "could not display the solver counterexample"};
}

}  // namespace tisa::verification
