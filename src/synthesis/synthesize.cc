#include "src/synthesis/synthesize.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <set>
#include <stdexcept>
#include <utility>

#include "z3++.h"

namespace tisa::codegen {
namespace {

using State = std::map<std::string, std::vector<z3::expr>>;
using Layout = std::map<std::string, core::Region>;
using Location = std::pair<std::string, std::size_t>;
using Writes = std::map<Location, z3::expr>;

// A candidate cannot be checked in this search when, for example, an address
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
  return value >= min && value <= max;
}

std::size_t count_bound_elements(const TensorBinding& binding,
                                 const Layout& layout) {
  const auto found = layout.find(binding.storage);
  const auto [rows, cols] = binding.type.shape;
  if (found == layout.end() || found->second.element != binding.type.element ||
      rows == 0 || cols == 0 || binding.offset > found->second.size ||
      cols > (found->second.size - binding.offset) / rows) {
    throw std::invalid_argument("invalid synthesis tensor binding: " +
                                binding.storage);
  }
  return rows * cols;
}

class Proof {
 public:
  Proof() : solver_(context) { solver_.set("timeout", 100u); }

  State make_initial_state(
      const Layout& layout,
      const std::map<std::string, std::int32_t>& initial_scalars) {
    State result;
    for (const auto& [bank, value] : initial_scalars) {
      const auto region = layout.find(bank);
      if (region == layout.end() || region->second.size != 1 ||
          (region->second.element == core::Element::kI8 &&
           (value < -128 || value > 127))) {
        throw std::invalid_argument("invalid initial scalar: " + bank);
      }
    }
    for (const auto& [bank, region] : layout) {
      auto& values = result[bank];
      if (const auto fixed = initial_scalars.find(bank);
          fixed != initial_scalars.end()) {
        values.push_back(context.int_val(fixed->second));
        continue;
      }
      for (std::size_t i = 0; i < region.size; ++i) {
        auto value = context.int_const(
            ("initial_" + std::to_string(symbols_++)).c_str());
        solver_.add(fits(value, region.element));
        values.push_back(std::move(value));
      }
    }
    return result;
  }

  bool can_prove(const z3::expr& property) {
    const auto simplified = property.simplify();
    if (simplified.is_true()) {
      return true;
    }
    if (simplified.is_false()) {
      return false;
    }
    solver_.push();
    solver_.add(!simplified);
    const bool proved = solver_.check() == z3::unsat;
    solver_.pop();
    return proved;
  }

  z3::context context;

 private:
  z3::solver solver_;
  std::size_t symbols_ = 0;
};

struct Span {
  std::size_t offset, rows, cols, stride;
};

// Evaluates Core with concrete indices and symbolic integer tensor elements.
class Symbolic {
 public:
  Symbolic(Proof& proof, const State& state) : proof_(proof), state_(state) {}

  z3::expr evaluate_at(const core::Value& value, std::size_t row,
                       std::size_t col) {
    vars_.clear();
    bind(0, row);
    bind(1, col);
    return evaluate(value);
  }

  State apply_instruction(const core::Transition& instruction,
                          const std::vector<Integer>& operands) {
    for (std::size_t i = 0; i < operands.size(); ++i) {
      bind(i, operands[i]);
    }
    for (const auto& condition : instruction.preconditions) {
      require(evaluate(condition) != 0);
    }
    Writes writes;
    stage_effects(instruction.effects, instruction.state, writes);
    State next = state_;
    for (const auto& [location, value] : writes) {
      next.at(location.first).at(location.second) = value;
    }
    return next;
  }

 private:
  void require(const z3::expr& property) {
    if (!proof_.can_prove(property)) {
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
    const auto* rect = std::get_if<core::Rectangle>(&view.layout);
    if (!rect) {
      throw Unprovable{};
    }
    const auto row = evaluate_concrete(rect->row_begin);
    const auto row_end = evaluate_concrete(rect->row_end);
    const auto col = evaluate_concrete(rect->col_begin);
    const auto col_end = evaluate_concrete(rect->col_end);
    if (row < 0 || row_end < row || row_end > rect->height || col < 0 ||
        col_end < col || col_end > rect->width ||
        Integer(rect->height) * rect->width > get_bank(view.storage).size()) {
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
          require(!condition);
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
          if (!writes.emplace(Location{bank, offset}, std::move(value))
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
    const auto& bank = get_bank(read.storage);
    return bank[check_offset(read.offset, bank.size())];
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
    return get_bank(
        read.view.storage)[span.offset +
                           row.convert_to<std::size_t>() * span.stride +
                           col.convert_to<std::size_t>()];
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
        if (!equal.is_true() && !equal.is_false()) {
          throw Unprovable{};
        }
        return evaluate(apply.args.at(equal.is_true() ? 2 : 3));
      }
      case Op::kSignExtendI8:
      case Op::kWrapI32:
        break;
    }
    throw Unprovable{};
  }

  Proof& proof_;
  const State& state_;
  std::map<std::size_t, z3::expr> vars_;
};

struct Candidate {
  const core::Transition* instruction;
  std::vector<Integer> operands;

  Invocation to_invocation() const { return {instruction->name, operands}; }
};

void enumerate(const core::Transition& instruction,
               const std::set<Integer>& immediates,
               std::vector<Integer>& operands,
               std::vector<Candidate>& candidates) {
  if (operands.size() == instruction.operand_widths.size()) {
    candidates.push_back({&instruction, operands});
    return;
  }
  const Integer limit = Integer(1)
                        << instruction.operand_widths[operands.size()];
  for (const auto& value : immediates) {
    if (value < 0 || value >= limit) {
      continue;
    }
    operands.push_back(value);
    enumerate(instruction, immediates, operands, candidates);
    operands.pop_back();
  }
}

std::optional<State> try_apply_candidate(Proof& proof, const State& state,
                                         const Candidate& candidate) {
  try {
    return Symbolic(proof, state)
        .apply_instruction(*candidate.instruction, candidate.operands);
  } catch (const Unprovable&) {
    return std::nullopt;
  }
}

State build_expected_state(Proof& proof, const State& initial,
                           const Layout& layout, const SynthesisGoal& goal) {
  State inputs;
  for (const auto& [name, binding] : goal.inputs) {
    const auto size = count_bound_elements(binding, layout);
    const auto first = initial.at(binding.storage).begin() + binding.offset;
    inputs.emplace(name, std::vector<z3::expr>(first, first + size));
  }
  const auto size = count_bound_elements(goal.output, layout);
  const auto cols = goal.output.type.shape[1];
  State expected = initial;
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

bool are_equivalent(Proof& proof, const State& actual, const State& expected) {
  z3::expr_vector properties(proof.context);
  for (const auto& [bank, values] : expected) {
    const auto& outputs = actual.at(bank);
    for (std::size_t i = 0; i < values.size(); ++i) {
      if (!z3::eq(outputs[i], values[i])) {
        properties.push_back(outputs[i] == values[i]);
      }
    }
  }
  return properties.empty() || proof.can_prove(z3::mk_and(properties));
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
        "synthesis goal and instructions must share a state layout");
  }
}

template <typename BuildExpectedState>
std::optional<std::vector<Invocation>> search_sequences(
    const std::vector<core::Transition>& instructions,
    const std::vector<Integer>& immediates,
    const std::map<std::string, std::int32_t>& initial_scalars,
    BuildExpectedState build_expected) {
  if (instructions.empty()) {
    return std::nullopt;
  }
  const auto& layout = instructions.front().state;
  const std::set<Integer> domain(immediates.begin(), immediates.end());
  std::vector<Candidate> candidates;
  for (const auto& instruction : instructions) {
    check_layout(instruction.state, layout);
    std::vector<Integer> operands;
    enumerate(instruction, domain, operands, candidates);
  }

  Proof proof;
  const auto initial = proof.make_initial_state(layout, initial_scalars);
  State expected;
  try {
    expected = build_expected(proof, initial, layout);
  } catch (const Unprovable&) {
    throw std::invalid_argument(
        "could not prove that the synthesis goal is defined for all "
        "initial states");
  }
  if (are_equivalent(proof, initial, expected)) {
    return std::vector<Invocation>{};
  }

  std::vector<std::pair<const Candidate*, State>> prefixes;
  for (const auto& candidate : candidates) {
    auto next = try_apply_candidate(proof, initial, candidate);
    if (!next) {
      continue;
    }
    if (are_equivalent(proof, *next, expected)) {
      return std::vector<Invocation>{candidate.to_invocation()};
    }
    prefixes.emplace_back(&candidate, std::move(*next));
  }

  for (const auto& [first, state] : prefixes) {
    for (const auto& second : candidates) {
      const auto next = try_apply_candidate(proof, state, second);
      if (next && are_equivalent(proof, *next, expected)) {
        return std::vector<Invocation>{first->to_invocation(),
                                       second.to_invocation()};
      }
    }
  }
  return std::nullopt;
}

}  // namespace

std::optional<std::vector<Invocation>> synthesize(
    const std::vector<core::Transition>& instructions,
    const SynthesisGoal& goal, const std::vector<Integer>& immediates) {
  return search_sequences(
      instructions, immediates, {},
      [&](Proof& proof, const State& initial, const Layout& layout) {
        return build_expected_state(proof, initial, layout, goal);
      });
}

std::optional<std::vector<Invocation>> synthesize(
    const std::vector<core::Transition>& instructions,
    const core::Transition& goal, const std::vector<Integer>& goal_operands,
    const std::vector<Integer>& immediates,
    const std::map<std::string, std::int32_t>& initial_scalars) {
  if (goal_operands.size() != goal.operand_widths.size()) {
    throw std::invalid_argument("wrong number of synthesis goal operands");
  }
  for (std::size_t i = 0; i < goal_operands.size(); ++i) {
    const Integer limit = Integer(1) << goal.operand_widths[i];
    if (goal_operands[i] < 0 || goal_operands[i] >= limit) {
      throw std::invalid_argument("synthesis goal operand is out of range");
    }
  }
  return search_sequences(
      instructions, immediates, initial_scalars,
      [&](Proof& proof, const State& initial, const Layout& layout) {
        check_layout(goal.state, layout);
        return Symbolic(proof, initial).apply_instruction(goal, goal_operands);
      });
}

}  // namespace tisa::codegen
