#include "src/synthesis/synthesize.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <set>
#include <stdexcept>
#include <utility>

#include "src/core/matmul.h"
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

z3::expr Int(z3::context& context, const Integer& value) {
  return context.int_val(value.str().c_str());
}

z3::expr Fits(const z3::expr& value, core::Element element) {
  const std::int32_t min = element == core::Element::kI8
                               ? -128
                               : std::numeric_limits<std::int32_t>::min();
  const std::int32_t max = element == core::Element::kI8
                               ? 127
                               : std::numeric_limits<std::int32_t>::max();
  return value >= min && value <= max;
}

std::size_t Extent(const TensorBinding& binding, const Layout& layout) {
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

  State InitialState(const Layout& layout) {
    State result;
    for (const auto& [bank, region] : layout) {
      auto& values = result[bank];
      for (std::size_t i = 0; i < region.size; ++i) {
        auto value = context.int_const(
            ("initial_" + std::to_string(symbols_++)).c_str());
        solver_.add(Fits(value, region.element));
        values.push_back(std::move(value));
      }
    }
    return result;
  }

  bool Proves(const z3::expr& property) {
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

  z3::expr At(const core::Value& value, std::size_t row, std::size_t col) {
    vars_.clear();
    Bind(0, row);
    Bind(1, col);
    return Eval(value);
  }

  State Apply(const core::Transition& instruction,
              const std::vector<Integer>& operands) {
    for (std::size_t i = 0; i < operands.size(); ++i) {
      Bind(i, operands[i]);
    }
    for (const auto& condition : instruction.preconditions) {
      Require(Eval(condition) != 0);
    }
    Writes writes;
    Stage(instruction.effects, instruction.state, writes);
    State next = state_;
    for (const auto& [location, value] : writes) {
      next.at(location.first).at(location.second) = value;
    }
    return next;
  }

 private:
  void Require(const z3::expr& property) {
    if (!proof_.Proves(property)) {
      throw Unprovable{};
    }
  }

  void Bind(std::size_t id, const Integer& value) {
    if (!vars_.emplace(id, Int(proof_.context, value)).second) {
      throw Unprovable{};
    }
  }

  Integer Concrete(const core::Value& expression) {
    const auto value = Eval(expression);
    std::string number;
    if (!value.is_numeral(number)) {
      throw Unprovable{};
    }
    return Integer(number);
  }

  std::size_t Offset(const core::Value& expression, std::size_t bound) {
    const auto value = Concrete(expression);
    if (value < 0 || value >= bound) {
      throw Unprovable{};
    }
    return value.convert_to<std::size_t>();
  }

  const std::vector<z3::expr>& Bank(const std::string& storage) {
    const auto found = state_.find(storage);
    if (found == state_.end()) {
      throw Unprovable{};
    }
    return found->second;
  }

  Span Resolve(const core::View& view) {
    const auto* rect = std::get_if<core::Rectangle>(&view.layout);
    if (!rect) {
      throw Unprovable{};
    }
    const auto row = Concrete(rect->row_begin);
    const auto row_end = Concrete(rect->row_end);
    const auto col = Concrete(rect->col_begin);
    const auto col_end = Concrete(rect->col_end);
    if (row < 0 || row_end < row || row_end > rect->height || col < 0 ||
        col_end < col || col_end > rect->width ||
        Integer(rect->height) * rect->width > Bank(view.storage).size()) {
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
  void ForEach(const core::Range& range, Fn visit) {
    const auto begin = Concrete(range.begin);
    const auto end = Concrete(range.end);
    if (end < begin || end - begin > range.limit) {
      throw Unprovable{};
    }
    for (Integer i = begin; i < end; ++i) {
      Bind(range.iterator, i);
      visit();
      vars_.erase(range.iterator);
    }
  }

  void Stage(const std::vector<core::Effect>& effects, const Layout& layout,
             Writes& writes) {
    for (const auto& effect : effects) {
      if (const auto* loop = std::get_if<core::Loop>(&effect.node)) {
        ForEach(loop->range, [&] { Stage(loop->body, layout, writes); });
        continue;
      }
      const auto& update = std::get<core::Update>(effect.node);
      const auto& bank = update.destination.storage;
      const auto span = Resolve(update.destination);
      for (std::size_t row = 0; row < span.rows; ++row) {
        Bind(update.row, row);
        for (std::size_t col = 0; col < span.cols; ++col) {
          Bind(update.col, col);
          auto value = Eval(update.value);
          Require(Fits(value, layout.at(bank).element));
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

  z3::expr Eval(const core::Value& value) {
    if (!value) {
      throw Unprovable{};
    }
    return std::visit([&](const auto& node) { return EvalNode(node); },
                      value->node)
        .simplify();
  }

  z3::expr EvalNode(const Integer& value) { return Int(proof_.context, value); }

  z3::expr EvalNode(core::Variable var) {
    const auto found = vars_.find(var.id);
    if (found == vars_.end()) {
      throw Unprovable{};
    }
    return found->second;
  }

  z3::expr EvalNode(const core::Read& read) {
    const auto& bank = Bank(read.storage);
    return bank[Offset(read.offset, bank.size())];
  }

  z3::expr EvalNode(const core::ViewRead& read) {
    const auto span = Resolve(read.view);
    const auto row = Concrete(read.row);
    const auto col = Concrete(read.col);
    if (row < 0 || col < 0) {
      throw Unprovable{};
    }
    if (row >= span.rows || col >= span.cols) {
      if (read.zero_pad) {
        return proof_.context.int_val(0);
      }
      throw Unprovable{};
    }
    return Bank(read.view.storage)[span.offset +
                                   row.convert_to<std::size_t>() * span.stride +
                                   col.convert_to<std::size_t>()];
  }

  z3::expr EvalNode(const core::Sum& sum) {
    auto result = proof_.context.int_val(0);
    ForEach(sum.range, [&] { result = result + Eval(sum.term); });
    return result;
  }

  z3::expr EvalNode(const core::Apply& apply) {
    using core::Op;
    const auto lhs = Eval(apply.args.at(0));
    const auto zero = proof_.context.int_val(0);
    const auto one = proof_.context.int_val(1);
    if (apply.op == Op::kSignExtendI8) {
      Require(Fits(lhs, core::Element::kI8));
      return lhs;
    }
    if (apply.op == Op::kWrapI32) {
      const auto sign = proof_.context.int_val("2147483648");
      const auto modulus = proof_.context.int_val("4294967296");
      return z3::mod(lhs + sign, modulus) - sign;
    }
    const auto rhs = Eval(apply.args.at(1));
    switch (apply.op) {
      case Op::kAdd:
        return lhs + rhs;
      case Op::kSubtract:
        return lhs - rhs;
      case Op::kMultiply:
        return lhs * rhs;
      case Op::kDivide:
      case Op::kRemainder:
        Require(rhs > 0);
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
        return Eval(apply.args.at(equal.is_true() ? 2 : 3));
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

  Invocation Call() const { return {instruction->name, operands}; }
};

void Enumerate(const core::Transition& instruction,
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
    Enumerate(instruction, immediates, operands, candidates);
    operands.pop_back();
  }
}

std::optional<State> Apply(Proof& proof, const State& state,
                           const Candidate& candidate) {
  try {
    return Symbolic(proof, state)
        .Apply(*candidate.instruction, candidate.operands);
  } catch (const Unprovable&) {
    return std::nullopt;
  }
}

State ExpectedState(Proof& proof, const State& initial, const Layout& layout,
                    const SynthesisGoal& goal) {
  State inputs;
  for (const auto& [name, binding] : goal.inputs) {
    const auto size = Extent(binding, layout);
    const auto first = initial.at(binding.storage).begin() + binding.offset;
    inputs.emplace(name, std::vector<z3::expr>(first, first + size));
  }
  const auto size = Extent(goal.output, layout);
  const auto cols = goal.output.type.shape[1];
  State expected = initial;
  auto& output = expected.at(goal.output.storage);
  Symbolic evaluator(proof, inputs);
  for (std::size_t offset = 0; offset < size; ++offset) {
    z3::expr value = evaluator.At(goal.body, offset / cols, offset % cols);
    if (!proof.Proves(Fits(value, goal.output.type.element))) {
      throw Unprovable{};
    }
    output[goal.output.offset + offset] = std::move(value);
  }
  return expected;
}

bool Equivalent(Proof& proof, const State& actual, const State& expected) {
  z3::expr_vector properties(proof.context);
  for (const auto& [bank, values] : expected) {
    const auto& outputs = actual.at(bank);
    for (std::size_t i = 0; i < values.size(); ++i) {
      if (!z3::eq(outputs[i], values[i])) {
        properties.push_back(outputs[i] == values[i]);
      }
    }
  }
  return properties.empty() || proof.Proves(z3::mk_and(properties));
}

void CheckLayout(const Layout& actual, const Layout& expected) {
  if (actual.size() != expected.size() ||
      !std::equal(actual.begin(), actual.end(), expected.begin(),
                  [](const auto& lhs, const auto& rhs) {
                    return lhs.first == rhs.first &&
                           lhs.second.element == rhs.second.element &&
                           lhs.second.size == rhs.second.size;
                  })) {
    throw std::invalid_argument(
        "synthesis instructions must share a state layout");
  }
}

}  // namespace

SynthesisGoal MatmulGoal(TensorBinding lhs, TensorBinding rhs,
                         TensorBinding output, bool accumulate) {
  const auto workload =
      core::SignedMatmul("matmul", {lhs.type, rhs.type}, {1, 0});
  if (output.type.element != workload.output_type.element ||
      output.type.shape != workload.output_type.shape) {
    throw std::invalid_argument(
        "synthesis output must match the matmul result");
  }
  SynthesisGoal goal{{{workload.inputs[0], std::move(lhs)},
                      {workload.inputs[1], std::move(rhs)}},
                     std::move(output),
                     workload.body};
  if (accumulate) {
    goal.inputs.emplace("c", goal.output);
    const auto offset = core::Compute(
        core::Op::kAdd,
        {core::Compute(
             core::Op::kMultiply,
             {core::Var(0), core::Constant(goal.output.type.shape[1])}),
         core::Var(1)});
    goal.body = core::Compute(
        core::Op::kWrapI32,
        {core::Compute(core::Op::kAdd,
                       {core::Load("c", offset), workload.body})});
  }
  return goal;
}

std::optional<std::vector<Invocation>> Synthesize(
    const std::vector<core::Transition>& instructions,
    const SynthesisGoal& goal, const std::vector<Integer>& immediates) {
  if (instructions.empty()) {
    return std::nullopt;
  }
  const auto& layout = instructions.front().state;
  const std::set<Integer> domain(immediates.begin(), immediates.end());
  std::vector<Candidate> candidates;
  for (const auto& instruction : instructions) {
    CheckLayout(instruction.state, layout);
    std::vector<Integer> operands;
    Enumerate(instruction, domain, operands, candidates);
  }

  Proof proof;
  const auto initial = proof.InitialState(layout);
  State expected;
  try {
    expected = ExpectedState(proof, initial, layout, goal);
  } catch (const Unprovable&) {
    throw std::invalid_argument(
        "could not prove that the synthesis goal is defined for all bound "
        "inputs");
  }
  if (Equivalent(proof, initial, expected)) {
    return std::vector<Invocation>{};
  }

  std::vector<std::pair<const Candidate*, State>> prefixes;
  for (const auto& candidate : candidates) {
    auto next = Apply(proof, initial, candidate);
    if (!next) {
      continue;
    }
    if (Equivalent(proof, *next, expected)) {
      return std::vector<Invocation>{candidate.Call()};
    }
    prefixes.emplace_back(&candidate, std::move(*next));
  }

  for (const auto& [first, state] : prefixes) {
    for (const auto& second : candidates) {
      const auto next = Apply(proof, state, second);
      if (next && Equivalent(proof, *next, expected)) {
        return std::vector<Invocation>{first->Call(), second.Call()};
      }
    }
  }
  return std::nullopt;
}

}  // namespace tisa::codegen
