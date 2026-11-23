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
using Writes = std::map<StateLocation, z3::expr>;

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
           std::set<StateLocation>* reads = nullptr)
      : proof_(proof), state_(state), reads_(reads) {}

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
    return read_element(read.storage, offset);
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
    return read_element(read.view.storage, offset);
  }

  z3::expr read_element(const std::string& storage, std::size_t offset) {
    if (reads_) {
      reads_->emplace(storage, offset);
    }
    return get_bank(storage)[offset];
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
  std::set<StateLocation>* reads_;
  std::map<std::size_t, z3::expr> vars_;
};

struct Candidate {
  const core::Transition* instruction;
  std::vector<Integer> operands;

  Command to_command() const {
    return {instruction->name, {operands.begin(), operands.end()}};
  }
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
  State expected;
  if (goal.frame) {
    for (const auto& bank : *goal.frame) {
      if (initial.count(bank) == 0) {
        throw std::invalid_argument("unknown synthesis frame bank: " + bank);
      }
      expected.emplace(bank, initial.at(bank));
    }
    expected.emplace(goal.output.storage, initial.at(goal.output.storage));
  } else {
    expected = initial;
  }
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

Integer resolve_argument(const Argument& argument, const StagedSearch& search) {
  if (const auto* buffer = std::get_if<Buffer>(&argument)) {
    return search.buffer_addresses.at(*buffer);
  }
  return std::get<Integer>(argument);
}

class SearchBudget {
 public:
  explicit SearchBudget(std::size_t remaining) : remaining_(remaining) {}

  void spend() {
    if (remaining_ == 0) {
      throw std::invalid_argument("synthesis search budget exhausted");
    }
    --remaining_;
  }

 private:
  std::size_t remaining_;
};

void collect_write_banks(const std::vector<core::Effect>& effects,
                         std::set<std::string>& banks) {
  for (const auto& effect : effects) {
    if (const auto* update = std::get_if<core::Update>(&effect.node)) {
      banks.insert(update->destination.storage);
    } else if (const auto* loop = std::get_if<core::Loop>(&effect.node)) {
      collect_write_banks(loop->body, banks);
    } else {
      const auto& branch = std::get<core::ConditionalEffect>(effect.node);
      collect_write_banks(branch.on_true.effects, banks);
      collect_write_banks(branch.on_false.effects, banks);
    }
  }
}

struct BoundArgument {
  Argument argument;
  Integer value;
};

// The visitor returns true to stop enumeration with a successful result.
template <typename Visitor>
bool visit_operands(const core::Transition& instruction,
                    const std::vector<BoundArgument>& domain,
                    SearchBudget& budget, Command& command,
                    std::vector<Integer>& values, const Visitor& visit) {
  if (values.size() == instruction.operand_widths.size()) {
    budget.spend();
    return visit(command, values);
  }
  const auto width = instruction.operand_widths[values.size()];
  const Integer limit = Integer(1) << width;
  for (const auto& [argument, value] : domain) {
    if (value < 0 || value >= limit ||
        (std::holds_alternative<Buffer>(argument) && width != 64)) {
      continue;
    }
    values.push_back(value);
    command.operands.push_back(argument);
    if (visit_operands(instruction, domain, budget, command, values, visit)) {
      return true;
    }
    command.operands.pop_back();
    values.pop_back();
  }
  return false;
}

std::vector<BoundArgument> bind_domain(const std::set<Argument>& domain,
                                       const StagedSearch& search) {
  std::vector<BoundArgument> result;
  for (const auto& argument : domain) {
    result.push_back({argument, resolve_argument(argument, search)});
  }
  return result;
}

struct SetupAction {
  const core::Transition* instruction;
  Command command;
  std::vector<Integer> operands;
  std::map<StateLocation, Integer> writes;
};

std::vector<SetupAction> find_setup_actions(
    Proof& proof, const State& initial,
    const std::vector<core::Transition>& instructions,
    const std::map<std::string, std::set<std::string>>& write_banks,
    const StagedSearch& search, const std::map<StateLocation, Integer>& goals,
    SearchBudget& budget) {
  std::vector<SetupAction> actions;
  std::set<std::map<StateLocation, Integer>> seen;
  for (const auto& instruction : instructions) {
    const auto& banks = write_banks.at(instruction.name);
    std::set<Argument> domain(search.immediates.begin(),
                              search.immediates.end());
    bool relevant = false;
    for (const auto& [location, value] : goals) {
      if (banks.count(location.first)) {
        relevant = true;
        domain.insert(search.configuration.at(location));
      }
    }
    if (!relevant) {
      continue;
    }
    Command command{instruction.name, {}};
    std::vector<Integer> operands;
    visit_operands(instruction, bind_domain(domain, search), budget, command,
                   operands, [&](const Command& candidate, const auto& values) {
                     std::set<StateLocation> reads;
                     Writes writes;
                     try {
                       writes = Symbolic(proof, initial, &reads)
                                    .stage_instruction(instruction, values);
                     } catch (const Unprovable&) {
                       return false;
                     }
                     if (!reads.empty()) {
                       return false;
                     }
                     std::map<StateLocation, Integer> effects;
                     bool establishes_goal = false;
                     for (const auto& [location, value] : writes) {
                       const auto goal = goals.find(location);
                       if (goal == goals.end()) {
                         continue;
                       }
                       std::string number;
                       if (!value.is_numeral(number)) {
                         return false;
                       }
                       Integer integer(number);
                       establishes_goal |= integer == goal->second;
                       effects.emplace(location, std::move(integer));
                     }
                     if (establishes_goal && seen.insert(effects).second) {
                       actions.push_back({&instruction, candidate, values,
                                          std::move(effects)});
                     }
                     return false;
                   });
  }
  return actions;
}

std::optional<std::vector<const SetupAction*>> order_setup(
    z3::context& context, const std::vector<SetupAction>& actions,
    const std::map<StateLocation, Integer>& goals, SearchBudget& budget) {
  z3::solver solver(context);
  solver.set("timeout", 1000u);
  std::vector<z3::expr> positions;
  const auto max_position =
      context.int_val(static_cast<std::uint64_t>(goals.size()));
  for (std::size_t i = 0; i < actions.size(); ++i) {
    budget.spend();
    positions.push_back(
        context.int_const(("setup_position_" + std::to_string(i)).c_str()));
    solver.add(positions.back() >= 0 && positions.back() <= max_position);
  }
  // Position zero means unused. Each goal needs a matching writer later
  // than any chosen command that writes a different value to that location.
  for (const auto& [location, value] : goals) {
    const auto name =
        "last_" + location.first + "_" + std::to_string(location.second);
    const auto last = context.int_const(name.c_str());
    z3::expr_vector matching(context);
    for (std::size_t i = 0; i < actions.size(); ++i) {
      const auto write = actions[i].writes.find(location);
      if (write == actions[i].writes.end()) {
        continue;
      }
      if (write->second == value) {
        matching.push_back(positions[i] == last);
      } else {
        solver.add(positions[i] < last);
      }
    }
    if (matching.empty()) {
      return std::nullopt;
    }
    solver.add(last > 0 && z3::mk_or(matching));
  }
  const auto solved = solver.check();
  if (solved == z3::unknown) {
    throw std::invalid_argument("synthesis setup solver timed out");
  }
  if (solved == z3::unsat) {
    return std::nullopt;
  }
  const auto model = solver.get_model();
  std::multimap<int, const SetupAction*> scheduled;
  for (std::size_t i = 0; i < actions.size(); ++i) {
    const auto position = model.eval(positions[i]).get_numeral_int();
    if (position > 0) {
      scheduled.emplace(position, &actions[i]);
    }
  }
  auto remaining = goals;
  std::vector<const SetupAction*> ordered;
  for (auto it = scheduled.rbegin(); it != scheduled.rend(); ++it) {
    const auto* action = it->second;
    const auto count = remaining.size();
    for (const auto& [location, value] : action->writes) {
      remaining.erase(location);
    }
    if (remaining.size() < count) {
      ordered.push_back(action);
    }
  }
  std::reverse(ordered.begin(), ordered.end());
  return ordered;
}

template <typename BuildExpectedState>
std::optional<std::vector<Command>> search_sequences(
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
    return std::vector<Command>{};
  }

  std::vector<std::pair<const Candidate*, State>> prefixes;
  for (const auto& candidate : candidates) {
    auto next = try_apply_candidate(proof, initial, candidate);
    if (!next) {
      continue;
    }
    if (are_equivalent(proof, *next, expected)) {
      return std::vector<Command>{candidate.to_command()};
    }
    prefixes.emplace_back(&candidate, std::move(*next));
  }

  for (const auto& [first, state] : prefixes) {
    for (const auto& second : candidates) {
      const auto next = try_apply_candidate(proof, state, second);
      if (next && are_equivalent(proof, *next, expected)) {
        return std::vector<Command>{first->to_command(), second.to_command()};
      }
    }
  }
  return std::nullopt;
}

}  // namespace

std::optional<std::vector<Command>> synthesize_staged(
    const std::vector<core::Transition>& instructions,
    const SynthesisGoal& goal, const StagedSearch& search) {
  if (instructions.empty()) {
    return std::nullopt;
  }
  const auto& layout = instructions.front().state;
  Proof proof;
  const auto initial = proof.make_initial_state(layout, {});
  State expected;
  try {
    expected = build_expected_state(proof, initial, layout, goal);
  } catch (const Unprovable&) {
    throw std::invalid_argument(
        "could not prove the synthesis goal is defined");
  }
  auto configured = initial;
  for (const auto& [location, argument] : search.configuration) {
    const auto bank = configured.find(location.first);
    if (bank == configured.end() || location.second >= bank->second.size()) {
      throw std::invalid_argument("invalid synthesis configuration location: " +
                                  location.first);
    }
    const auto value =
        make_integer(proof.context, resolve_argument(argument, search));
    if (!proof.can_prove(fits(value, layout.at(location.first).element))) {
      throw std::invalid_argument("invalid synthesis configuration value");
    }
    bank->second[location.second] = value;
  }
  std::map<std::string, std::set<std::string>> write_banks;
  std::vector<const core::Transition*> producers;
  for (const auto& instruction : instructions) {
    check_layout(instruction.state, layout);
    auto& banks = write_banks[instruction.name];
    collect_write_banks(instruction.effects, banks);
    if (banks.count(goal.output.storage)) {
      producers.push_back(&instruction);
    }
  }
  std::stable_sort(producers.begin(), producers.end(), [](auto lhs, auto rhs) {
    return lhs->operand_widths.size() < rhs->operand_widths.size();
  });

  SearchBudget budget(search.budget);
  std::set<Argument> domain(search.immediates.begin(), search.immediates.end());
  for (const auto& [buffer, address] : search.buffer_addresses) {
    domain.insert(buffer);
  }
  const auto bound_domain = bind_domain(domain, search);
  for (const auto* producer : producers) {
    Command command{producer->name, {}};
    std::vector<Integer> operands;
    std::vector<Command> result;
    const bool proved = visit_operands(
        *producer, bound_domain, budget, command, operands,
        [&](const Command& terminal, const auto& values) {
          try {
            std::set<StateLocation> reads;
            const auto trial = Symbolic(proof, configured, &reads)
                                   .apply_instruction(*producer, values);
            if (!are_equivalent(proof, trial, expected)) {
              return false;
            }
            std::map<StateLocation, Integer> goals;
            for (const auto& location : reads) {
              const auto hinted = search.configuration.find(location);
              if (hinted != search.configuration.end()) {
                goals.emplace(location,
                              resolve_argument(hinted->second, search));
              }
            }
            const auto actions =
                find_setup_actions(proof, initial, instructions, write_banks,
                                   search, goals, budget);
            const auto ordered =
                order_setup(proof.context, actions, goals, budget);
            if (!ordered) {
              return false;
            }
            auto state = initial;
            for (const auto* action : *ordered) {
              state = Symbolic(proof, state)
                          .apply_instruction(*action->instruction,
                                             action->operands);
            }
            state = Symbolic(proof, state).apply_instruction(*producer, values);
            if (!are_equivalent(proof, state, expected)) {
              return false;
            }
            for (const auto* action : *ordered) {
              result.push_back(action->command);
            }
            result.push_back(terminal);
            return true;
          } catch (const Unprovable&) {
            return false;
          }
        });
    if (proved) {
      return result;
    }
  }
  return std::nullopt;
}

std::optional<std::vector<Command>> synthesize(
    const std::vector<core::Transition>& instructions,
    const SynthesisGoal& goal, const std::vector<Integer>& immediates) {
  return search_sequences(
      instructions, immediates, {},
      [&](Proof& proof, const State& initial, const Layout& layout) {
        return build_expected_state(proof, initial, layout, goal);
      });
}

std::optional<std::vector<Command>> synthesize(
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
