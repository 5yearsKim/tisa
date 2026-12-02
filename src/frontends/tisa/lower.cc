#include "src/frontends/tisa/lower.h"

#include <algorithm>
#include <stdexcept>

namespace tisa {
namespace {

using core::compute;
using core::make_constant;
using core::make_variable;
using core::Op;
using core::Value;

using Bindings = std::map<std::string, Value>;

core::Element lower_element_type(IntegerKind element) {
  switch (element) {
    case IntegerKind::kI8:
      return core::Element::kI8;
    case IntegerKind::kI32:
      return core::Element::kI32;
    case IntegerKind::kExact:
      break;
  }
  throw std::invalid_argument("state must have a fixed integer type");
}

class Lowering {
 public:
  Lowering(const ValidatedProgram& program, const Instruction& instruction)
      : program_(program.program()),
        instruction_(instruction),
        transition_{instruction.name, {}, lower_state_layout(program), {}, {}},
        next_variable_(instruction.operands.size()) {
    for (const Operand& operand : instruction.operands) {
      const auto id = transition_.operand_widths.size();
      transition_.operand_widths.push_back(operand.width);
      variables_.emplace(operand.name, make_variable(id));
    }
    bind(instruction.locals);
    function_scope_ = variables_;
    lower_conditions(instruction.preconditions);
    if (const auto* effects = std::get_if<Effects>(&instruction.body)) {
      bind(effects->locals);
      lower_conditions(effects->preconditions);
      transition_.effects = lower_statements(effects->statements);
    } else {
      const auto& conditional = std::get<Conditional>(instruction.body);
      transition_.effects.push_back({core::ConditionalEffect{
          lower_condition(conditional.condition),
          lower_branch(conditional.on_true), lower_branch(conditional.on_false)}});
    }
  }

  core::Transition finish() { return std::move(transition_); }

 private:
  core::Range lower_range(const LoopRange& range) {
    return {next_variable_++, lower_index(range.bounds.begin),
            lower_index(range.bounds.end), range.limit};
  }

  std::vector<core::Effect> lower_statements(
      const std::vector<Statement>& statements) {
    std::vector<core::Effect> effects;
    for (const auto& statement : statements) {
      if (const auto* loop = std::get_if<ForLoop>(&statement.node)) {
        auto scope = variables_;
        const auto range = lower_range(loop->range);
        variables_.emplace(loop->range.iterator, make_variable(range.iterator));
        bind(loop->locals);
        auto body = lower_statements(loop->body);
        variables_ = std::move(scope);
        effects.push_back({core::Loop{range, std::move(body)}});
      } else {
        const auto& equation = std::get<Equation>(statement.node);
        const auto row = next_variable_++;
        const auto col = next_variable_++;
        effects.push_back(
            {core::Update{lower_view(equation.target), row, col,
                          lower_expression_at(equation.rhs, make_variable(row),
                                              make_variable(col))}});
      }
    }
    return effects;
  }

  const Bank& find_bank(const std::string& name) const {
    const auto found =
        std::find_if(program_.banks.begin(), program_.banks.end(),
                     [&](const Bank& bank) { return bank.name == name; });
    if (found == program_.banks.end()) {
      throw std::invalid_argument("unknown state bank: " + name);
    }
    return *found;
  }

  void bind(const std::vector<Binding>& locals) {
    for (const auto& binding : locals) {
      variables_.insert_or_assign(binding.name, lower_index(binding.value));
    }
  }

  Value lower_condition(const Comparison& condition) const {
    Op op = Op::kEqual;
    if (condition.op == Comparison::Op::kLess) {
      op = Op::kLess;
    } else if (condition.op == Comparison::Op::kLessEqual) {
      op = Op::kLessEqual;
    }
    return compute(op, {lower_index(condition.lhs), lower_index(condition.rhs)});
  }

  void lower_conditions(const std::vector<Comparison>& conditions) {
    for (const auto& condition : conditions) {
      transition_.preconditions.push_back(lower_condition(condition));
    }
  }

  core::Branch lower_branch(const Effects& effects) {
    auto scope = variables_;
    bind(effects.locals);
    core::Branch branch;
    for (const auto& condition : effects.preconditions) {
      branch.preconditions.push_back(lower_condition(condition));
    }
    branch.effects = lower_statements(effects.statements);
    variables_ = std::move(scope);
    return branch;
  }

  Value lower_index(const IndexExpr& expr) const {
    if (const auto* integer = std::get_if<Integer>(&expr.node)) {
      return make_constant(*integer);
    }
    if (const auto* name = std::get_if<std::string>(&expr.node)) {
      const auto found = variables_.find(*name);
      if (found != variables_.end()) {
        return found->second;
      }
    }
    if (const auto* reg = std::get_if<RegisterRef>(&expr.node)) {
      return core::load(
          reg->name, reg->index ? lower_index(*reg->index) : make_constant(0));
    }
    if (const auto* arithmetic = std::get_if<IndexArithmetic>(&expr.node)) {
      Op op;
      switch (arithmetic->kind) {
        case IndexArithmetic::Kind::kAdd:
          op = Op::kAdd;
          break;
        case IndexArithmetic::Kind::kSubtract:
          op = Op::kSubtract;
          break;
        case IndexArithmetic::Kind::kMultiply:
          op = Op::kMultiply;
          break;
        case IndexArithmetic::Kind::kDivide:
          op = Op::kDivide;
          break;
        case IndexArithmetic::Kind::kRemainder:
          op = Op::kRemainder;
          break;
        case IndexArithmetic::Kind::kSelectEqual:
          op = Op::kSelectEqual;
          break;
      }
      std::vector<Value> args;
      for (const auto& arg : arithmetic->args) {
        args.push_back(lower_index(arg));
      }
      return compute(op, std::move(args));
    }
    throw std::invalid_argument("unsupported index expression");
  }

  core::View lower_view(const Location& location) const {
    const auto& bank = find_bank(location.bank);
    if (location.grid) {
      const auto& grid = *location.grid;
      return {bank.name,
              core::Grid{lower_index(grid.byte_offset), lower_index(grid.rows),
                         lower_index(grid.cols), lower_index(grid.byte_stride),
                         bank.type.element == IntegerKind::kI8 ? 1u : 4u}};
    }
    auto start =
        location.start.empty() ? make_constant(0) : lower_index(location.start);
    auto end = location.end ? lower_index(*location.end)
                            : compute(Op::kAdd, {start, make_constant(1)});
    if (!bank.type.tile) {
      return {bank.name, core::Rectangle{start, end, make_constant(0),
                                         make_constant(1), bank.size, 1}};
    }
    const auto [rows, cols] = *bank.type.tile;
    if (location.columns) {
      return {bank.name,
              core::Rectangle{start, end, lower_index(location.columns->begin),
                              lower_index(location.columns->end),
                              bank.size * rows, cols}};
    }
    if (location.end) {
      throw std::invalid_argument("multitile slices are unsupported");
    }
    return {bank.name,
            core::Rectangle{
                compute(Op::kMultiply, {start, make_constant(rows)}),
                compute(Op::kMultiply, {end, make_constant(rows)}),
                make_constant(0), make_constant(cols), bank.size * rows, cols}};
  }

  Value inline_call(const Call& call, const Value& row, const Value& col) {
    const auto found = std::find_if(
        instruction_.functions.begin(), instruction_.functions.end(),
        [&](const Function& function) { return function.name == call.name; });
    if (found == instruction_.functions.end()) {
      throw std::invalid_argument("unknown TISA function: " + call.name);
    }
    auto scope = function_scope_;
    for (std::size_t i = 0; i < call.args.size(); ++i) {
      scope.emplace(found->params[i], lower_index(call.args[i]));
    }
    variables_.swap(scope);
    bind(found->locals);
    auto result = lower_expression_at(found->result, row, col);
    variables_.swap(scope);
    return result;
  }

  Value lower_expression_at(const Expression& expr, const Value& row,
                            const Value& col) {
    if (const auto* location = std::get_if<Location>(&expr.node)) {
      return core::load_view(lower_view(*location), row, col);
    }
    if (const auto* literal = std::get_if<TileLiteral>(&expr.node)) {
      auto value = make_constant(0);
      for (std::size_t i = 0; i < literal->rows.size(); ++i) {
        auto line = make_constant(0);
        for (std::size_t j = 0; j < literal->rows[i].size(); ++j) {
          line = compute(Op::kSelectEqual,
                         {col, make_constant(j),
                          make_constant(literal->rows[i][j]), line});
        }
        value = compute(Op::kSelectEqual, {row, make_constant(i), line, value});
      }
      return value;
    }
    if (const auto* call = std::get_if<Call>(&expr.node)) {
      return inline_call(*call, row, col);
    }
    if (const auto* reduction = std::get_if<Reduction>(&expr.node)) {
      if (reduction->kind != Reduction::Kind::kSum) {
        throw std::invalid_argument("unsupported tile reduction");
      }
      auto scope = variables_;
      const auto range = lower_range(reduction->range);
      variables_.emplace(reduction->range.iterator,
                         make_variable(range.iterator));
      bind(reduction->locals);
      auto term = lower_expression_at(reduction->body.front(), row, col);
      variables_ = std::move(scope);
      return core::reduce_sum(range, std::move(term));
    }
    if (const auto* index = std::get_if<IndexExpr>(&expr.node)) {
      return lower_index(*index);
    }
    const auto* op = std::get_if<Operation>(&expr.node);
    if (!op) {
      throw std::invalid_argument("unsupported equation expression");
    }
    switch (op->kind) {
      case Operation::Kind::kAdd: {
        auto result = lower_expression_at(op->args[0], row, col);
        for (std::size_t i = 1; i < op->args.size(); ++i) {
          result = compute(
              Op::kAdd, {result, lower_expression_at(op->args[i], row, col)});
        }
        return result;
      }
      case Operation::Kind::kScale:
        return compute(Op::kMultiply,
                       {lower_expression_at(op->args[0], row, col),
                        lower_expression_at(op->args[1], make_constant(0),
                                            make_constant(0))});
      case Operation::Kind::kTransposeIf: {
        const auto factor = lower_expression_at(op->args[1], make_constant(0),
                                                make_constant(0));
        return lower_expression_at(
            op->args[0],
            compute(Op::kSelectEqual, {factor, make_constant(0), row, col}),
            compute(Op::kSelectEqual, {factor, make_constant(0), col, row}));
      }
      case Operation::Kind::kPad:
        return core::load_view(lower_view(std::get<Location>(op->args[0].node)),
                               row, col, true);
      case Operation::Kind::kCrop:
        return lower_expression_at(op->args[0], row, col);
      case Operation::Kind::kWrapI32:
        return compute(Op::kWrapI32,
                       {lower_expression_at(op->args[0], row, col)});
      case Operation::Kind::kMatmul: {
        const auto k = next_variable_++;
        const auto& lhs = op->args[0];
        const auto& rhs = op->args[1];
        auto left = lower_expression_at(lhs, row, make_variable(k));
        auto right = lower_expression_at(rhs, make_variable(k), col);
        if (lhs.type->element == IntegerKind::kI8) {
          left = compute(Op::kSignExtendI8, {left});
        }
        if (rhs.type->element == IntegerKind::kI8) {
          right = compute(Op::kSignExtendI8, {right});
        }
        const auto extent = lhs.type->tile->cols;
        return core::reduce_sum(
            {k, make_constant(0), make_constant(extent), extent},
            compute(Op::kMultiply, {left, right}));
      }
      default:
        throw std::invalid_argument("unsupported tile operation");
    }
  }

  const Program& program_;
  const Instruction& instruction_;
  core::Transition transition_;
  std::size_t next_variable_;
  Bindings variables_;
  Bindings function_scope_;
};

}  // namespace

std::map<std::string, core::Region> lower_state_layout(
    const ValidatedProgram& program) {
  std::map<std::string, core::Region> layout;
  for (const Bank& bank : program.program().banks) {
    layout.emplace(bank.name, core::Region{lower_element_type(bank.type.element),
                                           bank.size * bank.elements_per_slot()});
  }
  return layout;
}

core::Transition lower_instruction(const ValidatedProgram& program,
                                   std::string_view name) {
  const auto& instructions = program.program().instructions;
  const auto found = std::find_if(
      instructions.begin(), instructions.end(),
      [&](const Instruction& instruction) { return instruction.name == name; });
  if (found == instructions.end()) {
    throw std::invalid_argument("unknown TISA instruction: " +
                                std::string(name));
  }
  try {
    return Lowering(program, *found).finish();
  } catch (const std::invalid_argument& error) {
    throw std::invalid_argument(found->name + ": " + error.what());
  }
}

}  // namespace tisa
