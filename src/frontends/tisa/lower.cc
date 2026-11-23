#include "src/frontends/tisa/lower.h"

#include <algorithm>
#include <stdexcept>

namespace tisa {
namespace {

using core::Compute;
using core::Constant;
using core::Op;
using core::Value;
using core::Var;

using Bindings = std::map<std::string, Value>;

core::Element Element(IntegerKind element) {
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
  Lowering(const Program& program, const Instruction& instruction)
      : program_(program),
        instruction_(instruction),
        transition_{instruction.name, {}, {}, {}, {}},
        next_variable_(instruction.operands.size()) {
    for (const Bank& bank : program.banks) {
      transition_.state.emplace(
          bank.name, core::Region{Element(bank.type.element),
                                  bank.size * bank.ElementsPerSlot()});
    }
    for (const Operand& operand : instruction.operands) {
      const auto id = transition_.operand_widths.size();
      transition_.operand_widths.push_back(operand.width);
      variables_.emplace(operand.name, Var(id));
    }
    Bind(instruction.locals);
    function_scope_ = variables_;
    Conditions(instruction.preconditions);
    const auto* effects = std::get_if<Effects>(&instruction.body);
    if (!effects) {
      throw std::invalid_argument("conditional instruction effects");
    }
    Bind(effects->locals);
    Conditions(effects->preconditions);
    transition_.effects = Statements(effects->statements);
  }

  core::Transition Finish() { return std::move(transition_); }

 private:
  core::Range Range(const LoopRange& range) {
    return {next_variable_++, Index(range.bounds.begin),
            Index(range.bounds.end), range.limit};
  }

  std::vector<core::Effect> Statements(
      const std::vector<Statement>& statements) {
    std::vector<core::Effect> effects;
    for (const auto& statement : statements) {
      if (const auto* loop = std::get_if<ForLoop>(&statement.node)) {
        auto scope = variables_;
        const auto range = Range(loop->range);
        variables_.emplace(loop->range.iterator, Var(range.iterator));
        Bind(loop->locals);
        auto body = Statements(loop->body);
        variables_ = std::move(scope);
        effects.push_back({core::Loop{range, std::move(body)}});
      } else {
        const auto& equation = std::get<Equation>(statement.node);
        const auto row = next_variable_++;
        const auto col = next_variable_++;
        effects.push_back(
            {core::Update{View(equation.target), row, col,
                          ExpressionAt(equation.rhs, Var(row), Var(col))}});
      }
    }
    return effects;
  }

  const Bank& FindBank(const std::string& name) const {
    const auto found =
        std::find_if(program_.banks.begin(), program_.banks.end(),
                     [&](const Bank& bank) { return bank.name == name; });
    if (found == program_.banks.end()) {
      throw std::invalid_argument("unknown state bank: " + name);
    }
    return *found;
  }

  void Bind(const std::vector<Binding>& locals) {
    for (const auto& binding : locals) {
      variables_.insert_or_assign(binding.name, Index(binding.value));
    }
  }

  void Conditions(const std::vector<Comparison>& conditions) {
    for (const auto& condition : conditions) {
      Op op = Op::kEqual;
      if (condition.op == Comparison::Op::kLess) {
        op = Op::kLess;
      } else if (condition.op == Comparison::Op::kLessEqual) {
        op = Op::kLessEqual;
      }
      transition_.preconditions.push_back(
          Compute(op, {Index(condition.lhs), Index(condition.rhs)}));
    }
  }

  Value Index(const IndexExpr& expr) const {
    if (const auto* integer = std::get_if<Integer>(&expr.node)) {
      return Constant(*integer);
    }
    if (const auto* name = std::get_if<std::string>(&expr.node)) {
      const auto found = variables_.find(*name);
      if (found != variables_.end()) {
        return found->second;
      }
    }
    if (const auto* reg = std::get_if<RegisterRef>(&expr.node)) {
      return core::Load(reg->name,
                        reg->index ? Index(*reg->index) : Constant(0));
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
        args.push_back(Index(arg));
      }
      return Compute(op, std::move(args));
    }
    throw std::invalid_argument("unsupported index expression");
  }

  core::View View(const Location& location) const {
    const auto& bank = FindBank(location.bank);
    if (location.grid) {
      const auto& grid = *location.grid;
      return {bank.name,
              core::Grid{Index(grid.byte_offset), Index(grid.rows),
                         Index(grid.cols), Index(grid.byte_stride),
                         bank.type.element == IntegerKind::kI8 ? 1u : 4u}};
    }
    auto start = location.start.empty() ? Constant(0) : Index(location.start);
    auto end = location.end ? Index(*location.end)
                            : Compute(Op::kAdd, {start, Constant(1)});
    if (!bank.type.tile) {
      return {bank.name, core::Rectangle{start, end, Constant(0), Constant(1),
                                         bank.size, 1}};
    }
    const auto [rows, cols] = *bank.type.tile;
    if (location.columns) {
      return {bank.name,
              core::Rectangle{start, end, Index(location.columns->begin),
                              Index(location.columns->end), bank.size * rows,
                              cols}};
    }
    if (location.end) {
      throw std::invalid_argument("multitile slices are unsupported");
    }
    return {
        bank.name,
        core::Rectangle{Compute(Op::kMultiply, {start, Constant(rows)}),
                        Compute(Op::kMultiply, {end, Constant(rows)}),
                        Constant(0), Constant(cols), bank.size * rows, cols}};
  }

  Value InlineCall(const Call& call, const Value& row, const Value& col) {
    const auto found = std::find_if(
        instruction_.functions.begin(), instruction_.functions.end(),
        [&](const Function& function) { return function.name == call.name; });
    if (found == instruction_.functions.end()) {
      throw std::invalid_argument("unknown TISA function: " + call.name);
    }
    auto scope = function_scope_;
    for (std::size_t i = 0; i < call.args.size(); ++i) {
      scope.emplace(found->params[i], Index(call.args[i]));
    }
    variables_.swap(scope);
    Bind(found->locals);
    auto result = ExpressionAt(found->result, row, col);
    variables_.swap(scope);
    return result;
  }

  Value ExpressionAt(const Expression& expr, const Value& row,
                     const Value& col) {
    if (const auto* location = std::get_if<Location>(&expr.node)) {
      return core::LoadView(View(*location), row, col);
    }
    if (const auto* literal = std::get_if<TileLiteral>(&expr.node)) {
      auto value = Constant(0);
      for (std::size_t i = 0; i < literal->rows.size(); ++i) {
        auto line = Constant(0);
        for (std::size_t j = 0; j < literal->rows[i].size(); ++j) {
          line =
              Compute(Op::kSelectEqual,
                      {col, Constant(j), Constant(literal->rows[i][j]), line});
        }
        value = Compute(Op::kSelectEqual, {row, Constant(i), line, value});
      }
      return value;
    }
    if (const auto* call = std::get_if<Call>(&expr.node)) {
      return InlineCall(*call, row, col);
    }
    if (const auto* reduction = std::get_if<Reduction>(&expr.node)) {
      if (reduction->kind != Reduction::Kind::kSum) {
        throw std::invalid_argument("unsupported tile reduction");
      }
      auto scope = variables_;
      const auto range = Range(reduction->range);
      variables_.emplace(reduction->range.iterator, Var(range.iterator));
      Bind(reduction->locals);
      auto term = ExpressionAt(reduction->body.front(), row, col);
      variables_ = std::move(scope);
      return core::ReduceSum(range, std::move(term));
    }
    if (const auto* index = std::get_if<IndexExpr>(&expr.node)) {
      return Index(*index);
    }
    const auto* op = std::get_if<Operation>(&expr.node);
    if (!op) {
      throw std::invalid_argument("unsupported equation expression");
    }
    switch (op->kind) {
      case Operation::Kind::kAdd: {
        auto result = ExpressionAt(op->args[0], row, col);
        for (std::size_t i = 1; i < op->args.size(); ++i) {
          result =
              Compute(Op::kAdd, {result, ExpressionAt(op->args[i], row, col)});
        }
        return result;
      }
      case Operation::Kind::kScale:
        return Compute(Op::kMultiply,
                       {ExpressionAt(op->args[0], row, col),
                        ExpressionAt(op->args[1], Constant(0), Constant(0))});
      case Operation::Kind::kTransposeIf: {
        const auto factor = ExpressionAt(op->args[1], Constant(0), Constant(0));
        return ExpressionAt(
            op->args[0],
            Compute(Op::kSelectEqual, {factor, Constant(0), row, col}),
            Compute(Op::kSelectEqual, {factor, Constant(0), col, row}));
      }
      case Operation::Kind::kPad:
        return core::LoadView(View(std::get<Location>(op->args[0].node)), row,
                              col, true);
      case Operation::Kind::kCrop:
        return ExpressionAt(op->args[0], row, col);
      case Operation::Kind::kWrapI32:
        return Compute(Op::kWrapI32, {ExpressionAt(op->args[0], row, col)});
      case Operation::Kind::kMatmul: {
        const auto k = next_variable_++;
        const auto& lhs = op->args[0];
        const auto& rhs = op->args[1];
        auto left = ExpressionAt(lhs, row, Var(k));
        auto right = ExpressionAt(rhs, Var(k), col);
        if (lhs.type->element == IntegerKind::kI8) {
          left = Compute(Op::kSignExtendI8, {left});
        }
        if (rhs.type->element == IntegerKind::kI8) {
          right = Compute(Op::kSignExtendI8, {right});
        }
        const auto extent = lhs.type->tile->cols;
        return core::ReduceSum({k, Constant(0), Constant(extent), extent},
                               Compute(Op::kMultiply, {left, right}));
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

core::Transition LowerInstruction(const ValidatedProgram& program,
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
    return Lowering(program.program(), *found).Finish();
  } catch (const std::invalid_argument& error) {
    throw std::invalid_argument(found->name + ": " + error.what());
  }
}

}  // namespace tisa
