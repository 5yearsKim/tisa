#include <algorithm>
#include <limits>
#include <stdexcept>
#include <unordered_map>

#include "arithmetic.h"
#include "semantics.h"

namespace tisa {
namespace {

using Bindings = std::unordered_map<std::string, Integer>;

bool uses_register(const IndexExpr& expression) {
  if (std::holds_alternative<RegisterRef>(expression.node)) {
    return true;
  }
  if (const auto* operation = std::get_if<IndexArithmetic>(&expression.node)) {
    return std::any_of(operation->args.begin(), operation->args.end(),
                       uses_register);
  }
  return false;
}

Integer evaluate_index(const IndexExpr& expression, const Bindings& bindings,
                       const State& state) {
  if (const auto* value = std::get_if<Integer>(&expression.node)) {
    return *value;
  }
  if (const auto* name = std::get_if<std::string>(&expression.node)) {
    return bindings.at(*name);
  }
  if (const auto* reg = std::get_if<RegisterRef>(&expression.node)) {
    const auto& values = state.at(reg->name);
    if (reg->index) {
      const auto slot = evaluate_index(*reg->index, bindings, state);
      return values.at(slot.convert_to<std::size_t>());
    }
    return values.front();
  }

  const auto& operation = std::get<IndexArithmetic>(expression.node);
  const auto lhs = evaluate_index(operation.args[0], bindings, state);
  const auto rhs = evaluate_index(operation.args[1], bindings, state);
  if (operation.kind == IndexArithmetic::Kind::kSelectEqual) {
    return evaluate_index(operation.args[lhs == rhs ? 2 : 3], bindings, state);
  }
  switch (operation.kind) {
    case IndexArithmetic::Kind::kAdd:
      return lhs + rhs;
    case IndexArithmetic::Kind::kSubtract:
      return lhs - rhs;
    case IndexArithmetic::Kind::kMultiply:
      return lhs * rhs;
    case IndexArithmetic::Kind::kDivide:
    case IndexArithmetic::Kind::kRemainder: {
      // Use Euclidean division, matching the validator's integer arithmetic.
      Integer remainder = lhs % rhs;
      if (remainder < 0) {
        remainder += rhs;
      }
      if (operation.kind == IndexArithmetic::Kind::kDivide) {
        return (lhs - remainder) / rhs;
      }
      return remainder;
    }
    case IndexArithmetic::Kind::kSelectEqual:
      break;
  }
  throw std::logic_error("unknown index operation");
}

std::pair<bool, const char*> compare_values(Comparison::Op op,
                                            const Integer& lhs,
                                            const Integer& rhs) {
  switch (op) {
    case Comparison::Op::kLess:
      return {lhs < rhs, " < "};
    case Comparison::Op::kLessEqual:
      return {lhs <= rhs, " <= "};
    case Comparison::Op::kEqual:
      return {lhs == rhs, " == "};
  }
  throw std::logic_error("unknown comparison");
}

void bind_locals(const std::vector<Binding>& locals, Bindings& bindings,
                 const State& state) {
  for (const auto& local : locals) {
    bindings.emplace(local.name, evaluate_index(local.value, bindings, state));
  }
}

struct Span {
  std::size_t offset;
  std::size_t rows;
  std::size_t cols;
  std::size_t stride;
  bool checked_grid = false;

  std::size_t size() const { return rows * cols; }
};

struct AccessFault {
  std::string bank;
};

struct Update {
  std::vector<std::int32_t>& destination;
  Span span;
  std::vector<std::int32_t> values;
};

class Evaluation {
 public:
  Evaluation(const Program& program, const Instruction& instruction,
             const Bindings& function_scope, const State& state)
      : instruction_(instruction),
        function_scope_(function_scope),
        state_(state) {
    for (const auto& bank : program.banks) {
      banks_.emplace(bank.name, &bank);
    }
  }

  const Bank& get_bank(const Location& location) const {
    return *banks_.at(location.bank);
  }

  Span resolve(const Location& location, const Bindings& bindings) const {
    const auto& bank = get_bank(location);
    if (location.grid) {
      return resolve_grid(*location.grid, bank, bindings);
    }
    if (bank.is_register) {
      return {0, 1, 1, 1};
    }
    const Integer begin = evaluate_index(location.start, bindings, state_);
    const Integer end = location.end
                            ? evaluate_index(*location.end, bindings, state_)
                            : begin + 1;
    if (location.columns) {
      const auto shape = *bank.type.tile;
      const Integer first_column =
          evaluate_index(location.columns->begin, bindings, state_);
      const Integer past_column =
          evaluate_index(location.columns->end, bindings, state_);
      if (begin < 0 || begin > end || end > bank.size * shape.rows ||
          first_column < 0 || first_column > past_column ||
          past_column > shape.cols) {
        throw AccessFault{location.bank};
      }
      const auto rows =
          end.convert_to<std::size_t>() - begin.convert_to<std::size_t>();
      const auto cols = past_column.convert_to<std::size_t>() -
                        first_column.convert_to<std::size_t>();
      if (rows == 0 || cols == 0) {
        return {0, 0, 0, shape.cols};
      }
      const auto offset = begin.convert_to<std::size_t>() * shape.cols +
                          first_column.convert_to<std::size_t>();
      return {offset, rows, cols, shape.cols};
    }
    if (begin < 0 || begin > end || end > bank.size) {
      throw AccessFault{location.bank};
    }
    const auto stride = bank.elements_per_slot();
    const auto first = begin.convert_to<std::size_t>() * stride;
    const auto count = end.convert_to<std::size_t>() * stride - first;
    return {first, 1, count, count};
  }

  std::vector<Integer> evaluate(const Expression& expression,
                                const Bindings& bindings) const {
    if (const auto* location = std::get_if<Location>(&expression.node)) {
      const auto span = resolve(*location, bindings);
      const auto& values = state_.at(location->bank);
      std::vector<Integer> result;
      result.reserve(span.size());
      for (std::size_t row = 0; row < span.rows; ++row) {
        const auto first = values.begin() + span.offset + row * span.stride;
        result.insert(result.end(), first, first + span.cols);
      }
      return result;
    }
    if (const auto* literal = std::get_if<TileLiteral>(&expression.node)) {
      std::vector<Integer> values;
      for (const auto& row : literal->rows) {
        values.insert(values.end(), row.begin(), row.end());
      }
      return values;
    }
    if (const auto* scalar = std::get_if<IndexExpr>(&expression.node)) {
      return {evaluate_index(*scalar, bindings, state_)};
    }

    if (const auto* reduction = std::get_if<Reduction>(&expression.node)) {
      const auto shape = *expression.type->tile;
      std::vector<Integer> result(shape.rows * shape.cols);
      const auto begin =
          evaluate_index(reduction->range.bounds.begin, bindings, state_);
      const auto end =
          evaluate_index(reduction->range.bounds.end, bindings, state_);
      for (Integer i = begin; i < end; ++i) {
        auto scope = bindings;
        scope.emplace(reduction->range.iterator, i);
        bind_locals(reduction->locals, scope, state_);
        const auto term = evaluate(reduction->body.front(), scope);
        for (std::size_t element = 0; element < result.size(); ++element) {
          if (reduction->kind == Reduction::Kind::kSum) {
            result[element] += term[element];
          } else if (i == begin || result[element] < term[element]) {
            result[element] = term[element];
          }
        }
      }
      return result;
    }
    if (const auto* call = std::get_if<Call>(&expression.node)) {
      const auto function = std::find_if(
          instruction_.functions.begin(), instruction_.functions.end(),
          [&](const Function& item) { return item.name == call->name; });
      auto scope = function_scope_;
      for (std::size_t i = 0; i < call->args.size(); ++i) {
        scope.emplace(function->params[i],
                      evaluate_index(call->args[i], bindings, state_));
      }
      bind_locals(function->locals, scope, state_);
      return evaluate(function->result, scope);
    }
    if (const auto* guarded =
            std::get_if<GuardedExpression>(&expression.node)) {
      const bool holds = std::all_of(
          guarded->conditions.begin(), guarded->conditions.end(),
          [&](const Comparison& condition) {
            const auto lhs = evaluate_index(condition.lhs, bindings, state_);
            const auto rhs = evaluate_index(condition.rhs, bindings, state_);
            return compare_values(condition.op, lhs, rhs).first;
          });
      return evaluate(guarded->branches[holds ? 0 : 1], bindings);
    }

    const auto& operation = std::get<Operation>(expression.node);
    auto lhs = evaluate(operation.args.front(), bindings);
    switch (operation.kind) {
      case Operation::Kind::kAdd:
        for (std::size_t arg = 1; arg < operation.args.size(); ++arg) {
          const auto rhs = evaluate(operation.args[arg], bindings);
          for (std::size_t i = 0; i < lhs.size(); ++i) {
            lhs[i] += rhs[i];
          }
        }
        return lhs;
      case Operation::Kind::kMatmul:
        return multiply_matrices(lhs, *operation.args[0].type->tile,
                                 evaluate(operation.args[1], bindings),
                                 *operation.args[1].type->tile);
      case Operation::Kind::kScale: {
        const auto factor = evaluate(operation.args[1], bindings).front();
        for (auto& value : lhs) {
          value *= factor;
        }
        return lhs;
      }
      case Operation::Kind::kClamp: {
        const auto lower = evaluate(operation.args[1], bindings).front();
        const auto upper = evaluate(operation.args[2], bindings).front();
        for (auto& value : lhs) {
          value = std::clamp(value, lower, upper);
        }
        return lhs;
      }
      case Operation::Kind::kTransposeIf: {
        if (evaluate(operation.args[1], bindings).front() != 0) {
          const auto dimension = expression.type->tile->rows;
          for (std::size_t row = 0; row < dimension; ++row) {
            for (std::size_t col = row + 1; col < dimension; ++col) {
              std::swap(lhs[row * dimension + col], lhs[col * dimension + row]);
            }
          }
        }
        return lhs;
      }
      case Operation::Kind::kWrapI32: {
        for (auto& value : lhs) {
          value = wrap_i32(value);
        }
        return lhs;
      }
      case Operation::Kind::kPad: {
        const auto input =
            resolve(std::get<Location>(operation.args[0].node), bindings);
        const auto output = *expression.type->tile;
        std::vector<Integer> padded(output.rows * output.cols);
        for (std::size_t row = 0; row < input.rows; ++row) {
          std::copy_n(lhs.begin() + row * input.cols, input.cols,
                      padded.begin() + row * output.cols);
        }
        return padded;
      }
      case Operation::Kind::kCrop: {
        const auto input = *operation.args[0].type->tile;
        const auto rows = evaluate(operation.args[1], bindings)
                              .front()
                              .convert_to<std::size_t>();
        const auto cols = evaluate(operation.args[2], bindings)
                              .front()
                              .convert_to<std::size_t>();
        std::vector<Integer> cropped;
        cropped.reserve(rows * cols);
        for (std::size_t row = 0; row < rows; ++row) {
          const auto first = lhs.begin() + row * input.cols;
          cropped.insert(cropped.end(), first, first + cols);
        }
        return cropped;
      }
    }
    throw std::logic_error("unknown operation in validated expression");
  }

 private:
  Span resolve_grid(const Grid& grid, const Bank& bank,
                    const Bindings& bindings) const {
    const auto rows = evaluate_index(grid.rows, bindings, state_);
    const auto cols = evaluate_index(grid.cols, bindings, state_);
    if (rows == 0 || cols == 0) {
      return {0, 0, 0, 0, true};
    }
    const auto offset = evaluate_index(grid.byte_offset, bindings, state_);
    const Integer stride =
        rows == 1 ? Integer(0)
                  : evaluate_index(grid.byte_stride, bindings, state_);
    const unsigned width = bank.type.element == IntegerKind::kI8 ? 1 : 4;
    const auto capacity = bank.size * bank.elements_per_slot();
    if (rows < 0 || cols < 0 || offset < 0 || stride < 0 ||
        offset % width != 0 || stride % width != 0 || rows * cols > capacity ||
        offset / width + (rows - 1) * (stride / width) + cols > capacity) {
      throw AccessFault{bank.name};
    }
    return {(offset / width).convert_to<std::size_t>(),
            rows.convert_to<std::size_t>(), cols.convert_to<std::size_t>(),
            (stride / width).convert_to<std::size_t>(), true};
  }

  const Instruction& instruction_;
  const Bindings& function_scope_;
  const State& state_;
  std::unordered_map<std::string, const Bank*> banks_;
};

bool fits(const Integer& value, IntegerKind kind) {
  if (kind == IntegerKind::kI8) {
    return value >= -128 && value <= 127;
  }
  return value >= std::numeric_limits<std::int32_t>::min() &&
         value <= std::numeric_limits<std::int32_t>::max();
}

bool overlap(const Span& lhs, const Span& rhs) {
  for (std::size_t i = 0; i < lhs.rows; ++i) {
    const auto left = lhs.offset + i * lhs.stride;
    for (std::size_t j = 0; j < rhs.rows; ++j) {
      const auto right = rhs.offset + j * rhs.stride;
      if (lhs.cols != 0 && rhs.cols != 0 && left < right + rhs.cols &&
          right < left + lhs.cols) {
        return true;
      }
    }
  }
  return false;
}

ExecutionResult stage_updates(const std::vector<Statement>& statements,
                              const Evaluation& evaluation,
                              const Bindings& bindings, State& state,
                              std::vector<Update>& updates) {
  for (const auto& statement : statements) {
    if (const auto* loop = std::get_if<ForLoop>(&statement.node)) {
      const auto begin =
          evaluate_index(loop->range.bounds.begin, bindings, state);
      const auto end = evaluate_index(loop->range.bounds.end, bindings, state);
      for (Integer i = begin; i < end; ++i) {
        auto scope = bindings;
        scope.emplace(loop->range.iterator, i);
        bind_locals(loop->locals, scope, state);
        if (auto result =
                stage_updates(loop->body, evaluation, scope, state, updates);
            !result) {
          return result;
        }
      }
      continue;
    }
    const auto& equation = std::get<Equation>(statement.node);
    const auto span = evaluation.resolve(equation.target, bindings);
    const auto& bank = evaluation.get_bank(equation.target);
    auto& destination = state.at(bank.name);
    if ((span.checked_grid && span.rows > 1 && span.stride < span.cols) ||
        std::any_of(updates.begin(), updates.end(), [&](const Update& old) {
          return &old.destination == &destination &&
                 (span.checked_grid || old.span.checked_grid) &&
                 overlap(old.span, span);
        })) {
      return {Fault::kPrecondition,
              "overlapping checked updates in '" + bank.name + "'"};
    }
    auto& update = updates.emplace_back(Update{destination, span, {}});
    update.values.reserve(span.size());
    for (const auto& value : evaluation.evaluate(equation.rhs, bindings)) {
      if (!fits(value, bank.type.element)) {
        return {Fault::kUnrepresentable,
                "result is outside element range in '" + bank.name + "'"};
      }
      update.values.push_back(value.convert_to<std::int32_t>());
    }
  }
  return {Fault::kNone, {}};
}

ExecutionResult check_state(const Program& program, const State& state) {
  for (const auto& bank : program.banks) {
    const auto entry = state.find(bank.name);
    if (entry == state.end()) {
      return {Fault::kInvalidState, "missing state bank '" + bank.name + "'"};
    }
    const auto& values = entry->second;
    if (values.size() != bank.size * bank.elements_per_slot()) {
      return {Fault::kInvalidState,
              "wrong element count in '" + bank.name + "'"};
    }
    if (bank.type.element == IntegerKind::kI8 &&
        std::any_of(values.begin(), values.end(), [](std::int32_t value) {
          return value < -128 || value > 127;
        })) {
      return {Fault::kInvalidState,
              "element outside i8 range in '" + bank.name + "'"};
    }
  }
  if (state.size() != program.banks.size()) {
    return {Fault::kInvalidState, "initial state contains unknown banks"};
  }
  return {Fault::kNone, {}};
}

}  // namespace

ExecutionResult execute(const ValidatedProgram& validated,
                        const std::string& name,
                        const std::vector<Integer>& operands, State& state) {
  const auto& program = validated.program();
  const auto instruction = std::find_if(
      program.instructions.begin(), program.instructions.end(),
      [&](const Instruction& candidate) { return candidate.name == name; });
  if (instruction == program.instructions.end()) {
    return {Fault::kUnknownInstruction, "unknown instruction '" + name + "'"};
  }
  if (instruction->operands.size() != operands.size()) {
    return {Fault::kInvalidOperands,
            "expected " + std::to_string(instruction->operands.size()) +
                " operands"};
  }

  Bindings bindings;
  for (std::size_t i = 0; i < operands.size(); ++i) {
    const auto& param = instruction->operands[i];
    if (operands[i] < 0 || operands[i] >= (Integer(1) << param.width)) {
      return {Fault::kInvalidOperands,
              "operand '" + param.name + "' is outside u" +
                  std::to_string(param.width) + " range"};
    }
    bindings.emplace(param.name, operands[i]);
  }
  bool checked_state = false;
  const auto check_state_once = [&]() -> ExecutionResult {
    if (checked_state) {
      return {Fault::kNone, {}};
    }
    auto result = check_state(program, state);
    checked_state = static_cast<bool>(result);
    return result;
  };
  const auto check_condition =
      [&](const Comparison& condition) -> ExecutionResult {
    if (uses_register(condition.lhs) || uses_register(condition.rhs)) {
      if (auto result = check_state_once(); !result) {
        return result;
      }
    }
    const auto lhs = evaluate_index(condition.lhs, bindings, state);
    const auto rhs = evaluate_index(condition.rhs, bindings, state);
    const auto [holds, comparison] = compare_values(condition.op, lhs, rhs);
    if (!holds) {
      return {Fault::kPrecondition, "precondition failed for '" + name + "': " +
                                        lhs.str() + comparison + rhs.str()};
    }
    return {Fault::kNone, {}};
  };
  const auto bind_checked_locals =
      [&](const std::vector<Binding>& locals) -> ExecutionResult {
    for (const auto& local : locals) {
      if (uses_register(local.value)) {
        if (auto result = check_state_once(); !result) {
          return result;
        }
      }
      bindings.emplace(local.name,
                       evaluate_index(local.value, bindings, state));
    }
    return {Fault::kNone, {}};
  };
  if (auto result = bind_checked_locals(instruction->locals); !result) {
    return result;
  }
  const auto function_scope = bindings;
  for (const auto& condition : instruction->preconditions) {
    if (auto result = check_condition(condition); !result) {
      return result;
    }
  }
  const Effects* effects = std::get_if<Effects>(&instruction->body);
  if (const auto* branches = std::get_if<Conditional>(&instruction->body)) {
    const auto condition = check_condition(branches->condition);
    if (!condition && condition.fault != Fault::kPrecondition) {
      return condition;
    }
    effects = condition ? &branches->on_true : &branches->on_false;
  }
  if (auto result = bind_checked_locals(effects->locals); !result) {
    return result;
  }
  for (const auto& condition : effects->preconditions) {
    if (auto result = check_condition(condition); !result) {
      return result;
    }
  }
  if (auto result = check_state_once(); !result) {
    return result;
  }

  const Evaluation evaluation(program, *instruction, function_scope, state);
  std::vector<Update> updates;
  try {
    if (auto result = stage_updates(effects->statements, evaluation, bindings,
                                    state, updates);
        !result) {
      return result;
    }
  } catch (const AccessFault& fault) {
    return {Fault::kOutOfBounds,
            "out-of-bounds access to '" + fault.bank + "'"};
  }

  for (const auto& update : updates) {
    const auto span = update.span;
    for (std::size_t row = 0; row < span.rows; ++row) {
      std::copy_n(update.values.begin() + row * span.cols, span.cols,
                  update.destination.begin() + span.offset + row * span.stride);
    }
  }
  return {Fault::kNone, {}};
}

}  // namespace tisa
