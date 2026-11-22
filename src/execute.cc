#include <algorithm>
#include <limits>
#include <stdexcept>
#include <unordered_map>

#include "semantics.h"

namespace tisa {
namespace {

using Bindings = std::unordered_map<std::string, Integer>;

bool UsesRegister(const IndexExpr& expression, const Bindings& bindings) {
  if (const auto* name = std::get_if<std::string>(&expression.node)) {
    return !bindings.count(*name);
  }
  if (const auto* operation = std::get_if<IndexArithmetic>(&expression.node)) {
    return std::any_of(
        operation->args.begin(), operation->args.end(),
        [&](const IndexExpr& arg) { return UsesRegister(arg, bindings); });
  }
  return false;
}

Integer EvaluateIndex(const IndexExpr& expression, const Bindings& bindings,
                      const State& state) {
  if (const auto* value = std::get_if<Integer>(&expression.node)) {
    return *value;
  }
  if (const auto* name = std::get_if<std::string>(&expression.node)) {
    const auto bound = bindings.find(*name);
    if (bound != bindings.end()) {
      return bound->second;
    }
    return state.at(*name).front();
  }

  const auto& operation = std::get<IndexArithmetic>(expression.node);
  const auto lhs = EvaluateIndex(operation.args[0], bindings, state);
  const auto rhs = EvaluateIndex(operation.args[1], bindings, state);
  if (operation.kind == IndexArithmetic::Kind::kSelectEqual) {
    return EvaluateIndex(operation.args[lhs == rhs ? 2 : 3], bindings, state);
  }
  switch (operation.kind) {
    case IndexArithmetic::Kind::kAdd:
      return lhs + rhs;
    case IndexArithmetic::Kind::kSubtract:
      return lhs - rhs;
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

struct Span {
  std::size_t offset;
  std::size_t rows;
  std::size_t cols;
  std::size_t stride;

  std::size_t Size() const { return rows * cols; }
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
  Evaluation(const Program& program, const Bindings& bindings,
             const State& state)
      : bindings_(bindings), state_(state) {
    for (const auto& bank : program.banks) {
      banks_.emplace(bank.name, &bank);
    }
  }

  const Bank& BankOf(const Location& location) const {
    return *banks_.at(location.bank);
  }

  Span Resolve(const Location& location) const {
    const auto& bank = BankOf(location);
    if (bank.is_register) {
      return {0, 1, 1, 1};
    }
    const Integer begin = EvaluateIndex(location.start, bindings_, state_);
    const Integer end = location.end
                            ? EvaluateIndex(*location.end, bindings_, state_)
                            : begin + 1;
    if (location.columns) {
      const auto shape = *bank.type.tile;
      const Integer first_column =
          EvaluateIndex(location.columns->begin, bindings_, state_);
      const Integer past_column =
          EvaluateIndex(location.columns->end, bindings_, state_);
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
    const auto stride = bank.ElementsPerSlot();
    const auto first = begin.convert_to<std::size_t>() * stride;
    const auto count = end.convert_to<std::size_t>() * stride - first;
    return {first, 1, count, count};
  }

  std::vector<Integer> Evaluate(const Expression& expression) const {
    if (const auto* location = std::get_if<Location>(&expression.node)) {
      const auto span = Resolve(*location);
      const auto& values = state_.at(location->bank);
      std::vector<Integer> result;
      result.reserve(span.Size());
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
      return {EvaluateIndex(*scalar, bindings_, state_)};
    }

    const auto& operation = std::get<Operation>(expression.node);
    auto lhs = Evaluate(operation.args.front());
    switch (operation.kind) {
      case Operation::Kind::kAdd:
        for (std::size_t arg = 1; arg < operation.args.size(); ++arg) {
          const auto rhs = Evaluate(operation.args[arg]);
          for (std::size_t i = 0; i < lhs.size(); ++i) {
            lhs[i] += rhs[i];
          }
        }
        return lhs;
      case Operation::Kind::kMatmul:
        return Matmul(lhs, *operation.args[0].type->tile,
                      Evaluate(operation.args[1]),
                      *operation.args[1].type->tile);
      case Operation::Kind::kScale: {
        const auto factor = Evaluate(operation.args[1]).front();
        for (auto& value : lhs) {
          value *= factor;
        }
        return lhs;
      }
      case Operation::Kind::kTransposeIf: {
        if (Evaluate(operation.args[1]).front() != 0) {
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
        const Integer modulus = Integer(1) << 32;
        const Integer sign = Integer(1) << 31;
        for (auto& value : lhs) {
          value %= modulus;
          if (value < 0) {
            value += modulus;
          }
          if (value >= sign) {
            value -= modulus;
          }
        }
        return lhs;
      }
      case Operation::Kind::kPad: {
        const auto input = Resolve(std::get<Location>(operation.args[0].node));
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
        const auto rows =
            Evaluate(operation.args[1]).front().convert_to<std::size_t>();
        const auto cols =
            Evaluate(operation.args[2]).front().convert_to<std::size_t>();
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
  static std::vector<Integer> Matmul(const std::vector<Integer>& lhs,
                                     TileShape left_shape,
                                     const std::vector<Integer>& rhs,
                                     TileShape right_shape) {
    std::vector<Integer> result(left_shape.rows * right_shape.cols);
    for (std::size_t row = 0; row < left_shape.rows; ++row) {
      for (std::size_t col = 0; col < right_shape.cols; ++col) {
        Integer& sum = result[row * right_shape.cols + col];
        for (std::size_t k = 0; k < left_shape.cols; ++k) {
          sum +=
              lhs[row * left_shape.cols + k] * rhs[k * right_shape.cols + col];
        }
      }
    }
    return result;
  }

  const Bindings& bindings_;
  const State& state_;
  std::unordered_map<std::string, const Bank*> banks_;
};

bool Fits(const Integer& value, IntegerKind kind) {
  if (kind == IntegerKind::kI8) {
    return value >= -128 && value <= 127;
  }
  return value >= std::numeric_limits<std::int32_t>::min() &&
         value <= std::numeric_limits<std::int32_t>::max();
}

ExecutionResult CheckState(const Program& program, const State& state) {
  for (const auto& bank : program.banks) {
    const auto entry = state.find(bank.name);
    if (entry == state.end()) {
      return {Fault::kInvalidState, "missing state bank '" + bank.name + "'"};
    }
    const auto& values = entry->second;
    if (values.size() != bank.size * bank.ElementsPerSlot()) {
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

ExecutionResult Execute(const ValidatedProgram& validated,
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
  const auto check_state = [&]() -> ExecutionResult {
    if (checked_state) {
      return {Fault::kNone, {}};
    }
    auto result = CheckState(program, state);
    checked_state = static_cast<bool>(result);
    return result;
  };
  const auto check_condition =
      [&](const Comparison& condition) -> ExecutionResult {
    if (UsesRegister(condition.lhs, bindings) ||
        UsesRegister(condition.rhs, bindings)) {
      if (auto result = check_state(); !result) {
        return result;
      }
    }
    const auto lhs = EvaluateIndex(condition.lhs, bindings, state);
    const auto rhs = EvaluateIndex(condition.rhs, bindings, state);
    bool holds = false;
    const char* comparison = "";
    switch (condition.op) {
      case Comparison::Op::kLess:
        holds = lhs < rhs;
        comparison = " < ";
        break;
      case Comparison::Op::kLessEqual:
        holds = lhs <= rhs;
        comparison = " <= ";
        break;
      case Comparison::Op::kEqual:
        holds = lhs == rhs;
        comparison = " == ";
        break;
    }
    if (!holds) {
      return {Fault::kPrecondition, "precondition failed for '" + name + "': " +
                                        lhs.str() + comparison + rhs.str()};
    }
    return {Fault::kNone, {}};
  };
  const auto bind_locals =
      [&](const std::vector<Binding>& locals) -> ExecutionResult {
    for (const auto& local : locals) {
      if (UsesRegister(local.value, bindings)) {
        if (auto result = check_state(); !result) {
          return result;
        }
      }
      bindings.emplace(local.name, EvaluateIndex(local.value, bindings, state));
    }
    return {Fault::kNone, {}};
  };
  if (auto result = bind_locals(instruction->locals); !result) {
    return result;
  }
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
  if (auto result = bind_locals(effects->locals); !result) {
    return result;
  }
  for (const auto& condition : effects->preconditions) {
    if (auto result = check_condition(condition); !result) {
      return result;
    }
  }
  if (auto result = check_state(); !result) {
    return result;
  }

  const Evaluation evaluation(program, bindings, state);
  std::vector<Update> updates;
  try {
    for (const auto& equation : effects->equations) {
      const auto span = evaluation.Resolve(equation.target);
      const auto& bank = evaluation.BankOf(equation.target);
      auto& update =
          updates.emplace_back(Update{state.at(bank.name), span, {}});
      update.values.reserve(span.Size());
      for (const auto& value : evaluation.Evaluate(equation.rhs)) {
        if (!Fits(value, bank.type.element)) {
          return {Fault::kUnrepresentable,
                  "result is outside element range in '" + bank.name + "'"};
        }
        update.values.push_back(value.convert_to<std::int32_t>());
      }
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
