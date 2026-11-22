#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include "encoding_internal.h"
#include "semantics.h"
#include "z3++.h"

namespace tisa {
namespace {

using Banks = std::unordered_map<std::string, const Bank*>;

struct Region {
  const Bank& bank;
  z3::expr begin;
  z3::expr end;
  z3::expr first_column;
  z3::expr past_column;

  z3::expr Contains(const z3::expr& row, const z3::expr& column) const {
    return begin <= row && row < end && first_column <= column &&
           column < past_column;
  }
};

struct RectangleShape {
  z3::expr rows;
  z3::expr cols;
};

struct ExpressionType {
  ValueType value;
  std::optional<z3::expr> slice_length;
  std::optional<RectangleShape> rectangle = std::nullopt;
};

class InstructionValidator {
 public:
  InstructionValidator(const Banks& banks, Instruction& instruction)
      : banks_(banks),
        instruction_(instruction),
        solver_(context_, "QF_LIA"),
        row_(context_.int_const("row")),
        column_(context_.int_const("column")) {}

  void Run() {
    for (const auto& operand : instruction_.operands) {
      if (operand.width != 16 && operand.width != 32 && operand.width != 64) {
        Fail("unsupported operand type");
      }
      const auto symbol =
          context_.int_const(("operand." + operand.name).c_str());
      if (!operands_.emplace(operand.name, symbol).second) {
        Fail("duplicate operand '" + operand.name + "'");
      }
      solver_.add(symbol >= 0 && symbol < Number(Integer(1) << operand.width));
    }
    if (instruction_.encoding) {
      CheckEncoding(*instruction_.encoding);
    }
    BindLocals(instruction_.locals);
    for (const auto& comparison : instruction_.preconditions) {
      solver_.add(Compare(comparison));
    }
    if (auto* conditional = std::get_if<Conditional>(&instruction_.body)) {
      const auto condition = Compare(conditional->condition);
      const auto shared_registers = index_registers_;
      const auto shared_locals = locals_;
      solver_.push();
      solver_.add(condition);
      CheckEffects(conditional->on_true);
      solver_.pop();

      locals_ = shared_locals;
      reads_.clear();
      index_registers_ = shared_registers;
      solver_.add(!condition);
      CheckEffects(conditional->on_false);
    } else {
      CheckEffects(std::get<Effects>(instruction_.body));
    }
  }

 private:
  void CheckEncoding(const Encoding& encoding) {
    if (encoding.funct >= 128) {
      Fail("encoding funct must fit in seven bits");
    }
    std::array<bool, 128> used_bits{};
    std::unordered_set<std::string> encoded_operands;
    for (const auto& field : encoding.fields) {
      if (field.begin >= field.end || field.end > 64) {
        Fail("invalid encoding bit range");
      }
      const std::size_t register_offset =
          field.reg == EncodingField::Register::kRs1 ? 0 : 64;
      for (auto bit = field.begin; bit < field.end; ++bit) {
        if (used_bits[register_offset + bit]) {
          Fail("overlapping encoding fields");
        }
        used_bits[register_offset + bit] = true;
      }
      if (const auto* name = std::get_if<std::string>(&field.value)) {
        if (!operands_.count(*name)) {
          Fail("encoding refers to unknown operand '" + *name + "'");
        }
        if (!encoded_operands.insert(*name).second) {
          Fail("encoding assigns operand '" + *name + "' more than once");
        }
      } else {
        const auto& value = std::get<Integer>(field.value);
        if (value < 0 || value >= (Integer(1) << (field.end - field.begin))) {
          Fail("encoding constant does not fit its field");
        }
      }
    }
    if (std::find(used_bits.begin(), used_bits.end(), false) !=
        used_bits.end()) {
      Fail("encoding must assign all bits of rs1 and rs2");
    }
    if (encoded_operands.size() != operands_.size()) {
      Fail("encoding must assign every operand");
    }
  }

  z3::expr Compare(const Comparison& comparison) {
    const auto lhs = Index(comparison.lhs);
    const auto rhs = Index(comparison.rhs);
    switch (comparison.op) {
      case Comparison::Op::kLess:
        return lhs < rhs;
      case Comparison::Op::kLessEqual:
        return lhs <= rhs;
      case Comparison::Op::kEqual:
        return lhs == rhs;
    }
    Fail("unknown comparison");
  }

  void BindLocals(const std::vector<Binding>& bindings) {
    for (const auto& local : bindings) {
      if (operands_.count(local.name) || banks_.count(local.name) ||
          locals_.count(local.name)) {
        Fail("duplicate local binding '" + local.name + "'");
      }
      locals_.emplace(local.name, Index(local.value));
    }
  }

  void CheckEffects(Effects& effects) {
    BindLocals(effects.locals);
    for (const auto& comparison : effects.preconditions) {
      solver_.add(Compare(comparison));
    }
    if (instruction_.encoding) {
      for (const auto& field : instruction_.encoding->fields) {
        if (const auto* name = std::get_if<std::string>(&field.value)) {
          Prove(operands_.at(*name) <
                    Number(Integer(1) << (field.end - field.begin)),
                "operand '" + *name + "' can exceed its encoding field");
        }
      }
    }
    for (const auto& read : effects.reads) {
      reads_.push_back(Resolve(read));
    }
    std::vector<Region> writes;
    for (const auto& write : effects.writes) {
      writes.push_back(Resolve(write));
    }

    std::vector<Region> targets;
    for (auto& equation : effects.equations) {
      auto target = Resolve(equation.target);
      const auto rhs = TypeOf(equation.rhs);
      if (equation.target.columns || rhs.rectangle) {
        if (!target.bank.type.tile || (!rhs.rectangle && !rhs.value.tile)) {
          Fail("assignment shape mismatch for '" + target.bank.name + "'");
        }
        const auto source = rhs.rectangle
                                ? *rhs.rectangle
                                : RectangleShape{Number(rhs.value.tile->rows),
                                                 Number(rhs.value.tile->cols)};
        Prove(target.end - target.begin == source.rows &&
                  target.past_column - target.first_column == source.cols,
              "assignment rectangle shape mismatch for '" + target.bank.name +
                  "'");
      } else if (target.bank.type.tile != rhs.value.tile) {
        Fail("assignment shape mismatch for '" + target.bank.name + "'");
      }
      if (rhs.slice_length) {
        Prove(
            target.end - target.begin == *rhs.slice_length,
            "assignment slice length mismatch for '" + target.bank.name + "'");
      }

      RequireCovered(target, writes,
                     "equation target is outside declared writes");
      for (const auto& previous : targets) {
        if (&target.bank == &previous.bank) {
          Prove(!(target.Contains(row_, column_) &&
                  previous.Contains(row_, column_)),
                "overlapping equation targets in '" + target.bank.name + "'");
        }
      }
      targets.push_back(std::move(target));
    }
    for (const auto& write : writes) {
      RequireCovered(write, targets,
                     "declared writes are missing equation targets");
    }
    for (const auto& name : index_registers_) {
      RequireCovered(Resolve(Location{name, {}, std::nullopt}), reads_,
                     "scalar read is outside declared reads");
    }
  }

  [[noreturn]] void Fail(const std::string& message) const {
    throw std::invalid_argument("instruction '" + instruction_.name +
                                "': " + message);
  }

  z3::expr Number(const Integer& value) {
    return context_.int_val(value.str().c_str());
  }

  z3::expr Index(const IndexExpr& index) {
    if (const auto* value = std::get_if<Integer>(&index.node)) {
      return Number(*value);
    }
    if (const auto* name = std::get_if<std::string>(&index.node)) {
      if (const auto operand = operands_.find(*name);
          operand != operands_.end()) {
        return operand->second;
      }
      if (const auto local = locals_.find(*name); local != locals_.end()) {
        return local->second;
      }
      const auto bank = banks_.find(*name);
      if (bank == banks_.end() || !bank->second->is_register) {
        Fail("unknown operand, local binding, or scalar register '" + *name +
             "'");
      }
      const auto symbol = context_.int_const(("register." + *name).c_str());
      if (index_registers_.insert(*name).second) {
        const bool i8 = bank->second->type.element == IntegerKind::kI8;
        solver_.add(
            symbol >=
                Number(i8 ? -128 : std::numeric_limits<std::int32_t>::min()) &&
            symbol <=
                Number(i8 ? 127 : std::numeric_limits<std::int32_t>::max()));
      }
      return symbol;
    }
    const auto* operation = std::get_if<IndexArithmetic>(&index.node);
    if (!operation) {
      Fail("invalid index expression");
    }
    using Kind = IndexArithmetic::Kind;
    if (operation->kind == Kind::kSelectEqual && operation->args.size() == 4) {
      return z3::ite(Index(operation->args[0]) == Index(operation->args[1]),
                     Index(operation->args[2]), Index(operation->args[3]));
    }
    if (operation->args.size() != 2) {
      Fail("invalid index expression");
    }
    if (operation->kind == Kind::kDivide ||
        operation->kind == Kind::kRemainder) {
      const auto* divisor = std::get_if<Integer>(&operation->args[1].node);
      if (!divisor || *divisor <= 0) {
        Fail("index division and remainder require a positive literal divisor");
      }
    }
    const auto lhs = Index(operation->args[0]);
    const auto rhs = Index(operation->args[1]);
    switch (operation->kind) {
      case Kind::kAdd:
        return lhs + rhs;
      case Kind::kSubtract:
        return lhs - rhs;
      case Kind::kDivide:
        return lhs / rhs;
      case Kind::kRemainder:
        return z3::mod(lhs, rhs);
      case Kind::kSelectEqual:
        break;
    }
    Fail("unknown index operation");
  }

  // Search for an operand assignment (and, for coverage, a slot) that violates
  // the property while satisfying the instruction's preconditions.
  void Prove(const z3::expr& property, const std::string& message) {
    solver_.push();
    solver_.add(!property);
    const auto result = solver_.check();
    solver_.pop();
    if (result == z3::sat) {
      Fail(message);
    }
    if (result == z3::unknown) {
      Fail("could not verify that " + message + " never occurs");
    }
  }

  Region Resolve(const Location& location) {
    const auto found = banks_.find(location.bank);
    if (found == banks_.end()) {
      Fail("unknown state bank '" + location.bank + "'");
    }
    const auto& bank = *found->second;
    if (bank.is_register) {
      if (!location.start.empty() || location.end || location.columns) {
        Fail("scalar register '" + bank.name + "' takes no index");
      }
      return {bank, Number(0), Number(1), Number(0), Number(1)};
    }
    if (location.start.empty()) {
      Fail("expected an index for '" + bank.name + "'");
    }
    if (location.columns) {
      if (!bank.type.tile || !location.end) {
        Fail("rectangular selection requires a tile bank and row range");
      }
      const auto begin = Index(location.start);
      const auto end = Index(*location.end);
      const auto first_column = Index(location.columns->begin);
      const auto past_column = Index(location.columns->end);
      Prove(0 <= begin && begin <= end &&
                end <= Number(bank.size * bank.type.tile->rows) &&
                0 <= first_column && first_column <= past_column &&
                past_column <= Number(bank.type.tile->cols),
            "out-of-bounds rectangle in '" + bank.name + "'");
      return {bank, begin, end, first_column, past_column};
    }
    if (bank.type.tile.has_value() == location.end.has_value()) {
      Fail("expected " +
           std::string(bank.type.tile ? "a tile index" : "a slice") + " for '" +
           bank.name + "'");
    }

    auto begin = Index(location.start);
    auto end = location.end ? Index(*location.end) : begin + 1;
    Prove(begin >= 0 && begin <= end && end <= Number(bank.size),
          "out-of-bounds access to '" + bank.name + "'");
    if (bank.type.tile) {
      const auto height = Number(bank.type.tile->rows);
      return {bank, begin * height, end * height, Number(0),
              Number(bank.type.tile->cols)};
    }
    return {bank, std::move(begin), std::move(end), Number(0), Number(1)};
  }

  void RequireCovered(const Region& region, const std::vector<Region>& covering,
                      const std::string& message) {
    auto covered = context_.bool_val(false);
    for (const auto& candidate : covering) {
      if (&region.bank == &candidate.bank) {
        covered = covered || candidate.Contains(row_, column_);
      }
    }
    Prove(z3::implies(region.Contains(row_, column_), covered),
          message + " in '" + region.bank.name + "'");
  }

  ExpressionType TypeOf(Expression& expression) {
    if (const auto* location = std::get_if<Location>(&expression.node)) {
      const auto region = Resolve(*location);
      RequireCovered(region, reads_, "equation read is outside declared reads");
      if (location->columns) {
        expression.type = ValueType{region.bank.type.element, std::nullopt};
        return {*expression.type, std::nullopt,
                RectangleShape{region.end - region.begin,
                               region.past_column - region.first_column}};
      }
      expression.type = region.bank.type;
      std::optional<z3::expr> length;
      if (!region.bank.type.tile) {
        length = region.end - region.begin;
      }
      return {*expression.type, std::move(length)};
    }
    if (const auto* scalar = std::get_if<IndexExpr>(&expression.node)) {
      Index(*scalar);
      expression.type = ValueType{IntegerKind::kExact, std::nullopt};
      return {*expression.type, Number(1)};
    }

    if (const auto* literal = std::get_if<TileLiteral>(&expression.node)) {
      if (literal->rows.empty() || literal->rows.front().empty()) {
        Fail("tile literals must have at least one row and one column");
      }
      const auto cols = literal->rows.front().size();
      for (const auto& row : literal->rows) {
        if (row.size() != cols) {
          Fail("tile literal rows must have the same length");
        }
      }
      expression.type =
          ValueType{IntegerKind::kExact, TileShape{literal->rows.size(), cols}};
    } else {
      auto& operation = std::get<Operation>(expression.node);
      if (operation.kind == Operation::Kind::kPad ||
          operation.kind == Operation::Kind::kCrop) {
        auto type = CheckTileShapeOperation(operation);
        expression.type = type.value;
        return type;
      }
      expression.type = TypeOf(operation);
    }
    return {*expression.type, std::nullopt};
  }

  ExpressionType CheckTileShapeOperation(Operation& op) {
    if (op.args.size() != 3) {
      Fail("invalid tile shape operation arity");
    }
    const auto* rows = std::get_if<IndexExpr>(&op.args[1].node);
    const auto* cols = std::get_if<IndexExpr>(&op.args[2].node);
    if (!rows || !cols) {
      Fail("tile shape operation requires scalar dimensions");
    }
    const auto source = TypeOf(op.args[0]);
    if (op.kind == Operation::Kind::kPad) {
      const auto* height = std::get_if<Integer>(&rows->node);
      const auto* width = std::get_if<Integer>(&cols->node);
      if (!source.rectangle ||
          !std::holds_alternative<Location>(op.args[0].node) || !height ||
          !width || *height <= 0 || *width <= 0 ||
          *height * *width > std::vector<Integer>().max_size()) {
        Fail("pad_tile requires a rectangle and positive literal dimensions");
      }
      Prove(source.rectangle->rows <= Number(*height) &&
                source.rectangle->cols <= Number(*width),
            "rectangle exceeds pad_tile dimensions");
      return {
          {source.value.element, TileShape{height->convert_to<std::size_t>(),
                                           width->convert_to<std::size_t>()}},
          std::nullopt};
    }
    if (!source.value.tile) {
      Fail("crop_tile requires a fixed-shape tile");
    }
    auto height = Index(*rows);
    auto width = Index(*cols);
    Prove(0 <= height && height <= Number(source.value.tile->rows) &&
              0 <= width && width <= Number(source.value.tile->cols),
          "crop_tile dimensions exceed its input");
    return {{source.value.element, std::nullopt},
            std::nullopt,
            RectangleShape{std::move(height), std::move(width)}};
  }

  ValueType TypeOf(Operation& op) {
    if ((op.kind == Operation::Kind::kAdd && op.args.size() < 2) ||
        (op.kind == Operation::Kind::kMatmul && op.args.size() != 2) ||
        ((op.kind == Operation::Kind::kScale ||
          op.kind == Operation::Kind::kTransposeIf) &&
         op.args.size() != 2) ||
        (op.kind == Operation::Kind::kWrapI32 && op.args.size() != 1)) {
      Fail("invalid operation arity");
    }

    if (op.kind == Operation::Kind::kScale ||
        op.kind == Operation::Kind::kTransposeIf) {
      const auto tile = TypeOf(op.args[0]).value;
      const auto factor = TypeOf(op.args[1]);
      if (!tile.tile || !factor.slice_length) {
        Fail(
            "tile scaling and conditional transpose require a tile and scalar");
      }
      Prove(*factor.slice_length == 1, "expected one scalar value");
      if (op.kind == Operation::Kind::kTransposeIf &&
          tile.tile->rows != tile.tile->cols) {
        Fail("transpose_if requires a square tile");
      }
      return {IntegerKind::kExact, tile.tile};
    }
    std::vector<TileShape> shapes;
    for (auto& arg : op.args) {
      const auto type = TypeOf(arg).value;
      if (!type.tile) {
        Fail("arithmetic requires tile operands");
      }
      shapes.push_back(*type.tile);
    }
    switch (op.kind) {
      case Operation::Kind::kAdd:
        for (const auto shape : shapes) {
          if (shape != shapes.front()) {
            Fail("tile addition requires equal shapes");
          }
        }
        return {IntegerKind::kExact, shapes.front()};
      case Operation::Kind::kMatmul:
        if (shapes[0].cols != shapes[1].rows) {
          Fail("matmul_int requires matching inner dimensions");
        }
        if (shapes[0].rows >
            std::vector<Integer>().max_size() / shapes[1].cols) {
          Fail("matmul_int result shape is too large");
        }
        return {IntegerKind::kExact, TileShape{shapes[0].rows, shapes[1].cols}};
      case Operation::Kind::kWrapI32:
        return {IntegerKind::kI32, shapes.front()};
      case Operation::Kind::kScale:
      case Operation::Kind::kPad:
      case Operation::Kind::kCrop:
      case Operation::Kind::kTransposeIf:
        break;
    }
    Fail("unknown operation");
  }

  const Banks& banks_;
  Instruction& instruction_;
  z3::context context_;
  z3::solver solver_;
  z3::expr row_;
  z3::expr column_;
  std::unordered_map<std::string, z3::expr> operands_;
  std::unordered_map<std::string, z3::expr> locals_;
  std::unordered_set<std::string> index_registers_;
  std::vector<Region> reads_;
};

}  // namespace

ValidatedProgram Validate(Program program) {
  Banks banks;
  for (const auto& bank : program.banks) {
    if (!banks.emplace(bank.name, &bank).second) {
      throw std::invalid_argument("duplicate state bank '" + bank.name + "'");
    }
    if (bank.type.element == IntegerKind::kExact) {
      throw std::invalid_argument("state bank '" + bank.name +
                                  "' requires a fixed-width element type");
    }
    if (bank.is_register && (bank.type.tile || bank.size != 1)) {
      throw std::invalid_argument("invalid scalar register '" + bank.name +
                                  "'");
    }

    const auto max_elements = std::vector<std::int32_t>().max_size();
    if (bank.type.tile) {
      const auto [rows, cols] = *bank.type.tile;
      if (rows == 0 || cols == 0 ||
          rows > std::vector<Integer>().max_size() / cols) {
        throw std::invalid_argument("invalid tile shape for '" + bank.name +
                                    "'");
      }
    }
    if (bank.size > max_elements / bank.ElementsPerSlot()) {
      throw std::invalid_argument("state bank '" + bank.name +
                                  "' is too large");
    }
  }

  std::unordered_set<std::string> names;
  std::vector<const Encoding*> encodings;
  for (auto& instruction : program.instructions) {
    if (!names.insert(instruction.name).second) {
      throw std::invalid_argument("duplicate instruction '" + instruction.name +
                                  "'");
    }
    InstructionValidator(banks, instruction).Run();
    if (instruction.encoding) {
      for (const auto* previous : encodings) {
        if (EncodingOverlaps(*previous, *instruction.encoding)) {
          throw std::invalid_argument("overlapping RoCC encoding for '" +
                                      instruction.name + "'");
        }
      }
      encodings.push_back(&*instruction.encoding);
    }
  }
  return ValidatedProgram(std::move(program));
}

}  // namespace tisa
