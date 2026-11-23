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

struct RectangleShape {
  z3::expr rows;
  z3::expr cols;
};

struct Region {
  const Bank& bank;
  z3::expr begin;
  z3::expr end;
  z3::expr first_column;
  z3::expr past_column;
  std::optional<RectangleShape> grid_shape = std::nullopt;
  std::optional<z3::expr> guard = std::nullopt;

  z3::expr Contains(const z3::expr& row, const z3::expr& column) const {
    const auto inside = begin <= row && row < end && first_column <= column &&
                        column < past_column;
    return guard ? *guard && inside : inside;
  }
};

struct ExpressionType {
  ValueType value;
  std::optional<z3::expr> slice_length;
  std::optional<RectangleShape> rectangle = std::nullopt;
};

struct ReductionIterator {
  z3::expr symbol;
  z3::expr begin;
  std::size_t limit;
};

class InstructionValidator {
 public:
  InstructionValidator(const Banks& banks, Instruction& instruction)
      : banks_(banks),
        instruction_(instruction),
        solver_(context_, "QF_AUFLIA"),
        nonlinear_product_(context_.function("product", context_.int_sort(),
                                             context_.int_sort(),
                                             context_.int_sort())),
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
    function_scope_ = locals_;
    for (auto& function : instruction_.functions) {
      if (!functions_.emplace(function.name, &function).second) {
        Fail("duplicate function '" + function.name + "'");
      }
    }
    for (const auto& comparison : instruction_.preconditions) {
      solver_.add(Compare(comparison));
    }
    if (auto* conditional = std::get_if<Conditional>(&instruction_.body)) {
      const auto condition = Compare(conditional->condition);
      const auto shared_registers = index_registers_;
      const auto shared_indexed_reads = indexed_reads_.size();
      const auto shared_locals = locals_;
      solver_.push();
      solver_.add(condition);
      CheckEffects(conditional->on_true);
      solver_.pop();

      locals_ = shared_locals;
      reads_.clear();
      index_registers_ = shared_registers;
      while (indexed_reads_.size() > shared_indexed_reads) {
        indexed_reads_.pop_back();
      }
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
      if (operands_.count(local.name) || locals_.count(local.name)) {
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
      if (read.grid) {
        Fail("declare the enclosing bank region for a checked grid");
      }
      reads_.push_back(Resolve(read));
    }
    std::vector<Region> writes;
    for (const auto& write : effects.writes) {
      if (write.grid) {
        Fail("declare the enclosing bank region for a checked grid");
      }
      writes.push_back(Resolve(write));
    }

    std::vector<Region> targets;
    CheckStatements(effects.statements, writes, targets, effects.writes_within);
    if (!effects.writes_within) {
      for (const auto& write : writes) {
        RequireCovered(write, targets,
                       "declared writes are missing equation targets");
      }
    }
    for (const auto& name : index_registers_) {
      RequireCovered(Resolve(Location{name, {}, std::nullopt}), reads_,
                     "scalar read is outside declared reads");
    }
    for (const auto& read : indexed_reads_) {
      RequireCovered(read, reads_,
                     "indexed scalar read is outside declared reads");
    }
  }

  std::pair<z3::expr, z3::expr> CheckRange(const LoopRange& range) {
    if (range.limit == 0 || range.limit > 64) {
      Fail("loop limit must be between 1 and 64");
    }
    if (operands_.count(range.iterator) || locals_.count(range.iterator)) {
      Fail("duplicate loop binding '" + range.iterator + "'");
    }
    const auto begin = Index(range.bounds.begin);
    const auto end = Index(range.bounds.end);
    Prove(begin <= end && end - begin <= Number(range.limit),
          "loop can exceed its declared limit or has reversed bounds");
    return {begin, end};
  }

  template <typename Check>
  void CheckIterations(const LoopRange& range,
                       const std::vector<Binding>& bindings, Check check) {
    const auto [begin, end] = CheckRange(range);
    const auto outer_locals = locals_;
    for (std::size_t offset = 0; offset < range.limit; ++offset) {
      if (++iterations_checked_ > 4096) {
        Fail("nested loops exceed the validation expansion limit");
      }
      const auto value = (begin + Number(offset)).simplify();
      active_guards_.push_back(value < end);
      locals_.emplace(range.iterator, value);
      BindLocals(bindings);
      check();
      locals_ = outer_locals;
      active_guards_.pop_back();
    }
  }

  std::optional<z3::expr> ActiveGuard() {
    if (active_guards_.empty()) {
      return std::nullopt;
    }
    auto guard = active_guards_.front();
    for (std::size_t i = 1; i < active_guards_.size(); ++i) {
      guard = guard && active_guards_[i];
    }
    return guard;
  }

  void CheckStatements(std::vector<Statement>& statements,
                       const std::vector<Region>& writes,
                       std::vector<Region>& targets, bool writes_within) {
    for (auto& statement : statements) {
      if (auto* loop = std::get_if<ForLoop>(&statement.node)) {
        CheckIterations(loop->range, loop->locals, [&] {
          CheckStatements(loop->body, writes, targets, writes_within);
        });
        continue;
      }
      auto& equation = std::get<Equation>(statement.node);
      auto target = Resolve(equation.target);
      target.guard = ActiveGuard();
      if (target.grid_shape && !writes_within) {
        Fail("checked grid assignments require 'writes within'");
      }
      const auto rhs = TypeOf(equation.rhs);
      if (equation.target.columns || target.grid_shape || rhs.rectangle) {
        if ((!target.bank.type.tile && !target.grid_shape) ||
            (!rhs.rectangle && !rhs.value.tile)) {
          Fail("assignment shape mismatch for '" + target.bank.name + "'");
        }
        const auto source = rhs.rectangle
                                ? *rhs.rectangle
                                : RectangleShape{Number(rhs.value.tile->rows),
                                                 Number(rhs.value.tile->cols)};
        const auto shape =
            target.grid_shape
                ? *target.grid_shape
                : RectangleShape{target.end - target.begin,
                                 target.past_column - target.first_column};
        Prove(shape.rows == source.rows && shape.cols == source.cols,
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
        if (&target.bank == &previous.bank && !target.grid_shape &&
            !previous.grid_shape) {
          Prove(!(target.Contains(row_, column_) &&
                  previous.Contains(row_, column_)),
                "overlapping equation targets in '" + target.bank.name + "'");
        }
      }
      targets.push_back(std::move(target));
    }
  }

  [[noreturn]] void Fail(const std::string& message) const {
    throw std::invalid_argument("instruction '" + instruction_.name +
                                "': " + message);
  }

  z3::expr Number(const Integer& value) {
    return context_.int_val(value.str().c_str());
  }

  void BoundScalar(const Bank& bank, const z3::expr& value) {
    const bool i8 = bank.type.element == IntegerKind::kI8;
    solver_.add(
        value >= Number(i8 ? -128 : std::numeric_limits<std::int32_t>::min()) &&
        value <= Number(i8 ? 127 : std::numeric_limits<std::int32_t>::max()));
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
      Fail("unknown operand or local binding '" + *name + "'");
    }
    if (const auto* reg = std::get_if<RegisterRef>(&index.node)) {
      const auto bank = banks_.find(reg->name);
      if (reg->index) {
        if (bank == banks_.end() || bank->second->is_register ||
            bank->second->type.tile) {
          Fail("expected a flat scalar bank for '$" + reg->name + "'");
        }
        const auto slot = Index(*reg->index);
        Prove(0 <= slot && slot < Number(bank->second->size),
              "out-of-bounds scalar read in '$" + reg->name + "'");
        const auto type =
            context_.array_sort(context_.int_sort(), context_.int_sort());
        const auto array =
            context_.constant(("scalar_bank." + reg->name).c_str(), type);
        const auto value = z3::select(array, slot);
        BoundScalar(*bank->second, value);
        indexed_reads_.push_back({*bank->second, slot, slot + 1, Number(0),
                                  Number(1), std::nullopt, ActiveGuard()});
        return value;
      }
      if (bank == banks_.end() || !bank->second->is_register) {
        Fail("unknown scalar register '$" + reg->name + "'");
      }
      const auto symbol = context_.int_const(("register." + reg->name).c_str());
      if (index_registers_.insert(reg->name).second) {
        BoundScalar(*bank->second, symbol);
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
      case Kind::kMultiply: {
        const auto left = lhs.simplify();
        const auto right = rhs.simplify();
        if (!left.is_numeral() && !right.is_numeral()) {
          return NonlinearProduct(left, right);
        }
        return left * right;
      }
      case Kind::kDivide:
        return lhs / rhs;
      case Kind::kRemainder:
        return z3::mod(lhs, rhs);
      case Kind::kSelectEqual:
        break;
    }
    Fail("unknown index operation");
  }

  z3::expr NonlinearProduct(z3::expr left, z3::expr right) {
    // Keep the solver in linear arithmetic. A product with an enumerated
    // constant factor is exact on that case. Other products are conservative
    // for static proofs and evaluate exactly in checked grids at runtime.
    const auto abstract = nonlinear_product_(left, right);
    for (const auto& [symbol, begin, limit] : reduction_iterators_) {
      auto result = abstract;
      z3::expr_vector from(context_);
      from.push_back(symbol);
      bool has_exact_case = false;
      for (std::size_t offset = 0; offset < limit; ++offset) {
        const auto value = (begin + Number(offset)).simplify();
        z3::expr_vector to(context_);
        to.push_back(value);
        const auto lhs = left.substitute(from, to).simplify();
        const auto rhs = right.substitute(from, to).simplify();
        if (lhs.is_numeral() || rhs.is_numeral()) {
          result = z3::ite(symbol == value, lhs * rhs, result);
          has_exact_case = true;
        }
      }
      if (has_exact_case) {
        return result;
      }
    }
    return abstract;
  }

  // Search for an operand assignment (and, for coverage, a slot) that violates
  // the property while satisfying the instruction's preconditions.
  void Prove(const z3::expr& property, const std::string& message) {
    solver_.push();
    for (const auto& guard : active_guards_) {
      solver_.add(guard);
    }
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
    if (location.grid) {
      if (bank.is_register) {
        Fail("checked grid requires an array bank");
      }
      const auto& grid = *location.grid;
      Index(grid.byte_offset);
      Index(grid.byte_stride);
      const auto rows = Index(grid.rows);
      const auto cols = Index(grid.cols);
      Prove(0 <= rows && 0 <= cols,
            "checked grid dimensions must be nonnegative");
      return {bank,
              Number(0),
              Number(bank.size * (bank.type.tile ? bank.type.tile->rows : 1)),
              Number(0),
              Number(bank.type.tile ? bank.type.tile->cols : 1),
              RectangleShape{rows, cols}};
    }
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
      if (region.grid_shape || location->columns) {
        expression.type = ValueType{region.bank.type.element, std::nullopt};
        return {*expression.type, std::nullopt,
                region.grid_shape
                    ? *region.grid_shape
                    : RectangleShape{region.end - region.begin,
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

    if (auto* reduction = std::get_if<Reduction>(&expression.node)) {
      const auto [begin, end] = CheckRange(reduction->range);
      if (reduction->kind == Reduction::Kind::kMax) {
        Prove(begin < end, "max requires a nonempty range");
      }
      // A reduction does not write state. Check its body for an arbitrary
      // iteration instead of expanding it to check for conflicting writes.
      const auto iterator = z3::expr(
          context_,
          Z3_mk_fresh_const(context_, "reduction", context_.int_sort()));
      const auto outer_locals = locals_;
      active_guards_.push_back(begin <= iterator && iterator < end);
      reduction_iterators_.push_back({iterator, begin, reduction->range.limit});
      locals_.emplace(reduction->range.iterator, iterator);
      BindLocals(reduction->locals);
      const auto type = TypeOf(reduction->body.front()).value;
      locals_ = outer_locals;
      reduction_iterators_.pop_back();
      active_guards_.pop_back();
      if (!type.tile) {
        Fail("reduction requires a fixed tile shape");
      }
      expression.type = ValueType{IntegerKind::kExact, type.tile};
      return {*expression.type, std::nullopt};
    }
    if (const auto* call = std::get_if<Call>(&expression.node)) {
      auto type = CheckCall(*call);
      expression.type = type.value;
      return type;
    }
    if (auto* guarded = std::get_if<GuardedExpression>(&expression.node)) {
      auto conjunction = context_.bool_val(true);
      for (const auto& condition : guarded->conditions) {
        auto predicate = Compare(condition);
        conjunction = conjunction && predicate;
        active_guards_.push_back(std::move(predicate));
      }
      const auto then_type = TypeOf(guarded->branches[0]).value;
      for (std::size_t i = 0; i < guarded->conditions.size(); ++i) {
        active_guards_.pop_back();
      }
      active_guards_.push_back(!conjunction);
      const auto else_type = TypeOf(guarded->branches[1]).value;
      active_guards_.pop_back();
      if (!then_type.tile || then_type.tile != else_type.tile) {
        Fail("if expression branches must have the same fixed tile shape");
      }
      expression.type = ValueType{IntegerKind::kExact, then_type.tile};
      return {*expression.type, std::nullopt};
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

  ExpressionType CheckCall(const Call& call) {
    const auto found = functions_.find(call.name);
    if (found == functions_.end()) {
      Fail("unknown function '" + call.name + "'");
    }
    auto& function = *found->second;
    if (call.args.size() != function.params.size()) {
      Fail("wrong argument count for function '" + call.name + "'");
    }
    if (!active_functions_.insert(call.name).second) {
      Fail("recursive function '" + call.name + "'");
    }
    auto scope = function_scope_;
    for (std::size_t i = 0; i < call.args.size(); ++i) {
      const auto& param = function.params[i];
      if (operands_.count(param) ||
          !scope.emplace(param, Index(call.args[i])).second) {
        Fail("duplicate function parameter '" + param + "'");
      }
    }
    locals_.swap(scope);
    BindLocals(function.locals);
    auto type = TypeOf(function.result);
    locals_.swap(scope);
    active_functions_.erase(call.name);
    return type;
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
        (op.kind == Operation::Kind::kWrapI32 && op.args.size() != 1) ||
        (op.kind == Operation::Kind::kClamp && op.args.size() != 3)) {
      Fail("invalid operation arity");
    }

    if (op.kind == Operation::Kind::kClamp) {
      const auto tile = TypeOf(op.args[0]).value;
      const auto* lower = std::get_if<IndexExpr>(&op.args[1].node);
      const auto* upper = std::get_if<IndexExpr>(&op.args[2].node);
      if (!tile.tile || !lower || !upper) {
        Fail("clamp_int requires a tile and two scalar bounds");
      }
      const auto minimum = Index(*lower);
      const auto maximum = Index(*upper);
      Prove(minimum <= maximum, "clamp_int bounds are reversed");
      op.args[1].type = ValueType{IntegerKind::kExact, std::nullopt};
      op.args[2].type = op.args[1].type;
      return {IntegerKind::kExact, tile.tile};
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
      case Operation::Kind::kClamp:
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
  z3::func_decl nonlinear_product_;
  z3::expr row_;
  z3::expr column_;
  std::unordered_map<std::string, z3::expr> operands_;
  std::unordered_map<std::string, z3::expr> locals_;
  std::unordered_map<std::string, z3::expr> function_scope_;
  std::unordered_map<std::string, Function*> functions_;
  std::unordered_set<std::string> active_functions_;
  std::vector<z3::expr> active_guards_;
  std::vector<ReductionIterator> reduction_iterators_;
  std::size_t iterations_checked_ = 0;
  std::unordered_set<std::string> index_registers_;
  std::vector<Region> indexed_reads_;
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
