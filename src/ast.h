#ifndef TISA_AST_H_
#define TISA_AST_H_

#include <boost/multiprecision/cpp_int.hpp>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace tisa {

using Integer = boost::multiprecision::cpp_int;

enum class IntegerKind { kI8, kI32, kExact };

struct TileShape {
  std::size_t rows;
  std::size_t cols;

  bool operator==(const TileShape& other) const {
    return rows == other.rows && cols == other.cols;
  }
  bool operator!=(const TileShape& other) const { return !(*this == other); }
};

struct ValueType {
  IntegerKind element;
  // With no tile shape, the value is a one-dimensional buffer slice.
  std::optional<TileShape> tile;
};

struct Bank {
  std::string name;
  ValueType type;
  // Number of tiles in a tile bank, or elements in a flat buffer.
  std::size_t size;
  bool is_register = false;

  std::size_t ElementsPerSlot() const {
    return type.tile ? type.tile->rows * type.tile->cols : 1;
  }
};

struct IndexExpr;
struct IndexArithmetic {
  enum class Kind {
    kAdd,
    kSubtract,
    kMultiply,
    kDivide,
    kRemainder,
    kSelectEqual
  } kind;
  std::vector<IndexExpr> args;
};

struct RegisterRef {
  std::string name;
  std::shared_ptr<const IndexExpr> index;
};

struct IndexExpr {
  std::variant<std::monostate, Integer, std::string, RegisterRef,
               IndexArithmetic>
      node;
  bool empty() const { return std::holds_alternative<std::monostate>(node); }
};

struct IndexRange {
  IndexExpr begin;
  IndexExpr end;
};

struct Grid {
  IndexExpr byte_offset;
  IndexExpr rows;
  IndexExpr cols;
  IndexExpr byte_stride;
};

struct Location {
  std::string bank;
  IndexExpr start;  // Empty for an unindexed scalar register.
  std::optional<IndexExpr> end;
  // With columns present, start and end select physical rows of a tile bank.
  std::optional<IndexRange> columns = std::nullopt;
  std::optional<Grid> grid = std::nullopt;
};

struct Comparison {
  IndexExpr lhs;
  IndexExpr rhs;
  enum class Op { kLess, kLessEqual, kEqual } op;
};

struct TileLiteral {
  std::vector<std::vector<Integer>> rows;
};

struct Binding {
  std::string name;
  IndexExpr value;
};

struct LoopRange {
  std::string iterator;
  IndexRange bounds;
  std::size_t limit;
};

struct Expression;
struct Reduction {
  enum class Kind { kSum, kMax } kind;
  LoopRange range;
  std::vector<Binding> locals;
  std::vector<Expression> body;
};

struct GuardedExpression {
  std::vector<Comparison> conditions;
  std::vector<Expression> branches;
};

struct Call {
  std::string name;
  std::vector<IndexExpr> args;
};

struct Operation {
  enum class Kind {
    kAdd,
    kMatmul,
    kScale,
    kClamp,
    kWrapI32,
    kPad,
    kCrop,
    kTransposeIf
  } kind;
  std::vector<Expression> args;
};

struct Expression {
  std::variant<Location, TileLiteral, IndexExpr, Operation, Reduction, Call,
               GuardedExpression>
      node;
  // Filled by validation. A slice's length is derived from its location.
  std::optional<ValueType> type;
};

struct Equation {
  Location target;
  Expression rhs;
};

struct Statement;
struct ForLoop {
  LoopRange range;
  std::vector<Binding> locals;
  std::vector<Statement> body;
};

struct Statement {
  std::variant<Equation, ForLoop> node;
};

struct Operand {
  std::string name;
  unsigned width = 32;
};

struct Function {
  std::string name;
  std::vector<std::string> params;
  std::vector<Binding> locals;
  Expression result;
};

struct Effects {
  std::vector<Binding> locals;
  std::vector<Comparison> preconditions;
  std::vector<Location> reads;
  std::vector<Location> writes;
  std::vector<Statement> statements;
  bool writes_within = false;
};

struct Conditional {
  Comparison condition;
  Effects on_true;
  Effects on_false;
};

struct EncodingField {
  enum class Register { kRs1, kRs2 } reg;
  std::size_t begin;
  std::size_t end;
  std::variant<Integer, std::string> value;
};

struct Encoding {
  std::size_t funct;
  std::vector<EncodingField> fields;
};

struct Instruction {
  std::string name;
  std::vector<Operand> operands;
  std::vector<Binding> locals;
  std::vector<Function> functions;
  std::vector<Comparison> preconditions;
  std::variant<Effects, Conditional> body;
  std::optional<Encoding> encoding;
};

struct Program {
  std::vector<Bank> banks;
  std::vector<Instruction> instructions;
};

}  // namespace tisa

#endif  // TISA_AST_H_
