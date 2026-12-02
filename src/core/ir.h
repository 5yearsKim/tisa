#ifndef TISA_CORE_IR_H_
#define TISA_CORE_IR_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include "src/integer.h"

namespace tisa::core {

enum class Element { kI8, kI32 };

struct TensorType {
  Element element;
  std::array<std::size_t, 2> shape;
};

struct Expr;
using Value = std::shared_ptr<const Expr>;

struct Variable {
  std::size_t id;
};
struct Read {
  std::string storage;
  Value offset;
};
enum class Op {
  kAdd,
  kSubtract,
  kMultiply,
  kDivide,
  kRemainder,
  kSignExtendI8,
  kWrapI32,
  kLess,
  kLessEqual,
  kEqual,
  kSelectEqual,
};
struct Apply {
  Op op;
  std::vector<Value> args;
};
struct Range {
  std::size_t iterator;
  Value begin;
  Value end;
  std::size_t limit;
};
struct Sum {
  Range range;
  Value term;
};

// Rectangles use element coordinates. Grids use a byte offset and byte stride.
struct Rectangle {
  Value row_begin, row_end, col_begin, col_end;
  std::size_t height, width;
};
struct Grid {
  Value byte_offset, rows, cols, byte_stride;
  unsigned element_bytes;
};
struct View {
  std::string storage;
  std::variant<Rectangle, Grid> layout;
};
struct Span {
  std::size_t offset, rows, cols, stride;  // In elements.
};

// Resolves an operand-dependent view without reading machine state.
Span resolve_operand_view(const View& view, std::size_t bank_size,
                          const std::vector<Integer>& operands);

struct ViewRead {
  View view;
  Value row, col;
  bool zero_pad;
};

struct Expr {
  std::variant<Integer, Variable, Read, Apply, Sum, ViewRead> node;
};

Value make_constant(Integer value);
Value make_variable(std::size_t id);
Value load(std::string storage, Value offset);
Value compute(Op op, std::vector<Value> args);
Value reduce_sum(Range range, Value term);
Value load_view(View view, Value row, Value col, bool zero_pad = false);

// Dense row-major tensors. The body binds variables 0 and 1 to the output
// coordinates, while reduction expressions introduce their own variables.
struct Workload {
  std::string name;
  std::array<std::string, 2> inputs;
  std::array<TensorType, 2> input_types;
  TensorType output_type;
  Value body;
};

struct Region {
  Element element;
  std::size_t size;
};
struct Update {
  View destination;
  std::size_t row, col;
  Value value;
};
struct Effect;
struct Loop {
  Range range;
  std::vector<Effect> body;
};
struct Branch {
  std::vector<Value> preconditions;
  std::vector<Effect> effects;
};
struct ConditionalEffect {
  Value condition;
  Branch on_true, on_false;
};
struct Effect {
  std::variant<Update, Loop, ConditionalEffect> node;
};
struct Transition {
  std::string name;
  // Operand variables are allocated in declaration order.
  std::vector<unsigned> operand_widths;
  std::map<std::string, Region> state;
  std::vector<Value> preconditions;
  std::vector<Effect> effects;
};

struct InstructionStep {
  Transition instruction;
  std::vector<Integer> operands;
};

using Storage = std::map<std::string, std::vector<std::int32_t>>;

// Bad shapes, bindings, and accesses throw std::invalid_argument.
std::vector<std::int32_t> evaluate(const Workload& workload,
                                   const Storage& inputs);

// All expressions read the pre-instruction state. An error leaves it intact.
void execute(const Transition& transition, const std::vector<Integer>& operands,
             Storage& state);

}  // namespace tisa::core

#endif  // TISA_CORE_IR_H_
