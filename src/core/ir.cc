#include "src/core/ir.h"

#include <limits>
#include <stdexcept>
#include <utility>

namespace tisa::core {
namespace {

bool Fits(const Integer& value, Element element) {
  if (element == Element::kI8) {
    return value >= -128 && value <= 127;
  }
  return value >= std::numeric_limits<std::int32_t>::min() &&
         value <= std::numeric_limits<std::int32_t>::max();
}

std::size_t Offset(const Integer& value, std::size_t size) {
  if (value < 0 || value >= size) {
    throw std::invalid_argument("Core storage access out of bounds");
  }
  return value.convert_to<std::size_t>();
}

std::size_t Count(TensorType type) {
  const auto [rows, cols] = type.shape;
  if (rows == 0 || cols == 0 ||
      rows > std::numeric_limits<std::size_t>::max() / cols) {
    throw std::invalid_argument("invalid Core tensor shape");
  }
  return rows * cols;
}

void CheckStorage(const std::vector<std::int32_t>& values, Region region) {
  if (values.size() != region.size) {
    throw std::invalid_argument("incorrect Core storage size");
  }
  for (const auto value : values) {
    if (!Fits(value, region.element)) {
      throw std::invalid_argument("Core storage value does not fit its type");
    }
  }
}

const std::vector<std::int32_t>& Lookup(const Storage& storage,
                                        const std::string& name) {
  const auto found = storage.find(name);
  if (found == storage.end()) {
    throw std::invalid_argument("missing Core storage: " + name);
  }
  return found->second;
}

struct Span {
  std::size_t offset, rows, cols, stride;
};

using Writes = std::map<std::pair<std::string, std::size_t>, std::int32_t>;

class Evaluator {
 public:
  Evaluator(const Storage& storage, const std::vector<Integer>& variables)
      : storage_(storage) {
    for (std::size_t id = 0; id < variables.size(); ++id) {
      variables_.emplace(id, variables[id]);
    }
  }

  Integer Eval(const Value& expr) {
    if (!expr) {
      throw std::invalid_argument("missing Core expression");
    }
    return std::visit([&](const auto& node) { return EvalNode(node); },
                      expr->node);
  }

  void Stage(const std::vector<Effect>& effects,
             const std::map<std::string, Region>& regions, Writes& writes) {
    for (const auto& effect : effects) {
      if (const auto* loop = std::get_if<Loop>(&effect.node)) {
        ForEach(loop->range, [&] { Stage(loop->body, regions, writes); });
        continue;
      }
      const auto& update = std::get<Update>(effect.node);
      const auto& name = update.destination.storage;
      const auto region = regions.find(name);
      if (region == regions.end()) {
        throw std::invalid_argument("undeclared Core update storage");
      }
      const auto span = Resolve(update.destination);
      if (span.rows > 1 && span.stride < span.cols) {
        throw std::invalid_argument("overlapping Core update rows");
      }
      ForEach({update.row, Constant(0), Constant(span.rows), span.rows}, [&] {
        ForEach({update.col, Constant(0), Constant(span.cols), span.cols}, [&] {
          const auto row =
              EvalNode(Variable{update.row}).convert_to<std::size_t>();
          const auto col =
              EvalNode(Variable{update.col}).convert_to<std::size_t>();
          const auto offset = span.offset + row * span.stride + col;
          const auto value = Eval(update.value);
          if (!Fits(value, region->second.element)) {
            throw std::invalid_argument(
                "Core update does not fit destination type");
          }
          if (!writes
                   .emplace(std::make_pair(name, offset),
                            value.convert_to<std::int32_t>())
                   .second) {
            throw std::invalid_argument("overlapping Core updates");
          }
        });
      });
    }
  }

 private:
  template <typename Body>
  void ForEach(const Range& range, Body body) {
    const Integer begin = Eval(range.begin);
    const Integer end = Eval(range.end);
    if (end < begin || end - begin > range.limit) {
      throw std::invalid_argument("Core iteration exceeds its bound");
    }
    const auto [binding, inserted] = variables_.emplace(range.iterator, begin);
    if (!inserted) {
      throw std::invalid_argument("Core iteration variable already bound");
    }
    for (; binding->second < end; ++binding->second) {
      body();
    }
    variables_.erase(binding);
  }

  Span Resolve(const View& view) {
    const auto size = Lookup(storage_, view.storage).size();
    if (const auto* rect = std::get_if<Rectangle>(&view.layout)) {
      const Integer row = Eval(rect->row_begin);
      const Integer row_end = Eval(rect->row_end);
      const Integer col = Eval(rect->col_begin);
      const Integer col_end = Eval(rect->col_end);
      if (row < 0 || row_end < row || row_end > rect->height || col < 0 ||
          col_end < col || col_end > rect->width ||
          Integer(rect->height) * rect->width > size) {
        throw std::invalid_argument("Core rectangle is out of bounds");
      }
      if (row == row_end || col == col_end) {
        return {};
      }
      return {row.convert_to<std::size_t>() * rect->width +
                  col.convert_to<std::size_t>(),
              (row_end - row).convert_to<std::size_t>(),
              (col_end - col).convert_to<std::size_t>(), rect->width};
    }
    const auto& grid = std::get<Grid>(view.layout);
    const Integer rows = Eval(grid.rows);
    const Integer cols = Eval(grid.cols);
    if (rows == 0 || cols == 0) {
      return {};
    }
    const Integer offset = Eval(grid.byte_offset);
    const Integer stride = rows == 1 ? Integer(0) : Eval(grid.byte_stride);
    const auto width = grid.element_bytes;
    if (!width || rows < 0 || cols < 0 || offset < 0 || stride < 0 ||
        offset % width != 0 || stride % width != 0 || rows * cols > size ||
        offset / width + (rows - 1) * (stride / width) + cols > size) {
      throw std::invalid_argument("Core grid is out of bounds or misaligned");
    }
    return {(offset / width).convert_to<std::size_t>(),
            rows.convert_to<std::size_t>(), cols.convert_to<std::size_t>(),
            (stride / width).convert_to<std::size_t>()};
  }

  Integer EvalNode(const ViewRead& read) {
    const auto span = Resolve(read.view);
    const auto row = Eval(read.row);
    const auto col = Eval(read.col);
    if (read.zero_pad && row >= 0 && col >= 0 &&
        (row >= span.rows || col >= span.cols)) {
      return 0;
    }
    const auto index = span.offset + Offset(row, span.rows) * span.stride +
                       Offset(col, span.cols);
    return Lookup(storage_, read.view.storage)[index];
  }

  Integer EvalNode(const Integer& value) { return value; }

  Integer EvalNode(Variable var) {
    const auto found = variables_.find(var.id);
    if (found == variables_.end()) {
      throw std::invalid_argument("unbound Core variable");
    }
    return found->second;
  }

  Integer EvalNode(const Read& read) {
    const auto& values = Lookup(storage_, read.storage);
    return values[Offset(Eval(read.offset), values.size())];
  }

  Integer EvalNode(const Apply& apply) {
    const Integer lhs = Eval(apply.args.at(0));
    if (apply.op == Op::kSignExtendI8) {
      if (!Fits(lhs, Element::kI8)) {
        throw std::invalid_argument("Core sign extension expects an i8");
      }
      return lhs;
    }
    if (apply.op == Op::kWrapI32) {
      return WrapI32(lhs);
    }
    const Integer rhs = Eval(apply.args.at(1));
    switch (apply.op) {
      case Op::kAdd:
        return lhs + rhs;
      case Op::kSubtract:
        return lhs - rhs;
      case Op::kMultiply:
        return lhs * rhs;
      case Op::kDivide:
      case Op::kRemainder: {
        if (rhs <= 0) {
          throw std::invalid_argument("Core index divisor must be positive");
        }
        Integer remainder = lhs % rhs;
        if (remainder < 0) {
          remainder += rhs;
        }
        if (apply.op == Op::kDivide) {
          return (lhs - remainder) / rhs;
        }
        return remainder;
      }
      case Op::kLess:
        return lhs < rhs;
      case Op::kLessEqual:
        return lhs <= rhs;
      case Op::kEqual:
        return lhs == rhs;
      case Op::kSelectEqual:
        return Eval(apply.args.at(lhs == rhs ? 2 : 3));
      case Op::kSignExtendI8:
      case Op::kWrapI32:
        break;
    }
    throw std::invalid_argument("unknown Core operation");
  }

  Integer EvalNode(const Sum& sum) {
    Integer result = 0;
    ForEach(sum.range, [&] { result += Eval(sum.term); });
    return result;
  }

  const Storage& storage_;
  std::map<std::size_t, Integer> variables_;
};

}  // namespace

Value Constant(Integer value) {
  return std::make_shared<Expr>(Expr{std::move(value)});
}

Value Var(std::size_t id) { return std::make_shared<Expr>(Expr{Variable{id}}); }

Value Load(std::string storage, Value offset) {
  return std::make_shared<Expr>(
      Expr{Read{std::move(storage), std::move(offset)}});
}

Value Compute(Op op, std::vector<Value> args) {
  const std::size_t arity = op == Op::kSelectEqual                          ? 4
                            : op == Op::kWrapI32 || op == Op::kSignExtendI8 ? 1
                                                                            : 2;
  if (args.size() != arity) {
    throw std::invalid_argument("incorrect Core operation arity");
  }
  return std::make_shared<Expr>(Expr{Apply{op, std::move(args)}});
}

Value ReduceSum(Range range, Value term) {
  return std::make_shared<Expr>(Expr{Sum{std::move(range), std::move(term)}});
}

Value LoadView(View view, Value row, Value col, bool zero_pad) {
  return std::make_shared<Expr>(Expr{
      ViewRead{std::move(view), std::move(row), std::move(col), zero_pad}});
}

bool Equal(const Value& lhs, const Value& rhs) {
  if (lhs == rhs) {
    return true;
  }
  if (!lhs || !rhs || lhs->node.index() != rhs->node.index()) {
    return false;
  }
  if (const auto* integer = std::get_if<Integer>(&lhs->node)) {
    return *integer == std::get<Integer>(rhs->node);
  }
  if (const auto* var = std::get_if<Variable>(&lhs->node)) {
    return var->id == std::get<Variable>(rhs->node).id;
  }
  if (const auto* read = std::get_if<Read>(&lhs->node)) {
    const auto& other = std::get<Read>(rhs->node);
    return read->storage == other.storage && Equal(read->offset, other.offset);
  }
  if (const auto* sum = std::get_if<Sum>(&lhs->node)) {
    const auto& other = std::get<Sum>(rhs->node);
    return sum->range.iterator == other.range.iterator &&
           sum->range.limit == other.range.limit &&
           Equal(sum->range.begin, other.range.begin) &&
           Equal(sum->range.end, other.range.end) &&
           Equal(sum->term, other.term);
  }
  if (const auto* read = std::get_if<ViewRead>(&lhs->node)) {
    const auto& other = std::get<ViewRead>(rhs->node);
    if (read->zero_pad != other.zero_pad ||
        read->view.storage != other.view.storage ||
        !Equal(read->row, other.row) || !Equal(read->col, other.col) ||
        read->view.layout.index() != other.view.layout.index()) {
      return false;
    }
    if (const auto* rect = std::get_if<Rectangle>(&read->view.layout)) {
      const auto& right = std::get<Rectangle>(other.view.layout);
      return rect->height == right.height && rect->width == right.width &&
             Equal(rect->row_begin, right.row_begin) &&
             Equal(rect->row_end, right.row_end) &&
             Equal(rect->col_begin, right.col_begin) &&
             Equal(rect->col_end, right.col_end);
    }
    const auto& grid = std::get<Grid>(read->view.layout);
    const auto& right = std::get<Grid>(other.view.layout);
    return grid.element_bytes == right.element_bytes &&
           Equal(grid.rows, right.rows) && Equal(grid.cols, right.cols) &&
           Equal(grid.byte_offset, right.byte_offset) &&
           Equal(grid.byte_stride, right.byte_stride);
  }
  const auto& apply = std::get<Apply>(lhs->node);
  const auto& other = std::get<Apply>(rhs->node);
  if (apply.op != other.op || apply.args.size() != other.args.size()) {
    return false;
  }
  for (std::size_t i = 0; i < apply.args.size(); ++i) {
    if (!Equal(apply.args[i], other.args[i])) {
      return false;
    }
  }
  return true;
}

std::vector<std::int32_t> Evaluate(const Workload& workload,
                                   const Storage& inputs) {
  for (std::size_t i = 0; i < workload.inputs.size(); ++i) {
    const auto type = workload.input_types[i];
    CheckStorage(Lookup(inputs, workload.inputs[i]),
                 {type.element, Count(type)});
  }
  std::vector<std::int32_t> result;
  result.reserve(Count(workload.output_type));
  const auto [rows, cols] = workload.output_type.shape;
  for (std::size_t i = 0; i < rows; ++i) {
    for (std::size_t j = 0; j < cols; ++j) {
      const auto value = Evaluator(inputs, {i, j}).Eval(workload.body);
      if (!Fits(value, workload.output_type.element)) {
        throw std::invalid_argument("Core result does not fit output type");
      }
      result.push_back(value.convert_to<std::int32_t>());
    }
  }
  return result;
}

void Execute(const Transition& transition, const std::vector<Integer>& operands,
             Storage& state) {
  if (operands.size() != transition.operand_widths.size()) {
    throw std::invalid_argument("incorrect Core operand count");
  }
  for (std::size_t i = 0; i < operands.size(); ++i) {
    if (operands[i] < 0 ||
        operands[i] >= (Integer(1) << transition.operand_widths[i])) {
      throw std::invalid_argument("Core operand does not fit its type");
    }
  }
  for (const auto& [name, region] : transition.state) {
    CheckStorage(Lookup(state, name), region);
  }
  Evaluator evaluator(state, operands);
  for (const auto& condition : transition.preconditions) {
    if (evaluator.Eval(condition) == 0) {
      throw std::invalid_argument("Core precondition failed: " +
                                  transition.name);
    }
  }
  Writes writes;
  evaluator.Stage(transition.effects, transition.state, writes);
  for (const auto& [location, value] : writes) {
    state.at(location.first)[location.second] = value;
  }
}

}  // namespace tisa::core
