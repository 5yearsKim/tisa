#include "src/core/ir.h"

#include <limits>
#include <stdexcept>
#include <utility>

namespace tisa::core {
namespace {

bool fits(const Integer& value, Element element) {
  if (element == Element::kI8) {
    return value >= -128 && value <= 127;
  }
  return value >= std::numeric_limits<std::int32_t>::min() &&
         value <= std::numeric_limits<std::int32_t>::max();
}

std::size_t check_offset(const Integer& value, std::size_t size) {
  if (value < 0 || value >= size) {
    throw std::invalid_argument("Core storage access out of bounds");
  }
  return value.convert_to<std::size_t>();
}

std::size_t count_elements(TensorType type) {
  const auto [rows, cols] = type.shape;
  if (rows == 0 || cols == 0 ||
      rows > std::numeric_limits<std::size_t>::max() / cols) {
    throw std::invalid_argument("invalid Core tensor shape");
  }
  return rows * cols;
}

void check_storage(const std::vector<std::int32_t>& values, Region region) {
  if (values.size() != region.size) {
    throw std::invalid_argument("incorrect Core storage size");
  }
  for (const auto value : values) {
    if (!fits(value, region.element)) {
      throw std::invalid_argument("Core storage value does not fit its type");
    }
  }
}

const std::vector<std::int32_t>& lookup(const Storage& storage,
                                        const std::string& name) {
  const auto found = storage.find(name);
  if (found == storage.end()) {
    throw std::invalid_argument("missing Core storage: " + name);
  }
  return found->second;
}

using Writes = std::map<std::pair<std::string, std::size_t>, std::int32_t>;

class Evaluator {
 public:
  Evaluator(const Storage& storage, const std::vector<Integer>& variables)
      : storage_(storage) {
    for (std::size_t id = 0; id < variables.size(); ++id) {
      variables_.emplace(id, variables[id]);
    }
  }

  Integer evaluate(const Value& expr) {
    if (!expr) {
      throw std::invalid_argument("missing Core expression");
    }
    return std::visit([&](const auto& node) { return evaluate_node(node); },
                      expr->node);
  }

  void stage_effects(const std::vector<Effect>& effects,
                     const std::map<std::string, Region>& regions,
                     Writes& writes) {
    for (const auto& effect : effects) {
      if (const auto* loop = std::get_if<Loop>(&effect.node)) {
        for_each(loop->range,
                 [&] { stage_effects(loop->body, regions, writes); });
        continue;
      }
      if (const auto* conditional =
              std::get_if<ConditionalEffect>(&effect.node)) {
        const auto& branch = evaluate(conditional->condition) != 0
                                 ? conditional->on_true
                                 : conditional->on_false;
        for (const auto& condition : branch.preconditions) {
          if (evaluate(condition) == 0) {
            throw std::invalid_argument("Core branch precondition failed");
          }
        }
        stage_effects(branch.effects, regions, writes);
        continue;
      }
      const auto& update = std::get<Update>(effect.node);
      const auto& name = update.destination.storage;
      const auto region = regions.find(name);
      if (region == regions.end()) {
        throw std::invalid_argument("undeclared Core update storage");
      }
      const auto span = resolve(update.destination, region->second.size);
      if (span.rows > 1 && span.stride < span.cols) {
        throw std::invalid_argument("overlapping Core update rows");
      }
      for_each(
          {update.row, make_constant(0), make_constant(span.rows), span.rows},
          [&] {
            for_each(
                {update.col, make_constant(0), make_constant(span.cols),
                 span.cols},
                [&] {
                  const auto row = evaluate_node(Variable{update.row})
                                       .convert_to<std::size_t>();
                  const auto col = evaluate_node(Variable{update.col})
                                       .convert_to<std::size_t>();
                  const auto offset = span.offset + row * span.stride + col;
                  const auto value = evaluate(update.value);
                  if (!fits(value, region->second.element)) {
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
  void for_each(const Range& range, Body body) {
    const Integer begin = evaluate(range.begin);
    const Integer end = evaluate(range.end);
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

 public:
  Span resolve(const View& view, std::size_t size) {
    if (const auto* rect = std::get_if<Rectangle>(&view.layout)) {
      const Integer row = evaluate(rect->row_begin);
      const Integer row_end = evaluate(rect->row_end);
      const Integer col = evaluate(rect->col_begin);
      const Integer col_end = evaluate(rect->col_end);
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
    const Integer rows = evaluate(grid.rows);
    const Integer cols = evaluate(grid.cols);
    if (rows == 0 || cols == 0) {
      return {};
    }
    const Integer offset = evaluate(grid.byte_offset);
    const Integer stride = rows == 1 ? Integer(0) : evaluate(grid.byte_stride);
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

 private:
  Integer evaluate_node(const ViewRead& read) {
    const auto span =
        resolve(read.view, lookup(storage_, read.view.storage).size());
    const auto row = evaluate(read.row);
    const auto col = evaluate(read.col);
    if (read.zero_pad && row >= 0 && col >= 0 &&
        (row >= span.rows || col >= span.cols)) {
      return 0;
    }
    const auto index = span.offset +
                       check_offset(row, span.rows) * span.stride +
                       check_offset(col, span.cols);
    return lookup(storage_, read.view.storage)[index];
  }

  Integer evaluate_node(const Integer& value) { return value; }

  Integer evaluate_node(Variable var) {
    const auto found = variables_.find(var.id);
    if (found == variables_.end()) {
      throw std::invalid_argument("unbound Core variable");
    }
    return found->second;
  }

  Integer evaluate_node(const Read& read) {
    const auto& values = lookup(storage_, read.storage);
    return values[check_offset(evaluate(read.offset), values.size())];
  }

  Integer evaluate_node(const Apply& apply) {
    const Integer lhs = evaluate(apply.args.at(0));
    if (apply.op == Op::kSignExtendI8) {
      if (!fits(lhs, Element::kI8)) {
        throw std::invalid_argument("Core sign extension expects an i8");
      }
      return lhs;
    }
    if (apply.op == Op::kWrapI32) {
      return wrap_i32(lhs);
    }
    const Integer rhs = evaluate(apply.args.at(1));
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
        return evaluate(apply.args.at(lhs == rhs ? 2 : 3));
      case Op::kSignExtendI8:
      case Op::kWrapI32:
        break;
    }
    throw std::invalid_argument("unknown Core operation");
  }

  Integer evaluate_node(const Sum& sum) {
    Integer result = 0;
    for_each(sum.range, [&] { result += evaluate(sum.term); });
    return result;
  }

  const Storage& storage_;
  std::map<std::size_t, Integer> variables_;
};

}  // namespace

Span resolve_operand_view(const View& view, std::size_t bank_size,
                          const std::vector<Integer>& operands) {
  return Evaluator({}, operands).resolve(view, bank_size);
}

Value make_constant(Integer value) {
  return std::make_shared<Expr>(Expr{std::move(value)});
}

Value make_variable(std::size_t id) {
  return std::make_shared<Expr>(Expr{Variable{id}});
}

Value load(std::string storage, Value offset) {
  return std::make_shared<Expr>(
      Expr{Read{std::move(storage), std::move(offset)}});
}

Value compute(Op op, std::vector<Value> args) {
  const std::size_t arity = op == Op::kSelectEqual                          ? 4
                            : op == Op::kWrapI32 || op == Op::kSignExtendI8 ? 1
                                                                            : 2;
  if (args.size() != arity) {
    throw std::invalid_argument("incorrect Core operation arity");
  }
  return std::make_shared<Expr>(Expr{Apply{op, std::move(args)}});
}

Value reduce_sum(Range range, Value term) {
  return std::make_shared<Expr>(Expr{Sum{std::move(range), std::move(term)}});
}

Value load_view(View view, Value row, Value col, bool zero_pad) {
  return std::make_shared<Expr>(Expr{
      ViewRead{std::move(view), std::move(row), std::move(col), zero_pad}});
}

std::vector<std::int32_t> evaluate(const Workload& workload,
                                   const Storage& inputs) {
  for (std::size_t i = 0; i < workload.inputs.size(); ++i) {
    const auto type = workload.input_types[i];
    check_storage(lookup(inputs, workload.inputs[i]),
                  {type.element, count_elements(type)});
  }
  std::vector<std::int32_t> result;
  result.reserve(count_elements(workload.output_type));
  const auto [rows, cols] = workload.output_type.shape;
  for (std::size_t i = 0; i < rows; ++i) {
    for (std::size_t j = 0; j < cols; ++j) {
      const auto value = Evaluator(inputs, {i, j}).evaluate(workload.body);
      if (!fits(value, workload.output_type.element)) {
        throw std::invalid_argument("Core result does not fit output type");
      }
      result.push_back(value.convert_to<std::int32_t>());
    }
  }
  return result;
}

void execute(const Transition& transition, const std::vector<Integer>& operands,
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
    check_storage(lookup(state, name), region);
  }
  Evaluator evaluator(state, operands);
  for (const auto& condition : transition.preconditions) {
    if (evaluator.evaluate(condition) == 0) {
      throw std::invalid_argument("Core precondition failed: " +
                                  transition.name);
    }
  }
  Writes writes;
  evaluator.stage_effects(transition.effects, transition.state, writes);
  for (const auto& [location, value] : writes) {
    state.at(location.first)[location.second] = value;
  }
}

}  // namespace tisa::core
