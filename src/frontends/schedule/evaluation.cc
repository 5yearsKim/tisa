#include "src/frontends/schedule/evaluation.h"

#include <algorithm>
#include <limits>
#include <set>
#include <utility>
#include <variant>

#include "src/frontends/schedule/parse_support.h"
#include "src/frontends/tisa/lower.h"
#include "src/targets/gemmini/gemmini.h"

namespace tisa::schedule {
namespace {

using core::compute;
using core::make_constant;
using core::make_variable;
using core::Op;
using core::Value;

Integer lower_integer(ScheduleParser::IntegerContext* literal) {
  const auto* digits = literal->UINT()->getSymbol();
  auto value = parse_integer(digits);
  return literal->getStart() == digits ? value : -value;
}

std::size_t parse_size(const antlr4::Token* token) {
  const Integer value = parse_integer(token);
  if (value > std::numeric_limits<std::size_t>::max()) {
    fail(token, "integer is too large");
  }
  return value.convert_to<std::size_t>();
}

std::size_t resolve_dimension(ScheduleParser::DimensionContext* dimension,
                              const Shapes& shapes) {
  if (dimension->UINT()) {
    return parse_size(dimension->getStart());
  }
  const auto found = shapes.find(dimension->getText());
  if (found == shapes.end()) {
    fail(dimension->getStart(),
         "unknown shape parameter '" + dimension->getText() + "'");
  }
  return found->second;
}

std::size_t resolve_tensor_dimension(ScheduleParser::ScalarExprContext* expr,
                                     const Shapes& shapes);

core::TensorType tensor_type(ScheduleParser::TensorContext& tensor,
                             const Shapes& shapes) {
  return {tensor.element->getText() == "i8" ? core::Element::kI8
                                            : core::Element::kI32,
          {resolve_tensor_dimension(tensor.rows, shapes),
           resolve_tensor_dimension(tensor.cols, shapes)}};
}

using TensorTypes = std::map<std::string, core::TensorType>;

Value lower_convolution(ScheduleParser::ConvolutionContext& conv,
                        const TensorTypes& inputs,
                        const core::TensorType& output, const Shapes& shapes) {
  if (conv.operation->getText() != "conv2d") {
    fail(conv.operation, "expected conv2d");
  }
  const auto dimension = [&](auto* field) {
    return resolve_dimension(field, shapes);
  };
  const auto batch = dimension(conv.batch);
  const auto height = dimension(conv.height);
  const auto width = dimension(conv.width);
  const auto kh = dimension(conv.kernelHeight);
  const auto kw = dimension(conv.kernelWidth);
  const auto ic = dimension(conv.inGroup);
  const auto oc = dimension(conv.outGroup);
  const auto groups = dimension(conv.groups);
  const auto oh = dimension(conv.outHeight);
  const auto ow = dimension(conv.outWidth);
  const auto sh = dimension(conv.strideHeight);
  const auto sw = dimension(conv.strideWidth);
  const auto pt = dimension(conv.padTop);
  const auto pl = dimension(conv.padLeft);
  const auto pb = dimension(conv.padBottom);
  const auto pr = dimension(conv.padRight);
  const auto dh = dimension(conv.dilationHeight);
  const auto dw = dimension(conv.dilationWidth);
  if (std::min({batch, height, width, kh, kw, ic, oc, groups, oh, ow,
                sh, sw, dh, dw}) == 0) {
    fail(conv.getStart(), "conv2d dimensions, strides and dilations must be positive");
  }
  const auto output_extent = [](Integer padded, Integer kernel,
                                 std::size_t stride) -> Integer {
    return padded < kernel ? Integer(0) : (padded - kernel) / stride + 1;
  };
  if (oh != output_extent(Integer(height) + pt + pb, Integer(kh - 1) * dh + 1, sh) ||
      ow != output_extent(Integer(width) + pl + pr, Integer(kw - 1) * dw + 1, sw)) {
    fail(conv.getStart(), "conv2d output dimensions do not match its window");
  }
  const auto image = inputs.find(conv.image->getText());
  const auto filter = inputs.find(conv.filter->getText());
  const auto matches = [](const core::TensorType& type, core::Element element,
                          const Integer& rows, const Integer& cols) {
    return type.element == element && type.shape[0] == rows && type.shape[1] == cols;
  };
  if (inputs.size() != 2 || image == inputs.end() || filter == inputs.end() ||
      image == filter ||
      !matches(image->second, core::Element::kI8, Integer(batch) * height * width,
               Integer(ic) * groups) ||
      !matches(filter->second, core::Element::kI8, Integer(kh) * kw * ic,
               Integer(oc) * groups) ||
      !matches(output, core::Element::kI32, Integer(batch) * oh * ow,
               Integer(oc) * groups)) {
    fail(conv.getStart(), "conv2d requires flattened i8 NHWC and HWIO inputs and an i32 NHWC output");
  }

  // The verifier binds pixel and channel to the two flattened output axes.
  const auto c = [](Integer value) { return make_constant(std::move(value)); };
  const auto add = [](Value a, Value b) { return compute(Op::kAdd, {a, b}); };
  const auto mul = [](Value a, Value b) { return compute(Op::kMultiply, {a, b}); };
  const auto pixel = make_variable(0);
  const auto channel = make_variable(1);
  const auto ky = make_variable(2);
  const auto kx = make_variable(3);
  const auto ci = make_variable(4);
  const auto output_row = compute(Op::kDivide, {pixel, c(ow)});
  const auto n = compute(Op::kDivide, {output_row, c(oh)});
  const auto y = compute(Op::kRemainder, {output_row, c(oh)});
  const auto x = compute(Op::kRemainder, {pixel, c(ow)});
  const auto iy = add(add(mul(y, c(sh)), mul(ky, c(dh))), c(-Integer(pt)));
  const auto ix = add(add(mul(x, c(sw)), mul(kx, c(dw))), c(-Integer(pl)));
  const auto group = compute(Op::kDivide, {channel, c(oc)});
  const auto input_pixel = add(mul(add(mul(n, c(height)), iy), c(width)), ix);
  const auto input_channel = add(mul(group, c(ic)), ci);
  const auto image_offset = add(mul(input_pixel, c(image->second.shape[1])),
                                input_channel);
  const auto filter_row = add(mul(add(mul(ky, c(kw)), kx), c(ic)), ci);
  const auto filter_offset = add(mul(filter_row, c(filter->second.shape[1])),
                                 channel);
  auto tap = mul(core::load(image->first, image_offset),
                 core::load(filter->first, filter_offset));
  for (auto test : {compute(Op::kLessEqual, {c(0), iy}),
                    compute(Op::kLess, {iy, c(height)}),
                    compute(Op::kLessEqual, {c(0), ix}),
                    compute(Op::kLess, {ix, c(width)})}) {
    tap = compute(Op::kSelectEqual, {test, c(1), tap, c(0)});
  }
  auto channels = core::reduce_sum({4, c(0), c(ic), ic}, std::move(tap));
  auto columns = core::reduce_sum({3, c(0), c(kw), kw}, std::move(channels));
  auto sum = core::reduce_sum({2, c(0), c(kh), kh}, std::move(columns));
  return compute(Op::kWrapI32, {sum});
}

class GoalLowering {
 public:
  GoalLowering(const TensorTypes& inputs, const Shapes& shapes,
               const core::TensorType& output, antlr4::Token* row,
               antlr4::Token* col)
      : inputs_(inputs), shapes_(shapes) {
    bind(row, 0, output.shape[0]);
    bind(col, 0, output.shape[1]);
  }

  Value lower(ScheduleParser::ExprContext* expr) {
    const auto terms = expr->product();
    auto value = lower_product(terms.front());
    for (std::size_t i = 0; i < expr->ops.size(); ++i) {
      const auto op = expr->ops[i]->getText() == "+" ? Op::kAdd : Op::kSubtract;
      value = compute(op, {value, lower_product(terms[i + 1])});
    }
    return value;
  }

 private:
  struct IndexRange {
    std::size_t variable, begin, end;
  };

  std::size_t bind(const antlr4::Token* name, std::size_t begin,
                   std::size_t end) {
    const auto id = next_variable_++;
    if (!indices_.emplace(name->getText(), IndexRange{id, begin, end}).second) {
      fail(name, "duplicate index '" + name->getText() + "'");
    }
    return id;
  }

  Value lower_index(ScheduleParser::IndexContext* index, std::size_t bound) {
    const auto* token = index->getStart();
    if (index->UINT()) {
      const auto value = parse_size(token);
      if (value >= bound) {
        fail(token, "tensor index is out of bounds");
      }
      return make_constant(value);
    }
    const auto found = indices_.find(index->getText());
    if (found == indices_.end()) {
      fail(token, "unknown index '" + index->getText() + "'");
    }
    const auto& range = found->second;
    if (range.begin != range.end && range.end > bound) {
      fail(token, "tensor index can go out of bounds");
    }
    return make_variable(range.variable);
  }

  Value lower_product(ScheduleParser::ProductContext* product) {
    const auto factors = product->atom();
    auto value = lower_atom(factors.front());
    for (std::size_t i = 1; i < factors.size(); ++i) {
      value = compute(Op::kMultiply, {value, lower_atom(factors[i])});
    }
    return value;
  }

  Value lower_atom(ScheduleParser::AtomContext* atom) {
    if (auto* literal = atom->integer()) {
      return make_constant(lower_integer(literal));
    }
    if (auto* read = atom->tensorRead()) {
      const auto name = read->name->getText();
      const auto found = inputs_.find(name);
      if (found == inputs_.end()) {
        fail(read->name, "unknown input tensor '" + name + "'");
      }
      const auto [rows, cols] = found->second.shape;
      auto row = lower_index(read->row, rows);
      auto col = lower_index(read->col, cols);
      const auto offset = compute(
          Op::kAdd, {compute(Op::kMultiply, {row, make_constant(cols)}), col});
      return core::load(name, offset);
    }
    if (atom->iterator) {
      const auto begin = resolve_dimension(atom->begin, shapes_);
      const auto end = resolve_dimension(atom->end, shapes_);
      if (begin > end) {
        fail(atom->end->getStart(), "sum end precedes its start");
      }
      const auto id = bind(atom->iterator, begin, end);
      auto term = lower(atom->expr());
      indices_.erase(atom->iterator->getText());
      return core::reduce_sum(
          {id, make_constant(begin), make_constant(end), end - begin},
          std::move(term));
    }
    auto value = lower(atom->expr());
    // Tensor elements already represent signed values within i32.
    if (atom->cast && !std::holds_alternative<core::Read>(value->node)) {
      return compute(Op::kWrapI32, {value});
    }
    return value;
  }

  const TensorTypes& inputs_;
  const Shapes& shapes_;
  std::size_t next_variable_ = 0;
  std::map<std::string, IndexRange> indices_;
};

const Bank& find_bank(const Program& isa, const antlr4::Token* name_token) {
  const auto name = name_token->getText();
  const auto bank = std::find_if(isa.banks.begin(), isa.banks.end(),
                                 [&](const Bank& b) { return b.name == name; });
  if (bank == isa.banks.end()) {
    fail(name_token, "unknown ISA bank '$" + name + "'");
  }
  return *bank;
}

std::size_t check_slot(const Bank& bank, const Integer& slot,
                       const antlr4::Token* token) {
  if (!bank.type.tile) {
    fail(token, "expected a tile bank");
  }
  if (slot < 0 || slot >= bank.size) {
    fail(token, "tile index is out of bounds");
  }
  return slot.convert_to<std::size_t>();
}

verification::Goal lower_goal(ScheduleParser::GoalContext* goal,
                              ScheduleParser::ScheduleContext* schedule,
                              const Program& isa, const Shapes& shapes) {
  const auto output_name = goal->output->name->getText();
  if (goal->result->getText() != output_name) {
    fail(goal->result, "equation must define output '" + output_name + "'");
  }
  TensorTypes inputs;
  for (auto* input : goal->inputs) {
    const auto name = input->name->getText();
    if (name == output_name ||
        !inputs.emplace(name, tensor_type(*input, shapes)).second) {
      fail(input->name, "duplicate tensor '" + name + "'");
    }
  }
  const auto output_type = tensor_type(*goal->output, shapes);
  std::map<std::string, verification::TensorBinding> bindings;
  std::optional<verification::TensorBinding> output;
  std::map<std::string, std::size_t> next_offset;
  for (auto* place : schedule->placement()) {
    const auto& bank = find_bank(isa, place->bank);
    const auto names =
        place->slot ? std::vector<antlr4::Token*>{place->name} : place->names;
    for (const auto* name_token : names) {
      const auto name = name_token->getText();
      const bool is_output = place->kind->getText() == "output";
      const auto input = inputs.find(name);
      if (is_output && (name != output_name || output)) {
        fail(name_token,
             "expected one placement for output '" + output_name + "'");
      }
      if (!is_output && input == inputs.end()) {
        fail(name_token, "unknown input tensor '" + name + "'");
      }
      const auto& type = is_output ? output_type : input->second;
      const auto [rows, cols] = type.shape;
      const auto element = type.element == core::Element::kI8
                               ? IntegerKind::kI8
                               : IntegerKind::kI32;
      if (bank.type.element != element) {
        fail(name_token,
             "tensor element type does not match '$" + bank.name + "'");
      }
      std::size_t offset;
      if (place->slot) {
        if (!bank.type.tile || *bank.type.tile != TileShape{rows, cols}) {
          fail(place->bank,
               "tensor type does not match tiles in '$" + bank.name + "'");
        }
        offset = check_slot(bank, parse_integer(place->slot), place->slot) *
                 bank.elements_per_slot();
      } else {
        if (bank.is_register) {
          fail(place->bank, "expected a storage bank for 'in'");
        }
        auto& next = next_offset[bank.name];
        const auto capacity = bank.size * bank.elements_per_slot();
        if (rows != 0 && cols > (capacity - next) / rows) {
          fail(name_token,
               "tensor '" + name + "' does not fit in '$" + bank.name + "'");
        }
        offset = next;
        next += rows * cols;
      }
      verification::TensorBinding binding{bank.name, offset, type};
      if (is_output) {
        output = std::move(binding);
      } else if (!bindings.emplace(name, std::move(binding)).second) {
        fail(name_token, "duplicate placement for input '" + name + "'");
      }
    }
  }
  for (const auto& [name, type] : inputs) {
    if (!bindings.count(name)) {
      fail(schedule->name, "missing placement for input '" + name + "'");
    }
  }
  if (!output) {
    fail(schedule->name, "missing placement for output '" + output_name + "'");
  }
  if (goal->logits) {
    if (goal->operation->getText() != "softmax") {
      fail(goal->operation, "expected softmax in accuracy contract");
    }
    const auto name = goal->logits->getText();
    if (inputs.size() != 1 || !inputs.count(name) ||
        inputs.at(name).shape != output_type.shape ||
        output_type.element != core::Element::kI8 || !output_type.shape[1]) {
      fail(goal->logits,
           "softmax requires one input and a same-shape i8 output with "
           "nonempty rows");
    }
    const auto units = goal->units ? resolve_dimension(goal->units, shapes) : 1;
    const auto scale = parse_size(goal->scale);
    const auto tolerance = parse_size(goal->tolerance);
    if (!units || !scale || scale > 127 || tolerance > scale) {
      fail(goal->scale,
           "softmax requires positive units, scale in 1..127 and tolerance in "
           "0..scale");
    }
    verification::SoftmaxContract contract{units, static_cast<int>(scale),
                                           static_cast<int>(tolerance)};
    return {std::move(bindings), std::move(*output), nullptr, contract};
  }
  auto body = goal->convolution()
                  ? lower_convolution(*goal->convolution(), inputs, output_type, shapes)
                  : GoalLowering(inputs, shapes, output_type, goal->row, goal->col)
                        .lower(goal->expr());
  return {std::move(bindings), std::move(*output), std::move(body)};
}

void check_shapes(ScheduleParser::GoalContext* goal, const Shapes& shapes) {
  std::set<std::string> parameters;
  for (const auto* parameter : goal->parameters) {
    const auto name = parameter->getText();
    if (!parameters.insert(name).second) {
      fail(parameter, "duplicate shape parameter '" + name + "'");
    }
    if (!shapes.count(name)) {
      fail(parameter, "missing shape parameter '" + name + "' (use --shape)");
    }
  }
  for (const auto& [name, size] : shapes) {
    if (!parameters.count(name)) {
      fail(goal->name, "unexpected shape parameter '" + name + "'");
    }
  }
}

struct Tile {
  const Bank* bank;
  std::size_t slot;
};
using Local = std::variant<Integer, Tile>;
using Locals = std::map<std::string, Local>;

class ScalarEvaluation {
 public:
  ScalarEvaluation(const Shapes& shapes, const Locals& locals,
                   const verification::Goal* goal = nullptr,
                   std::string_view output_name = {})
      : shapes_(shapes),
        locals_(locals),
        goal_(goal),
        output_name_(output_name) {}

  Integer evaluate(ScheduleParser::ScalarExprContext* expr) const {
    const auto terms = expr->scalarProduct();
    auto value = evaluate_product(terms.front());
    for (std::size_t i = 0; i < expr->ops.size(); ++i) {
      const auto term = evaluate_product(terms[i + 1]);
      if (expr->ops[i]->getText() == "+") {
        value += term;
      } else {
        value -= term;
      }
    }
    return value;
  }

 private:
  Integer evaluate_product(
      ScheduleParser::ScalarProductContext* product) const {
    Integer value = 1;
    for (auto* factor : product->scalarAtom()) {
      value *= evaluate_atom(factor);
    }
    return value;
  }

  Integer evaluate_atom(ScheduleParser::ScalarAtomContext* atom) const {
    if (auto* literal = atom->integer()) {
      return lower_integer(literal);
    }
    if (atom->name) {
      const auto name = atom->name->getText();
      if (const auto found = locals_.find(name); found != locals_.end()) {
        if (const auto* integer = std::get_if<Integer>(&found->second)) {
          return *integer;
        }
        return std::get<Tile>(found->second).slot;
      }
      if (const auto found = shapes_.find(name); found != shapes_.end()) {
        return found->second;
      }
      fail(atom->name,
           (goal_ ? "unknown schedule name '" : "unknown shape parameter '") +
               name + "'");
    }
    if (atom->tensorName) {
      if (!goal_) {
        fail(atom->tensorName, "base() is only available in a schedule");
      }
      const auto name = atom->tensorName->getText();
      if (name == output_name_) {
        return goal_->output.offset;
      }
      const auto found = goal_->inputs.find(name);
      if (found == goal_->inputs.end()) {
        fail(atom->tensorName, "unknown tensor '" + name + "'");
      }
      return found->second.offset;
    }
    if (atom->left) {
      const auto left = evaluate(atom->left);
      const auto right = evaluate(atom->right);
      return std::min(left, right);
    }
    return evaluate(atom->scalarExpr(0));
  }

  const Shapes& shapes_;
  const Locals& locals_;
  const verification::Goal* goal_;
  std::string_view output_name_;
};

std::size_t resolve_tensor_dimension(ScheduleParser::ScalarExprContext* expr,
                                     const Shapes& shapes) {
  const auto value = ScalarEvaluation(shapes, {}).evaluate(expr);
  if (value < 0 || value > std::numeric_limits<std::size_t>::max()) {
    fail(expr->getStart(), "tensor dimension is out of range");
  }
  return value.convert_to<std::size_t>();
}

void check_comparison(const antlr4::Token* site, const std::string& lhs_text,
                      const Integer& lhs,
                      ScheduleParser::ComparisonContext* comparison,
                      ScheduleParser::ScalarExprContext* rhs_expr,
                      const Integer& rhs, const std::string& context) {
  const auto op = comparison->getText();
  const bool holds = (op == "<" && lhs < rhs) || (op == "<=" && lhs <= rhs) ||
                     (op == "==" && lhs == rhs) || (op == "!=" && lhs != rhs) ||
                     (op == ">=" && lhs >= rhs) || (op == ">" && lhs > rhs);
  if (!holds) {
    throw IneligibleSchedule(
        std::to_string(site->getLine()) + ":" +
        std::to_string(site->getCharPositionInLine() + 1) + ": " + context +
        " failed: " + lhs_text + " " + op + " " + rhs_expr->getText() +
        " (actual " + lhs.str() + ", bound " + rhs.str() + ")");
  }
}

class Expansion {
 public:
  Expansion(const ValidatedProgram& isa, const Shapes& shapes,
            PreparedSchedule& prepared, ScheduleParser::GoalContext* goal,
            std::vector<codegen::Command>* commands)
      : isa_(isa),
        shapes_(shapes),
        prepared_(prepared),
        goal_(goal),
        output_name_(goal->output->name->getText()),
        commands_(commands) {}

  void expand(ScheduleParser::ScheduleContext* schedule) {
    Locals locals;
    for (auto* item : schedule->item()) {
      if (auto* declaration = item->mayOverwrite()) {
        for (auto* region : declaration->regions) {
          if (region->bank) {
            const auto& bank = find_bank(isa_.program(), region->bank);
            prepared_.clobbers.push_back(
                {bank.name, 0, bank.size * bank.elements_per_slot()});
            continue;
          }
          const auto found = locals.find(region->name->getText());
          const auto* tile = found == locals.end()
                                 ? nullptr
                                 : std::get_if<Tile>(&found->second);
          if (!tile) {
            fail(region->name, "may_overwrite requires a tile alias");
          }
          const auto size = tile->bank->elements_per_slot();
          prepared_.clobbers.push_back(
              {tile->bank->name, tile->slot * size, size});
        }
      } else {
        expand_statement(item->statement(), locals);
      }
    }
  }

 private:
  std::pair<Integer, codegen::BufferAddress> resolve_address(
      ScheduleParser::ArgumentContext* arg,
      const ScalarEvaluation& scalars) const {
    using codegen::Buffer;
    if (isa_.program().name != "gemmini" ||
        (goal_->inputs.size() != 2 && goal_->inputs.size() != 3)) {
      fail(arg->bufferName, "address() requires a Gemmini matmul ABI");
    }
    const auto name = arg->bufferName->getText();
    const auto& bindings = prepared_.goal;
    const verification::TensorBinding* binding;
    Buffer buffer;
    if (name == output_name_) {
      binding = &bindings.output;
      buffer = Buffer::kC;
    } else {
      const auto found = bindings.inputs.find(name);
      if (found == bindings.inputs.end()) {
        fail(arg->bufferName, "unknown tensor '" + name + "'");
      }
      binding = &found->second;
      if (name == goal_->inputs[0]->name->getText()) {
        buffer = Buffer::kA;
      } else {
        buffer =
            name == goal_->inputs[1]->name->getText() ? Buffer::kB : Buffer::kD;
      }
    }
    const bool wide = buffer == Buffer::kC || buffer == Buffer::kD;
    const auto base = codegen::gemmini_host_base(binding->storage);
    if (!base || binding->storage != (wide ? "dram_i32" : "dram_i8")) {
      fail(arg->bufferName, "tensor is outside its Gemmini ABI host bank");
    }
    const auto bytes = wide ? 4 : 1;
    const auto [rows, cols] = binding->type.shape;
    const Integer offset = arg->offset ? scalars.evaluate(arg->offset) : 0;
    if (offset < 0 || offset >= Integer(rows) * cols * bytes ||
        offset % bytes != 0) {
      fail(arg->getStart(), "buffer byte offset is out of range or misaligned");
    }
    return {Integer(*base) + Integer(binding->offset) * bytes + offset,
            {buffer, offset.convert_to<std::uint64_t>()}};
  }

  void bind(const antlr4::Token* token, Local value, Locals& locals) const {
    const auto name = token->getText();
    if (shapes_.count(name) || !locals.emplace(name, std::move(value)).second) {
      fail(token, "duplicate schedule name '" + name + "'");
    }
  }

  void expand_statement(ScheduleParser::StatementContext* statement,
                        Locals& locals) {
    const ScalarEvaluation scalars(shapes_, locals, &prepared_.goal,
                                   output_name_);
    if (auto* local = statement->local()) {
      if (auto* tile = local->tileRef()) {
        const auto& bank = find_bank(isa_.program(), tile->bank);
        const auto slot = check_slot(bank, scalars.evaluate(tile->slot),
                                     tile->slot->getStart());
        bind(local->name, Tile{&bank, slot}, locals);
      } else {
        bind(local->name, scalars.evaluate(local->scalarExpr()), locals);
      }
      return;
    }
    if (auto* loop = statement->loop()) {
      const auto begin = scalars.evaluate(loop->begin);
      const auto end = scalars.evaluate(loop->end);
      const Integer stride = loop->stride ? scalars.evaluate(loop->stride) : 1;
      if (stride <= 0) {
        fail(loop->stride->getStart(), "loop step must be positive");
      }
      std::vector<std::size_t> boundaries;
      for (Integer i = begin; i < end; i += stride) {
        if (prepared_.trace) boundaries.push_back(prepared_.steps.size());
        if (remaining_iterations_ == 0) {
          fail(loop->iterator,
               "inconclusive: schedule expansion limit reached");
        }
        --remaining_iterations_;
        auto iteration = locals;
        bind(loop->iterator, i, iteration);
        for (auto* nested : loop->statement()) {
          expand_statement(nested, iteration);
        }
      }
      if (prepared_.trace) {
        boundaries.push_back(prepared_.steps.size());
        prepared_.trace->loop_runs[loop].push_back(std::move(boundaries));
      }
      return;
    }
    auto* call = statement->invocation();
    const auto name = call->name->getText();
    std::vector<Integer> operands;
    std::vector<codegen::Argument> arguments;
    for (auto* arg : call->args) {
      if (arg->bufferName) {
        auto [modeled, address] = resolve_address(arg, scalars);
        operands.push_back(std::move(modeled));
        if (commands_) arguments.emplace_back(address);
      } else {
        operands.push_back(scalars.evaluate(arg->scalarExpr()));
        if (commands_) arguments.emplace_back(operands.back());
      }
    }
    try {
      prepared_.steps.push_back(
          {lower_instruction(isa_, name), std::move(operands)});
    } catch (const std::invalid_argument& error) {
      fail(call->name, error.what());
    }
    if (commands_) commands_->push_back({name, std::move(arguments)});
    prepared_.sites.push_back(call->name);
    if (prepared_.trace) prepared_.trace->calls.push_back(call);
  }

  const ValidatedProgram& isa_;
  const Shapes& shapes_;
  PreparedSchedule& prepared_;
  ScheduleParser::GoalContext* goal_;
  std::string output_name_;
  std::vector<codegen::Command>* commands_;
  std::size_t remaining_iterations_ = 100000;
};

void check_requirements(
    const std::vector<ScheduleParser::RequirementContext*>& requirements,
    const ScalarEvaluation& inputs) {
  for (auto* requirement : requirements) {
    for (auto* condition : requirement->condition()) {
      check_comparison(condition->getStart(), condition->left->getText(),
                       inputs.evaluate(condition->left),
                       condition->comparison(), condition->right,
                       inputs.evaluate(condition->right), "requires");
    }
  }
}

}  // namespace

void GoalPolicy::check(const Integer& cycles,
                       const std::string& hardware) const {
  for (const auto& [constraint, bound] : bounds) {
    check_comparison(constraint->getStart(), "cycles", cycles,
                     constraint->comparison(), constraint->bound, bound,
                     "constraint on " + hardware);
  }
}

void check_goal_requirements(ScheduleParser::GoalContext* goal,
                             const Shapes& shapes) {
  check_shapes(goal, shapes);
  const Locals no_locals;
  check_requirements(goal->requirement(), ScalarEvaluation(shapes, no_locals));
}

GoalPolicy prepare_goal_policy(ScheduleParser::GoalContext* goal,
                               const Shapes& shapes, bool has_hardware) {
  const Locals no_locals;
  const ScalarEvaluation inputs(shapes, no_locals);
  const auto objectives = goal->objective();
  if (objectives.size() > 1) {
    fail(objectives[1]->getStart(), "a goal may declare only one objective");
  }
  const auto check_metric = [](const antlr4::Token* metric) {
    if (metric->getText() != "cycles") {
      fail(metric, "unknown schedule metric '" + metric->getText() + "'");
    }
  };
  GoalPolicy policy;
  if (!objectives.empty()) {
    check_metric(objectives.front()->metric);
    policy.objective = objectives.front()->metric->getText();
  }
  for (auto* constraint : goal->constraint()) {
    check_metric(constraint->metric);
    if (!has_hardware)
      fail(constraint->metric,
           "evaluating cycles requires a goal hardware target or --hardware");
    policy.bounds.emplace_back(constraint, inputs.evaluate(constraint->bound));
  }
  return policy;
}

void check_schedule_requirements(ScheduleParser::ScheduleContext* schedule,
                                 const Shapes& shapes) {
  const Locals no_locals;
  check_requirements(schedule->requirement(),
                     ScalarEvaluation(shapes, no_locals));
}

void check_isa_name(const Program& program, const std::string& expected) {
  if (program.name && *program.name != expected)
    throw std::invalid_argument("ISA file declares '" + *program.name +
                                "', expected '" + expected + "'");
}

PreparedSchedule prepare_schedule(ScheduleParser::GoalContext* goal,
                                  ScheduleParser::ScheduleContext* schedule,
                                  const ValidatedProgram& isa,
                                  const Shapes& shapes, bool trace,
                                  std::vector<codegen::Command>* commands) {
  PreparedSchedule prepared;
  prepared.goal = lower_goal(goal, schedule, isa.program(), shapes);
  if (trace) prepared.trace.emplace();
  Expansion(isa, shapes, prepared, goal, commands).expand(schedule);
  return prepared;
}

verification::VerificationResult prove_schedule(
    const ValidatedProgram& isa, const PreparedSchedule& prepared) {
  return verification::verify_sequence(lower_state_layout(isa), prepared.goal,
                                       prepared.steps, prepared.clobbers);
}

void require_verified(const verification::VerificationResult& result,
                      const PreparedSchedule& prepared,
                      const antlr4::Token* schedule) {
  if (result.status != verification::VerificationStatus::kVerified) {
    const auto* site = result.step ? prepared.sites[*result.step] : schedule;
    const std::string status =
        result.status == verification::VerificationStatus::kRejected
            ? "rejected"
            : "inconclusive";
    fail(site, status + " '" + site->getText() + "': " + result.message);
  }
}

}  // namespace tisa::schedule
