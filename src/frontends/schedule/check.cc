#include "src/frontends/schedule/check.h"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>

#include "src/frontends/tisa/lower.h"
#include "src/parser/parser.h"
#include "src/verification/verify.h"

// Include after the headers that use Boost. ANTLR undefines EOF.
#include "antlr4-runtime.h"
#include "src/frontends/schedule/ScheduleLexer.h"
#include "src/frontends/schedule/ScheduleParser.h"

namespace tisa::schedule {
namespace {

using core::compute;
using core::make_constant;
using core::make_variable;
using core::Op;
using core::Value;

[[noreturn]] void fail(std::size_t line, std::size_t column,
                       const std::string& message) {
  throw std::invalid_argument(std::to_string(line) + ":" +
                              std::to_string(column + 1) + ": " + message);
}

[[noreturn]] void fail(const antlr4::Token* token, const std::string& message) {
  fail(token->getLine(), token->getCharPositionInLine(), message);
}

class SyntaxErrors : public antlr4::BaseErrorListener {
 public:
  void syntaxError(antlr4::Recognizer*, antlr4::Token*, std::size_t line,
                   std::size_t column, const std::string& message,
                   std::exception_ptr) override {
    fail(line, column, message);
  }
};

Integer parse_integer(const antlr4::Token* token) {
  Integer value = 0;
  for (char digit : token->getText()) {
    value = value * 10 + (digit - '0');
  }
  return value;
}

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

using Shapes = std::map<std::string, std::size_t>;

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

core::TensorType tensor_type(ScheduleParser::TensorContext& tensor,
                             const Shapes& shapes) {
  return {tensor.element->getText() == "i8" ? core::Element::kI8
                                            : core::Element::kI32,
          {resolve_dimension(tensor.rows, shapes),
           resolve_dimension(tensor.cols, shapes)}};
}

using TensorTypes = std::map<std::string, core::TensorType>;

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
        if (bank.type.tile || bank.is_register) {
          fail(place->bank, "expected a flat array bank for 'in'");
        }
        auto& next = next_offset[bank.name];
        if (rows != 0 && cols > (bank.size - next) / rows) {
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
  auto body = GoalLowering(inputs, shapes, output_type, goal->row, goal->col)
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

class Expansion {
 public:
  Expansion(const ValidatedProgram& isa, const Shapes& shapes,
            const verification::Goal& goal, const std::string& output_name)
      : isa_(isa), shapes_(shapes), goal_(goal), output_name_(output_name) {}

  void expand(ScheduleParser::ScheduleContext* schedule) {
    Locals locals;
    for (auto* item : schedule->item()) {
      if (auto* declaration = item->clobber()) {
        for (const auto* name : declaration->names) {
          const auto found = locals.find(name->getText());
          const auto* tile = found == locals.end()
                                 ? nullptr
                                 : std::get_if<Tile>(&found->second);
          if (!tile) {
            fail(name, "clobber requires a tile alias");
          }
          const auto size = tile->bank->elements_per_slot();
          clobbers.push_back({tile->bank->name, tile->slot * size, size});
        }
      } else {
        expand_statement(item->statement(), locals);
      }
    }
  }

  std::vector<verification::VerificationStep> steps;
  std::vector<const antlr4::Token*> sites;
  std::vector<verification::Clobber> clobbers;

 private:
  struct Tile {
    const Bank* bank;
    std::size_t slot;
  };
  using Local = std::variant<Integer, Tile>;
  using Locals = std::map<std::string, Local>;

  void bind(const antlr4::Token* token, Local value, Locals& locals) const {
    const auto name = token->getText();
    if (shapes_.count(name) || !locals.emplace(name, std::move(value)).second) {
      fail(token, "duplicate schedule name '" + name + "'");
    }
  }

  Integer evaluate(ScheduleParser::ScalarExprContext* expr,
                   const Locals& locals) const {
    const auto terms = expr->scalarProduct();
    auto value = evaluate_product(terms.front(), locals);
    for (std::size_t i = 0; i < expr->ops.size(); ++i) {
      const auto term = evaluate_product(terms[i + 1], locals);
      if (expr->ops[i]->getText() == "+") {
        value += term;
      } else {
        value -= term;
      }
    }
    return value;
  }

  Integer evaluate_product(ScheduleParser::ScalarProductContext* product,
                           const Locals& locals) const {
    Integer value = 1;
    for (auto* factor : product->scalarAtom()) {
      value *= evaluate_atom(factor, locals);
    }
    return value;
  }

  Integer evaluate_atom(ScheduleParser::ScalarAtomContext* atom,
                        const Locals& locals) const {
    if (auto* literal = atom->integer()) {
      return lower_integer(literal);
    }
    if (atom->name) {
      const auto name = atom->name->getText();
      if (const auto found = locals.find(name); found != locals.end()) {
        if (const auto* integer = std::get_if<Integer>(&found->second)) {
          return *integer;
        }
        return std::get<Tile>(found->second).slot;
      }
      if (const auto found = shapes_.find(name); found != shapes_.end()) {
        return found->second;
      }
      fail(atom->name, "unknown schedule name '" + name + "'");
    }
    if (atom->tensorName) {
      const auto name = atom->tensorName->getText();
      if (name == output_name_) {
        return goal_.output.offset;
      }
      const auto found = goal_.inputs.find(name);
      if (found == goal_.inputs.end()) {
        fail(atom->tensorName, "unknown tensor '" + name + "'");
      }
      return found->second.offset;
    }
    if (atom->left) {
      const auto left = evaluate(atom->left, locals);
      const auto right = evaluate(atom->right, locals);
      return std::min(left, right);
    }
    return evaluate(atom->scalarExpr(0), locals);
  }

  void expand_statement(ScheduleParser::StatementContext* statement,
                        Locals& locals) {
    if (auto* local = statement->local()) {
      if (auto* tile = local->tileRef()) {
        const auto& bank = find_bank(isa_.program(), tile->bank);
        const auto slot = check_slot(bank, evaluate(tile->slot, locals),
                                     tile->slot->getStart());
        bind(local->name, Tile{&bank, slot}, locals);
      } else {
        bind(local->name, evaluate(local->scalarExpr(), locals), locals);
      }
      return;
    }
    if (auto* loop = statement->loop()) {
      const auto begin = evaluate(loop->begin, locals);
      const auto end = evaluate(loop->end, locals);
      const Integer stride = loop->stride ? evaluate(loop->stride, locals) : 1;
      if (stride <= 0) {
        fail(loop->stride->getStart(), "loop step must be positive");
      }
      for (Integer i = begin; i < end; i += stride) {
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
      return;
    }
    auto* call = statement->invocation();
    std::vector<Integer> operands;
    for (auto* arg : call->args) {
      operands.push_back(evaluate(arg, locals));
    }
    try {
      steps.push_back({lower_instruction(isa_, call->name->getText()),
                       std::move(operands)});
    } catch (const std::invalid_argument& error) {
      fail(call->name, error.what());
    }
    sites.push_back(call->name);
  }

  const ValidatedProgram& isa_;
  const Shapes& shapes_;
  const verification::Goal& goal_;
  std::string output_name_;
  std::size_t remaining_iterations_ = 100000;
};

}  // namespace

std::string check_file(const std::filesystem::path& path,
                       const Shapes& shapes) {
  std::ifstream file(path);
  if (!file) {
    throw std::invalid_argument("cannot open schedule file");
  }
  const std::string source((std::istreambuf_iterator<char>(file)),
                           std::istreambuf_iterator<char>());
  SyntaxErrors errors;
  antlr4::ANTLRInputStream input(source);
  ScheduleLexer lexer(&input);
  antlr4::CommonTokenStream tokens(&lexer);
  ScheduleParser parser(&tokens);
  lexer.removeErrorListeners();
  lexer.addErrorListener(&errors);
  parser.removeErrorListeners();
  parser.addErrorListener(&errors);

  auto* parsed = parser.file();
  auto* import = parsed->isaImport();
  auto* schedule = parsed->schedule();
  if (schedule->specification->getText() != parsed->goal()->name->getText()) {
    fail(schedule->specification,
         "unknown goal '" + schedule->specification->getText() + "'");
  }
  if (schedule->target->getText() != import->name->getText()) {
    fail(schedule->target, "unknown ISA '" + schedule->target->getText() + "'");
  }
  const auto quoted_path = import->PATH()->getText();
  const auto isa = validate(load_program(
      path.parent_path() / quoted_path.substr(1, quoted_path.size() - 2)));
  check_shapes(parsed->goal(), shapes);
  const auto goal = lower_goal(parsed->goal(), schedule, isa.program(), shapes);
  Expansion expansion(isa, shapes, goal,
                      parsed->goal()->output->name->getText());
  expansion.expand(schedule);
  const auto result = verification::verify_sequence(
      lower_state_layout(isa), goal, expansion.steps, expansion.clobbers);
  if (result.status != verification::VerificationStatus::kVerified) {
    const auto* site =
        result.step ? expansion.sites[*result.step] : schedule->name;
    const std::string status =
        result.status == verification::VerificationStatus::kRejected
            ? "rejected"
            : "inconclusive";
    fail(site, status + " '" + site->getText() + "': " + result.message);
  }
  return schedule->name->getText();
}

}  // namespace tisa::schedule
