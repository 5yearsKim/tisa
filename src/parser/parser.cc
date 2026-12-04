#include "src/parser/parser.h"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <limits>
#include <set>
#include <stdexcept>
#include <utility>

#include "antlr4-runtime.h"
#include "src/parser/TisaLexer.h"
#include "src/parser/TisaParser.h"

namespace tisa {
namespace {

class SyntaxErrors : public antlr4::BaseErrorListener {
 public:
  void syntaxError(antlr4::Recognizer*, antlr4::Token*, std::size_t line,
                   std::size_t column, const std::string& message,
                   std::exception_ptr) override {
    throw std::invalid_argument("line " + std::to_string(line) + ":" +
                                std::to_string(column + 1) + ": " + message);
  }
};

class ParseSession {
 public:
  explicit ParseSession(std::string_view source)
      : input_(std::string(source)),
        lexer_(&input_),
        tokens_(&lexer_),
        parser_(&tokens_) {
    lexer_.removeErrorListeners();
    lexer_.addErrorListener(&errors_);
    parser_.removeErrorListeners();
    parser_.addErrorListener(&errors_);
  }

  TisaParser& parser() { return parser_; }

 private:
  SyntaxErrors errors_;
  antlr4::ANTLRInputStream input_;
  TisaLexer lexer_;
  antlr4::CommonTokenStream tokens_;
  TisaParser parser_;
};

template <typename ParseSource>
auto parse_file(const std::filesystem::path& path, ParseSource parse_source,
                ProgramSources* sources = nullptr) {
  std::ifstream file(path);
  if (!file) {
    throw std::invalid_argument("cannot open '" + path.string() + "'");
  }
  try {
    const std::string source((std::istreambuf_iterator<char>(file)),
                             std::istreambuf_iterator<char>());
    if (sources)
      sources->emplace_back(std::filesystem::canonical(path).string(), source);
    return parse_source(source);
  } catch (const std::ios_base::failure&) {
    throw std::invalid_argument("cannot read '" + path.string() + "'");
  } catch (const std::invalid_argument& error) {
    throw std::invalid_argument(path.string() + ": " + error.what());
  }
}

Integer parse_literal(std::string_view digits) {
  unsigned base = 10;
  if (digits.size() >= 2 && (digits[1] == 'x' || digits[1] == 'X')) {
    digits.remove_prefix(2);
    base = 16;
  }
  Integer value = 0;
  for (char digit : digits) {
    value *= base;
    if (digit >= 'a' && digit <= 'f') {
      value += digit - 'a' + 10;
    } else if (digit >= 'A' && digit <= 'F') {
      value += digit - 'A' + 10;
    } else {
      value += digit - '0';
    }
  }
  return value;
}

std::size_t parse_size(std::string_view text) {
  const Integer value = parse_literal(text);
  if (value > std::numeric_limits<std::size_t>::max()) {
    throw std::invalid_argument("integer is too large");
  }
  return value.convert_to<std::size_t>();
}

std::size_t parse_dimension(antlr4::tree::TerminalNode* token) {
  return parse_size(token->getText());
}

Bank translate(TisaParser::BankContext* bank) {
  ValueType type{
      bank->element()->getText() == "i8" ? IntegerKind::kI8 : IntegerKind::kI32,
      std::nullopt};
  const auto dimensions = bank->UINT();
  if (dimensions.empty()) {
    return {bank->ID()->getText(), type, 1, true};
  }
  if (dimensions.size() == 3) {
    type.tile = TileShape{parse_dimension(dimensions[0]),
                          parse_dimension(dimensions[1])};
  }
  return {bank->ID()->getText(), type, parse_dimension(dimensions.back())};
}

std::vector<Bank> translate(TisaParser::StateBlockContext* state) {
  std::vector<Bank> banks;
  for (auto* bank : state->bank()) {
    banks.push_back(translate(bank));
  }
  return banks;
}

IndexExpr translate(TisaParser::IndexExprContext* context);

IndexExpr translate(TisaParser::IndexAtomContext* atom) {
  if (atom->name) {
    return {atom->name->getText()};
  }
  if (atom->registerName) {
    RegisterRef reg{atom->registerName->getText(), nullptr};
    if (atom->registerIndex) {
      reg.index =
          std::make_shared<const IndexExpr>(translate(atom->registerIndex));
    }
    return {std::move(reg)};
  }
  if (atom->UINT()) {
    return {parse_literal(atom->UINT()->getText())};
  }
  const auto args = atom->indexExpr();
  if (args.size() == 1) {
    return translate(args.front());
  }
  const auto kind = args.size() == 2 ? IndexArithmetic::Kind::kDivide
                                     : IndexArithmetic::Kind::kSelectEqual;
  IndexArithmetic operation{kind, {}};
  for (auto* arg : args) {
    operation.args.push_back(translate(arg));
  }
  return {std::move(operation)};
}

IndexExpr translate(TisaParser::IndexFactorContext* factor) {
  auto lhs = translate(factor->base);
  if (factor->factor) {
    return {IndexArithmetic{IndexArithmetic::Kind::kMultiply,
                            {std::move(lhs), translate(factor->factor)}}};
  }
  if (!factor->op) {
    return lhs;
  }
  const auto kind = factor->op->getText() == "/"
                        ? IndexArithmetic::Kind::kDivide
                        : IndexArithmetic::Kind::kRemainder;
  IndexArithmetic operation{kind, {}};
  operation.args.push_back(std::move(lhs));
  operation.args.push_back({parse_literal(factor->divisor->getText())});
  return {std::move(operation)};
}

IndexExpr translate(TisaParser::IndexExprContext* context) {
  const auto factors = context->indexFactor();
  auto lhs = translate(factors.front());
  for (std::size_t i = 0; i < context->ops.size(); ++i) {
    const auto kind = context->ops[i]->getText() == "+"
                          ? IndexArithmetic::Kind::kAdd
                          : IndexArithmetic::Kind::kSubtract;
    IndexArithmetic operation{kind, {}};
    operation.args.push_back(std::move(lhs));
    operation.args.push_back(translate(factors[i + 1]));
    lhs = IndexExpr{std::move(operation)};
  }
  return lhs;
}

Location translate(antlr4::tree::TerminalNode* bank,
                   TisaParser::SelectionContext* selection) {
  Location location{bank->getText(), {}, std::nullopt};
  if (!selection) {
    return location;
  }
  const auto indices = selection->indexExpr();
  if (selection->grid) {
    location.grid = Grid{translate(indices[0]), translate(indices[1]),
                         translate(indices[2]), translate(indices[3])};
    return location;
  }
  location.start = translate(indices[0]);
  if (indices.size() >= 2) {
    location.end = translate(indices[1]);
  }
  if (indices.size() == 4) {
    location.columns = IndexRange{translate(indices[2]), translate(indices[3])};
  }
  return location;
}

std::vector<Location> translate(TisaParser::LocationsContext* context) {
  std::vector<Location> locations;
  if (context) {
    for (auto* location : context->location()) {
      locations.push_back(translate(location->ID(), location->selection()));
    }
  }
  return locations;
}

Expression translate(TisaParser::ExpressionContext* context);
Comparison translate(TisaParser::ComparisonContext* comparison);

std::vector<Binding> translate_bindings(
    const std::vector<TisaParser::BindingContext*>& contexts) {
  std::vector<Binding> bindings;
  for (auto* binding : contexts) {
    bindings.push_back(
        {binding->ID()->getText(), translate(binding->indexExpr())});
  }
  return bindings;
}

LoopRange translate(TisaParser::LoopRangeContext* context) {
  return {context->ID()->getText(),
          {translate(context->indexExpr(0)), translate(context->indexExpr(1))},
          parse_dimension(context->UINT())};
}

Expression translate(TisaParser::PrimaryContext* primary) {
  if (auto* location = primary->location()) {
    return {translate(location->ID(), location->selection()), std::nullopt};
  }
  if (primary->loopRange()) {
    const auto kind = primary->reduction->getText() == "sum"
                          ? Reduction::Kind::kSum
                          : Reduction::Kind::kMax;
    return {Reduction{kind,
                      translate(primary->loopRange()),
                      translate_bindings(primary->binding()),
                      {translate(primary->expression(0))}},
            std::nullopt};
  }
  if (auto* guarded = primary->guardedExpression()) {
    GuardedExpression result;
    for (auto* condition : guarded->comparison()) {
      result.conditions.push_back(translate(condition));
    }
    for (auto* branch : guarded->expression()) {
      result.branches.push_back(translate(branch));
    }
    return {std::move(result), std::nullopt};
  }
  if (primary->name) {
    Call call{primary->name->getText(), {}};
    for (auto* arg : primary->indexExpr()) {
      call.args.push_back(translate(arg));
    }
    return {std::move(call), std::nullopt};
  }
  if (!primary->indexExpr().empty()) {
    return {translate(primary->indexExpr(0)), std::nullopt};
  }

  if (auto* literal = primary->tileLiteral()) {
    TileLiteral tile;
    for (auto* row : literal->row()) {
      auto& values = tile.rows.emplace_back();
      for (auto* number : row->integer()) {
        Integer value = parse_literal(number->UINT()->getText());
        if (number->getStart()->getText() == "-") {
          value = -value;
        }
        values.push_back(std::move(value));
      }
    }
    return {std::move(tile), std::nullopt};
  }

  const auto name = primary->op->getText();
  auto kind = Operation::Kind::kWrapI32;
  if (name == "matmul_int") {
    kind = Operation::Kind::kMatmul;
  } else if (name == "scale_int") {
    kind = Operation::Kind::kScale;
  } else if (name == "clamp_int") {
    kind = Operation::Kind::kClamp;
  } else if (name == "pad_tile") {
    kind = Operation::Kind::kPad;
  } else if (name == "crop_tile") {
    kind = Operation::Kind::kCrop;
  } else if (name == "transpose_if") {
    kind = Operation::Kind::kTransposeIf;
  }
  Operation operation{kind, {}};
  for (auto* arg : primary->expression()) {
    operation.args.push_back(translate(arg));
  }
  return {std::move(operation), std::nullopt};
}

Expression translate(TisaParser::ExpressionContext* context) {
  const auto primaries = context->primary();
  if (primaries.size() == 1) {
    return translate(primaries.front());
  }

  Operation addition{Operation::Kind::kAdd, {}};
  for (auto* primary : primaries) {
    addition.args.push_back(translate(primary));
  }
  return {std::move(addition), std::nullopt};
}

Comparison translate(TisaParser::ComparisonContext* comparison) {
  const auto text = comparison->op->getText();
  const auto op = text == "<"    ? Comparison::Op::kLess
                  : text == "<=" ? Comparison::Op::kLessEqual
                                 : Comparison::Op::kEqual;
  return {translate(comparison->indexExpr(0)),
          translate(comparison->indexExpr(1)), op};
}

std::vector<Comparison> translate(
    TisaParser::RequirementsContext* requirements) {
  std::vector<Comparison> conditions;
  if (requirements) {
    for (auto* comparison : requirements->comparison()) {
      conditions.push_back(translate(comparison));
    }
  }
  return conditions;
}

Statement translate(TisaParser::StatementContext* context) {
  if (auto* equation = context->equation()) {
    return {Equation{translate(equation->ID(), equation->selection()),
                     translate(equation->expression())}};
  }
  ForLoop loop{translate(context->loopRange()),
               translate_bindings(context->binding()),
               {}};
  for (auto* child : context->statement()) {
    loop.body.push_back(translate(child));
  }
  return {std::move(loop)};
}

Effects translate(TisaParser::EffectsContext* context) {
  Effects effects;
  effects.reads = translate(context->readList);
  effects.writes = translate(context->writeList);
  effects.writes_within = context->upperBound != nullptr;
  for (auto* statement : context->statement()) {
    effects.statements.push_back(translate(statement));
  }
  return effects;
}

Effects translate(TisaParser::BranchContext* context) {
  auto effects = translate(context->effects());
  effects.preconditions = translate(context->requirements());
  effects.locals = translate_bindings(context->binding());
  return effects;
}

Encoding translate(TisaParser::EncodingBlockContext* context) {
  const auto format = context->ID()->getText();
  if (format != "rocc_rs1_rs2") {
    throw std::invalid_argument("unknown encoding format '" + format + "'");
  }
  Encoding encoding{parse_dimension(context->UINT()), {}};
  for (auto* field : context->encodingField()) {
    const auto name = field->reg->getText();
    if (name != "rs1" && name != "rs2") {
      throw std::invalid_argument("unknown encoding register '" + name + "'");
    }
    EncodingField output{name == "rs1" ? EncodingField::Register::kRs1
                                       : EncodingField::Register::kRs2,
                         field->begin ? parse_size(field->begin->getText()) : 0,
                         field->end ? parse_size(field->end->getText()) : 64,
                         Integer(0)};
    if (field->param) {
      output.value = field->param->getText();
    } else {
      output.value = parse_literal(field->value->getText());
    }
    encoding.fields.push_back(std::move(output));
  }
  return encoding;
}

Instruction translate(TisaParser::InstructionContext* context) {
  Instruction instruction;
  instruction.name = context->ID()->getText();
  for (auto* operand : context->operand()) {
    const auto type = operand->width->getText();
    const unsigned width = type == "u16" ? 16 : type == "u32" ? 32 : 64;
    instruction.operands.push_back({operand->ID()->getText(), width});
  }
  instruction.locals = translate_bindings(context->binding());
  for (auto* definition : context->helperDefinition()) {
    Function function{definition->ID(0)->getText(),
                      {},
                      translate_bindings(definition->binding()),
                      translate(definition->expression())};
    for (auto* param : definition->param) {
      function.params.push_back(param->getText());
    }
    instruction.functions.push_back(std::move(function));
  }
  instruction.preconditions = translate(context->requirements());
  if (context->comparison()) {
    instruction.body = Conditional{translate(context->comparison()),
                                   translate(context->branch(0)),
                                   translate(context->branch(1))};
  } else {
    instruction.body = translate(context->effects());
  }
  if (auto* encoding = context->encodingBlock()) {
    instruction.encoding = translate(encoding);
  }
  return instruction;
}

Instruction translate(TisaParser::InstructionVariantContext* context,
                      const std::vector<Instruction>& instructions) {
  const auto base = context->base->getText();
  const auto variant = context->name->getText();
  const auto source = std::find_if(
      instructions.begin(), instructions.end(),
      [&](const Instruction& instruction) { return instruction.name == base; });
  if (source == instructions.end() || !source->encoding) {
    throw std::invalid_argument("variant '" + variant +
                                "' requires an earlier encoded instruction '" +
                                base + "'");
  }
  Instruction instruction = *source;
  const auto name = context->local->getText();
  const auto binding =
      std::find_if(instruction.locals.begin(), instruction.locals.end(),
                   [&](const Binding& local) { return local.name == name; });
  if (binding == instruction.locals.end() ||
      !std::holds_alternative<Integer>(binding->value.node)) {
    throw std::invalid_argument("variant '" + variant +
                                "' must override a top-level literal binding");
  }
  instruction.name = variant;
  binding->value.node = parse_literal(context->value->getText());
  instruction.encoding->funct = parse_size(context->function->getText());
  return instruction;
}

std::filesystem::path resolve_import(antlr4::tree::TerminalNode* token,
                                     const std::filesystem::path* path,
                                     std::string_view kind) {
  const std::string prefix = std::string(kind) + " import";
  if (!path) {
    throw std::invalid_argument(prefix + "s require loading a program file");
  }
  const auto quoted = token->getText();
  const std::filesystem::path imported(quoted.substr(1, quoted.size() - 2));
  if (!imported.is_relative() || imported.has_root_path()) {
    throw std::invalid_argument(prefix + " path must be relative");
  }
  return path->parent_path() / imported;
}

void append_definitions(TisaParser::InstructionBodyContext* body,
                        std::vector<Instruction>& instructions) {
  for (auto* definition : body->instructionDefinition()) {
    if (auto* instruction = definition->instruction()) {
      instructions.push_back(translate(instruction));
    } else {
      instructions.push_back(
          translate(definition->instructionVariant(), instructions));
    }
  }
}

std::filesystem::path resolve_file_identity(const std::filesystem::path& path) {
  std::error_code error;
  auto identity = std::filesystem::canonical(path, error);
  if (error) {
    throw std::invalid_argument("cannot resolve '" + path.string() +
                                "': " + error.message());
  }
  return identity;
}

class InstructionFiles {
 public:
  InstructionFiles(const std::filesystem::path& root,
                   std::vector<Instruction>& instructions,
                   ProgramSources* sources)
      : instructions_(instructions),
        active_{resolve_file_identity(root)},
        sources_(sources) {}

  void append(TisaParser::InstructionBodyContext* body,
              const std::filesystem::path& path) {
    for (auto* import : body->instructionImport()) {
      const auto kind = import->kind->getText();
      if (kind != "instructions") {
        throw std::invalid_argument("unknown import kind '" + kind + "'");
      }
      const auto imported =
          resolve_import(import->PATH(), &path, "instruction");
      const auto identity = resolve_file_identity(imported);
      if (active_.count(identity)) {
        throw std::invalid_argument("cyclic instruction import of '" +
                                    imported.string() + "'");
      }
      if (loaded_.count(identity)) {
        continue;
      }
      active_.insert(identity);
      parse_file(
          imported,
          [&](std::string_view source) {
            ParseSession session(source);
            append(session.parser().instructionFile()->instructionBody(),
                   imported);
          },
          sources_);
      active_.erase(identity);
      loaded_.insert(identity);
    }
    append_definitions(body, instructions_);
  }

 private:
  std::vector<Instruction>& instructions_;
  std::set<std::filesystem::path> active_;
  std::set<std::filesystem::path> loaded_;
  ProgramSources* sources_;
};

Program parse_program(std::string_view source,
                      const std::filesystem::path* path,
                      ProgramSources* sources = nullptr) {
  ParseSession session(source);
  auto* declaration = session.parser().program();
  auto* isa_body = declaration->isaBody();
  auto* body = isa_body ? isa_body->instructionBody()
                        : declaration->instructionBody();
  Program program;
  if (declaration->name) program.name = declaration->name->getText();
  if (isa_body && isa_body->stateBlock()) {
    program.banks = translate(isa_body->stateBlock());
  } else {
    if (declaration->withState && declaration->stateImport().size() != 1) {
      session.parser().notifyErrorListeners(
          declaration->withState,
          "'with state' requires exactly one top-level state import (found " +
              std::to_string(declaration->stateImport().size()) + ")",
          nullptr);
    }
    auto* state_import =
        isa_body ? isa_body->stateImport() : declaration->stateImport(0);
    const auto imported = resolve_import(state_import->PATH(), path, "state");
    program.banks = parse_file(
        imported,
        [](std::string_view state_source) {
          ParseSession state(state_source);
          return translate(state.parser().stateFile()->stateBlock());
        },
        sources);
  }
  if (body->instructionImport().empty()) {
    append_definitions(body, program.instructions);
  } else {
    if (!path) {
      throw std::invalid_argument(
          "instruction imports require loading a program file");
    }
    InstructionFiles(*path, program.instructions, sources).append(body, *path);
  }
  return program;
}

}  // namespace

Program parse(std::string_view source) {
  return parse_program(source, nullptr);
}

Program load_program(const std::filesystem::path& path,
                     ProgramSources* sources) {
  return parse_file(
      path,
      [&](std::string_view source) {
        return parse_program(source, &path, sources);
      },
      sources);
}

}  // namespace tisa
