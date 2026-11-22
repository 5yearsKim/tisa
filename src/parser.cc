#include "parser.h"

#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <utility>

#include "antlr4-runtime.h"
#include "src/TisaLexer.h"
#include "src/TisaParser.h"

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
auto ParseFile(const std::filesystem::path& path, ParseSource parse_source) {
  std::ifstream file(path);
  if (!file) {
    throw std::invalid_argument("cannot open '" + path.string() + "'");
  }
  try {
    const std::string source((std::istreambuf_iterator<char>(file)),
                             std::istreambuf_iterator<char>());
    return parse_source(source);
  } catch (const std::ios_base::failure&) {
    throw std::invalid_argument("cannot read '" + path.string() + "'");
  } catch (const std::invalid_argument& error) {
    throw std::invalid_argument(path.string() + ": " + error.what());
  }
}

Integer Decimal(std::string_view digits) {
  Integer value = 0;
  for (char digit : digits) {
    value *= 10;
    value += digit - '0';
  }
  return value;
}

std::size_t Dimension(antlr4::tree::TerminalNode* token) {
  const Integer value = Decimal(token->getText());
  if (value > std::numeric_limits<std::size_t>::max()) {
    throw std::invalid_argument("state dimension is too large");
  }
  return value.convert_to<std::size_t>();
}

Bank Translate(TisaParser::BankContext* bank) {
  ValueType type{
      bank->element()->getText() == "i8" ? IntegerKind::kI8 : IntegerKind::kI32,
      std::nullopt};
  const auto dimensions = bank->UINT();
  if (dimensions.empty()) {
    return {bank->ID()->getText(), type, 1, true};
  }
  if (dimensions.size() == 3) {
    type.tile = TileShape{Dimension(dimensions[0]), Dimension(dimensions[1])};
  }
  return {bank->ID()->getText(), type, Dimension(dimensions.back())};
}

std::vector<Bank> Translate(TisaParser::StateBlockContext* state) {
  std::vector<Bank> banks;
  for (auto* bank : state->bank()) {
    banks.push_back(Translate(bank));
  }
  return banks;
}

IndexExpr Translate(TisaParser::IndexExprContext* context) {
  IndexExpr terms;
  for (auto* term : context->indexTerm()) {
    if (term->ID()) {
      terms.emplace_back(term->ID()->getText());
    } else {
      terms.emplace_back(Decimal(term->UINT()->getText()));
    }
  }
  return terms;
}

Location Translate(antlr4::tree::TerminalNode* bank,
                   const std::vector<TisaParser::IndexExprContext*>& indices) {
  Location location{bank->getText(), {}, std::nullopt};
  if (!indices.empty()) {
    location.start = Translate(indices[0]);
  }
  if (indices.size() == 2) {
    location.end = Translate(indices[1]);
  }
  return location;
}

std::vector<Location> Translate(TisaParser::LocationsContext* context) {
  std::vector<Location> locations;
  if (context) {
    for (auto* location : context->location()) {
      locations.push_back(Translate(location->ID(), location->indexExpr()));
    }
  }
  return locations;
}

Expression Translate(TisaParser::ExpressionContext* context);

Expression Translate(TisaParser::PrimaryContext* primary) {
  if (auto* location = primary->location()) {
    return {Translate(location->ID(), location->indexExpr()), std::nullopt};
  }
  if (auto* scalar = primary->indexExpr()) {
    return {Translate(scalar), std::nullopt};
  }

  if (auto* literal = primary->tileLiteral()) {
    TileLiteral tile;
    for (auto* row : literal->row()) {
      auto& values = tile.rows.emplace_back();
      for (auto* number : row->integer()) {
        Integer value = Decimal(number->UINT()->getText());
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
  }
  Operation operation{kind, {}};
  for (auto* arg : primary->expression()) {
    operation.args.push_back(Translate(arg));
  }
  return {std::move(operation), std::nullopt};
}

Expression Translate(TisaParser::ExpressionContext* context) {
  const auto primaries = context->primary();
  if (primaries.size() == 1) {
    return Translate(primaries.front());
  }

  Operation addition{Operation::Kind::kAdd, {}};
  for (auto* primary : primaries) {
    addition.args.push_back(Translate(primary));
  }
  return {std::move(addition), std::nullopt};
}

Instruction Translate(TisaParser::InstructionContext* context) {
  Instruction instruction;
  instruction.name = context->ID()->getText();
  for (auto* operand : context->operand()) {
    instruction.operands.push_back({operand->ID()->getText()});
  }
  for (auto* comparison : context->comparison()) {
    const auto text = comparison->op->getText();
    const auto op = text == "<"    ? Comparison::Op::kLess
                    : text == "<=" ? Comparison::Op::kLessEqual
                                   : Comparison::Op::kEqual;
    instruction.preconditions.push_back({Translate(comparison->indexExpr(0)),
                                         Translate(comparison->indexExpr(1)),
                                         op});
  }
  instruction.reads = Translate(context->readList);
  instruction.writes = Translate(context->writeList);
  for (auto* equation : context->equation()) {
    instruction.equations.push_back(
        {Translate(equation->ID(), equation->indexExpr()),
         Translate(equation->expression())});
  }
  return instruction;
}

Program ParseProgram(std::string_view source,
                     const std::filesystem::path* path) {
  ParseSession session(source);
  auto* tree = session.parser().program();
  Program program;
  if (auto* state = tree->stateBlock()) {
    program.banks = Translate(state);
  } else {
    if (!path) {
      throw std::invalid_argument(
          "state imports require loading a program file");
    }
    const auto quoted = tree->stateImport()->PATH()->getText();
    const std::filesystem::path imported(quoted.substr(1, quoted.size() - 2));
    if (!imported.is_relative() || imported.has_root_path()) {
      throw std::invalid_argument("state import path must be relative");
    }
    program.banks = ParseFile(
        path->parent_path() / imported, [](std::string_view state_source) {
          ParseSession state(state_source);
          return Translate(state.parser().stateFile()->stateBlock());
        });
  }
  for (auto* instruction : tree->instruction()) {
    program.instructions.push_back(Translate(instruction));
  }
  return program;
}

}  // namespace

Program Parse(std::string_view source) { return ParseProgram(source, nullptr); }

Program LoadProgram(const std::filesystem::path& path) {
  return ParseFile(path, [&](std::string_view source) {
    return ParseProgram(source, &path);
  });
}

}  // namespace tisa
