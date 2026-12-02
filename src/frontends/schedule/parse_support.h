#ifndef TISA_FRONTENDS_SCHEDULE_PARSE_SUPPORT_H_
#define TISA_FRONTENDS_SCHEDULE_PARSE_SUPPORT_H_

#include <stdexcept>
#include <string>

#include "src/integer.h"
// Include after Boost, since ANTLR undefines EOF.
#include "antlr4-runtime.h"

namespace tisa::schedule {
[[noreturn]] inline void fail(std::size_t line, std::size_t column,
                              const std::string& message) {
  throw std::invalid_argument(std::to_string(line) + ":" +
                              std::to_string(column + 1) + ": " + message);
}

[[noreturn]] inline void fail(const antlr4::Token* token,
                              const std::string& message) {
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

inline Integer parse_integer(const antlr4::Token* token) {
  Integer value = 0;
  for (char digit : token->getText()) {
    value = value * 10 + (digit - '0');
  }
  return value;
}

}  // namespace tisa::schedule

#endif  // TISA_FRONTENDS_SCHEDULE_PARSE_SUPPORT_H_
