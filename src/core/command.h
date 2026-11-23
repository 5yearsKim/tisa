#ifndef TISA_CODEGEN_COMMAND_H_
#define TISA_CODEGEN_COMMAND_H_

#include <string>
#include <variant>
#include <vector>

#include "src/integer.h"

namespace tisa::codegen {

enum class Buffer { kA, kB, kC };
using Argument = std::variant<Integer, Buffer>;

struct Command {
  std::string instruction;
  std::vector<Argument> operands;
};

}  // namespace tisa::codegen

#endif  // TISA_CODEGEN_COMMAND_H_
