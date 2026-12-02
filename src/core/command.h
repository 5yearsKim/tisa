#ifndef TISA_CODEGEN_COMMAND_H_
#define TISA_CODEGEN_COMMAND_H_

#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "src/integer.h"

namespace tisa::codegen {

enum class Buffer { kA, kB, kC, kD };
struct BufferAddress {
  Buffer buffer;
  std::uint64_t byte_offset = 0;
};
using Argument = std::variant<Integer, Buffer, BufferAddress>;

inline std::optional<BufferAddress> buffer_address(const Argument& argument) {
  if (const auto* buffer = std::get_if<Buffer>(&argument)) {
    return BufferAddress{*buffer};
  }
  if (const auto* address = std::get_if<BufferAddress>(&argument)) {
    return *address;
  }
  return std::nullopt;
}

struct Command {
  std::string instruction;
  std::vector<Argument> operands;
};

}  // namespace tisa::codegen

#endif  // TISA_CODEGEN_COMMAND_H_
