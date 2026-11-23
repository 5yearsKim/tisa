#ifndef TISA_SEMANTICS_H_
#define TISA_SEMANTICS_H_

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "ast.h"

namespace tisa {

class ValidatedProgram {
 public:
  const Program& program() const { return program_; }

 private:
  friend ValidatedProgram validate(Program program);
  explicit ValidatedProgram(Program program) : program_(std::move(program)) {}

  Program program_;
};

// Throws std::invalid_argument if the specification is invalid.
ValidatedProgram validate(Program program);

// Each tile bank is flattened by tile, then by row within each tile.
using State = std::map<std::string, std::vector<std::int32_t>>;

enum class Fault {
  kNone,
  kUnknownInstruction,
  kInvalidOperands,
  kInvalidState,
  kPrecondition,
  kOutOfBounds,
  kUnrepresentable,
};

struct ExecutionResult {
  Fault fault;
  std::string message;
  explicit operator bool() const { return fault == Fault::kNone; }
};

// Applies all updates on success. Any reported fault leaves state unchanged.
ExecutionResult execute(const ValidatedProgram& program,
                        const std::string& instruction,
                        const std::vector<Integer>& operands, State& state);

struct EncodedCommand {
  std::uint8_t funct;
  std::uint64_t rs1;
  std::uint64_t rs2;

  // The opcode and source register numbers are supplied by the target.
  std::uint32_t encode_instruction_word(unsigned opcode, unsigned rs1_register,
                                        unsigned rs2_register) const;
};

struct DecodedCommand {
  std::string instruction;
  std::vector<Integer> operands;
};

// These check the encoding and operand types. The execute function checks
// preconditions.
// Invalid encodings and operand values throw std::invalid_argument.
EncodedCommand encode(const ValidatedProgram& program,
                      const std::string& instruction,
                      const std::vector<Integer>& operands);
DecodedCommand decode(const ValidatedProgram& program, EncodedCommand command);

}  // namespace tisa

#endif  // TISA_SEMANTICS_H_
