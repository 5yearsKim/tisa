#include <algorithm>
#include <iterator>
#include <stdexcept>

#include "encoding_internal.h"
#include "semantics.h"

namespace tisa {
namespace {

std::size_t find_operand_index(const Instruction& instruction,
                               const std::string& name) {
  const auto operand =
      std::find_if(instruction.operands.begin(), instruction.operands.end(),
                   [&](const Operand& item) { return item.name == name; });
  return std::distance(instruction.operands.begin(), operand);
}

std::uint64_t& select_register_word(EncodedCommand& command,
                                    EncodingField::Register reg) {
  return reg == EncodingField::Register::kRs1 ? command.rs1 : command.rs2;
}

bool fits_unsigned(const Integer& value, std::size_t width) {
  return value >= 0 && value < (Integer(1) << width);
}

std::uint64_t make_field_mask(const EncodingField& field) {
  return UINT64_MAX >> (64 - (field.end - field.begin));
}

bool matches(const Encoding& encoding, EncodedCommand command) {
  if (encoding.funct != command.funct) {
    return false;
  }
  for (const auto& field : encoding.fields) {
    if (const auto* fixed = std::get_if<Integer>(&field.value)) {
      const auto value =
          (select_register_word(command, field.reg) >> field.begin) &
          make_field_mask(field);
      if (value != fixed->convert_to<std::uint64_t>()) {
        return false;
      }
    }
  }
  return true;
}

}  // namespace

bool encoding_overlaps(const Encoding& lhs, const Encoding& rhs) {
  if (lhs.funct != rhs.funct) {
    return false;
  }
  for (const auto& left : lhs.fields) {
    const auto* left_value = std::get_if<Integer>(&left.value);
    if (!left_value) {
      continue;
    }
    for (const auto& right : rhs.fields) {
      const auto* right_value = std::get_if<Integer>(&right.value);
      if (left.reg != right.reg || !right_value) {
        continue;
      }
      const auto common = (make_field_mask(left) << left.begin) &
                          (make_field_mask(right) << right.begin);
      const auto different =
          (left_value->convert_to<std::uint64_t>() << left.begin) ^
          (right_value->convert_to<std::uint64_t>() << right.begin);
      if ((common & different) != 0) {
        return false;
      }
    }
  }
  return true;
}

std::uint32_t EncodedCommand::encode_instruction_word(
    unsigned opcode, unsigned rs1_register, unsigned rs2_register) const {
  if (opcode != 0x0b && opcode != 0x2b && opcode != 0x5b && opcode != 0x7b) {
    throw std::invalid_argument("invalid RISC-V custom opcode");
  }
  if (rs1_register >= 32 || rs2_register >= 32 || funct >= 128) {
    throw std::invalid_argument("invalid RoCC instruction field");
  }
  // rd = x0, xd = 0, xs1 = 1, xs2 = 1.
  return (static_cast<std::uint32_t>(funct) << 25) | (rs2_register << 20) |
         (rs1_register << 15) | (0b011u << 12) | opcode;
}

EncodedCommand encode(const ValidatedProgram& program, const std::string& name,
                      const std::vector<Integer>& operands) {
  const auto& instructions = program.program().instructions;
  const auto instruction =
      std::find_if(instructions.begin(), instructions.end(),
                   [&](const Instruction& item) { return item.name == name; });
  if (instruction == instructions.end() || !instruction->encoding) {
    throw std::invalid_argument("no encoding for instruction '" + name + "'");
  }
  if (operands.size() != instruction->operands.size()) {
    throw std::invalid_argument("wrong number of operands for '" + name + "'");
  }
  for (std::size_t i = 0; i < operands.size(); ++i) {
    if (!fits_unsigned(operands[i], instruction->operands[i].width)) {
      throw std::invalid_argument("operand '" + instruction->operands[i].name +
                                  "' is outside its type range");
    }
  }

  const auto& encoding = *instruction->encoding;
  EncodedCommand command{static_cast<std::uint8_t>(encoding.funct), 0, 0};
  for (const auto& field : encoding.fields) {
    std::uint64_t bits;
    if (const auto* operand = std::get_if<std::string>(&field.value)) {
      const auto& value = operands[find_operand_index(*instruction, *operand)];
      if (!fits_unsigned(value, field.end - field.begin)) {
        throw std::invalid_argument("operand '" + *operand +
                                    "' does not fit its encoding field");
      }
      bits = value.convert_to<std::uint64_t>();
    } else {
      bits = std::get<Integer>(field.value).convert_to<std::uint64_t>();
    }
    select_register_word(command, field.reg) |= bits << field.begin;
  }
  return command;
}

DecodedCommand decode(const ValidatedProgram& program, EncodedCommand command) {
  const auto& instructions = program.program().instructions;
  const auto instruction = std::find_if(
      instructions.begin(), instructions.end(), [&](const Instruction& item) {
        return item.encoding && matches(*item.encoding, command);
      });
  if (instruction == instructions.end()) {
    throw std::invalid_argument("unsupported RoCC encoding for funct " +
                                std::to_string(command.funct));
  }
  DecodedCommand decoded{instruction->name,
                         std::vector<Integer>(instruction->operands.size())};
  for (const auto& field : instruction->encoding->fields) {
    if (const auto* operand = std::get_if<std::string>(&field.value)) {
      const Integer value =
          (select_register_word(command, field.reg) >> field.begin) &
          make_field_mask(field);
      const auto index = find_operand_index(*instruction, *operand);
      if (!fits_unsigned(value, instruction->operands[index].width)) {
        throw std::invalid_argument("decoded operand '" + *operand +
                                    "' is outside its type range");
      }
      decoded.operands[index] = value;
    }
  }
  return decoded;
}

}  // namespace tisa
