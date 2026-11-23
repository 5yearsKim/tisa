#ifndef TISA_PARSER_H_
#define TISA_PARSER_H_

#include <filesystem>
#include <string_view>

#include "src/isa/ast.h"

namespace tisa {

// Parses a self-contained program. Throws std::invalid_argument on bad source.
Program parse(std::string_view source);

// Loads a program and resolves imports relative to each importing file.
// Throws std::invalid_argument on an invalid source or unreadable file.
Program load_program(const std::filesystem::path& path);

}  // namespace tisa

#endif  // TISA_PARSER_H_
