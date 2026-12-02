#ifndef TISA_PARSER_H_
#define TISA_PARSER_H_

#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/isa/ast.h"

namespace tisa {

// Parses a self-contained program. Throws std::invalid_argument on bad source.
Program parse(std::string_view source);

using ProgramSources = std::vector<std::pair<std::string, std::string>>;

// Loads a program and resolves imports relative to each importing file.
// Throws std::invalid_argument on an invalid source or unreadable file.
// If requested, records the path and exact contents of each source file read.
Program load_program(const std::filesystem::path& path,
                     ProgramSources* sources = nullptr);

}  // namespace tisa

#endif  // TISA_PARSER_H_
