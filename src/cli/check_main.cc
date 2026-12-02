#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>

#include "CLI/CLI.hpp"
#include "src/cli/arguments.h"
#include "src/frontends/schedule/check.h"

namespace {

std::map<std::string, std::size_t> parse_shapes(std::string_view text) {
  std::map<std::string, std::size_t> shapes;
  while (true) {
    const auto comma = text.find(',');
    const auto binding = text.substr(0, comma);
    const auto equals = binding.find('=');
    if (equals == 0 || equals == std::string_view::npos) {
      throw std::invalid_argument("expected --shape NAME=SIZE[,NAME=SIZE...]");
    }
    const std::string name(binding.substr(0, equals));
    const auto size =
        tisa::cli::parse_integer<std::size_t>(binding.substr(equals + 1));
    if (!shapes.emplace(name, size).second) {
      throw std::invalid_argument("duplicate shape parameter '" + name + "'");
    }
    if (comma == std::string_view::npos) {
      return shapes;
    }
    text.remove_prefix(comma + 1);
  }
}

}  // namespace

int main(int argc, char** argv) {
  CLI::App app{"Verify a TISA schedule against its goal", "tisa-check"};
  std::string filename;
  std::string shape_text;
  app.add_option("FILE", filename, "TISA goal and schedule file")->required();
  const auto* shape_option = app.add_option(
      "--shape", shape_text, "Concrete dimensions as NAME=SIZE[,NAME=SIZE...]");
  CLI11_PARSE(app, argc, argv);

  std::filesystem::path path = filename;
  // Bazel runs the binary from its runfiles tree.
  if (const char* cwd = std::getenv("BUILD_WORKING_DIRECTORY");
      cwd && path.is_relative()) {
    path = std::filesystem::path(cwd) / path;
  }
  try {
    const auto shapes = shape_option->count()
                            ? parse_shapes(shape_text)
                            : std::map<std::string, std::size_t>{};
    const auto schedule = tisa::schedule::check_file(path, shapes);
    std::cout << "Verified " << schedule;
    if (!shapes.empty()) {
      std::cout << " for " << shape_text;
    }
    std::cout << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << filename << ':' << error.what() << '\n';
    return 1;
  }
}
