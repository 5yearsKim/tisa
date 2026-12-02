#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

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
  std::vector<std::filesystem::path> modules;
  std::string shape_text;
  app.add_option("FILE", modules, "TISA goal and schedule modules");
  const auto* shape_option = app.add_option(
      "--shape", shape_text, "Concrete dimensions as NAME=SIZE[,NAME=SIZE...]");
  std::filesystem::path profile;
  auto* hardware_option =
      app.add_option("--hardware", profile,
                     "Override the goal hardware profile for cycle estimates");
  auto* suggest =
      app.add_flag("--suggest", "Show verified schedule improvements");
  auto* optimize = app.add_flag(
      "--optimize", "Write the best verified TISA schedule to stdout");
  optimize->excludes(suggest);
  auto* emit = app.add_flag("--emit-gemmini-asm",
                            "Write a verified Gemmini matmul as RV64 assembly");
  emit->excludes(suggest)->excludes(optimize);
  std::filesystem::path index;
  auto* index_option =
      app.add_option("--index", index, "Build or reuse a schedule index");
  std::string goal;
  auto* select = app.add_option("--select", goal,
                                "Select a schedule by goal or MODULE#NAME");
  select->needs(index_option);
  index_option->excludes(suggest)->excludes(optimize);
  CLI11_PARSE(app, argc, argv);

  // Bazel runs the binary from its runfiles tree.
  if (const char* cwd = std::getenv("BUILD_WORKING_DIRECTORY"); cwd) {
    for (auto& module : modules) module = std::filesystem::path(cwd) / module;
    profile = std::filesystem::path(cwd) / profile;
    index = std::filesystem::path(cwd) / index;
    if (select->count()) {
      const auto separator = goal.rfind('#');
      if (separator != std::string::npos) {
        goal =
            (std::filesystem::path(cwd) / goal.substr(0, separator)).string() +
            goal.substr(separator);
      }
    }
  }
  try {
    const auto shapes = shape_option->count()
                            ? parse_shapes(shape_text)
                            : std::map<std::string, std::size_t>{};
    if (index_option->count()) {
      if (emit->count() && !select->count()) {
        throw std::invalid_argument(
            "--index with --emit-gemmini-asm requires --select");
      }
      const auto result = tisa::schedule::build_index(
          index, modules, select->count() ? std::optional(goal) : std::nullopt,
          shapes,
          hardware_option->count() ? std::optional(profile) : std::nullopt,
          emit->count());
      if (!select->count()) {
        std::cout << "Indexed " << result.schedule_count << " schedules\n";
        return 0;
      }
      for (const auto& candidate : result.candidates)
        std::cerr << candidate << '\n';
      std::cerr << "Proofs computed: " << result.proofs_run
                << ", reused: " << result.proof_hits
                << ". Costs computed: " << result.costs_computed
                << ", reused: " << result.cost_hits << "\n";
      if (!result.selected) {
        std::cerr << "No eligible verified schedule for " << goal << '\n';
        return 1;
      }
      auto& report = emit->count() ? std::cerr : std::cout;
      report << "Selected " << *result.selected << " (" << result.cycles
             << " cycles)\n";
      if (emit->count()) std::cout << result.assembly;
      return 0;
    }
    if (modules.size() != 1) {
      throw std::invalid_argument(
          "expected one TISA file (use --index for modules)");
    }
    const auto& path = modules.front();
    if (emit->count()) {
      std::cout << tisa::schedule::emit_gemmini_file(
          path, shapes,
          hardware_option->count() ? std::optional(profile) : std::nullopt);
      return 0;
    }
    if (suggest->count() || optimize->count()) {
      const auto result = tisa::schedule::optimize_file(
          path, shapes,
          hardware_option->count() ? std::optional(profile) : std::nullopt);
      auto& report = optimize->count() ? std::cerr : std::cout;
      report << "Verified " << result.best.schedule;
      if (!shapes.empty()) report << " for " << shape_text;
      report << '\n';
      report << "Estimated cycles on " << result.best.cost->hardware << ": "
             << result.initial.cost->cycles << " -> "
             << result.best.cost->cycles << '\n';
      if (result.rewrites.empty()) {
        report << "No cheaper verified rewrite found\n";
      } else {
        for (const auto& rewrite : result.rewrites) report << rewrite << '\n';
      }
      std::cout << (optimize->count() ? result.source : result.diff);
      return 0;
    }
    const auto checked = tisa::schedule::check_file(
        path, shapes,
        hardware_option->count() ? std::optional(profile) : std::nullopt);
    std::cout << "Verified " << checked.schedule;
    if (!shapes.empty()) {
      std::cout << " for " << shape_text;
    }
    std::cout << '\n';
    if (checked.cost) {
      const auto& cost = *checked.cost;
      std::cout << "Estimated cycles on " << cost.hardware << ": "
                << cost.cycles << '\n';
      if (checked.objective) {
        std::cout << "Objective (minimize " << *checked.objective
                  << "): " << cost.cycles << '\n';
      }
      if (cost.kernel_overhead != 0) {
        std::cout << "  Kernel overhead: " << cost.kernel_overhead
                  << " cycles\n";
      }
      for (const auto& [instruction, item] : cost.instructions) {
        std::cout << "  " << instruction << ": " << item.count
                  << (item.count == 1 ? " call, " : " calls, ") << item.cycles
                  << (item.cycles == 1 ? " cycle\n" : " cycles\n");
      }
    }
    return 0;
  } catch (const std::exception& error) {
    if (!modules.empty()) std::cerr << modules.front().string() << ':';
    std::cerr << error.what() << '\n';
    return 1;
  }
}
