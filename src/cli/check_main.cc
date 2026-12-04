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
#include "nlohmann/json.hpp"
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

void print_memory(std::ostream& out, const tisa::schedule::CostEstimate& cost) {
  if (!cost.memory) return;
  out << "Host traffic: " << cost.memory->host_bytes << " B\n"
      << "Peak scratchpad: " << cost.memory->peak_scratchpad_bytes << " B\n"
      << "Peak accumulator: " << cost.memory->peak_accumulator_bytes << " B\n";
}

void print_timeline(std::ostream& out,
                    const std::optional<tisa::schedule::CostEstimate>& cost) {
  if (!cost || !cost->memory) {
    throw std::invalid_argument(
        "--cost-breakdown requires a Gemmini resource profile");
  }
  out << "Command timing (cycles)\n"
      << "Command\tInstruction\tIssue\tStart\tFinish\n";
  std::size_t index = 0;
  for (const auto& command : cost->timeline) {
    out << ++index << '\t' << command.instruction << '\t' << command.issue
        << '\t' << command.start << '\t' << command.finish << '\n';
  }
}

}  // namespace

int main(int argc, char** argv) {
  using tisa::schedule::KernelEmitter;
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
  auto* legacy_emit = app.add_flag(
      "--emit-gemmini-asm", "Write a verified Gemmini matmul as RV64 assembly");
  legacy_emit->excludes(suggest)->excludes(optimize);
  KernelEmitter emitter_value;
  auto* emit = app.add_option("--emit-kernel", emitter_value,
                              "Emit a verified kernel for gemmini or sample");
  emit->transform(CLI::CheckedTransformer(
      std::map<std::string, KernelEmitter>{{"gemmini", KernelEmitter::kGemmini},
                                           {"sample", KernelEmitter::kSample}}));
  emit->excludes(legacy_emit)->excludes(suggest)->excludes(optimize);
  auto* breakdown = app.add_flag(
      "--cost-breakdown", "Show the predicted timing of each Gemmini command");
  breakdown->excludes(suggest)->excludes(optimize);
  std::filesystem::path index;
  auto* index_option =
      app.add_option("--index", index, "Build or reuse a schedule index");
  std::string goal;
  auto* select = app.add_option("--select", goal,
                                "Select a schedule by goal or MODULE#NAME");
  select->needs(index_option);
  auto* selection_json = app.add_flag(
      "--selection-json", "Return selected or unsupported as JSON");
  selection_json->needs(select)->excludes(breakdown);
  index_option->excludes(suggest)->excludes(optimize);
  CLI11_PARSE(app, argc, argv);
  std::optional<KernelEmitter> emitter;
  if (legacy_emit->count()) emitter = KernelEmitter::kGemmini;
  if (emit->count()) emitter = emitter_value;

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
      if (emitter && !select->count()) {
        throw std::invalid_argument(
            legacy_emit->count()
                ? "--index with --emit-gemmini-asm requires --select"
                : "--index with --emit-kernel requires --select");
      }
      if (breakdown->count() && !select->count()) {
        throw std::invalid_argument(
            "--index with --cost-breakdown requires --select");
      }
      const auto result = tisa::schedule::build_index(
          index, modules, select->count() ? std::optional(goal) : std::nullopt,
          shapes,
          hardware_option->count() ? std::optional(profile) : std::nullopt,
          emitter, breakdown->count(), selection_json->count());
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
      if (selection_json->count()) {
        nlohmann::json output;
        if (result.selected) {
          output = {{"status", "selected"},
                    {"schedule", *result.selected},
                    {"cycles", result.cycles.str()}};
          if (legacy_emit->count()) {
            output["assembly"] = result.kernel->source;
          } else if (result.kernel) {
            output["kernel"] = {{"format", result.kernel->format},
                                {"source", result.kernel->source}};
          }
        } else {
          output = {{"status", "unsupported"}};
        }
        std::cout << output.dump() << '\n';
        return 0;
      }
      if (!result.selected) {
        std::cerr << "No eligible verified schedule for " << goal << '\n';
        return 1;
      }
      auto& report = emitter ? std::cerr : std::cout;
      report << "Selected " << *result.selected << " (" << result.cycles
             << " cycles)\n";
      if (breakdown->count()) print_timeline(report, result.selected_cost);
      if (result.kernel) std::cout << result.kernel->source;
      return 0;
    }
    if (modules.size() != 1) {
      throw std::invalid_argument(
          "expected one TISA file (use --index for modules)");
    }
    const auto& path = modules.front();
    if (emitter) {
      std::optional<tisa::schedule::CostEstimate> cost;
      const auto artifact = tisa::schedule::emit_kernel_file(
          path, shapes,
          hardware_option->count() ? std::optional(profile) : std::nullopt,
          *emitter,
          breakdown->count() ? &cost : nullptr);
      if (breakdown->count()) {
        print_timeline(std::cerr, cost);
        std::cerr << "Estimated cycles on " << cost->hardware << ": "
                  << cost->cycles << '\n';
        print_memory(std::cerr, *cost);
      }
      std::cout << artifact.source;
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
      print_memory(std::cout, cost);
      if (cost.memory)
        std::cout << "Command work by instruction (may overlap)\n";
      for (const auto& [instruction, item] : cost.instructions) {
        std::cout << "  " << instruction << ": " << item.count
                  << (item.count == 1 ? " call, " : " calls, ") << item.cycles
                  << (item.cycles == 1 ? " cycle\n" : " cycles\n");
      }
    }
    if (breakdown->count()) print_timeline(std::cout, checked.cost);
    return 0;
  } catch (const std::exception& error) {
    if (!modules.empty()) std::cerr << modules.front().string() << ':';
    std::cerr << error.what() << '\n';
    return 1;
  }
}
