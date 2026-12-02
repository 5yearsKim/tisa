#include "src/frontends/schedule/check.h"

#include <array>
#include <stdexcept>
#include <utility>

#include "src/frontends/schedule/evaluation.h"
#include "src/frontends/schedule/optimize.h"
#include "src/frontends/schedule/source.h"
#include "src/parser/parser.h"
#include "src/targets/gemmini/gemmini.h"

namespace tisa::schedule {
namespace {

codegen::BufferSizes gemmini_buffer_sizes(ScheduleParser::GoalContext* goal,
                                         const verification::Goal& bound) {
  if ((goal->inputs.size() != 2 && goal->inputs.size() != 3) ||
      bound.output.storage != "dram_i32" ||
      bound.output.type.element != core::Element::kI32) {
    throw std::invalid_argument(
        "Gemmini export requires two i8 host inputs, an optional i32 addend "
        "and one i32 host output");
  }
  codegen::BufferSizes sizes{};
  std::array<std::size_t, 2> offsets;
  for (std::size_t i = 0; i < 2; ++i) {
    const auto& input = bound.inputs.at(goal->inputs[i]->name->getText());
    if (input.storage != "dram_i8" ||
        input.type.element != core::Element::kI8) {
      throw std::invalid_argument("Gemmini inputs must be bound in $dram_i8");
    }
    sizes[i] = input.type.shape[0] * input.type.shape[1];
    offsets[i] = input.offset;
  }
  if (offsets[0] < offsets[1] + sizes[1] &&
      offsets[1] < offsets[0] + sizes[0]) {
    throw std::invalid_argument("Gemmini host input placements overlap");
  }
  sizes[2] = bound.output.type.shape[0] * bound.output.type.shape[1] * 4;
  if (goal->inputs.size() == 3) {
    const auto& addend = bound.inputs.at(goal->inputs[2]->name->getText());
    if (addend.storage != "dram_i32" ||
        addend.type.element != core::Element::kI32) {
      throw std::invalid_argument("Gemmini addend must be bound in $dram_i32");
    }
    sizes[3] = addend.type.shape[0] * addend.type.shape[1] * 4;
    if (addend.offset < bound.output.offset + sizes[2] / 4 &&
        bound.output.offset < addend.offset + sizes[3] / 4) {
      throw std::invalid_argument("Gemmini addend and output placements overlap");
    }
  }
  return sizes;
}

OptimizationResult analyze_file(
    const std::filesystem::path& path, const Shapes& shapes,
    const std::optional<std::filesystem::path>& override_path, bool optimize,
    std::string* assembly = nullptr) {
  SchedulePackage package({path});
  if (package.schedules.size() != 1) {
    throw std::invalid_argument(
        "expected one schedule (use --index to select among multiple "
        "schedules)");
  }
  const auto& implementation = package.schedules.begin()->second;
  const auto& registered = package.goals.at(implementation.goal);
  const auto override = override_path
                            ? std::optional(load_hardware(*override_path))
                            : std::nullopt;
  const auto* hardware = choose_hardware(registered, override);
  if (optimize && !hardware) {
    throw std::invalid_argument(
        "--suggest and --optimize require a goal hardware target or "
        "--hardware");
  }
  auto* goal = registered.source->file->goal();
  auto* schedule = implementation.tree;
  check_goal_requirements(goal, shapes);
  check_schedule_requirements(schedule, shapes);
  const auto policy = prepare_goal_policy(goal, shapes, hardware != nullptr);

  const auto& binding = implementation.isa;
  auto parsed_isa = load_program(binding.path);
  check_isa_name(parsed_isa, binding.name);
  if (hardware) check_isa_name(parsed_isa, hardware->binding().isa_name);
  if (assembly && parsed_isa.name != "gemmini") {
    throw std::invalid_argument("assembly export requires the Gemmini ISA");
  }
  const auto isa = validate(std::move(parsed_isa));
  std::vector<codegen::Command> commands;
  auto prepared = prepare_schedule(goal, schedule, isa, shapes, optimize,
                                   assembly ? &commands : nullptr);
  std::optional<codegen::BufferSizes> buffer_sizes;
  if (assembly) buffer_sizes = gemmini_buffer_sizes(goal, prepared.goal);
  require_verified(prove_schedule(isa, prepared), prepared, schedule->name);

  CheckResult checked{schedule->name->getText(), std::nullopt,
                      policy.objective};
  std::optional<HardwareProfile> profile;
  if (hardware) {
    profile = hardware->resolve_profile(binding.path, isa.program());
    checked.cost = estimate_cost(*profile, prepared.steps);
  }
  if (!optimize) {
    if (checked.cost)
      policy.check(checked.cost->cycles, checked.cost->hardware);
    if (assembly) {
      codegen::validate_gemmini_matmul_buffers(commands, *buffer_sizes);
      *assembly = codegen::emit_gemmini_assembly(isa, commands, buffer_sizes);
    }
    return {checked, checked, {}, {}, {}};
  }

  auto rewrite = optimize_schedule(path, implementation, registered, isa,
                                   *profile, hardware->binding(), shapes,
                                   policy, std::move(prepared), *checked.cost);
  CheckResult best{checked.schedule, std::move(rewrite.cost),
                   checked.objective};
  return {std::move(checked), std::move(best), std::move(rewrite.source),
          std::move(rewrite.diff), std::move(rewrite.rewrites)};
}

}  // namespace

std::string emit_verified_gemmini(
    ScheduleParser::GoalContext* goal, ScheduleParser::ScheduleContext* schedule,
    const ValidatedProgram& isa, const Shapes& shapes) {
  if (isa.program().name != "gemmini") {
    throw std::invalid_argument("assembly export requires the Gemmini ISA");
  }
  std::vector<codegen::Command> commands;
  const auto prepared = prepare_schedule(goal, schedule, isa, shapes, false,
                                         &commands);
  const auto sizes = gemmini_buffer_sizes(goal, prepared.goal);
  codegen::validate_gemmini_matmul_buffers(commands, sizes);
  return codegen::emit_gemmini_assembly(isa, commands, sizes);
}

CheckResult check_file(const std::filesystem::path& path, const Shapes& shapes,
                       const std::optional<std::filesystem::path>& hardware) {
  return analyze_file(path, shapes, hardware, false).best;
}

std::string emit_gemmini_file(
    const std::filesystem::path& path, const Shapes& shapes,
    const std::optional<std::filesystem::path>& hardware) {
  std::string assembly;
  analyze_file(path, shapes, hardware, false, &assembly);
  return assembly;
}

OptimizationResult optimize_file(
    const std::filesystem::path& path, const Shapes& shapes,
    const std::optional<std::filesystem::path>& hardware) {
  return analyze_file(path, shapes, hardware, true);
}

std::string check_file(const std::filesystem::path& path,
                       const Shapes& shapes) {
  return check_file(path, shapes, std::nullopt).schedule;
}

}  // namespace tisa::schedule
