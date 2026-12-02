#include "src/frontends/schedule/check.h"

#include <stdexcept>
#include <utility>

#include "src/frontends/schedule/evaluation.h"
#include "src/frontends/schedule/optimize.h"
#include "src/frontends/schedule/source.h"
#include "src/parser/parser.h"

namespace tisa::schedule {
namespace {

OptimizationResult analyze_file(
    const std::filesystem::path& path, const Shapes& shapes,
    const std::optional<std::filesystem::path>& override_path, bool optimize) {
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
  const auto isa = validate(std::move(parsed_isa));
  auto prepared = prepare_schedule(goal, schedule, isa, shapes, optimize);
  require_verified(prove_schedule(isa, prepared), prepared, schedule->name);

  CheckResult checked{schedule->name->getText(), std::nullopt,
                      policy.objective};
  if (!hardware) return {checked, checked, {}, {}, {}};
  const auto profile = hardware->resolve_profile(binding.path, isa.program());
  checked.cost = estimate_cost(profile, prepared.steps);
  if (!optimize) {
    policy.check(checked.cost->cycles, checked.cost->hardware);
    return {checked, checked, {}, {}, {}};
  }

  auto rewrite = optimize_schedule(path, implementation, registered, isa,
                                   profile, hardware->binding(), shapes, policy,
                                   std::move(prepared), *checked.cost);
  CheckResult best{checked.schedule, std::move(rewrite.cost),
                   checked.objective};
  return {std::move(checked), std::move(best), std::move(rewrite.source),
          std::move(rewrite.diff), std::move(rewrite.rewrites)};
}

}  // namespace

CheckResult check_file(const std::filesystem::path& path, const Shapes& shapes,
                       const std::optional<std::filesystem::path>& hardware) {
  return analyze_file(path, shapes, hardware, false).best;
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
