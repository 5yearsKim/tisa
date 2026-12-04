#include <stdexcept>
#include <utility>

#include "src/frontends/schedule/cache_versions.h"
#include "src/frontends/schedule/emit.h"
#include "src/frontends/schedule/evaluation.h"
#include "src/frontends/schedule/index.h"
#include "src/frontends/schedule/source.h"
#include "src/parser/parser.h"

namespace tisa::schedule {
namespace {

void register_package(ScheduleIndex& index, const SchedulePackage& package) {
  std::vector<GoalRegistration> goals;
  for (const auto& [id, goal] : package.goals) {
    GoalRegistration entry{id, std::nullopt};
    if (goal.target) {
      entry.hardware.emplace(goal.target->binding().name, goal.target->path());
    }
    goals.push_back(std::move(entry));
  }

  std::vector<ScheduleRegistration> schedules;
  for (const auto& [id, schedule] : package.schedules) {
    schedules.push_back({id, schedule.goal, schedule.module,
                         schedule.tree->name->getText(), schedule.isa.path});
  }
  index.replace_registrations(package.entries, goals, schedules);
}

std::size_t snapshot_goal(ScheduleIndex& index, ScheduleSource& source) {
  auto* goal = source.file->goal();
  // Hardware, constraints, and the objective do not affect a proof.
  std::vector<std::vector<std::string>> tokens;
  tokens.push_back(source.spellings(goal->getStart(), goal->output->getStop()));
  for (auto* requirement : goal->requirement()) {
    tokens.push_back(
        source.spellings(requirement->getStart(), requirement->getStop()));
  }
  tokens.push_back(source.spellings(goal->bodyStart, goal->getStop()));
  return index.intern_goal(tokens);
}

struct LoadedIsa {
  Program parsed;
  std::size_t snapshot;
  std::optional<ValidatedProgram> validated;
  std::optional<HardwareProfile> profile;
};

CachedCost evaluate_candidate(ScheduleIndex::Evaluation cached,
                              const CostKey& cost_key,
                              const RegisteredSchedule& schedule,
                              ScheduleParser::GoalContext* goal, LoadedIsa& isa,
                              const Shapes& shapes,
                              const HardwareSource& hardware,
                              BuildResult& result) {
  const bool verified = cached.is_verified();
  if (verified) {
    ++result.proof_hits;
    if (const auto cost = cached.find_cost(cost_key)) {
      ++result.cost_hits;
      return *cost;
    }
  }

  if (!isa.validated) isa.validated = validate(isa.parsed);
  const auto prepared =
      prepare_schedule(goal, schedule.tree, *isa.validated, shapes);
  if (!verified) {
    ++result.proofs_run;
    require_verified(prove_schedule(*isa.validated, prepared), prepared,
                     schedule.tree->name);
    cached.record_proof();
  }
  ++result.costs_computed;
  if (!isa.profile) {
    isa.profile =
        hardware.resolve_profile(schedule.isa.path, isa.validated->program());
  }
  const auto estimate = estimate_cost(*isa.profile, prepared.steps);
  CachedCost cost{estimate.hardware, estimate.cycles, estimate.memory};
  cached.record_cost(cost_key, cost);
  return cost;
}

std::filesystem::path schedule_isa_identity(const std::filesystem::path& path) {
  std::error_code error;
  auto identity = std::filesystem::canonical(path, error);
  if (error) {
    throw std::invalid_argument("cannot resolve ISA '" + path.string() +
                                "': " + error.message());
  }
  return identity;
}

}  // namespace

BuildResult build_index(
    const std::filesystem::path& path,
    const std::vector<std::filesystem::path>& modules,
    const std::optional<std::string>& goal, const Shapes& shapes,
    const std::optional<std::filesystem::path>& override_path,
    std::optional<KernelEmitter> emitter, bool cost_breakdown,
    bool strict_selection) {
  ScheduleIndex index(path);
  const auto paths = modules.empty() ? index.modules() : modules;
  if (paths.empty()) {
    throw std::invalid_argument("supply the package's TISA modules");
  }
  SchedulePackage package(paths);
  register_package(index, package);

  BuildResult result;
  result.schedule_count = package.schedules.size();
  if (!goal) {
    index.save();
    return result;
  }

  const auto goal_id = resolve_goal(package, *goal);
  const auto& registered = package.goals.at(goal_id);
  auto& specification = *registered.source;
  const auto override = override_path
                            ? std::optional(load_hardware(*override_path))
                            : std::nullopt;
  const auto* hardware = choose_hardware(registered, override);
  if (!hardware) {
    for (const auto& [_, schedule] : package.schedules) {
      if (schedule.goal != goal_id || !schedule.target) continue;
      if (hardware &&
          !std::filesystem::equivalent(hardware->path(), schedule.target->path())) {
        throw std::invalid_argument(
            "schedules use different hardware profiles; pass --hardware");
      }
      hardware = &*schedule.target;
    }
  }
  if (!hardware) {
    throw std::invalid_argument(
        "--select requires a goal hardware target or --hardware");
  }
  auto* tree = specification.file->goal();
  try {
    check_goal_requirements(tree, shapes);
  } catch (const IneligibleSchedule& error) {
    if (!strict_selection) throw;
    result.candidates.push_back(goal_id + " skipped: " + error.what());
    index.save();
    return result;
  }
  const auto policy = prepare_goal_policy(tree, shapes, true);

  const auto profile_target =
      std::filesystem::canonical(hardware->binding().isa_path);
  const CostKey cost_key{kCostVersion,
                         index.intern_hardware(hardware->path(), profile_target,
                                               hardware->source())};
  const auto goal_snapshot = snapshot_goal(index, specification);
  std::map<std::filesystem::path, LoadedIsa> loaded;

  for (const auto& [id, schedule] : package.schedules) {
    if (schedule.goal != goal_id) continue;
    try {
      check_schedule_requirements(schedule.tree, shapes);
      const auto& binding = schedule.isa;
      if (schedule_isa_identity(binding.path) != profile_target) {
        throw std::invalid_argument("ISA differs from the hardware profile");
      }
      auto found = loaded.find(binding.path);
      if (found == loaded.end()) {
        ProgramSources sources;
        auto isa = load_program(binding.path, &sources);
        found =
            loaded
                .emplace(binding.path,
                         LoadedIsa{std::move(isa), index.intern_isa(sources),
                                   std::nullopt, std::nullopt})
                .first;
      }
      check_isa_name(found->second.parsed, binding.name);
      check_isa_name(found->second.parsed, hardware->binding().isa_name);
      const auto snapshot = index.intern_schedule(schedule.source->spellings(
          schedule.tree->getStart(), schedule.tree->getStop()));
      const auto cost = evaluate_candidate(
          index.evaluation(id, {kProofVersion, shapes, goal_snapshot, snapshot,
                                found->second.snapshot}),
          cost_key, schedule, tree, found->second, shapes, *hardware, result);
      policy.check(cost.cycles, cost.hardware);
      // The ordered schedule IDs break ties and pick the first feasible
      // implementation when the goal has no objective.
      if (!result.selected ||
          (policy.objective && cost.cycles < result.cycles)) {
        if (emitter) {
          auto& isa = found->second;
          if (!isa.validated) isa.validated = validate(isa.parsed);
          result.kernel = emit_verified_kernel(*emitter, tree, schedule.tree,
                                               *isa.validated, shapes);
        }
        result.selected = id;
        result.cycles = cost.cycles;
      }
      result.candidates.push_back(id + " = " + cost.cycles.str() + " cycles");
      if (cost.memory) {
        result.candidates.push_back(
            "  host traffic " + cost.memory->host_bytes.str() +
            " B, peak scratchpad " + cost.memory->peak_scratchpad_bytes.str() +
            " B, peak accumulator " +
            cost.memory->peak_accumulator_bytes.str() + " B");
      }
    } catch (const IneligibleSchedule& error) {
      result.candidates.push_back(id + " skipped: " + error.what());
    } catch (const std::invalid_argument& error) {
      if (strict_selection) {
        throw std::invalid_argument(id + ": " + error.what());
      }
      result.candidates.push_back(id + " skipped: " + error.what());
    }
  }
  if (cost_breakdown && result.selected) {
    const auto& schedule = package.schedules.at(*result.selected);
    auto& isa = loaded.at(schedule.isa.path);
    if (!isa.validated) isa.validated = validate(isa.parsed);
    if (!isa.profile) {
      isa.profile = hardware->resolve_profile(schedule.isa.path,
                                              isa.validated->program());
    }
    const auto prepared =
        prepare_schedule(tree, schedule.tree, *isa.validated, shapes);
    result.selected_cost = estimate_cost(*isa.profile, prepared.steps);
  }
  index.save();
  return result;
}

}  // namespace tisa::schedule
