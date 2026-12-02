#include "src/frontends/schedule/optimize.h"

#include <algorithm>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace tisa::schedule {
namespace {

using Loop = ScheduleParser::LoopContext;
using Invocation = ScheduleParser::InvocationContext;

using ShapeExpressions = std::map<std::string, std::string>;

std::string substitute(antlr4::tree::ParseTree* tree,
                       const ShapeExpressions& names) {
  if (auto* atom = dynamic_cast<ScheduleParser::ScalarAtomContext*>(tree);
      atom && atom->name) {
    const auto found = names.find(atom->name->getText());
    if (found != names.end()) return "(" + found->second + ")";
  }
  if (tree->children.empty()) return tree->getText();
  std::string expression;
  for (auto* child : tree->children) expression += substitute(child, names);
  return expression;
}

struct Hoist {
  const antlr4::Token* loop;
  const antlr4::Token* iterator;
  Invocation* call;
  std::string instruction;
};

using Calls = std::set<const Invocation*>;

Calls find_repeated_transfers(const PreparedSchedule& prepared,
                              const Loop* loop) {
  const auto found = prepared.trace->loop_runs.find(loop);
  if (found == prepared.trace->loop_runs.end()) return {};
  Calls repeated;
  bool first_run = true;
  for (const auto& boundaries : found->second) {
    // Avoid speculating across zero-trip loops and rewriting single trips.
    if (boundaries.size() < 3) return {};
    using Operands = std::vector<Integer>;
    std::map<const Invocation*, const Operands*> first_iteration;
    for (std::size_t j = boundaries[0]; j < boundaries[1]; ++j) {
      const auto* call = prepared.trace->calls[j];
      if (!first_run && !repeated.count(call)) continue;
      const auto copy = find_view_copy(prepared.steps[j].instruction);
      if (copy && copy->source.storage != copy->destination.storage) {
        const auto [entry, inserted] =
            first_iteration.emplace(call, &prepared.steps[j].operands);
        if (!inserted) entry->second = nullptr;
      }
    }
    Calls confirmed;
    for (std::size_t i = 1; i + 1 < boundaries.size(); ++i) {
      confirmed.clear();
      for (std::size_t j = boundaries[i]; j < boundaries[i + 1]; ++j) {
        const auto* call = prepared.trace->calls[j];
        const auto match = first_iteration.find(call);
        if (match == first_iteration.end()) continue;
        if (!match->second || *match->second != prepared.steps[j].operands ||
            !confirmed.insert(call).second) {
          first_iteration.erase(match);
          confirmed.erase(call);
        }
      }
      for (auto it = first_iteration.begin(); it != first_iteration.end();) {
        if (!confirmed.count(it->first)) {
          it = first_iteration.erase(it);
        } else {
          ++it;
        }
      }
      if (first_iteration.empty()) return {};
    }
    repeated = std::move(confirmed);
    first_run = false;
  }
  return repeated;
}

void collect_hoists(Loop* target, Loop* body, ShapeExpressions names,
                    const Calls& repeated, std::vector<Hoist>& hoists) {
  // The first execution supplies the expressions at the new location.
  // Trace matching checks that subsequent iterations use the same operands.
  names.emplace(body->iterator->getText(), substitute(body->begin, names));
  for (auto* statement : body->statement()) {
    if (auto* local = statement->local()) {
      auto* value =
          local->tileRef() ? local->tileRef()->slot : local->scalarExpr();
      names.emplace(local->name->getText(), substitute(value, names));
    } else if (auto* child = statement->loop()) {
      collect_hoists(target, child, names, repeated, hoists);
    } else if (auto* call = statement->invocation(); repeated.count(call)) {
      std::string instruction = ">> " + call->name->getText() + "(";
      for (std::size_t i = 0; i < call->args.size(); ++i) {
        if (i) instruction += ", ";
        instruction += substitute(call->args[i], names);
      }
      hoists.push_back(
          {target->getStart(), target->iterator, call, instruction + ")"});
    }
  }
}

void find_hoists(const PreparedSchedule& prepared, Loop* loop,
                 std::vector<Hoist>& hoists) {
  const auto repeated = find_repeated_transfers(prepared, loop);
  if (!repeated.empty()) collect_hoists(loop, loop, {}, repeated, hoists);
  for (auto* statement : loop->statement()) {
    if (auto* child = statement->loop()) find_hoists(prepared, child, hoists);
  }
}

std::string apply_hoist(ScheduleSource& source, const Hoist& hoist) {
  const auto before = hoist.loop->getStartIndex();
  auto begin = hoist.call->getStart()->getStartIndex();
  auto end = hoist.call->getStop()->getStopIndex() + 1;
  const auto column = hoist.call->getStart()->getCharPositionInLine();
  const auto indent = source.text(begin - column, begin);
  if (indent.find_first_not_of(" \t") == std::string::npos &&
      source.text(end, end + 1) == "\n") {
    begin -= column;
    ++end;
  }
  return source.apply({
      {before, before,
       hoist.instruction + "\n" +
           std::string(hoist.loop->getCharPositionInLine(), ' ')},
      {begin, end, ""},
  });
}

std::string specialize(ScheduleSource& source, const Shapes& shapes) {
  std::vector<ScheduleSource::Edit> edits;
  if (!shapes.empty()) {
    std::string requirement = "\n  requires ";
    for (const auto& [name, size] : shapes) {
      if (requirement.back() != ' ') requirement += " && ";
      requirement += name + " == " + std::to_string(size);
    }
    const auto* body = source.file->schedule(0)->bodyStart;
    const auto offset = body->getStartIndex();
    const auto previous_end = source.previous_token(body)->getStopIndex() + 1;
    const auto gap = source.text(previous_end, offset);
    const auto begin = gap.find_first_not_of(" \t\r\n") == std::string::npos
                           ? previous_end
                           : offset;
    edits.push_back({begin, offset, requirement + "\n"});
  }
  return source.apply(std::move(edits));
}

// Produce a unified diff with one hunk covering the changed source.
std::string source_diff(const std::string& original, const std::string& updated,
                        const std::filesystem::path& file) {
  const auto lines = [](const std::string& source) {
    std::vector<std::string> result;
    std::istringstream stream(source);
    for (std::string line; std::getline(stream, line);) {
      if (!stream.eof()) line += '\n';
      result.push_back(std::move(line));
    }
    return result;
  };
  const auto before = lines(original);
  const auto after = lines(updated);
  const std::size_t prefix =
      std::mismatch(before.begin(), before.end(), after.begin(), after.end())
          .first -
      before.begin();
  const auto suffix = std::mismatch(before.rbegin(), before.rend() - prefix,
                                    after.rbegin(), after.rend() - prefix)
                          .first -
                      before.rbegin();
  const std::size_t start = prefix > 2 ? prefix - 2 : 0;
  const std::size_t context = std::min<std::size_t>(2, suffix);
  const std::size_t old_end = before.size() - suffix;
  const std::size_t new_end = after.size() - suffix;
  std::ostringstream diff;
  diff << "--- " << file.string() << "\n+++ " << file.string() << "\n@@ -"
       << start + 1 << "," << old_end + context - start << " +" << start + 1
       << "," << new_end + context - start << " @@\n";
  auto emit = [&](char marker, const std::string& line) {
    diff << marker << line;
    if (line.back() != '\n') diff << "\n\\ No newline at end of file\n";
  };
  for (std::size_t i = start; i < prefix; ++i) emit(' ', before[i]);
  const auto old_limit = old_end + context;
  const auto new_limit = new_end + context;
  auto old_line = prefix;
  auto new_line = prefix;
  while (old_line < old_limit && new_line < new_limit) {
    if (before[old_line] == after[new_line]) {
      emit(' ', before[old_line++]);
      ++new_line;
      continue;
    }
    // Rejoin nearby matching lines so inserts and deletes stay readable.
    std::size_t removed = 1;
    std::size_t added = 1;
    bool matched = false;
    for (std::size_t distance = 1; distance <= 8 && !matched; ++distance) {
      for (std::size_t skip = 0; skip <= distance; ++skip) {
        const auto old_match = old_line + skip;
        const auto new_match = new_line + distance - skip;
        if (old_match < old_limit && new_match < new_limit &&
            before[old_match] == after[new_match]) {
          removed = skip;
          added = distance - skip;
          matched = true;
          break;
        }
      }
    }
    for (std::size_t i = 0; i < removed; ++i) emit('-', before[old_line++]);
    for (std::size_t i = 0; i < added; ++i) emit('+', after[new_line++]);
  }
  while (old_line < old_limit) emit('-', before[old_line++]);
  while (new_line < new_limit) emit('+', after[new_line++]);
  return diff.str();
}

std::string import_statement(const std::string& kind, const std::string& name,
                             const std::filesystem::path& file) {
  const auto path = std::filesystem::absolute(file).string();
  if (path.find_first_of("\"\n\r") != std::string::npos)
    throw std::invalid_argument("cannot write import path as TISA: " + path);
  return "import " + kind + " " + name + " from \"" + path + "\"\n";
}

// Emit the effective target so the generated file works from any directory,
// including when a command-line profile supplied the target.
std::string standalone_schedule(ScheduleSource& specification,
                                ScheduleSource& implementation,
                                ScheduleParser::ScheduleContext* schedule,
                                const IsaBinding& isa,
                                const HardwareBinding& hardware,
                                const std::filesystem::path& profile_path,
                                const Shapes& shapes) {
  auto* goal = specification.file->goal();
  auto imports = import_statement("hardware", hardware.name, profile_path);
  if (schedule->target && isa.name != hardware.isa_name)
    imports += import_statement("isa", isa.name, isa.path);
  // Slice the source with ANTLR character offsets, including for Unicode input.
  const auto* after = goal->target ? goal->target : goal->output->getStop();
  const auto before =
      goal->target ? goal->target->getStartIndex() : after->getStopIndex() + 1;
  auto declaration =
      specification.text(goal->getStart()->getStartIndex(), before);
  if (!goal->target) declaration += " on ";
  declaration +=
      hardware.name + specification.text(after->getStopIndex() + 1,
                                         goal->getStop()->getStopIndex() + 1);
  ScheduleSource emit(imports + "\n" + declaration + "\n\n" +
                      implementation.declaration(schedule) + "\n");
  return specialize(emit, shapes);
}

}  // namespace

ScheduleRewrite optimize_schedule(
    const std::filesystem::path& path, const RegisteredSchedule& implementation,
    const RegisteredGoal& goal, const ValidatedProgram& isa,
    const HardwareProfile& profile, const HardwareBinding& hardware,
    const Shapes& shapes, const GoalPolicy& policy, PreparedSchedule prepared,
    CostEstimate initial) {
  auto* specification = goal.source->file->goal();
  ScheduleRewrite outcome{std::move(initial), {}, {}, {}};
  const auto satisfies_constraints = [&](const CostEstimate& cost) {
    try {
      policy.check(cost.cycles, cost.hardware);
      return true;
    } catch (const std::invalid_argument&) {
      return false;
    }
  };

  // Keep the original parse tree alive for goal diagnostics and constraints.
  auto* current = implementation.source;
  const auto source = current->contents();
  std::unique_ptr<ScheduleSource> rewritten;
  auto current_cost = outcome.cost;
  bool found_feasible = satisfies_constraints(current_cost);
  std::string best_source = source;
  std::vector<std::string> applied;
  std::size_t remaining_candidates = 32;
  while (remaining_candidates) {
    std::vector<Hoist> hoists;
    for (auto* item : current->file->schedule(0)->item()) {
      if (auto* statement = item->statement(); statement && statement->loop()) {
        find_hoists(prepared, statement->loop(), hoists);
      }
    }

    std::unique_ptr<ScheduleSource> next;
    std::optional<PreparedSchedule> next_prepared;
    CostEstimate next_cost = current_cost;
    std::string next_edit;
    for (const auto& hoist : hoists) {
      if (!remaining_candidates) break;
      --remaining_candidates;
      const auto candidate_source = apply_hoist(*current, hoist);
      auto candidate = std::make_unique<ScheduleSource>(candidate_source);
      auto trial = prepare_schedule(specification, candidate->file->schedule(0),
                                    isa, shapes, true);
      const auto verified = prove_schedule(isa, trial);
      if (verified.status != verification::VerificationStatus::kVerified)
        continue;

      const auto cost = estimate_cost(profile, trial.steps);
      if (cost.cycles >= current_cost.cycles) continue;
      const auto edit = "Hoist " + hoist.call->name->getText() +
                        " before loop " + hoist.iterator->getText() +
                        " (same operands on every iteration)";
      if (satisfies_constraints(cost) &&
          (!found_feasible || cost.cycles < outcome.cost.cycles)) {
        found_feasible = true;
        outcome.cost = cost;
        best_source = candidate_source;
        outcome.rewrites = applied;
        outcome.rewrites.push_back(edit);
      }
      if (cost.cycles < next_cost.cycles) {
        next_cost = cost;
        next_edit = edit;
        next = std::move(candidate);
        next_prepared = std::move(trial);
      }
    }
    if (!next) break;
    applied.push_back(std::move(next_edit));
    current_cost = std::move(next_cost);
    prepared = std::move(*next_prepared);
    rewritten = std::move(next);
    current = rewritten.get();
  }
  if (!found_feasible) {
    policy.check(current_cost.cycles, current_cost.hardware);
  }

  ScheduleSource best(best_source);
  const Shapes no_specialization;
  const auto& guard = outcome.rewrites.empty() ? no_specialization : shapes;
  outcome.source =
      standalone_schedule(*goal.source, best, best.file->schedule(0),
                          implementation.isa, hardware, profile.path, guard);
  if (!outcome.rewrites.empty()) {
    outcome.diff = source_diff(source, specialize(best, guard), path);
  }
  return outcome;
}

}  // namespace tisa::schedule
