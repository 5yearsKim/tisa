#include "src/frontends/schedule/source.h"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace tisa::schedule {

ScheduleSource::ScheduleSource(const std::string& source)
    : input_(source), lexer_(&input_), tokens_(&lexer_), parser_(&tokens_) {
  lexer_.removeErrorListeners();
  lexer_.addErrorListener(&errors_);
  parser_.removeErrorListeners();
  parser_.addErrorListener(&errors_);
  file = parser_.file();
}

std::string ScheduleSource::contents() { return text(0, input_.size()); }

std::string ScheduleSource::text(std::size_t begin, std::size_t end) {
  if (begin == end) return {};
  return input_.getText(antlr4::misc::Interval(begin, end - 1));
}

std::string ScheduleSource::apply(std::vector<Edit> edits) {
  std::sort(edits.begin(), edits.end(),
            [](const Edit& a, const Edit& b) { return a.begin < b.begin; });
  std::string result;
  std::size_t begin = 0;
  for (const auto& edit : edits) {
    result += text(begin, edit.begin) + edit.replacement;
    begin = edit.end;
  }
  return result + text(begin, input_.size());
}

const antlr4::Token* ScheduleSource::previous_token(
    const antlr4::Token* token) {
  return tokens_.get(token->getTokenIndex() - 1);
}

std::string ScheduleSource::declaration(
    antlr4::ParserRuleContext* declaration) {
  return text(declaration->getStart()->getStartIndex(),
              declaration->getStop()->getStopIndex() + 1);
}

std::vector<std::string> ScheduleSource::spellings(const antlr4::Token* first,
                                                   const antlr4::Token* last) {
  std::vector<std::string> result;
  for (std::size_t i = first->getTokenIndex(); i <= last->getTokenIndex();
       ++i) {
    result.push_back(tokens_.get(i)->getText());
  }
  return result;
}

namespace {

std::string read_source(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    throw std::invalid_argument("cannot open '" + path.string() + "'");
  }
  file.exceptions(std::ios::badbit);
  return {std::istreambuf_iterator<char>(file),
          std::istreambuf_iterator<char>()};
}

std::filesystem::path import_path(const std::filesystem::path& module,
                                  const antlr4::Token* path) {
  const auto quoted = path->getText();
  return module.parent_path() / quoted.substr(1, quoted.size() - 2);
}

RegisteredGoal resolve_goal_target(ScheduleSource& source,
                                   const std::filesystem::path& module) {
  auto* goal = source.file->goal();
  RegisteredGoal result{&source, std::nullopt};
  std::set<std::string> names;
  for (auto* import : source.file->hardwareImport()) {
    const auto name = import->name->getText();
    if (!names.insert(name).second)
      fail(import->name, "duplicate hardware import '" + name + "'");
    if (!goal->target || goal->target->getText() != name) continue;
    result.target.emplace(
        load_hardware(import_path(module, import->PATH()->getSymbol())));
    if (result.target->binding().name != name)
      fail(import->name, "hardware file declares '" +
                             result.target->binding().name + "', expected '" +
                             name + "'");
  }
  if (goal->target && !result.target)
    fail(goal->target, "unknown hardware '" + goal->target->getText() + "'");
  return result;
}

IsaBinding resolve_schedule_isa(ScheduleSource& source,
                                const std::filesystem::path& module,
                                ScheduleParser::ScheduleContext* schedule,
                                const RegisteredGoal& goal) {
  std::map<std::string, std::filesystem::path> imports;
  for (auto* import : source.file->isaImport()) {
    const auto name = import->name->getText();
    if (!imports.emplace(name, import_path(module, import->PATH()->getSymbol()))
             .second)
      fail(import->name, "duplicate ISA import '" + name + "'");
  }
  if (schedule->target) {
    const auto name = schedule->target->getText();
    if (const auto it = imports.find(name); it != imports.end())
      return {name, it->second};
    if (!goal.target || goal.target->binding().isa_name != name)
      fail(schedule->target, "unknown ISA '" + name + "'");
  }
  if (goal.target)
    return {goal.target->binding().isa_name, goal.target->binding().isa_path};
  if (imports.size() == 1)
    return {imports.begin()->first, imports.begin()->second};
  fail(schedule->name,
       imports.empty()
           ? "schedule needs a hardware target on its goal or an ISA import"
           : "ambiguous schedule ISA: specify 'uses ISA'");
}

std::optional<HardwareSource> resolve_schedule_target(
    ScheduleSource& source, const std::filesystem::path& module,
    ScheduleParser::ScheduleContext* schedule) {
  if (!schedule->target) return std::nullopt;
  for (auto* import : source.file->hardwareImport()) {
    if (import->name->getText() != schedule->target->getText()) continue;
    auto hardware = load_hardware(import_path(module, import->PATH()->getSymbol()));
    if (hardware.binding().name != import->name->getText()) {
      fail(import->name, "hardware file declares '" + hardware.binding().name +
                             "', expected '" + import->name->getText() + "'");
    }
    return hardware;
  }
  return std::nullopt;
}

}  // namespace

HardwareSource load_hardware(const std::filesystem::path& path) {
  return HardwareSource(path, read_source(path));
}

const HardwareSource* choose_hardware(
    const RegisteredGoal& goal, const std::optional<HardwareSource>& override) {
  if (override && goal.target) {
    std::error_code ec;
    if (!std::filesystem::equivalent(override->binding().isa_path,
                                     goal.target->binding().isa_path, ec) ||
        override->binding().isa_name != goal.target->binding().isa_name)
      throw std::invalid_argument(
          "hardware override must implement the goal target's ISA");
  }
  if (override) return &*override;
  return goal.target ? &*goal.target : nullptr;
}

SchedulePackage::SchedulePackage(
    const std::vector<std::filesystem::path>& modules) {
  for (const auto& path : modules) {
    const auto identity = std::filesystem::canonical(path);
    if (entries.insert(identity).second) register_module(identity);
  }
}

ScheduleSource& SchedulePackage::load_module(
    const std::filesystem::path& path) {
  const auto found = sources_.find(path);
  if (found != sources_.end()) return *found->second;
  try {
    auto parsed = std::make_unique<ScheduleSource>(read_source(path));
    if (auto* goal = parsed->file->goal()) {
      goals.emplace(path.string() + "#" + goal->name->getText(),
                    resolve_goal_target(*parsed, path));
    }
    return *sources_.emplace(path, std::move(parsed)).first->second;
  } catch (const std::invalid_argument& error) {
    throw std::invalid_argument(path.string() + ": " + error.what());
  }
}

void SchedulePackage::register_module(const std::filesystem::path& path) {
  auto& source = load_module(path);
  const auto goal_imports = source.file->goalImport();
  if (goal_imports.size() > 1 ||
      (source.file->goal() && !goal_imports.empty())) {
    throw std::invalid_argument(path.string() + ": expected at most one goal");
  }
  std::string goal_id;
  std::string goal_name;
  if (auto* goal = source.file->goal()) {
    goal_name = goal->name->getText();
    goal_id = path.string() + "#" + goal_name;
  } else if (!goal_imports.empty()) {
    auto* import = goal_imports.front();
    const auto goal_path = std::filesystem::canonical(
        import_path(path, import->PATH()->getSymbol()));
    goal_name = import->name->getText();
    goal_id = goal_path.string() + "#" + goal_name;
    load_module(goal_path);
    if (!goals.count(goal_id)) {
      fail(import->name,
           "goal '" + goal_name + "' is absent from " + goal_path.string());
    }
  }

  for (auto* schedule : source.file->schedule()) {
    if (goal_id.empty() || schedule->specification->getText() != goal_name) {
      fail(schedule->specification,
           "unknown goal '" + schedule->specification->getText() + "'");
    }
    auto target = resolve_schedule_target(source, path, schedule);
    const auto isa = target
                         ? IsaBinding{target->binding().isa_name,
                                      target->binding().isa_path}
                         : resolve_schedule_isa(source, path, schedule,
                                                goals.at(goal_id));
    const auto name = schedule->name->getText();
    if (!schedules
             .emplace(path.string() + "#" + name,
                      RegisteredSchedule{goal_id, path, isa, &source, schedule,
                                         std::move(target)})
             .second) {
      fail(schedule->name, "duplicate schedule '" + name + "'");
    }
  }
}

std::string resolve_goal(const SchedulePackage& package,
                         const std::string& key) {
  if (const auto sep = key.rfind('#'); sep != std::string::npos) {
    const auto path = std::filesystem::canonical(key.substr(0, sep));
    const auto id = path.string() + key.substr(sep);
    if (package.goals.count(id)) return id;
  } else {
    std::string id;
    for (const auto& [candidate, goal] : package.goals) {
      if (goal.source->file->goal()->name->getText() != key) continue;
      if (!id.empty()) {
        throw std::invalid_argument("ambiguous goal '" + key +
                                    "' (use MODULE#NAME)");
      }
      id = candidate;
    }
    if (!id.empty()) return id;
  }
  throw std::invalid_argument("unknown goal '" + key + "'");
}

}  // namespace tisa::schedule
