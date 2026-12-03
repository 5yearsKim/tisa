#ifndef TISA_FRONTENDS_SCHEDULE_SOURCE_H_
#define TISA_FRONTENDS_SCHEDULE_SOURCE_H_

#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "src/frontends/schedule/hardware.h"
#include "src/frontends/schedule/parse_support.h"

// Include after Boost, since ANTLR undefines EOF.
#include "src/frontends/schedule/ScheduleLexer.h"
#include "src/frontends/schedule/ScheduleParser.h"

namespace tisa::schedule {

// Owns the parser and its tokens for as long as declarations are in use.
class ScheduleSource {
 public:
  explicit ScheduleSource(const std::string& source);

  struct Edit {
    std::size_t begin, end;
    std::string replacement;
  };
  std::string contents();
  std::string text(std::size_t begin, std::size_t end);
  std::string apply(std::vector<Edit> edits);
  const antlr4::Token* previous_token(const antlr4::Token* token);
  std::string declaration(antlr4::ParserRuleContext* declaration);
  std::vector<std::string> spellings(const antlr4::Token* first,
                                     const antlr4::Token* last);

  ScheduleParser::FileContext* file;

 private:
  SyntaxErrors errors_;
  antlr4::ANTLRInputStream input_;
  ScheduleLexer lexer_;
  antlr4::CommonTokenStream tokens_;
  ScheduleParser parser_;
};

struct RegisteredGoal {
  ScheduleSource* source;
  std::optional<HardwareSource> target;
};

struct IsaBinding {
  std::string name;
  std::filesystem::path path;
};

struct RegisteredSchedule {
  std::string goal;
  std::filesystem::path module;
  IsaBinding isa;
  ScheduleSource* source;
  ScheduleParser::ScheduleContext* tree;
  std::optional<HardwareSource> target;
};

class SchedulePackage {
 public:
  explicit SchedulePackage(const std::vector<std::filesystem::path>& modules);

  std::set<std::filesystem::path> entries;
  std::map<std::string, RegisteredGoal> goals;
  std::map<std::string, RegisteredSchedule> schedules;

 private:
  ScheduleSource& load_module(const std::filesystem::path& path);
  void register_module(const std::filesystem::path& path);

  std::map<std::filesystem::path, std::unique_ptr<ScheduleSource>> sources_;
};

HardwareSource load_hardware(const std::filesystem::path& path);
const HardwareSource* choose_hardware(
    const RegisteredGoal& goal, const std::optional<HardwareSource>& override);
std::string resolve_goal(const SchedulePackage& package,
                         const std::string& key);

}  // namespace tisa::schedule

#endif  // TISA_FRONTENDS_SCHEDULE_SOURCE_H_
