#ifndef TISA_FRONTENDS_SCHEDULE_OPTIMIZE_H_
#define TISA_FRONTENDS_SCHEDULE_OPTIMIZE_H_

#include "src/frontends/schedule/evaluation.h"
#include "src/frontends/schedule/source.h"

namespace tisa::schedule {

struct ScheduleRewrite {
  CostEstimate cost;
  std::string source;
  std::string diff;
  std::vector<std::string> rewrites;
};

ScheduleRewrite optimize_schedule(
    const std::filesystem::path& path, const RegisteredSchedule& implementation,
    const RegisteredGoal& goal, const ValidatedProgram& isa,
    const HardwareProfile& profile, const HardwareBinding& hardware,
    const Shapes& shapes, const GoalPolicy& policy, PreparedSchedule prepared,
    CostEstimate cost);

}  // namespace tisa::schedule

#endif  // TISA_FRONTENDS_SCHEDULE_OPTIMIZE_H_
