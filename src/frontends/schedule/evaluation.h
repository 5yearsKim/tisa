#ifndef TISA_FRONTENDS_SCHEDULE_EVALUATION_H_
#define TISA_FRONTENDS_SCHEDULE_EVALUATION_H_

#include <map>
#include <optional>
#include <string>
#include <vector>

#include "src/core/command.h"
#include "src/isa/semantics.h"
#include "src/verification/verify.h"

// Include after Boost, since ANTLR undefines EOF.
#include "src/frontends/schedule/ScheduleParser.h"

namespace tisa::schedule {

using Shapes = std::map<std::string, std::size_t>;

// For each execution of a loop, record the step indices at the start of each
// iteration and one past the end of the last iteration.
struct ExpansionTrace {
  std::map<const ScheduleParser::LoopContext*,
           std::vector<std::vector<std::size_t>>>
      loop_runs;
  std::vector<const ScheduleParser::InvocationContext*> calls;
};

struct PreparedSchedule {
  verification::Goal goal;
  std::vector<core::InstructionStep> steps;
  std::vector<const antlr4::Token*> sites;
  std::vector<verification::Clobber> clobbers;
  std::optional<ExpansionTrace> trace;
};

struct GoalPolicy {
  std::optional<std::string> objective;
  std::vector<std::pair<ScheduleParser::ConstraintContext*, Integer>> bounds;

  void check(const Integer& cycles, const std::string& hardware) const;
};

void check_goal_requirements(ScheduleParser::GoalContext* goal,
                             const Shapes& shapes);
GoalPolicy prepare_goal_policy(ScheduleParser::GoalContext* goal,
                               const Shapes& shapes, bool has_hardware);
void check_schedule_requirements(ScheduleParser::ScheduleContext* schedule,
                                 const Shapes& shapes);
void check_isa_name(const Program& program, const std::string& expected);
PreparedSchedule prepare_schedule(
    ScheduleParser::GoalContext* goal,
    ScheduleParser::ScheduleContext* schedule, const ValidatedProgram& isa,
    const Shapes& shapes, bool trace = false,
    std::vector<codegen::Command>* commands = nullptr);
verification::VerificationResult prove_schedule(
    const ValidatedProgram& isa, const PreparedSchedule& prepared);
void require_verified(const verification::VerificationResult& result,
                      const PreparedSchedule& prepared,
                      const antlr4::Token* schedule);

// The caller must have proved this schedule at the same shape.
std::string emit_verified_gemmini(
    ScheduleParser::GoalContext* goal, ScheduleParser::ScheduleContext* schedule,
    const ValidatedProgram& isa, const Shapes& shapes);

}  // namespace tisa::schedule

#endif  // TISA_FRONTENDS_SCHEDULE_EVALUATION_H_
