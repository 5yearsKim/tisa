#ifndef TISA_FRONTENDS_SCHEDULE_EMIT_H_
#define TISA_FRONTENDS_SCHEDULE_EMIT_H_

#include "src/frontends/schedule/check.h"
#include "src/frontends/schedule/evaluation.h"

namespace tisa::schedule {

// The caller must have proved this schedule at the same shape.
KernelArtifact emit_verified_kernel(
    KernelEmitter emitter, ScheduleParser::GoalContext* goal,
    ScheduleParser::ScheduleContext* schedule, const ValidatedProgram& isa,
    const Shapes& shapes);

}  // namespace tisa::schedule

#endif  // TISA_FRONTENDS_SCHEDULE_EMIT_H_
