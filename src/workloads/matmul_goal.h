#ifndef TISA_WORKLOADS_MATMUL_GOAL_H_
#define TISA_WORKLOADS_MATMUL_GOAL_H_

#include "src/synthesis/synthesize.h"

namespace tisa::codegen {

// Binds a signed i8 matmul with an i32 result to resident tiles.
SynthesisGoal make_matmul_goal(TensorBinding lhs, TensorBinding rhs,
                               TensorBinding output, bool accumulate);

}  // namespace tisa::codegen

#endif  // TISA_WORKLOADS_MATMUL_GOAL_H_
