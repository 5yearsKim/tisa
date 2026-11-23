#ifndef TISA_CORE_MATMUL_H_
#define TISA_CORE_MATMUL_H_

#include "src/core/ir.h"

namespace tisa::core {

// The axis on each input that participates in the reduction.
using ContractionAxes = std::array<unsigned, 2>;
Workload SignedMatmul(std::string name, std::array<TensorType, 2> inputs,
                      ContractionAxes axes);
ContractionAxes MatchSignedMatmul(const Workload& workload);

}  // namespace tisa::core

#endif  // TISA_CORE_MATMUL_H_
