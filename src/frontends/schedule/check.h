#ifndef TISA_FRONTENDS_SCHEDULE_CHECK_H_
#define TISA_FRONTENDS_SCHEDULE_CHECK_H_

#include <cstddef>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "src/frontends/schedule/cost.h"

namespace tisa::schedule {

struct CheckResult {
  std::string schedule;
  std::optional<CostEstimate> cost;
  std::optional<std::string> objective = std::nullopt;
};

CheckResult check_file(const std::filesystem::path& path,
                       const std::map<std::string, std::size_t>& shapes,
                       const std::optional<std::filesystem::path>& hardware);

enum class KernelEmitter { kGemmini, kSample };

struct KernelArtifact {
  std::string format;
  std::string source;
};

// Verifies a concrete schedule and emits a callable kernel.
KernelArtifact emit_kernel_file(
    const std::filesystem::path& path,
    const std::map<std::string, std::size_t>& shapes,
    const std::optional<std::filesystem::path>& hardware, KernelEmitter emitter,
    std::optional<CostEstimate>* cost = nullptr);

// Verifies and emits a concrete Gemmini matmul as a callable RV64 function.
std::string emit_gemmini_file(
    const std::filesystem::path& path,
    const std::map<std::string, std::size_t>& shapes,
    const std::optional<std::filesystem::path>& hardware,
    std::optional<CostEstimate>* cost = nullptr);

struct OptimizationResult {
  CheckResult initial;
  CheckResult best;
  std::string source;
  std::string diff;
  std::vector<std::string> rewrites;
};

// Searches for cheaper schedules at the requested shape. The returned source
// is a complete TISA file and can be saved in a different directory.
OptimizationResult optimize_file(
    const std::filesystem::path& path,
    const std::map<std::string, std::size_t>& shapes,
    const std::optional<std::filesystem::path>& hardware);

struct BuildResult {
  std::size_t schedule_count = 0;
  std::size_t proof_hits = 0, proofs_run = 0;
  std::size_t cost_hits = 0, costs_computed = 0;
  std::optional<std::string> selected;
  std::optional<KernelArtifact> kernel;
  Integer cycles = 0;
  std::vector<std::string> candidates;
  std::optional<CostEstimate> selected_cost;
};

// An explicit module list replaces the registrations. Selection can reuse
// the registered module list.
BuildResult build_index(const std::filesystem::path& index,
                        const std::vector<std::filesystem::path>& modules,
                        const std::optional<std::string>& goal,
                        const std::map<std::string, std::size_t>& shapes,
                        const std::optional<std::filesystem::path>& hardware,
                        std::optional<KernelEmitter> emitter = std::nullopt,
                        bool cost_breakdown = false,
                        bool strict_selection = false);

// Returns the schedule name on verification success. Throws on errors,
// counterexamples, and inconclusive checks.
std::string check_file(const std::filesystem::path& path,
                       const std::map<std::string, std::size_t>& shapes = {});

}  // namespace tisa::schedule

#endif  // TISA_FRONTENDS_SCHEDULE_CHECK_H_
