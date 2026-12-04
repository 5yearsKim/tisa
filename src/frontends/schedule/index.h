#ifndef TISA_FRONTENDS_SCHEDULE_INDEX_H_
#define TISA_FRONTENDS_SCHEDULE_INDEX_H_

#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "src/frontends/schedule/cost.h"
#include "src/integer.h"

namespace tisa::schedule {

struct GoalRegistration {
  std::string id;
  std::optional<std::pair<std::string, std::filesystem::path>> hardware;
};

struct ScheduleRegistration {
  std::string id;
  std::string goal;
  std::filesystem::path module;
  std::string name;
  std::filesystem::path isa;
};

struct ProofKey {
  std::string version;
  std::map<std::string, std::size_t> shape;
  std::size_t goal, schedule, isa;
};

struct CostKey {
  std::string version;
  std::size_t profile;
};

struct CachedCost {
  std::string hardware;
  Integer cycles;
  std::optional<MemoryCost> memory;
};

// The index is both a build artifact and a local cache. Hold the lock while
// updating it so simultaneous builds can reuse each other's evaluations.
class ScheduleIndex {
 public:
  explicit ScheduleIndex(const std::filesystem::path& path);
  ~ScheduleIndex();
  ScheduleIndex(const ScheduleIndex&) = delete;
  ScheduleIndex& operator=(const ScheduleIndex&) = delete;

  std::vector<std::filesystem::path> modules() const;
  void replace_registrations(
      const std::set<std::filesystem::path>& modules,
      const std::vector<GoalRegistration>& goals,
      const std::vector<ScheduleRegistration>& schedules);

  std::size_t intern_goal(const std::vector<std::vector<std::string>>& tokens);
  std::size_t intern_schedule(const std::vector<std::string>& tokens);
  std::size_t intern_isa(
      const std::vector<std::pair<std::string, std::string>>& sources);
  std::size_t intern_hardware(const std::filesystem::path& path,
                              const std::filesystem::path& isa,
                              const std::string& source);

  class Evaluation {
   public:
    bool is_verified() const;
    void record_proof();
    std::optional<CachedCost> find_cost(const CostKey& key) const;
    void record_cost(const CostKey& key, const CachedCost& cost);

   private:
    friend class ScheduleIndex;
    Evaluation(ScheduleIndex& index, std::string schedule,
               std::size_t position);

    ScheduleIndex& index_;
    std::string schedule_;
    std::size_t position_;
  };

  Evaluation evaluation(const std::string& schedule, const ProofKey& key);
  void save() const;

 private:
  struct Data;
  std::filesystem::path path_;
  int lock_ = -1;
  std::unique_ptr<Data> data_;
};

}  // namespace tisa::schedule

#endif  // TISA_FRONTENDS_SCHEDULE_INDEX_H_
