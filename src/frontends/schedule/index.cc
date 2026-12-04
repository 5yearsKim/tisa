#include "src/frontends/schedule/index.h"

#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <cerrno>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <system_error>

#include "nlohmann/json.hpp"

namespace tisa::schedule {
namespace {

using Json = nlohmann::json;

constexpr int kIndexVersion = 1;

Integer read_metric(const Json& value) {
  const auto digits =
      value.is_string() ? value.get<std::string>() : value.dump();
  if (digits.empty() ||
      digits.find_first_not_of("0123456789") != std::string::npos) {
    throw std::invalid_argument("invalid cost metric in schedule index");
  }
  return Integer(digits);
}

}  // namespace

struct ScheduleIndex::Data {
  Json json{{"version", kIndexVersion},
            {"modules", Json::array()},
            {"snapshots", Json::array()},
            {"goals", Json::object()},
            {"schedules", Json::object()}};

  std::size_t intern(const Json& snapshot) {
    auto& snapshots = json.at("snapshots");
    for (std::size_t i = 0; i < snapshots.size(); ++i) {
      if (snapshots[i] == snapshot) return i;
    }
    snapshots.push_back(snapshot);
    return snapshots.size() - 1;
  }

  Json& evaluations(const std::string& schedule) {
    return json.at("schedules").at(schedule).at("evaluations");
  }
};

ScheduleIndex::ScheduleIndex(const std::filesystem::path& path)
    : path_(std::filesystem::weakly_canonical(std::filesystem::absolute(path))),
      data_(std::make_unique<Data>()) {
  std::filesystem::create_directories(path_.parent_path());
  auto lock_path = path_;
  lock_path += ".lock";
  lock_ = open(lock_path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0666);
  if (lock_ < 0) {
    throw std::system_error(errno, std::generic_category(), lock_path.string());
  }
  try {
    while (flock(lock_, LOCK_EX) < 0) {
      if (errno != EINTR) {
        throw std::system_error(errno, std::generic_category(),
                                lock_path.string());
      }
    }
    if (std::filesystem::exists(path_)) {
      std::ifstream file(path_);
      file >> data_->json;
      if (data_->json.at("version") != kIndexVersion ||
          !data_->json.at("modules").is_array() ||
          !data_->json.at("snapshots").is_array() ||
          !data_->json.at("goals").is_object() ||
          !data_->json.at("schedules").is_object()) {
        throw std::invalid_argument("unsupported schedule index format");
      }
    }
  } catch (const std::exception& error) {
    close(lock_);
    throw std::invalid_argument(path_.string() + ": " + error.what());
  }
}

ScheduleIndex::~ScheduleIndex() { close(lock_); }

std::vector<std::filesystem::path> ScheduleIndex::modules() const {
  std::vector<std::filesystem::path> paths;
  for (const auto& entry : data_->json.at("modules")) {
    paths.emplace_back(entry.get<std::string>());
  }
  return paths;
}

void ScheduleIndex::replace_registrations(
    const std::set<std::filesystem::path>& modules,
    const std::vector<GoalRegistration>& goals,
    const std::vector<ScheduleRegistration>& schedules) {
  auto& data = data_->json;
  data["modules"] = Json::array();
  for (const auto& path : modules) {
    data["modules"].push_back(path.string());
  }

  auto previous = std::move(data.at("schedules"));
  auto& registrations = data["schedules"] = Json::object();
  auto& goal_schedules = data["goals"] = Json::object();
  auto& targets = data["goal_targets"] = Json::object();
  for (const auto& goal : goals) {
    goal_schedules[goal.id] = Json::array();
    if (goal.hardware) {
      const auto& [name, path] = *goal.hardware;
      targets[goal.id] = {{"name", name}, {"path", path.string()}};
    }
  }
  for (const auto& schedule : schedules) {
    auto evaluations = Json::array();
    if (previous.contains(schedule.id) &&
        previous.at(schedule.id).at("goal") == schedule.goal) {
      evaluations = std::move(previous.at(schedule.id).at("evaluations"));
    }
    registrations[schedule.id] = {{"goal", schedule.goal},
                                  {"module", schedule.module.string()},
                                  {"name", schedule.name},
                                  {"isa", schedule.isa.string()},
                                  {"evaluations", std::move(evaluations)}};
    goal_schedules.at(schedule.goal).push_back(schedule.id);
  }
}

std::size_t ScheduleIndex::intern_goal(
    const std::vector<std::vector<std::string>>& tokens) {
  return data_->intern(tokens);
}

std::size_t ScheduleIndex::intern_schedule(
    const std::vector<std::string>& tokens) {
  return data_->intern(tokens);
}

std::size_t ScheduleIndex::intern_isa(
    const std::vector<std::pair<std::string, std::string>>& sources) {
  return data_->intern(sources);
}

std::size_t ScheduleIndex::intern_hardware(const std::filesystem::path& path,
                                           const std::filesystem::path& isa,
                                           const std::string& source) {
  return data_->intern(Json::array(
      {std::filesystem::absolute(path).string(), isa.string(), source}));
}

ScheduleIndex::Evaluation ScheduleIndex::evaluation(const std::string& schedule,
                                                    const ProofKey& key) {
  auto& evaluations = data_->evaluations(schedule);
  const Json json_key{{"version", key.version},
                      {"shape", key.shape},
                      {"goal", key.goal},
                      {"schedule", key.schedule},
                      {"isa", key.isa}};
  for (std::size_t i = 0; i < evaluations.size(); ++i) {
    if (evaluations[i].at("key") == json_key)
      return Evaluation(*this, schedule, i);
  }
  evaluations.push_back(
      {{"key", json_key}, {"verified", false}, {"costs", Json::array()}});
  return Evaluation(*this, schedule, evaluations.size() - 1);
}

ScheduleIndex::Evaluation::Evaluation(ScheduleIndex& index,
                                      std::string schedule,
                                      std::size_t position)
    : index_(index), schedule_(std::move(schedule)), position_(position) {}

bool ScheduleIndex::Evaluation::is_verified() const {
  return index_.data_->evaluations(schedule_)
      .at(position_)
      .at("verified")
      .get<bool>();
}

void ScheduleIndex::Evaluation::record_proof() {
  index_.data_->evaluations(schedule_).at(position_)["verified"] = true;
}

std::optional<CachedCost> ScheduleIndex::Evaluation::find_cost(
    const CostKey& key) const {
  for (const auto& cost :
       index_.data_->evaluations(schedule_).at(position_).at("costs")) {
    if (cost.at("version") == key.version &&
        cost.at("profile") == key.profile) {
      const auto& metrics = cost.at("metrics");
      CachedCost cached{cost.at("hardware").get<std::string>(),
                        read_metric(metrics.at("cycles")), std::nullopt};
      if (metrics.contains("host_bytes")) {
        cached.memory =
            MemoryCost{read_metric(metrics.at("host_bytes")),
                       read_metric(metrics.at("peak_scratchpad_bytes")),
                       read_metric(metrics.at("peak_accumulator_bytes"))};
      }
      return cached;
    }
  }
  return std::nullopt;
}

void ScheduleIndex::Evaluation::record_cost(const CostKey& key,
                                            const CachedCost& cost) {
  const auto metric = [](const Integer& value) {
    return value <= std::numeric_limits<std::uint64_t>::max()
               ? Json(value.convert_to<std::uint64_t>())
               : Json(value.str());
  };
  Json metrics = {{"cycles", metric(cost.cycles)}};
  if (cost.memory) {
    metrics["host_bytes"] = metric(cost.memory->host_bytes);
    metrics["peak_scratchpad_bytes"] =
        metric(cost.memory->peak_scratchpad_bytes);
    metrics["peak_accumulator_bytes"] =
        metric(cost.memory->peak_accumulator_bytes);
  }
  index_.data_->evaluations(schedule_).at(position_).at("costs").push_back(
      {{"version", key.version},
       {"profile", key.profile},
       {"hardware", cost.hardware},
       {"metrics", std::move(metrics)}});
}

void ScheduleIndex::save() const {
  const auto contents = data_->json.dump(2) + '\n';
  {
    std::ifstream existing(path_);
    if (existing) {
      const std::string previous((std::istreambuf_iterator<char>(existing)),
                                 std::istreambuf_iterator<char>());
      if (contents == previous) return;
    }
  }
  auto temporary = path_.string() + ".XXXXXX";
  const int fd = mkstemp(temporary.data());
  if (fd < 0) {
    throw std::system_error(errno, std::generic_category(), path_.string());
  }
  close(fd);
  try {
    std::ofstream file(temporary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file << contents;
    file.close();
    std::filesystem::rename(temporary, path_);
  } catch (...) {
    std::error_code error;
    std::filesystem::remove(temporary, error);
    throw;
  }
}

}  // namespace tisa::schedule
