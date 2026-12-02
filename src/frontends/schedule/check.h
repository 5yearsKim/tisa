#ifndef TISA_FRONTENDS_SCHEDULE_CHECK_H_
#define TISA_FRONTENDS_SCHEDULE_CHECK_H_

#include <cstddef>
#include <filesystem>
#include <map>
#include <string>

namespace tisa::schedule {

// Returns the schedule name on verification success. Throws on errors,
// counterexamples, and inconclusive checks.
std::string check_file(const std::filesystem::path& path,
                       const std::map<std::string, std::size_t>& shapes = {});

}  // namespace tisa::schedule

#endif  // TISA_FRONTENDS_SCHEDULE_CHECK_H_
