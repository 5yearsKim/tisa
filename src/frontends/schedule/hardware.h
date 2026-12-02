#ifndef TISA_FRONTENDS_SCHEDULE_HARDWARE_H_
#define TISA_FRONTENDS_SCHEDULE_HARDWARE_H_

#include <filesystem>
#include <memory>
#include <string>

#include "src/frontends/schedule/cost.h"
#include "src/isa/ast.h"

namespace tisa::schedule {

struct HardwareBinding {
  std::string name, isa_name;
  std::filesystem::path isa_path;
};

// Reads the binding on load. Profile validation needs the resolved ISA.
class HardwareSource {
 public:
  HardwareSource(const std::filesystem::path& path, std::string source);
  ~HardwareSource();
  HardwareSource(HardwareSource&&) noexcept;

  const std::filesystem::path& path() const { return path_; }
  const std::string& source() const { return source_; }
  const HardwareBinding& binding() const { return binding_; }

  HardwareProfile resolve_profile(const std::filesystem::path& isa_path,
                                  const Program& isa) const;

 private:
  struct ParseTree;
  std::filesystem::path path_;
  std::string source_;
  std::unique_ptr<ParseTree> tree_;
  HardwareBinding binding_;
};

}  // namespace tisa::schedule

#endif  // TISA_FRONTENDS_SCHEDULE_HARDWARE_H_
