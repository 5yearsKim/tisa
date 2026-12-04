#include "src/frontends/schedule/hardware.h"

#include <algorithm>
#include <set>
#include <stdexcept>

#include "src/frontends/schedule/HardwareLexer.h"
#include "src/frontends/schedule/HardwareParser.h"
#include "src/frontends/schedule/parse_support.h"

namespace tisa::schedule {
namespace {

bool is_cycle_unit(const std::string& unit) {
  return unit == "cycle" || unit == "cycles";
}

Memory read_memory(HardwareParser::MemoryContext* declaration) {
  Memory memory;
  std::set<std::string> properties;
  const auto name = declaration->name->getText();
  for (auto* property : declaration->property()) {
    const auto key = property->name->getText();
    if (!properties.insert(key).second) {
      throw std::invalid_argument("duplicate property " + name + "." + key);
    }
    const auto unit = property->unit ? property->unit->getText() : "";
    if (key == "capacity" && (unit == "B" || unit == "KiB") &&
        !property->denominator) {
      memory.capacity =
          parse_integer(property->amount) * (unit == "KiB" ? 1024 : 1);
    } else if ((key == "read_latency" || key == "write_latency") &&
               is_cycle_unit(unit) && !property->denominator) {
      (key == "read_latency" ? memory.read_latency : memory.write_latency) =
          parse_integer(property->amount);
    } else if (key == "bandwidth" && unit == "B" && property->denominator &&
               property->denominator->getText() == "cycle") {
      memory.bandwidth = parse_integer(property->amount);
      if (*memory.bandwidth == 0) {
        throw std::invalid_argument(name + ".bandwidth must be positive");
      }
    } else if (key == "requests" && property->choice &&
               (property->choice->getText() == "per_row" ||
                property->choice->getText() == "contiguous")) {
      memory.merge_contiguous = property->choice->getText() == "contiguous";
    } else {
      throw std::invalid_argument("invalid hardware property " + name + "." +
                                  property->getText());
    }
  }
  if (!properties.count("capacity")) {
    throw std::invalid_argument("missing capacity for memory " + name);
  }
  if (properties.size() > 1 &&
      !(memory.read_latency && memory.write_latency && memory.bandwidth)) {
    throw std::invalid_argument(
        "timed memory " + name +
        " requires read_latency, write_latency and bandwidth");
  }
  return memory;
}

enum class ComputeUnit { kClear, kMac };

struct ComputeWork {
  ComputeUnit unit;
  Integer count;
};

const Operation* match_operation(const Expression& expression,
                                 Operation::Kind kind) {
  const auto* operation = std::get_if<Operation>(&expression.node);
  return operation && operation->kind == kind ? operation : nullptr;
}

// The compute units operate on whole tiles. Their throughput includes local
// operand delivery, accumulation, and writeback.
std::optional<ComputeWork> infer_compute_work(const Instruction& instruction,
                                              const Program& isa) {
  const auto* effects = std::get_if<Effects>(&instruction.body);
  if (!effects || effects->statements.size() != 1) return std::nullopt;
  const auto* equation = std::get_if<Equation>(&effects->statements[0].node);
  if (!equation || equation->target.end || equation->target.grid ||
      equation->target.columns)
    return std::nullopt;
  const auto bank = std::find_if(
      isa.banks.begin(), isa.banks.end(),
      [&](const Bank& b) { return b.name == equation->target.bank; });
  if (!bank->type.tile || bank->type.element != IntegerKind::kI32)
    return std::nullopt;
  const auto shape = *bank->type.tile;
  const Integer elements = Integer(shape.rows) * shape.cols;
  const Expression* value = &equation->rhs;
  if (const auto* wrap = match_operation(*value, Operation::Kind::kWrapI32)) {
    value = &wrap->args[0];
  }
  if (const auto* literal = std::get_if<TileLiteral>(&value->node)) {
    for (const auto& row : literal->rows) {
      if (std::any_of(row.begin(), row.end(),
                      [](const Integer& lane) { return lane != 0; })) {
        return std::nullopt;
      }
    }
    return ComputeWork{ComputeUnit::kClear, elements};
  }
  // A tile product can start at zero or accumulate into an existing i32 tile.
  if (const auto* add = match_operation(*value, Operation::Kind::kAdd)) {
    if (add->args.size() != 2) return std::nullopt;
    const bool first_is_tile =
        std::holds_alternative<Location>(add->args[0].node);
    const auto& accumulator = add->args[first_is_tile ? 0 : 1];
    if (!std::holds_alternative<Location>(accumulator.node) ||
        accumulator.type->element != IntegerKind::kI32)
      return std::nullopt;
    value = &add->args[first_is_tile ? 1 : 0];
  }
  const auto* product = match_operation(*value, Operation::Kind::kMatmul);
  if (!product) return std::nullopt;
  for (const auto& operand : product->args) {
    if (!std::holds_alternative<Location>(operand.node) ||
        operand.type->element != IntegerKind::kI8)
      return std::nullopt;
  }
  return ComputeWork{ComputeUnit::kMac,
                     elements * product->args[0].type->tile->cols};
}

std::map<ComputeUnit, Integer> read_throughputs(
    HardwareParser::FileContext* file) {
  std::map<ComputeUnit, Integer> rates;
  for (auto* declaration : file->unitDecl()) {
    const auto name = declaration->name->getText();
    if (name != "clear" && name != "mac") {
      throw std::invalid_argument("unknown compute unit " + name);
    }
    const auto unit = name == "clear" ? ComputeUnit::kClear : ComputeUnit::kMac;
    const std::string work = unit == ComputeUnit::kClear ? "i32" : "MAC";
    if (declaration->work->getText() != work ||
        declaration->period->getText() != "cycle") {
      throw std::invalid_argument(name + " throughput requires " + work +
                                  "/cycle");
    }
    const auto rate = parse_integer(declaration->amount);
    if (rate == 0)
      throw std::invalid_argument(name + " throughput must be positive");
    if (!rates.emplace(unit, rate).second)
      throw std::invalid_argument("duplicate compute unit " + name);
  }
  return rates;
}

std::filesystem::path profile_isa(HardwareParser::FileContext* file,
                                  const std::filesystem::path& path) {
  if (file->isa->getText() != file->target->getText()) {
    throw std::invalid_argument(
        "hardware profile target differs from its ISA import");
  }
  const auto import = file->path->getText();
  return path.parent_path() / import.substr(1, import.size() - 2);
}

GemminiMatmulTiming read_gemmini_timing(HardwareParser::TimingContext* timing) {
  GemminiMatmulTiming result;
  std::map<std::string, Integer*> fields{
      {"kernel", &result.kernel},
      {"load_row", &result.load_row},
      {"store_row", &result.store_row},
      {"accumulator_update", &result.accumulator_update},
      {"loop_start", &result.loop_start},
      {"loop_tile", &result.loop_tile},
      {"loop_accumulate", &result.loop_accumulate},
      {"loop_bias", &result.loop_bias}};
  for (auto* property : timing->property()) {
    const auto name = property->name->getText();
    const auto field = fields.find(name);
    if (field == fields.end() || !property->unit || property->denominator ||
        !is_cycle_unit(property->unit->getText())) {
      throw std::invalid_argument("invalid Gemmini timing property " +
                                  property->getText());
    }
    *field->second = parse_integer(property->amount);
    fields.erase(field);
  }
  // Earlier profiles omit the extra startup cost of the looper's bias DMA.
  fields.erase("loop_bias");
  if (!fields.empty()) {
    throw std::invalid_argument("missing Gemmini timing property " +
                                fields.begin()->first);
  }
  return result;
}

HardwareProfile read_profile(HardwareParser::FileContext* file,
                             const std::filesystem::path& path,
                             const HardwareBinding& binding,
                             const std::filesystem::path& isa_path,
                             const Program& isa) {
  std::error_code error;
  if (!std::filesystem::equivalent(binding.isa_path, isa_path, error)) {
    throw std::invalid_argument(
        "hardware profile must model the schedule's imported ISA");
  }
  HardwareProfile profile{path, binding.name, {}, {}, {}, {}, {}};
  const auto rates = read_throughputs(file);
  for (auto* timing : file->timing()) {
    const auto model = timing->model->getText();
    if (isa.name != "gemmini" || profile.gemmini_matmul ||
        profile.gemmini_resources) {
      throw std::invalid_argument("unsupported or duplicate timing model " +
                                  timing->model->getText());
    }
    if (model == "gemmini_dim2_matmul") {
      profile.gemmini_matmul = read_gemmini_timing(timing);
    } else if (model == "gemmini_dim2_resources") {
      const auto fields = timing->property();
      if (fields.size() != 1 ||
          fields[0]->name->getText() != "issue_interval" || !fields[0]->unit ||
          !is_cycle_unit(fields[0]->unit->getText()) ||
          fields[0]->denominator || parse_integer(fields[0]->amount) == 0 ||
          !rates.count(ComputeUnit::kMac)) {
        throw std::invalid_argument(
            model +
            " requires a positive issue_interval in cycles and a mac unit");
      }
      profile.gemmini_resources = GemminiResources{
          parse_integer(fields[0]->amount), rates.at(ComputeUnit::kMac)};
    } else {
      throw std::invalid_argument("unsupported timing model " + model);
    }
  }
  for (auto* memory : file->memory()) {
    const auto name = memory->name->getText();
    if (!profile.memories.emplace(name, read_memory(memory)).second) {
      throw std::invalid_argument("duplicate memory " + name);
    }
  }
  std::map<std::string, Integer> used;
  for (auto* mapping : file->mapping()) {
    const auto bank = mapping->bank->getText();
    const auto target = mapping->target->getText();
    const auto it = std::find_if(isa.banks.begin(), isa.banks.end(),
                                 [&](const Bank& b) { return b.name == bank; });
    if (it == isa.banks.end()) {
      throw std::invalid_argument("unknown ISA bank $" + bank);
    }
    if (!profile.memories.count(target)) {
      throw std::invalid_argument("unknown hardware memory " + target);
    }
    if (!profile.mapping.emplace(bank, target).second) {
      throw std::invalid_argument("duplicate mapping for $" + bank);
    }
    used[target] += Integer(it->size) * it->elements_per_slot() *
                    (it->type.element == IntegerKind::kI8 ? 1 : 4);
  }
  for (const auto& bank : isa.banks) {
    if (!profile.mapping.count(bank.name)) {
      throw std::invalid_argument("missing memory mapping for $" + bank.name);
    }
  }
  for (const auto& [name, bytes] : used) {
    const auto& capacity = profile.memories.at(name).capacity;
    if (bytes > capacity) {
      throw std::invalid_argument(name + " needs " + bytes.str() +
                                  " B but capacity is " + capacity.str() +
                                  " B");
    }
  }
  if (profile.gemmini_resources) {
    if (!file->cost().empty()) {
      throw std::invalid_argument(
          "Gemmini resource profiles derive instruction costs from hardware");
    }
    for (const auto* bank : {"dram_i8", "dram_i32", "spad", "acc"}) {
      if (!profile.memories.at(profile.mapping.at(bank)).bandwidth) {
        throw std::invalid_argument(
            std::string("Gemmini requires timed memory for $") + bank);
      }
    }
    return profile;
  }
  for (auto* cost : file->cost()) {
    const auto name = cost->instruction->getText();
    const auto it =
        std::find_if(isa.instructions.begin(), isa.instructions.end(),
                     [&](const Instruction& i) { return i.name == name; });
    if (it == isa.instructions.end()) {
      throw std::invalid_argument("unknown instruction in cost rule: " + name);
    }
    if (cost->params &&
        !std::equal(cost->args.begin(), cost->args.end(), it->operands.begin(),
                    it->operands.end(),
                    [](const antlr4::Token* arg, const Operand& operand) {
                      return arg->getText() == operand.name;
                    })) {
      throw std::invalid_argument(
          "cost parameters must match the ISA declaration for " + name);
    }
    if (!is_cycle_unit(cost->unit->getText())) {
      throw std::invalid_argument("expected cycles for cost of " + name);
    }
    if (!profile.instruction_cycles.emplace(name, parse_integer(cost->amount))
             .second) {
      throw std::invalid_argument("duplicate cost for " + name);
    }
  }
  for (const auto& instruction : isa.instructions) {
    if (profile.instruction_cycles.count(instruction.name)) continue;
    if (const auto work = infer_compute_work(instruction, isa)) {
      const auto rate = rates.find(work->unit);
      if (rate != rates.end()) {
        profile.instruction_cycles.emplace(
            instruction.name, (work->count + rate->second - 1) / rate->second);
      }
    }
  }
  return profile;
}

}  // namespace

struct HardwareSource::ParseTree {
  explicit ParseTree(const std::string& source)
      : input(source), lexer(&input), tokens(&lexer), parser(&tokens) {
    lexer.removeErrorListeners();
    lexer.addErrorListener(&errors);
    parser.removeErrorListeners();
    parser.addErrorListener(&errors);
    file = parser.file();
  }

  SyntaxErrors errors;
  antlr4::ANTLRInputStream input;
  HardwareLexer lexer;
  antlr4::CommonTokenStream tokens;
  HardwareParser parser;
  HardwareParser::FileContext* file;
};

HardwareSource::HardwareSource(const std::filesystem::path& path,
                               std::string source) try
    : path_(path),
      source_(std::move(source)),
      tree_(std::make_unique<ParseTree>(source_)),
      binding_{tree_->file->name->getText(), tree_->file->isa->getText(),
               profile_isa(tree_->file, path)} {
} catch (const std::invalid_argument& error) {
  throw std::invalid_argument(path.string() + ": " + error.what());
}

HardwareSource::~HardwareSource() = default;
HardwareSource::HardwareSource(HardwareSource&&) noexcept = default;

HardwareProfile HardwareSource::resolve_profile(
    const std::filesystem::path& isa_path, const Program& isa) const {
  try {
    return read_profile(tree_->file, path_, binding_, isa_path, isa);
  } catch (const std::invalid_argument& error) {
    throw std::invalid_argument(path_.string() + ": " + error.what());
  }
}

}  // namespace tisa::schedule
