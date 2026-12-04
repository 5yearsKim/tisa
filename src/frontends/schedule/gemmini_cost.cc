#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>

#include "src/frontends/schedule/cost.h"

namespace tisa::schedule {
namespace {

constexpr unsigned kDim = 2;
constexpr unsigned kGarbageAddress = 0xffffffff;
constexpr unsigned kAccumulateBit = 0x40000000;
constexpr unsigned kAccumulatorRowMask = 0x1fffffff;

enum class MemorySpace { kHost, kScratchpad, kAccumulator };
enum class Engine { kLoad, kExecute, kStore };

struct Location {
  MemorySpace space;
  Integer index;

  bool operator<(const Location& other) const {
    return space == other.space ? index < other.index : space < other.space;
  }
};

using Locations = std::vector<Location>;

struct Interval {
  Integer start, finish;
};

struct AccessHistory {
  Integer write_finish = 0, read_finish = 0;
  // A local row stays live from the start of its write through its last use.
  std::vector<Interval> lifetimes;
};

void append_rows(Locations& locations, MemorySpace space, const Integer& first,
                 unsigned rows) {
  for (unsigned row = 0; row < rows; ++row) {
    locations.push_back({space, first + row});
  }
}

struct CellTile {
  unsigned row = 0, rows = 0, cols = 0;

  CellTile transpose_if(bool transpose) const {
    return transpose ? CellTile{row, cols, rows} : *this;
  }
};

class GemminiCost {
 public:
  explicit GemminiCost(const HardwareProfile& profile)
      : resources_(*profile.gemmini_resources),
        host_i8_(memory(profile, "dram_i8")),
        host_i32_(memory(profile, "dram_i32")),
        scratchpad_(memory(profile, "spad")),
        accumulator_(memory(profile, "acc")) {
    result_.hardware = profile.name;
    result_.memory.emplace();
  }

  void add_command(const core::InstructionStep& step) {
    const auto& name = step.instruction.name;
    const auto& args = step.operands;
    const Integer issue = next_issue_;
    next_issue_ += resources_.issue_interval;
    ready_ = next_issue_;
    command_work_.reset();
    decode(name, args);
    const auto elapsed = command_work_.value_or(Interval{issue, next_issue_});
    result_.timeline.push_back({name, issue, elapsed.start, elapsed.finish});
    auto& item = result_.instructions[name];
    ++item.count;
    item.cycles += elapsed.finish - elapsed.start;
    result_.cycles = std::max(result_.cycles, elapsed.finish);
  }

  CostEstimate finish() {
    result_.memory->peak_scratchpad_bytes =
        peak_rows(MemorySpace::kScratchpad) * kDim;
    result_.memory->peak_accumulator_bytes =
        peak_rows(MemorySpace::kAccumulator) * kDim * 4;
    return std::move(result_);
  }

 private:
  static const Memory& memory(const HardwareProfile& profile,
                              const char* bank) {
    return profile.memories.at(profile.mapping.at(bank));
  }

  Integer enqueue(Engine engine, const Integer& duration,
                  const Locations& reads, const Locations& writes,
                  const Integer& dependency = 0) {
    auto& available = engines_[static_cast<unsigned>(engine)];
    Integer start = std::max({available, ready_, dependency});
    for (const auto& location : reads) {
      start = std::max(start, accesses_[location].write_finish);
    }
    for (const auto& location : writes) {
      const auto& access = accesses_[location];
      start = std::max({start, access.write_finish, access.read_finish});
    }
    const Integer finish = start + duration;
    for (const auto& location : reads) {
      auto& access = accesses_[location];
      access.read_finish = std::max(access.read_finish, finish);
      if (location.space == MemorySpace::kHost) continue;
      auto& lifetimes = access.lifetimes;
      if (lifetimes.empty()) lifetimes.push_back({0, finish});
      lifetimes.back().finish = std::max(lifetimes.back().finish, finish);
    }
    for (const auto& location : writes) {
      auto& access = accesses_[location];
      access.write_finish = finish;
      access.read_finish = 0;
      if (location.space != MemorySpace::kHost) {
        access.lifetimes.push_back({start, finish});
      }
    }
    available = finish;
    if (!command_work_) command_work_ = Interval{start, finish};
    command_work_->start = std::min(command_work_->start, start);
    command_work_->finish = std::max(command_work_->finish, finish);
    return finish;
  }

  Integer peak_rows(MemorySpace space) const {
    std::map<Integer, int> events;
    for (const auto& [location, access] : accesses_) {
      if (location.space != space) continue;
      // A read-modify-write can create overlapping lifetimes for the same row.
      // Merge those lifetimes so each physical row counts once.
      Integer end = 0;
      for (const auto& lifetime : access.lifetimes) {
        const Integer start = std::max(end, lifetime.start);
        if (start < lifetime.finish) {
          ++events[start];
          --events[lifetime.finish];
          end = lifetime.finish;
        }
      }
    }
    int live = 0, peak = 0;
    for (const auto& event : events) {
      live += event.second;
      peak = std::max(peak, live);
    }
    return peak;
  }

  Integer local_cycles(const CellTile& tile, bool wide, bool write) const {
    const unsigned width = wide ? 4 : 1;
    return memory_access_cycles(wide ? accumulator_ : scratchpad_, tile.rows,
                                width * tile.cols, width * kDim, write);
  }

  Integer dma(const Integer& address, const Integer& stride, CellTile tile,
              bool wide, bool store, bool accumulate = false) {
    Locations host, local;
    const auto space =
        wide ? MemorySpace::kAccumulator : MemorySpace::kScratchpad;
    const unsigned row_bytes = (wide ? 4 : 1) * tile.cols;
    // Gemmini broadcasts a single DRAM row on a zero-stride load.
    const unsigned host_rows = !store && stride == 0 ? 1 : tile.rows;
    for (unsigned row = 0; row < host_rows; ++row) {
      append_rows(host, MemorySpace::kHost, address + row * stride, row_bytes);
    }
    // A multi-tile load packs each block's rows together in local memory.
    for (unsigned col = 0; col < tile.cols; col += kDim) {
      append_rows(local, space, tile.row + col, tile.rows);
    }
    result_.memory->host_bytes += host_rows * row_bytes;
    const auto& host_memory = wide ? host_i32_ : host_i8_;
    Integer duration =
        memory_access_cycles(host_memory, host_rows, row_bytes, stride, store);
    for (unsigned col = 0; col < tile.cols; col += kDim) {
      duration += local_cycles({0, tile.rows, std::min(kDim, tile.cols - col)},
                               wide, !store);
    }
    if (store) return enqueue(Engine::kStore, duration, local, host);
    if (accumulate) {
      host.insert(host.end(), local.begin(), local.end());
      duration += local_cycles(tile, true, false);
    }
    return enqueue(Engine::kLoad, duration, host, local);
  }

  void preload(CellTile tile, const Integer& bias_ready = 0) {
    if (tile.rows == 0 || tile.cols == 0) return;
    Locations reads;
    append_rows(reads, MemorySpace::kScratchpad, tile.row, tile.rows);
    enqueue(Engine::kExecute, local_cycles(tile, false, false), reads, {},
            bias_ready);
  }

  void compute(CellTile a, CellTile second_operand, CellTile c, bool accumulate,
               const Integer& bias_ready = 0) {
    Locations reads, writes;
    append_rows(reads, MemorySpace::kScratchpad, a.row, a.rows);
    append_rows(reads, MemorySpace::kScratchpad, second_operand.row,
                second_operand.rows);
    append_rows(writes, MemorySpace::kAccumulator, c.row, c.rows);
    Integer duration = local_cycles(a, false, false) +
                       local_cycles(second_operand, false, false) +
                       local_cycles(c, true, true);
    // Include padded lanes in the work submitted to the DIM=2 mesh.
    duration += (kDim * kDim * kDim + resources_.macs_per_cycle - 1) /
                resources_.macs_per_cycle;
    if (accumulate) {
      reads.insert(reads.end(), writes.begin(), writes.end());
      duration += local_cycles(c, true, false);
    }
    enqueue(Engine::kExecute, duration, reads, writes, bias_ready);
  }

  // The two i8 loop loaders can group adjacent column tiles in one request
  // for the DIM=2 ISA's supported bounds and the 64-byte DMA limit.
  void load_operand(unsigned channel, unsigned base, unsigned rows,
                    unsigned cols, unsigned extent_rows, unsigned extent_cols) {
    if (loop_addresses_[channel] == 0) return;
    for (unsigned tile_row = 0; tile_row < rows; ++tile_row) {
      dma(loop_addresses_[channel] + tile_row * kDim * loop_strides_[channel],
          load_strides_[channel],
          {base + tile_row * cols * kDim,
           std::min(kDim, extent_rows - tile_row * kDim), extent_cols},
          false, false);
    }
  }

  void launch_loop(bool accumulate, bool transpose_a, bool transpose_b) {
    const auto [i_tiles, j_tiles, k_tiles] = loop_tiles_;
    const auto [m, n, k] = loop_extents_;
    if (!i_tiles || !j_tiles || !k_tiles) {
      throw std::invalid_argument("configure loop bounds before loop_ws");
    }
    const unsigned b_base = kDim * (4 - k_tiles * j_tiles);
    load_operand(0, 0, transpose_a ? k_tiles : i_tiles,
                 transpose_a ? i_tiles : k_tiles, transpose_a ? k : m,
                 transpose_a ? m : k);
    load_operand(1, b_base, transpose_b ? j_tiles : k_tiles,
                 transpose_b ? k_tiles : j_tiles, transpose_b ? n : k,
                 transpose_b ? k : n);
    Integer bias_ready = 0;
    if (loop_addresses_[2] != 0) {
      for (unsigned i = 0; i < i_tiles; ++i) {
        bias_ready = dma(loop_addresses_[2] + i * kDim * 4 * loop_strides_[2],
                         load_strides_[2],
                         {i * j_tiles * kDim, std::min(kDim, m - i * kDim), n},
                         true, false);
      }
    }
    for (unsigned t = 0; t < k_tiles; ++t) {
      const unsigned depth = std::min(kDim, k - t * kDim);
      for (unsigned j = 0; j < j_tiles; ++j) {
        const unsigned cols = std::min(kDim, n - j * kDim);
        const unsigned b_slot = transpose_b ? j * k_tiles + t : t * j_tiles + j;
        preload(CellTile{b_base + kDim * b_slot, depth, cols}.transpose_if(
                    transpose_b),
                bias_ready);
        for (unsigned i = 0; i < i_tiles; ++i) {
          const unsigned rows = std::min(kDim, m - i * kDim);
          const unsigned a_slot =
              transpose_a ? t * i_tiles + i : i * k_tiles + t;
          c_ = {kDim * (i * j_tiles + j), rows, cols};
          accumulates_ = accumulate || t != 0;
          compute(
              CellTile{kDim * a_slot, rows, depth}.transpose_if(transpose_a),
              {}, c_, accumulates_, bias_ready);
        }
      }
    }
    if (loop_addresses_[3] != 0) {
      for (unsigned i = 0; i < i_tiles; ++i) {
        for (unsigned j = 0; j < j_tiles; ++j) {
          dma(loop_addresses_[3] + kDim * 4 * (i * loop_strides_[3] + j),
              store_stride_,
              {kDim * (i * j_tiles + j), std::min(kDim, m - i * kDim),
               std::min(kDim, n - j * kDim)},
              true, true);
        }
      }
    }
  }

  void decode(const std::string& name, const std::vector<Integer>& args) {
    const auto operand = [&](unsigned index) {
      return args.at(index).convert_to<unsigned>();
    };
    const auto tile = [&](unsigned row, unsigned rows, unsigned cols) {
      return CellTile{operand(row), operand(rows), operand(cols)};
    };
    const auto input_tile = [&] {
      return args.at(3) == kGarbageAddress ? CellTile{} : tile(3, 5, 4);
    };

    if (name == "config_ex") {
      weight_stationary_ = operand(0) == 1;
      transpose_a_ = operand(1) != 0;
      transpose_b_ = operand(2) != 0;
    } else if (name == "config_mvin" || name == "config_mvin_narrow") {
      load_strides_.at(operand(1)) = args.at(0);
    } else if (name == "config_mvout" || name == "config_mvout_relu") {
      store_stride_ = args.at(0);
    } else if (name == "mvin" || name == "mvin2" || name == "mvin3" ||
               name == "mvin3_accumulate") {
      const bool accumulate = name == "mvin3_accumulate";
      const unsigned channel = name == "mvin" ? 0 : name == "mvin2" ? 1 : 2;
      dma(args.at(0), load_strides_[channel], tile(1, 2, 3),
          accumulate || operand(4) != 0, false, accumulate);
    } else if (name == "mvout") {
      dma(args.at(0), store_stride_, tile(1, 2, 3), operand(4) != 0, true);
    } else if (name == "matmul_preload") {
      if (operand(0) != kGarbageAddress) {
        preload(tile(0, 2, 1).transpose_if(weight_stationary_ && transpose_b_));
      }
      c_ = input_tile();
      c_.row &= kAccumulatorRowMask;
      accumulates_ = (operand(3) & kAccumulateBit) != 0;
    } else if (name == "matmul_compute_preloaded" ||
               name == "matmul_compute_accumulated") {
      compute(tile(0, 2, 1).transpose_if(transpose_a_),
              input_tile().transpose_if(!weight_stationary_ && transpose_b_),
              c_, accumulates_);
    } else if (name == "loop_ws_config_bounds") {
      for (unsigned axis = 0; axis < loop_tiles_.size(); ++axis) {
        loop_tiles_[axis] = operand(axis);
        loop_extents_[axis] = kDim * operand(axis) - operand(axis + 3);
      }
    } else if (name == "loop_ws_config_addrs_ab") {
      loop_addresses_[0] = args.at(0);
      loop_addresses_[1] = args.at(1);
    } else if (name == "loop_ws_config_addrs_dc") {
      loop_addresses_[2] = args.at(0);
      loop_addresses_[3] = args.at(1);
    } else if (name == "loop_ws_config_strides_ab") {
      loop_strides_[0] = args.at(0);
      loop_strides_[1] = args.at(1);
    } else if (name == "loop_ws_config_strides_dc") {
      loop_strides_[2] = args.at(0);
      loop_strides_[3] = args.at(1);
    } else if (name == "loop_ws") {
      launch_loop(operand(0) != 0, operand(1) != 0, operand(2) != 0);
    } else if (name == "flush") {
      const Integer start =
          std::max<Integer>(result_.cycles, ready_ - resources_.issue_interval);
      next_issue_ = start + resources_.issue_interval;
      command_work_ = Interval{start, next_issue_};
    } else {
      throw std::invalid_argument("cannot infer Gemmini resource usage for " +
                                  name);
    }
  }

  const GemminiResources& resources_;
  const Memory &host_i8_, &host_i32_, &scratchpad_, &accumulator_;
  CostEstimate result_;
  std::map<Location, AccessHistory> accesses_;
  std::array<Integer, 3> engines_{}, load_strides_{};
  std::array<Integer, 4> loop_addresses_{}, loop_strides_{};
  std::array<unsigned, 3> loop_tiles_{}, loop_extents_{};
  Integer next_issue_ = 0, ready_ = 0, store_stride_ = 0;
  std::optional<Interval> command_work_;
  CellTile c_;
  bool weight_stationary_ = false, transpose_a_ = false, transpose_b_ = false;
  bool accumulates_ = false;
};

}  // namespace

CostEstimate estimate_gemmini_resources(
    const HardwareProfile& profile,
    const std::vector<core::InstructionStep>& steps) {
  GemminiCost model(profile);
  for (const auto& step : steps) model.add_command(step);
  return model.finish();
}

}  // namespace tisa::schedule
