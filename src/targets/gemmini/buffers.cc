#include <array>
#include <stdexcept>

#include "src/targets/gemmini/gemmini.h"

namespace tisa::codegen {
namespace {

void check_transfer(const Argument& operand, const BufferSizes& sizes,
                    const Integer& rows, const Integer& row_bytes,
                    const std::optional<Integer>& stride, bool wide,
                    bool allow_null = false) {
  const auto address = buffer_address(operand);
  if (!address && allow_null && std::get<Integer>(operand) == 0) return;
  if (!address || (address->buffer == Buffer::kC) != wide) {
    throw std::invalid_argument(
        "DMA operand requires address() in a buffer of the matching element "
        "width");
  }
  if (rows > 1 && !stride) {
    throw std::invalid_argument("set the DMA stride before the transfer");
  }
  const Integer end = Integer(address->byte_offset) + row_bytes +
                      (rows - 1) * stride.value_or(0);
  if (end > sizes.at(static_cast<std::size_t>(address->buffer))) {
    throw std::invalid_argument("DMA transfer exceeds its caller buffer");
  }
}

struct MatmulLoop {
  Integer m, k, n;
  std::optional<std::array<Argument, 2>> ab, dc;
  std::optional<std::array<Integer, 2>> ab_stride, dc_stride;

  void check(const BufferSizes& sizes,
             const std::array<std::optional<Integer>, 3>& load,
             const std::optional<Integer>& store, bool transpose_a,
             bool transpose_b) const {
    if (m <= 0 || k <= 0 || n <= 0 || !ab || !dc || !ab_stride || !dc_stride) {
      throw std::invalid_argument("configure the matmul loop before launch");
    }
    const auto check_matrix = [&](const Argument& address, const Integer& rows,
                                  const Integer& cols, const Integer& stride,
                                  const std::optional<Integer>& configured,
                                  bool wide) {
      const Integer byte_stride = stride * (wide ? 4 : 1);
      // The loop places tile starts with its element stride. DMA advances
      // within each tile with the separately configured byte stride.
      if (rows > 1 && buffer_address(address) && configured != byte_stride) {
        throw std::invalid_argument(
            "matmul loop and DMA byte strides disagree");
      }
      check_transfer(address, sizes, rows, cols * (wide ? 4 : 1), byte_stride,
                     wide, true);
    };
    check_matrix((*ab)[0], transpose_a ? k : m, transpose_a ? m : k,
                 (*ab_stride)[0], load[0], false);
    check_matrix((*ab)[1], transpose_b ? n : k, transpose_b ? k : n,
                 (*ab_stride)[1], load[1], false);
    check_matrix((*dc)[0], m, n, (*dc_stride)[0], load[2], true);
    check_matrix((*dc)[1], m, n, (*dc_stride)[1], store, true);
  }
};

}  // namespace

void validate_gemmini_matmul_buffers(const std::vector<Command>& commands,
                                     const BufferSizes& sizes) {
  std::array<std::optional<Integer>, 3> load_strides;
  std::optional<Integer> store_stride;
  MatmulLoop loop;
  for (const auto& [name, args] : commands) {
    const auto integer = [&](std::size_t i) -> const Integer& {
      return std::get<Integer>(args.at(i));
    };
    const bool load = name == "mvin" || name == "mvin2" || name == "mvin3";
    const bool store = name == "mvout";
    const bool loop_address =
        name == "loop_ws_config_addrs_ab" || name == "loop_ws_config_addrs_dc";
    try {
      for (std::size_t i = 0; i < args.size(); ++i) {
        if (buffer_address(args[i]) && !loop_address &&
            !((load || store) && i == 0)) {
          throw std::invalid_argument(
              "address() is only valid on a host address operand");
        }
      }
      if (name == "config_mvin") {
        load_strides.at(integer(1).convert_to<std::size_t>()) = integer(0);
      } else if (name == "config_mvout") {
        store_stride = integer(0);
      } else if (load) {
        const auto channel = name == "mvin" ? 0 : name == "mvin2" ? 1 : 2;
        const bool wide = integer(4) == 1;
        check_transfer(args[0], sizes, integer(2), integer(3) * (wide ? 4 : 1),
                       load_strides[channel], wide);
      } else if (store) {
        if (integer(4) != 1 || integer(5) != 1) {
          throw std::invalid_argument(
              "matmul output requires full-width accumulator stores");
        }
        check_transfer(args[0], sizes, integer(2), integer(3) * 4, store_stride,
                       true);
      } else if (name == "loop_ws_config_bounds") {
        loop.m = 2 * integer(0) - integer(3);
        loop.n = 2 * integer(1) - integer(4);
        loop.k = 2 * integer(2) - integer(5);
      } else if (name == "loop_ws_config_addrs_ab") {
        loop.ab = std::array{args[0], args[1]};
      } else if (name == "loop_ws_config_addrs_dc") {
        loop.dc = std::array{args[0], args[1]};
      } else if (name == "loop_ws_config_strides_ab") {
        loop.ab_stride = std::array{integer(0), integer(1)};
      } else if (name == "loop_ws_config_strides_dc") {
        loop.dc_stride = std::array{integer(0), integer(1)};
      } else if (name == "loop_ws") {
        loop.check(sizes, load_strides, store_stride, integer(1) != 0,
                   integer(2) != 0);
      } else if (name != "config_ex" && name != "flush" &&
                 name != "matmul_preload" &&
                 name != "matmul_compute_preloaded" &&
                 name != "matmul_compute_accumulated") {
        throw std::invalid_argument(
            "unsupported instruction for Gemmini matmul export");
      }
    } catch (const std::invalid_argument& error) {
      throw std::invalid_argument(name + ": " + error.what());
    }
  }
}

}  // namespace tisa::codegen
