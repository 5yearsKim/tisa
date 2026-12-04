package chipyard

import org.chipsalliance.cde.config.Config
import gemmini.{CapacityInMatrices, DefaultGemminiConfig, GemminiConfigs}

// Keep the array and physical memory sizes in sync with ../hardware.py and ../state.py.
class HwisaGemminiDim2Config extends Config(
  new DefaultGemminiConfig(GemminiConfigs.defaultConfig.copy(
    meshRows = 2,
    meshColumns = 2,
    sp_capacity = CapacityInMatrices(8),
    acc_capacity = CapacityInMatrices(4),
    headerFileName = "gemmini_params_hwisa_dim2.h"
  )) ++
  new freechips.rocketchip.rocket.WithNHugeCores(1) ++
  new chipyard.config.WithSystemBusWidth(128) ++
  new freechips.rocketchip.subsystem.WithExtMemSize(256L << 20) ++
  new chipyard.config.AbstractConfig
)
