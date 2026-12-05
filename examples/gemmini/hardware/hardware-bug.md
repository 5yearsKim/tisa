# Gemmini 2×2 execution hazards

Gemmini revision `b82d49cc` can stall in weight-stationary mode on a 2×2
array. The execute controller's short-row path sets a minimum of four rows.
The 2×2 mesh can process two rows per request. The same configuration can
also start an accumulating write before the previous tile's writes commit.

The [execute-controller patch](chipyard-dim2.patch) limits the short-row
optimization to arrays that can run it and waits for pending accumulator
writes before starting a DIM=2 accumulation. For a Chipyard checkout
alongside this repository, run from the repository root before building.

```sh
fix="$(realpath examples/gemmini/hardware/chipyard-dim2.patch)"
git -C ../chipyard/generators/gemmini apply "$fix"
```
