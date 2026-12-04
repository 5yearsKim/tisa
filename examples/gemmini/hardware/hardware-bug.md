# Gemmini 2×2 accumulator timing bug

On Gemmini revision `b82d49cc`, the original matmul kernel for `M=2, K=4, N=2`
hit an accumulator assertion in simulation. The kernel computes a partial sum
from the first tile, then adds the second tile’s result. The hardware can start
that update before it finishes saving the first sum.

The [reported benchmarks](../docs/scheduling-report.md) used a local patch that
made the second update wait. To inspect the patch from the repository root, run
`git show 978351f:examples/gemmini/hardware/chipyard-dim2.patch`.
