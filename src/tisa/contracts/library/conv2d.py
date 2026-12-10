"""Portable valid, stride-one, single-channel CNN cross-correlation."""

import tisa

H, W, K, OH, OW = tisa.dims("H W K OH OW")


@tisa.portable_contract("tisa.conv2d")
def conv2d(
    X: tisa.Numeric[H, W],
    F: tisa.Numeric[K, K],
    *,
    Y: tisa.Numeric[OH, OW],
) -> None:
    tisa.requires(OH + K == H + 1, OW + K == W + 1)
    for y in range(OH):
        for x in range(OW):
            dot = sum(
                sum(X[y + r, x + c] * F[r, c] for c in range(K)) for r in range(K)
            )
            tisa.ensure(
                Y[y, x] == tisa.cast(dot, dtype=Y.dtype, integer_overflow="saturate")
            )
