# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-launch SM120 BF16 decode GEMV for the proposal vocabulary correction.

A speculative round's proposal step projects a 256-wide recurrent latent against
the folded proposal head ``[201024, 256]`` with bias once per draft depth, five
times at width six, and the depth chain cannot be fused because each depth's
recurrent state consumes the token the previous depth sampled. The projection is
bandwidth bound: one read of the folded head per depth and one source row.

b12x's prepared BF16 plan serves that projection with one CTA per output column,
which is the right shape when up to eight source rows share a weight row, but
this projection has one source row at a 256-wide inner dimension, so a CTA of
128 threads reads 512 B of weights and the plan reaches 229.5 GB/s. This module
replaces it on SM120 with one launch that reads a 64-column weight tile per CTA
and reduces the inner dimension inside the program: 133.12 us against 452.61 us
per depth on an RTX PRO 4500 Blackwell (SM120), 797.7 against 229.5 GB/s, and
the five per-depth launches replay as one captured graph in 642.88 us against
2237.44 us.

The route is strictly bounded to that measured regime: SM120 (compute capability
12.0), one source row, a short inner dimension in ``[256, 512]`` (multiple of
128), at least 16384 output columns (up to the widest folded head a checkpoint
carries), and a contiguous BF16 bias. Every unbiased projection, every multi-row
projection, every large-K head, and SM103/SM121 keep b12x's plan unchanged. The
bias is added in FP32 before BF16 output rounding, the same order as b12x.

The kernel accumulates in FP32 and rounds the result to BF16, like b12x's
tensor-core GEMV. The summation order differs from b12x's split-K reduction, so
the result is numerically equivalent, not bit-identical; ``tests/components/
test_decode_gemv_cuda.py`` bounds that difference against both a float64
reference and ``b12x.gemm.bf16_gemv.mm``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Bounded strictly to the measured single-row, short-inner, biased SM120
# proposal vocabulary correction geometry.
MAX_ROWS = 1
WIDE_INNER = 256
MAX_INNER = 512
WIDE_COLUMNS = 1 << 14
MAX_COLUMNS = 1 << 20
TILE_COLUMNS = 64
TILE_INNER = 128
TILE_ROWS = 16
NUM_WARPS = 4
NUM_STAGES = 3


def _wide_inner_supported(inner: int, columns: int) -> bool:
    return (WIDE_INNER <= inner <= MAX_INNER and inner % TILE_INNER == 0
            and WIDE_COLUMNS <= columns <= MAX_COLUMNS)


def decode_gemv_supported(source: torch.Tensor, weight: torch.Tensor, output: torch.Tensor,
                          bias: torch.Tensor | None = None) -> bool:
    """Whether the single-launch SM120 decode GEMV implements this projection."""
    if bias is None:
        return False
    if any(tensor.dtype is not torch.bfloat16 or tensor.device.type != "cuda"
           for tensor in (source, weight, output, bias)):
        return False
    if not (source.device == weight.device == output.device == bias.device):
        return False
    if torch.cuda.get_device_capability(source.device) != (12, 0):
        return False
    if any(not tensor.is_contiguous() for tensor in (source, weight, output, bias)):
        return False
    if source.ndim != 2 or weight.ndim != 2 or output.ndim != 2:
        return False
    rows, inner = source.shape
    columns = output.shape[1]
    if not 1 <= rows <= MAX_ROWS:
        return False
    if not _wide_inner_supported(inner, columns):
        return False
    if weight.shape != (columns, inner) or output.shape[0] != rows:
        return False
    if bias.shape != (columns,):
        return False
    return True


def decode_gemv_options(rows: int, inner: int, columns: int, bias: torch.Tensor | None = None) -> dict:
    """The compile-time geometry of one prepared decode GEMV."""
    return dict(ROWS=rows, K=inner, N=columns, BN=TILE_COLUMNS, BK=TILE_INNER, TILE=TILE_ROWS,
                HAS_BIAS=bias is not None, num_warps=NUM_WARPS, num_stages=NUM_STAGES)


def decode_gemv_grid(columns: int) -> tuple[int, int, int]:
    return (triton.cdiv(columns, TILE_COLUMNS), 1, 1)


@triton.jit
def _decode_gemv(X, W, Out, Bias, ROWS: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
                 BN: tl.constexpr, BK: tl.constexpr, TILE: tl.constexpr,
                 HAS_BIAS: tl.constexpr):
    """Stream one row tile of the weight and reduce over the inner dimension.

    ``TILE`` rows are accumulated with one BF16 tensor-core dot per inner tile.
    Source rows at or past ``ROWS`` are masked, so padding them to the tensor
    -core tile costs no traffic; output columns at or past ``N`` are masked.
    ``K`` is a multiple of ``BK`` (enforced by ``decode_gemv_supported``).
    """
    tile = tl.program_id(0).to(tl.int64)
    n = tile * BN + tl.arange(0, BN).to(tl.int64)
    rows = tl.arange(0, TILE).to(tl.int64)
    column_mask = n < N
    row_mask = rows < ROWS
    acc = tl.zeros((TILE, BN), tl.float32)
    for base in range(0, K, BK):
        k = base + tl.arange(0, BK).to(tl.int64)
        x = tl.load(X + rows[:, None] * K + k[None, :], row_mask[:, None], 0.0)
        w = tl.load(W + n[None, :] * K + k[:, None], column_mask[None, :], 0.0)
        acc = tl.dot(x, w, acc)
    if HAS_BIAS:
        acc += tl.load(Bias + n, mask=column_mask, other=0.0)[None, :].to(tl.float32)
    tl.store(Out + rows[:, None] * N + n[None, :], acc.to(tl.bfloat16),
             row_mask[:, None] & column_mask[None, :])
