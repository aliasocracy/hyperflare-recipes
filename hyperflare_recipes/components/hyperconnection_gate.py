# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared gate projection and stream mean with caller-owned outputs."""

from functools import partial

import torch
import triton
import triton.language as tl
from b12x.gemm import hyperconnection_gate
from b12x.norm.hyperconnection import api as hc
from b12x.preparation import FrozenMapping, PreparedCall

from hyperflare_recipes.components.collectives import PreparedChunkedAllReduce
from hyperflare_recipes.components.hyperconnection_combine import SM121_NO_NORM_RANKS
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.fixtures import hyperconnection as hc_fixtures
from hyperflare_recipes.fixtures.hyperconnection_gate import HyperconnectionGateInputs
from ignition.preparation.triton import warmup_triton
from ignition.preparation.tuning import benchmark_resource, declare, register_finalizer

# Bind the fixed SM120 launch configuration to the kernel via a single-Config autotune decorator
# so warmup_triton and wrapped whole-forward launches share identical specialization options.
_BPTR_4ACC_CONFIG = triton.Config({}, num_warps=4, num_stages=3)
_BPTR_4ACC_FROM_COMBINED_CONFIG = triton.Config({}, num_warps=4, num_stages=3)


def _from_combined_mxfp8_tile(
    rows: int, hidden: int, fallback_bm: int, fallback_bh: int
) -> tuple[int, int]:
    if rows >= 4096 and hidden % 128 == 0:
        return 64, 128
    return fallback_bm, fallback_bh


@triton.autotune(configs=[_BPTR_4ACC_CONFIG], key=[])
@triton.jit(do_not_specialize=["ROWS"])
def _hc_gate_bptr_4acc(
    X,
    WEIGHT,
    NORM,
    OUT,
    ROWS,
    H: tl.constexpr,
    S: tl.constexpr,
    R: tl.constexpr,
    BM: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    CHECK_M: tl.constexpr,
    EVICT_NORM: tl.constexpr,
):
    """Pipelined 4-accumulator affine block-pointer projection gate for 4 streams."""
    pid = tl.program_id(0)
    num_n = tl.cdiv(H, BH)
    pid_m = pid // num_n
    pid_n = pid % num_n

    m0 = pid_m * BM
    h0 = pid_n * BH
    x_ptr = tl.make_block_ptr(X, (ROWS, R), (R, 1), (m0, 0), (BM, BK), (1, 0))
    w0_ptr = tl.make_block_ptr(WEIGHT + 0 * H * R, (R, H), (1, R), (0, h0), (BK, BH), (0, 1))
    w1_ptr = tl.make_block_ptr(WEIGHT + 1 * H * R, (R, H), (1, R), (0, h0), (BK, BH), (0, 1))
    w2_ptr = tl.make_block_ptr(WEIGHT + 2 * H * R, (R, H), (1, R), (0, h0), (BK, BH), (0, 1))
    w3_ptr = tl.make_block_ptr(WEIGHT + 3 * H * R, (R, H), (1, R), (0, h0), (BK, BH), (0, 1))
    acc0 = tl.zeros((BM, BH), dtype=tl.float32)
    acc1 = tl.zeros((BM, BH), dtype=tl.float32)
    acc2 = tl.zeros((BM, BH), dtype=tl.float32)
    acc3 = tl.zeros((BM, BH), dtype=tl.float32)
    for _ in range(R // BK):
        if CHECK_M:
            x = tl.load(x_ptr, boundary_check=(0,), padding_option="zero")
        else:
            x = tl.load(x_ptr)
        acc0 = tl.dot(x, tl.load(w0_ptr), acc0)
        acc1 = tl.dot(x, tl.load(w1_ptr), acc1)
        acc2 = tl.dot(x, tl.load(w2_ptr), acc2)
        acc3 = tl.dot(x, tl.load(w3_ptr), acc3)
        x_ptr = tl.advance(x_ptr, (0, BK))
        w0_ptr = tl.advance(w0_ptr, (BK, 0))
        w1_ptr = tl.advance(w1_ptr, (BK, 0))
        w2_ptr = tl.advance(w2_ptr, (BK, 0))
        w3_ptr = tl.advance(w3_ptr, (BK, 0))

    m = (m0 + tl.arange(0, BM)).to(tl.int64)
    h = h0 + tl.arange(0, BH)
    mask = (m[:, None] < ROWS) & (h[None, :] < H)
    m_base = m[:, None] * (S * H)
    if EVICT_NORM:
        g0 = tl.sigmoid(acc0.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        total = (g0 * tl.load(NORM + m_base + (0 * H + h)[None, :], mask, other=0.0, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        g1 = tl.sigmoid(acc1.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        total += (g1 * tl.load(NORM + m_base + (1 * H + h)[None, :], mask, other=0.0, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        g2 = tl.sigmoid(acc2.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        total += (g2 * tl.load(NORM + m_base + (2 * H + h)[None, :], mask, other=0.0, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        g3 = tl.sigmoid(acc3.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        total += (g3 * tl.load(NORM + m_base + (3 * H + h)[None, :], mask, other=0.0, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    else:
        g0 = tl.sigmoid(acc0.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        total = (g0 * tl.load(NORM + m_base + (0 * H + h)[None, :], mask, other=0.0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        g1 = tl.sigmoid(acc1.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        total += (g1 * tl.load(NORM + m_base + (1 * H + h)[None, :], mask, other=0.0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        g2 = tl.sigmoid(acc2.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        total += (g2 * tl.load(NORM + m_base + (2 * H + h)[None, :], mask, other=0.0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        g3 = tl.sigmoid(acc3.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        total += (g3 * tl.load(NORM + m_base + (3 * H + h)[None, :], mask, other=0.0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    tl.store(OUT + m[:, None] * H + h[None, :], (total * (1.0 / S)).to(tl.bfloat16), mask)


@triton.autotune(configs=[_BPTR_4ACC_CONFIG], key=[])
@triton.jit(do_not_specialize=["ROWS"])
def _hc_gate_bptr_4acc_mxfp8_packed(
    X,
    WEIGHT,
    NORM,
    OUT,
    PACKED_U8,
    ROWS,
    H: tl.constexpr,
    R: tl.constexpr,
    BM: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVICT_NORM: tl.constexpr,
    EMIT_BF16: tl.constexpr,
    PACK_STRIDE_B: tl.constexpr,
    ZERO_TAIL: tl.constexpr,
):
    """4-stream HC gate matmul emitting packed MXFP8 ([fp8_vals | ue8m0_scales]) directly into PACKED_U8."""
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(ROWS, BM)
    num_pid_h = tl.cdiv(H, BH)
    num_pid_in_group = GROUP_M * num_pid_h
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_h = (pid % num_pid_in_group) // group_size_m

    x_ptr = tl.make_block_ptr(
        base=X,
        shape=(ROWS, R),
        strides=(R, 1),
        offsets=(pid_m * BM, 0),
        block_shape=(BM, BK),
        order=(1, 0),
    )
    w0_ptr = tl.make_block_ptr(
        base=WEIGHT,
        shape=(R, H),
        strides=(1, R),
        offsets=(0, pid_h * BH),
        block_shape=(BK, BH),
        order=(0, 1),
    )
    w1_ptr = tl.make_block_ptr(
        base=WEIGHT + H * R,
        shape=(R, H),
        strides=(1, R),
        offsets=(0, pid_h * BH),
        block_shape=(BK, BH),
        order=(0, 1),
    )
    w2_ptr = tl.make_block_ptr(
        base=WEIGHT + 2 * H * R,
        shape=(R, H),
        strides=(1, R),
        offsets=(0, pid_h * BH),
        block_shape=(BK, BH),
        order=(0, 1),
    )
    w3_ptr = tl.make_block_ptr(
        base=WEIGHT + 3 * H * R,
        shape=(R, H),
        strides=(1, R),
        offsets=(0, pid_h * BH),
        block_shape=(BK, BH),
        order=(0, 1),
    )

    acc0 = tl.zeros((BM, BH), dtype=tl.float32)
    acc1 = tl.zeros((BM, BH), dtype=tl.float32)
    acc2 = tl.zeros((BM, BH), dtype=tl.float32)
    acc3 = tl.zeros((BM, BH), dtype=tl.float32)
    for _ in range(0, R, BK):
        x = tl.load(x_ptr, boundary_check=(0,), padding_option="zero")
        acc0 = tl.dot(x, tl.load(w0_ptr), acc0)
        acc1 = tl.dot(x, tl.load(w1_ptr), acc1)
        acc2 = tl.dot(x, tl.load(w2_ptr), acc2)
        acc3 = tl.dot(x, tl.load(w3_ptr), acc3)
        x_ptr = tl.advance(x_ptr, (0, BK))
        w0_ptr = tl.advance(w0_ptr, (BK, 0))
        w1_ptr = tl.advance(w1_ptr, (BK, 0))
        w2_ptr = tl.advance(w2_ptr, (BK, 0))
        w3_ptr = tl.advance(w3_ptr, (BK, 0))

    m = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
    h = (pid_h * BH + tl.arange(0, BH)).to(tl.int64)
    row_mask = m[:, None] < ROWS
    norm_base = NORM + m[:, None] * (4 * H)

    g0 = tl.sigmoid(acc0.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    v0 = tl.load(
        norm_base + h[None, :],
        mask=row_mask,
        other=0,
        eviction_policy="evict_first" if EVICT_NORM else "",
    )
    total = (g0.to(tl.float32) * v0.to(tl.float32)).to(tl.bfloat16).to(tl.float32)

    g1 = tl.sigmoid(acc1.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    v1 = tl.load(
        norm_base + (H + h)[None, :],
        mask=row_mask,
        other=0,
        eviction_policy="evict_first" if EVICT_NORM else "",
    )
    total += (g1.to(tl.float32) * v1.to(tl.float32)).to(tl.bfloat16).to(tl.float32)

    g2 = tl.sigmoid(acc2.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    v2 = tl.load(
        norm_base + (2 * H + h)[None, :],
        mask=row_mask,
        other=0,
        eviction_policy="evict_first" if EVICT_NORM else "",
    )
    total += (g2.to(tl.float32) * v2.to(tl.float32)).to(tl.bfloat16).to(tl.float32)

    g3 = tl.sigmoid(acc3.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    v3 = tl.load(
        norm_base + (3 * H + h)[None, :],
        mask=row_mask,
        other=0,
        eviction_policy="evict_first" if EVICT_NORM else "",
    )
    total += (g3.to(tl.float32) * v3.to(tl.float32)).to(tl.bfloat16).to(tl.float32)

    bf16_out = (total * 0.25).to(tl.bfloat16)
    if EMIT_BF16:
        tl.store(OUT + m[:, None] * H + h[None, :], bf16_out, mask=row_mask)

    # BH == 32 is one exact MXFP8 quantization group (bit-exact with b12x reference_mxfp8).
    vals_f = tl.where(row_mask, bf16_out.to(tl.float32), 0.0)
    max_abs = tl.max(tl.abs(vals_f), axis=1)
    raw_scale = max_abs * (1.0 / 448.0)
    bits = raw_scale.to(tl.uint32, bitcast=True)
    exp_bits = bits & 0x7F800000
    mant = bits & 0x007FFFFF
    rounded_bits = tl.where(
        (mant != 0) & (exp_bits != 0x7F800000),
        (bits + 0x00800000) & 0x7F800000,
        bits,
    )
    ue8m0_i32 = tl.where(
        max_abs == 0.0, 127, ((rounded_bits >> 23) & 0xFF).to(tl.int32)
    )
    ue8m0_i32 = tl.minimum(tl.maximum(ue8m0_i32, 1), 254)
    inv_scale = tl.where(
        ue8m0_i32 == 254,
        0x00400000,
        (254 - ue8m0_i32) << 23,
    ).to(tl.float32, bitcast=True)
    q_vals_u8 = (
        tl.clamp(vals_f * inv_scale[:, None], -448.0, 448.0)
        .to(tl.float8e4nv)
        .to(tl.uint8, bitcast=True)
    )
    tl.store(
        PACKED_U8 + m[:, None] * PACK_STRIDE_B + h[None, :],
        q_vals_u8,
        mask=row_mask,
    )
    tl.store(
        PACKED_U8 + m * PACK_STRIDE_B + H + pid_h,
        ue8m0_i32.to(tl.uint8),
        mask=m < ROWS,
    )
    if ZERO_TAIL and PACK_STRIDE_B > H + H // 32:
        tail_start: tl.constexpr = H + H // 32
        tail_bytes: tl.constexpr = PACK_STRIDE_B - tail_start
        if pid_h == num_pid_h - 1:
            for off in tl.static_range(0, tail_bytes, 32):
                t = (off + tl.arange(0, 32)).to(tl.int64)
                t_mask = row_mask & (t[None, :] < tail_bytes)
                tl.store(
                    PACKED_U8 + m[:, None] * PACK_STRIDE_B + tail_start + t[None, :],
                    tl.zeros((BM, 32), dtype=tl.uint8),
                    mask=t_mask,
                )


def _is_sm120(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.get_device_capability(device) == (12, 0)


def _is_sm121(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.get_device_capability(device) == (12, 1)


# On SM121 (48-SM GB10), _hc_gate_bptr_4acc beats autotuned b12x projection_gate
# across measured pairs (H=2048, R=128), (H=2048, R=256), and (H=2560, R=320),
# while larger measured pairs (H=3072, R=384) and (H=4096, R=512) regress against
# b12x due to L2 weight reuse.
_SM121_TRITON_GATE_MAX_RANK = 320


@triton.autotune(configs=[_BPTR_4ACC_FROM_COMBINED_CONFIG], key=[])
@triton.jit(do_not_specialize=["ROWS"])
def _hc_gate_bptr_4acc_from_combined(
    X,
    WEIGHT,
    COMBINED,
    INV_RMS,
    GAIN,
    OUT_BF16,
    VALUES,
    SCALE_ROWS,
    SCALE_MMA,
    ROWS,
    H: tl.constexpr,
    S: tl.constexpr,
    R: tl.constexpr,
    BM: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    CHECK_M: tl.constexpr,
    WRITE_BF16: tl.constexpr,
    WRITE_MXFP8: tl.constexpr,
    WRITE_SCALE_ROWS: tl.constexpr,
    BROADCAST_COMBINED: tl.constexpr = False,
):
    """Register-frugal 4-stream HC gate applying RMSNorm inline from COMBINED + INV_RMS + GAIN.

    Processes one stream per outer iteration to cut accumulator register pressure and enable
    wider ``BH=128`` tiles for fused MXFP8 emission on SM121. When ``BROADCAST_COMBINED=True``,
    reads a single ``[ROWS, H]`` embedding tensor and ``[ROWS]`` inverse-RMS vector once and
    applies per-stream ``GAIN`` across all four streams.
    """
    pid = tl.program_id(0)
    num_m = tl.cdiv(ROWS, BM)
    num_n = tl.cdiv(H, BH)
    GROUP_M: tl.constexpr = 8
    num_pid_in_group = GROUP_M * num_n
    group_id = pid // num_pid_in_group
    first_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_m - first_m, GROUP_M)
    pid_n = (pid % num_pid_in_group) // group_size_m
    pid_m = first_m + ((pid % num_pid_in_group) % group_size_m)

    m0 = pid_m * BM
    h0 = pid_n * BH
    m = (m0 + tl.arange(0, BM)).to(tl.int64)
    h = h0 + tl.arange(0, BH)
    mm = m < ROWS
    mh = h < H
    mask = mm[:, None] & mh[None, :]
    m_base = m[:, None] * (S * H)

    if BROADCAST_COMBINED:
        c_bc = tl.load(COMBINED + m[:, None] * H + h[None, :], mask, other=0.0).to(tl.float32)
        ir_bc = tl.load(INV_RMS + m, mask=mm, other=0.0)[:, None]
        c_ir_bc = c_bc * ir_bc

    total = tl.zeros((BM, BH), dtype=tl.float32)
    for s in range(4):
        x_ptr = tl.make_block_ptr(X, (ROWS, R), (R, 1), (m0, 0), (BM, BK), (1, 0))
        w_ptr = tl.make_block_ptr(WEIGHT + s * H * R, (R, H), (1, R), (0, h0), (BK, BH), (0, 1))
        acc = tl.zeros((BM, BH), dtype=tl.float32)
        for _ in range(R // BK):
            if CHECK_M:
                x = tl.load(x_ptr, boundary_check=(0,), padding_option="zero")
            else:
                x = tl.load(x_ptr)
            acc = tl.dot(x, tl.load(w_ptr), acc)
            x_ptr = tl.advance(x_ptr, (0, BK))
            w_ptr = tl.advance(w_ptr, (BK, 0))
        gn = tl.load(GAIN + s * H + h, mask=mh, other=0.0)[None, :]
        if BROADCAST_COMBINED:
            n = (c_ir_bc * gn).to(tl.bfloat16).to(tl.float32)
        else:
            c = tl.load(COMBINED + m_base + (s * H + h)[None, :], mask, other=0.0, eviction_policy="evict_first")
            ir = tl.load(INV_RMS + m * S + s, mask=mm, other=0.0)[:, None]
            n = (c.to(tl.float32) * ir * gn).to(tl.bfloat16).to(tl.float32)
        g = tl.sigmoid(acc.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        total += (g * n).to(tl.bfloat16).to(tl.float32)

    out_bf16 = (total * (1.0 / S)).to(tl.bfloat16)
    if WRITE_BF16:
        tl.store(OUT_BF16 + m[:, None] * H + h[None, :], out_bf16, mask=mask, eviction_policy="evict_first")
    if WRITE_MXFP8:
        groups: tl.constexpr = H // 32
        local_g: tl.constexpr = BH // 32
        xf = tl.reshape(tl.where(mask, out_bf16.to(tl.float32), 0.0), (BM, local_g, 32))
        amax = tl.max(tl.abs(xf), axis=2)
        raw_scale = amax * (1.0 / 448.0)
        bits = raw_scale.to(tl.uint32, bitcast=True)
        exp_bits = bits & 0x7F800000
        mant = bits & 0x007FFFFF
        rounded_bits = tl.where(
            (mant != 0) & (exp_bits != 0x7F800000),
            (bits + 0x00800000) & 0x7F800000,
            bits,
        )
        ue8m0_i32 = tl.where(amax == 0.0, 127, ((rounded_bits >> 23) & 0xFF).to(tl.int32))
        ue8m0_i32 = tl.minimum(tl.maximum(ue8m0_i32, 1), 254)
        inv_scale = tl.where(
            ue8m0_i32 == 254,
            0x00400000,
            (254 - ue8m0_i32) << 23,
        ).to(tl.float32, bitcast=True)
        q = tl.clamp(xf * inv_scale[:, :, None], -448.0, 448.0).to(tl.float8e4nv)
        tl.store(
            VALUES + m[:, None] * H + h[None, :],
            tl.reshape(q, (BM, BH)),
            mask=mask,
            eviction_policy="evict_first",
        )
        grp = (h0 // 32) + tl.arange(0, local_g)
        b = ue8m0_i32.to(tl.uint8)
        gmask = mm[:, None] & (grp[None, :] < groups)
        if WRITE_SCALE_ROWS:
            tl.store(SCALE_ROWS + m[:, None] * groups + grp[None, :], b, mask=gmask)
        # Inline b12x.gemm.blockscaled.mxfp8_scale_offset so torch.compile wrap_triton
        # traces cleanly without external module-alias lookups.
        row_m = m[:, None]
        grp_g = grp[None, :]
        mma_off = (
            (row_m // 128 * ((groups + 3) // 4) + grp_g // 4) * 512
            + (row_m % 32) * 16
            + ((row_m // 32) % 4) * 4
            + (grp_g % 4)
        )
        tl.store(SCALE_MMA + mma_off, b, mask=gmask)


def _supports_triton_gate_geometry(
    rank: int,
    hidden: int,
    streams: int,
    device: torch.device,
) -> bool:
    arch_ok = _is_sm120(device) or (_is_sm121(device) and rank <= _SM121_TRITON_GATE_MAX_RANK)
    return (
        arch_ok
        and streams == 4
        and rank > 0
        and rank % 32 == 0
        and hidden > 0
        and hidden % 32 == 0
    )


def supports_triton_gate(
    rows: int,
    rank: int,
    hidden: int,
    streams: int,
    device: torch.device,
    *,
    allow_triton_gate: bool = True,
) -> bool:
    return (
        allow_triton_gate
        and rows >= 64
        and _supports_triton_gate_geometry(rank, hidden, streams, device)
    )


class PreparedHyperconnectionGate:
    def __init__(self, source, weight, normalized, output, workspace, *, session, name,
                 allow_triton_gate: bool = False, emit_mxfp8: bool = False,
                 mxfp8_pack_bf16_cols: int = 0, emit_bf16_with_mxfp8: bool = False,
                 mxfp8_output_mode: str | None = None,
                 emit_mxfp8_scale_rows: bool = True):
        rows, rank = source.shape
        hidden = output.shape[1]
        streams, remainder = divmod(normalized.shape[1], hidden)
        if remainder:
            raise ValueError("normalized width must contain complete residual streams")
        self.emit_mxfp8 = bool(emit_mxfp8)
        self._mxfp8_pack_bf16_cols = int(mxfp8_pack_bf16_cols)
        self._emit_bf16_with_mxfp8 = bool(emit_bf16_with_mxfp8)
        self._zero_mxfp8_tail = not self._emit_bf16_with_mxfp8
        if self.emit_mxfp8 and (hidden <= 0 or hidden % 32 != 0):
            raise ValueError("MXFP8 hyperconnection gate emission requires positive hidden % 32 == 0")
        self.weight, self.output, self.workspace = weight, output, workspace
        self.rows, self.rank, self.hidden, self.streams = rows, rank, hidden, streams
        self.plan = None
        self.implementation = None
        self._grid = None
        self._options = None
        self._fc_grid = None
        self._fc_options = None
        self._mxfp8_mode = None
        self._mxfp8_grid = None
        self._mxfp8_options = None
        self._mxfp8_layout = ()
        self._broadcast_embed_warmed = False

        is_sm120 = _is_sm120(source.device)
        is_sm121 = _is_sm121(source.device)
        triton_base = (
            _supports_triton_gate_geometry(rank, hidden, streams, source.device)
            and tuple(weight.shape) == (streams * hidden, rank)
            and source.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and normalized.dtype == torch.bfloat16
            and output.dtype == torch.bfloat16
            and source.is_contiguous()
            and weight.is_contiguous()
            and normalized.is_contiguous()
            and output.is_contiguous()
        )
        if self.emit_mxfp8:
            if not allow_triton_gate:
                raise ValueError("MXFP8-packed hyperconnection gate requires allow_triton_gate=True")
            min_pack_bytes = hidden + hidden // 32
            if self._mxfp8_pack_bf16_cols * 2 < min_pack_bytes:
                raise ValueError(
                    f"mxfp8_pack_bf16_cols={self._mxfp8_pack_bf16_cols} is too small for hidden={hidden}"
                )
            if not (triton_base and is_sm120 and rows >= 1):
                raise ValueError(
                    "MXFP8-packed hyperconnection gate requires SM120 4-stream contiguous BF16 "
                    "tensors with positive hidden % 32 == 0 and positive rank % 32 == 0"
                )
            self.implementation = "triton_bptr_4acc_mxfp8_packed"
            self.plan = None
            self._warmup_mxfp8_packed(source, normalized, output, emit_bf16=self._emit_bf16_with_mxfp8)
            return

        triton_eligible = allow_triton_gate and rows >= 64 and triton_base
        if triton_eligible:
            self.implementation = "triton_bptr_4acc"
            if is_sm121:
                bm = 64
                evict_norm = True
            else:
                bm = 128 if rows >= 512 else 64
                evict_norm = rows >= 4096
            bh, bk = 32, 32
            self._grid = (triton.cdiv(rows, bm) * triton.cdiv(hidden, bh), 1, 1)
            self._options = {
                "H": hidden,
                "S": streams,
                "R": rank,
                "BM": bm,
                "BH": bh,
                "BK": bk,
                "CHECK_M": rows % bm != 0,
                "EVICT_NORM": evict_norm,
            }
            warmup_triton(
                _hc_gate_bptr_4acc.fn,
                (source, weight, normalized, output, rows),
                self._grid,
                num_warps=_BPTR_4ACC_CONFIG.num_warps,
                num_stages=_BPTR_4ACC_CONFIG.num_stages,
                **self._options,
            )
            # Scoped to SM121 until physical SM120 parity and timing are qualified.
            # Only warm up from-combined kernels when rows >= 4096 (tiled combine-down regime)
            # or when MXFP8 output is explicitly requested, avoiding unused compilation on
            # smaller SM121 prefill buckets.
            if (
                (rows >= 4096 or mxfp8_output_mode in ("bf16_and_mxfp8", "mxfp8_only"))
                and rows >= 128
                and hidden % 64 == 0
                and rank in SM121_NO_NORM_RANKS
                and is_sm121
            ):
                fc_bm = 64
                fc_bh = 128 if (rows >= 4096 and hidden % 128 == 0) else 64
                self._fc_grid = (triton.cdiv(rows, fc_bm) * triton.cdiv(hidden, fc_bh), 1, 1)
                self._fc_options = {
                    "H": hidden,
                    "S": streams,
                    "R": rank,
                    "BM": fc_bm,
                    "BH": fc_bh,
                    "BK": 32,
                    "CHECK_M": rows % fc_bm != 0,
                    "WRITE_BF16": True,
                    "WRITE_MXFP8": False,
                    "WRITE_SCALE_ROWS": False,
                    "BROADCAST_COMBINED": False,
                }
                inv_rms_dummy = torch.ones((rows, streams), dtype=torch.float32, device=source.device)
                gain_dummy = torch.ones((streams * hidden,), dtype=torch.float32, device=source.device)
                dummy_vals = torch.empty((1,), dtype=torch.float8_e4m3fn, device=source.device)
                dummy_sr = torch.empty((1,), dtype=torch.uint8, device=source.device)
                dummy_sm = torch.empty((1,), dtype=torch.uint8, device=source.device)
                warmup_triton(
                    _hc_gate_bptr_4acc_from_combined.fn,
                    (
                        source, weight, normalized, inv_rms_dummy, gain_dummy,
                        output, dummy_vals, dummy_sr, dummy_sm, rows,
                    ),
                    self._fc_grid,
                    num_warps=_BPTR_4ACC_FROM_COMBINED_CONFIG.num_warps,
                    num_stages=_BPTR_4ACC_FROM_COMBINED_CONFIG.num_stages,
                    **self._fc_options,
                )
                if (
                    mxfp8_output_mode in ("bf16_and_mxfp8", "mxfp8_only")
                    and rows % 128 == 0
                    and hidden % 128 == 0
                ):
                    from b12x.quantization import mxfp8

                    shapes = mxfp8.dense_rows_storage_shapes(rows, hidden)
                    dtypes = (torch.float8_e4m3fn, torch.uint8, torch.uint8)
                    self._mxfp8_layout = tuple(zip(shapes, dtypes, strict=True))
                    self._mxfp8_mode = mxfp8_output_mode
                    mx_bm, mx_bh = _from_combined_mxfp8_tile(rows, hidden, fc_bm, fc_bh)
                    self._mxfp8_grid = (triton.cdiv(rows, mx_bm) * triton.cdiv(hidden, mx_bh), 1, 1)
                    self._mxfp8_options = {
                        **self._fc_options,
                        "BM": mx_bm,
                        "BH": mx_bh,
                        "CHECK_M": rows % mx_bm != 0,
                        "WRITE_BF16": mxfp8_output_mode == "bf16_and_mxfp8",
                        "WRITE_MXFP8": True,
                        "WRITE_SCALE_ROWS": bool(emit_mxfp8_scale_rows),
                        "BROADCAST_COMBINED": False,
                    }
                    vals_d = torch.empty(shapes[0], dtype=dtypes[0], device=source.device)
                    sr_d = (
                        torch.empty(shapes[1], dtype=dtypes[1], device=source.device)
                        if self._mxfp8_options["WRITE_SCALE_ROWS"]
                        else torch.empty((1,), dtype=dtypes[1], device=source.device)
                    )
                    sm_d = torch.empty(shapes[2], dtype=dtypes[2], device=source.device)
                    out_d = output if self._mxfp8_options["WRITE_BF16"] else torch.empty((1,), dtype=torch.bfloat16, device=source.device)
                    warmup_triton(
                        _hc_gate_bptr_4acc_from_combined.fn,
                        (source, weight, normalized, inv_rms_dummy, gain_dummy, out_d, vals_d, sr_d, sm_d, rows),
                        self._mxfp8_grid,
                        num_warps=_BPTR_4ACC_FROM_COMBINED_CONFIG.num_warps,
                        num_stages=_BPTR_4ACC_FROM_COMBINED_CONFIG.num_stages,
                        **self._mxfp8_options,
                    )
            return

        self.plan = hyperconnection_gate.plan(hyperconnection_gate.Query(
            max_rows=rows, rank=rank, hidden_size=hidden, streams=streams))

        def benchmark(state):
            inputs = benchmark_resource(session,
                ("hyperconnection_gate", str(source.device), rows, rank, hidden, streams),
                lambda: HyperconnectionGateInputs(source, normalized, output, workspace))
            return inputs.call(state, weight)

        declare(session, (self.plan.request(
            name=name,
            prepare_call=lambda state: PreparedCall(
                run=lambda: state.run(source, weight, normalized, output, workspace)),
            benchmark_call=benchmark,
        ),))

    def _warmup_mxfp8_packed(self, source, normalized, output, *, emit_bf16: bool) -> None:
        grid = (triton.cdiv(self.rows, 64) * triton.cdiv(self.hidden, 32),)
        packed_dummy = torch.empty(
            (self.rows, self._mxfp8_pack_bf16_cols * 2), dtype=torch.uint8, device=source.device
        )
        warmup_triton(
            _hc_gate_bptr_4acc_mxfp8_packed.fn,
            (source, self.weight, normalized, output, packed_dummy, self.rows),
            grid,
            H=self.hidden,
            R=self.rank,
            BM=64,
            BH=32,
            BK=32,
            GROUP_M=8,
            EVICT_NORM=(self.rows >= 4096),
            EMIT_BF16=emit_bf16,
            PACK_STRIDE_B=self._mxfp8_pack_bf16_cols * 2,
            ZERO_TAIL=self._zero_mxfp8_tail,
            num_warps=_BPTR_4ACC_CONFIG.num_warps,
            num_stages=_BPTR_4ACC_CONFIG.num_stages,
        )

    def enable_bf16_with_mxfp8(self) -> None:
        """Emit pre-quantization BF16 mixed output alongside packed MXFP8 before functional conversion."""
        if self.implementation != "triton_bptr_4acc_mxfp8_packed":
            raise RuntimeError("PreparedHyperconnectionGate was not prepared for MXFP8-packed output")
        if self._emit_bf16_with_mxfp8:
            return
        if self.output is None:
            raise RuntimeError("cannot enable BF16 emission after functional conversion")
        dev = self.output.device
        source_dummy = torch.zeros((self.rows, self.rank), dtype=torch.bfloat16, device=dev)
        norm_dummy = torch.zeros((self.rows, self.streams * self.hidden), dtype=torch.bfloat16, device=dev)
        out_dummy = torch.empty_like(self.output)
        self._warmup_mxfp8_packed(source_dummy, norm_dummy, out_dummy, emit_bf16=True)
        self._emit_bf16_with_mxfp8 = True

    def functional(self, *, session):
        self.output_shape, self.workspace_shape = tuple(self.output.shape), tuple(self.workspace.shape)
        self.output = self.workspace = None
        return self

    def _validate_source_and_residual(self, source: torch.Tensor, residual: torch.Tensor, label: str) -> None:
        if (
            source.ndim != 2
            or tuple(source.shape) != (self.rows, self.rank)
            or source.dtype != torch.bfloat16
            or not source.is_contiguous()
        ):
            raise ValueError(
                f"hyperconnection gate requires contiguous BF16 [{self.rows}, {self.rank}] source, "
                f"got {tuple(source.shape)} {source.dtype}"
            )
        expected_residual = (self.rows, self.streams * self.hidden)
        if (
            residual.ndim != 2
            or tuple(residual.shape) != expected_residual
            or residual.dtype != torch.bfloat16
            or not residual.is_contiguous()
        ):
            raise ValueError(
                f"hyperconnection gate requires contiguous BF16 {list(expected_residual)} {label} input, "
                f"got {tuple(residual.shape)} {residual.dtype}"
            )

    def _validate_from_combined_inputs(
        self, source: torch.Tensor, combined: torch.Tensor, inv_rms: torch.Tensor, gain: torch.Tensor
    ) -> None:
        self._validate_source_and_residual(source, combined, "combined")
        expected_inv_rms = (self.rows, self.streams)
        if (
            inv_rms.ndim != 2
            or tuple(inv_rms.shape) != expected_inv_rms
            or inv_rms.dtype != torch.float32
            or not inv_rms.is_contiguous()
        ):
            raise ValueError(
                f"hyperconnection gate requires contiguous FP32 {list(expected_inv_rms)} inv_rms, "
                f"got {tuple(inv_rms.shape)} {inv_rms.dtype}"
            )
        expected_gain = (self.streams * self.hidden,)
        if (
            gain.ndim != 1
            or tuple(gain.shape) != expected_gain
            or gain.dtype != torch.float32
            or not gain.is_contiguous()
        ):
            raise ValueError(
                f"hyperconnection gate requires contiguous FP32 {list(expected_gain)} gain, "
                f"got {tuple(gain.shape)} {gain.dtype}"
            )

    def __call__(self, source, normalized):
        if self.implementation == "triton_bptr_4acc_mxfp8_packed":
            raise RuntimeError("MXFP8-packed hyperconnection gate requires call_mxfp8_packed()")
        output = torch.empty(self.output_shape, dtype=normalized.dtype, device=normalized.device)
        if self.implementation == "triton_bptr_4acc":
            self._validate_source_and_residual(source, normalized, "normalized")
            torch.library.wrap_triton(_hc_gate_bptr_4acc)[self._grid](
                source, self.weight, normalized, output, self.rows, **self._options,
            )
            return output
        workspace = torch.empty(self.workspace_shape, dtype=normalized.dtype, device=normalized.device)
        return hyperconnection_gate.run(source, self.weight, normalized, out=output,
                                       workspace=workspace, plan=self.plan)

    def call_mxfp8_packed(self, source, normalized, *, pack_bf16_cols: int):
        if self.implementation != "triton_bptr_4acc_mxfp8_packed":
            raise RuntimeError("PreparedHyperconnectionGate was not prepared for MXFP8-packed output")
        if pack_bf16_cols != self._mxfp8_pack_bf16_cols:
            raise ValueError(
                f"expected pack_bf16_cols={self._mxfp8_pack_bf16_cols}, got {pack_bf16_cols}"
            )
        self._validate_source_and_residual(source, normalized, "normalized")
        rows = self.rows
        packed = torch.empty((rows, pack_bf16_cols), dtype=torch.bfloat16, device=normalized.device)
        if self._emit_bf16_with_mxfp8:
            output = torch.empty(self.output_shape, dtype=normalized.dtype, device=normalized.device)
        else:
            output = torch.empty((1,), dtype=normalized.dtype, device=normalized.device)
        grid = (triton.cdiv(rows, 64) * triton.cdiv(self.hidden, 32),)
        torch.library.wrap_triton(_hc_gate_bptr_4acc_mxfp8_packed)[grid](
            source,
            self.weight,
            normalized,
            output,
            packed.view(torch.uint8),
            rows,
            H=self.hidden,
            R=self.rank,
            BM=64,
            BH=32,
            BK=32,
            GROUP_M=8,
            EVICT_NORM=(rows >= 4096),
            EMIT_BF16=self._emit_bf16_with_mxfp8,
            PACK_STRIDE_B=pack_bf16_cols * 2,
            ZERO_TAIL=self._zero_mxfp8_tail,
        )
        return (output if self._emit_bf16_with_mxfp8 else None), packed


    @property
    def supports_from_combined(self) -> bool:
        return (
            getattr(self, "implementation", None) == "triton_bptr_4acc"
            and getattr(self, "_fc_grid", None) is not None
        )

    @property
    def outputs_mxfp8(self) -> bool:
        return getattr(self, "_mxfp8_mode", None) is not None

    def enable_bf16_output(self) -> None:
        if self._mxfp8_mode != "mxfp8_only":
            return
        self._mxfp8_mode = "bf16_and_mxfp8"
        mx_bm, mx_bh = _from_combined_mxfp8_tile(
            self.rows, self.hidden, self._mxfp8_options["BM"], self._mxfp8_options["BH"]
        )
        self._mxfp8_grid = (triton.cdiv(self.rows, mx_bm) * triton.cdiv(self.hidden, mx_bh), 1, 1)
        self._mxfp8_options = {
            **self._mxfp8_options,
            "BM": mx_bm,
            "BH": mx_bh,
            "CHECK_M": self.rows % mx_bm != 0,
            "WRITE_BF16": True,
        }
        dev = self.weight.device
        src_d = torch.empty((self.rows, self.rank), dtype=torch.bfloat16, device=dev)
        comb_d = (
            self.workspace
            if (
                self.workspace is not None
                and tuple(self.workspace.shape) == (self.rows, self.streams * self.hidden)
                and self.workspace.dtype == torch.bfloat16
                and self.workspace.device == dev
                and self.workspace.is_contiguous()
            )
            else torch.empty((self.rows, self.streams * self.hidden), dtype=torch.bfloat16, device=dev)
        )
        ir_d = torch.ones((self.rows, self.streams), dtype=torch.float32, device=dev)
        g_d = torch.ones((self.streams * self.hidden,), dtype=torch.float32, device=dev)
        out_d = (
            self.output
            if (
                self.output is not None
                and tuple(self.output.shape) == (self.rows, self.hidden)
                and self.output.dtype == torch.bfloat16
                and self.output.device == dev
                and self.output.is_contiguous()
            )
            else torch.empty((self.rows, self.hidden), dtype=torch.bfloat16, device=dev)
        )
        (vals_shape, vals_dt), (sr_shape, sr_dt), (sm_shape, sm_dt) = self._mxfp8_layout
        vals_d = torch.empty(vals_shape, dtype=vals_dt, device=dev)
        sr_d = (
            torch.empty(sr_shape, dtype=sr_dt, device=dev)
            if self._mxfp8_options["WRITE_SCALE_ROWS"]
            else torch.empty((1,), dtype=sr_dt, device=dev)
        )
        sm_d = torch.empty(sm_shape, dtype=sm_dt, device=dev)
        warmup_triton(
            _hc_gate_bptr_4acc_from_combined.fn,
            (src_d, self.weight, comb_d, ir_d, g_d, out_d, vals_d, sr_d, sm_d, self.rows),
            self._mxfp8_grid,
            num_warps=_BPTR_4ACC_FROM_COMBINED_CONFIG.num_warps,
            num_stages=_BPTR_4ACC_FROM_COMBINED_CONFIG.num_stages,
            **self._mxfp8_options,
        )
        if self._broadcast_embed_warmed:
            self.warmup_broadcast_embed_mxfp8()

    def call_from_combined(self, source, combined, inv_rms, gain):
        if not self.supports_from_combined:
            raise RuntimeError("PreparedHyperconnectionGate was not prepared for from-combined execution")
        self._validate_from_combined_inputs(source, combined, inv_rms, gain)
        output = torch.empty((self.rows, self.hidden), dtype=combined.dtype, device=combined.device)
        dummy_vals = torch.empty((1,), dtype=torch.float8_e4m3fn, device=combined.device)
        dummy_sr = torch.empty((1,), dtype=torch.uint8, device=combined.device)
        dummy_sm = torch.empty((1,), dtype=torch.uint8, device=combined.device)
        torch.library.wrap_triton(_hc_gate_bptr_4acc_from_combined)[self._fc_grid](
            source, self.weight, combined, inv_rms, gain,
            output, dummy_vals, dummy_sr, dummy_sm, self.rows, **self._fc_options,
        )
        return output

    def call_from_combined_mxfp8(
        self, source: torch.Tensor, combined: torch.Tensor, inv_rms: torch.Tensor, gain: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]]:
        """Run fused from-combined gate + MXFP8 quantization.

        Returns ``(bf16_or_dummy_output, (values, scale_rows_or_none, scale_mma))``.
        ``scale_rows_or_none`` is ``None`` when prepared with ``emit_mxfp8_scale_rows=False``
        (suitable for preencoded ``QuantizedProjection`` consumers that read only indices 0 and 2).
        """
        if not self.outputs_mxfp8:
            raise RuntimeError("PreparedHyperconnectionGate was not prepared for from-combined MXFP8 execution")
        self._validate_from_combined_inputs(source, combined, inv_rms, gain)
        if self._mxfp8_options["WRITE_BF16"]:
            output = torch.empty((self.rows, self.hidden), dtype=combined.dtype, device=combined.device)
        else:
            output = torch.empty((1,), dtype=combined.dtype, device=combined.device)
        (vals_shape, vals_dt), (sr_shape, sr_dt), (sm_shape, sm_dt) = self._mxfp8_layout
        values = torch.empty(vals_shape, dtype=vals_dt, device=combined.device)
        write_scale_rows = self._mxfp8_options["WRITE_SCALE_ROWS"]
        scale_rows = (
            torch.empty(sr_shape, dtype=sr_dt, device=combined.device)
            if write_scale_rows
            else torch.empty((1,), dtype=sr_dt, device=combined.device)
        )
        scale_mma = torch.empty(sm_shape, dtype=sm_dt, device=combined.device)
        torch.library.wrap_triton(_hc_gate_bptr_4acc_from_combined)[self._mxfp8_grid](
            source, self.weight, combined, inv_rms, gain, output,
            values, scale_rows, scale_mma, self.rows, **self._mxfp8_options,
        )
        encoded = (values, scale_rows if write_scale_rows else None, scale_mma)
        return output, encoded

    def warmup_broadcast_embed_mxfp8(self) -> None:
        """Warm up broadcast-embedding (single-stream input) from-combined MXFP8 gate."""
        if not self.outputs_mxfp8:
            return
        self._broadcast_embed_warmed = True
        dev = self.weight.device
        src_d = torch.empty((self.rows, self.rank), dtype=torch.bfloat16, device=dev)
        emb_d = torch.empty((self.rows, self.hidden), dtype=torch.bfloat16, device=dev)
        ir_d = torch.ones((self.rows,), dtype=torch.float32, device=dev)
        g_d = torch.ones((self.streams * self.hidden,), dtype=torch.float32, device=dev)
        out_d = (
            torch.empty((self.rows, self.hidden), dtype=torch.bfloat16, device=dev)
            if self._mxfp8_options["WRITE_BF16"]
            else torch.empty((1,), dtype=torch.bfloat16, device=dev)
        )
        (vals_shape, vals_dt), (sr_shape, sr_dt), (sm_shape, sm_dt) = self._mxfp8_layout
        vals_d = torch.empty(vals_shape, dtype=vals_dt, device=dev)
        sr_d = (
            torch.empty(sr_shape, dtype=sr_dt, device=dev)
            if self._mxfp8_options["WRITE_SCALE_ROWS"]
            else torch.empty((1,), dtype=sr_dt, device=dev)
        )
        sm_d = torch.empty(sm_shape, dtype=sm_dt, device=dev)
        warmup_triton(
            _hc_gate_bptr_4acc_from_combined.fn,
            (src_d, self.weight, emb_d, ir_d, g_d, out_d, vals_d, sr_d, sm_d, self.rows),
            self._mxfp8_grid,
            num_warps=_BPTR_4ACC_FROM_COMBINED_CONFIG.num_warps,
            num_stages=_BPTR_4ACC_FROM_COMBINED_CONFIG.num_stages,
            **{**self._mxfp8_options, "BROADCAST_COMBINED": True},
        )

    def call_from_embed_mxfp8(
        self, source: torch.Tensor, embed: torch.Tensor, inv_rms: torch.Tensor, gain: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]]:
        """Run fused broadcast-embedding gate + MXFP8 quantization without reading 4x residual."""
        if not self.outputs_mxfp8 or not self._broadcast_embed_warmed:
            raise RuntimeError("PreparedHyperconnectionGate was not warmed for broadcast-embedding MXFP8 execution")
        if (
            source.ndim != 2
            or tuple(source.shape) != (self.rows, self.rank)
            or source.dtype != torch.bfloat16
            or not source.is_contiguous()
        ):
            raise ValueError(
                f"hyperconnection gate requires contiguous BF16 [{self.rows}, {self.rank}] source, "
                f"got {tuple(source.shape)} {source.dtype}"
            )
        if (
            embed.ndim != 2
            or tuple(embed.shape) != (self.rows, self.hidden)
            or embed.dtype != torch.bfloat16
            or not embed.is_contiguous()
        ):
            raise ValueError(
                f"broadcast hyperconnection gate requires contiguous BF16 [{self.rows}, {self.hidden}] embed, "
                f"got {tuple(embed.shape)} {embed.dtype}"
            )
        if (
            inv_rms.ndim != 1
            or tuple(inv_rms.shape) != (self.rows,)
            or inv_rms.dtype != torch.float32
            or not inv_rms.is_contiguous()
        ):
            raise ValueError(
                f"broadcast hyperconnection gate requires contiguous FP32 [{self.rows}] inv_rms, "
                f"got {tuple(inv_rms.shape)} {inv_rms.dtype}"
            )
        expected_gain = (self.streams * self.hidden,)
        if (
            gain.ndim != 1
            or tuple(gain.shape) != expected_gain
            or gain.dtype != torch.float32
            or not gain.is_contiguous()
        ):
            raise ValueError(
                f"hyperconnection gate requires contiguous FP32 {list(expected_gain)} gain, "
                f"got {tuple(gain.shape)} {gain.dtype}"
            )
        if self._mxfp8_options["WRITE_BF16"]:
            output = torch.empty((self.rows, self.hidden), dtype=embed.dtype, device=embed.device)
        else:
            output = torch.empty((1,), dtype=embed.dtype, device=embed.device)
        (vals_shape, vals_dt), (sr_shape, sr_dt), (sm_shape, sm_dt) = self._mxfp8_layout
        values = torch.empty(vals_shape, dtype=vals_dt, device=embed.device)
        write_scale_rows = self._mxfp8_options["WRITE_SCALE_ROWS"]
        scale_rows = (
            torch.empty(sr_shape, dtype=sr_dt, device=embed.device)
            if write_scale_rows
            else torch.empty((1,), dtype=sr_dt, device=embed.device)
        )
        scale_mma = torch.empty(sm_shape, dtype=sm_dt, device=embed.device)
        torch.library.wrap_triton(_hc_gate_bptr_4acc_from_combined)[self._mxfp8_grid](
            source, self.weight, embed, inv_rms, gain, output,
            values, scale_rows, scale_mma, self.rows,
            **{**self._mxfp8_options, "BROADCAST_COMBINED": True},
        )
        encoded = (values, scale_rows if write_scale_rows else None, scale_mma)
        return output, encoded


class PreparedShardedHyperconnectionGate:
    """Reduce BF16 partial gate logits before sigmoid and the residual stream mean.

    Each rank owns matching columns of the gate weight and bottleneck activation.
    Normalized residual streams are replicated; partial and reduced logits require
    separate caller-owned BF16 storage. Collectives execute in the same order on
    every rank, including inactive rows.
    """

    def __init__(self, source, weight, normalized, output, partial_logits, logits, *,
                 runtime, coordinator, session, name):
        rows, lowrank = source.shape
        hidden = output.shape[1]
        streams, remainder = divmod(normalized.shape[1], hidden)
        if remainder or runtime is None:
            raise ValueError("sharded gates require complete residual streams and a TP collective")
        self.up = UnquantizedProjection(source, weight, partial_logits,
            session=session, name=f"{name}.up")
        self.reduce = PreparedChunkedAllReduce(partial_logits, logits, runtime=runtime,
            session=session, coordinator=coordinator, name=f"{name}.reduce")
        self.logits, self.output = logits, output
        caps = hc.Caps(device=source.device, max_tokens=rows, hidden_size=hidden,
                       streams=streams, lowrank=lowrank)
        self.plan = hc.plan(caps, invocation=FrozenMapping({"operation": "gate_mean"}))
        arguments = (normalized, logits, output)
        declare(session, (self.plan.request(name=f"{name}.mean",
            prepare_call=lambda state: PreparedCall(run=lambda: state.launch(*arguments)),
            benchmark_call=partial(hc_fixtures.benchmark_call, operation="gate_mean",
                                   arguments=arguments, kwargs={})),))

        def finalize():
            self.binding = hc.bind(self.plan, tokens=rows, normalized=normalized,
                                   bottleneck=source, block_input=output)

        register_finalizer(session, finalize)

    def functional(self, *, session):
        self.output_shape = tuple(self.output.shape)
        self.up.functional(session=session)
        self.reduce.functional(session=session)
        self.logits = self.output = None
        register_finalizer(session, lambda: setattr(self, "binding", None))
        return self

    def __call__(self, source, normalized):
        logits = self.reduce(self.up(source))
        output = torch.empty(self.output_shape, dtype=normalized.dtype, device=normalized.device)
        torch.ops.b12x.hyperconnection_gate_mean(normalized, logits, output, self.plan.handle)
        return output
