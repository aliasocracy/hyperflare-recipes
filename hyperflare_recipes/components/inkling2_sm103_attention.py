# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Native SM103 (GB300) Inkling-2 attention kernels:

- Prefill: ``local-inference-lab/tml-fa4`` (FlashAttention-4, ``page_size=64``,
  pre-sheared relative bias, ``bias_ex2_emu=True``) + fused gate/sink epilogue.
- Decode, speculative verify (``W <= 10``), and DSpark draft (``block=8``):
  Blackwell Gluon ``tcgen05`` TMA split-KV kernel with mbarrier phase conformance
  and non-zero split-KV floor.
- Unified BF16/FP8 interleaved KV page layout ``[pages, 64, 8, 2, 128]`` shared
  directly by both ``tml-fa4`` and Gluon TMA without layout conversion.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

tldevice = triton.language.extra.cuda.libdevice

PAGE_TOKENS_SM103 = 64
_FA4_BLOCK_N = 128
_VERIFY_BLOCK_M = 64
_VERIFY_STAGES = 3
_SHIFT_PAD = 512

_bw = gl.nvidia.blackwell


# ---------------------------------------------------------------------------
# 1. Pre-sheared relative bias table & Q/R L2-clip + shear kernels
# ---------------------------------------------------------------------------

def shift_rel_proj(rel_proj: torch.Tensor, is_local: bool) -> torch.Tensor:
    """Build the ``(8, d_rel + 1, extent + 512)`` shifted table for ``_qr_clip_shear_kernel``."""
    d_rel, extent = rel_proj.shape
    shift = torch.arange(8, device=rel_proj.device)[:, None]
    y = torch.arange(extent + _SHIFT_PAD, device=rel_proj.device)
    dist = shift + extent + 256 - y
    outside = (dist < 0) | (dist >= extent)
    proj = rel_proj[:, dist.clamp(0, extent - 1)].transpose(0, 1)
    pad = (dist >= extent) if is_local else torch.zeros_like(outside)
    pad = (dist < 0) | pad
    pad = torch.zeros_like(proj[:, :1]).masked_fill(pad[:, None], float("-inf"))
    return torch.cat([proj.masked_fill(outside[:, None], 0), pad], 1).contiguous()


@triton.jit
def _rsqrt_approx(x):
    return tl.inline_asm_elementwise(
        "rsqrt.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _l2_clip_block(X, Scale, heads, cols, mask, threshold, eps, tau, HAS_TAU: tl.constexpr):
    width: tl.constexpr = cols.shape[1]
    x = tl.load(X + heads * width + cols, mask, other=0).to(tl.float32)
    s = tl.load(Scale + heads * width + cols, mask, other=0).to(tl.float32)
    scaled = x * s
    sum_sq = tl.sum(scaled * scaled, axis=1)
    norm = tl.where(sum_sq > 0.0, sum_sq * _rsqrt_approx(sum_sq), 0.0)
    clipped = scaled * tl.minimum(tl.div_rn(threshold, norm + eps), 1.0)[:, None]
    if HAS_TAU:
        clipped = clipped.to(X.dtype.element_ty).to(tl.float32) * tau
    return clipped.to(X.dtype.element_ty)


@triton.jit
def _log_scaling_tau_kernel(Pos, Out, n, FLOOR: tl.constexpr, ALPHA: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    pos = tl.load(Pos + idx, idx < n, other=0)
    ratio = tl.maximum((pos + 1).to(tl.float32) * (1.0 / FLOOR), 1.0)
    tau = 1.0 + ALPHA * tldevice.log(ratio)
    tl.store(Out + idx, tau, idx < n)


def compute_log_scaling_tau(
    positions: torch.Tensor,
    n_floor: int,
    alpha: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if out is None:
        out = torch.empty(positions.shape, device=positions.device, dtype=torch.float32)
    n = positions.numel()
    _log_scaling_tau_kernel[(triton.cdiv(n, 256),)](
        positions, out, n, n_floor, alpha, 256, enable_fp_fusion=False
    )
    return out


@triton.jit
def _qr_clip_shear_kernel(
    Q,
    R,
    QScale,
    RScale,
    Tau,
    RelProj,
    QOut,
    RelOut,
    SeqIdx,
    CuSeqlensQ,
    SeqLens,
    T,
    stride_q,
    stride_r,
    q_threshold,
    r_threshold,
    eps,
    H: tl.constexpr,
    D: tl.constexpr,
    D_REL: tl.constexpr,
    E: tl.constexpr,
    W: tl.constexpr,
    HAS_TAU: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """Clip Q (pid_y == 0) and shear relative bias chunks (pid_y >= 1) over head groups (pid_z)."""
    tok = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1) - 1
    head_group = tl.program_id(2)
    if tok >= T:
        return
    E_PAD: tl.constexpr = E + 256
    heads = head_group * BLOCK_H + tl.arange(0, BLOCK_H)[:, None]
    h_mask = heads < H
    tl.extra.cuda.gdc_wait()
    tau = tl.load(Tau + tok) if HAS_TAU else 1.0
    if chunk < 0:
        q_cols = tl.arange(0, D)[None, :]
        q_val = _l2_clip_block(
            Q + tok * stride_q, QScale, heads, q_cols, h_mask, q_threshold, eps, tau, HAS_TAU
        )
        if QOut.dtype.element_ty == tl.float8e4nv:
            q_val = tl.minimum(tl.maximum(q_val.to(tl.float32), -448.0), 448.0).to(tl.float8e4nv)
        tl.store(QOut + tok * (H * D) + heads * D + q_cols, q_val, h_mask)
    else:
        r_cols = tl.arange(0, D_REL)[None, :]
        e_cols = tl.arange(0, BLOCK_E)[None, :]
        seq = tl.load(SeqIdx + tok)
        q_start = tl.load(CuSeqlensQ + seq)
        q_len = tl.load(CuSeqlensQ + seq + 1) - q_start
        q_idx = tok - q_start
        pos = tl.load(SeqLens + seq) - q_len + q_idx
        tile_end = tl.minimum((q_idx // 128 + 1) * 128, q_len)
        diag = pos + E_PAD - tl.cdiv(pos - q_idx + tile_end, 128) * 128
        diag = tl.minimum(tl.maximum(diag, E + 1), E_PAD - 1)
        r_val = _l2_clip_block(
            R + tok * stride_r, RScale, heads, r_cols, h_mask, r_threshold, eps, tau, HAS_TAU
        )
        diag8 = (diag // 8) * 8
        table = RelProj + (diag - diag8) * (D_REL + 1) * W + (E + 256 - diag8)
        col = chunk * BLOCK_E + e_cols
        proj = tl.load(table + tl.trans(r_cols) * W + col)
        pad = tl.load(table + D_REL * W + col)
        rel = tl.dot(r_val, proj) + pad.to(tl.float32)
        tl.store(RelOut + tok * (H * E_PAD) + heads * E_PAD + col, rel.to(RelOut.dtype.element_ty), h_mask)
    tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _qr_clip_shear_loop_kernel(
    Q,
    R,
    QScale,
    RScale,
    Tau,
    RelProj,
    QOut,
    RelOut,
    SeqIdx,
    CuSeqlensQ,
    SeqLens,
    T,
    stride_q,
    stride_r,
    q_threshold,
    r_threshold,
    eps,
    H: tl.constexpr,
    D: tl.constexpr,
    D_REL: tl.constexpr,
    E: tl.constexpr,
    W: tl.constexpr,
    CHUNKS: tl.constexpr,
    HAS_TAU: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """Per-(token, head_group) prefill CTA (T >= 256): clip Q and R once, then sweep relative bias chunks."""
    tok = tl.program_id(0).to(tl.int64)
    head_group = tl.program_id(1)
    if tok >= T:
        return
    E_PAD: tl.constexpr = E + 256
    heads = head_group * BLOCK_H + tl.arange(0, BLOCK_H)[:, None]
    h_mask = heads < H
    tl.extra.cuda.gdc_wait()
    tau = tl.load(Tau + tok) if HAS_TAU else 1.0

    q_cols = tl.arange(0, D)[None, :]
    q_val = _l2_clip_block(
        Q + tok * stride_q, QScale, heads, q_cols, h_mask, q_threshold, eps, tau, HAS_TAU
    )
    if QOut.dtype.element_ty == tl.float8e4nv:
        q_val = tl.minimum(tl.maximum(q_val.to(tl.float32), -448.0), 448.0).to(tl.float8e4nv)
    tl.store(QOut + tok * (H * D) + heads * D + q_cols, q_val, h_mask)

    r_cols = tl.arange(0, D_REL)[None, :]
    e_cols = tl.arange(0, BLOCK_E)[None, :]
    seq = tl.load(SeqIdx + tok)
    q_start = tl.load(CuSeqlensQ + seq)
    q_len = tl.load(CuSeqlensQ + seq + 1) - q_start
    q_idx = tok - q_start
    pos = tl.load(SeqLens + seq) - q_len + q_idx
    tile_end = tl.minimum((q_idx // 128 + 1) * 128, q_len)
    diag = pos + E_PAD - tl.cdiv(pos - q_idx + tile_end, 128) * 128
    diag = tl.minimum(tl.maximum(diag, E + 1), E_PAD - 1)
    r_val = _l2_clip_block(
        R + tok * stride_r, RScale, heads, r_cols, h_mask, r_threshold, eps, tau, HAS_TAU
    )
    diag8 = (diag // 8) * 8
    table = RelProj + (diag - diag8) * (D_REL + 1) * W + (E + 256 - diag8)
    rel_base = RelOut + tok * (H * E_PAD) + heads * E_PAD
    for chunk in tl.static_range(CHUNKS):
        col = chunk * BLOCK_E + e_cols
        proj = tl.load(table + tl.trans(r_cols) * W + col)
        pad = tl.load(table + D_REL * W + col)
        rel = tl.dot(r_val, proj) + pad.to(tl.float32)
        tl.store(rel_base + col, rel.to(RelOut.dtype.element_ty), h_mask)
    tl.extra.cuda.gdc_launch_dependents()


def qr_clip_and_shear(
    q_raw: torch.Tensor,
    r_raw: torch.Tensor,
    q_scale: torch.Tensor,
    r_scale: torch.Tensor,
    shifted_rel_proj: torch.Tensor,
    seq_idx: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cache_seqlens: torch.Tensor,
    *,
    q_out: torch.Tensor,
    rel_out: torch.Tensor,
    tau: torch.Tensor | None = None,
    q_threshold: float = 22.627416997969522,
    r_threshold: float = 8.0,
    eps: float = 1e-6,
    rel_extent: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute L2-clipped Q ``[T, H, D]`` and pre-sheared relative bias ``[T+128, H, E+256]``."""
    T, H, D = q_out.shape
    D_REL = r_scale.shape[-1]
    E_PAD = rel_extent + 256
    BLOCK_E = 128
    chunks = E_PAD // BLOCK_E
    W = shifted_rel_proj.shape[-1]
    q_2d = q_raw.reshape(T, -1)
    r_2d = r_raw.reshape(T, -1)
    tau_buf = tau if tau is not None else q_scale
    if T >= 256:
        block_h = 16 if (H >= 32 and H % 16 == 0 and H != triton.next_power_of_2(H)) else max(16, triton.next_power_of_2(H))
        h_groups = triton.cdiv(H, block_h)
        _qr_clip_shear_loop_kernel[(T, h_groups)](
            q_2d,
            r_2d,
            q_scale,
            r_scale,
            tau_buf,
            shifted_rel_proj,
            q_out,
            rel_out,
            seq_idx,
            cu_seqlens_q,
            cache_seqlens,
            T,
            q_2d.stride(0),
            r_2d.stride(0),
            q_threshold,
            r_threshold,
            eps,
            H=H,
            D=D,
            D_REL=D_REL,
            E=rel_extent,
            W=W,
            CHUNKS=chunks,
            HAS_TAU=tau is not None,
            BLOCK_H=block_h,
            BLOCK_E=BLOCK_E,
            num_warps=8,
            enable_fp_fusion=False,
            launch_pdl=True,
        )
    else:
        if T <= 64 and H >= 32:
            block_h = 16
            h_groups = triton.cdiv(H, 16)
        else:
            block_h = max(16, triton.next_power_of_2(H))
            h_groups = 1
        _qr_clip_shear_kernel[(T, 1 + chunks, h_groups)](
            q_2d,
            r_2d,
            q_scale,
            r_scale,
            tau_buf,
            shifted_rel_proj,
            q_out,
            rel_out,
            seq_idx,
            cu_seqlens_q,
            cache_seqlens,
            T,
            q_2d.stride(0),
            r_2d.stride(0),
            q_threshold,
            r_threshold,
            eps,
            H=H,
            D=D,
            D_REL=D_REL,
            E=rel_extent,
            W=W,
            HAS_TAU=tau is not None,
            BLOCK_H=block_h,
            BLOCK_E=BLOCK_E,
            num_warps=4,
            enable_fp_fusion=False,
            launch_pdl=True,
        )
    return q_out, rel_out


@triton.jit
def _prepare_prefill_subchunk_meta_kernel(
    CuQ,
    SeqLens,
    SubCuQ,
    SubSeqLens,
    start: tl.constexpr,
    sub_cap: tl.constexpr,
):
    """Derive single-request prefill sub-chunk ``cu_seqlens_q`` and ``cache_seqlens`` on-device."""
    q_len = tl.load(CuQ + 1) - tl.load(CuQ)
    s_len = tl.load(SeqLens)
    sub_len = tl.minimum(tl.maximum(q_len - start, 0), sub_cap)
    tl.store(SubCuQ, 0)
    tl.store(SubCuQ + 1, sub_len)
    tl.store(SubSeqLens, s_len - q_len + start + sub_len)


def prepare_prefill_subchunk_meta(
    cu_seqlens_q: torch.Tensor,
    cache_seqlens: torch.Tensor,
    sub_cu_q: torch.Tensor,
    sub_seq_lens: torch.Tensor,
    *,
    start: int,
    sub_cap: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Populate single-request prefill sub-chunk metadata for ``[start, start + sub_cap)``."""
    _prepare_prefill_subchunk_meta_kernel[(1,)](
        cu_seqlens_q,
        cache_seqlens,
        sub_cu_q,
        sub_seq_lens,
        start=int(start),
        sub_cap=int(sub_cap),
        num_warps=1,
    )
    return sub_cu_q, sub_seq_lens


# ---------------------------------------------------------------------------
# 2. Unified BF16/FP8 Interleaved (K|V) Paged & Ring Clip+Norm+Write / Stage / Retain
# ---------------------------------------------------------------------------

@triton.jit
def _clip_k_norm_v_vals(
    k_f32,
    v_f32,
    k_threshold,
    eps,
    D: tl.constexpr,
    IS_FP8: tl.constexpr,
):
    """Clip FP32 K to L2 threshold and apply gainless RMSNorm to FP32 V with BF16 rounding."""
    k_sq = tl.sum(k_f32 * k_f32, axis=0)
    k_norm = tl.where(k_sq > 0.0, k_sq * _rsqrt_approx(k_sq), 0.0)
    k_bf16 = (k_f32 * tl.minimum(tl.div_rn(k_threshold, k_norm + eps), 1.0)).to(tl.bfloat16)

    v_inv = tl.rsqrt(tl.sum(v_f32 * v_f32, axis=0) * (1.0 / D) + eps)
    v_bf16 = (v_f32 * v_inv).to(tl.bfloat16)

    if IS_FP8:
        k_out = tl.minimum(tl.maximum(k_bf16.to(tl.float32), -448.0), 448.0).to(tl.float8e4nv)
        v_out = tl.minimum(tl.maximum(v_bf16.to(tl.float32), -448.0), 448.0).to(tl.float8e4nv)
    else:
        k_out = k_bf16
        v_out = v_bf16
    return k_out, v_out


@triton.jit
def _clip_k_norm_v_1d(
    KPtr,
    VPtr,
    cols,
    mask,
    k_threshold,
    eps,
    D: tl.constexpr,
    IS_FP8: tl.constexpr,
):
    """Clip K to L2 threshold and apply gainless RMSNorm to V with exact BF16 intermediate rounding."""
    k_f32 = tl.load(KPtr + cols, mask=mask, other=0.0).to(tl.float32)
    v_f32 = tl.load(VPtr + cols, mask=mask, other=0.0).to(tl.float32)
    return _clip_k_norm_v_vals(k_f32, v_f32, k_threshold, eps, D=D, IS_FP8=IS_FP8)


@triton.jit
def _fused_kv_conv_clip_write_kernel(
    KIn,
    VIn,
    KWeight,
    VWeight,
    KDyn,
    VDyn,
    KHistory,
    VHistory,
    Requests,
    Positions,
    Starts,
    Lengths,
    QueryStarts,
    Slots,
    KVPool,
    TokenPageTable,
    Tau,
    KOut,
    VOut,
    KPrevious,
    VPrevious,
    k_stride_t,
    v_stride_t,
    k_ws0,
    k_ws1,
    v_ws0,
    v_ws1,
    k_ds0,
    k_ds1,
    k_ds2,
    v_ds0,
    v_ds1,
    v_ds2,
    k_hs0,
    k_hs1,
    v_hs0,
    v_hs1,
    pool_stride_row,
    pool_stride_tok,
    tpt_stride_row,
    k_out_stride_t,
    v_out_stride_t,
    num_blocks,
    k_threshold,
    eps,
    TOKENS: tl.constexpr,
    SEQS: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    WIDTH: tl.constexpr,
    DYNAMIC: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_TAU: tl.constexpr,
    LOG_FLOOR: tl.constexpr,
    LOG_ALPHA: tl.constexpr,
    IS_DECODE: tl.constexpr,
    WRITE_PREVIOUS: tl.constexpr,
    WRITE_BF16: tl.constexpr,
    WRITE_KV: tl.constexpr,
    IS_RING: tl.constexpr,
    IS_FP8: tl.constexpr,
    PAGE_TOKENS: tl.constexpr,
    RING_LEN: tl.constexpr,
    ROW_PAGES: tl.constexpr,
):
    """Fused K/V causal short convolution, global log-scaling tau, K L2-clip, V RMSNorm, and FP8 KV write.

    Executes with full PDL overlap (``gdc_wait`` at entry and ``gdc_launch_dependents``
    after stores). Each CTA processes one ``(token_or_request, kv_head)`` slice.
    """
    CHANNELS: tl.constexpr = HKV * D
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    ch = head * D + cols
    tl.extra.cuda.gdc_wait()

    if IS_DECODE:
        if HAS_TAU and head == 0 and row < TOKENS:
            pos_tau = tl.load(Positions + row)
            ratio = tl.maximum((pos_tau + 1).to(tl.float32) * (1.0 / LOG_FLOOR), 1.0)
            tl.store(Tau + row, 1.0 + LOG_ALPHA * tldevice.log(ratio))
        length = tl.load(Lengths + row)
        slot = tl.load(Slots + row).to(tl.int64)
        live = (length > 0) & (slot >= 0)
        if live:
            start = tl.load(Starts + row).to(tl.int64)
            tok = tl.load(QueryStarts + row).to(tl.int64)
            k_cur_bf16 = tl.load(KIn + tok * k_stride_t + ch, mask=mask, other=0)
            v_cur_bf16 = tl.load(VIn + tok * v_stride_t + ch, mask=mask, other=0)
            k_total = tl.full((BLOCK_D,), 0.0, tl.float32)
            v_total = tl.full((BLOCK_D,), 0.0, tl.float32)
            for tap in tl.static_range(WIDTH):
                lag = tap if DYNAMIC else WIDTH - 1 - tap
                valid = (start - lag) >= 0
                if lag == 0:
                    k_val = k_cur_bf16.to(tl.float32)
                    v_val = v_cur_bf16.to(tl.float32)
                else:
                    hist_off = slot * k_hs0 + (WIDTH - 1 - lag) * k_hs1 + ch
                    v_hist_off = slot * v_hs0 + (WIDTH - 1 - lag) * v_hs1 + ch
                    k_val = tl.load(KHistory + hist_off, mask=mask & valid, other=0).to(tl.float32)
                    v_val = tl.load(VHistory + v_hist_off, mask=mask & valid, other=0).to(tl.float32)
                if DYNAMIC:
                    kw = tl.load(KWeight + tap * k_ws0 + ch * k_ws1, mask=mask, other=0).to(tl.float32)
                    vw = tl.load(VWeight + tap * v_ws0 + ch * v_ws1, mask=mask, other=0).to(tl.float32)
                    kd = tl.load(KDyn + tok * k_ds0 + head * k_ds1 + tap * k_ds2).to(tl.float32)
                    vd = tl.load(VDyn + tok * v_ds0 + head * v_ds1 + tap * v_ds2).to(tl.float32)
                    kw = kw + kd
                    vw = vw + vd
                else:
                    kw = tl.load(KWeight + ch * k_ws0 + tap * k_ws1, mask=mask, other=0).to(tl.float32)
                    vw = tl.load(VWeight + ch * v_ws0 + tap * v_ws1, mask=mask, other=0).to(tl.float32)
                k_prod = k_val * kw
                v_prod = v_val * vw
                if tap == 0:
                    k_total = k_prod
                    v_total = v_prod
                else:
                    k_total = k_total + k_prod
                    v_total = v_total + v_prod
            k_bf16 = ((k_total + k_cur_bf16.to(tl.float32)) * SCALE).to(tl.bfloat16)
            v_bf16 = ((v_total + v_cur_bf16.to(tl.float32)) * SCALE).to(tl.bfloat16)

            for lag in tl.static_range(WIDTH - 2):
                k_older = tl.load(KHistory + slot * k_hs0 + (lag + 1) * k_hs1 + ch, mask=mask, other=0)
                v_older = tl.load(VHistory + slot * v_hs0 + (lag + 1) * v_hs1 + ch, mask=mask, other=0)
                keep_old = start - (WIDTH - 2 - lag) >= 0
                tl.store(KHistory + slot * k_hs0 + lag * k_hs1 + ch, tl.where(keep_old, k_older, 0), mask=mask)
                tl.store(VHistory + slot * v_hs0 + lag * v_hs1 + ch, tl.where(keep_old, v_older, 0), mask=mask)
            keep_cur = start >= 0
            tl.store(KHistory + slot * k_hs0 + (WIDTH - 2) * k_hs1 + ch, tl.where(keep_cur, k_cur_bf16, 0), mask=mask)
            tl.store(VHistory + slot * v_hs0 + (WIDTH - 2) * v_hs1 + ch, tl.where(keep_cur, v_cur_bf16, 0), mask=mask)

            pos = tl.load(Positions + tok).to(tl.int64)
            if WRITE_KV and pos >= 0:
                if IS_RING:
                    ring_slot = pos % RING_LEN
                    dst_row = slot * ROW_PAGES + ring_slot // PAGE_TOKENS
                    tok_in_row = ring_slot % PAGE_TOKENS
                    k_out, v_out = _clip_k_norm_v_vals(
                        tl.where(mask, k_bf16.to(tl.float32), 0.0),
                        tl.where(mask, v_bf16.to(tl.float32), 0.0),
                        k_threshold, eps, D=D, IS_FP8=IS_FP8,
                    )
                    dst = KVPool + dst_row * pool_stride_row + tok_in_row * pool_stride_tok + head * (2 * D)
                    tl.store(dst + cols, k_out, mask=mask)
                    tl.store(dst + D + cols, v_out, mask=mask)
                else:
                    page_col = pos // PAGE_TOKENS
                    if page_col < num_blocks:
                        page = tl.load(TokenPageTable + tok * tpt_stride_row + page_col).to(tl.int64)
                        if page >= 0:
                            k_out, v_out = _clip_k_norm_v_vals(
                                tl.where(mask, k_bf16.to(tl.float32), 0.0),
                                tl.where(mask, v_bf16.to(tl.float32), 0.0),
                                k_threshold, eps, D=D, IS_FP8=IS_FP8,
                            )
                            dst = KVPool + page * pool_stride_row + (pos % PAGE_TOKENS) * pool_stride_tok + head * (2 * D)
                            tl.store(dst + cols, k_out, mask=mask)
                            tl.store(dst + D + cols, v_out, mask=mask)
        tl.extra.cuda.gdc_launch_dependents()
        return

    if WRITE_PREVIOUS and row < SEQS:
        s_slot = tl.load(Slots + row).to(tl.int64)
        s_valid = (s_slot >= 0) & mask
        for lag in tl.static_range(WIDTH - 1):
            kh = tl.load(KHistory + s_slot * k_hs0 + lag * k_hs1 + ch, mask=s_valid, other=0)
            vh = tl.load(VHistory + s_slot * v_hs0 + lag * v_hs1 + ch, mask=s_valid, other=0)
            tl.store(KPrevious + (row * (WIDTH - 1) + lag) * CHANNELS + ch, kh, mask=mask)
            tl.store(VPrevious + (row * (WIDTH - 1) + lag) * CHANNELS + ch, vh, mask=mask)

    if row < TOKENS:
        if HAS_TAU and head == 0:
            pos_tau = tl.load(Positions + row)
            ratio = tl.maximum((pos_tau + 1).to(tl.float32) * (1.0 / LOG_FLOOR), 1.0)
            tl.store(Tau + row, 1.0 + LOG_ALPHA * tldevice.log(ratio))
        request = tl.load(Requests + row).to(tl.int64)
        position = tl.load(Positions + row).to(tl.int64)
        live = (position >= 0) & (request >= 0) & (request < SEQS)
        begin = tl.load(QueryStarts + request, mask=live, other=0).to(tl.int64)
        slot = tl.load(Slots + request, mask=live, other=-1).to(tl.int64)
        k_cur_bf16 = tl.load(KIn + row * k_stride_t + ch, mask=mask & live, other=0)
        v_cur_bf16 = tl.load(VIn + row * v_stride_t + ch, mask=mask & live, other=0)
        k_total = tl.full((BLOCK_D,), 0.0, tl.float32)
        v_total = tl.full((BLOCK_D,), 0.0, tl.float32)
        for tap in tl.static_range(WIDTH):
            lag = tap if DYNAMIC else WIDTH - 1 - tap
            relative = row - begin - lag
            from_batch = relative >= 0
            valid = live & (position - lag >= 0)
            k_b = tl.load(KIn + (row - lag) * k_stride_t + ch, mask=mask & valid & from_batch, other=0).to(tl.float32)
            v_b = tl.load(VIn + (row - lag) * v_stride_t + ch, mask=mask & valid & from_batch, other=0).to(tl.float32)
            hist_ok = valid & (~from_batch) & (slot >= 0)
            k_h = tl.load(
                KHistory + slot * k_hs0 + (WIDTH - 1 + relative) * k_hs1 + ch,
                mask=mask & hist_ok, other=0,
            ).to(tl.float32)
            v_h = tl.load(
                VHistory + slot * v_hs0 + (WIDTH - 1 + relative) * v_hs1 + ch,
                mask=mask & hist_ok, other=0,
            ).to(tl.float32)
            k_val = tl.where(from_batch, k_b, k_h)
            v_val = tl.where(from_batch, v_b, v_h)
            if DYNAMIC:
                kw = tl.load(KWeight + tap * k_ws0 + ch * k_ws1, mask=mask, other=0).to(tl.float32)
                vw = tl.load(VWeight + tap * v_ws0 + ch * v_ws1, mask=mask, other=0).to(tl.float32)
                kd = tl.load(KDyn + row * k_ds0 + head * k_ds1 + tap * k_ds2, mask=live, other=0).to(tl.float32)
                vd = tl.load(VDyn + row * v_ds0 + head * v_ds1 + tap * v_ds2, mask=live, other=0).to(tl.float32)
                kw = kw + kd
                vw = vw + vd
            else:
                kw = tl.load(KWeight + ch * k_ws0 + tap * k_ws1, mask=mask, other=0).to(tl.float32)
                vw = tl.load(VWeight + ch * v_ws0 + tap * v_ws1, mask=mask, other=0).to(tl.float32)
            k_prod = k_val * kw
            v_prod = v_val * vw
            if tap == 0:
                k_total = k_prod
                v_total = v_prod
            else:
                k_total = k_total + k_prod
                v_total = v_total + v_prod
        k_bf16 = tl.where(live, (k_total + k_cur_bf16.to(tl.float32)) * SCALE, 0.0).to(tl.bfloat16)
        v_bf16 = tl.where(live, (v_total + v_cur_bf16.to(tl.float32)) * SCALE, 0.0).to(tl.bfloat16)

        if WRITE_BF16:
            tl.store(KOut + row * k_out_stride_t + ch, k_bf16, mask=mask)
            tl.store(VOut + row * v_out_stride_t + ch, v_bf16, mask=mask)
        if WRITE_KV and live:
            if IS_RING:
                if slot >= 0:
                    ring_slot = position % RING_LEN
                    dst_row = slot * ROW_PAGES + ring_slot // PAGE_TOKENS
                    tok_in_row = ring_slot % PAGE_TOKENS
                    k_out, v_out = _clip_k_norm_v_vals(
                        tl.where(mask, k_bf16.to(tl.float32), 0.0),
                        tl.where(mask, v_bf16.to(tl.float32), 0.0),
                        k_threshold, eps, D=D, IS_FP8=IS_FP8,
                    )
                    dst = KVPool + dst_row * pool_stride_row + tok_in_row * pool_stride_tok + head * (2 * D)
                    tl.store(dst + cols, k_out, mask=mask)
                    tl.store(dst + D + cols, v_out, mask=mask)
            else:
                page_col = position // PAGE_TOKENS
                if page_col < num_blocks:
                    page = tl.load(TokenPageTable + row * tpt_stride_row + page_col).to(tl.int64)
                    if page >= 0:
                        k_out, v_out = _clip_k_norm_v_vals(
                            tl.where(mask, k_bf16.to(tl.float32), 0.0),
                            tl.where(mask, v_bf16.to(tl.float32), 0.0),
                            k_threshold, eps, D=D, IS_FP8=IS_FP8,
                        )
                        dst = KVPool + page * pool_stride_row + (position % PAGE_TOKENS) * pool_stride_tok + head * (2 * D)
                        tl.store(dst + cols, k_out, mask=mask)
                        tl.store(dst + D + cols, v_out, mask=mask)
    tl.extra.cuda.gdc_launch_dependents()


def fused_kv_conv_clip_write(
    key_raw: torch.Tensor,
    value_raw: torch.Tensor,
    k_weight: torch.Tensor,
    v_weight: torch.Tensor,
    k_history: torch.Tensor,
    v_history: torch.Tensor,
    metadata,
    *,
    kv_pool: torch.Tensor | None = None,
    k_dyn: torch.Tensor | None = None,
    v_dyn: torch.Tensor | None = None,
    tau_out: torch.Tensor | None = None,
    log_floor: int = 128000,
    log_alpha: float = 0.1,
    k_threshold: float = 22.627416997969522,
    eps: float = 1e-6,
    decode: bool = False,
    token_page_table: torch.Tensor | None = None,
    ring_len: int = 0,
    row_pages: int = 0,
    k_out: torch.Tensor | None = None,
    v_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Run fused K/V causal short convolution, global ``tau``, K L2-clip, V RMSNorm, and FP8 KV write.

    When ``decode=True``, updates ``k_history`` and ``v_history`` in-place and returns
    ``(None, None)``. Otherwise snapshots ``(k_previous, v_previous)`` for deferred
    ``commit()`` without modifying persistent convolution histories.
    """
    tokens = key_raw.shape[0]
    seqs = metadata.state_rows.numel()
    width = k_history.shape[1] + 1
    channels = k_history.shape[2]
    hkv = kv_pool.shape[2] if kv_pool is not None else k_dyn.shape[1] if k_dyn is not None else channels // 128
    dim = channels // hkv
    dynamic = k_dyn is not None
    if dynamic:
        assert v_dyn is not None
        kw, vw = k_weight, v_weight
        k_ds, v_ds = k_dyn.stride(), v_dyn.stride()
        kd_buf, vd_buf = k_dyn, v_dyn
    else:
        assert v_dyn is None
        kw, vw = k_weight.view(channels, width), v_weight.view(channels, width)
        k_ds = v_ds = (0, 0, 0)
        kd_buf = vd_buf = key_raw
    scale = (width * (2 if dynamic else 1) + 1) ** -0.5

    write_kv = kv_pool is not None
    write_bf16 = k_out is not None
    assert (k_out is None) == (v_out is None)
    is_ring = token_page_table is None
    if write_kv:
        page_tokens = kv_pool.shape[1]
        is_fp8 = kv_pool.dtype == torch.float8_e4m3fn
        pool_buf = kv_pool
        pool_s0, pool_s1 = kv_pool.stride(0), kv_pool.stride(1)
        if is_ring:
            assert ring_len > 0 and row_pages > 0
            tpt_buf, tpt_s0, num_blocks = metadata.positions, 0, 0
        else:
            assert token_page_table.shape[0] >= tokens and token_page_table.stride(1) == 1
            tpt_buf, tpt_s0, num_blocks = token_page_table, token_page_table.stride(0), token_page_table.shape[1]
            ring_len, row_pages = page_tokens, 1
    else:
        page_tokens, is_fp8 = 64, False
        pool_buf = key_raw
        pool_s0 = pool_s1 = 0
        tpt_buf, tpt_s0, num_blocks = metadata.positions, 0, 0
        ring_len, row_pages = page_tokens, 1

    has_tau = tau_out is not None
    tau_buf = tau_out if has_tau else metadata.positions
    if write_bf16:
        k_out_2d = k_out.reshape(tokens, channels)
        v_out_2d = v_out.reshape(tokens, channels)
        ko_s0, vo_s0 = k_out_2d.stride(0), v_out_2d.stride(0)
    else:
        k_out_2d = v_out_2d = key_raw
        ko_s0 = vo_s0 = 0

    if decode:
        assert tokens == seqs
        k_prev = v_prev = None
        kp_buf = vp_buf = key_raw
        write_prev = False
        grid = (seqs, hkv)
    else:
        k_prev = torch.empty((seqs, width - 1, channels), dtype=key_raw.dtype, device=key_raw.device)
        v_prev = torch.empty((seqs, width - 1, channels), dtype=value_raw.dtype, device=value_raw.device)
        kp_buf, vp_buf = k_prev, v_prev
        write_prev = True
        grid = (max(tokens, seqs), hkv)

    _fused_kv_conv_clip_write_kernel[grid](
        key_raw,
        value_raw,
        kw,
        vw,
        kd_buf,
        vd_buf,
        k_history,
        v_history,
        metadata.requests,
        metadata.positions,
        metadata.starts,
        metadata.lengths,
        metadata.query_start_loc,
        metadata.state_rows,
        pool_buf,
        tpt_buf,
        tau_buf,
        k_out_2d,
        v_out_2d,
        kp_buf,
        vp_buf,
        key_raw.stride(0),
        value_raw.stride(0),
        kw.stride(0),
        kw.stride(1),
        vw.stride(0),
        vw.stride(1),
        *k_ds,
        *v_ds,
        k_history.stride(0),
        k_history.stride(1),
        v_history.stride(0),
        v_history.stride(1),
        pool_s0,
        pool_s1,
        tpt_s0,
        ko_s0,
        vo_s0,
        num_blocks,
        float(k_threshold),
        float(eps),
        TOKENS=tokens,
        SEQS=seqs,
        HKV=hkv,
        D=dim,
        BLOCK_D=triton.next_power_of_2(dim),
        WIDTH=width,
        DYNAMIC=dynamic,
        SCALE=scale,
        HAS_TAU=has_tau,
        LOG_FLOOR=int(log_floor),
        LOG_ALPHA=float(log_alpha),
        IS_DECODE=decode,
        WRITE_PREVIOUS=write_prev,
        WRITE_BF16=write_bf16,
        WRITE_KV=write_kv,
        IS_RING=is_ring,
        IS_FP8=is_fp8,
        PAGE_TOKENS=page_tokens,
        RING_LEN=ring_len,
        ROW_PAGES=row_pages,
        num_warps=2,
        enable_fp_fusion=False,
        launch_pdl=True,
    )
    return k_prev, v_prev


@triton.jit
def _clip_norm_write_kv_kernel(
    KIn,
    VIn,
    KVPool,
    Positions,
    TokenPageTable,
    Requests,
    StateRows,
    k_stride_t,
    v_stride_t,
    pool_stride_row,
    pool_stride_tok,
    tpt_stride_row,
    num_blocks,
    k_threshold,
    eps,
    PAGE_TOKENS: tl.constexpr,
    RING_LEN: tl.constexpr,
    ROW_PAGES: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IS_RING: tl.constexpr,
    IS_FP8: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    pos = tl.load(Positions + tok).to(tl.int64)
    if pos < 0:
        return
    if IS_RING:
        req = tl.load(Requests + tok).to(tl.int64)
        srow = tl.load(StateRows + req).to(tl.int64)
        if srow < 0:
            return
        ring_slot = pos % RING_LEN
        dst_row = srow * ROW_PAGES + ring_slot // PAGE_TOKENS
        tok_in_row = ring_slot % PAGE_TOKENS
    else:
        page_col = pos // PAGE_TOKENS
        if page_col >= num_blocks:
            return
        page = tl.load(TokenPageTable + tok * tpt_stride_row + page_col).to(tl.int64)
        if page < 0:
            return
        dst_row = page
        tok_in_row = pos % PAGE_TOKENS
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    k_out, v_out = _clip_k_norm_v_1d(
        KIn + tok * k_stride_t + head * D,
        VIn + tok * v_stride_t + head * D,
        cols,
        mask,
        k_threshold,
        eps,
        D=D,
        IS_FP8=IS_FP8,
    )
    dst = KVPool + dst_row * pool_stride_row + tok_in_row * pool_stride_tok + head * (2 * D)
    tl.store(dst + cols, k_out, mask=mask)
    tl.store(dst + D + cols, v_out, mask=mask)


def clip_norm_write_kv(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_pool: torch.Tensor,
    positions: torch.Tensor,
    *,
    k_threshold: float,
    eps: float = 1e-6,
    token_page_table: torch.Tensor | None = None,
    requests: torch.Tensor | None = None,
    state_rows: torch.Tensor | None = None,
    ring_len: int = 0,
    row_pages: int = 0,
) -> None:
    """Single-launch K L2-clip, V gainless RMSNorm, and paged or local-ring KV write.

    Inactive rows (``positions < 0``, unmapped ``page < 0``, or ``state_rows < 0``) perform
    no writes; continuation slot ``state_rows == 0`` is active whenever ``positions >= 0``.
    """
    T = positions.numel()
    HKV = kv_pool.shape[2]
    D = kv_pool.shape[4]
    page_tokens = kv_pool.shape[1]
    is_fp8 = kv_pool.dtype == torch.float8_e4m3fn
    k_2d = key.reshape(T, HKV * D)
    v_2d = value.reshape(T, HKV * D)
    is_ring = token_page_table is None
    if is_ring:
        assert requests is not None and state_rows is not None and ring_len > 0 and row_pages > 0
        tpt_buf = positions
        tpt_stride_row = 0
        num_blocks = 0
        req_buf = requests
        srow_buf = state_rows
    else:
        assert token_page_table.shape[0] >= T and token_page_table.stride(1) == 1
        tpt_buf = token_page_table
        tpt_stride_row = token_page_table.stride(0)
        num_blocks = token_page_table.shape[1]
        req_buf = positions
        srow_buf = positions
        ring_len = page_tokens
        row_pages = 1
    _clip_norm_write_kv_kernel[(T, HKV)](
        k_2d,
        v_2d,
        kv_pool,
        positions,
        tpt_buf,
        req_buf,
        srow_buf,
        k_2d.stride(0),
        v_2d.stride(0),
        kv_pool.stride(0),
        kv_pool.stride(1),
        tpt_stride_row,
        num_blocks,
        k_threshold,
        eps,
        PAGE_TOKENS=page_tokens,
        RING_LEN=ring_len,
        ROW_PAGES=row_pages,
        HKV=HKV,
        D=D,
        BLOCK_D=triton.next_power_of_2(D),
        IS_RING=is_ring,
        IS_FP8=is_fp8,
        num_warps=2,
        enable_fp_fusion=False,
    )


@triton.jit
def _rotated_ring_kernel(
    Starts,
    Lengths,
    StateRows,
    OutPages,
    OutLengths,
    R,
    PAGE_TOKENS: tl.constexpr,
    COUNT: tl.constexpr,
    WINDOW: tl.constexpr,
    ROW_PAGES: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    rows = tl.arange(0, BLOCK_R)
    r_mask = rows < R
    start = tl.load(Starts + rows, mask=r_mask, other=0).to(tl.int64)
    length = tl.load(Lengths + rows, mask=r_mask, other=0).to(tl.int64)
    raw_srow = tl.load(StateRows + rows, mask=r_mask, other=0).to(tl.int64)
    srow = tl.maximum(raw_srow, 0)
    current = tl.maximum(start + length - 1, 0)
    # Anchor the first page from the earliest query position (start) so W>1 batches
    # do not drop the oldest visible page when current - window + 1 crosses a page boundary.
    first = tl.maximum(start - WINDOW + 1, 0) // PAGE_TOKENS
    out_len = tl.where((length > 0) & (raw_srow >= 0), current + 1 - first * PAGE_TOKENS, 0).to(tl.int32)
    tl.store(OutLengths + rows, out_len, mask=r_mask)
    cols = tl.arange(0, BLOCK_C)
    c_mask = cols < COUNT
    pages = (srow[:, None] * ROW_PAGES + (first[:, None] + cols[None, :]) % COUNT).to(tl.int32)
    tl.store(OutPages + rows[:, None] * COUNT + cols[None, :], pages, mask=r_mask[:, None] & c_mask[None, :])


def rotated_ring_table(
    starts: torch.Tensor,
    lengths: torch.Tensor,
    state_rows: torch.Tensor,
    out_pages: torch.Tensor,
    out_lengths: torch.Tensor,
    *,
    ring_len: int,
    window: int,
    row_pages: int,
    page_tokens: int = PAGE_TOKENS_SM103,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute rotated SWA ring page table and sequence lengths in one 1-CTA Triton launch."""
    R = lengths.numel()
    count = ring_len // page_tokens
    _rotated_ring_kernel[(1,)](
        starts,
        lengths,
        state_rows,
        out_pages,
        out_lengths,
        R,
        PAGE_TOKENS=page_tokens,
        COUNT=count,
        WINDOW=window,
        ROW_PAGES=row_pages,
        BLOCK_R=max(1, triton.next_power_of_2(R)),
        BLOCK_C=triton.next_power_of_2(count),
        num_warps=2,
    )
    return out_pages, out_lengths


@triton.jit
def _write_kv_interleaved_kernel(
    KIn,
    VIn,
    KVPool,
    Slots,
    k_stride_t,
    v_stride_t,
    pool_stride_row,
    pool_stride_tok,
    ROW_LEN: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    slot = tl.load(Slots + tok).to(tl.int64)
    if slot < 0:
        return
    row = slot // ROW_LEN
    tok_in_row = slot % ROW_LEN
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    k = tl.load(KIn + tok * k_stride_t + head * D + cols, mask=mask, other=0.0)
    v = tl.load(VIn + tok * v_stride_t + head * D + cols, mask=mask, other=0.0)
    if KVPool.dtype.element_ty == tl.float8e4nv:
        k = tl.minimum(tl.maximum(k.to(tl.float32), -448.0), 448.0).to(tl.float8e4nv)
        v = tl.minimum(tl.maximum(v.to(tl.float32), -448.0), 448.0).to(tl.float8e4nv)
    dst = KVPool + row * pool_stride_row + tok_in_row * pool_stride_tok + head * (2 * D)
    tl.store(dst + cols, k, mask=mask)
    tl.store(dst + D + cols, v, mask=mask)


def write_kv_interleaved(key: torch.Tensor, value: torch.Tensor, kv_pool: torch.Tensor, slots: torch.Tensor) -> None:
    """Write BF16 ``key``, ``value`` ``[T, HKV, D]`` into interleaved BF16 or FP8 ``kv_pool`` ``[R, L, HKV, 2, D]``."""
    T, HKV, D = key.shape
    row_len = kv_pool.shape[1]
    k_2d = key.reshape(T, HKV * D)
    v_2d = value.reshape(T, HKV * D)
    _write_kv_interleaved_kernel[(T, HKV)](
        k_2d, v_2d, kv_pool, slots,
        k_2d.stride(0), v_2d.stride(0), kv_pool.stride(0), kv_pool.stride(1),
        ROW_LEN=row_len, HKV=HKV, D=D, BLOCK_D=triton.next_power_of_2(D), num_warps=4,
    )


@triton.jit
def _stage_local_kv_bf16_kernel(
    KVRings,
    KIn,
    VIn,
    StateRows,
    Starts,
    Lengths,
    QueryStartLoc,
    OutKV,
    OutLengths,
    k_stride_t,
    v_stride_t,
    k_threshold,
    eps,
    RING_LEN: tl.constexpr,
    RING_ROW_STRIDE: tl.constexpr,
    WINDOW: tl.constexpr,
    CAPACITY: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    MAX_TOKENS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_J: tl.constexpr,
    IS_FP8: tl.constexpr,
    CLIP_NORM: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    j_base = tl.program_id(1).to(tl.int64) * BLOCK_J
    head = tl.program_id(2).to(tl.int64)
    start = tl.load(Starts + b).to(tl.int64)
    length = tl.load(Lengths + b).to(tl.int64)
    srow = tl.load(StateRows + b).to(tl.int64)
    active = (length > 0) & (srow >= 0)
    first = tl.maximum(start - WINDOW + 1, 0)
    if j_base == 0 and head == 0:
        out_len = tl.where(active, start - first + length, 0).to(tl.int32)
        tl.store(OutLengths + b, out_len)
    qstart = tl.load(QueryStartLoc + b).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    for step in range(BLOCK_J):
        j = j_base + step
        if j < CAPACITY:
            pos = first + j
            out_base = OutKV + ((b * CAPACITY + j) * HKV + head) * (2 * D)
            if (not active) or pos >= start + length:
                zero_vec = tl.zeros((BLOCK_D,), dtype=tl.float8e4nv if IS_FP8 else tl.bfloat16)
                tl.store(out_base + cols, zero_vec, mask=mask)
                tl.store(out_base + D + cols, zero_vec, mask=mask)
            elif pos < start:
                slot = pos % RING_LEN
                ring_base = KVRings + srow * RING_ROW_STRIDE + (slot * HKV + head) * (2 * D)
                k = tl.load(ring_base + cols, mask=mask)
                v = tl.load(ring_base + D + cols, mask=mask)
                tl.store(out_base + cols, k, mask=mask)
                tl.store(out_base + D + cols, v, mask=mask)
            else:
                tok_idx = tl.minimum(tl.maximum(qstart + pos - start, 0), MAX_TOKENS - 1)
                k_ptr = KIn + tok_idx * k_stride_t + head * D
                v_ptr = VIn + tok_idx * v_stride_t + head * D
                if CLIP_NORM:
                    k, v = _clip_k_norm_v_1d(k_ptr, v_ptr, cols, mask, k_threshold, eps, D=D, IS_FP8=IS_FP8)
                else:
                    k = tl.load(k_ptr + cols, mask=mask, other=0.0)
                    v = tl.load(v_ptr + cols, mask=mask, other=0.0)
                    if IS_FP8:
                        k = tl.minimum(tl.maximum(k.to(tl.float32), -448.0), 448.0).to(tl.float8e4nv)
                        v = tl.minimum(tl.maximum(v.to(tl.float32), -448.0), 448.0).to(tl.float8e4nv)
                tl.store(out_base + cols, k, mask=mask)
                tl.store(out_base + D + cols, v, mask=mask)


@triton.jit
def _retain_local_kv_bf16_kernel(
    KVRings,
    KIn,
    VIn,
    StateRows,
    Starts,
    Counts,
    QueryStartLoc,
    k_stride_t,
    v_stride_t,
    k_threshold,
    eps,
    RING_LEN: tl.constexpr,
    RING_ROW_STRIDE: tl.constexpr,
    RETAIN_W: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    MAX_TOKENS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_J: tl.constexpr,
    IS_FP8: tl.constexpr,
    CLIP_NORM: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    j_base = tl.program_id(1).to(tl.int64) * BLOCK_J
    head = tl.program_id(2).to(tl.int64)
    count = tl.load(Counts + b).to(tl.int64)
    srow = tl.load(StateRows + b).to(tl.int64)
    if count <= 0 or srow < 0:
        return
    offset = tl.maximum(count - RING_LEN, 0)
    if offset + j_base >= count:
        return
    start = tl.load(Starts + b).to(tl.int64)
    qstart = tl.load(QueryStartLoc + b).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    for step in range(BLOCK_J):
        j = j_base + step
        k_idx = offset + j
        if j < RETAIN_W and k_idx < count:
            pos = start + k_idx
            slot = pos % RING_LEN
            tok_idx = tl.minimum(tl.maximum(qstart + k_idx, 0), MAX_TOKENS - 1)
            k_ptr = KIn + tok_idx * k_stride_t + head * D
            v_ptr = VIn + tok_idx * v_stride_t + head * D
            if CLIP_NORM:
                k, v = _clip_k_norm_v_1d(k_ptr, v_ptr, cols, mask, k_threshold, eps, D=D, IS_FP8=IS_FP8)
            else:
                k = tl.load(k_ptr + cols, mask=mask, other=0.0)
                v = tl.load(v_ptr + cols, mask=mask, other=0.0)
                if IS_FP8:
                    k = tl.minimum(tl.maximum(k.to(tl.float32), -448.0), 448.0).to(tl.float8e4nv)
                    v = tl.minimum(tl.maximum(v.to(tl.float32), -448.0), 448.0).to(tl.float8e4nv)
            ring_base = KVRings + srow * RING_ROW_STRIDE + (slot * HKV + head) * (2 * D)
            tl.store(ring_base + cols, k, mask=mask)
            tl.store(ring_base + D + cols, v, mask=mask)


def stage_local_kv_bf16(
    kv_rings: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    state_rows: torch.Tensor,
    starts: torch.Tensor,
    lengths: torch.Tensor,
    query_start_loc: torch.Tensor,
    out_kv: torch.Tensor,
    out_lengths: torch.Tensor,
    *,
    window: int,
    ring_len: int,
    k_threshold: float | None = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stage local SWA prefix + candidate KV into contiguous interleaved BF16 or FP8 pages."""
    requests = lengths.numel()
    cap = out_kv.shape[0] // requests * out_kv.shape[1]
    HKV, D = out_kv.shape[2], out_kv.shape[4]
    tokens = key.shape[0]
    k_2d = key.reshape(tokens, HKV * D)
    v_2d = value.reshape(tokens, HKV * D)
    is_fp8 = out_kv.dtype == torch.float8_e4m3fn
    rings = kv_rings.view(out_kv.dtype)
    block_j = 16 if cap >= 64 else 1
    clip_norm = k_threshold is not None
    _stage_local_kv_bf16_kernel[(requests, triton.cdiv(cap, block_j), HKV)](
        rings, k_2d, v_2d, state_rows, starts, lengths, query_start_loc,
        out_kv, out_lengths,
        k_2d.stride(0), v_2d.stride(0),
        float(k_threshold) if clip_norm else 0.0, float(eps),
        RING_LEN=ring_len, RING_ROW_STRIDE=rings.stride(0), WINDOW=window, CAPACITY=cap,
        HKV=HKV, D=D, MAX_TOKENS=tokens, BLOCK_D=triton.next_power_of_2(D),
        BLOCK_J=block_j, IS_FP8=is_fp8, CLIP_NORM=clip_norm, num_warps=2,
        enable_fp_fusion=False,
    )
    return out_kv, out_lengths


def retain_local_kv_bf16(
    kv_rings: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    state_rows: torch.Tensor,
    starts: torch.Tensor,
    counts: torch.Tensor,
    query_start_loc: torch.Tensor,
    *,
    ring_len: int,
    max_query_tokens: int,
    kv_dtype: torch.dtype = torch.bfloat16,
    k_threshold: float | None = None,
    eps: float = 1e-6,
    hkv: int | None = None,
    head_dim: int | None = None,
) -> None:
    """Commit newly accepted K/V tokens into local BF16 or FP8 interleaved continuation rings."""
    requests = counts.numel()
    retain_w = min(max_query_tokens, ring_len)
    HKV = key.shape[1] if hkv is None else int(hkv)
    D = key.shape[2] if head_dim is None else int(head_dim)
    tokens = key.shape[0]
    k_2d = key.reshape(tokens, HKV * D)
    v_2d = value.reshape(tokens, HKV * D)
    is_fp8 = kv_dtype == torch.float8_e4m3fn
    rings = kv_rings.view(kv_dtype)
    block_j = 8 if retain_w >= 64 else 1
    clip_norm = k_threshold is not None
    _retain_local_kv_bf16_kernel[(requests, triton.cdiv(retain_w, block_j), HKV)](
        rings, k_2d, v_2d, state_rows, starts, counts, query_start_loc,
        k_2d.stride(0), v_2d.stride(0),
        float(k_threshold) if clip_norm else 0.0, float(eps),
        RING_LEN=ring_len, RING_ROW_STRIDE=rings.stride(0), RETAIN_W=retain_w,
        HKV=HKV, D=D, MAX_TOKENS=tokens, BLOCK_D=triton.next_power_of_2(D),
        BLOCK_J=block_j, IS_FP8=is_fp8, CLIP_NORM=clip_norm, num_warps=2,
        enable_fp_fusion=False,
    )


# ---------------------------------------------------------------------------
# 3. Fused Gate + Attention Sink Epilogue (for tml-fa4 prefill)
# ---------------------------------------------------------------------------

@triton.jit
def _sigmoid_fast(x):
    exp = tl.inline_asm_elementwise(
        "ex2.approx.f32 $0, $1;", "=f,f", [-x * 1.4426950408889634], dtype=tl.float32, is_pure=True, pack=1
    )
    return tl.inline_asm_elementwise(
        "rcp.approx.f32 $0, $1;", "=f,f", [exp + 1.0], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _gate_sink_kernel(
    X, Gate, LSE, Sink, Y,
    stride_x, stride_gate, stride_lse_t, stride_lse_h, stride_sink,
    H: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < H * D
    head = col // D
    x = tl.load(X + row * stride_x + col, mask, other=0.0).to(tl.float32)
    gate = tl.load(Gate + row * stride_gate + col, mask, other=0.0).to(tl.float32)
    lse = tl.load(LSE + row * stride_lse_t + head * stride_lse_h, mask, other=0.0).to(tl.float32)
    sink = tl.load(Sink + row * stride_sink + head, mask, other=0.0).to(tl.float32)
    res = x * _sigmoid_fast(gate) * _sigmoid_fast(lse - sink)
    tl.store(Y + row * H * D + col, res.to(Y.dtype.element_ty), mask)


def gate_sink(
    output: torch.Tensor,
    gate: torch.Tensor,
    lse: torch.Tensor,
    sinks: torch.Tensor,
    result: torch.Tensor,
) -> torch.Tensor:
    """Compute BF16 ``output * sigmoid(gate) * sigmoid(lse - sink)`` per head."""
    T, H = sinks.shape
    D = gate.shape[1] // H
    out_2d = output.reshape(T, H * D)
    block = 1024 if (H * D) >= 1024 else 512
    _gate_sink_kernel[(T, triton.cdiv(H * D, block))](
        out_2d, gate, lse, sinks, result,
        out_2d.stride(0), gate.stride(0), lse.stride(1), lse.stride(0), sinks.stride(0),
        H=H, D=D, BLOCK=block, num_warps=4, enable_fp_fusion=False,
    )
    return result


# ---------------------------------------------------------------------------
# 4. Blackwell Gluon tcgen05 TMA Split-KV Decode / Verify / DSpark
# ---------------------------------------------------------------------------

_EX2_ASM = tl.constexpr("ex2.approx.ftz.f32 $0, $1;")
_RCP_ASM = tl.constexpr("rcp.approx.ftz.f32 $0, $1;")
_LG2_ASM = tl.constexpr("lg2.approx.ftz.f32 $0, $1;")


@triton.jit
def _ex2(x):
    return tl.inline_asm_elementwise(_EX2_ASM, "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _lg2(x):
    return tl.inline_asm_elementwise(_LG2_ASM, "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _store_mxfp8_128(o_f32, Aq, Asf, row, head, offs_d, H: tl.constexpr, NUM_K_TILES: tl.constexpr):
    """Quantize 128 FP32 values (one head) into 4 MXFP8 (E4M3 + UE8M0) 32-element blocks in layout_128x4."""
    o_bf = o_f32.to(tl.bfloat16).to(tl.float32)
    o_g = tl.reshape(o_bf, (4, 32))
    amax = tl.max(tl.abs(o_g), axis=1)
    sf_val = amax * (1.0 / 448.0)
    val_u32 = sf_val.to(tl.uint32, bitcast=True)
    exp = (val_u32 >> 23) & 0xFF
    mant = val_u32 & 0x7FFFFF
    round_up = (mant > 0) & (exp != 0xFE) & ~((exp == 0) & (mant <= 0x400000))
    ue8m0 = tl.where(sf_val == 0.0, 0, exp + round_up.to(tl.uint32))
    inv_pow2 = ((254 - tl.minimum(ue8m0, 253)) << 23).to(tl.float32, bitcast=True)
    full_pow2 = (ue8m0 << 23).to(tl.float32, bitcast=True)
    inv_scale = tl.where(ue8m0 == 0, 0.0, tl.where(ue8m0 < 254, inv_pow2, 1.0 / full_pow2))
    q_fp8 = tl.reshape(o_g * inv_scale[:, None], (128,)).to(tl.float8e4nv)
    tl.store(Aq + row * (H * 128) + head * 128 + offs_d, q_fp8)
    m_tile = row // 128
    outer_m = row % 32
    inner_m = (row % 128) // 32
    sf_base = (m_tile * NUM_K_TILES + head) * 512 + outer_m * 16 + inner_m * 4
    tl.store(Asf + sf_base + tl.arange(0, 4), ue8m0.to(tl.uint8))


@triton.jit
def _rel_decode_combine_kernel(
    OPart, LsePart, Gate, Sink, Y, LseOut, SeqLens, CuSeqlensQ, Aq, Asf,
    num_tokens, stride_gate, stride_sink,
    H: tl.constexpr, D: tl.constexpr, NUM_SPLITS: tl.constexpr,
    BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr, GATED: tl.constexpr,
    WRITE_LSE: tl.constexpr, WRITE_MXFP8: tl.constexpr, NUM_K_TILES: tl.constexpr,
    B: tl.constexpr, BLOCK_B: tl.constexpr,
    BLOCK_N: tl.constexpr, IS_LOCAL: tl.constexpr, DRAFT: tl.constexpr,
    WINDOW: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    pid_d = tl.program_id(2)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    ends = tl.load(CuSeqlensQ + 1 + tl.arange(0, BLOCK_B), mask=tl.arange(0, BLOCK_B) < B, other=num_tokens + 1)
    req = tl.sum((row >= ends).to(tl.int32))
    y_ptrs = Y + row * H * D + head * D + offs_d
    if req >= B:
        tl.extra.cuda.gdc_wait()
        if WRITE_LSE and pid_d == 0:
            tl.store(LseOut + row * H + head, float("-inf"))
        if WRITE_MXFP8:
            tl.store(Aq + row * (H * 128) + head * 128 + offs_d, tl.zeros((BLOCK_D,), dtype=tl.float8e4nv))
            m_tile = row // 128
            outer_m = row % 32
            inner_m = (row % 128) // 32
            sf_base = (m_tile * NUM_K_TILES + head) * 512 + outer_m * 16 + inner_m * 4
            tl.store(Asf + sf_base + tl.arange(0, 4), tl.zeros((4,), dtype=tl.uint8))
        else:
            tl.store(y_ptrs, tl.zeros((BLOCK_D,), dtype=Y.dtype.element_ty))
        tl.extra.cuda.gdc_launch_dependents()
        return

    q_start = tl.load(CuSeqlensQ + req)
    q_len = tl.load(CuSeqlensQ + req + 1) - q_start
    seqlen_k = tl.load(SeqLens + req)
    pos0 = (seqlen_k - 1) if DRAFT else (seqlen_k - q_len)
    n_start = tl.maximum(pos0 - (WINDOW - 1), 0) // BLOCK_N if IS_LOCAL else 0
    n_end = tl.cdiv(seqlen_k, BLOCK_N)
    total_blocks = tl.maximum(n_end - n_start, 0)
    eff_splits = tl.minimum(NUM_SPLITS, tl.maximum(total_blocks, 1))

    if GATED:
        gate = tl.load(Gate + row * stride_gate + head * D + offs_d).to(tl.float32)
        sink = tl.load(Sink + row * stride_sink + head).to(tl.float32)
    tl.extra.cuda.gdc_wait()

    if eff_splits == 1:
        part0 = row * H + head
        lse_0 = tl.load(LsePart + part0)
        o_0 = tl.load(OPart + part0 * D + offs_d)
        if GATED or WRITE_LSE:
            lse_nat = tl.where(lse_0 == float("-inf"), float("-inf"), lse_0 * 0.6931471805599453)
            if WRITE_LSE and pid_d == 0:
                tl.store(LseOut + row * H + head, lse_nat)
            if GATED:
                o_0 = o_0 * _sigmoid_fast(gate) * _sigmoid_fast(lse_nat - sink)
        if WRITE_MXFP8:
            _store_mxfp8_128(o_0, Aq, Asf, row, head, offs_d, H=H, NUM_K_TILES=NUM_K_TILES)
        else:
            tl.store(y_ptrs, o_0.to(Y.dtype.element_ty))
        tl.extra.cuda.gdc_launch_dependents()
        return

    splits = tl.arange(0, BLOCK_S)
    part = (splits * num_tokens + row) * H + head
    lse_s = tl.load(LsePart + part, mask=splits < eff_splits, other=float("-inf"))
    lse_max = tl.max(lse_s)
    lse_max = tl.where(lse_max == float("-inf"), 0.0, lse_max)
    w = _ex2(lse_s - lse_max)
    w_sum = tl.sum(w)
    o_s = tl.load(OPart + part[:, None] * D + offs_d[None, :], mask=(w > 0.0)[:, None], other=0.0)
    o = tl.sum(o_s * (w / tl.where(w_sum == 0.0, 1.0, w_sum))[:, None], 0)
    if GATED or WRITE_LSE:
        lse = tl.where(w_sum == 0.0, float("-inf"), (_lg2(w_sum) + lse_max) * 0.6931471805599453)
        if WRITE_LSE and pid_d == 0:
            tl.store(LseOut + row * H + head, lse)
        if GATED:
            o = o * _sigmoid_fast(gate) * _sigmoid_fast(lse - sink)
    if WRITE_MXFP8:
        _store_mxfp8_128(o, Aq, Asf, row, head, offs_d, H=H, NUM_K_TILES=NUM_K_TILES)
    else:
        tl.store(y_ptrs, o.to(Y.dtype.element_ty))
    tl.extra.cuda.gdc_launch_dependents()


@gluon.jit
def _gl_ex2(x):
    return gl.inline_asm_elementwise(_EX2_ASM, "=f,f", [x], dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _gl_sigmoid(x):
    e = gl.inline_asm_elementwise(
        "ex2.approx.f32 $0, $1;", "=f,f", [-x * 1.4426950408889634], dtype=gl.float32, is_pure=True, pack=1
    )
    return gl.inline_asm_elementwise(
        "rcp.approx.f32 $0, $1;", "=f,f", [e + 1.0], dtype=gl.float32, is_pure=True, pack=1
    )


@gluon.jit
def _gl_rcp(x):
    return gl.inline_asm_elementwise(_RCP_ASM, "=f,f", [x], dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _gl_lg2(x):
    return gl.inline_asm_elementwise(_LG2_ASM, "=f,f", [x], dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _verify_load_block_tma(
    kv_desc, k_smem, v_smem, kv_ready, BlockTable, req, kv_head, stride_bt,
    n_first, eff_splits, i, page_rows, head_rows, head_cols,
    PAGE: gl.constexpr, BLOCK_N: gl.constexpr, D: gl.constexpr, STAGES: gl.constexpr,
    ELEM_BYTES: gl.constexpr,
):
    SUB: gl.constexpr = min(PAGE, BLOCK_N)
    block_table = BlockTable + req * stride_bt
    key = (n_first + i * eff_splits) * BLOCK_N
    stage = i % STAGES
    _bw.mbarrier.expect(kv_ready.index(stage), 2 * BLOCK_N * D * ELEM_BYTES)
    for t in gl.static_range(BLOCK_N // SUB):
        page = gl.load(block_table + (key + t * SUB) // PAGE)
        row = page * page_rows + kv_head * head_rows + (key + t * SUB) % PAGE
        k_dst = k_smem.index(stage).slice(t * SUB, SUB)
        v_dst = v_smem.index(stage).slice(t * SUB, SUB)
        col = kv_head * head_cols
        _bw.tma.async_load(kv_desc, [row, col], kv_ready.index(stage), k_dst)
        _bw.tma.async_load(kv_desc, [row, col + D], kv_ready.index(stage), v_dst)


@gluon.jit
def _verify_load_tma(
    kv_desc, k_smem, v_smem, kv_ready, kv_empty, BlockTable, req, kv_head, stride_bt,
    n_first, eff_splits, num_pre, num_iters, page_rows, head_rows, head_cols,
    PAGE: gl.constexpr, BLOCK_N: gl.constexpr, D: gl.constexpr, STAGES: gl.constexpr,
    ELEM_BYTES: gl.constexpr,
):
    for i in range(num_pre, num_iters):
        _bw.mbarrier.wait(kv_empty.index(i % STAGES), (i // STAGES & 1) ^ 1)
        _verify_load_block_tma(
            kv_desc, k_smem, v_smem, kv_ready, BlockTable, req, kv_head, stride_bt,
            n_first, eff_splits, i, page_rows, head_rows, head_cols, PAGE, BLOCK_N, D, STAGES, ELEM_BYTES,
        )


@gluon.jit
def _verify_p(s_tmem, b, BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr, IS_FP8: gl.constexpr):
    if IS_FP8:
        layout: gl.constexpr = _bw.TensorMemoryLayout((BLOCK_M, 4 * BLOCK_N), col_stride=1)
        p = s_tmem._reinterpret(gl.float8e4nv, [2, BLOCK_M, 4 * BLOCK_N], layout)
    else:
        layout: gl.constexpr = _bw.TensorMemoryLayout((BLOCK_M, 2 * BLOCK_N), col_stride=1)
        p = s_tmem._reinterpret(gl.bfloat16, [2, BLOCK_M, 2 * BLOCK_N], layout)
    return p.index(b).slice(0, BLOCK_N)


@gluon.jit
def _verify_mma(
    q_smem, k_smem, v_smem, s_tmem, o_tmem,
    kv_ready, kv_empty, s_ready, p_ready, o_done, o_final,
    num_iters, BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr, STAGES: gl.constexpr, IS_FP8: gl.constexpr,
):
    for i in range(num_iters + 1):
        if i < num_iters:
            stage = i % STAGES
            _bw.mbarrier.wait(kv_ready.index(stage), i // STAGES & 1)
            _bw.tcgen05_mma(
                q_smem, k_smem.index(stage).permute((1, 0)), s_tmem.index(i % 2),
                use_acc=False, mbarriers=[s_ready.index(i % 2)],
            )
        if i > 0:
            j = i - 1
            _bw.mbarrier.wait(p_ready.index(j % 2), j // 2 & 1)
            _bw.tcgen05_mma(
                _verify_p(s_tmem, j % 2, BLOCK_M, BLOCK_N, IS_FP8), v_smem.index(j % STAGES), o_tmem,
                use_acc=j > 0, mbarriers=[kv_empty.index(j % STAGES), o_done],
            )
    _bw.tcgen05_commit(o_final)


@gluon.jit
def _verify_softmax(
    s_tmem, o_tmem, s_ready, p_ready, o_done, o_final,
    Rel, OPart, LsePart, Gate, Sink, Y, stride_gate, stride_sink,
    q_start, q_len, seqlen_k, pos0, kv_head, split, eff_splits, num_tokens,
    n_first, n_bias, num_iters, softmax_scale,
    stride_rel_t, rel_base,
    H: gl.constexpr, G: gl.constexpr, D: gl.constexpr, REL: gl.constexpr, REL_PAD: gl.constexpr,
    IS_LOCAL: gl.constexpr, BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr, FA_BLOCK: gl.constexpr,
    FUSE_GATE: gl.constexpr, DRAFT: gl.constexpr, WINDOW: gl.constexpr, IS_FP8: gl.constexpr,
):
    num_warps: gl.constexpr = gl.num_warps()
    s_layout: gl.constexpr = s_tmem.index(0).get_reg_layout(num_warps)
    o_layout: gl.constexpr = o_tmem.get_reg_layout(num_warps)
    row_layout: gl.constexpr = gl.SliceLayout(1, s_layout)
    o_row_layout: gl.constexpr = gl.SliceLayout(1, o_layout)

    rows = gl.arange(0, BLOCK_M, row_layout)
    tok = rows // G
    row_valid = (rows < BLOCK_M // G * G) & (tok < q_len)
    pos = gl.full([BLOCK_M], 0, gl.int32, row_layout) + pos0 if DRAFT else pos0 + tok
    offs_n = gl.arange(0, BLOCK_N, gl.SliceLayout(0, s_layout))
    gl.static_assert(BLOCK_N == FA_BLOCK)
    head = kv_head * G + rows % G
    token = (q_start + tok).to(gl.int64)

    inv_scale = 1.0 / softmax_scale
    scale_log2 = softmax_scale * 1.4426950408889634
    MAX_OFFSET: gl.constexpr = 8.0 if IS_FP8 else 0.0
    RESCALE_MIN: gl.constexpr = -0.75 if IS_FP8 else -8.0
    m_i = gl.full([BLOCK_M], float("-inf"), gl.float32, row_layout)
    l_i = gl.full([BLOCK_M], 0.0, gl.float32, row_layout)
    if not DRAFT:
        b_row = Rel + token * stride_rel_t + head * REL_PAD - rel_base
        b_ptrs = b_row[:, None] + offs_n[None, :]
        bias_next = gl.load(
            b_ptrs + n_first * BLOCK_N,
            mask=row_valid[:, None] & (n_first >= n_bias) & (num_iters > 0),
            other=0.0,
        )
    for i in range(num_iters):
        n = n_first + i * eff_splits
        if not DRAFT:
            bias = bias_next
            bias_next = gl.load(
                b_ptrs + (n + eff_splits) * BLOCK_N,
                mask=row_valid[:, None] & (n + eff_splits >= n_bias) & (i + 1 < num_iters),
                other=0.0,
            )
        _bw.mbarrier.wait(s_ready.index(i % 2), i // 2 & 1)
        s = s_tmem.index(i % 2).load(s_layout)
        if n >= n_bias:
            if not DRAFT:
                s = gl.fma(bias.to(gl.float32), inv_scale, s)
            key0 = n * BLOCK_N
            if key0 + BLOCK_N - 1 > pos0 or (IS_LOCAL and key0 < seqlen_k - WINDOW):
                dist = pos[:, None] - (key0 + offs_n)[None, :]
                visible = dist >= 0
                if IS_LOCAL:
                    visible &= dist < WINDOW
                s = gl.where(visible, s, float("-inf"))

        m_new = gl.maximum(m_i, gl.max(s, 1))
        m_safe = gl.where(m_new == float("-inf"), 0.0, m_new)
        alpha_log2 = (m_i - m_safe) * scale_log2
        keep = alpha_log2 >= RESCALE_MIN
        alpha = gl.where(keep, 1.0, _gl_ex2(alpha_log2))
        m_use = gl.where(keep, m_i, m_safe)
        m_i = gl.where(keep, m_i, m_new)
        x = gl.fma(s, scale_log2, (MAX_OFFSET - m_use * scale_log2)[:, None])
        p = _gl_ex2(x)
        l_i = l_i * alpha + gl.sum(p, 1)
        if i > 0:
            _bw.mbarrier.wait(o_done, i - 1 & 1)
            if gl.min(alpha, 0) < 1.0:
                o = o_tmem.load(o_layout)
                o_tmem.store(o * gl.convert_layout(alpha, o_row_layout)[:, None])
        _verify_p(s_tmem, i % 2, BLOCK_M, BLOCK_N, IS_FP8).store(p.to(gl.float8e4nv if IS_FP8 else gl.bfloat16))
        _bw.mbarrier.arrive(p_ready.index(i % 2), count=1)

    gl.inline_asm_elementwise(
        "griddepcontrol.launch_dependents; // $0", "=r", [], dtype=gl.int32, is_pure=False, pack=1
    )
    empty = (l_i == 0.0) | (l_i != l_i)
    lse = gl.where(empty, float("-inf"), m_i * scale_log2 + _gl_lg2(l_i) - MAX_OFFSET)
    o_valid = gl.convert_layout(row_valid, o_row_layout)
    offs_d = gl.arange(0, D, gl.SliceLayout(0, o_layout))
    _bw.mbarrier.wait(o_final, 0)
    if num_iters > 0:
        inv_l = _gl_rcp(gl.where(empty, 1.0, l_i))
        o = o_tmem.load(o_layout) * gl.convert_layout(inv_l, o_row_layout)[:, None]
    else:
        o = gl.full([BLOCK_M, D], 0.0, gl.float32, o_layout)
    if FUSE_GATE and DRAFT:
        col = gl.convert_layout(head * D, o_row_layout)[:, None] + offs_d[None, :]
        token_o = gl.convert_layout(token, o_row_layout)[:, None]
        gl.store(Y + token_o * (H * D) + col, o.to(gl.bfloat16), mask=o_valid[:, None])
    elif FUSE_GATE:
        lse_e = gl.convert_layout(lse * 0.6931471805599453, o_row_layout)
        sink = gl.load(Sink + token * stride_sink + head, mask=row_valid, other=0.0)
        sink = gl.convert_layout(sink.to(gl.float32), o_row_layout)
        col = gl.convert_layout(head * D, o_row_layout)[:, None] + offs_d[None, :]
        token_o = gl.convert_layout(token, o_row_layout)[:, None]
        gate = gl.load(Gate + token_o * stride_gate + col, mask=o_valid[:, None], other=0.0)
        y = o * _gl_sigmoid(gate.to(gl.float32)) * _gl_sigmoid(lse_e - sink)[:, None]
        gl.store(Y + token_o * (H * D) + col, y.to(gl.bfloat16), mask=o_valid[:, None])
    else:
        out = (split * num_tokens + q_start + tok) * H + head
        gl.store(LsePart + out, lse, mask=row_valid)
        o_rows = gl.convert_layout(out, o_row_layout)
        gl.store(OPart + o_rows[:, None] * D + offs_d[None, :], o, mask=o_valid[:, None])


@gluon.jit
def _rel_verify_tma_kernel(
    Q, kv_desc, Rel, BlockTable, SeqLens, CuSeqlensQ,
    OPart, LsePart, Gate, Sink, Y,
    softmax_scale, stride_q_t, stride_rel_t, stride_bt, stride_gate, stride_sink,
    page_rows, head_rows, head_cols, num_splits, num_tokens,
    H: gl.constexpr, HKV: gl.constexpr, D: gl.constexpr, REL: gl.constexpr, REL_PAD: gl.constexpr,
    PAGE: gl.constexpr, IS_LOCAL: gl.constexpr, BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr,
    FA_BLOCK: gl.constexpr, STAGES: gl.constexpr, FUSE_GATE: gl.constexpr, DRAFT: gl.constexpr,
    WINDOW: gl.constexpr, IS_FP8: gl.constexpr,
):
    G: gl.constexpr = H // HKV
    ELEM_BYTES: gl.constexpr = 1 if IS_FP8 else 2
    KV_GL_DTYPE: gl.constexpr = gl.float8e4nv if IS_FP8 else gl.bfloat16
    split = gl.program_id(0)
    kv_head = gl.program_id(1)
    req = gl.program_id(2)
    q_start = gl.load(CuSeqlensQ + req)
    q_len = gl.load(CuSeqlensQ + req + 1) - q_start
    seqlen_k = gl.load(SeqLens + req)
    past = seqlen_k - q_len
    if DRAFT:
        pos0 = seqlen_k - 1
        n_bias = 0
    else:
        pos0 = past
        n_bias = gl.maximum(past - (REL - 1), 0) // BLOCK_N
    n_start = gl.maximum(pos0 - (WINDOW - 1), 0) // BLOCK_N if IS_LOCAL else 0
    n_end = gl.cdiv(seqlen_k, BLOCK_N)
    total_blocks = gl.maximum(n_end - n_start, 0)
    eff_splits = gl.minimum(num_splits, gl.maximum(total_blocks, 1))
    if split >= eff_splits:
        return
    n_first = n_start + split
    rel_base = gl.cdiv(seqlen_k, FA_BLOCK) * FA_BLOCK - REL_PAD
    num_iters = gl.maximum(gl.cdiv(n_end - n_first, eff_splits), 0)

    smem_layout: gl.constexpr = gl.NVMMASharedLayout(
        swizzle_byte_width=128, element_bitwidth=8 if IS_FP8 else 16
    )
    q_layout: gl.constexpr = gl.BlockedLayout(
        [1, 16 if IS_FP8 else 8], [4, 8], [gl.num_warps(), 1], [1, 0]
    )
    rows = gl.arange(0, BLOCK_M, gl.SliceLayout(1, q_layout))
    offs_d = gl.arange(0, D, gl.SliceLayout(0, q_layout))
    tok = rows // G
    row_valid = (rows < BLOCK_M // G * G) & (tok < q_len)
    token = (q_start + tok).to(gl.int64)
    q_ptrs = Q + token[:, None] * stride_q_t + (kv_head * G + rows % G)[:, None] * D

    s_layout: gl.constexpr = _bw.TensorMemoryLayout((BLOCK_M, BLOCK_N), col_stride=1)
    o_layout: gl.constexpr = _bw.TensorMemoryLayout((BLOCK_M, D), col_stride=1)
    k_smem = gl.allocate_shared_memory(KV_GL_DTYPE, [STAGES, BLOCK_N, D], smem_layout)
    v_smem = gl.allocate_shared_memory(KV_GL_DTYPE, [STAGES, BLOCK_N, D], smem_layout)
    s_tmem = _bw.allocate_tensor_memory(gl.float32, [2, BLOCK_M, BLOCK_N], s_layout)
    o_tmem = _bw.allocate_tensor_memory(gl.float32, [BLOCK_M, D], o_layout)
    bar_layout: gl.constexpr = _bw.mbarrier.MBarrierLayout()
    kv_ready = gl.allocate_shared_memory(gl.int64, [STAGES, 1], bar_layout)
    kv_empty = gl.allocate_shared_memory(gl.int64, [STAGES, 1], bar_layout)
    s_ready = gl.allocate_shared_memory(gl.int64, [2, 1], bar_layout)
    p_ready = gl.allocate_shared_memory(gl.int64, [2, 1], bar_layout)
    o_done = gl.allocate_shared_memory(gl.int64, [1], bar_layout)
    o_final = gl.allocate_shared_memory(gl.int64, [1], bar_layout)
    for k in gl.static_range(STAGES):
        _bw.mbarrier.init(kv_ready.index(k), count=1)
        _bw.mbarrier.init(kv_empty.index(k), count=1)
    for k in gl.static_range(2):
        _bw.mbarrier.init(s_ready.index(k), count=1)
        _bw.mbarrier.init(p_ready.index(k), count=1)
    _bw.mbarrier.init(o_done, count=1)
    _bw.mbarrier.init(o_final, count=1)

    _bw.fence_async_shared()
    gl.barrier()
    num_old = gl.maximum(gl.cdiv(past // BLOCK_N - n_first, eff_splits), 0)
    num_pre = gl.minimum(gl.minimum(num_old, num_iters), STAGES)
    for i in gl.static_range(STAGES):
        if i < num_pre:
            _verify_load_block_tma(
                kv_desc, k_smem, v_smem, kv_ready, BlockTable, req, kv_head, stride_bt,
                n_first, eff_splits, i, page_rows, head_rows, head_cols, PAGE, BLOCK_N, D, STAGES, ELEM_BYTES,
            )
    gl.inline_asm_elementwise(
        "griddepcontrol.wait; // $0", "=r", [], dtype=gl.int32, is_pure=False, pack=1
    )
    q = gl.load(q_ptrs + offs_d[None, :], mask=row_valid[:, None], other=0.0)
    q_smem = gl.allocate_shared_memory(KV_GL_DTYPE, [BLOCK_M, D], smem_layout, q)
    _bw.fence_async_shared()

    gl.warp_specialize(
        [
            (_verify_softmax, (
                s_tmem, o_tmem, s_ready, p_ready, o_done, o_final,
                Rel, OPart, LsePart, Gate, Sink, Y, stride_gate, stride_sink,
                q_start, q_len, seqlen_k, pos0, kv_head, split, eff_splits, num_tokens,
                n_first, n_bias, num_iters, softmax_scale,
                stride_rel_t, rel_base,
                H, G, D, REL, REL_PAD, IS_LOCAL, BLOCK_M, BLOCK_N, FA_BLOCK, FUSE_GATE, DRAFT, WINDOW, IS_FP8,
            )),
            (_verify_load_tma, (
                kv_desc, k_smem, v_smem, kv_ready, kv_empty, BlockTable, req, kv_head, stride_bt,
                n_first, eff_splits, num_pre, num_iters, page_rows, head_rows, head_cols,
                PAGE, BLOCK_N, D, STAGES, ELEM_BYTES,
            )),
            (_verify_mma, (
                q_smem, k_smem, v_smem, s_tmem, o_tmem,
                kv_ready, kv_empty, s_ready, p_ready, o_done, o_final,
                num_iters, BLOCK_M, BLOCK_N, STAGES, IS_FP8,
            )),
        ],
        [1, 1],
        [24, 24],
    )


def plan_decode_splits(
    is_local: bool,
    num_reqs: int,
    max_query_len: int,
    num_heads: int,
    num_kv_heads: int,
    window: int,
    num_sms: int,
    max_context: int | None = None,
) -> int:
    """Compute split-KV factor floored at 1 for the active compute-SM partition.

    For global layers with ``max_context >= 32768`` and ``num_reqs <= 4``, schedules
    2 CTAs per SM (``36`` splits across 8 KV heads on 144 compute SMs) to double
    concurrent TMA streams while device-side ``eff_splits`` clamping avoids idle CTAs
    at short contexts.
    """
    del num_heads
    work = num_reqs * num_kv_heads
    if is_local:
        if work <= (16 if max_query_len <= 2 else 8):
            return triton.cdiv(max(window - 1, 1), _FA4_BLOCK_N) + 1
        return 5 if work <= 16 else 3 if work <= 32 else 2 if work <= 64 else 1
    if max_context is not None and max_context >= 32768 and num_reqs <= 4:
        return max(1, (2 * num_sms) // num_kv_heads)
    return max(1, max(num_sms // work, min(num_sms // 8, 6 * num_sms // work)))


def sm103_gluon_decode_attention(
    q: torch.Tensor,
    kv_pool: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    out: torch.Tensor,
    *,
    rel_logits: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    o_part: torch.Tensor | None = None,
    lse_part: torch.Tensor | None = None,
    lse_out: torch.Tensor | None = None,
    softmax_scale: float,
    window: int = 0,
    num_splits: int = 1,
    draft: bool = False,
    mxfp8_aq: torch.Tensor | None = None,
    mxfp8_asf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run SM103 Blackwell Gluon TMA split-KV decode, verify, or DSpark block attention."""
    num_tokens, num_heads, head_dim = q.shape
    num_blocks, page, num_kv_heads = kv_pool.shape[:3]
    is_fp8 = kv_pool.dtype == torch.float8_e4m3fn
    assert kv_pool.dtype in (torch.bfloat16, torch.float8_e4m3fn) and kv_pool.shape[3:] == (2, head_dim)
    if is_fp8 and q.dtype != torch.float8_e4m3fn:
        q = q.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    key_cache = kv_pool[:, :, :, 0, :]
    value_cache = kv_pool[:, :, :, 1, :]
    assert value_cache.data_ptr() == key_cache.data_ptr() + head_dim * kv_pool.element_size()
    page_stride, slot_stride, head_stride = key_cache.stride()[:3]
    if head_stride < slot_stride:
        head_rows, head_cols = 0, head_stride
    else:
        head_rows, head_cols = head_stride // slot_stride, 0
    kv_rows = key_cache.as_strided((num_blocks * page_stride // slot_stride, slot_stride), (slot_stride, 1))
    block = [min(page, _FA4_BLOCK_N), head_dim]
    kv_desc = gluon.nvidia.hopper.TensorDescriptor.from_tensor(
        kv_rows, block, gl.NVMMASharedLayout.get_default_for(block, gl.float8e4nv if is_fp8 else gl.bfloat16)
    )
    write_lse = lse_out is not None
    # When returning LSE, route through combine so natural-log LSE is written cleanly.
    fuse_gate = (num_splits == 1) and (not write_lse)
    if draft:
        rel_buf = gate_buf = sink_buf = out
        extent = 0
    else:
        assert rel_logits is not None and gate is not None and sinks is not None
        rel_buf, gate_buf, sink_buf = rel_logits, gate, sinks
        extent = rel_logits.shape[2] - 2 * _FA4_BLOCK_N
    if o_part is None:
        o_part = q.new_empty((0 if fuse_gate else num_splits, num_tokens, num_heads, head_dim), dtype=torch.float32)
    if lse_part is None:
        lse_part = q.new_empty((0 if fuse_gate else num_splits, num_tokens, num_heads), dtype=torch.float32)
    lse_dst = lse_out if write_lse else lse_part
    num_reqs = cache_seqlens.shape[0]

    grid = (num_splits, num_kv_heads, num_reqs)
    _rel_verify_tma_kernel[grid](
        q, kv_desc, rel_buf, block_table, cache_seqlens, cu_seqlens_q,
        o_part, lse_part, gate_buf, sink_buf, out,
        softmax_scale, q.stride(0), rel_buf.stride(0), block_table.stride(0),
        gate_buf.stride(0), sink_buf.stride(0),
        page_stride // slot_stride, head_rows, head_cols,
        num_splits, num_tokens,
        H=num_heads, HKV=num_kv_heads, D=head_dim,
        REL=extent, REL_PAD=extent + 2 * _FA4_BLOCK_N,
        PAGE=page, IS_LOCAL=window > 0,
        BLOCK_M=_VERIFY_BLOCK_M, BLOCK_N=_FA4_BLOCK_N, FA_BLOCK=_FA4_BLOCK_N,
        STAGES=_VERIFY_STAGES, FUSE_GATE=fuse_gate, DRAFT=draft, WINDOW=window,
        IS_FP8=is_fp8, num_warps=4, launch_pdl=True,
    )
    if not fuse_gate:
        block_d = min(128, head_dim)
        write_mxfp8 = (
            mxfp8_aq is not None
            and mxfp8_asf is not None
            and (not draft)
            and head_dim == 128
            and block_d == 128
        )
        aq_dst = mxfp8_aq if write_mxfp8 else out
        asf_dst = mxfp8_asf if write_mxfp8 else out
        num_k_tiles = triton.cdiv((num_heads * head_dim) // 32, 4)
        num_warps = 4 if num_splits > 32 else (2 if num_splits > 16 else 1)
        _rel_decode_combine_kernel[(num_tokens, num_heads, head_dim // block_d)](
            o_part, lse_part, gate_buf, sink_buf, out, lse_dst, cache_seqlens, cu_seqlens_q,
            aq_dst, asf_dst,
            num_tokens, gate_buf.stride(0), sink_buf.stride(0),
            H=num_heads, D=head_dim, NUM_SPLITS=num_splits,
            BLOCK_S=triton.next_power_of_2(num_splits), BLOCK_D=block_d,
            GATED=not draft, WRITE_LSE=write_lse,
            WRITE_MXFP8=write_mxfp8, NUM_K_TILES=num_k_tiles,
            B=num_reqs,
            BLOCK_B=max(1, triton.next_power_of_2(num_reqs)),
            BLOCK_N=_FA4_BLOCK_N, IS_LOCAL=window > 0, DRAFT=draft, WINDOW=window,
            num_warps=num_warps, launch_pdl=True,
        )
    return out


# ---------------------------------------------------------------------------
# 5. Prefill Attention: local-inference-lab/tml-fa4 (page_size=64) + Gate/Sink
# ---------------------------------------------------------------------------

def sm103_tml_fa4_prefill_attention(
    q: torch.Tensor,
    kv_pool: torch.Tensor,
    sheared_bias: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    *,
    max_seqlen_q: int,
    softmax_scale: float,
    is_local: bool,
    window: int,
    num_splits: int = 1,
    fa4_out_f32: torch.Tensor | None = None,
    fa4_lse: torch.Tensor,
    out_bf16: torch.Tensor,
) -> torch.Tensor:
    """Run ``tml-fa4`` (page_size=64, pre-sheared bias) + fused gate/sink epilogue on SM103."""
    from flash_attn.cute.interface import _flash_attn_fwd

    assert kv_pool.shape[1] == PAGE_TOKENS_SM103, "SM103 tml-fa4 requires page_size=64"
    k_cache = kv_pool[:, :, :, 0, :]
    v_cache = kv_pool[:, :, :, 1, :]
    w_left, w_right = (window - 1, 0) if is_local else (None, None)
    if num_splits == 1 or fa4_out_f32 is None:
        fa4_out = out_bf16.view(q.shape[0], q.shape[1], q.shape[2])
        _flash_attn_fwd(
            q, k_cache, v_cache,
            bias=sheared_bias, bias_ex2_emu=True,
            cu_seqlens_q=cu_seqlens_q, seqused_k=cache_seqlens,
            max_seqlen_q=max_seqlen_q, page_table=block_table,
            softmax_scale=softmax_scale, causal=True,
            window_size_left=w_left, window_size_right=w_right,
            pack_gqa=False, num_splits=1, disable_scheduler_metadata=True,
            return_lse=True, out=fa4_out, lse=fa4_lse,
        )
        return gate_sink(fa4_out, gate, fa4_lse, sinks, out_bf16)
    _flash_attn_fwd(
        q, k_cache, v_cache,
        bias=sheared_bias, bias_ex2_emu=True,
        cu_seqlens_q=cu_seqlens_q, seqused_k=cache_seqlens,
        max_seqlen_q=max_seqlen_q, page_table=block_table,
        softmax_scale=softmax_scale, causal=True,
        window_size_left=w_left, window_size_right=w_right,
        pack_gqa=False, num_splits=num_splits, disable_scheduler_metadata=True,
        return_lse=True, out=fa4_out_f32, lse=fa4_lse,
    )
    return gate_sink(fa4_out_f32, gate, fa4_lse, sinks, out_bf16)
