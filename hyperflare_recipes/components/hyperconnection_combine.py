# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 token-major Triton hyperconnection combine-norm kernel for prefill."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ignition.preparation.triton import warmup_triton

# Bind fixed SM120 launch configurations to each kernel via single-Config autotune decorators
# so warmup_triton and wrapped whole-forward launches share identical specialization options.
_COMBINE_NORM_CONFIG = triton.Config({}, num_warps=4, num_stages=2)
_TILED_DOWN_CONFIG = triton.Config({}, num_warps=8, num_stages=3)
_TILED_REDUCE_CONFIG = triton.Config({}, num_warps=4, num_stages=2)


@triton.autotune(configs=[_COMBINE_NORM_CONFIG], key=[])
@triton.jit(do_not_specialize=["INJ_STRIDE", "SHARED_GATE_STRIDE"])
def _combine_norm_512(
    STATE,
    BLOCK,
    PROJ_SHARED,
    SHARED_GATE,
    INJ,
    GAIN,
    COMBINED,
    NORMALIZED,
    INJ_STRIDE,
    SHARED_GATE_STRIDE,
    EPS: tl.constexpr,
    H: tl.constexpr,
    S: tl.constexpr,
    EVICT_RES: tl.constexpr,
    FUSE_MLP: tl.constexpr,
):
    """Token-major 4-CTA-per-token combine_norm over unmasked 512-element chunks.

    Scheduling ``pid = token * 4 + stream`` keeps ``block_output[token]`` hot in L2 across
    all four streams instead of sweeping all tokens of stream 0 before touching stream 1.
    When ``FUSE_MLP`` is enabled, computes ``routed + shared_projected * sigmoid(shared_gate)``
    with BF16 rounding in registers, avoiding materializing the intermediate MLP sum.
    Specializes H=2560 (5x512) and H=2048 (4x512) as single-pass register-resident paths and
    supports any other positive multiple of 512 via an L2-resident two-pass static loop.
    """
    pid = tl.program_id(0).to(tl.int64)
    tok = pid // S
    stream = pid % S
    k = tl.arange(0, 512)
    b_base = tok * H
    s_base = (tok * S + stream) * H
    g_base = stream * H

    logit = tl.load(INJ + tok * INJ_STRIDE + stream).to(tl.float32)
    scale = 2.0 * tl.sigmoid(logit * (1.0 / S))

    if H == 2560:
        if FUSE_MLP:
            sg = tl.sigmoid(tl.load(SHARED_GATE + tok * SHARED_GATE_STRIDE).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            b0 = (
                tl.load(BLOCK + b_base + k).to(tl.float32)
                + (tl.load(PROJ_SHARED + b_base + k).to(tl.float32) * sg).to(tl.bfloat16).to(tl.float32)
            ).to(tl.bfloat16).to(tl.float32)
            b1 = (
                tl.load(BLOCK + b_base + 512 + k).to(tl.float32)
                + (tl.load(PROJ_SHARED + b_base + 512 + k).to(tl.float32) * sg).to(tl.bfloat16).to(tl.float32)
            ).to(tl.bfloat16).to(tl.float32)
            b2 = (
                tl.load(BLOCK + b_base + 1024 + k).to(tl.float32)
                + (tl.load(PROJ_SHARED + b_base + 1024 + k).to(tl.float32) * sg).to(tl.bfloat16).to(tl.float32)
            ).to(tl.bfloat16).to(tl.float32)
            b3 = (
                tl.load(BLOCK + b_base + 1536 + k).to(tl.float32)
                + (tl.load(PROJ_SHARED + b_base + 1536 + k).to(tl.float32) * sg).to(tl.bfloat16).to(tl.float32)
            ).to(tl.bfloat16).to(tl.float32)
            b4 = (
                tl.load(BLOCK + b_base + 2048 + k).to(tl.float32)
                + (tl.load(PROJ_SHARED + b_base + 2048 + k).to(tl.float32) * sg).to(tl.bfloat16).to(tl.float32)
            ).to(tl.bfloat16).to(tl.float32)
        else:
            b0 = tl.load(BLOCK + b_base + k).to(tl.float32)
            b1 = tl.load(BLOCK + b_base + 512 + k).to(tl.float32)
            b2 = tl.load(BLOCK + b_base + 1024 + k).to(tl.float32)
            b3 = tl.load(BLOCK + b_base + 1536 + k).to(tl.float32)
            b4 = tl.load(BLOCK + b_base + 2048 + k).to(tl.float32)

        if EVICT_RES:
            c0 = tl.fma(scale, b0, tl.load(STATE + s_base + k, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16)
            c1 = tl.fma(scale, b1, tl.load(STATE + s_base + 512 + k, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16)
            c2 = tl.fma(scale, b2, tl.load(STATE + s_base + 1024 + k, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16)
            c3 = tl.fma(scale, b3, tl.load(STATE + s_base + 1536 + k, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16)
            c4 = tl.fma(scale, b4, tl.load(STATE + s_base + 2048 + k, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16)
            tl.store(COMBINED + s_base + k, c0, eviction_policy="evict_first")
            tl.store(COMBINED + s_base + 512 + k, c1, eviction_policy="evict_first")
            tl.store(COMBINED + s_base + 1024 + k, c2, eviction_policy="evict_first")
            tl.store(COMBINED + s_base + 1536 + k, c3, eviction_policy="evict_first")
            tl.store(COMBINED + s_base + 2048 + k, c4, eviction_policy="evict_first")
        else:
            c0 = tl.fma(scale, b0, tl.load(STATE + s_base + k).to(tl.float32)).to(tl.bfloat16)
            c1 = tl.fma(scale, b1, tl.load(STATE + s_base + 512 + k).to(tl.float32)).to(tl.bfloat16)
            c2 = tl.fma(scale, b2, tl.load(STATE + s_base + 1024 + k).to(tl.float32)).to(tl.bfloat16)
            c3 = tl.fma(scale, b3, tl.load(STATE + s_base + 1536 + k).to(tl.float32)).to(tl.bfloat16)
            c4 = tl.fma(scale, b4, tl.load(STATE + s_base + 2048 + k).to(tl.float32)).to(tl.bfloat16)
            tl.store(COMBINED + s_base + k, c0)
            tl.store(COMBINED + s_base + 512 + k, c1)
            tl.store(COMBINED + s_base + 1024 + k, c2)
            tl.store(COMBINED + s_base + 1536 + k, c3)
            tl.store(COMBINED + s_base + 2048 + k, c4)

        f0, f1, f2, f3, f4 = (
            c0.to(tl.float32),
            c1.to(tl.float32),
            c2.to(tl.float32),
            c3.to(tl.float32),
            c4.to(tl.float32),
        )
        sq = tl.sum(tl.fma(f4, f4, tl.fma(f3, f3, tl.fma(f2, f2, tl.fma(f1, f1, f0 * f0)))), axis=0)
        inv_rms = tl.rsqrt(tl.fma(sq, 1.0 / H, EPS))

        tl.store(NORMALIZED + s_base + k, (f0 * inv_rms * tl.load(GAIN + g_base + k).to(tl.float32)).to(tl.bfloat16))
        tl.store(NORMALIZED + s_base + 512 + k, (f1 * inv_rms * tl.load(GAIN + g_base + 512 + k).to(tl.float32)).to(tl.bfloat16))
        tl.store(NORMALIZED + s_base + 1024 + k, (f2 * inv_rms * tl.load(GAIN + g_base + 1024 + k).to(tl.float32)).to(tl.bfloat16))
        tl.store(NORMALIZED + s_base + 1536 + k, (f3 * inv_rms * tl.load(GAIN + g_base + 1536 + k).to(tl.float32)).to(tl.bfloat16))
        tl.store(NORMALIZED + s_base + 2048 + k, (f4 * inv_rms * tl.load(GAIN + g_base + 2048 + k).to(tl.float32)).to(tl.bfloat16))
    elif H == 2048:
        if FUSE_MLP:
            sg = tl.sigmoid(tl.load(SHARED_GATE + tok * SHARED_GATE_STRIDE).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            b0 = (
                tl.load(BLOCK + b_base + k).to(tl.float32)
                + (tl.load(PROJ_SHARED + b_base + k).to(tl.float32) * sg).to(tl.bfloat16).to(tl.float32)
            ).to(tl.bfloat16).to(tl.float32)
            b1 = (
                tl.load(BLOCK + b_base + 512 + k).to(tl.float32)
                + (tl.load(PROJ_SHARED + b_base + 512 + k).to(tl.float32) * sg).to(tl.bfloat16).to(tl.float32)
            ).to(tl.bfloat16).to(tl.float32)
            b2 = (
                tl.load(BLOCK + b_base + 1024 + k).to(tl.float32)
                + (tl.load(PROJ_SHARED + b_base + 1024 + k).to(tl.float32) * sg).to(tl.bfloat16).to(tl.float32)
            ).to(tl.bfloat16).to(tl.float32)
            b3 = (
                tl.load(BLOCK + b_base + 1536 + k).to(tl.float32)
                + (tl.load(PROJ_SHARED + b_base + 1536 + k).to(tl.float32) * sg).to(tl.bfloat16).to(tl.float32)
            ).to(tl.bfloat16).to(tl.float32)
        else:
            b0 = tl.load(BLOCK + b_base + k).to(tl.float32)
            b1 = tl.load(BLOCK + b_base + 512 + k).to(tl.float32)
            b2 = tl.load(BLOCK + b_base + 1024 + k).to(tl.float32)
            b3 = tl.load(BLOCK + b_base + 1536 + k).to(tl.float32)

        if EVICT_RES:
            c0 = tl.fma(scale, b0, tl.load(STATE + s_base + k, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16)
            c1 = tl.fma(scale, b1, tl.load(STATE + s_base + 512 + k, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16)
            c2 = tl.fma(scale, b2, tl.load(STATE + s_base + 1024 + k, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16)
            c3 = tl.fma(scale, b3, tl.load(STATE + s_base + 1536 + k, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16)
            tl.store(COMBINED + s_base + k, c0, eviction_policy="evict_first")
            tl.store(COMBINED + s_base + 512 + k, c1, eviction_policy="evict_first")
            tl.store(COMBINED + s_base + 1024 + k, c2, eviction_policy="evict_first")
            tl.store(COMBINED + s_base + 1536 + k, c3, eviction_policy="evict_first")
        else:
            c0 = tl.fma(scale, b0, tl.load(STATE + s_base + k).to(tl.float32)).to(tl.bfloat16)
            c1 = tl.fma(scale, b1, tl.load(STATE + s_base + 512 + k).to(tl.float32)).to(tl.bfloat16)
            c2 = tl.fma(scale, b2, tl.load(STATE + s_base + 1024 + k).to(tl.float32)).to(tl.bfloat16)
            c3 = tl.fma(scale, b3, tl.load(STATE + s_base + 1536 + k).to(tl.float32)).to(tl.bfloat16)
            tl.store(COMBINED + s_base + k, c0)
            tl.store(COMBINED + s_base + 512 + k, c1)
            tl.store(COMBINED + s_base + 1024 + k, c2)
            tl.store(COMBINED + s_base + 1536 + k, c3)

        f0, f1, f2, f3 = (
            c0.to(tl.float32),
            c1.to(tl.float32),
            c2.to(tl.float32),
            c3.to(tl.float32),
        )
        sq = tl.sum(tl.fma(f3, f3, tl.fma(f2, f2, tl.fma(f1, f1, f0 * f0))), axis=0)
        inv_rms = tl.rsqrt(tl.fma(sq, 1.0 / H, EPS))

        tl.store(NORMALIZED + s_base + k, (f0 * inv_rms * tl.load(GAIN + g_base + k).to(tl.float32)).to(tl.bfloat16))
        tl.store(NORMALIZED + s_base + 512 + k, (f1 * inv_rms * tl.load(GAIN + g_base + 512 + k).to(tl.float32)).to(tl.bfloat16))
        tl.store(NORMALIZED + s_base + 1024 + k, (f2 * inv_rms * tl.load(GAIN + g_base + 1024 + k).to(tl.float32)).to(tl.bfloat16))
        tl.store(NORMALIZED + s_base + 1536 + k, (f3 * inv_rms * tl.load(GAIN + g_base + 1536 + k).to(tl.float32)).to(tl.bfloat16))
    else:
        if FUSE_MLP:
            sg = tl.sigmoid(tl.load(SHARED_GATE + tok * SHARED_GATE_STRIDE).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        sq_vec = tl.zeros((512,), dtype=tl.float32)
        for off in tl.static_range(0, H, 512):
            if FUSE_MLP:
                b = (
                    tl.load(BLOCK + b_base + off + k).to(tl.float32)
                    + (tl.load(PROJ_SHARED + b_base + off + k).to(tl.float32) * sg).to(tl.bfloat16).to(tl.float32)
                ).to(tl.bfloat16).to(tl.float32)
            else:
                b = tl.load(BLOCK + b_base + off + k).to(tl.float32)
            if EVICT_RES:
                st = tl.load(STATE + s_base + off + k, eviction_policy="evict_first").to(tl.float32)
            else:
                st = tl.load(STATE + s_base + off + k).to(tl.float32)
            c = tl.fma(scale, b, st).to(tl.bfloat16)
            tl.store(COMBINED + s_base + off + k, c)
            cf = c.to(tl.float32)
            sq_vec = tl.fma(cf, cf, sq_vec)
        sq = tl.sum(sq_vec, axis=0)
        inv_rms = tl.rsqrt(tl.fma(sq, 1.0 / H, EPS))
        for off in tl.static_range(0, H, 512):
            if EVICT_RES:
                cf = tl.load(COMBINED + s_base + off + k, eviction_policy="evict_first").to(tl.float32)
            else:
                cf = tl.load(COMBINED + s_base + off + k).to(tl.float32)
            tl.store(
                NORMALIZED + s_base + off + k,
                (cf * inv_rms * tl.load(GAIN + g_base + off + k).to(tl.float32)).to(tl.bfloat16),
            )


def supports_triton_combine_norm(
    tokens: int,
    device: torch.device,
    *,
    hidden: int = 2560,
    streams: int = 4,
    fuse_mlp: bool = False,
) -> bool:
    # 4 CTAs/token at 4 warps/CTA reaches full SM120 occupancy at 64 tokens (256 CTAs);
    # below 64 tokens tuned b12x _PackedCombineNorm (10 warps/CTA) + Inductor add wins,
    # and without MLP fusion b12x remains competitive when L2-hot below 1024 tokens.
    min_tokens = 64 if fuse_mlp else 1024
    return (
        device.type == "cuda"
        and torch.cuda.get_device_capability(device) == (12, 0)
        and hidden > 0
        and hidden % 512 == 0
        and streams == 4
        and tokens >= min_tokens
    )


def warmup_combine_norm(
    state: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_gain: torch.Tensor,
    combined: torch.Tensor,
    normalized: torch.Tensor,
    *,
    eps: float,
    fuse_mlp: bool = False,
) -> tuple[tuple[int, int, int], dict]:
    if state.ndim != 2 or block_output.ndim != 2:
        raise ValueError("combine_norm requires 2D state and block_output tensors")
    tokens, residual_width = state.shape
    hidden = block_output.shape[1]
    if hidden <= 0 or hidden % 512 != 0 or residual_width != 4 * hidden:
        raise ValueError(
            f"combine_norm requires positive multiple-of-512 hidden with state width 4*H, "
            f"got state {tuple(state.shape)} and block_output {tuple(block_output.shape)}"
        )
    if block_output.shape != (tokens, hidden):
        raise ValueError(
            f"combine_norm requires [{tokens}, {hidden}] block_output, got {tuple(block_output.shape)}"
        )
    if norm_gain.shape != (residual_width,):
        raise ValueError(
            f"combine_norm requires [{residual_width}] norm_gain, got {tuple(norm_gain.shape)}"
        )
    if combined.shape != state.shape or normalized.shape != state.shape:
        raise ValueError("combine_norm outputs must match state shape")
    if injection_logits.stride(1) != 1:
        raise ValueError("combine_norm requires row-contiguous injection logits")
    evict_res = 2048 < tokens <= 4096
    grid = (tokens * 4, 1, 1)
    options = {
        "EPS": float(eps),
        "H": hidden,
        "S": 4,
        "EVICT_RES": evict_res,
        "FUSE_MLP": bool(fuse_mlp),
        "enable_fp_fusion": False,
    }
    shared_gate = torch.zeros((tokens, 1), dtype=state.dtype, device=state.device)
    warmup_triton(
        _combine_norm_512.fn,
        (
            state,
            block_output,
            block_output,
            shared_gate,
            injection_logits,
            norm_gain,
            combined,
            normalized,
            injection_logits.stride(0),
            shared_gate.stride(0),
        ),
        grid,
        num_warps=_COMBINE_NORM_CONFIG.num_warps,
        num_stages=_COMBINE_NORM_CONFIG.num_stages,
        **options,
    )
    return grid, options


def launch_combine_norm(
    state: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_gain: torch.Tensor,
    *,
    grid: tuple[int, int, int],
    options: dict,
    shared_projected: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
    out_combined: torch.Tensor | None = None,
    out_normalized: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    hidden = options.get("H", 2560)
    streams = options.get("S", 4)
    if streams != 4 or hidden <= 0 or hidden % 512 != 0:
        raise ValueError(
            f"combine_norm requires S=4 and positive multiple-of-512 H, got S={streams}, H={hidden}"
        )
    residual_width = streams * hidden
    if grid[0] <= 0 or grid[0] % streams != 0:
        raise ValueError(f"combine_norm requires a positive multiple-of-4 grid, got {grid[0]}")
    expected_tokens = grid[0] // streams
    if state.shape != (expected_tokens, residual_width) or state.dtype != torch.bfloat16 or not state.is_contiguous():
        raise ValueError(
            f"combine_norm requires contiguous BF16 [{expected_tokens}, {residual_width}] state, "
            f"got {tuple(state.shape)} {state.dtype}"
        )
    if (
        block_output.shape != (expected_tokens, hidden)
        or block_output.dtype != torch.bfloat16
        or not block_output.is_contiguous()
    ):
        raise ValueError(
            f"combine_norm requires contiguous BF16 [{expected_tokens}, {hidden}] block_output, "
            f"got {tuple(block_output.shape)} {block_output.dtype}"
        )
    if (
        injection_logits.ndim != 2
        or injection_logits.shape != (expected_tokens, streams)
        or injection_logits.dtype != torch.bfloat16
        or injection_logits.stride(1) != 1
    ):
        raise ValueError(
            f"combine_norm requires row-contiguous BF16 [{expected_tokens}, {streams}] injection logits, "
            f"got {tuple(injection_logits.shape)} {injection_logits.dtype}"
        )
    if norm_gain.shape != (residual_width,) or norm_gain.dtype != torch.float32 or not norm_gain.is_contiguous():
        raise ValueError(
            f"combine_norm requires contiguous FP32 [{residual_width}] norm_gain, "
            f"got {tuple(norm_gain.shape)} {norm_gain.dtype}"
        )
    if options["FUSE_MLP"]:
        if shared_projected is None or shared_gate is None:
            raise ValueError("fused MLP combine_norm requires shared_projected and shared_gate")
        if (
            shared_projected.shape != block_output.shape
            or shared_projected.dtype != torch.bfloat16
            or not shared_projected.is_contiguous()
        ):
            raise ValueError(
                f"fused MLP combine_norm requires contiguous BF16 [{expected_tokens}, {hidden}] shared_projected"
            )
        if (
            shared_gate.ndim != 2
            or shared_gate.shape != (expected_tokens, 1)
            or shared_gate.dtype != torch.bfloat16
            or shared_gate.stride(1) != 1
        ):
            raise ValueError("fused MLP combine_norm requires row-contiguous BF16 [tokens, 1] shared_gate")
    combined = torch.empty_like(state) if out_combined is None else out_combined
    normalized = torch.empty_like(state) if out_normalized is None else out_normalized
    proj = block_output if shared_projected is None else shared_projected
    gate = injection_logits if shared_gate is None else shared_gate
    torch.library.wrap_triton(_combine_norm_512)[grid](
        state,
        block_output,
        proj,
        gate,
        injection_logits,
        norm_gain,
        combined,
        normalized,
        injection_logits.stride(0),
        gate.stride(0),
        **options,
    )
    return combined, normalized


@triton.autotune(configs=[_TILED_DOWN_CONFIG], key=[])
@triton.jit(do_not_specialize=["ROWS", "INJ_STRIDE", "SHARED_GATE_STRIDE"])
def _combine_norm_down_tiled_split4(
    STATE,
    BLOCK,
    PROJ_SHARED,
    SHARED_GATE,
    INJ,
    GAIN,
    DOWN_W,
    COMBINED,
    NORMALIZED,
    PARTIAL,
    ROWS,
    INJ_STRIDE,
    SHARED_GATE_STRIDE,
    EPS: tl.constexpr,
    H: tl.constexpr,
    S: tl.constexpr,
    DOWN_ROWS: tl.constexpr,
    OUT_ROWS: tl.constexpr,
    FUSE_MLP: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BK_P1: tl.constexpr,
    CHECK_M: tl.constexpr,
    BN0: tl.constexpr,
):
    """Fused large-batch combine_norm + hyperconnection down projection over one stream per CTA.

    Each program handles ``BM`` tokens of one residual stream in reverse token-major order
    (``pid_m = (num_m - 1) - pid // 4``, ``stream = pid % 4``) so ``BLOCK`` stays hot in L2
    across streams, ``COMBINED`` stays in L2 between Pass 1 and Pass 2, and single-use
    ``STATE`` and Pass-2 ``COMBINED`` loads use ``evict_first``. ``NORMALIZED``, ``DOWN_W``,
    and ``PARTIAL`` use normal LRU placement (avoiding ``evict_last`` pinning across
    downstream gate and MoE kernels) so low-index ``NORMALIZED`` rows written last remain
    warm in L2 for the following gate. Writes deterministic FP32 stream partials
    ``[ROWS, 4, OUT_ROWS]`` consumed by ``_reduce_down_partial_silu``.
    """
    pid = tl.program_id(0)
    num_m = tl.cdiv(ROWS, BM)
    pid_m = (num_m - 1) - (pid // S)
    stream = pid % S
    m0 = pid_m * BM
    ms = m0 + tl.arange(0, BM)
    mm = ms < ROWS
    ms64 = ms.to(tl.int64)

    logit = tl.load(INJ + ms64 * INJ_STRIDE + stream, mask=mm, other=0.0).to(tl.float32)
    scale = 2.0 * tl.sigmoid(logit * (1.0 / S))
    if FUSE_MLP:
        sg = (
            tl.sigmoid(tl.load(SHARED_GATE + ms64 * SHARED_GATE_STRIDE, mask=mm, other=0.0).to(tl.float32))
            .to(tl.bfloat16)
            .to(tl.float32)
        )
    else:
        sg = tl.zeros((BM,), dtype=tl.float32)
    g_base = stream * H

    # Pass 1: combine residual stream into L2-hot COMBINED and accumulate FP32 sum of squares.
    st_ptr = tl.make_block_ptr(STATE + stream * H, (ROWS, H), (S * H, 1), (m0, 0), (BM, BK_P1), (1, 0))
    blk_ptr = tl.make_block_ptr(BLOCK, (ROWS, H), (H, 1), (m0, 0), (BM, BK_P1), (1, 0))
    cb_ptr = tl.make_block_ptr(COMBINED + stream * H, (ROWS, H), (S * H, 1), (m0, 0), (BM, BK_P1), (1, 0))
    if FUSE_MLP:
        sh_ptr = tl.make_block_ptr(PROJ_SHARED, (ROWS, H), (H, 1), (m0, 0), (BM, BK_P1), (1, 0))
    sq = tl.zeros((BM,), dtype=tl.float32)
    for _ in range(0, H, BK_P1):
        if CHECK_M:
            bl = tl.load(blk_ptr, boundary_check=(0,), padding_option="zero").to(tl.float32)
            st = tl.load(st_ptr, boundary_check=(0,), padding_option="zero", eviction_policy="evict_first").to(tl.float32)
            if FUSE_MLP:
                sh = tl.load(sh_ptr, boundary_check=(0,), padding_option="zero").to(tl.float32)
                b = (bl + (sh * sg[:, None]).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            else:
                b = bl
            c = tl.fma(scale[:, None], b, st).to(tl.bfloat16)
            tl.store(cb_ptr, c, boundary_check=(0,))
        else:
            bl = tl.load(blk_ptr).to(tl.float32)
            st = tl.load(st_ptr, eviction_policy="evict_first").to(tl.float32)
            if FUSE_MLP:
                sh = tl.load(sh_ptr).to(tl.float32)
                b = (bl + (sh * sg[:, None]).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            else:
                b = bl
            c = tl.fma(scale[:, None], b, st).to(tl.bfloat16)
            tl.store(cb_ptr, c)
        cf = c.to(tl.float32)
        sq += tl.sum(cf * cf, axis=1)
        st_ptr = tl.advance(st_ptr, (0, BK_P1))
        blk_ptr = tl.advance(blk_ptr, (0, BK_P1))
        cb_ptr = tl.advance(cb_ptr, (0, BK_P1))
        if FUSE_MLP:
            sh_ptr = tl.advance(sh_ptr, (0, BK_P1))
    inv_rms = tl.rsqrt(tl.fma(sq, 1.0 / H, EPS))

    pbase = (ms64 * S + stream)[:, None] * OUT_ROWS

    # Pass 2: normalize from L2-hot COMBINED, write NORMALIZED, and compute columns 0..BN0.
    c_ptr = tl.make_block_ptr(COMBINED + stream * H, (ROWS, H), (S * H, 1), (m0, 0), (BM, BK), (1, 0))
    n_store_ptr = tl.make_block_ptr(NORMALIZED + stream * H, (ROWS, H), (S * H, 1), (m0, 0), (BM, BK), (1, 0))
    w0_ptr = tl.make_block_ptr(DOWN_W, (S * H, DOWN_ROWS), (1, S * H), (stream * H, 0), (BK, BN0), (0, 1))
    acc0 = tl.zeros((BM, BN0), dtype=tl.float32)
    k = tl.arange(0, BK)
    for k0 in range(0, H, BK):
        if CHECK_M:
            c = tl.load(c_ptr, boundary_check=(0,), padding_option="zero", eviction_policy="evict_first").to(tl.float32)
        else:
            c = tl.load(c_ptr, eviction_policy="evict_first").to(tl.float32)
        g = tl.load(GAIN + g_base + k0 + k).to(tl.float32)
        n = (c * inv_rms[:, None] * g[None, :]).to(tl.bfloat16)
        if CHECK_M:
            tl.store(n_store_ptr, n, boundary_check=(0,))
        else:
            tl.store(n_store_ptr, n)
        acc0 = tl.dot(n, tl.load(w0_ptr), acc0)
        c_ptr = tl.advance(c_ptr, (0, BK))
        n_store_ptr = tl.advance(n_store_ptr, (0, BK))
        w0_ptr = tl.advance(w0_ptr, (BK, 0))
    tl.store(PARTIAL + pbase + tl.arange(0, BN0)[None, :], acc0, mask=mm[:, None])

    # Pass 3: read L2-hot NORMALIZED and compute remaining columns BN0..OUT_ROWS in 128-wide tiles.
    if OUT_ROWS > BN0:
        c1 = tl.arange(0, 128)
        for col0 in tl.static_range(BN0, OUT_ROWS, 128):
            n_ptr = tl.make_block_ptr(NORMALIZED + stream * H, (ROWS, H), (S * H, 1), (m0, 0), (BM, BK), (1, 0))
            w1_ptr = tl.make_block_ptr(DOWN_W, (S * H, DOWN_ROWS), (1, S * H), (stream * H, col0), (BK, 128), (0, 1))
            acc1 = tl.zeros((BM, 128), dtype=tl.float32)
            for _ in range(0, H, BK):
                if CHECK_M:
                    n = tl.load(n_ptr, boundary_check=(0,), padding_option="zero")
                else:
                    n = tl.load(n_ptr)
                acc1 = tl.dot(n, tl.load(w1_ptr, boundary_check=(1,), padding_option="zero"), acc1)
                n_ptr = tl.advance(n_ptr, (0, BK))
                w1_ptr = tl.advance(w1_ptr, (BK, 0))
            tl.store(
                PARTIAL + pbase + (col0 + c1)[None, :],
                acc1,
                mask=mm[:, None] & (c1[None, :] < (OUT_ROWS - col0)),
            )


@triton.autotune(configs=[_TILED_REDUCE_CONFIG], key=[])
@triton.jit(do_not_specialize=["ROWS"])
def _reduce_down_partial_silu(
    PARTIAL,
    BOTTLENECK,
    INJ_OUT,
    ROWS,
    OUT_ROWS: tl.constexpr,
    R: tl.constexpr,
    S: tl.constexpr,
    HAS_NEXT_INJ: tl.constexpr,
    BM: tl.constexpr,
):
    """Sum token-major FP32 stream partials [ROWS, 4, OUT_ROWS] and apply BF16-rounded ScaledSilu."""
    pid = tl.program_id(0)
    ms = pid * BM + tl.arange(0, BM)
    mm = ms < ROWS
    ms64 = ms.to(tl.int64)
    r0 = (ms64 * S + 0)[:, None] * OUT_ROWS
    r1 = (ms64 * S + 1)[:, None] * OUT_ROWS
    r2 = (ms64 * S + 2)[:, None] * OUT_ROWS
    r3 = (ms64 * S + 3)[:, None] * OUT_ROWS

    full256: tl.constexpr = (R // 256) * 256
    for col0 in tl.static_range(0, full256, 256):
        c0 = col0 + tl.arange(0, 256)
        a0 = (
            tl.load(PARTIAL + r0 + c0[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
            + tl.load(PARTIAL + r1 + c0[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
            + tl.load(PARTIAL + r2 + c0[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
            + tl.load(PARTIAL + r3 + c0[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
        )
        s0 = (a0.to(tl.bfloat16).to(tl.float32) * (1.0 / S)).to(tl.bfloat16).to(tl.float32)
        tl.store(BOTTLENECK + ms64[:, None] * R + c0[None, :], (s0 * tl.sigmoid(s0)).to(tl.bfloat16), mask=mm[:, None])
    for col1 in tl.static_range(full256, R, 64):
        c1 = col1 + tl.arange(0, 64)
        a1 = (
            tl.load(PARTIAL + r0 + c1[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
            + tl.load(PARTIAL + r1 + c1[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
            + tl.load(PARTIAL + r2 + c1[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
            + tl.load(PARTIAL + r3 + c1[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
        )
        s1 = (a1.to(tl.bfloat16).to(tl.float32) * (1.0 / S)).to(tl.bfloat16).to(tl.float32)
        tl.store(BOTTLENECK + ms64[:, None] * R + c1[None, :], (s1 * tl.sigmoid(s1)).to(tl.bfloat16), mask=mm[:, None])
    if HAS_NEXT_INJ:
        j = tl.arange(0, 4)
        ai = (
            tl.load(PARTIAL + r0 + (R + j)[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
            + tl.load(PARTIAL + r1 + (R + j)[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
            + tl.load(PARTIAL + r2 + (R + j)[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
            + tl.load(PARTIAL + r3 + (R + j)[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
        )
        tl.store(INJ_OUT + ms64[:, None] * 4 + j[None, :], ai.to(tl.bfloat16), mask=mm[:, None])


def supports_tiled_combine_down(
    tokens: int,
    following_tokens: int,
    following_lowrank: int,
    down_weight: torch.Tensor,
    device: torch.device,
    *,
    has_next_injection: bool = False,
    hidden: int | None = None,
    streams: int = 4,
) -> bool:
    if streams != 4 or down_weight.ndim != 2:
        return False
    if hidden is None:
        if down_weight.shape[1] <= 0 or down_weight.shape[1] % streams != 0:
            return False
        hidden = down_weight.shape[1] // streams
    residual_width = streams * hidden
    min_down_rows = following_lowrank + (streams if has_next_injection else 0)
    return (
        device.type == "cuda"
        and torch.cuda.get_device_capability(device) == (12, 0)
        and tokens > 4096
        and following_tokens == tokens
        and hidden > 0
        and hidden % 512 == 0
        and following_lowrank >= 64
        and following_lowrank % 64 == 0
        and down_weight.dtype == torch.bfloat16
        and down_weight.is_contiguous()
        and down_weight.shape[1] == residual_width
        and down_weight.shape[0] >= min_down_rows
    )


def warmup_tiled_combine_down(
    state: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_gain: torch.Tensor,
    down_weight: torch.Tensor,
    combined: torch.Tensor,
    normalized: torch.Tensor,
    bottleneck: torch.Tensor,
    *,
    eps: float,
    has_next_injection: bool,
    fuse_mlp: bool = False,
) -> tuple[tuple[int, int, int], dict, tuple[int, int, int], dict, int, int]:
    if state.ndim != 2 or block_output.ndim != 2 or bottleneck.ndim != 2 or down_weight.ndim != 2:
        raise ValueError("tiled combine_down requires 2D state, block_output, bottleneck, and down_weight tensors")
    tokens, residual_width = state.shape
    hidden = block_output.shape[1]
    lowrank = bottleneck.shape[1]
    if hidden <= 0 or hidden % 512 != 0 or residual_width != 4 * hidden:
        raise ValueError(
            f"tiled combine_down requires positive multiple-of-512 hidden with state width 4*H, "
            f"got state {tuple(state.shape)} and block_output {tuple(block_output.shape)}"
        )
    if block_output.shape != (tokens, hidden):
        raise ValueError(
            f"tiled combine_down requires [{tokens}, {hidden}] block_output, got {tuple(block_output.shape)}"
        )
    if lowrank < 64 or lowrank % 64 != 0 or bottleneck.shape != (tokens, lowrank):
        raise ValueError(
            f"tiled combine_down requires multiple-of-64 lowrank >= 64 and [{tokens}, {lowrank}] bottleneck, "
            f"got {tuple(bottleneck.shape)}"
        )
    out_rows = lowrank + (4 if has_next_injection else 0)
    if down_weight.shape[1] != residual_width or down_weight.shape[0] < out_rows:
        raise ValueError(
            f"tiled combine_down requires [>={out_rows}, {residual_width}] down_weight, "
            f"got {tuple(down_weight.shape)}"
        )
    if norm_gain.shape != (residual_width,):
        raise ValueError(
            f"tiled combine_down requires [{residual_width}] norm_gain, got {tuple(norm_gain.shape)}"
        )
    if combined.shape != state.shape or normalized.shape != state.shape:
        raise ValueError("tiled combine_down outputs must match state shape")
    if injection_logits.stride(1) != 1:
        raise ValueError("tiled combine_down requires row-contiguous injection logits")
    bn0 = 256 if lowrank >= 256 else (128 if lowrank >= 128 else 64)
    bm = 64
    red_bm = 8
    cn_grid = (triton.cdiv(tokens, bm) * 4, 1, 1)
    cn_options = {
        "EPS": float(eps),
        "H": hidden,
        "S": 4,
        "DOWN_ROWS": down_weight.shape[0],
        "OUT_ROWS": out_rows,
        "BN0": bn0,
        "FUSE_MLP": bool(fuse_mlp),
        "BM": bm,
        "BK": 64,
        "BK_P1": 128,
        "CHECK_M": tokens % bm != 0,
        "enable_fp_fusion": False,
    }
    partial = torch.empty((tokens, 4, out_rows), dtype=torch.float32, device=state.device)
    inj_out = torch.empty((tokens, 4), dtype=torch.bfloat16, device=state.device)
    shared_gate = torch.zeros((tokens, 1), dtype=state.dtype, device=state.device)
    warmup_triton(
        _combine_norm_down_tiled_split4.fn,
        (
            state,
            block_output,
            block_output,
            shared_gate,
            injection_logits,
            norm_gain,
            down_weight,
            combined,
            normalized,
            partial,
            tokens,
            injection_logits.stride(0),
            shared_gate.stride(0),
        ),
        cn_grid,
        num_warps=_TILED_DOWN_CONFIG.num_warps,
        num_stages=_TILED_DOWN_CONFIG.num_stages,
        **cn_options,
    )
    red_grid = (triton.cdiv(tokens, red_bm), 1, 1)
    red_options = {
        "OUT_ROWS": out_rows,
        "R": lowrank,
        "S": 4,
        "HAS_NEXT_INJ": bool(has_next_injection),
        "BM": red_bm,
    }
    warmup_triton(
        _reduce_down_partial_silu.fn,
        (partial, bottleneck, inj_out, tokens),
        red_grid,
        num_warps=_TILED_REDUCE_CONFIG.num_warps,
        num_stages=_TILED_REDUCE_CONFIG.num_stages,
        **red_options,
    )
    return cn_grid, cn_options, red_grid, red_options, out_rows, tokens


def launch_tiled_combine_down(
    state: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_gain: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    spec: tuple[tuple[int, int, int], dict, tuple[int, int, int], dict, int, int],
    shared_projected: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    cn_grid, cn_options, red_grid, red_options, out_rows, expected_tokens = spec
    hidden = cn_options.get("H", 2560)
    streams = cn_options.get("S", 4)
    lowrank = red_options.get("R", 320)
    if streams != 4 or hidden <= 0 or hidden % 512 != 0:
        raise ValueError(
            f"tiled combine_down requires S=4 and positive multiple-of-512 H, got S={streams}, H={hidden}"
        )
    if lowrank < 64 or lowrank % 64 != 0:
        raise ValueError(f"tiled combine_down requires multiple-of-64 R >= 64, got R={lowrank}")
    if out_rows not in (lowrank, lowrank + streams):
        raise ValueError(
            f"tiled combine_down requires out_rows in ({lowrank}, {lowrank + streams}), got {out_rows}"
        )
    residual_width = streams * hidden
    if state.shape != (expected_tokens, residual_width) or state.dtype != torch.bfloat16 or not state.is_contiguous():
        raise ValueError(
            f"tiled combine_down requires contiguous BF16 [{expected_tokens}, {residual_width}] state, "
            f"got {tuple(state.shape)} {state.dtype}"
        )
    if (
        block_output.shape != (expected_tokens, hidden)
        or block_output.dtype != torch.bfloat16
        or not block_output.is_contiguous()
    ):
        raise ValueError(
            f"tiled combine_down requires contiguous BF16 [{expected_tokens}, {hidden}] block_output, "
            f"got {tuple(block_output.shape)} {block_output.dtype}"
        )
    tokens = state.shape[0]
    if (
        injection_logits.ndim != 2
        or injection_logits.shape != (expected_tokens, streams)
        or injection_logits.dtype != torch.bfloat16
        or injection_logits.stride(1) != 1
    ):
        raise ValueError(
            f"tiled combine_down requires row-contiguous BF16 [{expected_tokens}, {streams}] injection logits, "
            f"got {tuple(injection_logits.shape)} {injection_logits.dtype}"
        )
    if norm_gain.shape != (residual_width,) or norm_gain.dtype != torch.float32 or not norm_gain.is_contiguous():
        raise ValueError(
            f"tiled combine_down requires contiguous FP32 [{residual_width}] norm_gain, "
            f"got {tuple(norm_gain.shape)} {norm_gain.dtype}"
        )
    expected_down_rows = cn_options.get("DOWN_ROWS", out_rows)
    if (
        down_weight.ndim != 2
        or tuple(down_weight.shape) != (expected_down_rows, residual_width)
        or down_weight.dtype != torch.bfloat16
        or not down_weight.is_contiguous()
    ):
        raise ValueError(
            f"tiled combine_down requires contiguous BF16 [{expected_down_rows}, {residual_width}] down_weight, "
            f"got {tuple(down_weight.shape)} {down_weight.dtype}"
        )
    if cn_options["FUSE_MLP"]:
        if shared_projected is None or shared_gate is None:
            raise ValueError("fused MLP tiled combine_down requires shared_projected and shared_gate")
        if (
            shared_projected.shape != block_output.shape
            or shared_projected.dtype != torch.bfloat16
            or not shared_projected.is_contiguous()
        ):
            raise ValueError(
                f"fused MLP tiled combine_down requires contiguous BF16 [{expected_tokens}, {hidden}] shared_projected"
            )
        if (
            shared_gate.ndim != 2
            or shared_gate.shape != (tokens, 1)
            or shared_gate.dtype != torch.bfloat16
            or shared_gate.stride(1) != 1
        ):
            raise ValueError("fused MLP tiled combine_down requires row-contiguous BF16 [tokens, 1] shared_gate")
    device = state.device
    combined = torch.empty_like(state)
    normalized = torch.empty_like(state)
    partial = torch.empty((tokens, streams, out_rows), dtype=torch.float32, device=device)
    bottleneck = torch.empty((tokens, lowrank), dtype=torch.bfloat16, device=device)
    next_injection = torch.empty((tokens, streams), dtype=torch.bfloat16, device=device) if out_rows > lowrank else None
    proj = block_output if shared_projected is None else shared_projected
    gate = injection_logits if shared_gate is None else shared_gate
    torch.library.wrap_triton(_combine_norm_down_tiled_split4)[cn_grid](
        state,
        block_output,
        proj,
        gate,
        injection_logits,
        norm_gain,
        down_weight,
        combined,
        normalized,
        partial,
        tokens,
        injection_logits.stride(0),
        gate.stride(0),
        **cn_options,
    )
    torch.library.wrap_triton(_reduce_down_partial_silu)[red_grid](
        partial,
        bottleneck,
        bottleneck if next_injection is None else next_injection,
        tokens,
        **red_options,
    )
    return combined, normalized, bottleneck, next_injection
