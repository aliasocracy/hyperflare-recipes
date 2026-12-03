# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fused Triton KV staging kernels for Ergo local sliding-window verify and DSpark paged tails."""

import torch
import triton
import triton.language as tl


@triton.jit
def _stage_local_kv_verify_kernel(
    hist_k_ptr,
    hist_v_ptr,
    hist_row_stride,
    hist_tok_stride,
    cur_k_ptr,
    cur_v_ptr,
    cur_tok_stride,
    state_rows_ptr,
    starts_ptr,
    lengths_ptr,
    q_start_ptr,
    out_k_ptr,
    out_v_ptr,
    out_row_stride,
    out_tok_stride,
    max_cur_tokens,
    WINDOW: tl.constexpr,
    CAPACITY: tl.constexpr,
    KV_WIDTH: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    req = tl.program_id(0)
    t_off = tl.program_id(1) * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_off < CAPACITY

    state_row = tl.load(state_rows_ptr + req).to(tl.int64)
    start = tl.load(starts_ptr + req).to(tl.int64)
    length = tl.load(lengths_ptr + req).to(tl.int64)
    q_start = tl.load(q_start_ptr + req).to(tl.int64)

    first = tl.maximum(start - WINDOW, 0)
    pos = first + t_off.to(tl.int64)
    valid = t_mask & (length > 0) & (pos < start + length)
    from_hist = valid & (pos < start)
    from_cur = valid & (pos >= start)

    cols = tl.arange(0, KV_WIDTH)[None, :]
    hist_slot = pos % WINDOW
    hist_idx = state_row * hist_row_stride + hist_slot[:, None] * hist_tok_stride + cols

    cur_row = tl.minimum(tl.maximum(q_start + pos - start, 0), max_cur_tokens - 1)
    cur_idx = cur_row[:, None] * cur_tok_stride + cols

    # Raw uint8 load/store preserves FP8 prefix values without BF16 round-tripping.
    zero_u8 = tl.zeros((BLOCK_T, KV_WIDTH), dtype=tl.uint8)
    hk = tl.load(hist_k_ptr + hist_idx, mask=from_hist[:, None], other=0)
    hv = tl.load(hist_v_ptr + hist_idx, mask=from_hist[:, None], other=0)

    ck = tl.load(cur_k_ptr + cur_idx, mask=from_cur[:, None], other=0.0).to(tl.float32)
    cv = tl.load(cur_v_ptr + cur_idx, mask=from_cur[:, None], other=0.0).to(tl.float32)
    ck_fp8 = tl.minimum(tl.maximum(ck, -448.0), 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    cv_fp8 = tl.minimum(tl.maximum(cv, -448.0), 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)

    res_k = tl.where(from_hist[:, None], hk, tl.where(from_cur[:, None], ck_fp8, zero_u8))
    res_v = tl.where(from_hist[:, None], hv, tl.where(from_cur[:, None], cv_fp8, zero_u8))

    out_idx = req.to(tl.int64) * out_row_stride + t_off.to(tl.int64)[:, None] * out_tok_stride + cols
    tl.store(out_k_ptr + out_idx, res_k, mask=t_mask[:, None])
    tl.store(out_v_ptr + out_idx, res_v, mask=t_mask[:, None])


def stage_local_kv_verify(
    history_k: torch.Tensor,
    history_v: torch.Tensor,
    cur_k: torch.Tensor,
    cur_v: torch.Tensor,
    metadata,
    out_shape: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Linearize circular FP8 local KV prefixes and append BF16 verify candidates in one kernel."""
    rows = metadata.starts.numel()
    window = history_k.shape[1]
    kv_width = cur_k.shape[1] * cur_k.shape[2]
    capacity = out_shape[0] * out_shape[1] // rows

    out_k = torch.empty(out_shape, dtype=torch.float8_e4m3fn, device=cur_k.device)
    out_v = torch.empty(out_shape, dtype=torch.float8_e4m3fn, device=cur_v.device)

    hist_k_u8 = history_k.view(torch.uint8).reshape(history_k.shape[0], window, kv_width)
    hist_v_u8 = history_v.view(torch.uint8).reshape(history_v.shape[0], window, kv_width)
    cur_k_2d = cur_k.reshape(cur_k.shape[0], kv_width)
    cur_v_2d = cur_v.reshape(cur_v.shape[0], kv_width)
    out_k_u8 = out_k.view(torch.uint8).reshape(rows, capacity, kv_width)
    out_v_u8 = out_v.view(torch.uint8).reshape(rows, capacity, kv_width)

    block_t = 4
    grid = (rows, triton.cdiv(capacity, block_t))
    torch.library.wrap_triton(_stage_local_kv_verify_kernel)[grid](
        hist_k_u8,
        hist_v_u8,
        hist_k_u8.stride(0),
        hist_k_u8.stride(1),
        cur_k_2d,
        cur_v_2d,
        cur_k_2d.stride(0),
        metadata.state_rows,
        metadata.starts,
        metadata.lengths,
        metadata.query_start_loc,
        out_k_u8,
        out_v_u8,
        out_k_u8.stride(0),
        out_k_u8.stride(1),
        cur_k.shape[0],
        WINDOW=window,
        CAPACITY=capacity,
        KV_WIDTH=kv_width,
        BLOCK_T=block_t,
        num_warps=4,
    )
    return out_k, out_v


@triton.jit
def _stage_paged_tail_bf16_kernel(
    hist_k_ptr,
    hist_v_ptr,
    hist_page_stride,
    hist_tok_stride,
    cur_k_ptr,
    cur_v_ptr,
    cur_tok_stride,
    page_table_ptr,
    pt_row_stride,
    pt_cols,
    starts_ptr,
    lengths_ptr,
    q_start_ptr,
    out_k_ptr,
    out_v_ptr,
    out_row_stride,
    out_tok_stride,
    max_cur_tokens,
    PAGE_TOKENS: tl.constexpr,
    CAPACITY: tl.constexpr,
    KV_WIDTH: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    req = tl.program_id(0)
    t_off = tl.program_id(1) * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_off < CAPACITY

    start = tl.load(starts_ptr + req).to(tl.int64)
    length = tl.load(lengths_ptr + req).to(tl.int64)
    q_start = tl.load(q_start_ptr + req).to(tl.int64)
    prefix = start % PAGE_TOKENS
    col = tl.minimum(start // PAGE_TOKENS, pt_cols - 1)
    src_page = tl.maximum(tl.load(page_table_ptr + req.to(tl.int64) * pt_row_stride + col).to(tl.int64), 0)

    t64 = t_off.to(tl.int64)
    valid = t_mask & (length > 0) & (t64 < prefix + length)
    from_hist = valid & (t64 < prefix)
    from_cur = valid & (t64 >= prefix)

    cols = tl.arange(0, KV_WIDTH)[None, :]
    hist_idx = src_page * hist_page_stride + (t64 % PAGE_TOKENS)[:, None] * hist_tok_stride + cols
    cur_row = tl.minimum(tl.maximum(q_start + t64 - prefix, 0), max_cur_tokens - 1)
    cur_idx = cur_row[:, None] * cur_tok_stride + cols

    zero = tl.zeros((BLOCK_T, KV_WIDTH), dtype=tl.bfloat16)
    hk = tl.load(hist_k_ptr + hist_idx, mask=from_hist[:, None], other=0.0).to(tl.bfloat16)
    hv = tl.load(hist_v_ptr + hist_idx, mask=from_hist[:, None], other=0.0).to(tl.bfloat16)
    ck = tl.load(cur_k_ptr + cur_idx, mask=from_cur[:, None], other=0.0).to(tl.bfloat16)
    cv = tl.load(cur_v_ptr + cur_idx, mask=from_cur[:, None], other=0.0).to(tl.bfloat16)

    res_k = tl.where(from_hist[:, None], hk, tl.where(from_cur[:, None], ck, zero))
    res_v = tl.where(from_hist[:, None], hv, tl.where(from_cur[:, None], cv, zero))

    out_idx = req.to(tl.int64) * out_row_stride + t64[:, None] * out_tok_stride + cols
    tl.store(out_k_ptr + out_idx, res_k, mask=t_mask[:, None])
    tl.store(out_v_ptr + out_idx, res_v, mask=t_mask[:, None])


def stage_paged_tail_kv(
    history_k: torch.Tensor,
    history_v: torch.Tensor,
    cur_k: torch.Tensor,
    cur_v: torch.Tensor,
    metadata,
    pages: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy the committed trailing partial page and draft block rows for both K and V in one kernel."""
    rows = metadata.starts.numel()
    page_tokens = history_k.shape[1]
    kv_width = cur_k.shape[1] * cur_k.shape[2]
    capacity = pages * page_tokens

    out_k = torch.empty((rows * pages, page_tokens, cur_k.shape[1], cur_k.shape[2]), dtype=history_k.dtype, device=cur_k.device)
    out_v = torch.empty((rows * pages, page_tokens, cur_v.shape[1], cur_v.shape[2]), dtype=history_v.dtype, device=cur_v.device)

    hist_k_3d = history_k.reshape(history_k.shape[0], page_tokens, kv_width)
    hist_v_3d = history_v.reshape(history_v.shape[0], page_tokens, kv_width)
    cur_k_2d = cur_k.reshape(cur_k.shape[0], kv_width)
    cur_v_2d = cur_v.reshape(cur_v.shape[0], kv_width)
    out_k_3d = out_k.reshape(rows, capacity, kv_width)
    out_v_3d = out_v.reshape(rows, capacity, kv_width)

    block_t = 4
    grid = (rows, triton.cdiv(capacity, block_t))
    torch.library.wrap_triton(_stage_paged_tail_bf16_kernel)[grid](
        hist_k_3d,
        hist_v_3d,
        hist_k_3d.stride(0),
        hist_k_3d.stride(1),
        cur_k_2d,
        cur_v_2d,
        cur_k_2d.stride(0),
        metadata.page_table,
        metadata.page_table.stride(0),
        metadata.page_table.shape[1],
        metadata.starts,
        metadata.lengths,
        metadata.query_start_loc,
        out_k_3d,
        out_v_3d,
        out_k_3d.stride(0),
        out_k_3d.stride(1),
        cur_k.shape[0],
        PAGE_TOKENS=page_tokens,
        CAPACITY=capacity,
        KV_WIDTH=kv_width,
        BLOCK_T=block_t,
        num_warps=4,
    )
    return out_k, out_v


@triton.jit
def _commit_local_kv_batched_kernel(
    k_ptr,
    v_ptr,
    k_layer_stride,
    k_tok_stride,
    backing_ptr,
    slots_ptr,
    first_offset,
    row_bytes,
    layer_stride,
    value_offset,
    WINDOW: tl.constexpr,
    KV_WIDTH: tl.constexpr,
):
    layer = tl.program_id(0).to(tl.int64)
    tok = tl.program_id(1).to(tl.int64)
    slot = tl.load(slots_ptr + tok).to(tl.int64)
    if slot < 0:
        return
    state_row = slot // WINDOW
    pos = slot % WINDOW
    cols = tl.arange(0, KV_WIDTH)
    src_off = layer * k_layer_stride + tok * k_tok_stride + cols
    kv_k = tl.load(k_ptr + src_off).to(tl.float32)
    kv_v = tl.load(v_ptr + src_off).to(tl.float32)
    k_fp8 = tl.minimum(tl.maximum(kv_k, -448.0), 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    v_fp8 = tl.minimum(tl.maximum(kv_v, -448.0), 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    base_dst = state_row * row_bytes + first_offset + layer * layer_stride + pos * KV_WIDTH + cols
    tl.store(backing_ptr + base_dst, k_fp8)
    tl.store(backing_ptr + base_dst + value_offset, v_fp8)


def commit_local_kv_batched(
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    backing: torch.Tensor,
    slots: torch.Tensor,
    *,
    first_offset: int,
    row_bytes: int,
    layer_stride: int,
    value_offset: int,
    window: int,
) -> None:
    """Commit all local sliding-window verify K/V layers into continuation storage in one kernel launch."""
    num_layers, num_tokens = k_all.shape[0], k_all.shape[1]
    if num_layers == 0 or num_tokens == 0:
        return
    kv_width = k_all.shape[2] * k_all.shape[3]
    k_3d = k_all.view(num_layers, num_tokens, kv_width)
    v_3d = v_all.view(num_layers, num_tokens, kv_width)
    backing_u8 = backing.view(torch.uint8).reshape(-1)
    torch.library.wrap_triton(_commit_local_kv_batched_kernel)[(num_layers, num_tokens)](
        k_3d,
        v_3d,
        k_3d.stride(0),
        k_3d.stride(1),
        backing_u8,
        slots,
        int(first_offset),
        int(row_bytes),
        int(layer_stride),
        int(value_offset),
        WINDOW=int(window),
        KV_WIDTH=int(kv_width),
        num_warps=4,
    )
