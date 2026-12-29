# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Eight-token index compression with pending continuation rows."""

import torch
import triton
import triton.language as tl


@triton.jit
def _compress(
    K,
    Z,
    HistoryK,
    HistoryZ,
    Requests,
    Positions,
    Starts,
    Begins,
    Rows,
    Pages,
    Output,
    KS: tl.constexpr,
    ZS: tl.constexpr,
    HS: tl.constexpr,
    PS: tl.constexpr,
    NUM_REQUESTS: tl.constexpr,
    NUM_TOKENS: tl.constexpr,
    NUM_HISTORY_ROWS: tl.constexpr,
    NUM_PAGES: tl.constexpr,
    NUM_OUTPUT_PAGES: tl.constexpr,
):
    token = tl.program_id(0)
    position = tl.load(Positions + token)
    if (position >= 0) & (position % 8 == 7):
        request = tl.load(Requests + token)
        page_idx = position // 128
        if (request >= 0) & (request < NUM_REQUESTS) & (page_idx < NUM_PAGES):
            start, begin = tl.load(Starts + request), tl.load(Begins + request)
            row = tl.load(Rows + request)
            page = tl.load(Pages + request.to(tl.int64) * PS + page_idx)
            if (row >= 0) & (row < NUM_HISTORY_ROWS) & (page >= 0) & (page < NUM_OUTPUT_PAGES):
                t, d = tl.arange(0, 8), tl.arange(0, 256)
                absolute = position - 7 + t
                current = absolute >= start
                source = begin + absolute - start
                valid_current = current & (source >= 0) & (source < NUM_TOKENS)
                k = tl.load(K + source[:, None].to(tl.int64) * KS + d[None], valid_current[:, None], 0).to(tl.float32)
                k += tl.load(
                    HistoryK + row.to(tl.int64) * HS + (absolute[:, None] % 8) * 256 + d[None],
                    ~current[:, None],
                    0,
                ).to(tl.float32)
                z = tl.load(Z + source[:, None].to(tl.int64) * ZS + d[None], valid_current[:, None], 0).to(tl.float32)
                z += tl.load(
                    HistoryZ + row.to(tl.int64) * HS + (absolute[:, None] % 8) * 256 + d[None],
                    ~current[:, None],
                    0,
                ).to(tl.float32)
                # Compression uses one maximum across tokens and channels, then a per-channel denominator.
                maximum = tl.max(tl.max(z, 0), 0)
                probability = tl.exp(z - maximum)
                summary = (tl.sum(k * probability, 0) / tl.sum(probability, 0)).to(tl.bfloat16)
                if Output.dtype.element_ty == tl.float8e4nv:
                    summary = tl.minimum(tl.maximum(summary.to(tl.float32), -448.0), 448.0).to(tl.float8e4nv)
                tl.store(Output + (page.to(tl.int64) * 16 + position % 128 // 8) * 256 + d, summary)


def compress(key, gate, history_key, history_gate, metadata, output):
    if key.shape[0] != gate.shape[0]:
        raise ValueError("step5 compression requires matching key and gate token counts")
    if history_key.shape[0] != history_gate.shape[0] or history_key.stride(0) != history_gate.stride(0):
        raise ValueError("step5 compression requires matching history_key and history_gate shapes and row strides")
    num_tokens = key.shape[0]
    if metadata.requests.shape[0] < num_tokens or metadata.positions.shape[0] < num_tokens:
        raise ValueError("step5 compression metadata requests and positions must cover every token")
    if num_tokens <= 0:
        return
    num_requests = min(
        metadata.starts.shape[0],
        metadata.query_start_loc.shape[0],
        metadata.state_rows.shape[0],
        metadata.page_table.shape[0],
    )
    num_history_rows = history_key.shape[0]
    num_pages = metadata.page_table.shape[1]
    num_output_pages = output.shape[0]
    torch.library.wrap_triton(_compress)[(num_tokens,)](
        key,
        gate,
        history_key,
        history_gate,
        metadata.requests,
        metadata.positions,
        metadata.starts,
        metadata.query_start_loc,
        metadata.state_rows,
        metadata.page_table,
        output,
        key.stride(0),
        gate.stride(0),
        history_key.stride(0),
        metadata.page_table.stride(0),
        num_requests,
        num_tokens,
        num_history_rows,
        num_pages,
        num_output_pages,
        num_warps=8,
        enable_fp_fusion=False,
    )
