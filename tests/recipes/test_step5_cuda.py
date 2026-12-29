# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Step-5 region selection, paged attention, and partial-block continuation."""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                                reason="explicit CUDA assignment required")


def metadata(positions, *, starts=None, state_rows=None, pages=None):
    from hyperflare_recipes.components.paged_batch import Metadata

    positions = torch.tensor(positions, device="cuda", dtype=torch.int64)
    rows = 1 if starts is None else len(starts)
    m = Metadata.allocate(positions.numel(), rows, 64, "cuda")
    m.positions.copy_(positions)
    m.starts.copy_(positions[:1] if starts is None else torch.tensor(starts, device="cuda"))
    m.state_rows.copy_(torch.ones(rows, device="cuda") if state_rows is None else torch.tensor(state_rows, device="cuda"))
    if rows == 1:
        m.lengths.fill_(positions.numel())
        m.query_start_loc[1] = positions.numel()
    else:
        m.requests.copy_(torch.arange(rows, device="cuda"))
        m.lengths.copy_((positions >= 0).int())
        m.query_start_loc.copy_(torch.arange(rows + 1, device="cuda"))
    m.page_table.copy_(torch.arange(64, device="cuda").expand(rows, -1) if pages is None else pages)
    return m


def test_region_compression_chunk_boundaries():
    from hyperflare_recipes.components.gated_compression import commit_gated
    from hyperflare_recipes.recipes.step5.compression import compress

    torch.manual_seed(832)
    key = torch.randn(33, 256, dtype=torch.bfloat16, device="cuda")
    gate = torch.randn_like(key)
    hk, hz = (torch.zeros(3, 8, 1, 256, dtype=torch.bfloat16, device="cuda") for _ in range(2))
    output = torch.zeros(64, 16, 256, dtype=torch.float8_e4m3fn, device="cuda")
    start = 0
    for count in (3, 2, 6, 9, 13):
        m = metadata(range(start, start + count))
        compress(key[start:start + count], gate[start:start + count], hk, hz, m, output)
        commit_gated(key[start:start + count], gate[start:start + count], hk, hz, m, m.lengths)
        start += count
        for region in range(start // 8):
            k = key[region * 8:region * 8 + 8].float()
            z = gate[region * 8:region * 8 + 8].float()
            probability = (z - z.max()).exp()
            expected = ((k * probability).sum(0) / probability.sum(0)).bfloat16().to(torch.float8_e4m3fn)
            torch.testing.assert_close(output[0, region].float(), expected.float(), rtol=0, atol=0)
    torch.testing.assert_close(hk[1, 0, 0], key[32], rtol=0, atol=0)
    assert not hk[0].any() and not hk[2].any()


def test_region_compression_clamps_fp8_overflow_and_skips_negative_pages():
    from hyperflare_recipes.recipes.step5.compression import compress

    key = torch.empty(8, 256, dtype=torch.bfloat16, device="cuda")
    key[:, :128] = 1000.0
    key[:, 128:] = -1000.0
    gate = torch.zeros_like(key)
    hk, hz = (torch.zeros(3, 8, 1, 256, dtype=torch.bfloat16, device="cuda") for _ in range(2))
    output = torch.zeros(4, 16, 256, dtype=torch.float8_e4m3fn, device="cuda")

    valid_meta = metadata(range(8))
    compress(key, gate, hk, hz, valid_meta, output)
    torch.cuda.synchronize()
    stored = output[0, 0].float()
    assert torch.isfinite(stored).all()
    torch.testing.assert_close(stored[:128], torch.full((128,), 448.0, device="cuda"), rtol=0, atol=0)
    torch.testing.assert_close(stored[128:], torch.full((128,), -448.0, device="cuda"), rtol=0, atol=0)

    sentinel = torch.full((4, 16, 256), 1.5, dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn)
    neg_pages = torch.full((1, 64), -1, dtype=torch.int32, device="cuda")
    neg_meta = metadata(range(8), pages=neg_pages)
    compress(key, gate, hk, hz, neg_meta, sentinel)
    torch.cuda.synchronize()
    expected_sentinel = torch.full((4, 16, 256), 1.5, dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn)
    assert torch.equal(sentinel.view(torch.uint8), expected_sentinel.view(torch.uint8))


def test_region_compression_guards_oob_indices_and_compiled_cudagraph_parity():
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.recipes.step5.compression import compress
    from ignition.preparation.compilation import compile_forward

    torch.manual_seed(911)
    tokens, rows, pages, history_rows, output_pages = 16, 4, 2, 3, 4
    key = torch.randn((tokens, 256), dtype=torch.bfloat16, device="cuda")
    gate = torch.randn_like(key)
    hk = torch.randn((history_rows, 8, 1, 256), dtype=torch.bfloat16, device="cuda")
    hz = torch.randn_like(hk)

    # 2-page table (max valid position = 255). Row 1 carries page 0 so an unguarded
    # page_idx == 2 read from row 0 would cross into row 1 and corrupt output[0, 0].
    m = Metadata.allocate(tokens, rows, pages, "cuda")
    m.starts.copy_(torch.tensor([0, 256, 0, 0], dtype=torch.int64, device="cuda"))
    m.query_start_loc.copy_(torch.tensor([0, 8, 9, 10, 11], dtype=torch.int32, device="cuda"))
    m.state_rows.copy_(torch.tensor([1, 1, -1, history_rows], dtype=torch.int64, device="cuda"))
    m.page_table.copy_(
        torch.tensor(
            [
                [1, 2],
                [0, 0],
                [3, 3],
                [3, 3],
            ],
            dtype=torch.int32,
            device="cuda",
        )
    )
    # Token 7: valid region for request 0 -> writes output[1, 0].
    # Token 8: request 0 with position 263 (page_idx == 2 == pages) -> OOB page column, must skip.
    # Token 9: request -1 with position 7 -> negative request index, must skip.
    # Token 10: request == rows with position 7 -> upper OOB request index, must skip.
    # Token 11: request 2 (state_rows[2] == -1) with position 7 -> negative history row, must skip.
    # Token 12: request 3 (state_rows[3] == history_rows) with position 7 -> upper OOB history row, must skip.
    m.positions.fill_(-1)
    m.requests.fill_(0)
    m.positions[:8].copy_(torch.arange(8, dtype=torch.int64, device="cuda"))
    m.requests[:8].fill_(0)
    m.positions[8] = pages * 128 + 7
    m.requests[8] = 0
    m.positions[9] = 7
    m.requests[9] = -1
    m.positions[10] = 7
    m.requests[10] = rows
    m.positions[11] = 7
    m.requests[11] = 2
    m.positions[12] = 7
    m.requests[12] = 3

    sentinel_val = torch.full((output_pages, 16, 256), 1.5, dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn)
    output_eager = sentinel_val.clone()
    compress(key, gate, hk, hz, m, output_eager)
    torch.cuda.synchronize()

    k0 = key[:8].float()
    z0 = gate[:8].float()
    prob = (z0 - z0.max()).exp()
    expected_summary = ((k0 * prob).sum(0) / prob.sum(0)).bfloat16().to(torch.float8_e4m3fn)
    expected_output = sentinel_val.clone()
    expected_output[1, 0].copy_(expected_summary)
    assert torch.equal(output_eager.view(torch.uint8), expected_output.view(torch.uint8))

    # Upper OOB output page (page == output_pages) must skip without writing past output.
    m_bad_out = Metadata.allocate(8, 1, pages, "cuda")
    m_bad_out.positions.copy_(torch.arange(8, dtype=torch.int64, device="cuda"))
    m_bad_out.requests.zero_()
    m_bad_out.starts.zero_()
    m_bad_out.query_start_loc.copy_(torch.tensor([0, 8], dtype=torch.int32, device="cuda"))
    m_bad_out.state_rows.fill_(1)
    m_bad_out.page_table.fill_(output_pages)
    output_bad_page = sentinel_val.clone()
    compress(key[:8], gate[:8], hk, hz, m_bad_out, output_bad_page)
    torch.cuda.synchronize()
    assert torch.equal(output_bad_page.view(torch.uint8), sentinel_val.view(torch.uint8))

    # Compiled wrap_triton lowering + CUDAGraph replay parity on the mixed valid/OOB batch.
    output_graph = sentinel_val.clone()

    def step():
        compress(key, gate, hk, hz, m, output_graph)
        return output_graph

    compiled = compile_forward(step)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        compiled()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        compiled()
    output_graph.copy_(sentinel_val)
    graph.replay()
    torch.cuda.synchronize()
    try:
        assert torch.equal(output_graph.view(torch.uint8), expected_output.view(torch.uint8))
    finally:
        graph.reset()
