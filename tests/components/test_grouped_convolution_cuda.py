# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Grouped draft convolution rounding, block boundaries, and graph replay."""

import os

import pytest
import torch

cuda = pytest.mark.skipif(os.getenv("FLARE_RUN_CUDA_TESTS") != "1", reason="requires an assigned CUDA device")


@cuda
@torch.no_grad()
def test_dynamic_convolution_preserves_bf16_rounding_and_block_boundaries():
    from hyperflare_recipes.components.grouped_convolution import _convolve
    from ignition.preparation.compilation import compile_forward

    torch.cuda.set_device(0)
    torch.manual_seed(2605)
    rows, hidden, group, width = 24, 7168, 16, 8
    x = torch.randn((rows, hidden), dtype=torch.bfloat16, device="cuda")
    delta = torch.randn((rows, 2, 2, hidden // group), dtype=x.dtype, device=x.device)
    base = torch.randn((2, 2, hidden), dtype=x.dtype, device=x.device)
    output = torch.empty_like(x)
    for side in (0, 1):
        coeff = base[side].view(1, 2, hidden // group, group) + delta[:, side, :, :, None]
        shifted = torch.zeros_like(x).view(-1, width, hidden // group, group)
        shifted[:, 1:] = x.view_as(shifted)[:, :-1]
        expected = ((coeff[:, 0] * x.view(rows, hidden // group, group)) +
                    (coeff[:, 1] * shifted.view(rows, hidden // group, group))).flatten(1)
        def forward():
            torch.library.wrap_triton(_convolve)[((x.numel() + 255) // 256,)](
                x, delta, base, output, rows, hidden, group, width, 2, delta.stride(0), side, 256)
        compiled = compile_forward(forward)
        compiled()
        torch.testing.assert_close(output, expected, atol=0, rtol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            compiled()
        output.zero_()
        graph.replay()
        torch.testing.assert_close(output, expected, atol=0, rtol=0)


def _reference_conv(x, delta, base, *, group, width, taps, side):
    rows, hidden = x.shape
    groups = hidden // group
    d = delta.view(rows, 2, taps, groups)[:, side]
    b = base[side].view(1, taps, groups, group)
    x_blk = x.view(-1, width, groups, group)
    total = torch.zeros_like(x_blk)
    for tap in range(taps):
        shifted = torch.zeros_like(x_blk)
        if tap == 0:
            shifted.copy_(x_blk)
        else:
            shifted[:, tap:] = x_blk[:, :-tap]
        coeff = b[:, tap] + d[:, tap].view(-1, width, groups, 1)
        prod = coeff * shifted
        total = prod if tap == 0 else total + prod
    return total.reshape(rows, hidden)


@cuda
@torch.no_grad()
@pytest.mark.parametrize(
    "rows,hidden,group,width,taps",
    [
        (8, 2560, 16, 8, 2),
        (64, 2560, 16, 8, 2),
        (16, 5120, 16, 8, 2),
        (16, 7168, 16, 8, 2),
        (16, 8192, 16, 8, 2),
        (12, 300, 10, 6, 3),
        (8, 384, 12, 4, 1),
    ],
)
def test_fused_conv_residual_norm_and_2d_conv_match_qwen3_rmsnorm(rows, hidden, group, width, taps):
    """2D convolve, fused finish+residual+Qwen3RMSNorm, and standalone qwen3_rmsnorm match reference rounding."""
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
    from hyperflare_recipes.components.grouped_convolution import (
        PreparedGroupedConvolution,
        qwen3_rmsnorm,
    )
    from ignition.preparation.compilation import compile_forward

    torch.cuda.set_device(0)
    torch.manual_seed(4200 + hidden + taps * 13 + group)
    eps = 1e-6
    x = torch.randn((rows, hidden), dtype=torch.bfloat16, device="cuda")
    residual = torch.randn((rows, hidden), dtype=torch.bfloat16, device="cuda")
    channels = 2 * taps * (hidden // group)
    delta = torch.randn((rows, channels), dtype=torch.bfloat16, device="cuda")
    base = torch.randn((2, taps, hidden), dtype=torch.bfloat16, device="cuda")
    # Non-unit random weights expose FP32-vs-BF16 weight-multiply rounding errors.
    weight = (torch.randn((hidden,), dtype=torch.bfloat16, device="cuda") * 1.7 + 0.5).contiguous()

    conv = object.__new__(PreparedGroupedConvolution)
    conv.block_size, conv.group_size = width, group
    conv.base, conv.tokens, conv.hidden, conv.taps = base, rows, hidden, taps
    conv._functional_layout = (
        (rows, channels), (channels, 1), torch.bfloat16,
        (rows, hidden), (hidden, 1), torch.bfloat16,
    )
    conv.coefficients = conv.before = conv.after = None

    qnorm = Qwen3RMSNorm(hidden, eps=eps).cuda().bfloat16()
    qnorm.weight.data.copy_(weight)

    # 1. 2D convolve matches exact BF16 reference on both sides.
    for side in (0, 1):
        expected_conv = _reference_conv(x, delta, base, group=group, width=width, taps=taps, side=side)
        actual_conv = conv.convolve(x, side, coefficients=delta)
        torch.testing.assert_close(actual_conv, expected_conv, atol=0, rtol=0)

    # 2. Fused finish + residual + Qwen3RMSNorm (unindexed) matches bit-exact residual and Qwen3RMSNorm rounding.
    expected_conv1 = _reference_conv(x, delta, base, group=group, width=width, taps=taps, side=1)
    expected_res = residual + expected_conv1
    expected_norm = qnorm(expected_res)

    out_res_buf = torch.empty_like(x)
    out_norm_buf = torch.empty_like(x)

    def run_fused():
        r, n = conv.finish_residual_norm(x, delta, residual, weight, eps)
        out_res_buf.copy_(r)
        out_norm_buf.copy_(n)

    compiled_fused = compile_forward(run_fused)
    compiled_fused()
    torch.testing.assert_close(out_res_buf, expected_res, atol=0, rtol=0)
    # Match Qwen3RMSNorm within <= 1 BF16 ULP from parallel FP32 sum tree order (relative L2 < 1e-3).
    rel_l2 = (out_norm_buf.float() - expected_norm.float()).norm() / expected_norm.float().norm().clamp_min(1e-8)
    assert rel_l2 < 1e-3
    # Verify BF16 cast occurs before weight multiply (error vs Qwen3RMSNorm strictly below FP32-weight-mul reference).
    u32 = expected_res.float()
    fp32_weight_mul = (u32 * torch.rsqrt(u32.pow(2).mean(-1, keepdim=True) + eps) * weight.float()).to(torch.bfloat16)
    mismatches_qwen3 = (out_norm_buf != expected_norm).sum().item()
    mismatches_fp32w = (out_norm_buf != fp32_weight_mul).sum().item()
    assert mismatches_qwen3 < mismatches_fp32w

    # Replay inside a CUDA graph and assert zero steady-state allocations.
    from tests.components._triton_test_support import assert_cuda_graph_zero_alloc_replay

    assert_cuda_graph_zero_alloc_replay(
        compiled_fused,
        reset=lambda: (out_res_buf.zero_(), out_norm_buf.zero_()),
    )
    torch.testing.assert_close(out_res_buf, expected_res, atol=0, rtol=0)
    torch.testing.assert_close(out_norm_buf, expected_norm, atol=0.0625, rtol=2e-2)

    # 3. Fused indexed finish + residual + Qwen3RMSNorm (duplicate inactive rows + negative index + slice).
    indices = torch.tensor([0, 1, 1, rows - 1, -1], dtype=torch.int64, device="cuda")
    expected_idx = qnorm(expected_res[indices])
    out_idx_buf = torch.empty((indices.numel(), hidden), dtype=torch.bfloat16, device="cuda")

    def run_fused_idx():
        out_idx_buf.copy_(conv.finish_residual_norm(x, delta, residual, weight, eps, indices=indices))

    compiled_idx = compile_forward(run_fused_idx)
    compiled_idx()
    idx_rel_l2 = (out_idx_buf.float() - expected_idx.float()).norm() / expected_idx.float().norm().clamp_min(1e-8)
    assert idx_rel_l2 < 1e-3

    # 4. Standalone qwen3_rmsnorm (plain and indexed).
    expected_standalone = qnorm(x)
    actual_standalone = qwen3_rmsnorm(x, weight, eps)
    standalone_l2 = (actual_standalone.float() - expected_standalone.float()).norm() / expected_standalone.float().norm().clamp_min(1e-8)
    assert standalone_l2 < 1e-3
    actual_standalone_idx = qwen3_rmsnorm(x, weight, eps, indices=indices)
    expected_standalone_idx = qnorm(x[indices])
    standalone_idx_l2 = (
        (actual_standalone_idx.float() - expected_standalone_idx.float()).norm()
        / expected_standalone_idx.float().norm().clamp_min(1e-8)
    )
    assert standalone_idx_l2 < 1e-3


@cuda
@torch.no_grad()
def test_fused_conv_triton_mutation_metadata():
    """Triton wrapper mutation analysis sees exact output buffers and zero unintended input aliases."""
    from hyperflare_recipes.components.grouped_convolution import (
        _convolve_2d,
        _convolve_residual_norm,
        _qwen3_rmsnorm,
    )
    from tests.components._triton_test_support import triton_mutated_tensors

    torch.cuda.set_device(0)
    rows, hidden, group, width, taps = 8, 256, 16, 8, 2
    x = torch.empty((rows, hidden), dtype=torch.bfloat16, device="cuda")
    delta = torch.empty((rows, 2 * taps * (hidden // group)), dtype=torch.bfloat16, device="cuda")
    base = torch.empty((2, taps, hidden), dtype=torch.bfloat16, device="cuda")
    res = torch.empty_like(x)
    w = torch.empty((hidden,), dtype=torch.bfloat16, device="cuda")
    out_r = torch.empty_like(x)
    empty_r = torch.empty((0,), dtype=torch.bfloat16, device="cuda")
    out_n = torch.empty_like(x)
    idx = torch.arange(rows, dtype=torch.int64, device="cuda")

    assert triton_mutated_tensors(
        _convolve_2d, (x, delta, base, out_r, hidden, group, width, taps, hidden, delta.stride(0), hidden, 0, 256),
    ) == {"Y"}
    assert triton_mutated_tensors(
        _convolve_residual_norm,
        (x, delta, base, res, w, x, out_r, out_n, 0, hidden, group, width, taps, hidden, delta.stride(0), hidden, hidden, hidden, 1, 1e-6, 256, False),
    ) == {"OutResidual", "OutNorm"}
    assert triton_mutated_tensors(
        _convolve_residual_norm,
        (x, delta, base, res, w, idx, empty_r, out_n, rows, hidden, group, width, taps, hidden, delta.stride(0), hidden, 0, hidden, 1, 1e-6, 256, True),
    ) == {"OutNorm"}
    assert triton_mutated_tensors(
        _qwen3_rmsnorm, (x, w, x, out_n, 0, hidden, hidden, hidden, 1e-6, 256, False),
    ) == {"Out"}
    assert triton_mutated_tensors(
        _qwen3_rmsnorm, (x, w, idx, out_n, rows, hidden, hidden, hidden, 1e-6, 256, True),
    ) == {"Out"}


@cuda
@torch.no_grad()
@pytest.mark.parametrize("logit_slice", [None, (1, 6)])
def test_prepared_draft_fused_norm_conv_forward_cuda_parity_and_graph(logit_slice):
    """Multi-layer PreparedDraft.forward with fused conv+residual+norm matches unfused Qwen3RMSNorm on CUDA."""
    from hyperflare_recipes.components.candidate_selector import PreparedCandidateSelector
    from hyperflare_recipes.components.dflash2 import PreparedDraft, _norm
    from hyperflare_recipes.components.grouped_convolution import PreparedGroupedConvolution
    from hyperflare_recipes.components.paged_batch import Metadata
    from ignition.preparation.compilation import compile_forward

    torch.cuda.set_device(0)
    torch.manual_seed(9103 + (0 if logit_slice is None else 1))
    batch, block, hidden, vocab, top_k, rank_dim, group, taps = 3, 8, 256, 128, 16, 16, 16, 2
    rows = batch * block
    channels = 2 * taps * (hidden // group)
    eps = 1e-6

    embed_table = torch.randn((vocab, hidden), dtype=torch.bfloat16, device="cuda")
    pos_bias = torch.randn((rows, hidden), dtype=torch.bfloat16, device="cuda") * 0.2
    head_w = torch.randn((vocab, hidden), dtype=torch.bfloat16, device="cuda") * 0.1
    sel_proj = torch.randn((rank_dim, hidden), dtype=torch.bfloat16, device="cuda") * 0.1
    sel_pred = torch.randn((vocab, rank_dim), dtype=torch.bfloat16, device="cuda") * 0.1
    sel_succ = torch.randn((vocab, rank_dim), dtype=torch.bfloat16, device="cuda") * 0.1
    final_w = (torch.randn((hidden,), dtype=torch.bfloat16, device="cuda") * 1.4 + 0.6).contiguous()

    layer_specs = []
    for _ in range(2):
        layer_specs.append(dict(
            in_w=(torch.randn((hidden,), dtype=torch.bfloat16, device="cuda") * 1.3 + 0.7).contiguous(),
            post_w=(torch.randn((hidden,), dtype=torch.bfloat16, device="cuda") * 1.5 + 0.4).contiguous(),
            attn_proj=torch.randn((channels, hidden), dtype=torch.bfloat16, device="cuda") * 0.05,
            attn_base=torch.randn((2, taps, hidden), dtype=torch.bfloat16, device="cuda") * 0.2,
            attn_lin=torch.randn((hidden, hidden), dtype=torch.bfloat16, device="cuda") * 0.05,
            mlp_proj=torch.randn((channels, hidden), dtype=torch.bfloat16, device="cuda") * 0.05,
            mlp_base=torch.randn((2, taps, hidden), dtype=torch.bfloat16, device="cuda") * 0.2,
            mlp_lin=torch.randn((hidden, hidden), dtype=torch.bfloat16, device="cuda") * 0.05,
        ))

    def make_conv(proj_w, base_w):
        conv = object.__new__(PreparedGroupedConvolution)
        conv.block_size, conv.group_size = block, group
        conv.base, conv.tokens, conv.hidden, conv.taps = base_w, rows, hidden, taps
        conv.gather = None
        conv.project = lambda src, w=proj_w: torch.nn.functional.linear(src, w)
        conv._functional_layout = (
            (rows, channels), (channels, 1), torch.bfloat16,
            (rows, hidden), (hidden, 1), torch.bfloat16,
        )
        conv.coefficients = conv.before = conv.after = None
        return conv

    # Mixed active/inactive rows: row 0 inactive, rows 1..2 active (tests sample_indices indirection).
    draft_inputs = torch.randint(0, vocab, (batch, block), dtype=torch.int64, device="cuda")
    lengths = torch.tensor([0, block, block], dtype=torch.int32, device="cuda")
    starts = torch.tensor([0, 12, 24], dtype=torch.int64, device="cuda")
    state_rows = torch.tensor([1, 2, 3], dtype=torch.int64, device="cuda")
    pages = torch.zeros((batch, 1), dtype=torch.int32, device="cuda")
    live_rows = torch.tensor([2], dtype=torch.int32, device="cuda")
    metadata = Metadata.pack(
        starts, lengths, state_rows, pages, draft_inputs, live_rows,
        token_capacity=rows, sample_count=rows,
    )

    draft = object.__new__(PreparedDraft)
    draft.block_size, draft.hidden_size, draft.vocabulary_size = block, hidden, vocab
    draft.top_k, draft.world_size = top_k, 1
    draft.shortlist_output = False
    draft.shortlist_gather = None
    draft.shortlist_cols = 0
    draft.vocab_offset = None
    draft.multiplier, draft.softcap = 1.0, None
    draft.logit_slice = logit_slice
    draft.logit_pre_sliced = logit_slice is not None
    draft.selector_pre_sliced = logit_slice is not None
    draft.embedding = lambda *, token_ids, num_rows: embed_table[token_ids] + pos_bias
    draft.layers = [
        (
            _norm(spec["in_w"], eps),
            make_conv(spec["attn_proj"], spec["attn_base"]),
            lambda src, metadata, w=spec["attn_lin"]: torch.nn.functional.linear(src, w),
            _norm(spec["post_w"], eps),
            make_conv(spec["mlp_proj"], spec["mlp_base"]),
            lambda src, w=spec["mlp_lin"]: torch.nn.functional.linear(src, w),
            lambda x: x,
        )
        for spec in layer_specs
    ]
    draft.norm = _norm(final_w, eps)
    draft.head = lambda x: torch.nn.functional.linear(x, head_w)
    selector = object.__new__(PreparedCandidateSelector)
    selector.functional_mode = True
    selector.top_k = top_k
    selector.weights = {"projection": sel_proj, "predecessor": sel_pred, "successor": sel_succ}
    selector.projection = lambda x: torch.nn.functional.linear(x, sel_proj)
    draft.selector = selector

    # Compute exact unfused reference using Qwen3RMSNorm + separate conv.finish + add.
    emb_ref = draft.embedding(token_ids=metadata.token_ids, num_rows=metadata.live_counts[:1])
    for in_norm, a_conv, attn, post_norm, m_conv, mlp, red in draft.layers:
        a_in, a_coeff = a_conv.prepare(in_norm(emb_ref))
        emb_ref = emb_ref + a_conv.finish(attn(a_in, metadata=metadata), a_coeff)
        m_in, m_coeff = m_conv.prepare(post_norm(emb_ref))
        emb_ref = emb_ref + m_conv.finish(red(mlp(m_in)), m_coeff)
    idx_ref = metadata.sample_indices
    if logit_slice is not None:
        idx_ref = idx_ref.view(-1, block)[:, logit_slice[0]:logit_slice[1]].reshape(-1)
    ref_hidden = draft.norm(emb_ref[idx_ref])
    ref_logits = draft.head(ref_hidden).float()
    ref_feat = selector.prepare_features(ref_hidden.view(batch, -1, hidden))

    out_hidden = torch.empty_like(ref_hidden)
    out_logits = torch.empty_like(ref_logits)
    out_feat = torch.empty_like(ref_feat)

    def run_draft():
        h, l, f = draft.forward(metadata)
        out_hidden.copy_(h)
        out_logits.copy_(l)
        out_feat.copy_(f)

    compiled = compile_forward(run_draft)
    compiled()

    assert (out_hidden.float() - ref_hidden.float()).norm() / ref_hidden.float().norm() < 1e-3
    assert (out_logits - ref_logits).norm() / ref_logits.norm() < 1e-3
    assert (out_feat.float() - ref_feat.float()).norm() / ref_feat.float().norm() < 1e-3

    from tests.components._triton_test_support import assert_cuda_graph_zero_alloc_replay

    assert_cuda_graph_zero_alloc_replay(
        compiled,
        outputs=(out_hidden, out_logits, out_feat),
        reset=lambda: (out_hidden.zero_(), out_logits.zero_(), out_feat.zero_()),
        check_determinism=True,
    )


class _FusedStepModule:
    def __init__(self, conv, x, delta, res, w, idx, out_r, out_n, out_idx):
        self.conv = conv
        self.x, self.delta, self.res, self.w, self.idx = x, delta, res, w, idx
        self.out_r, self.out_n, self.out_idx = out_r, out_n, out_idx

    def __call__(self):
        from hyperflare_recipes.components.grouped_convolution import qwen3_rmsnorm

        norm0 = qwen3_rmsnorm(self.res, self.w, 1e-6)
        side0 = self.conv.convolve(norm0, 0, coefficients=self.delta)
        upd, norm1 = self.conv.finish_residual_norm(side0, self.delta, self.res, self.w, 1e-6)
        idx_out = self.conv.finish_residual_norm(self.x, self.delta, upd, self.w, 1e-6, indices=self.idx)
        self.out_r.copy_(upd)
        self.out_n.copy_(norm1)
        self.out_idx.copy_(idx_out)


@cuda
@torch.no_grad()
def test_fused_conv_and_qwen3_rmsnorm_aot_guards_match_across_tp_ranks():
    """Fused conv+residual+norm and qwen3_rmsnorm share AOT guards across distinct rank objects."""
    from hyperflare_recipes.components.grouped_convolution import PreparedGroupedConvolution
    from tests.components._triton_test_support import compile_and_check_aot_guards

    torch.cuda.set_device(0)
    rows, hidden, group, width, taps = 16, 2560, 16, 8, 2
    channels = 2 * taps * (hidden // group)

    def make_rank(seed):
        torch.manual_seed(seed)
        base = torch.randn((2, taps, hidden), dtype=torch.bfloat16, device="cuda")
        conv = object.__new__(PreparedGroupedConvolution)
        conv.block_size, conv.group_size = width, group
        conv.base, conv.tokens, conv.hidden, conv.taps = base, rows, hidden, taps
        conv._functional_layout = (
            (rows, channels), (channels, 1), torch.bfloat16,
            (rows, hidden), (hidden, 1), torch.bfloat16,
        )
        conv.coefficients = conv.before = conv.after = None
        x = torch.randn((rows, hidden), dtype=torch.bfloat16, device="cuda")
        delta = torch.randn((rows, channels), dtype=torch.bfloat16, device="cuda")
        res = torch.randn((rows, hidden), dtype=torch.bfloat16, device="cuda")
        w = (torch.randn((hidden,), dtype=torch.bfloat16, device="cuda") + 1.0).contiguous()
        idx = torch.arange(rows - 4, dtype=torch.int64, device="cuda")
        return _FusedStepModule(
            conv, x, delta, res, w, idx,
            torch.empty_like(x), torch.empty_like(x), torch.empty((idx.numel(), hidden), dtype=torch.bfloat16, device="cuda"),
        )

    rank0, rank1 = make_rank(101), make_rank(202)
    compiled = compile_and_check_aot_guards(rank0, rank1)
    compiled(rank0)
    compiled(rank1)
    assert torch.isfinite(rank0.out_idx).all() and torch.isfinite(rank1.out_idx).all()


