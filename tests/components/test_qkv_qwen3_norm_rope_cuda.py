# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fused BF16 Q/K Qwen3RMSNorm, NeoX RoPE, and contiguous V extraction tests."""

import os
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires an assigned GPU")


def _max_bf16_ulp(actual: torch.Tensor, expected: torch.Tensor) -> int:
    return int((actual.view(torch.int16).int() - expected.view(torch.int16).int()).abs().max().item())


@pytest.mark.parametrize("theta", [10_000_000.0, 10_000.0])
@pytest.mark.parametrize("head_dim", [64, 96, 128])
@torch.no_grad()
def test_rotary_cos_sin_matches_reference_full_position_range(theta, head_dim):
    """rotary_cos_sin matches _rotary angles bit-for-bit across negative and 0..262,143 positions."""
    from hyperflare_recipes.components.head_norm_rope import rotary_cos_sin

    device = torch.device("cuda:0")
    inverse = 1.0 / theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
    positions_1d = torch.cat([
        torch.tensor([-1000, -1, 0], dtype=torch.int64, device=device),
        torch.arange(0, 262_144, dtype=torch.int64, device=device),
    ])
    cos_sin_1d = rotary_cos_sin(positions_1d, inverse, torch.bfloat16)

    # 2D M-RoPE positions must consume column 0 (temporal axis) and ignore columns 1..2.
    positions_2d = torch.stack((positions_1d, positions_1d + 17, positions_1d + 53), dim=1)
    cos_sin_2d = rotary_cos_sin(positions_2d, inverse, torch.bfloat16)
    assert torch.equal(cos_sin_1d, cos_sin_2d)

    freq = positions_1d.clamp_min(0).float()[:, None] * inverse[None]
    expected = torch.cat((freq.cos().to(torch.bfloat16), freq.sin().to(torch.bfloat16)), -1)
    assert torch.equal(cos_sin_1d, expected)


@pytest.mark.parametrize(
    "q_heads,kv_heads,head_dim,tokens",
    [
        (32, 8, 128, 8),
        (32, 8, 128, 32),
        (32, 8, 128, 64),
        (32, 8, 128, 256),
        (16, 4, 128, 64),
        (8, 2, 128, 64),
        (16, 2, 64, 32),
        (4, 2, 96, 24),
        (2, 1, 32, 16),
        (4, 2, 256, 16),
    ],
)
@pytest.mark.parametrize("three_axis", [False, True])
@torch.no_grad()
def test_qkv_qwen3_norm_rope_parity_non_unit_weights_and_strided_input(
    q_heads, kv_heads, head_dim, tokens, three_axis
):
    """Fused kernel matches Qwen3RMSNorm + _rotary (>= 99.9% bit-exact, pair-scale bound, <= 2 ULPs at pos=0, exact V)."""
    from hyperflare_recipes.components.dflash2 import _norm, _rotary
    from hyperflare_recipes.components.head_norm_rope import (
        can_qkv_qwen3_norm_rope,
        qkv_qwen3_norm_rope,
        rotary_cos_sin,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(4200 + q_heads * 31 + head_dim + tokens + int(three_axis))
    eps = 1e-6
    total_cols = (q_heads + 2 * kv_heads) * head_dim
    # Test non-contiguous outer stride via a sliced parent matrix.
    parent = (torch.randn((tokens, total_cols + 64), device=device) * 1.6).bfloat16()
    projected = parent[:, 32:32 + total_cols]
    q_weight = (torch.randn((head_dim,), device=device) * 1.5 + 0.35).bfloat16().contiguous()
    k_weight = (torch.randn((head_dim,), device=device) * 1.5 - 0.25).bfloat16().contiguous()
    inverse = 1.0 / 10_000_000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)

    base_pos = torch.randint(-8, 262_144, (tokens,), dtype=torch.int64, device=device)
    base_pos[0] = -1
    if tokens > 1:
        base_pos[1] = 0
    if tokens > 2:
        base_pos[-1] = 262_143
    positions = torch.stack((base_pos, base_pos + 11, base_pos + 29), dim=1) if three_axis else base_pos

    cos_sin = rotary_cos_sin(positions, inverse, torch.bfloat16)
    assert can_qkv_qwen3_norm_rope(
        projected, q_weight, k_weight, cos_sin,
        q_heads=q_heads, kv_heads=kv_heads, head_dim=head_dim, eps=eps,
    )
    q_out, k_out, v_out = qkv_qwen3_norm_rope(
        projected, q_weight, k_weight, cos_sin,
        q_heads=q_heads, kv_heads=kv_heads, head_dim=head_dim, eps=eps,
    )
    assert q_out.is_contiguous() and k_out.is_contiguous() and v_out.is_contiguous()
    assert q_out.shape == (tokens, q_heads, head_dim)
    assert k_out.shape == (tokens, kv_heads, head_dim)
    assert v_out.shape == (tokens, kv_heads, head_dim)

    q_norm = _norm(q_weight, eps)
    k_norm = _norm(k_weight, eps)
    q_slice, k_slice, v_slice = projected.split((q_heads * head_dim, kv_heads * head_dim, kv_heads * head_dim), -1)
    ref_norm_q = q_norm(q_slice.view(tokens, q_heads, head_dim))
    ref_norm_k = k_norm(k_slice.view(tokens, kv_heads, head_dim))
    ref_q = _rotary(ref_norm_q, positions, inverse)
    ref_k = _rotary(ref_norm_k, positions, inverse)
    ref_v = v_slice.view(tokens, kv_heads, head_dim).contiguous()

    assert torch.equal(v_out, ref_v)
    # 1-ULP variance-reduction midpoints on pre-rotation components propagate linearly through
    # y0 * cos +/- y1 * sin; check both exact bit-match rate and pair-scale absolute bound.
    half = head_dim // 2
    for actual, ref_rot, ref_norm in ((q_out, ref_q, ref_norm_q), (k_out, ref_k, ref_norm_k)):
        exact_rate = float((actual == ref_rot).float().mean().item())
        assert exact_rate >= 0.999, f"exact BF16 match rate too low: {exact_rate:.6f}"
        pair_scale = torch.maximum(ref_norm[..., :half].abs(), ref_norm[..., half:].abs()).float()
        pair_scale = torch.cat((pair_scale, pair_scale), dim=-1)
        # 1 BF16 ULP of pair_scale is at most 2^-7 * pair_scale (~0.0078125 * pair_scale);
        # allow at most 2 BF16 ULPs of pair_scale (2^-6) for both components plus rounding.
        abs_diff = (actual.float() - ref_rot.float()).abs()
        bound = torch.clamp_min(pair_scale * (2.0 ** -6), 1e-4)
        assert bool((abs_diff <= bound).all()), (
            f"max abs_diff={abs_diff.max().item():.6e} exceeded pair-scale bound"
        )
    # At zero positions (cos=1, sin=0), no cancellation occurs: a 1-ULP variance-midpoint diff on
    # pre-weight normed values multiplies by BF16 weight to at most 2 BF16 ULPs.
    zero_cos_sin = rotary_cos_sin(torch.zeros_like(base_pos), inverse, torch.bfloat16)
    qz, kz, vz = qkv_qwen3_norm_rope(
        projected, q_weight, k_weight, zero_cos_sin,
        q_heads=q_heads, kv_heads=kv_heads, head_dim=head_dim, eps=eps,
    )
    assert _max_bf16_ulp(qz, ref_norm_q) <= 2
    assert _max_bf16_ulp(kz, ref_norm_k) <= 2
    assert torch.equal(vz, ref_v)


@torch.no_grad()
def test_qkv_qwen3_norm_rope_zero_spills_and_mutated_tensors():
    """All target specializations compile with zero register spills and exact output-only mutations."""
    from hyperflare_recipes.components.head_norm_rope import (
        _qkv_qwen3_norm_rope,
        _qkv_qwen3_norm_rope_config,
    )
    from tests.components._triton_test_support import triton_mutated_tensors

    device = torch.device("cuda:0")
    shapes = [
        (32, 8, 128),
        (16, 4, 128),
        (8, 2, 128),
        (16, 2, 64),
        (4, 2, 96),
        (2, 1, 32),
        (4, 2, 256),
    ]
    for q_heads, kv_heads, head_dim in shapes:
        tokens = 64
        half = head_dim // 2
        half_block, h_per, num_warps = _qkv_qwen3_norm_rope_config(q_heads, kv_heads, head_dim)
        qkv = torch.randn((tokens, (q_heads + 2 * kv_heads) * head_dim), dtype=torch.bfloat16, device=device)
        qw = torch.ones((head_dim,), dtype=torch.bfloat16, device=device)
        kw = torch.ones((head_dim,), dtype=torch.bfloat16, device=device)
        cs = torch.ones((tokens, head_dim), dtype=torch.bfloat16, device=device)
        qo = torch.empty((tokens, q_heads, head_dim), dtype=torch.bfloat16, device=device)
        ko = torch.empty((tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
        vo = torch.empty((tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
        grid = ((q_heads + 2 * kv_heads) // h_per, tokens)
        compiled = _qkv_qwen3_norm_rope[grid](
            qkv, qw, kw, cs, qo, ko, vo,
            qkv.stride(0), cs.stride(0),
            q_heads, kv_heads, head_dim, half, half_block, 1e-6, h_per,
            num_warps=num_warps, enable_fp_fusion=False,
        )
        assert compiled.n_spills == 0, f"unexpected spills for {(q_heads, kv_heads, head_dim)}: {compiled.n_spills}"

    # Verify Inductor side-table mutation analysis sees only output tensors.
    q_heads, kv_heads, head_dim, tokens = 32, 8, 128, 8
    half_block, h_per, num_warps = _qkv_qwen3_norm_rope_config(q_heads, kv_heads, head_dim)
    qkv = torch.empty((tokens, (q_heads + 2 * kv_heads) * head_dim), dtype=torch.bfloat16, device=device)
    qw = torch.empty((head_dim,), dtype=torch.bfloat16, device=device)
    kw = torch.empty((head_dim,), dtype=torch.bfloat16, device=device)
    cs = torch.empty((tokens, head_dim), dtype=torch.bfloat16, device=device)
    qo = torch.empty((tokens, q_heads, head_dim), dtype=torch.bfloat16, device=device)
    ko = torch.empty((tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    vo = torch.empty((tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    args = (
        qkv, qw, kw, cs, qo, ko, vo,
        qkv.stride(0), cs.stride(0),
        q_heads, kv_heads, head_dim, head_dim // 2, half_block, 1e-6, h_per,
    )
    mutated = triton_mutated_tensors(_qkv_qwen3_norm_rope, args)
    assert mutated == {"QOut", "KOut", "VOut"}


@torch.no_grad()
def test_qkv_qwen3_norm_rope_validation_guards():
    """can_qkv_qwen3_norm_rope rejects unsupported dtypes, devices, dimensions, and eps values."""
    from hyperflare_recipes.components.head_norm_rope import can_qkv_qwen3_norm_rope, qkv_qwen3_norm_rope

    device = torch.device("cuda:0")
    tokens, q_h, kv_h, d = 8, 4, 2, 64
    qkv = torch.randn((tokens, (q_h + 2 * kv_h) * d), dtype=torch.bfloat16, device=device)
    qw = torch.ones((d,), dtype=torch.bfloat16, device=device)
    kw = torch.ones((d,), dtype=torch.bfloat16, device=device)
    cs = torch.ones((tokens, d), dtype=torch.bfloat16, device=device)

    assert can_qkv_qwen3_norm_rope(qkv, qw, kw, cs, q_heads=q_h, kv_heads=kv_h, head_dim=d, eps=1e-6)
    assert not can_qkv_qwen3_norm_rope(qkv.cpu(), qw.cpu(), kw.cpu(), cs.cpu(), q_heads=q_h, kv_heads=kv_h, head_dim=d)
    assert not can_qkv_qwen3_norm_rope(qkv.float(), qw.float(), kw.float(), cs.float(), q_heads=q_h, kv_heads=kv_h, head_dim=d)
    assert not can_qkv_qwen3_norm_rope(qkv, qw, kw, cs, q_heads=q_h, kv_heads=kv_h, head_dim=d, value_dim=d // 2)
    assert not can_qkv_qwen3_norm_rope(qkv, qw, kw, cs, q_heads=q_h, kv_heads=kv_h, head_dim=d, eps=-1e-6)
    assert not can_qkv_qwen3_norm_rope(qkv, qw, kw, cs, q_heads=q_h, kv_heads=kv_h, head_dim=d, eps=float("nan"))
    assert not can_qkv_qwen3_norm_rope(qkv, qw, kw, cs, q_heads=q_h, kv_heads=kv_h, head_dim=d, eps=True)
    assert not can_qkv_qwen3_norm_rope(qkv, qw, kw, cs[:, :d // 2], q_heads=q_h, kv_heads=kv_h, head_dim=d)
    assert not can_qkv_qwen3_norm_rope(qkv, qw[::2], kw, cs, q_heads=q_h, kv_heads=kv_h, head_dim=d)
    assert not can_qkv_qwen3_norm_rope(
        qkv[:1].expand(65536, -1), qw, kw, cs[:1].expand(65536, -1),
        q_heads=q_h, kv_heads=kv_h, head_dim=d,
    )
    assert can_qkv_qwen3_norm_rope(
        qkv[:1].expand(65535, -1), qw, kw, cs[:1].expand(65535, -1),
        q_heads=q_h, kv_heads=kv_h, head_dim=d,
    )
    odd_qkv = torch.randn((tokens, (q_h + 2 * kv_h) * 63), dtype=torch.bfloat16, device=device)
    assert not can_qkv_qwen3_norm_rope(
        odd_qkv, torch.ones(63, dtype=torch.bfloat16, device=device),
        torch.ones(63, dtype=torch.bfloat16, device=device),
        torch.ones((tokens, 63), dtype=torch.bfloat16, device=device),
        q_heads=q_h, kv_heads=kv_h, head_dim=63,
    )
    with pytest.raises(ValueError):
        qkv_qwen3_norm_rope(qkv.float(), qw.float(), kw.float(), cs.float(), q_heads=q_h, kv_heads=kv_h, head_dim=d, eps=1e-6)


@torch.no_grad()
def test_draft_attention_project_and_prepared_draft_shared_cos_sin_cuda_graph(monkeypatch):
    """PreparedDraft shares one (cos, sin) across DraftAttention layers and replays deterministically with 0 alloc."""
    from b12x.preparation import PreparationSession
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena

    from hyperflare_recipes.components import dflash2
    from hyperflare_recipes.components.dflash2 import (
        DraftAttention,
        DraftScratch,
        PreparedDraft,
        _draft_templates,
        _norm,
        _rotary,
    )
    from hyperflare_recipes.components.dflash2_geometry import DraftAttentionGeometry
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.components.parallel import TensorParallelShard

    torch.cuda.set_device(0)
    torch.manual_seed(8101)
    device = torch.device("cuda:0")
    batch, block, window, hidden = 2, 8, 16, 256
    tokens = batch * block
    q_heads, kv_heads, head_dim = 8, 2, 64
    eps = 1e-6

    geometry = DraftAttentionGeometry(q_heads, kv_heads, head_dim, head_dim, head_dim, 10_000_000.0, window)
    draft_cfg = SimpleNamespace(
        layers=3,
        block_size=block,
        attention=geometry,
        text=dict(
            hidden_size=hidden,
            intermediate_size=512,
            vocab_size=64,
            rms_norm_eps=eps,
            dflash_config=dict(conv_kernel_size=2, conv_group_size=16, selector_top_k=4),
        ),
    )

    def make_layer_weights():
        return SimpleNamespace(
            qkv=(torch.randn(((q_heads + 2 * kv_heads) * head_dim, hidden), device=device) * 0.05).bfloat16(),
            output=(torch.randn((hidden, q_heads * head_dim), device=device) * 0.05).bfloat16(),
            query_norm=(torch.randn((head_dim,), device=device) * 1.4 + 0.5).bfloat16().contiguous(),
            key_norm=(torch.randn((head_dim,), device=device) * 1.4 - 0.3).bfloat16().contiguous(),
        )

    layers_w = tuple(make_layer_weights() for _ in range(3))
    rings = {}
    for idx in range(3):
        rings[f"draft{idx}.key"] = (torch.randn((3, window, kv_heads, head_dim), device=device) * 0.1).to(torch.float8_e4m3fn)
        rings[f"draft{idx}.value"] = (torch.randn((3, window, kv_heads, head_dim), device=device) * 0.1).to(torch.float8_e4m3fn)
    pool = SimpleNamespace(reserved_region=rings.__getitem__)

    # Mixed active/inactive rows with 2D M-RoPE positions (including negative positions on inactive row 0).
    starts = torch.tensor([0, 12], dtype=torch.int64, device=device)
    lengths = torch.tensor([0, block], dtype=torch.int32, device=device)
    state_rows = torch.tensor([1, 2], dtype=torch.int64, device=device)
    pages = torch.zeros((batch, 1), dtype=torch.int32, device=device)
    draft_inputs = torch.randint(0, 64, (batch, block), dtype=torch.int64, device=device)
    live_rows = torch.tensor([1], dtype=torch.int32, device=device)
    rope_offset = torch.tensor([0, 5000], dtype=torch.int64, device=device)
    metadata = Metadata.pack(
        starts, lengths, state_rows, pages, draft_inputs, live_rows,
        token_capacity=tokens, sample_count=tokens, rotary_offset=rope_offset,
    )
    source = (torch.randn((tokens, hidden), device=device) * 0.3).bfloat16()
    shared_inv = 1.0 / 10_000_000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)

    with PreparationSession(device=device, autotune=False) as session:
        arena = ScratchArena(device)
        scratch = DraftScratch.allocate(draft_cfg, TensorParallelShard(0, 1), tokens, device)
        templates = _draft_templates(draft_cfg, TensorParallelShard(0, 1), scratch, device)
        attns = [
            DraftAttention(
                idx, layers_w[idx], templates.normalized, draft_cfg, TensorParallelShard(0, 1),
                templates, metadata, pool, runtime=None, coordinator=None,
                session=session, name=f"attn{idx}", workspace=arena, inverse=shared_inv,
            )
            for idx in range(3)
        ]
        arena.finalize()

        # Verify standalone DraftAttention.project matches unfused PyTorch reference.
        proj0, q0, k0, v0 = attns[0].project(source, metadata)
        qs, ks, vs = proj0.split((q_heads * head_dim, kv_heads * head_dim, kv_heads * head_dim), -1)
        ref_q0 = _rotary(_norm(layers_w[0].query_norm, eps)(qs.view(tokens, q_heads, head_dim)), metadata.rotary_positions, shared_inv)
        ref_k0 = _rotary(_norm(layers_w[0].key_norm, eps)(ks.view(tokens, kv_heads, head_dim)), metadata.rotary_positions, shared_inv)
        ref_v0 = vs.view(tokens, kv_heads, head_dim).contiguous()
        assert _max_bf16_ulp(q0, ref_q0) <= 1
        assert _max_bf16_ulp(k0, ref_k0) <= 1
        assert torch.equal(v0, ref_v0)

        # Verify fallback when q_norm is replaced by a non-Qwen3RMSNorm callable.
        orig_q_norm = attns[0].q_norm
        attns[0].q_norm = lambda x: x * 2
        try:
            _, q_fb, k_fb, v_fb = attns[0].project(source, metadata)
            assert torch.equal(q_fb, _rotary(qs.view(tokens, q_heads, head_dim) * 2, metadata.rotary_positions, shared_inv))
            assert torch.equal(k_fb, ref_k0)
            assert torch.equal(v_fb, ref_v0)
        finally:
            attns[0].q_norm = orig_q_norm

        # Verify PreparedDraft.forward computes shared (cos, sin) exactly once across all 3 layers.
        cos_sin_calls = []
        orig_cos_sin = dflash2._rotary_cos_sin

        def counting_cos_sin(pos, inv, dtype=torch.bfloat16):
            cos_sin_calls.append(id(inv))
            return orig_cos_sin(pos, inv, dtype)

        monkeypatch.setattr(dflash2, "_rotary_cos_sin", counting_cos_sin)

        class IdentityConv:
            def prepare(self, x):
                return x, None

            def finish(self, x, coeffs=None):
                return x

        draft = object.__new__(PreparedDraft)
        draft.block_size, draft.hidden_size, draft.vocabulary_size = block, hidden, 64
        draft.top_k, draft.world_size = 4, 1
        draft.shortlist_output = False
        draft.shortlist_gather = None
        draft.shortlist_cols = 0
        draft.vocab_offset = None
        draft.multiplier, draft.softcap = 1.0, None
        draft.logit_slice = None
        draft.logit_pre_sliced = False
        draft.selector_pre_sliced = False
        draft.embedding = lambda *, token_ids, num_rows: source
        draft.layers = [
            (
                lambda x: x,
                IdentityConv(),
                attns[idx],
                lambda x: x,
                IdentityConv(),
                lambda x: x,
                lambda x: x,
            )
            for idx in range(3)
        ]
        draft.norm = lambda x: x
        draft.head = lambda x: torch.zeros((x.shape[0], 64), dtype=torch.bfloat16, device=device)
        draft.selector = SimpleNamespace(prepare_features=lambda x: x)

        eager_hidden, _, _ = draft.forward(metadata)
        assert cos_sin_calls == [id(shared_inv)], f"expected 1 shared cos_sin call, got {len(cos_sin_calls)}"

        # Capture compiled CUDA graph, verify 0 steady-state allocation and 2x exact replay determinism.
        from tests.components._triton_test_support import assert_cuda_graph_zero_alloc_replay

        monkeypatch.setattr(dflash2, "_rotary_cos_sin", orig_cos_sin)
        out_hidden = torch.empty_like(eager_hidden)

        def step():
            h, _, _ = draft.forward(metadata)
            out_hidden.copy_(h)

        compiled = compile_forward(step)
        compiled()
        assert_cuda_graph_zero_alloc_replay(
            compiled,
            outputs=(out_hidden,),
            reset=lambda: out_hidden.fill_(float("nan")),
            capture_context=session.capture(),
            check_determinism=True,
        )
        torch.testing.assert_close(out_hidden.float(), eager_hidden.float(), atol=5e-2, rtol=1e-2)


class _IdentityConv:
    def prepare(self, x):
        return x, None

    def finish(self, x, coeffs=None):
        return x


class _LinearOp:
    def __init__(self, weight):
        self.weight = weight

    def __call__(self, x):
        return torch.nn.functional.linear(x, self.weight)


class _IdentityOp:
    def __call__(self, x):
        return x


class _AttendQOnly:
    def __call__(self, q, k, v, metadata):
        return q


class _ConstEmbeddingOp:
    def __init__(self, source):
        self.source = source

    def __call__(self, *, token_ids, num_rows):
        return self.source


class _ZeroHeadOp:
    def __init__(self, vocab):
        self.vocab = vocab

    def __call__(self, x):
        return torch.zeros((x.shape[0], self.vocab), dtype=x.dtype, device=x.device)


class _PassthroughSelector:
    def prepare_features(self, x):
        return x


class _RankDraftAOTModule:
    def __init__(self, draft, metadata):
        self.draft = draft
        self.metadata = metadata

    def __call__(self):
        return self.draft.forward(self.metadata)[0]


@torch.no_grad()
def test_qkv_qwen3_norm_rope_tp_aot_guards_match_across_ranks():
    """Shared-cos/sin DraftAttention compiled via aot_compile shares guards across distinct TP ranks."""
    from hyperflare_recipes.components.dflash2 import DraftAttention, PreparedDraft, _norm
    from hyperflare_recipes.components.paged_batch import Metadata
    from tests.components._triton_test_support import compile_and_check_aot_guards

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    batch, block, hidden = 2, 8, 128
    tokens = batch * block
    q_heads, kv_heads, head_dim = 16, 4, 128
    qkv_cols = (q_heads + 2 * kv_heads) * head_dim

    def build_rank(seed_val):
        torch.manual_seed(seed_val)
        shared_inv = 1.0 / 10_000_000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
        source = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device)
        metadata = Metadata.pack(
            torch.tensor([4, 12], dtype=torch.int64, device=device),
            torch.tensor([block, block], dtype=torch.int32, device=device),
            torch.tensor([1, 2], dtype=torch.int64, device=device),
            torch.zeros((batch, 1), dtype=torch.int32, device=device),
            torch.randint(0, 64, (batch, block), dtype=torch.int64, device=device),
            torch.tensor([batch], dtype=torch.int32, device=device),
            token_capacity=tokens, sample_count=tokens,
            rotary_offset=torch.tensor([0, 32], dtype=torch.int64, device=device),
        )
        layers = []
        identity = _IdentityOp()
        for _ in range(3):
            attn = object.__new__(DraftAttention)
            attn.inverse = shared_inv
            attn.q_norm = _norm(torch.randn((head_dim,), dtype=torch.bfloat16, device=device).contiguous(), 1e-6)
            attn.k_norm = _norm(torch.randn((head_dim,), dtype=torch.bfloat16, device=device).contiguous(), 1e-6)
            attn.query_shape = (tokens, q_heads, head_dim)
            attn.key_shape = (tokens, kv_heads, head_dim)
            attn.value_shape = (tokens, kv_heads, head_dim)
            attn.qkv = _LinearOp(torch.randn((qkv_cols, hidden), dtype=torch.bfloat16, device=device) * 0.05)
            attn.attend = _AttendQOnly()
            attn.output = _LinearOp(torch.randn((hidden, q_heads * head_dim), dtype=torch.bfloat16, device=device) * 0.05)
            attn.reduce = identity
            layers.append((
                identity, _IdentityConv(), attn, identity, _IdentityConv(), identity, identity,
            ))

        draft = object.__new__(PreparedDraft)
        draft.block_size, draft.hidden_size, draft.vocabulary_size = block, hidden, 64
        draft.top_k, draft.world_size = 4, 1
        draft.shortlist_output = False
        draft.shortlist_gather = None
        draft.shortlist_cols = 0
        draft.vocab_offset = None
        draft.multiplier, draft.softcap = 1.0, None
        draft.logit_slice = None
        draft.logit_pre_sliced = False
        draft.selector_pre_sliced = False
        draft.embedding = _ConstEmbeddingOp(source)
        draft.layers = layers
        draft.norm = identity
        draft.head = _ZeroHeadOp(64)
        draft.selector = _PassthroughSelector()
        return _RankDraftAOTModule(draft, metadata)

    r0, r1 = build_rank(301), build_rank(402)
    compile_and_check_aot_guards(r0, r1)
