# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decoder composition selects expert overlap from physical rows and execution mode."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.recipes.deepseek41 import decoder


@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 8, 33, 48, 64, 96, 128, 129])
@pytest.mark.parametrize("mode", ["decode", "verify", "draft", "prefill"])
@pytest.mark.parametrize("overlap", [False, True])
def test_layer_overlap_uses_physical_capacity_and_enabled_workspace(monkeypatch, rows, mode, overlap):
    scratch = decoder.Scratch.allocate(rows, 1, 4, "meta")
    calls = []

    class Component:
        plan = object()

        def functional(self, **kwargs):
            return self

    def component(*args, **kwargs):
        return Component()

    def concurrent(shared, **kwargs):
        calls.append((shared, kwargs))
        return Component()

    for name in ("PreparedMHC", "PreparedAttention", "PreparedAllReduce", "UnquantizedProjection",
                 "PreparedRouter", "PreparedRoutedExperts", "PreparedMLP", "PreparedMHCPost"):
        monkeypatch.setattr(decoder, name, component)
    monkeypatch.setattr(decoder, "_mhc_weights", lambda *args: None)
    monkeypatch.setattr(decoder, "register_finalizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(decoder, "ConcurrentSharedExpert", concurrent)
    text = dict(rms_norm_eps=1e-6, hc_eps=1e-6, hc_sinkhorn_iters=20,
                scoring_func="sigmoid", norm_topk_prob=True, routed_scaling_factor=1., swiglu_limit=10.)
    weights = SimpleNamespace(engram=None, attention=None, experts=SimpleNamespace(
        vision_correction=None, router=None, correction=None, experts=None, shared=None))
    workspace = SimpleNamespace(overlap=overlap)
    session = object()
    layer = decoder.PreparedLayer(3, weights, None, scratch,
        SimpleNamespace(token_ids=torch.empty(rows, device="meta")),
        SimpleNamespace(config=SimpleNamespace(text=text)), None,
        shard=SimpleNamespace(world_size=4), mode=mode, runtime=None, coordinator=None,
        session=session, name="layer", workspace=workspace, carry=False, defer_post=True)
    expected = overlap and mode in ("decode", "verify", "draft") and rows <= 128
    assert (layer.concurrent_shared is not None) == expected
    if expected:
        shared, options = calls.pop()
        assert shared is layer.shared
        assert options == dict(parallel_plans=(layer.router_projection.plan, layer.router.plan,
            layer.experts.plan), session=session, workspace=workspace,
            defer_launch=(rows <= 4) or (rows > 64))
    assert not calls


def test_layer_consumes_standalone_router_results_with_runtime_image_mask():
    layer = object.__new__(decoder.PreparedLayer)
    layer.engram = layer.concurrent_shared = None
    layer.has_image_mask = True
    residual = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    metadata = SimpleNamespace(token_ids=torch.tensor([7, 129280, 9]))
    selection = (torch.zeros(3, 1, dtype=torch.int32), None, None)
    layer.attention_hc = lambda source, **kwargs: (source, source, source, source)
    layer.attention = lambda source, m, selected, **kwargs: (source * 2, source, selected)
    layer.attention_reduce = lambda source: source
    layer.ffn_hc = lambda source, *args, **kwargs: (source, source, source, source)
    layer.router_projection = lambda source: source + 1
    observed = []
    def route(logits, *, image_mask):
        observed.append((logits.clone(), image_mask.clone()))
        return SimpleNamespace(ids=torch.tensor([[0], [1], [0]]), weights=logits[:, :1],
                               selected_logits=logits[:, :1])
    layer.router = route
    def experts(source, ids, weights, **kwargs):
        assert torch.equal(ids, torch.tensor([[0], [1], [0]]))
        assert torch.equal(weights, source[:, :1] + 1)
        return source * weights
    layer.experts = experts
    layer.shared = lambda source: source + 3
    layer.mlp_reduce = lambda source: source
    layer.post = lambda source, *args: source
    incoming, _, records, actual_selection = layer((residual,), torch.zeros(3, 4),
                                                  metadata, None, selection)
    normalized = residual * 2
    assert torch.equal(incoming[0], normalized * (normalized[:, :1] + 1) + normalized + 3)
    assert torch.equal(observed[0][0], normalized + 1)
    assert torch.equal(observed[0][1], torch.tensor([False, True, False]))
    assert records is residual
    assert actual_selection is selection


@pytest.mark.parametrize("mode", ["decode", "verify", "draft", "prefill"])
@pytest.mark.parametrize("has_live_counts", [False, True])
@pytest.mark.parametrize("pipelined_ffn", [False, True])
def test_layer_wires_live_counts_to_router(monkeypatch, mode, has_live_counts, pipelined_ffn):
    if pipelined_ffn and mode != "prefill":
        return
    scratch = decoder.Scratch.allocate(8, 1, 4, "meta")
    router_init = []

    class Component:
        plan = object()
        up_projection = SimpleNamespace(plan=object())
        activation_plan = object()
        down_projection = SimpleNamespace(plan=object())

        def functional(self, **kwargs):
            return self

    def fake_router(*args, **kwargs):
        router_init.append(kwargs)
        return Component()

    for name in ("PreparedMHC", "PreparedAttention", "PreparedAllReduce", "ConcurrentAllReduce",
                 "UnquantizedProjection", "PreparedRoutedExperts", "PreparedMLP", "PreparedMHCPost"):
        monkeypatch.setattr(decoder, name, lambda *args, **kwargs: Component())
    monkeypatch.setattr(decoder, "PreparedRouter", fake_router)
    monkeypatch.setattr(decoder, "_mhc_weights", lambda *args: None)
    monkeypatch.setattr(decoder, "register_finalizer", lambda *args, **kwargs: None)
    text = dict(rms_norm_eps=1e-6, hc_eps=1e-6, hc_sinkhorn_iters=20,
                scoring_func="sigmoid", norm_topk_prob=True, routed_scaling_factor=1., swiglu_limit=10.)
    weights = SimpleNamespace(engram=None, attention=None, experts=SimpleNamespace(
        vision_correction=None, router=None, correction=None, experts=None, shared=None))
    live_counts = torch.empty(2, dtype=torch.int32, device="meta")
    metadata = SimpleNamespace(token_ids=torch.empty(8, device="meta"))
    if has_live_counts:
        metadata.live_counts = live_counts
    layer = decoder.PreparedLayer(3, weights, None, scratch, metadata,
        SimpleNamespace(config=SimpleNamespace(text=text)), None,
        shard=SimpleNamespace(world_size=4), mode=mode, runtime=None, coordinator=None,
        session=object(), name="layer", workspace=SimpleNamespace(overlap=False), carry=False,
        defer_post=True, pipelined_ffn=pipelined_ffn)
    assert layer.has_valid_tokens == has_live_counts
    assert len(router_init) == 1
    actual_valid = router_init[0]["num_valid_tokens"]
    if has_live_counts:
        assert actual_valid.shape == (1,) and actual_valid.dtype == torch.int32
    else:
        assert actual_valid is None


def test_layer_passes_live_counts_at_runtime_when_enabled():
    layer = object.__new__(decoder.PreparedLayer)
    layer.engram = layer.concurrent_shared = None
    layer.has_image_mask = False
    layer.has_valid_tokens = True
    residual = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    live_counts = torch.tensor([2, 1], dtype=torch.int32)
    metadata = SimpleNamespace(token_ids=torch.tensor([7, 8, 0]), live_counts=live_counts)
    selection = (torch.zeros(3, 1, dtype=torch.int32), None, None)
    layer.attention_hc = lambda source, **kwargs: (source, source, source, source)
    layer.attention = lambda source, m, selected, **kwargs: (source, source, selected)
    layer.attention_reduce = lambda source: source
    layer.ffn_hc = lambda source, *args, **kwargs: (source, source, source, source)
    layer.router_projection = lambda source: source
    observed = []

    def route(logits, *, image_mask=None, num_valid_tokens=None):
        observed.append((image_mask, num_valid_tokens))
        return SimpleNamespace(ids=torch.tensor([[0], [1], [-1]]), weights=logits[:, :1],
                               selected_logits=logits[:, :1])

    layer.router = route
    layer.experts = lambda source, ids, weights, **kwargs: source
    layer.shared = lambda source: source
    layer.mlp_reduce = lambda source: source
    layer.post = lambda source, *args: source
    layer((residual,), torch.zeros(3, 4), metadata, None, selection)
    assert len(observed) == 1
    assert observed[0][0] is None
    assert torch.equal(observed[0][1], torch.tensor([2], dtype=torch.int32))


@pytest.mark.parametrize("rows", [1, 8, 16, 32, 64, 128, 129])
@pytest.mark.parametrize("mode", ["decode", "verify", "draft", "prefill"])
def test_layer_split_mhc_activation_tracks_b12x_support(monkeypatch, rows, mode):
    from b12x.norm import mhc
    from b12x.norm.mhc import _split_lagged

    scratch = decoder.Scratch.allocate(rows, 1, 4, "meta")
    split_calls = []

    class Component:
        plan = object()

        def functional(self, **kwargs):
            return self

    def component(*args, **kwargs):
        return Component()

    def split_mhc(*args, **kwargs):
        split_calls.append((args, kwargs))
        return Component()

    class FakeArena(decoder.ScratchArena):
        def __init__(self):
            self.overlap = True

    for name in ("PreparedMHC", "PreparedAttention", "PreparedAllReduce", "UnquantizedProjection",
                 "PreparedRouter", "PreparedRoutedExperts", "PreparedMLP", "PreparedMHCPost",
                 "ConcurrentSharedExpert"):
        monkeypatch.setattr(decoder, name, component)
    monkeypatch.setattr(decoder, "SplitLaggedMHC", split_mhc)
    monkeypatch.setattr(decoder, "_mhc_weights", lambda *args: None)
    monkeypatch.setattr(decoder, "register_finalizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        mhc,
        "supports_split_lagged",
        lambda device, max_tokens, hidden, dtype: 1 <= int(max_tokens) <= _split_lagged.SPLIT_LAGGED_MAX_TOKENS,
    )
    text = dict(rms_norm_eps=1e-6, hc_eps=1e-6, hc_sinkhorn_iters=20,
                scoring_func="sigmoid", norm_topk_prob=True, routed_scaling_factor=1., swiglu_limit=10.)
    residual_weights = {
        "attn_norm.weight": torch.empty(5120, dtype=torch.bfloat16, device="meta"),
        "ffn_norm.weight": torch.empty(5120, dtype=torch.bfloat16, device="meta"),
    }
    weights = SimpleNamespace(
        engram=None,
        attention=None,
        residual=residual_weights,
        experts=SimpleNamespace(
            vision_correction=None, router=None, correction=None, experts=None, shared=None
        ),
    )
    layer = decoder.PreparedLayer(
        3, weights, None, scratch,
        SimpleNamespace(token_ids=torch.empty(rows, device="meta")),
        SimpleNamespace(config=SimpleNamespace(text=text)), None,
        shard=SimpleNamespace(world_size=4), mode=mode, runtime=object(), coordinator=None,
        session=object(), name="layer", workspace=FakeArena(), carry=False, defer_post=True,
    )
    expected = mode in ("decode", "verify", "draft") and rows <= _split_lagged.SPLIT_LAGGED_MAX_TOKENS
    assert layer.split_mhc is expected
    assert len(split_calls) == (2 if expected else 0)

def test_pipelined_ffn_layer_clamps_valid_tokens_per_microbatch():
    layer = object.__new__(decoder.PreparedLayer)
    layer.engram = layer.concurrent_shared = layer.boundary = layer.post = None
    layer.pipelined_ffn = True
    layer.pipelined_attn = None
    layer.pipelined_attn_hc = False
    layer.defer_mlp_b = False
    layer.half_tokens = 4
    layer.has_image_mask = True
    layer.has_valid_tokens = True

    layer.attention_hc = lambda source, **kwargs: (source, source, source, source)
    layer.attention = lambda source, m, selected, **kwargs: (source, None, selected)
    layer.att_reduce_0 = lambda source, **kwargs: source
    layer.cr_att_1 = SimpleNamespace(start=lambda x, **kw: x, finish=lambda p, d: p)
    layer.cr_mlp_0 = SimpleNamespace(start=lambda x, **kw: x, finish=lambda p, d: p)
    layer.cr_mlp_1 = SimpleNamespace(start=lambda x, **kw: x, finish=lambda p, d: p)
    layer.ffn_hc = lambda source, *args, **kwargs: (source, source, source, source)
    layer.router_projection = lambda source: source
    observed = []

    def route(logits, *, image_mask, num_valid_tokens=None):
        observed.append((
            image_mask.tolist(),
            None if num_valid_tokens is None else num_valid_tokens.tolist(),
            None if num_valid_tokens is None else num_valid_tokens.dtype,
        ))
        rows = logits.shape[0]
        return SimpleNamespace(
            ids=torch.zeros((rows, 1), dtype=torch.int32),
            weights=torch.ones((rows, 1), dtype=torch.float32),
            selected_logits=logits[:, :1],
        )

    layer.router = route
    layer.experts = lambda source, ids, weights, **kwargs: source
    layer.shared = lambda source: torch.zeros_like(source)

    residual = torch.ones((8, 2), dtype=torch.float32)
    tokens = torch.tensor([1, 129280, 2, 3, 129281, 4, 5, 6])
    selection = (torch.zeros((8, 1), dtype=torch.int32), None, None)

    for live, expected_a, expected_b in ((-1, 0, 0), (0, 0, 0), (3, 3, 0), (4, 4, 0), (6, 4, 2), (8, 4, 4), (10, 4, 4)):
        observed.clear()
        meta = SimpleNamespace(token_ids=tokens, live_counts=torch.tensor([live, int(live > 0)], dtype=torch.int32))
        layer((residual,), torch.zeros((8, 4)), meta, None, selection)
        assert observed == [
            ([False, True, False, False], [expected_a], torch.int32),
            ([True, False, False, False], [expected_b], torch.int32),
        ]

    observed.clear()
    layer.has_valid_tokens = False
    meta_without_counts = SimpleNamespace(token_ids=tokens)
    layer((residual,), torch.zeros((8, 4)), meta_without_counts, None, selection)
    assert observed == [
        ([False, True, False, False], None, None),
        ([True, False, False, False], None, None),
    ]


def test_split_mhc_layer_passes_num_valid_tokens_before_prequant_experts():
    layer = object.__new__(decoder.PreparedLayer)
    layer.engram = layer.concurrent_shared = layer.boundary = layer.post = None
    layer.pipelined_ffn = False
    layer.pipelined_attn = None
    layer.pipelined_attn_hc = False
    layer.split_mhc = True
    layer.has_valid_tokens = True
    layer.has_image_mask = False

    pending = SimpleNamespace(pre_out=torch.zeros((4, 4)))
    layer.attention_hc = SimpleNamespace(
        post_y_norm=lambda *args, **kwargs: (args[0], args[0], None, None),
        start_sinkhorn=lambda *args: pending,
        finish_sinkhorn=lambda p, dep: (dep, dep, p.pre_out),
    )
    layer.attention = lambda source, m, selected, **kwargs: (source, None, selected)
    layer.attention_reduce = lambda source, **kwargs: source
    prequant_v = torch.ones((4, 4), dtype=torch.uint8)
    prequant_s = torch.ones((4, 1), dtype=torch.uint8)
    layer.ffn_hc = SimpleNamespace(
        post_y_norm=lambda *args, **kwargs: (args[0], args[0], prequant_v, prequant_s),
        start_sinkhorn=lambda *args: pending,
        finish_sinkhorn=lambda p, dep: (dep, dep, p.pre_out),
    )
    layer.router_projection = lambda source: source
    seen = []

    def route(logits, *, image_mask, num_valid_tokens):
        seen.append(("route", image_mask, num_valid_tokens.tolist()))
        return SimpleNamespace(ids=torch.zeros((4, 1), dtype=torch.int32),
                               weights=torch.ones((4, 1), dtype=torch.float32),
                               selected_logits=logits[:, :1])

    def experts(source, ids, weights, **kwargs):
        seen.append(("experts", kwargs["prequant_a_values"] is prequant_v, kwargs["prequant_a_scales"] is prequant_s))
        return source

    layer.router = route
    layer.experts = experts
    layer.shared = lambda source: torch.zeros_like(source)
    layer.mlp_reduce = lambda source, **kwargs: source

    meta = SimpleNamespace(token_ids=torch.zeros(4, dtype=torch.int64),
                           live_counts=torch.tensor([3, 1], dtype=torch.int32))
    layer((torch.ones((4, 4)),), torch.zeros((4, 4)), meta, None, (torch.zeros((4, 1), dtype=torch.int32), None, None))
    assert seen == [("route", None, [3]), ("experts", True, True)]
