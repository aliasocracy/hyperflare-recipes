# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""MiniMax M3 prepared forwards preserve explicit runtime operands."""

import os
from types import SimpleNamespace

import pytest
import torch
from torch import nn


class Norm(nn.Module):
    def __init__(self, weight, eps=1e-6):
        super().__init__()
        self.weight = weight
        self.eps = eps

    def forward(self, source, update=None):
        if update is not None:
            source.add_(update)
        return torch.nn.functional.rms_norm(
            source.float(), (source.shape[-1],), self.weight.float(), self.eps
        ).bfloat16()


class FeedForward(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = weight

    def forward(self, source, *, metadata=None):
        return (source @ self.weight).bfloat16()


def test_minimax_explicit_metadata_preserves_canonical_unfused_forward():
    from transformers.models.minimax_m3_vl.modeling_minimax_m3_vl import MiniMaxM3VLDecoderLayer
    from hyperflare_recipes.recipes.minimax_m3.decoder import CanonicalPreparedLayer, _Attention, _FeedForward, _Norm

    torch.manual_seed(19)
    source = torch.randn(3, 8).bfloat16()
    metadata = SimpleNamespace(live_counts=torch.tensor([3, 1], dtype=torch.int32))
    module = MiniMaxM3VLDecoderLayer.__new__(MiniMaxM3VLDecoderLayer)
    nn.Module.__init__(module)
    module.input_layernorm = _Norm(Norm(torch.randn(8).bfloat16()))
    module.post_attention_layernorm = _Norm(Norm(torch.randn(8).bfloat16()))
    aw, fw = (torch.randn(8, 8).bfloat16() for _ in range(2))
    module.self_attn = _Attention(lambda value, **kwargs: value @ aw, lambda value: value)
    module.mlp = _FeedForward(FeedForward(fw), lambda value: value)
    layer = CanonicalPreparedLayer.__new__(CanonicalPreparedLayer)
    layer.module = module
    expected = module(source.clone(), metadata=metadata, lengths=None, schedule_storage=None)
    actual = layer(source.clone(), metadata=metadata, lengths=None, schedule_storage=None)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

def test_minimax_grouped_routes_pass_runtime_weights_and_ids_to_fused_reduction():
    from hyperflare_recipes.components.collectives import WeightedGroupSource
    from hyperflare_recipes.recipes.minimax_m3.decoder import PreparedDecoderLayer

    source = torch.arange(8.).view(2, 4).bfloat16()
    grouped = WeightedGroupSource(torch.arange(24.).view(2, 3, 4).bfloat16(),
        torch.ones(2, 3), torch.tensor([[0, 1, 2], [2, 1, 0]], dtype=torch.int32), 3)
    shared = source + 4
    layer = PreparedDecoderLayer.__new__(PreparedDecoderLayer)
    layer.fused = True
    layer.attention_reduce = layer.final_reduce = None
    layer.attention = lambda source, **kwargs: source
    layer.post_norm = lambda source, residual: source
    layer.feed_forward = lambda source, **kwargs: (grouped, shared)
    seen = []

    def reduce(values, residual, *, input_addend, group_weights, group_ids):
        assert values is grouped.values and input_addend is shared
        assert group_weights is grouped.weights and group_ids is grouped.ids
        seen.append(values)
        return values.float().sum(1).bfloat16() + input_addend

    layer.output_norm = reduce
    output, update = layer(source, source.clone(), metadata=None, lengths=None, schedule_storage=None)
    assert update is None and seen
    assert torch.equal(output, grouped.values.float().sum(1).bfloat16() + shared)

def test_minimax_verification_commit_uses_returned_rows_and_accepted_counts():
    from hyperflare_recipes.recipes.minimax_m3.decoder import PreparedDecoder as MiniMaxDecoder

    decoder = MiniMaxDecoder.__new__(MiniMaxDecoder)
    decoder.taps = {1: 0, 2: 1}
    backing = torch.zeros(4, 1)
    history = torch.full((4, 2, 3), -19., dtype=torch.bfloat16)
    decoder.pool = SimpleNamespace(backing=backing, region=lambda name: history)
    records = torch.arange(36.).view(6, 2, 3).bfloat16()
    metadata = SimpleNamespace(query_start_loc=torch.tensor([0, 3, 6], dtype=torch.int32),
                               state_rows=torch.tensor([1, 2]))
    decoder.commit(torch.tensor([2, 0], dtype=torch.int32), records, metadata)
    assert torch.equal(history[1], records[1])
    assert torch.all(history[[0, 2, 3]] == -19)
    decoder.commit(torch.tensor([0, 3], dtype=torch.int32), records + 32, metadata)
    assert torch.equal(history[2], (records + 32)[5])
    assert torch.equal(history[1], records[1])


def test_minimax_vision_attention_materializes_contiguous_runtime_qkv():
    from hyperflare_recipes.recipes.minimax_m3 import vision as module

    operation = module.VisionAttention.__new__(module.VisionAttention)
    nn.Module.__init__(operation)
    operation.query_shape = (2, 1, 80)
    operation.qkv = nn.Linear(80, 240, dtype=torch.bfloat16)
    operation.output = nn.Linear(80, 80, dtype=torch.bfloat16)
    operation.bias = torch.zeros(80, dtype=torch.bfloat16)
    operation.reduce = operation.reduction = lambda source: source
    operation.inverse = torch.arange(13).float() / 13
    cu = torch.tensor([0, 2], dtype=torch.int32)
    observed = []

    def attention(query, key, value, boundaries):
        assert boundaries is cu
        assert all(tensor.is_contiguous() for tensor in (query, key, value))
        observed.append((query, key, value))
        return value.clone()

    operation.attention = attention
    source = torch.randn(2, 80).bfloat16()
    output, auxiliary = operation(source, positions=torch.tensor([[0, 0], [1, 1]]), cu=cu)
    assert auxiliary is None and output.shape == source.shape and observed
    expected_value = operation.qkv(source).chunk(3, -1)[2].reshape(2, 1, 80)
    torch.testing.assert_close(observed[0][2], expected_value, rtol=0, atol=0)


def test_minimax_dspark_staged_window_matches_independent_reference():
    from hyperflare_recipes.recipes.minimax_m3.draft import stage_window

    torch.manual_seed(0)
    rows, window, heads, dim = 3, 8, 1, 16
    pages, page_size = 2, 8
    capacity = pages * page_size
    history = (torch.randn((4, window, heads, dim)) * 5.0).to(torch.float8_e4m3fn)
    values = torch.randn((5, heads, dim)) * 100.0
    values[0, 0, 0] = 600.0
    values[1, 0, 1] = -600.0
    values[3, 0, 2] = 500.0
    values[4, 0, 3] = -500.0
    metadata = SimpleNamespace(
        starts=torch.tensor([3, 10, 10]),
        lengths=torch.tensor([3, 2, 0], dtype=torch.int32),
        state_rows=torch.tensor([2, 1, 3]),
        query_start_loc=torch.tensor([0, 3, 5, 5], dtype=torch.int32),
    )
    shape = (rows * pages, page_size, heads, dim)
    staged = stage_window(history, values, shape, metadata, window)

    expected = torch.zeros((rows, capacity, heads, dim), dtype=torch.float32)
    for row in range(rows):
        length = int(metadata.lengths[row].item())
        if length == 0:
            continue
        start = int(metadata.starts[row].item())
        prefix = min(max(start, 0), window)
        state_row = int(metadata.state_rows[row].item())
        q_start = int(metadata.query_start_loc[row].item())
        for offset in range(prefix):
            pos = (start - prefix + offset) % window
            expected[row, offset] = history[state_row, pos].float()
        for offset in range(length):
            expected[row, prefix + offset] = values[q_start + offset].float()
    expected_fp8 = expected.clamp(-448, 448).to(torch.float8_e4m3fn).reshape(shape)

    assert staged.dtype == torch.float8_e4m3fn
    assert staged.shape == shape
    torch.testing.assert_close(staged.float(), expected_fp8.float(), rtol=0, atol=0)
    staged_rows = staged.view(rows, capacity, heads, dim).float()
    assert staged_rows[0, 3, 0, 0].item() == 448.0
    assert staged_rows[0, 4, 0, 1].item() == -448.0
    assert staged_rows[1, 8, 0, 2].item() == 448.0
    assert staged_rows[1, 9, 0, 3].item() == -448.0
    assert staged_rows[0, 6:].abs().max().item() == 0.0
    assert staged_rows[1, 10:].abs().max().item() == 0.0
    assert staged_rows[2].abs().max().item() == 0.0


@torch.no_grad()
@pytest.mark.parametrize(
    ("batch", "q_rows", "requested", "expected"),
    [
        (4, 4, None, 1),
        (4, 8, None, 8),
        (4, 4, 6, 4),
        (12, 12, 6, 6),
        (1, 2, 6, 2),
        (2, 4, 6, 4),
    ],
)
def test_prepared_msa_indexer_max_q_per_request_sizing(monkeypatch, batch, q_rows, requested, expected):
    from hyperflare_recipes.components import msa_attention

    captured = {}

    def fake_plan(caps, **kwargs):
        captured["caps"] = caps
        return SimpleNamespace(request=lambda **kw: None)

    monkeypatch.setattr(msa_attention, "plan_msa", fake_plan)
    monkeypatch.setattr(msa_attention, "declare", lambda *args, **kwargs: None)
    monkeypatch.setattr(msa_attention, "register_finalizer", lambda *args, **kwargs: None)

    msa_attention.PreparedMSAIndexer(
        query=torch.empty((q_rows, 4, 128), dtype=torch.float8_e4m3fn),
        cache=torch.empty((16, 128, 128), dtype=torch.float8_e4m3fn),
        page_table=torch.zeros((batch, 4), dtype=torch.int32),
        lengths=torch.ones((batch,), dtype=torch.int32),
        cu_seqlens_q=torch.arange(batch + 1, dtype=torch.int32),
        positions=torch.zeros((q_rows,), dtype=torch.int32),
        output=torch.empty((4, q_rows, 16), dtype=torch.int32),
        session=SimpleNamespace(),
        workspace=SimpleNamespace(),
        name="test.indexer",
        max_q_per_request=requested,
    )
    assert captured["caps"].max_q_per_request == expected


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)
@pytest.mark.parametrize(("batch", "q_rows", "requested", "expected"), [(1, 2, 6, 2), (4, 4, 6, 4)])
def test_prepared_msa_indexer_plans_explicit_multi_token_width_on_cuda(batch, q_rows, requested, expected):
    from hyperflare_recipes.components.msa_attention import PreparedMSAIndexer
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda", 0)
    pages_per_req = 20
    total_pages = batch * pages_per_req
    per_req = q_rows // batch
    with RecordedPreparationSession(
        device=device,
        checkpoint="msa-indexer",
        workload_schema="msa-indexer",
        numerical_policy="default",
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        index = PreparedMSAIndexer(
            query=torch.randn((q_rows, 4, 128), device=device).to(torch.float8_e4m3fn),
            cache=torch.randn((total_pages, 128, 128), device=device).to(torch.float8_e4m3fn),
            page_table=torch.arange(total_pages, dtype=torch.int32, device=device).view(batch, pages_per_req),
            lengths=torch.full((batch,), 2049, dtype=torch.int32, device=device),
            cu_seqlens_q=torch.arange(batch + 1, dtype=torch.int32, device=device) * per_req,
            positions=torch.arange(q_rows, dtype=torch.int32, device=device) % per_req + (2049 - per_req),
            output=torch.empty((4, q_rows, 16), device=device, dtype=torch.int32),
            session=session,
            workspace=arena,
            name="test.indexer.cuda",
            max_q_per_request=requested,
        )
        assert index.plan.query.max_q_per_request == expected
        session.tune()
        selected = index()
    torch.cuda.synchronize(device)
    assert selected.shape == (4, q_rows, 16)
    assert ((selected >= -1) & (selected < pages_per_req)).all()
    assert (selected >= 0).any()

