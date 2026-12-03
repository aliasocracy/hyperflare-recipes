# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Inkling 2 row sharding, residual mix tracing, and quantization planning."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.moe import PreparedRoutedExperts
from hyperflare_recipes.components.row_shards import RowShards
from hyperflare_recipes.parameters import DraftQuantizationParameters
from hyperflare_recipes.recipes.inkling2 import residual as inkling_residual
from ignition.errors import UsageError
from ignition.parameters import ParameterContext


def test_row_shards_halo_and_tail_exchange_matches_contiguous():
    world, tokens, halo, columns = 4, 32, 3, 8
    full = torch.arange(tokens * columns, dtype=torch.bfloat16).reshape(tokens, columns)
    starts = torch.tensor([0, 0, 0], dtype=torch.int32)
    lengths = torch.tensor([5, 11, 16], dtype=torch.int32)
    qsl = torch.tensor([0, 5, 16, 32], dtype=torch.int32)
    requests = torch.cat([torch.full((int(n),), i, dtype=torch.int32) for i, n in enumerate(lengths)])
    positions = torch.cat([torch.arange(int(n), dtype=torch.int32) for n in lengths])
    meta = SimpleNamespace(
        starts=starts,
        lengths=lengths,
        query_start_loc=qsl,
        requests=requests,
        positions=positions,
        state_rows=torch.arange(3, dtype=torch.int32),
        live_counts=torch.tensor([tokens], dtype=torch.int32),
    )

    shards = [RowShards.of(r, world, tokens, full.device, halo=halo) for r in range(world)]
    shard_metas = [s.metadata(meta) for s in shards]
    rows = tokens // world
    extended = []
    edges = []
    for r, (s, sm) in enumerate(zip(shards, shard_metas, strict=True)):
        ext = torch.zeros((halo + rows, columns), dtype=full.dtype)
        ext[halo:] = full[r * rows : (r + 1) * rows]
        extended.append(ext)
        edges.append(s.edges(ext, sm))

    exchanged = torch.stack(edges, dim=1).reshape(edges[0].shape[0], world * columns)
    expected_tails = torch.cat([
        full[int(qsl[i]) + max(int(lengths[i]) - halo, 0) : int(qsl[i + 1])]
        for i in range(len(lengths))
    ], dim=0)

    for r, (s, sm, ext) in enumerate(zip(shards, shard_metas, extended, strict=True)):
        tails = s.place_edges(ext, exchanged, sm)
        torch.testing.assert_close(tails, expected_tails)
        expected_halo = full[(r - 1) * rows + rows - halo : r * rows] if r > 0 else full[rows - halo : rows]
        torch.testing.assert_close(ext[:halo], expected_halo)


def test_draft_quantization_parameters_allow_empty_draft_body_methods():
    context = ParameterContext(
        checkpoint=SimpleNamespace(alias="inkling-2-mini"),
        root=SimpleNamespace(speculation=SimpleNamespace(draft_tokens=7, method=None)),
    )
    params = DraftQuantizationParameters(
        draft_head_quantization="nvfp4",
        markov_head_quantization="fp8",
        draft_body_quantization="mxfp8",
        draft_head_choices=("nvfp4",),
        markov_head_choices=("fp8",),
        draft_body_choices=("mxfp8",),
        draft_body_methods=(),
    )
    params.validate(context)

    restricted = DraftQuantizationParameters(
        draft_body_quantization="mxfp8",
        draft_body_choices=("mxfp8",),
        draft_body_methods=("dflash2",),
    )
    with pytest.raises(UsageError, match="--speculative-method dflash2"):
        restricted.validate(context)


def test_residual_mix_tracing_bypasses_triton_compile(monkeypatch):
    calls = []

    def fake_launch(kernel, compiled, arguments, grid, **options):
        calls.append((kernel, compiled, grid))

    monkeypatch.setattr(inkling_residual, "launch_triton", fake_launch)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)

    mix = inkling_residual.PreparedResidualMix.__new__(inkling_residual.PreparedResidualMix)
    mix.tokens = 4
    mix.hidden = 8
    mix.sources = 2
    mix.streams = 2
    mix.addend = False
    mix.eps = 1e-6
    mix.split_streams = False
    mix.compiled = None
    mix.fused_compiled = None
    mix.options = {}
    mix.queries = torch.zeros(2, 8)
    mix.norms = (torch.ones(8), torch.ones(8))
    mix._can_use_sm103_cuda = lambda *_: False

    def fail_prepare(_sample):
        raise AssertionError("_prepare_triton_kernels must not run while compiling")

    mix._prepare_triton_kernels = fail_prepare
    sources = (torch.zeros(4, 8), torch.zeros(4, 8))

    out_mix = mix.mix(sources)
    out_norm = mix(sources)
    assert len(out_mix) == 2 and len(out_norm) == 2
    assert len(calls) == 2
    assert calls[0][1] is None and calls[1][1] is None


@pytest.mark.parametrize("tokens,expected_mode", [(16, "a16"), (64, "a16"), (128, "a4")])
def test_routed_experts_resolves_single_capacity_a16_cutoff(monkeypatch, tokens, expected_mode):
    captured = {}

    class FakeFusedMoe:
        @staticmethod
        def ExecutionCapacity(**kwargs):
            return SimpleNamespace(**kwargs)

        @staticmethod
        def bind(*args, **kwargs):
            return SimpleNamespace()

        @staticmethod
        def plan_execution(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                scratch_specs=lambda: (
                    SimpleNamespace(shape=(64,), dtype=torch.uint8, device=torch.device("cpu"), nbytes=64),
                ),
                request=lambda **_: SimpleNamespace(spec=None),
            )

    monkeypatch.setattr("hyperflare_recipes.components.moe.fused_moe", FakeFusedMoe)
    monkeypatch.setattr("hyperflare_recipes.components.moe.declare", lambda *args, **kwargs: None)
    experts = SimpleNamespace(
        _impl=SimpleNamespace(nvfp4_csf=None),
        nvfp4_csf=None,
        has_csf_blocks=False,
        representation=None,
        num_experts=8,
        w1_fp4=None,
        w2_fp4=None,
        w1_blockscale=None,
        w2_blockscale=None,
        w1_alphas=None,
        w2_alphas=None,
        a1_gscale=None,
        a2_gscale=None,
        plan=SimpleNamespace(
            activation=SimpleNamespace(
                a16_max_tokens=64,
                outer_scale="token",
                mode=SimpleNamespace(value="a4"),
            )
        ),
    )
    session = SimpleNamespace(declare=lambda reqs: None)
    source = torch.zeros(tokens, 16, dtype=torch.bfloat16)
    ids = torch.zeros(tokens, 2, dtype=torch.int32)
    weights = torch.zeros(tokens, 2, dtype=torch.float32)
    output = torch.zeros(tokens, 16, dtype=torch.bfloat16)

    PreparedRoutedExperts(
        source,
        experts,
        ids,
        weights,
        output,
        session=session,
        name="test-experts",
    )
    assert captured["activation_mode"] == expected_mode
