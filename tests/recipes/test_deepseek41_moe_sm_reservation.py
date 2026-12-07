# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from b12x.moe import fused_moe

from hyperflare_recipes.components import collectives, moe
from hyperflare_recipes.components.collectives import _roce_reserve_sms
from hyperflare_recipes.recipes.deepseek41 import decoder


@pytest.mark.parametrize(
    (
        "mode", "pipelined_ffn", "row_shard_dma", "row_shard_roce",
        "is_roce", "overlap", "runtime", "expected_reserve",
    ),
    [
        pytest.param("prefill", True, True, False, False, False, None, 2, id="row-sharded-dma-prefill"),
        pytest.param("prefill", True, True, False, True, False, object(), 4, id="row-sharded-roce-prefill"),
        pytest.param("prefill", True, False, False, False, False, None, 2, id="pipelined-prefill"),
        pytest.param(
            "prefill", True, False, False, True, False, SimpleNamespace(pipe_blocks=4), 4,
            id="pipelined-prefill-roce-pipe4",
        ),
        pytest.param(
            "prefill", True, False, False, True, False, SimpleNamespace(pipe_blocks=8), 8,
            id="pipelined-prefill-roce-pipe8",
        ),
        pytest.param(
            "prefill", False, False, True, True, True, SimpleNamespace(pipe_blocks=4), 4,
            id="row-sharded-roce-prefill-overlap",
        ),
        pytest.param(
            "prefill", False, False, True, True, True, SimpleNamespace(pipe_blocks=8), 8,
            id="row-sharded-roce-prefill-overlap-pipe8",
        ),
        pytest.param(
            "prefill", False, False, True, True, True, SimpleNamespace(_pipe_blocks=8), 8,
            id="row-sharded-roce-prefill-overlap-private-pipe8",
        ),
        pytest.param(
            "prefill", False, False, True, True, True, None, 4,
            id="row-sharded-roce-prefill-overlap-default",
        ),
        pytest.param(
            "prefill", False, False, True, True, False, SimpleNamespace(pipe_blocks=4), 0,
            id="row-sharded-roce-prefill-no-overlap",
        ),
        pytest.param("prefill", False, False, False, False, False, None, 0, id="ordinary-prefill"),
        pytest.param("decode", False, False, False, False, False, None, 0, id="decode"),
        pytest.param("verify", False, False, False, False, False, None, 0, id="verify"),
        pytest.param("draft", False, False, False, False, False, None, 0, id="draft"),
    ],
)
def test_layer_declares_moe_sm_reservation(
    monkeypatch, mode, pipelined_ffn, row_shard_dma, row_shard_roce,
    is_roce, overlap, runtime, expected_reserve,
):
    capacities = []

    class Component:
        plan = None
        single = True
        up_projection = SimpleNamespace(plan=None)
        down_projection = SimpleNamespace(plan=None)
        activation_plan = None

        def __init__(self, *args, **kwargs):
            pass

        def plans(self):
            return ()

        def functional(self, **kwargs):
            return self

    class ExecutionPlan:
        def request(self, **kwargs):
            return SimpleNamespace(name=kwargs["name"])

    def plan_execution(*, capacity, **kwargs):
        capacities.append(capacity)
        return ExecutionPlan()

    for name in (
        "PreparedMHC", "PreparedAttention", "PreparedGatherShards", "PreparedReduceScatter",
        "PreparedAllReduce", "ConcurrentAllReduce", "ConcurrentGatherShards", "ConcurrentReduceScatter",
        "UnquantizedProjection", "PreparedRouter", "PreparedMLP",
    ):
        monkeypatch.setattr(decoder, name, Component)
    monkeypatch.setattr(collectives, "_roce", lambda rt: rt is not None and is_roce)
    monkeypatch.setattr(decoder, "_mhc_weights", lambda *args: None)
    monkeypatch.setattr(decoder, "register_finalizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(moe, "declare", lambda *args: None)
    monkeypatch.setattr(moe, "register_finalizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(fused_moe, "materialize_scale_templates", lambda experts: None)
    monkeypatch.setattr(fused_moe, "plan_execution", plan_execution)

    routed_experts = SimpleNamespace(
        w1_fp4=None, w2_fp4=None, w1_blockscale=None, w2_blockscale=None,
        w1_alphas=None, w2_alphas=None, a1_gscale=None, a2_gscale=None,
        representation=None, nvfp4_csf=None,
        plan=SimpleNamespace(activation=SimpleNamespace(outer_scale="token")),
        num_experts=384, has_csf_blocks=False,
    )
    weights = SimpleNamespace(engram=None, attention=None, experts=SimpleNamespace(
        vision_correction=None, router=None, correction=None, experts=routed_experts, shared=None,
    ))
    text = dict(rms_norm_eps=1e-6, hc_eps=1e-6, hc_sinkhorn_iters=20,
                scoring_func="sqrtsoftplus", norm_topk_prob=True, routed_scaling_factor=2.5, swiglu_limit=10.)
    rows = 1024 if (pipelined_ffn or row_shard_roce) else 8
    scratch = decoder.Scratch.allocate(rows, 1, 4, "meta")
    metadata = SimpleNamespace(
        token_ids=torch.empty(rows, dtype=torch.int64, device="meta"),
        live_counts=torch.empty(2, dtype=torch.int32, device="meta"),
    )
    if row_shard_dma:
        shard_size = rows // 8
        shard_rows = (
            torch.empty(shard_size, dtype=torch.int64, device="meta"),
            torch.empty(shard_size, dtype=torch.int64, device="meta"),
            torch.empty(1, dtype=torch.int32, device="meta"),
            torch.empty(1, dtype=torch.int32, device="meta"),
        )
    elif row_shard_roce:
        shard_size = rows // 4
        shard_rows = (
            torch.empty(shard_size, dtype=torch.int64, device="meta"),
            torch.empty(1, dtype=torch.int32, device="meta"),
        )
    else:
        shard_rows = None
    decoder.PreparedLayer(
        3, weights, None, scratch, metadata, SimpleNamespace(config=SimpleNamespace(text=text)), None,
        shard=SimpleNamespace(world_size=4), mode=mode, runtime=runtime, coordinator=None, session=object(),
        name="layer", workspace=SimpleNamespace(overlap=overlap), carry=False, defer_post=True,
        pipelined_ffn=pipelined_ffn, pipelined_attn="full" if row_shard_dma else None,
        row_shard_dma=row_shard_dma, row_shard_roce=row_shard_roce, shard_rows=shard_rows,
    )

    assert [(capacity.max_tokens, capacity.reserve_sms) for capacity in capacities] == [
        (rows // 2 if pipelined_ffn else rows, expected_reserve),
    ]


@pytest.mark.parametrize(
    ("runtime", "expected"),
    [
        (None, 4),
        (SimpleNamespace(), 4),
        (SimpleNamespace(pipe_blocks=None), 4),
        (SimpleNamespace(_pipe_blocks=None), 4),
        (SimpleNamespace(pipe_blocks=4), 4),
        (SimpleNamespace(pipe_blocks=8), 8),
        (SimpleNamespace(_pipe_blocks=8), 8),
    ],
)
def test_roce_reserve_sms_valid(runtime, expected):
    assert _roce_reserve_sms(runtime) == expected


@pytest.mark.parametrize(
    "runtime",
    [
        SimpleNamespace(pipe_blocks=0),
        SimpleNamespace(pipe_blocks=-4),
        SimpleNamespace(pipe_blocks=False),
        SimpleNamespace(pipe_blocks=True),
        SimpleNamespace(pipe_blocks="4"),
        SimpleNamespace(pipe_blocks=4.0),
        SimpleNamespace(_pipe_blocks=0),
        SimpleNamespace(_pipe_blocks=False),
    ],
)
def test_roce_reserve_sms_rejects_invalid_pipe_blocks(runtime):
    with pytest.raises(ValueError, match="pipe_blocks"):
        _roce_reserve_sms(runtime)
