# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

import os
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


def test_row_shard_roce_non_overlapping_layer_keeps_zero_reserve_sms_with_active_arena_parallel(
    monkeypatch,
):
    from ignition.preparation.scratch import ScratchArena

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
    monkeypatch.setattr(collectives, "_roce", lambda rt: True)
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
    rows = 1024
    scratch = decoder.Scratch.allocate(rows, 1, 4, "meta")
    metadata = SimpleNamespace(
        token_ids=torch.empty(rows, dtype=torch.int64, device="meta"),
        live_counts=torch.empty(2, dtype=torch.int32, device="meta"),
    )
    shard_rows = (
        torch.empty(rows // 4, dtype=torch.int64, device="meta"),
        torch.empty(1, dtype=torch.int32, device="meta"),
    )
    runtime = SimpleNamespace(pipe_blocks=4)

    # Prior layer registered a parallel overlap on the shared arena (e.g., router vs ffn_vals).
    arena = ScratchArena("cpu")
    arena.register_parallel(SimpleNamespace(name="prev_gather"), SimpleNamespace(name="prev_router"), reserve_sms=4)
    assert arena.reserve_sms_floor == 4

    layer_non_overlap = decoder.PreparedLayer(
        20, weights, None, scratch, metadata, SimpleNamespace(config=SimpleNamespace(text=text)), None,
        shard=SimpleNamespace(world_size=4), mode="prefill", runtime=runtime, coordinator=None,
        session=object(), name="layer20", workspace=arena, carry=False, defer_post=True,
        row_shard_roce=True, shard_rows=shard_rows, ffn_overlaps_roce=False,
    )
    assert capacities[-1].reserve_sms == 0
    # Registering a concurrent collective against this layer's experts still fails closed.
    with pytest.raises(ValueError, match="requires at least 4 reserved SMs"):
        arena.register_parallel(SimpleNamespace(name="engram_gather"), layer_non_overlap.experts.plan, reserve_sms=4)

    layer_overlap = decoder.PreparedLayer(
        13, weights, None, scratch, metadata, SimpleNamespace(config=SimpleNamespace(text=text)), None,
        shard=SimpleNamespace(world_size=4), mode="prefill", runtime=runtime, coordinator=None,
        session=object(), name="layer13", workspace=arena, carry=False, defer_post=True,
        row_shard_roce=True, shard_rows=shard_rows, ffn_overlaps_roce=True,
    )
    assert capacities[-1].reserve_sms == 4
    arena.register_parallel(SimpleNamespace(name="engram_gather"), layer_overlap.experts.plan, reserve_sms=4)

    # An explicit arena-wide min_reserve_sms floor still dominates exact_reserve_sms=True.
    arena_floor = ScratchArena("cpu", min_reserve_sms=6)
    decoder.PreparedLayer(
        21, weights, None, scratch, metadata, SimpleNamespace(config=SimpleNamespace(text=text)), None,
        shard=SimpleNamespace(world_size=4), mode="prefill", runtime=runtime, coordinator=None,
        session=object(), name="layer21", workspace=arena_floor, carry=False, defer_post=True,
        row_shard_roce=True, shard_rows=shard_rows, ffn_overlaps_roce=False,
    )
    assert capacities[-1].reserve_sms == 6


def test_row_shard_roce_engram_overlap_targets_selects_only_overlapping_layers(monkeypatch):
    monkeypatch.setattr(decoder, "_is_dma_runtime", lambda rt: False)
    monkeypatch.setattr(decoder, "row_shard_surfaces", lambda rt: True)

    layers = [
        SimpleNamespace(engram={"projection_full": object()} if i in (1, 14) else None)
        for i in range(40)
    ]
    # pipe_bytes = 16 MiB, world = 2 -> row_bytes = 12288, max_rows = 1365.
    rt_16m = SimpleNamespace(pipe_bytes=16 * 1024 * 1024)
    # 4096 tokens -> 4 chunks: layer 1 has only 1 candidate ([0], 4 > 2*1 -> not overlapped);
    # layer 14 has 12 candidates ([2..13]) -> last 4 layers [10, 11, 12, 13].
    targets_4k = decoder._row_shard_roce_engram_overlap_targets(
        layers, decoder_start=40, encoder_tokens=4096, world=2,
        can_overlap=True, layer_runtime_fn=lambda _: rt_16m,
    )
    assert targets_4k == {10, 11, 12, 13}

    # 1024 tokens -> 1 chunk: layer 1 overlaps [0], layer 14 overlaps [13].
    targets_1k = decoder._row_shard_roce_engram_overlap_targets(
        layers, decoder_start=40, encoder_tokens=1024, world=2,
        can_overlap=True, layer_runtime_fn=lambda _: rt_16m,
    )
    assert targets_1k == {0, 13}

    # <512 tokens disables Engram all-gather overlap completely.
    assert decoder._row_shard_roce_engram_overlap_targets(
        layers, decoder_start=40, encoder_tokens=256, world=2,
        can_overlap=True, layer_runtime_fn=lambda _: rt_16m,
    ) == set()

    # Stub runtime without pipe_bytes falls back conservatively to all candidate pre-engram layers.
    targets_stub = decoder._row_shard_roce_engram_overlap_targets(
        layers, decoder_start=40, encoder_tokens=4096, world=2,
        can_overlap=True, layer_runtime_fn=lambda _: SimpleNamespace(),
    )
    assert targets_stub == ({0} | set(range(2, 14)))


def test_resolve_moe_reserve_sms_edge_cases():
    from ignition.preparation.scratch import ScratchArena

    # allow_none=False rejects None (SM103 / tiered_moe contract); allow_none=True coerces None -> 0.
    arena = ScratchArena("cpu")
    with pytest.raises(ValueError, match="non-negative integer"):
        moe.resolve_moe_reserve_sms(arena, None)
    assert moe.resolve_moe_reserve_sms(arena, None, allow_none=True) == 0

    # overlap=False delegates to workspace.resolve_reserve_sms() without dropping caller floor.
    no_overlap = ScratchArena("cpu", overlap=False, min_reserve_sms=6)
    assert moe.resolve_moe_reserve_sms(no_overlap, 0, exact_reserve_sms=True) == 0
    assert moe.resolve_moe_reserve_sms(no_overlap, 6, exact_reserve_sms=True) == 6

    # Dual-probe prefers public min_reserve_sms before private _min_reserve_sms.
    class PublicFloorArena(ScratchArena):
        @property
        def min_reserve_sms(self):
            return 8

    pub_arena = PublicFloorArena("cpu", min_reserve_sms=2)
    assert moe.resolve_moe_reserve_sms(pub_arena, 0, exact_reserve_sms=True) == 8

    # Missing both attributes fails closed with AttributeError rather than silently dropping floor.
    broken = ScratchArena.__new__(ScratchArena)
    broken.overlap = True
    with pytest.raises(AttributeError, match="min_reserve_sms"):
        moe.resolve_moe_reserve_sms(broken, 0, exact_reserve_sms=True)


def test_prepared_decoder_row_shard_roce_engram_overlap_parity(monkeypatch):
    from ignition.preparation.scratch import ScratchArena

    recorded = {}

    class StubLayer:
        def __init__(self, index, *args, workspace=None, ffn_overlaps_roce=None, row_shard_roce=False, **kwargs):
            self.index = index
            self.row_shard_roce = row_shard_roce
            self.row_shard_dma = False
            self.ffn_overlaps_roce = ffn_overlaps_roce
            self.ffn_compute_plans = (SimpleNamespace(name=f"layer{index}.experts"),)
            overlaps = bool(workspace.overlap) if ffn_overlaps_roce is None else bool(ffn_overlaps_roce)
            reserve = 4 if (workspace.overlap and overlaps) else 0
            resolved = moe.resolve_moe_reserve_sms(workspace, reserve, exact_reserve_sms=not overlaps)
            workspace.register_cooperative_plan(self.ffn_compute_plans[0], reserve_sms=resolved)
            recorded[index] = resolved
            self.engram = None
            if index in (1, 14):
                # 4 chunks for 4096 tokens with 16 MiB pipe_bytes (max_rows=1365).
                parts = [SimpleNamespace(output=None, runtime=SimpleNamespace(pipe_bytes=16 << 20)) for _ in range(4)]
                bounds = [(0, 1024), (1024, 2048), (2048, 3072), (3072, 4096)]
                self.engram = SimpleNamespace(
                    row_shard_parts=parts,
                    row_shard_bounds=bounds,
                    row_shard=parts[0],
                    has_gather_shards=True,
                )

    class StubConcurrent:
        def __init__(self, part, *, workspace, session, parallel_plans, copy_input=False):
            for plan in parallel_plans:
                workspace.register_parallel(part, plan, reserve_sms=4)
            self.reduce = part

        def functional(self, **kwargs):
            return self

    # Verify _select_ffn_engram_overlap_slots matches _row_shard_roce_engram_overlap_targets
    # and PreparedDecoder placement registers cleanly with real ScratchArena.
    monkeypatch.setattr(decoder, "_is_dma_runtime", lambda rt: False)
    monkeypatch.setattr(decoder, "row_shard_surfaces", lambda rt: True)
    rt = SimpleNamespace(pipe_bytes=16 << 20)
    active_layers = [
        SimpleNamespace(engram={"projection_full": object()} if i in (1, 14) else None)
        for i in range(40)
    ]
    predicted = decoder._row_shard_roce_engram_overlap_targets(
        active_layers, decoder_start=40, encoder_tokens=4096, world=2,
        can_overlap=True, layer_runtime_fn=lambda _: rt,
    )
    assert predicted == {10, 11, 12, 13}

    arena = ScratchArena("cpu")
    layers = [
        StubLayer(i, workspace=arena, row_shard_roce=True, ffn_overlaps_roce=(i in predicted))
        for i in range(40)
    ]
    ffn_engram_overlaps = {}
    for index in (1, 14):
        prev_engram_idx = max((i for i in range(index) if active_layers[i].engram is not None), default=-1)
        ffn_targets = [
            t for t in range(max(0, prev_engram_idx + 1), index)
            if layers[t].row_shard_roce and layers[t].ffn_compute_plans and t not in ffn_engram_overlaps
        ]
        parts = layers[index].engram.row_shard_parts
        chosen = decoder._select_ffn_engram_overlap_slots(ffn_targets, len(parts))
        if chosen is not None:
            for (target,), part in zip(chosen, parts, strict=True):
                assert target in predicted
                StubConcurrent(part, workspace=arena, session=None, parallel_plans=layers[target].ffn_compute_plans)
                ffn_engram_overlaps.setdefault(target, []).append(part)

    assert set(ffn_engram_overlaps) == predicted == {10, 11, 12, 13}
    for i in range(40):
        assert recorded[i] == (4 if i in {10, 11, 12, 13} else 0)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)
@torch.no_grad()
def test_exact_reserve_sms_zero_cuda_graph_replay():
    """PreparedRoutedExperts(exact_reserve_sms=True) captures and replays on CUDA without inheriting arena reserve_sms."""
    from b12x.moe import fused_moe as fm
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda:0")
    E, H, I, K, M = 16, 512, 256, 2, 128
    torch.manual_seed(11)

    from b12x.moe._shared.kernels.reference import moe_reference_w4a8_mx

    w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=device)
    w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=device)
    s13 = torch.full((E, 2 * I, H // 32), 124, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
    s2 = torch.full((E, H, I // 32), 124, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
    gs = torch.ones(E, dtype=torch.float32, device=device)
    w13_ref, w2_ref = w13.clone(), w2.clone()
    s13_ref, s2_ref = s13.clone(), s2.clone()

    plan = fm.plan_weights(
        source=fm.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=fm.ActivationSpec(mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16),
        geometry=fm.MoEGeometry(num_experts=E, hidden_size=H, intermediate_size=I),
    )
    experts = fm.prepare_weights(
        plan=plan,
        weights=fm.PackedWeights(
            w13=w13, w2=w2, w13_block_scales=s13, w2_block_scales=s2,
            w13_global_scales=gs, w2_global_scales=gs,
        ),
    )

    x = torch.randn((M, H), dtype=torch.bfloat16, device=device) * 0.25
    ids = torch.randint(0, E, (M, K), dtype=torch.int32, device=device)
    probs = torch.softmax(torch.randn((M, K), dtype=torch.float32, device=device), dim=-1)

    def _stub_plan(name: str):
        return SimpleNamespace(name=name, memory_requirements=lambda: SimpleNamespace(scratch_nbytes=0))

    def _capture(exact_reserve_sms: bool):
        arena = ScratchArena(device, overlap=True)
        arena.register_parallel(_stub_plan("prev_gather"), _stub_plan("prev_router"), reserve_sms=4)
        out = torch.empty((M, H), dtype=torch.bfloat16, device=device)
        session = RecordedPreparationSession(
            device=device,
            checkpoint="ds41-reserve-sms-cuda",
            workload_schema="unit-sm-reserve",
            numerical_policy="default",
            compile_workers=1,
        )
        session.__enter__()
        session.register_scratch(arena)
        op = moe.PreparedRoutedExperts(
            x, experts, ids, probs, out,
            session=session, name="experts", workspace=arena,
            reserve_sms=0, exact_reserve_sms=exact_reserve_sms,
        )
        assert op.reserve_sms == (0 if exact_reserve_sms else 4)
        session.tune(show_progress=False)
        arena.release_preparation()
        op()
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            op()
        torch.cuda.synchronize(device)
        return session, arena, graph, out

    s_base, a_base, g_base, out_base = _capture(False)
    s_exact, a_exact, g_exact, out_exact = _capture(True)
    try:
        for _ in range(3):
            x.normal_(0, 0.25)
            ids.random_(0, E)
            probs.copy_(torch.softmax(torch.randn((M, K), dtype=torch.float32, device=device), dim=-1))
            a_base.tensor.fill_(255)
            a_exact.tensor.fill_(255)
            alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            g_base.replay()
            g_exact.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == alloc_before
            ref = moe_reference_w4a8_mx(
                x, w13_ref, s13_ref.view(torch.uint8), None, gs, w2_ref, s2_ref.view(torch.uint8), None, gs,
                ids, probs, E, H, I, activation="silu",
            )
            ref_rms = ref.square().mean().sqrt().item()
            assert ref_rms > 0.0
            base_err = (out_base.float() - ref).square().mean().sqrt().item() / ref_rms
            exact_err = (out_exact.float() - ref).square().mean().sqrt().item() / ref_rms
            assert base_err < 0.02, f"baseline vs reference drift: rel_rms={base_err}"
            assert exact_err < 0.02, f"exact_reserve_sms vs reference drift: rel_rms={exact_err}"
            # Both graphs use BF16 atomic reduction (1 ULP = 2^-7 = 0.0078125).
            pair_rms = (out_exact.float() - out_base.float()).square().mean().sqrt().item() / out_base.float().square().mean().sqrt().item()
            assert pair_rms < (1.0 / 128.0), f"CUDA graph replay parity drift: pair_rms={pair_rms}"
    finally:
        s_exact.__exit__(None, None, None)
        s_base.__exit__(None, None, None)
