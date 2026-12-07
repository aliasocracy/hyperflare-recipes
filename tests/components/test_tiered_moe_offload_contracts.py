# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for hoisted tiered MoE offloading components and dispatch."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
import subprocess
import sys
from types import SimpleNamespace
import dataclasses

import pytest
import torch

from hyperflare_recipes.components.moe import PreparedRoutedExperts
from hyperflare_recipes.components.tiered_moe_offload import (
    ALIGN_4K,
    DEFAULT_PREDICTOR_REPOSITORY,
    DEFAULT_PREDICTOR_REVISION,
    EMBED_RESHAPER_KEYS,
    OffloadedLayerScales,
    PreparedTieredRoutedExperts,
    SHADOW_ATTN_DIM,
    SHADOW_LAYER_NVME_KEYS,
    SHADOW_LAYER_REQUIRED_KEYS,
    SHADOW_SHARED_KEYS,
    TieredExpertExtentPacker,
    TieredMoeAttachment,
    TieredMoeConfig,
    TieredMoeRuntime,
    parse_hf_weights_uri,
    resolve_predictor_weights,
    validate_offload_checkpoint,
)
from hyperflare_recipes.parameters import TieredMoeOffloadParameters
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.preparation.execution import AsyncTransferChannel, TunedBinding, TuningGraph
from ignition.preparation.rebuild_manifest import weight_views


def _dummy_scales(layer: int = 0) -> OffloadedLayerScales:
    return OffloadedLayerScales(
        a1_gscale=torch.ones(4, dtype=torch.float32),
        w1_alphas=torch.ones(4, dtype=torch.float32),
        a2_gscale=torch.ones(4, dtype=torch.float32),
        w2_alphas=torch.ones(4, dtype=torch.float32),
        num_experts=4,
        hidden_size=64,
        intermediate_size=32,
        layer=layer,
    )


def _fake_prepared_experts(num_experts: int = 4, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    w1 = torch.randint(0, 256, (num_experts, 16, 16), dtype=torch.uint8, generator=gen)
    w2 = torch.randint(0, 256, (num_experts, 16, 16), dtype=torch.uint8, generator=gen)
    w1s = torch.randint(0, 256, (num_experts, 4, 16), dtype=torch.uint8, generator=gen)
    w2s = torch.randint(0, 256, (num_experts, 4, 16), dtype=torch.uint8, generator=gen)
    a1g = torch.linspace(1.0 + seed, 2.0 + seed, num_experts, dtype=torch.float32)
    w1a = torch.linspace(2.0 + seed, 3.0 + seed, num_experts, dtype=torch.float32)
    a2g = torch.linspace(3.0 + seed, 4.0 + seed, num_experts, dtype=torch.float32)
    w2a = torch.linspace(4.0 + seed, 5.0 + seed, num_experts, dtype=torch.float32)

    @dataclass(frozen=True)
    class _FakeGeometry:
        num_experts: int

    @dataclass(frozen=True)
    class _FakeImplPlan:
        num_experts: int

    @dataclass(frozen=True)
    class _FakeOuterPlan:
        geometry: _FakeGeometry
        _impl: _FakeImplPlan

    impl_plan = _FakeImplPlan(num_experts=num_experts)
    outer_plan = _FakeOuterPlan(geometry=_FakeGeometry(num_experts=num_experts), _impl=impl_plan)
    impl = SimpleNamespace(
        plan=impl_plan,
        nvfp4_csf=None,
        representation=None,
        w1_fp4=w1,
        w2_fp4=w2,
        w1_blockscale=w1s,
        w2_blockscale=w2s,
        a1_gscale=a1g,
        w1_alphas=w1a,
        a2_gscale=a2g,
        w2_alphas=w2a,
    )
    return SimpleNamespace(
        plan=outer_plan,
        _impl=impl,
        num_experts=num_experts,
        hidden_size=64,
        intermediate_size=32,
    )


def test_offloaded_layer_scales_hides_runtime_from_weight_views():
    scales = _dummy_scales(layer=3)
    fake_runtime = SimpleNamespace(tag="runtime", extra_tensor=torch.zeros(16))
    scales.bind_runtime(fake_runtime)

    assert scales.runtime is fake_runtime
    assert "runtime" not in {f.name for f in dataclasses.fields(scales)}
    assert "_runtime" not in {f.name for f in dataclasses.fields(scales)}

    views = list(weight_views({"scales": scales}))
    names = {name for name, _, _ in views}
    assert names == {
        "scales.a1_gscale",
        "scales.w1_alphas",
        "scales.a2_gscale",
        "scales.w2_alphas",
    }


def test_tiered_runtime_from_weights_handles_glm_qwen_and_direct_layouts():
    fake_rt = SimpleNamespace(marker="bound")
    bound_scales = _dummy_scales(layer=0)
    bound_scales.bind_runtime(fake_rt)

    @dataclass
    class _GlmLayer:
        mlp: object

    @dataclass
    class _QwenLayer:
        moe: object

    glm_weights = SimpleNamespace(layers=[
        _GlmLayer(mlp=SimpleNamespace(dense=True)),
        _GlmLayer(mlp=SimpleNamespace(experts=bound_scales)),
    ])
    qwen_weights = SimpleNamespace(layers=[
        _QwenLayer(moe=SimpleNamespace(experts=bound_scales)),
    ])
    direct_weights = SimpleNamespace(layers=[bound_scales])
    plain_weights = SimpleNamespace(layers=[
        _QwenLayer(moe=SimpleNamespace(experts=SimpleNamespace(not_offloaded=True))),
    ])

    assert TieredMoeRuntime.from_weights(glm_weights) is fake_rt
    assert TieredMoeRuntime.from_weights(qwen_weights) is fake_rt
    assert TieredMoeRuntime.from_weights(direct_weights) is fake_rt
    assert TieredMoeRuntime.from_weights(plain_weights) is None


def test_prepared_routed_experts_dispatches_offloaded_scales_and_validates(monkeypatch):
    scales = _dummy_scales(layer=2)
    source = torch.zeros((4, 64), dtype=torch.bfloat16)
    ids = torch.zeros((4, 2), dtype=torch.int32)
    weights = torch.full((4, 2), 0.5, dtype=torch.float32)
    output = torch.zeros((4, 64), dtype=torch.bfloat16)

    with pytest.raises(RuntimeError, match="must be bound to a TieredMoeRuntime"):
        PreparedRoutedExperts(source, scales, ids, weights, output, session=None, name="l2.experts")

    fake_rt = SimpleNamespace(name="rt")
    scales.bind_runtime(fake_rt)

    for bad_kw in (
        {"router": object()},
        {"route_output": torch.zeros((4, 2, 64))},
        {"a_scales": torch.ones((4, 4))},
        {"routing": object()},
        {"activation_mode": "custom"},
    ):
        with pytest.raises(ValueError, match="tiered MoE offloading does not support"):
            PreparedRoutedExperts(
                source, scales, ids, weights, output, session=None, name="l2.experts", **bad_kw,
            )

    captured = {}

    def _fake_init(self, src, rt, layer, r_ids, r_weights, out, **kwargs):
        captured.update(src=src, rt=rt, layer=layer, r_ids=r_ids, r_weights=r_weights, out=out, kwargs=kwargs)

    monkeypatch.setattr(PreparedTieredRoutedExperts, "__init__", _fake_init)
    inst = PreparedRoutedExperts(
        source, scales, ids, weights, output, session="sess", name="l2.experts",
        workspace="ws", a4_prefill=True, a4_prefill_terms=2, reserve_sms=2,
    )
    assert isinstance(inst, PreparedTieredRoutedExperts)
    assert captured["rt"] is fake_rt
    assert captured["layer"] == 2
    assert captured["kwargs"]["session"] == "sess"
    assert captured["kwargs"]["name"] == "l2.experts"
    assert captured["kwargs"]["workspace"] == "ws"
    assert captured["kwargs"]["a4_prefill"] is True
    assert captured["kwargs"]["a4_prefill_terms"] == 2
    assert captured["kwargs"]["reserve_sms"] == 2


def test_prepared_tiered_routed_experts_validates_and_forwards_a4_prefill_terms(tmp_path, monkeypatch):
    import hyperflare_recipes.components.tiered_moe.experts as experts_mod

    staged_calls = []
    monkeypatch.setattr(
        experts_mod,
        "PreparedRoutedExperts",
        lambda *a, **kw: staged_calls.append(kw) or SimpleNamespace(plan="stub_plan"),
    )
    cfg = TieredMoeConfig(
        num_layers=2,
        num_experts=64,
        hidden_size=64,
        intermediate_size=32,
        top_k=4,
        extents_dir=tmp_path / "extents",
        predictor_mode="none",
        s_active_decode=16,
        s_active_prefill=32,
    )
    rt = SimpleNamespace(
        stream_handle=0,
        layout=SimpleNamespace(slab_bytes=4096, b_w1=1024, b_w2=1024, b_w1s=512, b_w2s=512),
        config=cfg,
        layer_scales=(_dummy_scales(layer=0), _dummy_scales(layer=1)),
        horizons_for_layer=lambda _layer: (-1, -1),
        router_weights=(),
        router_biases=(),
        staged_experts_weights=object(),
    )
    src = torch.zeros((4, 64), dtype=torch.bfloat16)
    ids = torch.zeros((4, 4), dtype=torch.int32)
    wts = torch.ones((4, 4), dtype=torch.float32)
    out = torch.zeros((4, 64), dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="requires a4_prefill=True"):
        PreparedTieredRoutedExperts(
            src, rt, 0, ids, wts, out,
            session=SimpleNamespace(), name="tiered.bad", a4_prefill=False, a4_prefill_terms=2,
        )
    with pytest.raises(TypeError, match="integer"):
        PreparedTieredRoutedExperts(
            src, rt, 0, ids, wts, out,
            session=SimpleNamespace(), name="tiered.bool", a4_prefill=True, a4_prefill_terms=True,
        )
    with pytest.raises(ValueError, match="1 or 2"):
        PreparedTieredRoutedExperts(
            src, rt, 0, ids, wts, out,
            session=SimpleNamespace(), name="tiered.range", a4_prefill=True, a4_prefill_terms=3,
        )

    PreparedTieredRoutedExperts(
        src, rt, 0, ids, wts, out,
        session=SimpleNamespace(), name="tiered.ok", a4_prefill=True, a4_prefill_terms=2,
    )
    assert staged_calls[-1]["a4_prefill"] is True
    assert staged_calls[-1]["a4_prefill_terms"] == 2


def test_tiered_staging_preserves_a4_prefill_scales_capability(tmp_path, monkeypatch):
    from dataclasses import dataclass

    import hyperflare_recipes.components.tiered_moe.packer as packer_mod
    import hyperflare_recipes.components.tiered_moe.runtime as runtime_mod

    @dataclass(frozen=True)
    class _FakeGeom:
        num_experts: int

    @dataclass(frozen=True)
    class _FakeImplPlan:
        num_experts: int

    @dataclass(frozen=True)
    class _FakeOuterPlan:
        geometry: _FakeGeom
        _impl: _FakeImplPlan

    @dataclass(frozen=True)
    class _FakeImpl:
        plan: _FakeImplPlan
        a1_gscale: torch.Tensor
        w1_fp4: torch.Tensor
        w1_blockscale: torch.Tensor
        w1_alphas: torch.Tensor
        a2_gscale: torch.Tensor
        w2_fp4: torch.Tensor
        w2_blockscale: torch.Tensor
        w2_alphas: torch.Tensor
        representation: object = None
        nvfp4_csf: object = None
        a4_prefill_scales: bool = False

    monkeypatch.setattr(packer_mod, "persistent_copy", lambda t: t.clone())
    monkeypatch.setattr(packer_mod, "record_numeric_tensor", lambda _t: None)
    monkeypatch.setattr(runtime_mod, "persistent_empty", lambda shape, dtype, device: torch.empty(shape, dtype=dtype, device=device))
    monkeypatch.setattr(runtime_mod, "persistent_copy", lambda t: t.clone())
    monkeypatch.setattr(runtime_mod, "record_numeric_tensor", lambda _t: None)
    monkeypatch.setattr(
        runtime_mod.fused_moe,
        "PreparedExperts",
        lambda *, plan, _impl: SimpleNamespace(plan=plan, _impl=_impl),
    )

    cfg = TieredMoeConfig(
        num_layers=1,
        num_experts=2,
        hidden_size=64,
        intermediate_size=32,
        top_k=1,
        extents_dir=tmp_path / "extents",
        predictor_mode="none",
        s_active_decode=2,
        s_active_prefill=2,
    )
    packer = packer_mod.TieredExpertExtentPacker(cfg)
    impl_plan = _FakeImplPlan(num_experts=2)
    outer_plan = _FakeOuterPlan(geometry=_FakeGeom(num_experts=2), _impl=impl_plan)
    # Calibrated b12x A16 experts with a4_prefill_scales=True produce a 1-element shared a1_gscale.
    src_impl = _FakeImpl(
        plan=impl_plan,
        a1_gscale=torch.tensor([2.5]),
        w1_fp4=torch.zeros((2, 64, 32), dtype=torch.uint8),
        w1_blockscale=torch.zeros((2, 64, 4), dtype=torch.uint8),
        w1_alphas=torch.tensor([3.0, 4.0]),
        a2_gscale=torch.tensor([5.0, 6.0]),
        w2_fp4=torch.zeros((2, 64, 16), dtype=torch.uint8),
        w2_blockscale=torch.zeros((2, 64, 2), dtype=torch.uint8),
        w2_alphas=torch.tensor([7.0, 8.0]),
        a4_prefill_scales=True,
    )
    prepared = SimpleNamespace(
        plan=outer_plan,
        _impl=src_impl,
        num_experts=2,
        hidden_size=64,
        intermediate_size=32,
    )
    scales = packer.ingest_layer(0, prepared, device=torch.device("cpu"))
    assert packer.layout is not None
    assert packer.layout.template_a4_prefill_scales is True
    assert scales.a1_gscale.shape == (2,) and scales.a1_gscale.is_contiguous()
    assert torch.equal(scales.a1_gscale, torch.tensor([2.5, 2.5]))

    rt = runtime_mod.TieredMoeRuntime.__new__(runtime_mod.TieredMoeRuntime)
    rt.config = cfg
    rt.layout = packer.layout
    rt.device = torch.device("cpu")
    rt.staged_experts_weights = None
    staged = rt.ensure_staging()
    assert staged._impl.a4_prefill_scales is True
    # Mirror demand_and_wait.cu staged scale gather (stg_a1g[u] = layer_a1g[e]) for nonzero expert e=1.
    active_expert_ids = torch.tensor([1], dtype=torch.int64)
    rt.stg_a1g[0] = scales.a1_gscale[active_expert_ids[0]]
    rt.stg_w1a[0] = scales.w1_alphas[active_expert_ids[0]]
    rt.stg_a2g[0] = scales.a2_gscale[active_expert_ids[0]]
    rt.stg_w2a[0] = scales.w2_alphas[active_expert_ids[0]]
    assert float(staged._impl.a1_gscale[0]) == 2.5
    assert float(staged._impl.w1_alphas[0]) == 4.0
    assert float(staged._impl.a2_gscale[0]) == 6.0
    assert float(staged._impl.w2_alphas[0]) == 8.0


def test_tiered_packer_scale_cache_transition_and_mixed_capability_rejection(tmp_path, monkeypatch):
    from dataclasses import dataclass
    import json

    import hyperflare_recipes.components.tiered_moe.packer as packer_mod

    @dataclass(frozen=True)
    class _FakeGeom:
        num_experts: int

    @dataclass(frozen=True)
    class _FakeImplPlan:
        num_experts: int

    @dataclass(frozen=True)
    class _FakeOuterPlan:
        geometry: _FakeGeom
        _impl: _FakeImplPlan

    @dataclass(frozen=True)
    class _FakeImpl:
        plan: _FakeImplPlan
        a1_gscale: torch.Tensor
        w1_fp4: torch.Tensor
        w1_blockscale: torch.Tensor
        w1_alphas: torch.Tensor
        a2_gscale: torch.Tensor
        w2_fp4: torch.Tensor
        w2_blockscale: torch.Tensor
        w2_alphas: torch.Tensor
        representation: object = None
        nvfp4_csf: object = None
        a4_prefill_scales: bool = False

    monkeypatch.setattr(packer_mod, "persistent_copy", lambda t: t.clone())
    monkeypatch.setattr(packer_mod, "record_numeric_tensor", lambda _t: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    impl_plan = _FakeImplPlan(num_experts=2)
    outer_plan = _FakeOuterPlan(geometry=_FakeGeom(num_experts=2), _impl=impl_plan)

    def _make_prepared(*, a4: bool, a1g: torch.Tensor, a2g: torch.Tensor):
        impl = _FakeImpl(
            plan=impl_plan,
            a1_gscale=a1g,
            w1_fp4=torch.zeros((2, 64, 32), dtype=torch.uint8),
            w1_blockscale=torch.zeros((2, 64, 4), dtype=torch.uint8),
            w1_alphas=torch.ones(2),
            a2_gscale=a2g,
            w2_fp4=torch.zeros((2, 64, 16), dtype=torch.uint8),
            w2_blockscale=torch.zeros((2, 64, 2), dtype=torch.uint8),
            w2_alphas=torch.ones(2),
            a4_prefill_scales=a4,
        )
        return SimpleNamespace(
            plan=outer_plan,
            _impl=impl,
            num_experts=2,
            hidden_size=64,
            intermediate_size=32,
        )

    extents_dir = tmp_path / "extents"
    cfg = TieredMoeConfig(
        num_layers=2,
        num_experts=2,
        hidden_size=64,
        intermediate_size=32,
        top_k=1,
        extents_dir=extents_dir,
        predictor_mode="none",
        s_active_decode=2,
        s_active_prefill=2,
    )

    # 1. Mixed-capability layers must be rejected with the offending layer index.
    mixed = packer_mod.TieredExpertExtentPacker(
        TieredMoeConfig(
            num_layers=2,
            num_experts=2,
            hidden_size=64,
            intermediate_size=32,
            top_k=1,
            extents_dir=tmp_path / "mixed",
            predictor_mode="none",
            s_active_decode=2,
            s_active_prefill=2,
        )
    )
    mixed.ingest_layer(0, _make_prepared(a4=False, a1g=torch.ones(2), a2g=torch.ones(2)), device=torch.device("cpu"))
    with pytest.raises(ValueError, match="layer 1.*a4_prefill_scales"):
        mixed.ingest_layer(1, _make_prepared(a4=True, a1g=torch.tensor([2.0]), a2g=torch.tensor([7.0, 8.0])), device=torch.device("cpu"))

    # 2. Pack two uncalibrated layers ([1, 1]) to disk.
    uncal = packer_mod.TieredExpertExtentPacker(cfg)
    for layer in range(2):
        uncal.load_or_ingest(
            layer,
            lambda: _make_prepared(a4=False, a1g=torch.ones(2), a2g=torch.ones(2)),
            device=torch.device("cpu"),
        )
    uncal.finalize()

    # 3. Re-export into the same offload directory with calibrated A4 prefill ([2] scalar a1_gscale, [7, 8] a2_gscale).
    cal_loads: list[int] = []
    cal = packer_mod.TieredExpertExtentPacker(cfg)
    cal_l0 = cal.load_or_ingest(
        0,
        lambda: cal_loads.append(0) or _make_prepared(a4=True, a1g=torch.tensor([2.0]), a2g=torch.tensor([7.0, 8.0])),
        device=torch.device("cpu"),
    )
    assert cal.can_reuse_cached_scales(1) is False
    cal_l1 = cal.load_or_ingest(
        1,
        lambda: cal_loads.append(1) or _make_prepared(a4=True, a1g=torch.tensor([3.0]), a2g=torch.tensor([9.0, 10.0])),
        device=torch.device("cpu"),
    )
    cal.finalize()
    assert cal_loads == [0, 1]
    assert torch.equal(cal_l0.a1_gscale, torch.tensor([2.0, 2.0]))
    assert torch.equal(cal_l1.a1_gscale, torch.tensor([3.0, 3.0]))
    assert torch.equal(cal_l1.a2_gscale, torch.tensor([9.0, 10.0]))

    # 4. Subsequent calibrated run reuses the freshly replaced layer_scales.pt and matches fresh prep exactly.
    reuse_loads: list[int] = []
    cal_reuse = packer_mod.TieredExpertExtentPacker(cfg)
    cal_reuse.load_or_ingest(
        0,
        lambda: reuse_loads.append(0) or _make_prepared(a4=True, a1g=torch.tensor([2.0]), a2g=torch.tensor([7.0, 8.0])),
        device=torch.device("cpu"),
    )
    assert cal_reuse.can_reuse_cached_scales(1) is True
    reuse_l1 = cal_reuse.load_or_ingest(
        1,
        lambda: reuse_loads.append(1) or _make_prepared(a4=True, a1g=torch.tensor([3.0]), a2g=torch.tensor([9.0, 10.0])),
        device=torch.device("cpu"),
    )
    assert reuse_loads == [0]
    assert torch.equal(reuse_l1.a1_gscale, cal_l1.a1_gscale)
    assert torch.equal(reuse_l1.a2_gscale, cal_l1.a2_gscale)

    # 5. Legacy geometry-only manifest + bare-list layer_scales.pt is rejected and replaced on calibrated export.
    manifest_path = extents_dir / "extents_manifest.json"
    legacy_meta = json.loads(manifest_path.read_text())
    legacy_meta.pop("scales_version", None)
    legacy_meta.pop("a4_prefill_scales", None)
    manifest_path.write_text(json.dumps(legacy_meta))
    torch.save(
        [{"a1_gscale": torch.ones(2), "w1_alphas": torch.ones(2), "a2_gscale": torch.ones(2), "w2_alphas": torch.ones(2)}] * 2,
        extents_dir / "layer_scales.pt",
    )
    legacy_cal = packer_mod.TieredExpertExtentPacker(cfg)
    legacy_cal.load_or_ingest(
        0,
        lambda: _make_prepared(a4=True, a1g=torch.tensor([2.0]), a2g=torch.tensor([7.0, 8.0])),
        device=torch.device("cpu"),
    )
    assert legacy_cal.can_reuse_cached_scales(1) is False
    legacy_l1 = legacy_cal.load_or_ingest(
        1,
        lambda: _make_prepared(a4=True, a1g=torch.tensor([3.0]), a2g=torch.tensor([9.0, 10.0])),
        device=torch.device("cpu"),
    )
    legacy_cal.finalize()
    assert torch.equal(legacy_l1.a2_gscale, torch.tensor([9.0, 10.0]))
    saved_blob = torch.load(extents_dir / "layer_scales.pt", map_location="cpu", weights_only=True)
    assert isinstance(saved_blob, dict) and saved_blob["version"] == packer_mod.SCALES_CACHE_VERSION
    assert saved_blob["a4_prefill_scales"] is True

    # 6. Cached 1-element a1_gscale entries are also normalized on load_cached_layer.
    saved_blob["layers"][1]["a1_gscale"] = torch.tensor([4.5])
    torch.save(saved_blob, extents_dir / "layer_scales.pt")
    norm_cached = packer_mod.TieredExpertExtentPacker(cfg)
    norm_cached.load_or_ingest(
        0,
        lambda: _make_prepared(a4=True, a1g=torch.tensor([2.0]), a2g=torch.tensor([7.0, 8.0])),
        device=torch.device("cpu"),
    )
    cached_l1 = norm_cached.load_cached_layer(1, device=torch.device("cpu"))
    assert cached_l1.a1_gscale.shape == (2,) and cached_l1.a1_gscale.is_contiguous()
    assert torch.equal(cached_l1.a1_gscale, torch.tensor([4.5, 4.5]))


def test_prepared_tiered_routed_experts_selects_tiled_prefill_against_s_active_decode(tmp_path, monkeypatch):
    import hyperflare_recipes.components.tiered_moe.experts as experts_mod

    monkeypatch.setattr(experts_mod, "PreparedRoutedExperts", lambda *a, **kw: SimpleNamespace(plan="stub_plan"))

    def _make_runtime(s_active_decode: int, s_active_prefill: int, top_k: int) -> SimpleNamespace:
        cfg = TieredMoeConfig(
            num_layers=2,
            num_experts=64,
            hidden_size=64,
            intermediate_size=32,
            top_k=top_k,
            extents_dir=tmp_path / "extents",
            predictor_mode="none",
            s_active_decode=s_active_decode,
            s_active_prefill=s_active_prefill,
        )
        return SimpleNamespace(
            stream_handle=0,
            layout=SimpleNamespace(slab_bytes=4096, b_w1=1024, b_w2=1024, b_w1s=512, b_w2s=512),
            config=cfg,
            layer_scales=(_dummy_scales(layer=0), _dummy_scales(layer=1)),
            horizons_for_layer=lambda _layer: (-1, -1),
            router_weights=(),
            router_biases=(),
            staged_experts_weights=object(),
        )

    def _build(rt: SimpleNamespace, tokens: int, top_k: int) -> PreparedTieredRoutedExperts:
        src = torch.zeros((tokens, 64), dtype=torch.bfloat16)
        ids = torch.zeros((tokens, top_k), dtype=torch.int32)
        wts = torch.full((tokens, top_k), 1.0 / top_k, dtype=torch.float32)
        out = torch.zeros((tokens, 64), dtype=torch.bfloat16)
        return PreparedTieredRoutedExperts(src, rt, 0, ids, wts, out, session=None, name="l0.experts")

    # Preset where s_active_decode < tokens * top_k <= s_active_max at tokens <= 8 must select tiled prefill.
    rt_asym = _make_runtime(s_active_decode=32, s_active_prefill=64, top_k=8)
    fit_decode = _build(rt_asym, tokens=4, top_k=8)
    assert fit_decode.is_tiled_prefill is False
    assert fit_decode.s_active == 32

    exceed_decode = _build(rt_asym, tokens=6, top_k=8)  # 48 > 32, even though 48 <= 64 and 6 <= 8.
    assert exceed_decode.is_tiled_prefill is True
    assert exceed_decode.s_active == 64

    exceed_tokens = _build(_make_runtime(s_active_decode=32, s_active_prefill=64, top_k=2), tokens=9, top_k=2)
    assert exceed_tokens.is_tiled_prefill is True
    assert exceed_tokens.s_active == 64

    # Shipped qwen38 (96/128, top_k=10) and glm53 (64/64, top_k=8) presets stay on the decode path up to 8 tokens.
    qwen_decode = _build(_make_runtime(s_active_decode=96, s_active_prefill=128, top_k=10), tokens=8, top_k=10)
    assert qwen_decode.is_tiled_prefill is False
    assert qwen_decode.s_active == 96

    glm_decode = _build(_make_runtime(s_active_decode=64, s_active_prefill=64, top_k=8), tokens=8, top_k=8)
    assert glm_decode.is_tiled_prefill is False
    assert glm_decode.s_active == 64


def test_tiered_moe_attachment_disabled_is_a_clean_noop(tmp_path):
    params = TieredMoeOffloadParameters(offloaded_expert_bytes=1234)
    att = TieredMoeAttachment.configure(
        params,
        model_tag="glm53",
        num_layers=42, num_experts=288, hidden_size=4096, intermediate_size=2048, top_k=8,
        kernel_cache=tmp_path,
    )
    assert not att.enabled
    assert att.packer is None
    assert att.runtime is None
    assert att.identity_fields() == {}
    assert TieredMoeAttachment.identity_fields_for(params) == {}
    assert att.bind_weights(object(), device=torch.device("cpu"), core_storage=None) is None
    buffers = {"a": torch.zeros(1)}
    att.register_buffers(buffers)
    assert list(buffers) == ["a"]

    existing_graph = TuningGraph(graph="g", outputs=("out",), status_buffer="st")
    existing_binding = TunedBinding(buffer="out", tuning_graph="g")
    extras = att.export_kwargs(
        stream=None, graph_pool=None, core_storage=None, serving_graph_names=("decode1",),
        tuning_graphs={"existing": existing_graph},
        tuned_bindings={"decode1": (existing_binding,)},
    )
    assert extras["tuning_graphs"] == {"existing": existing_graph}
    assert extras["tuned_bindings"] == {"decode1": (existing_binding,)}
    assert extras["async_transfers"] == ()
    assert att.zero_ranges() == ()
    assert att.resources() == ()
    assert att.close_resources() == ()
    att.close()


def test_tiered_moe_attachment_enabled_configures_and_merges_export_kwargs(tmp_path):
    params = TieredMoeOffloadParameters(
        enabled=True,
        predictor_mode="none",
        offloaded_expert_bytes=10 << 30,
    )
    att = TieredMoeAttachment.configure(
        params,
        model_tag="qwen38",
        num_layers=4, num_experts=8, hidden_size=64, intermediate_size=32, top_k=2,
        kernel_cache=tmp_path, s_active_decode=16, s_active_prefill=32,
    )
    assert att.enabled
    assert att.packer is not None
    assert att.config is not None
    assert att.config.extents_dir == tmp_path / "tiered-moe-extents" / "qwen38"
    assert att.identity_fields() == {"tiered_moe_offload": "none", "tiered_moe_weights": ""}

    existing_tuner = TuningGraph(graph="g0", outputs=("o0",), status_buffer="s0")
    existing_bind = TunedBinding(buffer="o0", tuning_graph="g0")
    new_tuner = TuningGraph(graph="g1", outputs=("tiered_moe_dir_meta",), status_buffer="tiered_moe_init_status")
    new_bind = TunedBinding(buffer="tiered_moe_dir_meta", tuning_graph="tiered_moe_init")
    new_channel = AsyncTransferChannel(
        name="tiered_moe", device_pool="tiered_moe_device_pool",
        control_buffer="tiered_moe_control", completion_slots=64, ring_capacity=64,
    )
    closed = []
    att.runtime = SimpleNamespace(
        build_startup_tuning_graph=lambda **kw: ({"tiered_moe_init": new_tuner}, {"decode1": (new_bind,)}),
        async_transfer_channel=lambda: new_channel,
        zero_ranges=lambda: ((0x1000, 4096),),
        close=lambda: closed.append(True),
    )

    extras = att.export_kwargs(
        stream=None, graph_pool=None, core_storage=None, serving_graph_names=("decode1",),
        tuning_graphs={"existing": existing_tuner},
        tuned_bindings={"decode1": (existing_bind,)},
    )
    assert set(extras["tuning_graphs"]) == {"existing", "tiered_moe_init"}
    assert extras["tuned_bindings"]["decode1"] == (existing_bind, new_bind)
    assert extras["async_transfers"] == (new_channel,)
    assert att.zero_ranges() == ((0x1000, 4096),)
    assert att.resources() == (att.runtime,)
    assert att.close_resources() == (att.runtime,)
    att.close()
    assert closed == [True]


def test_packer_load_or_ingest_uses_cache_fast_path_or_streams_and_cleans_up(tmp_path, monkeypatch):
    cfg = TieredMoeConfig(
        num_layers=2, num_experts=4, hidden_size=64, intermediate_size=32, top_k=2,
        extents_dir=tmp_path / "extents",
    )
    packer = TieredExpertExtentPacker(cfg)
    cached_scales = _dummy_scales(layer=1)
    ingested_scales = _dummy_scales(layer=0)
    calls = []

    monkeypatch.setattr(packer, "can_reuse_cached_scales", lambda idx: idx == 1)
    monkeypatch.setattr(packer, "load_cached_layer", lambda idx, device: calls.append(("cached", idx)) or cached_scales)
    monkeypatch.setattr(packer, "ingest_layer", lambda idx, full, device: calls.append(("ingest", idx, full)) or ingested_scales)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append(("empty_cache",)))

    out0 = packer.load_or_ingest(0, lambda: calls.append(("load_fn", 0)) or "full_l0", device=torch.device("cpu"))
    assert out0 is ingested_scales
    assert calls == [("load_fn", 0), ("ingest", 0, "full_l0"), ("empty_cache",)]

    calls.clear()
    out1 = packer.load_or_ingest(
        1, lambda: pytest.fail("load_fn must not run when cached scales exist"), device=torch.device("cpu"),
    )
    assert out1 is cached_scales
    assert calls == [("cached", 1)]


def test_packer_ingest_finalize_and_reuse_existing_roundtrip(tmp_path):
    extents_dir = tmp_path / "extents"
    cfg = TieredMoeConfig(
        num_layers=2, num_experts=4, hidden_size=64, intermediate_size=32, top_k=2,
        extents_dir=extents_dir, s_active_decode=4, s_active_prefill=4,
    )
    l0 = _fake_prepared_experts(num_experts=4, seed=11)
    l1 = _fake_prepared_experts(num_experts=4, seed=29)

    packer = TieredExpertExtentPacker(cfg)
    s0 = packer.ingest_layer(0, l0, device=torch.device("cpu"))
    s1 = packer.ingest_layer(1, l1, device=torch.device("cpu"))
    dir_path, seg_paths, layout = packer.finalize()

    assert layout.slab_bytes == ALIGN_4K
    assert len(seg_paths) == 1
    assert dir_path.stat().st_size == 2 * 4 * 24

    seg_bytes = seg_paths[0].read_bytes()
    assert len(seg_bytes) == 2 * 4 * layout.slab_bytes
    for idx in range(8):
        seg_idx, pad, rel_off, nbytes = struct.unpack("<IIQQ", dir_path.read_bytes()[idx * 24 : (idx + 1) * 24])
        assert (seg_idx, pad, rel_off, nbytes) == (0, 0, idx * layout.slab_bytes, layout.slab_bytes)

    # Verify packed byte layout for layer 1, expert 2.
    off = (4 + 2) * layout.slab_bytes
    raw = seg_bytes[off : off + layout.b_w1 + layout.b_w2 + layout.b_w1s + layout.b_w2s]
    expected = torch.cat([
        l1._impl.w1_fp4[2].reshape(-1),
        l1._impl.w2_fp4[2].reshape(-1),
        l1._impl.w1_blockscale[2].reshape(-1),
        l1._impl.w2_blockscale[2].reshape(-1),
    ]).numpy().tobytes()
    assert raw == expected

    # Second packer over the same directory reuses segments and cached scales for layer >= 1.
    packer2 = TieredExpertExtentPacker(cfg)
    s0_reuse = packer2.ingest_layer(0, l0, device=torch.device("cpu"))
    assert packer2._reuse_existing is True
    assert packer2.can_reuse_cached_scales(1) is True
    s1_reuse = packer2.load_cached_layer(1, device=torch.device("cpu"))
    assert torch.equal(s0_reuse.a1_gscale, s0.a1_gscale)
    assert torch.equal(s1_reuse.w2_alphas, s1.w2_alphas)
    dir_path2, seg_paths2, layout2 = packer2.finalize()
    assert dir_path2 == dir_path
    assert seg_paths2 == seg_paths
    assert layout2.slab_bytes == layout.slab_bytes


def test_tiered_moe_offload_parameters_validation_and_reproduction_args(tmp_path):
    off = TieredMoeOffloadParameters(offloaded_expert_bytes=50 << 30)
    assert off.predictor_mode == "auto"
    assert off.adjust_weights_bytes(100 << 30, SimpleNamespace()) == (100 << 30)
    assert off.reproduction_args(SimpleNamespace()) == []
    assert off.status_parts(SimpleNamespace()) == []

    sm120 = (SimpleNamespace(capability=(12, 0)),)
    sm103 = (SimpleNamespace(capability=(10, 3)),)

    shared_ext = TieredMoeOffloadParameters(enabled=False, extents_dir=str(tmp_path))
    shared_ext.validate(ParameterContext(world_size=1, gpus=sm120))
    assert shared_ext.reproduction_args(SimpleNamespace()) == ["--offload-extents-dir", str(tmp_path)]
    assert shared_ext.status_parts(SimpleNamespace()) == ["shared slab extents"]
    with pytest.raises(UsageError, match="SM120/SM121"):
        shared_ext.validate(ParameterContext(world_size=1, gpus=sm103))
    bad_mode = TieredMoeOffloadParameters(enabled=False, predictor_mode="direct")
    with pytest.raises(UsageError, match="require --enable-offload"):
        bad_mode.validate(ParameterContext(world_size=1, gpus=()))
    bad_only = TieredMoeOffloadParameters(enabled=False, offload_only=True)
    with pytest.raises(UsageError, match="--offload-only requires --enable-offload"):
        bad_only.validate(ParameterContext(world_size=1, gpus=()))

    on = TieredMoeOffloadParameters(
        enabled=True, extents_dir=str(tmp_path), offloaded_expert_bytes=50 << 30,
    )
    assert on.resolved_predictor_mode() == "none"
    assert on.adjust_weights_bytes(100 << 30, SimpleNamespace()) == (50 << 30)
    assert on.adjust_weights_bytes(100 << 30, ParameterContext(world_size=2, gpus=())) == (75 << 30)
    assert on.reproduction_args(SimpleNamespace()) == ["--enable-offload", "--offload-extents-dir", str(tmp_path)]
    assert on.status_parts(SimpleNamespace()) == ["tiered MoE offload (none)"]

    on_glm = TieredMoeOffloadParameters(
        enabled=True, offloaded_expert_bytes=50 << 30, default_predictor_model="glm53",
    )
    assert on_glm.resolved_predictor_mode() == "learned"
    assert on_glm.reproduction_args(SimpleNamespace()) == ["--enable-offload"]
    assert on_glm.status_parts(SimpleNamespace()) == ["tiered MoE offload (learned)"]

    no_mixed = SimpleNamespace(mixed_prefill=SimpleNamespace(enabled=False))
    with_mixed = SimpleNamespace(mixed_prefill=SimpleNamespace(enabled=True))

    on.validate(ParameterContext(world_size=1, gpus=sm120, root=no_mixed))
    on.validate(ParameterContext(world_size=2, gpus=sm120 * 2, root=no_mixed))
    on_glm.validate(ParameterContext(world_size=1, gpus=sm120, root=no_mixed))
    with pytest.raises(UsageError, match="--offload-predictor learned requires --offload-predictor-weights"):
        TieredMoeOffloadParameters(enabled=True, predictor_mode="learned").validate(
            ParameterContext(world_size=1, gpus=sm120, root=no_mixed),
        )
    with pytest.raises(UsageError, match="SM120/SM121"):
        on.validate(ParameterContext(world_size=1, gpus=sm103, root=no_mixed))
    with pytest.raises(UsageError, match=r"^--enable-offload cannot accompany --mixed-prefill$"):
        on.validate(ParameterContext(world_size=1, gpus=sm120, root=with_mixed))


def test_tiered_moe_config_bounds(tmp_path):
    with pytest.raises(ValueError, match="num_layers"):
        TieredMoeConfig(0, 8, 64, 32, 2, tmp_path)
    with pytest.raises(ValueError, match="num_experts"):
        TieredMoeConfig(2, 1025, 64, 32, 2, tmp_path)
    with pytest.raises(ValueError, match="staging capacity"):
        TieredMoeConfig(2, 8, 64, 32, 2, tmp_path, s_active_prefill=257)
    with pytest.raises(ValueError, match="unsupported predictor_mode"):
        TieredMoeConfig(2, 8, 64, 32, 2, tmp_path, predictor_mode="invalid")
    with pytest.raises(ValueError, match="predictor_mode='learned' requires predictor_weights_path"):
        TieredMoeConfig(2, 8, 64, 32, 2, tmp_path, predictor_mode="learned")
    with pytest.raises(ValueError, match="unsupported router_score_mode"):
        TieredMoeConfig(2, 8, 64, 32, 2, tmp_path, router_score_mode="bogus")
    with pytest.raises(ValueError, match="invalid tensor-parallel rank/world_size"):
        TieredMoeConfig(2, 8, 64, 32, 2, tmp_path, rank=2, world_size=2)
    cfg_sqrt = TieredMoeConfig(2, 8, 64, 32, 2, tmp_path, router_score_mode="sqrtsoftplus", rank=1, world_size=2)
    assert cfg_sqrt.router_score_code == 2


def test_deepseek41_tp2_offload_planning_and_rank_extent_namespacing(tmp_path: Path):
    from dataclasses import replace
    from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment
    import hyperflare_recipes.recipes.deepseek41.recipe as ds41_recipe

    # Without --tiered-moe-offload, TP2 is excluded from candidate world sizes.
    default_params = ds41_recipe.RECIPE.parameters
    ctx = ParameterContext(
        recipe=ds41_recipe.RECIPE,
        checkpoint=ds41_recipe.RECIPE.checkpoints[0],
        root=default_params,
        defaults=default_params,
        gpus=(SimpleNamespace(capability=(12, 0)),) * 2,
    )
    assert 2 not in default_params.filter_world_sizes((2, 3, 4, 6), ctx)

    # With --tiered-moe-offload, TP2 is allowed and per-rank resident weight estimate fits on 96 GiB.
    off_params = replace(
        default_params,
        tiered_moe_offload=replace(default_params.tiered_moe_offload, enabled=True),
    )
    ctx_off = replace(ctx, root=off_params, world_size=2)
    assert 2 in off_params.filter_world_sizes((2, 3, 4, 6), ctx_off)
    off_params.validate(ctx_off)
    est_tp2 = ds41_recipe.RECIPE.weights_bytes(ds41_recipe.RECIPE.checkpoints[0], 2, off_params)
    assert 5 << 30 < est_tp2 < 20 << 30

    # TP2 ranks get distinct per-rank extent directories even when sharing --offload-extents-dir.
    pred_path = tmp_path / "predictor.safetensors"
    pred_path.write_bytes(b"")
    params_dir = replace(
        off_params.tiered_moe_offload,
        extents_dir=str(tmp_path / "ext"),
        predictor_weights=str(pred_path),
    )
    att0 = TieredMoeAttachment.configure(
        params_dir, model_tag="deepseek41", num_layers=40, num_experts=384, hidden_size=5120,
        intermediate_size=1152, top_k=6, kernel_cache=tmp_path, router_score_mode="sqrtsoftplus",
        rank=0, world_size=2,
    )
    att1 = TieredMoeAttachment.configure(
        params_dir, model_tag="deepseek41", num_layers=40, num_experts=384, hidden_size=5120,
        intermediate_size=1152, top_k=6, kernel_cache=tmp_path, router_score_mode="sqrtsoftplus",
        rank=1, world_size=2,
    )
    assert att0.config is not None and att1.config is not None
    assert att0.config.extents_dir == tmp_path / "ext" / "tp2_rank0"
    assert att1.config.extents_dir == tmp_path / "ext" / "tp2_rank1"
    assert att0.config.router_score_code == 2


def _build_synthetic_shadow_recur_ckpt(
    *,
    num_layers: int = 5,
    num_experts: int = 8,
    hidden_size: int = 32,
    d_model: int = 16,
    r_in: int = 8,
    e_dim: int = 8,
    embed_r: int = 16,
) -> dict[str, torch.Tensor]:
    raw: dict[str, torch.Tensor] = {
        "knapsack.layer_weights": torch.full((num_layers,), 1.0 / num_layers, dtype=torch.float32),
        "knapsack.priority_order": torch.arange(num_experts, dtype=torch.int32).unsqueeze(0).expand(num_layers, num_experts).clone(),
        "predictor.k_dma": torch.tensor([2], dtype=torch.int32),
        "predictor.k_nvme": torch.tensor([4], dtype=torch.int32),
        "shared.p_in": torch.zeros((d_model, hidden_size), dtype=torch.bfloat16),
        "shared.e_up": torch.zeros((d_model, e_dim), dtype=torch.bfloat16),
        "shared.gru_ns": torch.ones((d_model,), dtype=torch.bfloat16),
        "shared.gru_nu": torch.ones((d_model,), dtype=torch.bfloat16),
        "shared.gru_gz_w": torch.zeros((d_model, 2 * d_model), dtype=torch.bfloat16),
        "shared.gru_gz_b": torch.zeros((d_model,), dtype=torch.bfloat16),
        "shared.gru_gr_w": torch.zeros((d_model, 2 * d_model), dtype=torch.bfloat16),
        "shared.gru_gr_b": torch.zeros((d_model,), dtype=torch.bfloat16),
        "shared.gru_gc_w": torch.zeros((d_model, 2 * d_model), dtype=torch.bfloat16),
        "shared.gru_gc_b": torch.zeros((d_model,), dtype=torch.bfloat16),
        "shared.da_nw": torch.ones((d_model,), dtype=torch.bfloat16),
        "shared.da_qw": torch.zeros((SHADOW_ATTN_DIM, d_model), dtype=torch.bfloat16),
        "shared.da_kvw": torch.zeros((2 * SHADOW_ATTN_DIM, d_model), dtype=torch.bfloat16),
        "shared.da_ow": torch.zeros((d_model, SHADOW_ATTN_DIM), dtype=torch.bfloat16),
    }
    for prefix in ("shared.b0", "shared.b1", "shared.b2", "shared.b3", "shared.nv"):
        raw[f"{prefix}.nw"] = torch.ones((d_model,), dtype=torch.bfloat16)
        raw[f"{prefix}.gw"] = torch.zeros((d_model, d_model), dtype=torch.bfloat16)
        raw[f"{prefix}.gb"] = torch.zeros((d_model,), dtype=torch.bfloat16)
        raw[f"{prefix}.uw"] = torch.zeros((d_model, d_model), dtype=torch.bfloat16)
        raw[f"{prefix}.ub"] = torch.zeros((d_model,), dtype=torch.bfloat16)
        raw[f"{prefix}.dw"] = torch.zeros((d_model, d_model), dtype=torch.bfloat16)
    for l in range(num_layers - 1):
        raw[f"L{l}.lora_a"] = torch.zeros((r_in, hidden_size), dtype=torch.bfloat16)
        raw[f"L{l}.lora_b"] = torch.zeros((d_model, r_in), dtype=torch.bfloat16)
        raw[f"L{l}.p_in_b"] = torch.zeros((d_model,), dtype=torch.bfloat16)
        raw[f"L{l}.e_emb"] = torch.zeros((num_experts, e_dim), dtype=torch.bfloat16)
        raw[f"L{l}.film_g"] = torch.zeros((4, d_model), dtype=torch.bfloat16)
        raw[f"L{l}.film_b"] = torch.zeros((4, d_model), dtype=torch.bfloat16)
        raw[f"L{l}.q_dma_w"] = torch.zeros((num_experts, d_model), dtype=torch.bfloat16)
        raw[f"L{l}.q_dma_b"] = torch.zeros((num_experts,), dtype=torch.bfloat16)
        raw[f"L{l}.meta"] = torch.tensor([1.0, 1.0, 2.0, 0.0, 2.0, 0.0, 1.0], dtype=torch.float32)
        if l + 4 < num_layers:
            raw[f"L{l}.nv_film_g"] = torch.zeros((d_model,), dtype=torch.bfloat16)
            raw[f"L{l}.nv_film_b"] = torch.zeros((d_model,), dtype=torch.bfloat16)
            raw[f"L{l}.q_nvme_w"] = torch.zeros((num_experts, d_model), dtype=torch.bfloat16)
            raw[f"L{l}.q_nvme_b"] = torch.zeros((num_experts,), dtype=torch.bfloat16)
    for el in range(min(4, num_layers)):
        raw[f"embed_L{el}.fc1_w"] = torch.zeros((embed_r, hidden_size), dtype=torch.bfloat16)
        raw[f"embed_L{el}.fc1_b"] = torch.zeros((embed_r,), dtype=torch.bfloat16)
        raw[f"embed_L{el}.fc2_w"] = torch.zeros((num_experts, embed_r), dtype=torch.bfloat16)
        raw[f"embed_L{el}.fc2_b"] = torch.zeros((num_experts,), dtype=torch.bfloat16)
        raw[f"embed_L{el}.meta"] = torch.tensor([1.0, 2.0, 0.0, 2.0], dtype=torch.float32)
    return raw


def test_validate_offload_checkpoint_accepts_shadow_recur_and_rejects_malformed():
    valid = _build_synthetic_shadow_recur_ckpt()
    assert len(SHADOW_SHARED_KEYS) == 44
    assert len(SHADOW_LAYER_REQUIRED_KEYS) == 8
    assert len(SHADOW_LAYER_NVME_KEYS) == 4
    assert len(EMBED_RESHAPER_KEYS) == 4

    info = validate_offload_checkpoint(
        valid, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
    )
    assert info == {"d_model": 16, "e_dim": 8, "d_attn": 256, "max_embed_r": 16}

    knapsack_only = {
        "knapsack.layer_weights": valid["knapsack.layer_weights"],
        "knapsack.priority_order": valid["knapsack.priority_order"],
    }
    assert validate_offload_checkpoint(
        knapsack_only, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=False,
    ) == {"d_model": 0, "e_dim": 0, "d_attn": 0, "max_embed_r": 0}
    with pytest.raises(ValueError, match="not a valid ShadowRecurDepthAttn file"):
        validate_offload_checkpoint(
            knapsack_only, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
        )
    with pytest.raises(ValueError, match="knapsack.priority_order"):
        validate_offload_checkpoint(
            knapsack_only, num_layers=5, num_experts=16, hidden_size=32, require_shadow_recur=False,
        )

    missing_layer = {k: v for k, v in valid.items() if not k.startswith("L2.")}
    with pytest.raises(ValueError, match="missing required ShadowRecurDepthAttn layer tensors for L2"):
        validate_offload_checkpoint(
            missing_layer, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
        )

    partial_nvme = dict(valid)
    del partial_nvme["L0.q_nvme_b"]
    with pytest.raises(ValueError, match="partial NVMe horizon tensors for L0"):
        validate_offload_checkpoint(
            partial_nvme, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
        )

    bad_attn = dict(valid)
    bad_attn["shared.da_qw"] = torch.zeros((128, 16), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="shared.da_qw"):
        validate_offload_checkpoint(
            bad_attn, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
        )

    stray_key = dict(valid)
    stray_key["L0.unexpected_tensor"] = torch.zeros((8,), dtype=torch.int32)
    with pytest.raises(ValueError, match="unsupported tensors: L0.unexpected_tensor"):
        validate_offload_checkpoint(
            stray_key, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
        )


def test_predictor_weights_hf_uri_and_pinned_auto_download(tmp_path, monkeypatch):
    assert parse_hf_weights_uri("/tmp/local.safetensors") is None
    assert parse_hf_weights_uri("hf://org/repo/glm53/model.safetensors") == (
        "org/repo", "glm53/model.safetensors", None,
    )
    assert parse_hf_weights_uri("hf://org/repo/glm53/knapsack.safetensors@abc123") == (
        "org/repo", "glm53/knapsack.safetensors", "abc123",
    )
    with pytest.raises(ValueError, match="must have the form"):
        parse_hf_weights_uri("hf://org/repo")
    with pytest.raises(ValueError, match="empty revision"):
        parse_hf_weights_uri("hf://org/repo/file.safetensors@")

    downloads: list[dict[str, object]] = []

    def _fake_download(**kwargs):
        downloads.append(kwargs)
        out = tmp_path / Path(kwargs["filename"]).name
        out.write_bytes(b"ok")
        return str(out)

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_download)

    # Local path and demand/direct modes never touch the network.
    assert resolve_predictor_weights("none", None, model_tag="glm53", hub_cache=tmp_path) is None
    assert resolve_predictor_weights("direct", None, model_tag="glm53", hub_cache=tmp_path) is None
    assert resolve_predictor_weights("learned", "/tmp/x.safetensors", model_tag="glm53") == Path("/tmp/x.safetensors")
    assert downloads == []

    # Auto-resolved learned mode pulls the pinned checkpoint from local-inference-lab/hyperflare-offload-predictors.
    params = TieredMoeOffloadParameters(enabled=True, default_predictor_model="glm53")
    assert TieredMoeAttachment.identity_fields_for(params) == {
        "tiered_moe_offload": "learned",
        "tiered_moe_weights": f"{DEFAULT_PREDICTOR_REPOSITORY}@{DEFAULT_PREDICTOR_REVISION}:glm53/model.safetensors",
    }
    resolved = TieredMoeAttachment.resolve_parameters(params, model_tag="glm53", hub_cache=tmp_path)
    assert resolved.predictor_mode == "learned"
    assert resolved.predictor_weights == str(tmp_path / "model.safetensors")
    assert downloads == [{
        "repo_id": DEFAULT_PREDICTOR_REPOSITORY,
        "filename": "glm53/model.safetensors",
        "revision": DEFAULT_PREDICTOR_REVISION,
        "cache_dir": str(tmp_path),
    }]

    # Explicit hf:// URI supports arbitrary repos and knapsack-only files.
    downloads.clear()
    knap = resolve_predictor_weights(
        "none",
        "hf://local-inference-lab/hyperflare-offload-predictors/qwen38/knapsack.safetensors@rev42",
        hub_cache=tmp_path,
    )
    assert knap == tmp_path / "knapsack.safetensors"
    assert downloads == [{
        "repo_id": "local-inference-lab/hyperflare-offload-predictors",
        "filename": "qwen38/knapsack.safetensors",
        "revision": "rev42",
        "cache_dir": str(tmp_path),
    }]

    with pytest.raises(ValueError, match="no published offload predictor"):
        resolve_predictor_weights("learned", None, model_tag="unknown_model", hub_cache=tmp_path)


def test_recipes_and_parameters_remain_lazy_without_torch_import():
    code = (
        "import sys; "
        "import hyperflare_recipes.parameters; "
        "import hyperflare_recipes.recipes.glm53.recipe; "
        "import hyperflare_recipes.recipes.qwen38.recipe; "
        "import hyperflare_recipes.recipes.deepseek41.recipe; "
        "import hyperflare_recipes.recipes.kimi31.recipe; "
        "bad = [m for m in ('torch', 'transformers', 'flare_heliopause', 'pynvml', 'huggingface_hub') if m in sys.modules]; "
        "assert not bad, f'eagerly imported: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_recipe_prepare_resolves_default_learned_predictor_before_rank_launch(tmp_path: Path, monkeypatch):
    from dataclasses import dataclass, replace
    from types import SimpleNamespace
    import hyperflare_recipes.components.tiered_moe.runtime as runtime_mod
    import hyperflare_recipes.recipes.deepseek41.bootstrap as ds41_bootstrap
    import hyperflare_recipes.recipes.deepseek41.recipe as ds41_recipe
    import hyperflare_recipes.recipes.glm53.bootstrap as glm53_bootstrap
    import hyperflare_recipes.recipes.glm53.frontend as glm53_frontend
    import hyperflare_recipes.recipes.glm53.recipe as glm53_recipe
    import hyperflare_recipes.recipes.qwen38.bootstrap as qwen38_bootstrap
    import hyperflare_recipes.recipes.qwen38.recipe as qwen38_recipe

    @dataclass(frozen=True)
    class _StubConfig:
        parameters: object
        kernel_cache: object
        devices: tuple[int, ...] = (0,)
        hosts: object = None
        minimum_pages: int = 0
        expert_activation: str = "a16"
        expand_expert_scales: bool = False
        chat_template: object = None
        draft_snapshot: object = None
        geometry: object = None
        draft_checkpoint: object = None
        sm103: object = None

    def _fake_resolve(mode, weights, *, model_tag=None, hub_cache=None):
        assert mode == "learned"
        assert weights is None
        return tmp_path / f"{model_tag}_model.safetensors"

    monkeypatch.setattr(runtime_mod, "resolve_predictor_weights", _fake_resolve)

    # Exercise qwen38.recipe.prepare with default --tiered-moe-offload (auto -> learned).
    qwen_seen = {}
    qwen_params = replace(
        qwen38_recipe.RECIPE.parameters,
        tiered_moe_offload=replace(qwen38_recipe.RECIPE.parameters.tiered_moe_offload, enabled=True),
    )
    qwen_plan = SimpleNamespace(
        parameters=qwen_params,
        speculation=None,
        world_size=1,
        gpus=(),
        hub_cache=tmp_path,
        checkpoint=qwen38_recipe.RECIPE.checkpoints[0],
        minimum_pages=0,
    )
    monkeypatch.setattr(
        qwen38_recipe,
        "common_preparation_kwargs",
        lambda plan, **kw: {"parameters": plan.parameters, "kernel_cache": kw["kernel_cache"]},
    )
    monkeypatch.setattr(qwen38_bootstrap, "PreparationConfig", _StubConfig)
    monkeypatch.setattr(
        qwen38_bootstrap,
        "prepare_model",
        lambda snapshot, config, **kw: qwen_seen.setdefault("config", config),
    )
    qwen38_recipe.prepare(tmp_path, qwen_plan, compile_forwards=False, kernel_cache=tmp_path, progress=None)
    assert qwen_seen["config"].parameters.tiered_moe_offload.predictor_mode == "learned"
    assert qwen_seen["config"].parameters.tiered_moe_offload.predictor_weights == str(tmp_path / "qwen38_model.safetensors")
    assert qwen_plan.parameters.tiered_moe_offload.predictor_mode == "auto"
    assert qwen_plan.parameters.tiered_moe_offload.predictor_weights is None
    assert qwen38_recipe.QWEN4_35B_RECIPE.parameters.tiered_moe_offload.default_predictor_model is None
    assert qwen38_recipe.QWEN4_35B_RECIPE.parameters.tiered_moe_offload.resolved_predictor_mode() == "none"

    # Exercise glm53.recipe.prepare with default --tiered-moe-offload (auto -> learned).
    glm_seen = {}
    glm_params = replace(
        glm53_recipe.RECIPE.parameters,
        tiered_moe_offload=replace(glm53_recipe.RECIPE.parameters.tiered_moe_offload, enabled=True),
    )
    glm_plan = SimpleNamespace(
        parameters=glm_params,
        speculation=None,
        world_size=1,
        gpus=(),
        hub_cache=tmp_path,
        checkpoint=glm53_recipe.RECIPE.checkpoints[0],
        minimum_pages=0,
    )
    monkeypatch.setattr(
        glm53_recipe,
        "common_preparation_kwargs",
        lambda plan, **kw: {"parameters": plan.parameters, "kernel_cache": kw["kernel_cache"]},
    )
    monkeypatch.setattr(glm53_frontend, "chat_template_asset", lambda *a, **kw: None)
    monkeypatch.setattr(glm53_bootstrap, "PreparationConfig", _StubConfig)
    monkeypatch.setattr(
        glm53_bootstrap,
        "prepare_rank",
        lambda snapshot, config, **kw: glm_seen.setdefault("config", config),
    )
    glm53_recipe.prepare(tmp_path, glm_plan, compile_forwards=False, kernel_cache=tmp_path, progress=None)
    assert glm_seen["config"].parameters.tiered_moe_offload.predictor_mode == "learned"
    assert glm_seen["config"].parameters.tiered_moe_offload.predictor_weights == str(tmp_path / "glm53_model.safetensors")
    assert glm_plan.parameters.tiered_moe_offload.predictor_mode == "auto"
    assert glm_plan.parameters.tiered_moe_offload.predictor_weights is None

    # Exercise deepseek41.recipe.prepare with default --tiered-moe-offload (auto -> learned, TP2).
    import ignition.preparation.rank_group as rank_group_mod

    ds41_seen = {}
    ds41_params = replace(
        ds41_recipe.RECIPE.parameters,
        tiered_moe_offload=replace(ds41_recipe.RECIPE.parameters.tiered_moe_offload, enabled=True),
    )
    ds41_plan = SimpleNamespace(
        parameters=ds41_params,
        speculation=None,
        world_size=2,
        gpus=(0, 1),
        hub_cache=tmp_path,
        checkpoint=ds41_recipe.RECIPE.checkpoints[0],
        minimum_pages=0,
    )
    monkeypatch.setattr(
        ds41_recipe,
        "common_preparation_kwargs",
        lambda plan, **kw: {"parameters": plan.parameters, "kernel_cache": kw["kernel_cache"]},
    )
    monkeypatch.setattr(ds41_bootstrap, "PreparationConfig", _StubConfig)
    monkeypatch.setattr(
        rank_group_mod,
        "prepare_group",
        lambda snapshot, config, fn, **kw: ds41_seen.setdefault("config", config),
    )
    ds41_recipe.prepare(tmp_path, ds41_plan, compile_forwards=False, kernel_cache=tmp_path, progress=None)
    assert ds41_seen["config"].parameters.tiered_moe_offload.predictor_mode == "learned"
    assert ds41_seen["config"].parameters.tiered_moe_offload.predictor_weights == str(tmp_path / "deepseek41_model.safetensors")
    assert ds41_plan.parameters.tiered_moe_offload.predictor_mode == "auto"
    assert ds41_plan.parameters.tiered_moe_offload.predictor_weights is None


def test_kimi31_tp8_offload_parameter_contracts_and_dict_runtime_recovery(tmp_path):
    from dataclasses import replace
    from types import SimpleNamespace
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext
    import hyperflare_recipes.recipes.kimi31.recipe as kimi31_recipe
    from hyperflare_recipes.components.tiered_moe_offload import (
        OffloadedLayerScales,
        TieredMoeAttachment,
        TieredMoeRuntime,
    )

    sm120_tp8 = tuple(SimpleNamespace(capability=(12, 0)) for _ in range(8))
    ckpt = kimi31_recipe.RECIPE.checkpoints[0]
    p_def = kimi31_recipe.RECIPE.parameters
    p_off = replace(p_def, tiered_moe_offload=replace(p_def.tiered_moe_offload, enabled=True))
    ctx = ParameterContext(world_size=8, gpus=sm120_tp8, recipe=kimi31_recipe.RECIPE, checkpoint=ckpt, root=p_off)
    p_off.validate(ctx)
    assert 8 in p_off.filter_world_sizes((8, 16), ctx)
    w_tp8 = kimi31_recipe.RECIPE.weights_bytes(ckpt, 8, p_off)
    assert 10 << 30 < w_tp8 < 20 << 30

    p_bad = replace(p_off, row_shard_prefill=True)
    with pytest.raises(UsageError, match="row-shard-prefill"):
        p_bad.validate(replace(ctx, root=p_bad))

    params_dir = replace(p_off.tiered_moe_offload, extents_dir=str(tmp_path / "ext"))
    att7 = TieredMoeAttachment.configure(
        params_dir, model_tag="kimi31", num_layers=92, num_experts=896, hidden_size=7168,
        intermediate_size=384, top_k=16, kernel_cache=tmp_path,
        s_active_decode=128, s_active_prefill=128, router_score_mode="sigmoid",
        rank=7, world_size=8,
    )
    assert att7.config is not None
    assert att7.config.extents_dir == tmp_path / "ext" / "tp8_rank7"
    assert att7.config.router_score_code == 1
    assert att7.config.s_active_decode == 128

    # Verify TieredMoeRuntime.from_weights recovers runtime from dict-valued Kimi layer maps.
    sentinel_rt = SimpleNamespace(name="kimi_rt")
    dummy_scales = OffloadedLayerScales(
        a1_gscale=torch.ones(1), w1_alphas=torch.ones(1),
        a2_gscale=torch.ones(1), w2_alphas=torch.ones(1),
        num_experts=896, hidden_size=3584, intermediate_size=384, layer=0,
    )
    dummy_scales.bind_runtime(sentinel_rt)
    fake_weights = SimpleNamespace(layers=({"mlp": {}}, {"experts": dummy_scales}))
    assert TieredMoeRuntime.from_weights(fake_weights) is sentinel_rt


def test_tiered_moe_offload_deployment_scope_and_shared_resident_slabs(tmp_path):
    from dataclasses import fields
    from ignition.parameters import ParameterScope

    # Both enabled and predictor_weights are deployment-scoped so resident and offloaded
    # exports pass combine compatibility checks.
    by_name = {
        f.name: f.metadata["ignition_param_spec"]
        for f in fields(TieredMoeOffloadParameters)
        if "ignition_param_spec" in f.metadata
    }
    assert by_name["enabled"].scope is ParameterScope.DEPLOYMENT
    assert by_name["predictor_mode"].scope is ParameterScope.DEPLOYMENT
    assert by_name["predictor_weights"].scope is ParameterScope.DEPLOYMENT
    assert by_name["extents_dir"].scope is ParameterScope.NONE

    # Create two synthetic unpacked 4-tensor PreparedExperts layers matching b12x layout.
    E = 4
    def fake_layer(seed: int):
        g = torch.Generator().manual_seed(seed)
        impl = SimpleNamespace(
            nvfp4_csf=None,
            representation=None,
            plan="impl-plan",
            w1_fp4=torch.randint(0, 256, (E, 32), dtype=torch.uint8, generator=g),
            w2_fp4=torch.randint(0, 256, (E, 16), dtype=torch.uint8, generator=g),
            w1_blockscale=torch.randint(0, 256, (E, 16), dtype=torch.uint8, generator=g),
            w2_blockscale=torch.randint(0, 256, (E, 16), dtype=torch.uint8, generator=g),
            a1_gscale=torch.ones(E, dtype=torch.float32),
            w1_alphas=torch.ones(E, dtype=torch.float32),
            a2_gscale=torch.ones(E, dtype=torch.float32),
            w2_alphas=torch.ones(E, dtype=torch.float32),
        )
        return SimpleNamespace(_impl=impl, plan="outer-plan", num_experts=E, hidden_size=64, intermediate_size=32)

    layers = [fake_layer(101), fake_layer(202)]

    # 1. Pack via offload ingest_layer, then attach resident layers reusing those exact segments.
    ext_a = tmp_path / "ext_a"
    cfg_a = TieredMoeConfig(2, E, 64, 32, 2, ext_a, s_active_decode=4, s_active_prefill=4)
    offload_packer = TieredExpertExtentPacker(cfg_a)
    for idx, layer in enumerate(layers):
        offload_packer.ingest_layer(idx, layer, device=torch.device("cpu"))
    dir_off, segs_off, layout_off = offload_packer.finalize()
    assert layout_off.slab_bytes == 4096

    resident_packer = TieredExpertExtentPacker(cfg_a)
    for idx, layer in enumerate(layers):
        seg_idx, base_off = resident_packer.attach_resident_layer(idx, layer)
        assert seg_idx == 0
        assert base_off == idx * E * 4096
    specs = resident_packer.build_strided_initializers()
    assert len(specs) == 2
    assert specs[0].source_path == str(segs_off[0].resolve())
    assert specs[0].source_offset == 0
    assert specs[1].source_offset == E * 4096
    assert specs[0].record_stride == 4096
    assert specs[0].record_count == E
    assert specs[0].payload_name == "extents-tiered_moe-seg-0"
    assert [f.nbytes for f in specs[0].fields] == [32, 16, 16, 16]
    assert [f.source_offset for f in specs[0].fields] == [0, 32, 48, 64]
    assert [f.address for f in specs[0].fields] == [
        layers[0]._impl.w1_fp4.data_ptr(),
        layers[0]._impl.w2_fp4.data_ptr(),
        layers[0]._impl.w1_blockscale.data_ptr(),
        layers[0]._impl.w2_blockscale.data_ptr(),
    ]

    # 2. Packing freshly from resident layers produces byte-for-byte identical segments and directory.
    ext_b = tmp_path / "ext_b"
    cfg_b = TieredMoeConfig(2, E, 64, 32, 2, ext_b, s_active_decode=4, s_active_prefill=4)
    fresh_resident = TieredExpertExtentPacker(cfg_b)
    for idx, layer in enumerate(layers):
        fresh_resident.attach_resident_layer(idx, layer)
    dir_res, segs_res, _ = fresh_resident.finalize()
    assert dir_res.read_bytes() == dir_off.read_bytes()
    assert len(segs_res) == len(segs_off)
    assert segs_res[0].read_bytes() == segs_off[0].read_bytes()

    # 3. Spot-check rejects a modified segment file.
    tampered = bytearray(segs_off[0].read_bytes())
    tampered[0] ^= 0xFF
    segs_off[0].write_bytes(bytes(tampered))
    bad_packer = TieredExpertExtentPacker(cfg_a)
    with pytest.raises(ValueError, match="does not match resident weights"):
        bad_packer.attach_resident_layer(0, layers[0])


def test_enable_offload_single_switch_validation_and_unified_plan(tmp_path):
    from dataclasses import replace
    from hyperflare_recipes.recipes.qwen38.recipe import RECIPE

    sm120 = (SimpleNamespace(capability=(12, 0)),)
    sm103 = (SimpleNamespace(capability=(10, 3)),)
    no_mixed = SimpleNamespace(mixed_prefill=SimpleNamespace(enabled=False))
    with_mixed = SimpleNamespace(mixed_prefill=SimpleNamespace(enabled=True))

    combo = TieredMoeOffloadParameters(
        enabled=True,
        offload_only=False,
        offloaded_expert_bytes=50 << 30,
        default_predictor_model="qwen38",
    )
    offload_only = replace(combo, offload_only=True)
    ctx_export = ParameterContext(
        recipe=RECIPE, world_size=1, gpus=sm120, root=no_mixed, command="export",
    )
    ctx_serve = ParameterContext(
        recipe=RECIPE, world_size=1, gpus=sm120, root=no_mixed, command="debug-serve",
    )
    combo.validate(ctx_export)
    combo.validate(ctx_serve)
    offload_only.validate(ctx_export)
    # Combo export plans full resident weights; --offload-only and debug-serve subtract offloaded bytes.
    assert combo.adjust_weights_bytes(100 << 30, ctx_export) == (100 << 30)
    assert offload_only.adjust_weights_bytes(100 << 30, ctx_export) == (50 << 30)
    assert combo.adjust_weights_bytes(100 << 30, ctx_serve) == (50 << 30)
    assert combo.status_parts(ctx_export) == ["unified resident + tiered MoE offload (learned)"]
    assert offload_only.status_parts(ctx_export) == ["tiered MoE offload (learned)"]
    assert combo.reproduction_args(ctx_export) == ["--enable-offload"]
    assert offload_only.reproduction_args(ctx_export) == ["--enable-offload", "--offload-only"]

    # Rejects --offload-only without --enable-offload, non-export --offload-only, SM103, and --mixed-prefill.
    with pytest.raises(UsageError, match="--offload-only requires --enable-offload"):
        TieredMoeOffloadParameters(enabled=False, offload_only=True).validate(ctx_export)
    with pytest.raises(UsageError, match="ignition export only"):
        offload_only.validate(ctx_serve)
    with pytest.raises(UsageError, match="SM120/SM121"):
        combo.validate(ParameterContext(recipe=RECIPE, world_size=1, gpus=sm103, root=no_mixed, command="export"))
    with pytest.raises(UsageError, match="--mixed-prefill"):
        combo.validate(ParameterContext(recipe=RECIPE, world_size=1, gpus=sm120, root=with_mixed, command="export"))

    # --enable-offload produces ordered (resident, offload) child specs; --offload-only returns None.
    root_combo = replace(RECIPE.parameters, tiered_moe_offload=combo)
    root_only = replace(RECIPE.parameters, tiered_moe_offload=offload_only)
    assert root_only.unified_export_plan(ctx_export, kernel_cache=tmp_path / "kernels") is None
    plan = root_combo.unified_export_plan(ctx_export, kernel_cache=tmp_path / "kernels")
    assert plan is not None
    assert [label for label, _, _, _ in plan] == ["resident", "offload"]
    _res_label, res_params, res_strip, res_extra = plan[0]
    _off_label, off_params, off_strip, off_extra = plan[1]
    expected_dir = str(tmp_path / "kernels" / "tiered-moe-extents" / "qwen38-tp1")
    assert res_params.tiered_moe_offload.enabled is False
    assert res_params.tiered_moe_offload.offload_only is False
    assert res_params.tiered_moe_offload.uses_shared_extents is True
    assert res_params.tiered_moe_offload.extents_dir == expected_dir
    assert off_params.tiered_moe_offload.enabled is True
    assert off_params.tiered_moe_offload.offload_only is True
    assert off_params.tiered_moe_offload.uses_shared_extents is True
    assert off_params.tiered_moe_offload.extents_dir == expected_dir
    assert "--enable-offload" in res_strip and "--offload-predictor" in res_strip
    assert res_extra == ("--offload-extents-dir", expected_dir)
    assert "--enable-offload" in off_strip and "--offload-predictor" not in off_strip
    assert off_extra == ("--enable-offload", "--offload-only", "--offload-extents-dir", expected_dir)

    # When staging_dir is provided, auto-created shared slabs live inside staging_dir;
    # explicit --offload-extents-dir overrides staging_dir so user-managed dirs persist.
    staged = root_combo.unified_export_plan(
        ctx_export, kernel_cache=tmp_path / "kernels", staging_dir=tmp_path / "stage",
    )
    assert staged is not None
    staged_dir = str(tmp_path / "stage" / "tiered-moe-extents")
    assert staged[0][1].tiered_moe_offload.extents_dir == staged_dir
    assert staged[1][1].tiered_moe_offload.extents_dir == staged_dir

    explicit_root = replace(
        RECIPE.parameters,
        tiered_moe_offload=replace(combo, extents_dir=str(tmp_path / "user-ext")),
    )
    explicit_staged = explicit_root.unified_export_plan(
        ctx_export, kernel_cache=tmp_path / "kernels", staging_dir=tmp_path / "stage",
    )
    assert explicit_staged is not None
    assert explicit_staged[0][1].tiered_moe_offload.extents_dir == str(tmp_path / "user-ext")
    assert explicit_staged[1][1].tiered_moe_offload.extents_dir == str(tmp_path / "user-ext")


def test_offload_defaults_clamp_concurrency_and_speculation_when_omitted(tmp_path):
    from ignition.cli import parse_args, preparation
    from hyperflare_recipes.recipes import recipes, resolve

    model = resolve("qwen3.8-flash")
    # 1. --offload-only with omitted flags clamps to c=4, D=3, cap=8, graph_budget=None.
    args_only = parse_args(["export", "qwen3.8-flash", "--enable-offload", "--offload-only"], recipes=recipes())
    resolved_only = preparation.resolve_parameters(model, args_only, None)
    assert resolved_only.max_concurrency == 4
    assert resolved_only.speculation.draft_tokens == 3
    assert resolved_only.speculation.token_capacity == 8
    assert resolved_only.speculation.graph_budget is None

    # 2. Explicit flags win over offload defaults.
    args_explicit = parse_args(
        ["export", "qwen3.8-flash", "--enable-offload", "--offload-only",
         "--max-concurrency", "8", "--mtp-draft-tokens", "5", "--speculative-token-capacity", "16"],
        recipes=recipes(),
    )
    resolved_explicit = preparation.resolve_parameters(model, args_explicit, None)
    assert resolved_explicit.max_concurrency == 8
    assert resolved_explicit.speculation.draft_tokens == 5
    assert resolved_explicit.speculation.token_capacity == 16

    # 3. Unified --enable-offload keeps full resident defaults (c=32, D=5, cap=128)
    #    while clamping the offload child deployment (c=4, D=3, cap=8).
    args_combo = parse_args(["export", "qwen3.8-flash", "--enable-offload"], recipes=recipes())
    resolved_combo = preparation.resolve_parameters(model, args_combo, None)
    assert resolved_combo.max_concurrency == 32
    assert resolved_combo.speculation.draft_tokens == 5
    assert resolved_combo.speculation.token_capacity == 128
    ctx = ParameterContext(
        recipe=model.recipe, world_size=1, gpus=(SimpleNamespace(capability=(12, 0)),),
        root=resolved_combo, command="export",
    )
    plan = resolved_combo.unified_export_plan(ctx, kernel_cache=tmp_path / "kernels")
    assert plan is not None
    (_, res_p, _, _), (_, off_p, _, _) = plan
    assert (res_p.max_concurrency, res_p.speculation.draft_tokens, res_p.speculation.token_capacity) == (32, 5, 128)
    assert (off_p.max_concurrency, off_p.speculation.draft_tokens, off_p.speculation.token_capacity) == (4, 3, 8)


def test_unified_resident_child_expands_scales_and_separates_checkpoint_extents(tmp_path, monkeypatch):
    from dataclasses import dataclass, replace
    import hyperflare_recipes.recipes.deepseek41.recipe as ds41_recipe
    import hyperflare_recipes.recipes.glm53.bootstrap as glm53_bootstrap
    import hyperflare_recipes.recipes.glm53.frontend as glm53_frontend
    import hyperflare_recipes.recipes.glm53.recipe as glm53_recipe

    @dataclass(frozen=True)
    class _StubGlmConfig:
        parameters: object
        kernel_cache: object
        devices: tuple[int, ...] = (0,)
        hosts: object = None
        minimum_pages: int = 0
        expert_activation: str = "a16"
        expand_expert_scales: bool = False
        chat_template: object = None

    monkeypatch.setattr(
        glm53_recipe,
        "common_preparation_kwargs",
        lambda plan, **kw: {"parameters": plan.parameters, "kernel_cache": kw["kernel_cache"]},
    )
    monkeypatch.setattr(glm53_frontend, "chat_template_asset", lambda *a, **kw: None)
    monkeypatch.setattr(glm53_bootstrap, "PreparationConfig", _StubGlmConfig)

    # 1. GLM-5.3 TP1/TP2 resident child with --offload-extents-dir expands CSF expert scales
    #    so attach_resident_layer receives 4-tensor PreparedExperts; plain TP1 keeps CSF.
    seen: list[_StubGlmConfig] = []
    monkeypatch.setattr(glm53_bootstrap, "prepare_rank", lambda snapshot, config, **kw: seen.append(config))
    resident_shared = replace(
        glm53_recipe.RECIPE.parameters,
        tiered_moe_offload=replace(
            glm53_recipe.RECIPE.parameters.tiered_moe_offload,
            enabled=False,
            extents_dir=str(tmp_path / "shared"),
        ),
    )
    glm_plan_shared = SimpleNamespace(
        parameters=resident_shared,
        speculation=None,
        world_size=1,
        gpus=(SimpleNamespace(capability=(12, 0)),),
        hub_cache=tmp_path,
        checkpoint=glm53_recipe.RECIPE.checkpoints[0],
        minimum_pages=0,
    )
    glm53_recipe.prepare(tmp_path, glm_plan_shared, compile_forwards=False, kernel_cache=tmp_path, progress=None)
    assert seen[-1].expand_expert_scales is True

    glm_plan_plain = SimpleNamespace(
        parameters=glm53_recipe.RECIPE.parameters,
        speculation=None,
        world_size=1,
        gpus=(SimpleNamespace(capability=(12, 0)),),
        hub_cache=tmp_path,
        checkpoint=glm53_recipe.RECIPE.checkpoints[0],
        minimum_pages=0,
    )
    glm53_recipe.prepare(tmp_path, glm_plan_plain, compile_forwards=False, kernel_cache=tmp_path, progress=None)
    assert seen[-1].expand_expert_scales is False

    # 2. DeepSeek V4.1 resident child with shared extents accounts for native (uncompressed) scales.
    ds_ckpt = ds41_recipe.RECIPE.checkpoints[0]
    ds_default = ds41_recipe.RECIPE.parameters
    ds_shared_res = replace(
        ds_default,
        tiered_moe_offload=replace(ds_default.tiered_moe_offload, enabled=False, extents_dir=str(tmp_path / "ds")),
    )
    w_csf = ds41_recipe.RECIPE.weights_bytes(ds_ckpt, 4, ds_default)
    w_shared_res = ds41_recipe.RECIPE.weights_bytes(ds_ckpt, 4, ds_shared_res)
    w_native = ds41_recipe.RECIPE.base_weights_bytes(ds_ckpt, 4, ds_shared_res.speculation)
    assert w_shared_res == w_native
    assert w_shared_res > w_csf

    # 3. Distinct checkpoints under one recipe family receive distinct default extents directories.
    glm_combo = replace(
        glm53_recipe.RECIPE.parameters,
        tiered_moe_offload=replace(glm53_recipe.RECIPE.parameters.tiered_moe_offload, enabled=True),
    )
    ctx_a = ParameterContext(
        recipe=glm53_recipe.RECIPE,
        checkpoint=glm53_recipe.RECIPE.checkpoints[0],
        world_size=2,
        gpus=(SimpleNamespace(capability=(12, 0)),) * 2,
        root=glm_combo,
        command="export",
    )
    ctx_b = replace(ctx_a, checkpoint=glm53_recipe.RECIPE.checkpoints[1])
    ctx_tp4 = replace(ctx_a, world_size=4)
    dir_a = glm_combo.unified_export_plan(ctx_a, kernel_cache=tmp_path / "kernels")[0][1].tiered_moe_offload.extents_dir
    dir_b = glm_combo.unified_export_plan(ctx_b, kernel_cache=tmp_path / "kernels")[0][1].tiered_moe_offload.extents_dir
    dir_tp4 = glm_combo.unified_export_plan(ctx_tp4, kernel_cache=tmp_path / "kernels")[0][1].tiered_moe_offload.extents_dir
    assert dir_a != dir_b
    assert dir_a != dir_tp4

    # 4. TieredMoeAttachment.configure separates default extents_dir by checkpoint_key and
    #    handles dict-valued resident layers plus safe no-op bind_routers when disabled.
    manifest_a = SimpleNamespace(shards=(SimpleNamespace(header_sha256="aaaa"),))
    manifest_b = SimpleNamespace(shards=(SimpleNamespace(header_sha256="bbbb"),))
    key_a = TieredMoeAttachment.checkpoint_key_for(manifest_a)
    key_b = TieredMoeAttachment.checkpoint_key_for(manifest_b)
    assert key_a is not None and key_b is not None and key_a != key_b

    off_p = TieredMoeOffloadParameters(enabled=True, predictor_mode="none")
    att_a = TieredMoeAttachment.configure(
        off_p, model_tag="glm53", num_layers=2, num_experts=4, hidden_size=64, intermediate_size=32, top_k=2,
        kernel_cache=tmp_path / "kernels", checkpoint_key=key_a,
    )
    att_b = TieredMoeAttachment.configure(
        off_p, model_tag="glm53", num_layers=2, num_experts=4, hidden_size=64, intermediate_size=32, top_k=2,
        kernel_cache=tmp_path / "kernels", checkpoint_key=key_b,
    )
    assert att_a.config.extents_dir != att_b.config.extents_dir

    # bind_routers with disabled attachment + active slab_packer must return None cleanly.
    res_p = TieredMoeOffloadParameters(enabled=False, extents_dir=str(tmp_path / "slab_dict"))
    att_res = TieredMoeAttachment.configure(
        res_p, model_tag="kimi3", num_layers=1, num_experts=4, hidden_size=64, intermediate_size=32, top_k=2,
        kernel_cache=tmp_path / "kernels",
    )
    assert att_res.shares_resident_slabs
    assert att_res.bind_routers((), device=torch.device("cpu"), core_storage=None) is None

    # bind_weights discovers PreparedExperts inside dict-valued layers (Kimi layout).
    from b12x.moe import fused_moe

    g = torch.Generator().manual_seed(7)
    fake_impl = SimpleNamespace(
        nvfp4_csf=None,
        representation=None,
        plan="impl-plan",
        w1_fp4=torch.randint(0, 256, (4, 32), dtype=torch.uint8, generator=g),
        w2_fp4=torch.randint(0, 256, (4, 16), dtype=torch.uint8, generator=g),
        w1_blockscale=torch.randint(0, 256, (4, 16), dtype=torch.uint8, generator=g),
        w2_blockscale=torch.randint(0, 256, (4, 16), dtype=torch.uint8, generator=g),
        a1_gscale=torch.ones(4, dtype=torch.float32),
        w1_alphas=torch.ones(4, dtype=torch.float32),
        a2_gscale=torch.ones(4, dtype=torch.float32),
        w2_alphas=torch.ones(4, dtype=torch.float32),
    )
    fake_prepared = object.__new__(fused_moe.PreparedExperts)
    object.__setattr__(fake_prepared, "plan", "outer-plan")
    object.__setattr__(fake_prepared, "_impl", fake_impl)
    dict_weights = SimpleNamespace(layers=({"mlp": {}}, {"experts": fake_prepared}))
    assert att_res.bind_weights(dict_weights, device=torch.device("cpu"), core_storage=None) is None
    specs = att_res.export_kwargs(stream=None, graph_pool=None, core_storage=None, serving_graph_names=())
    assert len(specs["strided_initializers"]) == 1

    # 5. Qwen3.8 rejects --expert-scale-compression csf whenever shared slab extents are active.
    import hyperflare_recipes.recipes.qwen38.recipe as qwen38_recipe
    from hyperflare_recipes.parameters import ExpertScaleCompressionParameters

    qwen_csf_shared = replace(
        qwen38_recipe.RECIPE.parameters,
        expert_scale_compression=ExpertScaleCompressionParameters(encoding="csf"),
        tiered_moe_offload=replace(
            qwen38_recipe.RECIPE.parameters.tiered_moe_offload,
            enabled=False,
            extents_dir=str(tmp_path / "qwen-shared"),
        ),
    )
    qwen_ctx = ParameterContext(
        recipe=qwen38_recipe.RECIPE,
        checkpoint=qwen38_recipe.RECIPE.checkpoints[0],
        world_size=1,
        gpus=(SimpleNamespace(capability=(12, 0)),),
        root=qwen_csf_shared,
        command="export",
    )
    with pytest.raises(UsageError, match="--expert-scale-compression cannot accompany tiered MoE offload"):
        qwen_csf_shared.validate(qwen_ctx)
