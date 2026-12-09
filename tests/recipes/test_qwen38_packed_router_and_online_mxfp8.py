# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for Qwen3.8 packed router+gate and target online-MXFP8 paths."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.qwen38 import decoder as qwen_decoder
from hyperflare_recipes.recipes.qwen38 import moe as qwen_moe
from hyperflare_recipes.recipes.qwen38.geometry import QWEN38_GEOMETRY
from hyperflare_recipes.recipes.qwen38.weights import QwenWeightLoader


def test_moe_plan_helpers_skip_none_shared_gate_projection():
    router_plan = object()
    routing_plan = object()
    experts_plan = object()
    up_plan = object()
    down_plan = object()
    shared = SimpleNamespace(
        up_projection=SimpleNamespace(plan=up_plan),
        down_projection=SimpleNamespace(plan=down_plan),
        activation_plan=None,
        gate_projection=None,
    )
    moe = SimpleNamespace(
        router_projection=SimpleNamespace(plan=router_plan),
        routing=SimpleNamespace(plan=routing_plan),
        experts=SimpleNamespace(plan=experts_plan, scale_plan=None),
        shared=shared,
    )
    assert qwen_decoder._shared_expert_plans(shared, include_gate=True) == (up_plan, down_plan)
    assert qwen_decoder._moe_shard_plans(moe) == (router_plan, routing_plan)


def test_prepared_moe_packed_router_gate_default_and_slices():
    assert qwen_moe.PreparedQwenMoe._packed_router_gate is False

    moe = qwen_moe.PreparedQwenMoe.__new__(qwen_moe.PreparedQwenMoe)
    moe._packed_router_gate = True
    moe.num_experts = 4
    moe.concurrent_shared = None
    source = torch.randn((3, 8), dtype=torch.bfloat16)
    combined = torch.arange(3 * 20, dtype=torch.bfloat16).reshape(3, 20)
    seen = {}

    def route(logits, **kwargs):
        seen["logits"] = logits
        return SimpleNamespace(ids=torch.zeros((3, 2), dtype=torch.int32), weights=torch.ones((3, 2)))

    moe.router_projection = lambda x: combined
    moe.routing = route
    moe.shared = SimpleNamespace(
        project_mlp_runtime=lambda x: torch.ones_like(x),
        finish_runtime=lambda proj, gate, routed=None: proj * torch.sigmoid(gate) + (0 if routed is None else routed),
    )
    moe.experts = lambda x, ids, weights, **kwargs: torch.full_like(x, 2.0)

    routed, projected, gate = moe.parts_runtime(source)
    assert torch.equal(seen["logits"], combined[:, :4])
    assert gate.shape == (3, 1)
    assert gate.stride() == (20, 1)
    assert torch.equal(gate, combined[:, 4:5])
    assert torch.equal(routed, torch.full_like(source, 2.0))
    assert torch.equal(projected, torch.ones_like(source))


def test_qwen_moe_weights_load_packs_router_and_gate_without_duplication(monkeypatch):
    temporary_calls = []

    class FakeLoader:
        geometry = QWEN38_GEOMETRY
        shard = TensorParallelShard(0, 1)
        device = torch.device("cpu")
        force_moe_decode_a16 = False
        online_mxfp8 = False

        def __init__(self, num_experts: int = 16):
            self.num_experts = num_experts

        def load_tensor(self, name, *, temporary=False):
            temporary_calls.append((name, temporary))
            if name.endswith(".gate.weight"):
                return torch.ones((self.num_experts, 8), dtype=torch.bfloat16)
            if name.endswith(".shared_expert_gate.weight"):
                return torch.full((1, 8), 2.0, dtype=torch.bfloat16)
            raise AssertionError(name)

        def load_linear_group(self, names, **kwargs):
            return torch.zeros((16, 8), dtype=torch.bfloat16)

        def load_linear(self, name, **kwargs):
            return torch.zeros((8, 8), dtype=torch.bfloat16)

        def load_experts(self, layer, **kwargs):
            return SimpleNamespace(num_experts=self.num_experts, hidden_size=8, intermediate_size=8)

    monkeypatch.setattr(qwen_moe, "persistent_copy", lambda tensor: tensor.clone())
    monkeypatch.setattr(qwen_moe, "persistent_cat", lambda tensors, dim=0: torch.cat(tuple(tensors), dim=dim))
    loaded = qwen_moe.QwenMoeWeights.load(FakeLoader(16), 0, include_replicated_shared=False)

    assert temporary_calls == [
        ("model.language_model.layers.0.mlp.gate.weight", True),
        ("model.language_model.layers.0.mlp.shared_expert_gate.weight", True),
    ]
    assert loaded.router_and_gate is not None
    assert loaded.router_and_gate.shape == (32, 8)
    assert loaded.router.data_ptr() == loaded.router_and_gate.data_ptr()
    assert loaded.shared.gate.data_ptr() == loaded.router_and_gate[16:17].data_ptr()
    assert torch.equal(loaded.router, torch.ones((16, 8), dtype=torch.bfloat16))
    assert torch.equal(loaded.shared.gate, torch.full((1, 8), 2.0, dtype=torch.bfloat16))
    assert torch.equal(loaded.router_and_gate[17:], torch.zeros((15, 8), dtype=torch.bfloat16))

    # Non-multiple-of-16 expert counts skip packing and keep separate router/gate tensors.
    unaligned = qwen_moe.QwenMoeWeights.load(FakeLoader(4), 0, include_replicated_shared=False)
    assert unaligned.router_and_gate is None
    assert unaligned.router.shape == (4, 8) and unaligned.shared.gate.shape == (1, 8)


def test_load_gdn_projections_online_mxfp8_uses_persistent_cat_and_checks_finite(monkeypatch):
    import importlib

    from ignition.preparation import persistent

    blockscaled = importlib.import_module("b12x.gemm.blockscaled")
    mxfp8 = importlib.import_module("b12x.quantization.mxfp8")

    cat_calls = []

    def fake_persistent_cat(tensors, dim=0):
        cat_calls.append((tuple(tuple(t.shape) for t in tensors), dim))
        return torch.cat(tensors, dim=dim)

    def fake_quantize(tensor):
        rows, cols = tensor.shape
        return SimpleNamespace(
            values=torch.zeros((rows, cols), dtype=torch.uint8),
            scale_rows=torch.zeros((rows, cols // 32), dtype=torch.uint8),
        )

    def fake_pack_weight(values, scales, *, recipe, allocate):
        return SimpleNamespace(values=values, scales=scales, recipe=recipe, allocate=allocate)

    monkeypatch.setattr(persistent, "persistent_cat", fake_persistent_cat)
    monkeypatch.setattr(mxfp8, "quantize_mxfp8_rows_torch", fake_quantize)
    monkeypatch.setattr(blockscaled, "pack_weight", fake_pack_weight)

    def make_loader(ba_tensor):
        loader = QwenWeightLoader.__new__(QwenWeightLoader)
        loader.geometry = QWEN38_GEOMETRY
        loader.shard = TensorParallelShard(0, 1)
        loader.device = torch.device("cpu")
        loader.online_mxfp8 = True

        def linear_format(name):
            return "bfloat16" if name.endswith(("in_proj_b", "in_proj_a")) else "mxfp8"

        def load_linear_group(names, *, row_ranges=None, temporary=False):
            assert temporary is True
            if names[0].endswith("in_proj_qkv"):
                return SimpleNamespace(
                    weight=SimpleNamespace(
                        values=torch.zeros((128, 128), dtype=torch.uint8),
                        scale_rows=torch.zeros((1, 128, 4), dtype=torch.uint8),
                    )
                )
            return ba_tensor

        loader.linear_format = linear_format
        loader.load_linear_group = load_linear_group
        loader.load_linear = lambda name, **kwargs: "out_proj_weight"
        return loader

    ok = make_loader(torch.ones((32, 128), dtype=torch.bfloat16))
    result = ok.load_gdn_projections("p", pack_ba=True)
    assert result["out_proj"] == "out_proj_weight"
    assert len(cat_calls) == 2
    assert result["in_proj_qkvzba"].values.shape == (160, 128)
    assert result["in_proj_qkvzba"].scales.shape == (160, 4)

    # Non-32-aligned BA rows (e.g. TP4 with 16 BA rows) pad values with 0 and scales with 127 to 32-row alignment.
    cat_calls.clear()
    padded = make_loader(torch.ones((16, 128), dtype=torch.bfloat16))
    padded.shard = TensorParallelShard(0, 4)
    padded_res = padded.load_gdn_projections("p", pack_ba=True)
    assert len(cat_calls) == 2
    assert padded_res["in_proj_qkvzba"].values.shape == (160, 128)
    assert padded_res["in_proj_qkvzba"].scales.shape == (160, 4)
    assert torch.equal(padded_res["in_proj_qkvzba"].values[144:], torch.zeros((16, 128), dtype=torch.uint8))
    assert torch.equal(padded_res["in_proj_qkvzba"].scales[144:], torch.full((16, 4), 127, dtype=torch.uint8))

    bad_ba = torch.ones((32, 128), dtype=torch.bfloat16)
    bad_ba[0, 0] = float("nan")
    bad = make_loader(bad_ba)
    with pytest.raises(ValueError, match="nonfinite BF16 weights"):
        bad.load_gdn_projections("p", pack_ba=True)


def test_launch_combine_norm_accepts_row_strided_shared_gate(monkeypatch):
    from hyperflare_recipes.components import hyperconnection_combine as hc

    launched = {}

    def fake_wrap(_kernel):
        class _Launcher:
            def __getitem__(self, grid):
                def _call(*args, **kwargs):
                    launched["grid"] = grid
                    launched["args"] = args
                    launched["kwargs"] = kwargs
                return _call
        return _Launcher()

    monkeypatch.setattr(torch.library, "wrap_triton", fake_wrap)
    tokens, hidden = 4, 512
    state = torch.zeros((tokens, 4 * hidden), dtype=torch.bfloat16)
    block = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    inj = torch.zeros((tokens, 4), dtype=torch.bfloat16)
    gain = torch.ones((4 * hidden,), dtype=torch.float32)
    packed = torch.zeros((tokens, 20), dtype=torch.bfloat16)
    strided_gate = packed[:, 4:5]
    assert not strided_gate.is_contiguous() and strided_gate.stride() == (20, 1)

    hc.launch_combine_norm(
        state,
        block,
        inj,
        gain,
        grid=(tokens * 4, 1, 1),
        options={"EPS": 1e-6, "H": hidden, "S": 4, "EVICT_RES": False, "FUSE_MLP": True},
        shared_projected=block,
        shared_gate=strided_gate,
    )
    assert launched["args"][8] == inj.stride(0)
    assert launched["args"][9] == 20

    # 1-column view with stride(1) != 1 must be rejected.
    bad_gate = torch.empty_strided((tokens, 1), (4, 2), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="row-contiguous BF16"):
        hc.launch_combine_norm(
            state,
            block,
            inj,
            gain,
            grid=(tokens * 4, 1, 1),
            options={"EPS": 1e-6, "H": hidden, "S": 4, "EVICT_RES": False, "FUSE_MLP": True},
            shared_projected=block,
            shared_gate=bad_gate,
        )


def test_qwen_moe_scratch_shares_combined_router_logits_and_route_shard_keeps_strided_gate():
    unpacked_scratch = qwen_moe.QwenMoeScratch.allocate(8, "cpu", intermediate=64, hidden_size=128, num_experts=32, top_k=4)
    assert unpacked_scratch.combined_router_logits is None
    assert unpacked_scratch.router_logits.shape == (8, 32)
    scratch = qwen_moe.QwenMoeScratch.allocate(
        8, "cpu", intermediate=64, hidden_size=128, num_experts=32, top_k=4, pack_router_and_gate=True
    )
    assert scratch.router_logits.shape == (8, 32) and scratch.router_logits.is_contiguous()
    assert scratch.combined_router_logits is not None
    assert scratch.combined_router_logits.shape == (8, 48) and scratch.combined_router_logits.is_contiguous()
    assert scratch.router_logits.data_ptr() == scratch.combined_router_logits.data_ptr()

    sliced = scratch.rows(3)
    assert sliced.router_logits.shape == (3, 32)
    assert sliced.combined_router_logits is not None and sliced.combined_router_logits.shape == (3, 48)

    moe = object.__new__(qwen_moe.PreparedQwenMoe)
    moe._packed_router_gate = True
    moe.num_experts = 32
    packed = torch.arange(4 * 48, dtype=torch.bfloat16).reshape(4, 48)
    moe.router_projection = lambda _src: packed
    moe.routing = lambda logits: SimpleNamespace(ids=logits[:, :2], weights=logits[:, :2])
    _ids, _w, gate = moe.route_shard_runtime(torch.zeros((4, 128), dtype=torch.bfloat16), include_shared_gate=True)
    assert gate is not None
    assert gate.shape == (4, 1) and gate.stride() == (48, 1)
    assert gate.data_ptr() == packed[:, 32:33].data_ptr()


def test_online_mxfp8_converts_shared_expert_and_qsa_indexer(monkeypatch):
    from hyperflare_recipes.components import weights as comp_weights

    quantized_calls: list[tuple[str, tuple[int, ...]]] = []

    def fake_quantize(tensor):
        quantized_calls.append(("quantized", tuple(tensor.shape)))
        return SimpleNamespace(tag="mxfp8", shape=tuple(tensor.shape))

    monkeypatch.setattr(comp_weights, "quantize_bf16_linear_as_mxfp8", fake_quantize)

    # 1. _load_shared_projections converts BF16 gate_up and down_proj when online_mxfp8=True.
    shared_loader = SimpleNamespace(
        online_mxfp8=True,
        linear_format=lambda _name: "bfloat16",
        load_linear_group=lambda _names, *, row_ranges=None, temporary=False: torch.zeros((16, 32), dtype=torch.bfloat16),
        load_linear=lambda _name, *, columns=None, temporary=False: torch.zeros((32, 8), dtype=torch.bfloat16),
    )
    gu, down = qwen_moe._load_shared_projections(shared_loader, "p", (0, 8))
    assert gu.tag == "mxfp8" and down.tag == "mxfp8"
    assert quantized_calls == [("quantized", (16, 32)), ("quantized", (32, 8))]

    # 2. load_qsa_projections converts BF16 indexer.index_qk_proj when online_mxfp8=True.
    quantized_calls.clear()
    qsa_loader = object.__new__(QwenWeightLoader)
    qsa_loader.geometry = QWEN38_GEOMETRY
    qsa_loader.shard = TensorParallelShard(0, 1)
    qsa_loader.online_mxfp8 = True
    qsa_loader._sources = {}
    qsa_loader.linear_format = lambda _name: "bfloat16"
    qsa_loader.load_linear_group = lambda _names, *, row_ranges=None: "qkv"
    qsa_loader.load_linear = lambda name, *, columns=None, temporary=False: (
        torch.zeros((64, 32), dtype=torch.bfloat16) if "index_qk_proj" in name else "o_proj"
    )
    qsa_out = qsa_loader.load_qsa_projections("model.language_model.layers.3.self_attn")
    assert qsa_out["indexer.index_qk_proj"].tag == "mxfp8"
    assert quantized_calls == [("quantized", (64, 32))]


def test_prepared_resume_dispatches_bf16_none_and_quantized_lm_head(monkeypatch):
    from hyperflare_recipes.components import collectives as coll_mod
    from hyperflare_recipes.components import linear as linear_mod
    from hyperflare_recipes.recipes.qwen38 import decoder_state as ds
    from ignition.components import sampling as sampling_mod

    dispatched: list[str] = []

    monkeypatch.setattr(linear_mod, "UnquantizedProjection", lambda *a, **kw: dispatched.append("unquantized") or object())
    monkeypatch.setattr(linear_mod, "QuantizedProjection", lambda *a, **kw: dispatched.append("quantized") or object())
    monkeypatch.setattr(
        sampling_mod,
        "PreparedSampling",
        lambda *a, **kw: SimpleNamespace(prepare=lambda: None),
    )
    monkeypatch.setattr(coll_mod, "prepare_sampling_broadcast", lambda *a, **kw: None)
    monkeypatch.setattr(ds, "compile_kernel", lambda *a, **kw: SimpleNamespace(args=()))

    pool = SimpleNamespace(
        last_hidden=torch.zeros((4, 16), dtype=torch.bfloat16),
        layout=SimpleNamespace(geometry=SimpleNamespace(hidden_size=16)),
    )
    inputs = SimpleNamespace(
        row_slot_ids=torch.zeros(4, dtype=torch.int32),
        row_generations=torch.zeros(4, dtype=torch.int32),
        live_rows=torch.zeros(1, dtype=torch.int32),
        request_state_rows=torch.zeros(4, dtype=torch.int32),
        sample_enabled=torch.ones(4, dtype=torch.bool),
    )
    requests = SimpleNamespace(
        generation=torch.zeros(4, dtype=torch.int32),
        status=torch.zeros(4, dtype=torch.int32),
        error_code=torch.zeros(4, dtype=torch.int32),
        consumed_tokens=torch.zeros((4, 1), dtype=torch.int32),
        pending_token=torch.zeros(4, dtype=torch.int32),
        capacity=4,
        vocab_size=32,
    )
    sample_hidden = torch.zeros((4, 16), dtype=torch.bfloat16)
    logits = torch.zeros((4, 32), dtype=torch.float32)

    for weight in (None, torch.zeros((32, 16), dtype=torch.bfloat16), SimpleNamespace(weight="mxfp8")):
        ds.PreparedResume(
            inputs,
            requests,
            pool,
            sample_hidden,
            logits,
            weight,
            completion=object(),
            frame_index=torch.zeros(1, dtype=torch.int32),
            submission_sequence=torch.zeros(1, dtype=torch.int64),
            session=None,
            name="resume",
        )
    assert dispatched == ["unquantized", "unquantized", "quantized"]


def test_shared_mxfp8_lm_head_and_draft_head_export_declaration():
    from dataclasses import dataclass

    from ignition.preparation.rebuild_manifest import (
        declare_container_fields,
        declare_weights,
        rebuild_weights_metadata,
        weight_payload_declaration,
    )

    declare_container_fields("tests.FakeMXFP8Weight", ("values", "scale_rows", "scale_mma"))
    declare_container_fields("tests.FakeMXFP8LinearWeight", ("weight",))

    class FakeMXFP8Weight:
        def __init__(self):
            self.values = torch.zeros((64, 32), dtype=torch.uint8)
            self.scale_rows = torch.zeros((64, 1), dtype=torch.uint8)
            self.scale_mma = torch.zeros((1, 1, 1, 32, 4, 4), dtype=torch.uint8)

    FakeMXFP8Weight.__module__ = "tests"
    FakeMXFP8Weight.__qualname__ = "FakeMXFP8Weight"

    class FakeMXFP8LinearWeight:
        def __init__(self):
            self.weight = FakeMXFP8Weight()

    FakeMXFP8LinearWeight.__module__ = "tests"
    FakeMXFP8LinearWeight.__qualname__ = "FakeMXFP8LinearWeight"

    class FakeTree(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = torch.nn.Module()
            self.lm_head.weight = torch.nn.Parameter(
                torch.empty(0, dtype=torch.bfloat16, device="meta"), requires_grad=False
            )

    @dataclass
    class FakeModelWeights:
        tree: FakeTree
        lm_head: object

    shared_head = FakeMXFP8LinearWeight()
    weights = FakeModelWeights(tree=FakeTree(), lm_head=shared_head)
    draft_head = shared_head
    components = {"tree.lm_head": "head", "lm_head": "head", "draft_head": "head"}

    # Passing container names to aliases raises ValueError inside weight_payload_declaration.
    with pytest.raises(ValueError):
        weight_payload_declaration(
            declare_weights(
                {"weights": weights, "draft_head": draft_head},
                components=components,
                layers=(),
                aliases=(("draft_head", "weights.lm_head"),),
            )
        )

    # Omitting the duplicated draft_head root declares each MXFP8 leaf tensor once cleanly
    # while leaving the meta tree.lm_head placeholder omitted from payload views and cataloged cleanly.
    declared_draft_head = None if draft_head is weights.lm_head else draft_head
    declaration = declare_weights(
        {"weights": weights, "draft_head": declared_draft_head},
        components=components,
        layers=(),
    )
    payload = weight_payload_declaration(declaration)
    view_names = [v["name"] for v in payload["views"]]
    assert view_names == [
        "weights.lm_head.weight.values",
        "weights.lm_head.weight.scale_rows",
        "weights.lm_head.weight.scale_mma",
    ]
    catalog = rebuild_weights_metadata(declaration)
    assert "weights.tree.lm_head.weight" in catalog["unavailable"]
    assert [entry["name"] for entry in catalog["tensors"]] == view_names


def test_qwen38_online_mxfp8_scope_and_planner_weights_bytes():
    from dataclasses import replace

    from hyperflare_recipes.parameters import OnlineMXFP8Parameters
    from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY, QWEN38_GEOMETRY
    from hyperflare_recipes.recipes.qwen38.recipe import (
        QWEN4_35B_RECIPE,
        RECIPE,
    )
    from ignition.parameters import ParameterContext, ParameterScope

    assert RECIPE.parameters.online_mxfp8.supported_scopes == ("all", "draft")
    assert RECIPE.parameters.online_mxfp8.default_scope == "draft"
    assert RECIPE.parameters.online_mxfp8.inherit_draft_body_scopes == ("all", "draft")
    assert QWEN4_35B_RECIPE.parameters.online_mxfp8.supported_scopes == ("all", "draft")
    assert QWEN4_35B_RECIPE.parameters.online_mxfp8.default_scope == "draft"

    base_bytes = 25_000_000_000
    for recipe, geom in ((RECIPE, QWEN38_GEOMETRY), (QWEN4_35B_RECIPE, QWEN4_35B_GEOMETRY)):
        ctx = ParameterContext(recipe=recipe, checkpoint=recipe.checkpoints[0], world_size=1)
        router_pad_bytes = geom.num_hidden_layers * 15 * geom.hidden_size * 2
        plain = recipe.parameters
        assert plain.adjust_weights_bytes(base_bytes, ctx) == base_bytes + router_pad_bytes

        default_enabled = replace(
            plain,
            speculation=replace(plain.speculation, method="dflash2"),
            online_mxfp8=replace(plain.online_mxfp8, enabled=True),
        )
        assert default_enabled.online_mxfp8.effective_scope == "draft"
        assert default_enabled.adjust_weights_bytes(base_bytes, ctx) == base_bytes + router_pad_bytes
        draft_manifest = default_enabled.online_mxfp8.manifest_parameters(
            ParameterContext(recipe=recipe, root=default_enabled)
        )
        assert ("speculation.draft_body_quantization", ParameterScope.DRAFT_WEIGHT, "mxfp8") in draft_manifest

        draft_only = replace(
            plain,
            speculation=replace(plain.speculation, method="dflash2"),
            online_mxfp8=replace(plain.online_mxfp8, enabled=True, scope="draft"),
        )
        assert draft_only.adjust_weights_bytes(base_bytes, ctx) == base_bytes + router_pad_bytes
        assert (
            "speculation.draft_body_quantization",
            ParameterScope.DRAFT_WEIGHT,
            "mxfp8",
        ) in draft_only.online_mxfp8.manifest_parameters(
            ParameterContext(recipe=recipe, root=draft_only)
        )

        all_scope = replace(
            plain,
            speculation=replace(plain.speculation, method="dflash2"),
            online_mxfp8=replace(plain.online_mxfp8, enabled=True, scope="all"),
        )
        lm_head_saving = (geom.vocab_size * geom.hidden_size) * 15 // 16
        assert all_scope.adjust_weights_bytes(base_bytes, ctx) == base_bytes + router_pad_bytes - lm_head_saving
        assert (
            "speculation.draft_body_quantization",
            ParameterScope.DRAFT_WEIGHT,
            "mxfp8",
        ) in all_scope.online_mxfp8.manifest_parameters(
            ParameterContext(recipe=recipe, root=all_scope)
        )

    # Default inherit_draft_body_scopes=("all",) preserves narrow behavior for non-Qwen38 recipes (e.g. Kimi31).
    narrow = OnlineMXFP8Parameters(enabled=True, scope="kda-input", default_scope="kda-input", supported_scopes=("all", "kda-input"))
    narrow_root = SimpleNamespace(speculation=SimpleNamespace(method="dflash2"), draft_quantization=None)
    assert (
        "speculation.draft_body_quantization",
        ParameterScope.DRAFT_WEIGHT,
        "mxfp8",
    ) not in narrow.manifest_parameters(ParameterContext(root=narrow_root))


def test_prepared_moe_functional_uses_shared_router_gate_helper():
    moe = qwen_moe.PreparedQwenMoe.__new__(qwen_moe.PreparedQwenMoe)
    moe._packed_router_gate = True
    moe.num_experts = 4
    moe.concurrent_shared = None
    source = torch.ones((2, 8), dtype=torch.bfloat16)
    combined = torch.zeros((2, 20), dtype=torch.bfloat16)
    combined[:, 4] = 1.0
    moe.router_projection = lambda _x: combined
    moe.routing = lambda logits, **_kw: SimpleNamespace(
        ids=torch.zeros((2, 2), dtype=torch.int32), weights=torch.ones((2, 2)),
    )
    moe.shared = SimpleNamespace(
        project_mlp_runtime=lambda x: torch.ones_like(x),
        finish_runtime=lambda proj, gate, routed=None: proj * torch.sigmoid(gate) + (0 if routed is None else routed),
    )
    moe.experts = lambda x, _ids, _w, **_kw: torch.full_like(x, 2.0)

    out = moe._functional(source)
    expected = torch.ones_like(source) * torch.sigmoid(combined[:, 4:5]) + 2.0
    torch.testing.assert_close(out, expected)

    ids, weights, gate = moe.route_shard_runtime(source, include_shared_gate=True)
    torch.testing.assert_close(gate, combined[:, 4:5])
    assert ids.shape == (2, 2) and weights.shape == (2, 2)

    shared_no_gate = qwen_moe.PreparedSharedExpert.__new__(qwen_moe.PreparedSharedExpert)
    shared_no_gate.gate_projection = None
    with pytest.raises(RuntimeError, match="include_gate=True"):
        shared_no_gate.project_runtime(source)

    # Row-sharded A4 prefill reuses the packed router gate in local_shared_runtime without launching a second gate GEMM.
    seen_local = []
    moe.local_shared = SimpleNamespace(
        project_runtime=lambda _src: (_ for _ in ()).throw(AssertionError("unexpected duplicate gate projection")),
        project_mlp_runtime=lambda src: seen_local.append(("mlp", src.shape)) or (src + 1.0),
        finish_runtime=lambda proj, g: seen_local.append(("finish", g.shape)) or (proj * g),
    )
    local_out = moe.local_shared_runtime(source, gate=gate)
    assert seen_local == [("mlp", (2, 8)), ("finish", (2, 1))]
    torch.testing.assert_close(local_out, (source + 1.0) * gate)


def test_prepared_moe_validates_combined_router_logits_and_staged_tag():
    from dataclasses import replace

    from hyperflare_recipes.recipes.qwen38 import staged as qwen_staged

    num_experts, hidden, tokens = 256, 2048, 4
    source = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    router_and_gate = torch.zeros((num_experts + 16, hidden), dtype=torch.bfloat16)
    weights = qwen_moe.QwenMoeWeights(
        router=router_and_gate[:num_experts],
        experts=SimpleNamespace(num_experts=num_experts, hidden_size=hidden, intermediate_size=512),
        shared=qwen_moe.SharedExpertWeights(
            gate_up=torch.zeros((1024, hidden), dtype=torch.bfloat16),
            down=torch.zeros((hidden, 512), dtype=torch.bfloat16),
            gate=router_and_gate[num_experts:num_experts + 1],
        ),
        router_and_gate=router_and_gate,
    )
    base_scratch = qwen_moe.QwenMoeScratch.allocate(
        tokens, "cpu", intermediate=512, hidden_size=hidden, num_experts=num_experts, top_k=8,
    )
    for bad_combined in (
        torch.zeros((tokens, num_experts + 8), dtype=torch.bfloat16),
        torch.zeros((tokens, num_experts + 16), dtype=torch.float32),
        torch.zeros((tokens, num_experts + 17), dtype=torch.bfloat16)[:, :num_experts + 16],
    ):
        bad_scratch = replace(base_scratch, combined_router_logits=bad_combined)
        with pytest.raises(ValueError, match="combined_router_logits"):
            qwen_moe.PreparedQwenMoe(source, weights, session=None, name="m", scratch=bad_scratch)

    fake_moe_unpacked = SimpleNamespace(
        experts=SimpleNamespace(_is_tiered_routed_experts=False, reduces_into_shared=False, binding=None),
        concurrent_shared=None,
        _packed_router_gate=False,
    )
    fake_moe_packed = SimpleNamespace(
        experts=SimpleNamespace(_is_tiered_routed_experts=False, reduces_into_shared=False, binding=None),
        concurrent_shared=None,
        _packed_router_gate=True,
    )
    assert qwen_staged._moe_structural_tag(fake_moe_unpacked, None) != qwen_staged._moe_structural_tag(
        fake_moe_packed, None
    )


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA device and FLARE_RUN_CUDA_TESTS=1",
)
def test_launch_combine_norm_strided_shared_gate_matches_contiguous_cuda():
    from hyperflare_recipes.components import hyperconnection_combine as hc

    device = torch.device("cuda:0")
    torch.manual_seed(17)
    tokens, hidden, streams, num_experts = 16, 2048, 4, 256
    state = torch.randn((tokens, streams * hidden), dtype=torch.bfloat16, device=device)
    block = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device)
    shared_proj = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device)
    inj = torch.randn((tokens, streams), dtype=torch.bfloat16, device=device)
    gain = torch.randn((streams * hidden,), dtype=torch.float32, device=device)
    packed = torch.randn((tokens, num_experts + 16), dtype=torch.bfloat16, device=device)
    strided_gate = packed[:, num_experts:num_experts + 1]
    contig_gate = strided_gate.contiguous()
    assert not strided_gate.is_contiguous() and strided_gate.stride() == (num_experts + 16, 1)

    grid = (tokens * streams, 1, 1)
    options = {"EPS": 1e-6, "H": hidden, "S": streams, "EVICT_RES": False, "FUSE_MLP": True}
    comb_c, norm_c = hc.launch_combine_norm(
        state, block, inj, gain, grid=grid, options=options,
        shared_projected=shared_proj, shared_gate=contig_gate,
    )
    comb_s, norm_s = hc.launch_combine_norm(
        state, block, inj, gain, grid=grid, options=options,
        shared_projected=shared_proj, shared_gate=strided_gate,
    )
    torch.cuda.synchronize(device)
    torch.testing.assert_close(comb_s, comb_c, atol=0.0, rtol=0.0)
    torch.testing.assert_close(norm_s, norm_c, atol=0.0, rtol=0.0)
