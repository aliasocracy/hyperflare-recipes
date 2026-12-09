# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Candidate-arena views created in prepare_call must not pin backing across trim()."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import torch
from b12x._lib.scratch import ScratchBufferSpec
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession
from torch.multiprocessing.reductions import StorageWeakRef


def _specs(nbytes: int) -> tuple[ScratchBufferSpec, ...]:
    return (
        ScratchBufferSpec(
            name="workspace",
            shape=(nbytes,),
            dtype=torch.uint8,
            device=torch.device("cpu"),
        ),
    )


def _recording_session(arena: ScratchArena) -> RecordedPreparationSession:
    session = RecordedPreparationSession.__new__(RecordedPreparationSession)
    session._recorded_requests = {}
    session._finalizers = []
    session._scratch_arena = arena
    session._coordinator = None
    session._tune_status = "collecting"
    tid = threading.get_ident()
    session._preparation_thread = tid
    session._thread = tid
    session.state = "OPEN"
    return session


def _assert_trim_releases_candidate_before_allocating_selection(
    monkeypatch,
    arena: ScratchArena,
    *,
    selected_bytes: int,
) -> None:
    candidate_ref = StorageWeakRef(arena.tensor.untyped_storage())
    original_empty = torch.empty
    expired_before_selected_alloc = []

    def inspect_empty(size, **kwargs):
        if size == selected_bytes:
            expired_before_selected_alloc.append(candidate_ref.expired())
        return original_empty(size, **kwargs)

    monkeypatch.setattr(torch, "empty", inspect_empty)
    arena.trim(selected_bytes)
    assert expired_before_selected_alloc == [True]
    assert arena.nbytes == selected_bytes
    assert arena.tensor.untyped_storage().nbytes() == selected_bytes


def test_routed_experts_prepare_call_does_not_pin_candidate_arena(monkeypatch):
    from hyperflare_recipes.components import moe

    arena = ScratchArena("cpu")
    session = _recording_session(arena)
    source = torch.zeros((4, 32), dtype=torch.bfloat16)
    ids = torch.zeros((4, 4), dtype=torch.int32)
    weights = torch.ones((4, 4), dtype=torch.float32)
    output = torch.zeros_like(source)
    planes = {
        name: torch.zeros(16, dtype=torch.uint8)
        for name in (
            "w1_fp4",
            "w2_fp4",
            "w1_blockscale",
            "w2_blockscale",
            "w1_alphas",
            "w2_alphas",
            "a1_gscale",
            "a2_gscale",
        )
    }
    experts = SimpleNamespace(
        num_experts=16,
        hidden_size=32,
        has_csf_blocks=False,
        plan=SimpleNamespace(activation=SimpleNamespace(outer_scale="tensor")),
        **planes,
        representation=None,
        nvfp4_csf=None,
        _impl=SimpleNamespace(**planes, representation=None, nvfp4_csf=None),
    )

    plan = SimpleNamespace(
        scratch_specs=lambda: _specs(1024),
        request=lambda **kwargs: SimpleNamespace(retain_benchmark_call=False, **kwargs),
    )
    monkeypatch.setattr(moe.fused_moe, "materialize_scale_templates", lambda _e: None)
    monkeypatch.setattr(moe.fused_moe, "plan_execution", lambda **kwargs: plan)
    monkeypatch.setattr(moe.fused_moe, "bind", lambda _plan, **kwargs: SimpleNamespace(**kwargs))

    operator = moe.PreparedRoutedExperts(
        source,
        experts,
        ids,
        weights,
        output,
        session=session,
        name="layer0.experts",
        workspace=arena,
    )
    arena.reserve(4096)
    state = SimpleNamespace(
        scratch=SimpleNamespace(scratch_specs=lambda: _specs(4096)),
        bind=lambda **kwargs: SimpleNamespace(**kwargs),
        run=lambda _binding: None,
    )
    call = session._recorded_requests["layer0.experts"].prepare_call(state)
    published_owners = tuple(call.owners)
    del call, state

    assert published_owners == (arena,)
    _assert_trim_releases_candidate_before_allocating_selection(
        monkeypatch, arena, selected_bytes=1024
    )
    assert operator.scratch is None
    arena.freeze()
    arena.finalize()
    assert operator.scratch is not None
    assert operator.scratch.data_ptr() == arena.tensor.data_ptr()
    assert operator.scratch.untyped_storage().nbytes() == 1024


def test_sm103_routed_experts_prepare_call_does_not_pin_candidate_arena(monkeypatch):
    from hyperflare_recipes.components import moe_sm103

    arena = ScratchArena("cpu")
    session = _recording_session(arena)
    source = torch.zeros((4, 32), dtype=torch.bfloat16)
    ids = torch.zeros((4, 4), dtype=torch.int32)
    weights = torch.ones((4, 4), dtype=torch.float32)
    output = torch.zeros_like(source)
    experts = SimpleNamespace(hidden_size=32, num_experts=16)

    plan = SimpleNamespace(
        component_id="test.sm103_moe",
        memory_requirements=lambda: SimpleNamespace(scratch=_specs(4096)),
        scratch_specs=lambda: _specs(1024),
        request=lambda **kwargs: SimpleNamespace(retain_benchmark_call=False, **kwargs),
    )
    monkeypatch.setattr(moe_sm103, "plan_routed_experts", lambda *args, **kwargs: plan)
    monkeypatch.setattr(
        moe_sm103,
        "_bind",
        lambda _plan, _state, _a, _ids, _w, _out, scratch: SimpleNamespace(
            scratch=scratch, run=lambda: None
        ),
    )
    monkeypatch.setattr(moe_sm103, "require_prepared", lambda *args, **kwargs: SimpleNamespace())

    operator = moe_sm103.Sm103RoutedExperts(
        source,
        experts,
        ids,
        weights,
        output,
        session=session,
        name="layer0.sm103_experts",
        workspace=arena,
    )
    arena.reserve(4096)
    state = SimpleNamespace()
    call = session._recorded_requests["layer0.sm103_experts"].prepare_call(state)
    published_owners = tuple(call.owners)
    del call, state

    assert published_owners == (arena,)
    _assert_trim_releases_candidate_before_allocating_selection(
        monkeypatch, arena, selected_bytes=1024
    )
    assert operator.scratch is None
    arena.freeze()
    arena.finalize()
    assert operator.scratch is not None
    assert operator.scratch.data_ptr() == arena.tensor.data_ptr()
    assert operator.scratch.untyped_storage().nbytes() == 1024


def test_qwen38_attention_prepare_does_not_pin_candidate_arena(monkeypatch):
    from hyperflare_recipes.recipes.qwen38 import attention as qwen_attn

    arena = ScratchArena("cpu", overlap=False)
    session = _recording_session(arena)
    rows, batch, context, drafts = 4, 2, 256, 3
    state = qwen_attn.QSAState.allocate(pages=1, slots=batch + 1, device="cpu", draft_tokens=drafts, kv_heads=1)
    metadata = qwen_attn.QSAMetadata.allocate(tokens=rows, batch=batch, context=context, device="cpu")
    scratch = qwen_attn.QSAScratch.allocate(rows, "cpu", world_size=2)
    source = torch.zeros((rows, 2560), dtype=torch.bfloat16)
    norm = SimpleNamespace(weight=torch.zeros(128))
    qk_norm = torch.nn.RMSNorm(256, eps=1e-6)
    module = SimpleNamespace(
        config=SimpleNamespace(rms_norm_eps=1e-6),
        q_norm=qk_norm,
        k_norm=qk_norm,
        indexer=SimpleNamespace(q_layernorm=norm, k_layernorm=norm),
    )
    weights = {
        "qkv_proj": torch.zeros((scratch.projected_qkv.shape[1], 2560), dtype=torch.bfloat16),
        "indexer.index_qk_proj": torch.zeros((640, 2560), dtype=torch.bfloat16),
        "o_proj": torch.zeros((2560, scratch.gated.shape[1]), dtype=torch.bfloat16),
    }
    rotary = qwen_attn.RotaryTables(
        torch.ones((context, 32)),
        torch.zeros((context, 32)),
        torch.zeros((32,), dtype=torch.int64),
    )
    qsa_plan = SimpleNamespace(
        query=SimpleNamespace(max_speculative_tokens=drafts),
        scratch_specs=lambda: _specs(1024),
        request=lambda **kwargs: SimpleNamespace(retain_benchmark_call=False, **kwargs),
    )
    writer_plan = SimpleNamespace(
        request=lambda **kwargs: SimpleNamespace(retain_benchmark_call=False, **kwargs),
    )
    monkeypatch.setattr(qwen_attn, "UnquantizedProjection", lambda *a, **kw: SimpleNamespace(plan=None))
    monkeypatch.setattr(qwen_attn.qsa, "Caps", lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(qwen_attn.qsa, "invocation_from_tensors", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(qwen_attn.qsa, "plan", lambda *a, **kw: qsa_plan)
    monkeypatch.setattr(qwen_attn.qsa, "bind", lambda _plan, **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(qwen_attn.paged_kv_write, "Caps", lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(qwen_attn.paged_kv_write, "plan", lambda *a, **kw: writer_plan)

    operator = qwen_attn.PreparedAttention(
        module,
        weights,
        source,
        scratch,
        state,
        metadata,
        rotary,
        session=session,
        name="decode.layer0.attn",
        draft_tokens=drafts,
        workspace=arena,
        max_cache_pages=64,
    )
    arena.reserve(4096)
    materialized = SimpleNamespace(
        scratch_specs=lambda: _specs(4096),
        bind_for_preparation=lambda **kwargs: SimpleNamespace(**kwargs),
        run_for_preparation=lambda _binding, **kwargs: None,
    )
    call = session._recorded_requests["decode.layer0.attn.qsa"].prepare_call(materialized)
    published_owners = tuple(call.owners)
    del call, materialized

    assert published_owners == (arena,)
    _assert_trim_releases_candidate_before_allocating_selection(
        monkeypatch, arena, selected_bytes=1024
    )
    assert operator.workspace is arena
    arena.freeze()
    arena.finalize()
    assert operator.workspace.data_ptr() == arena.tensor.data_ptr()
    assert operator.workspace.untyped_storage().nbytes() == 1024


def test_qwen38_sharded_qsa_prepare_select_does_not_pin_candidate_arena(monkeypatch):
    from hyperflare_recipes.recipes.qwen38 import attention as qwen_attn
    from hyperflare_recipes.recipes.qwen38 import qsa_sharded

    arena = ScratchArena("cpu", overlap=False)
    session = _recording_session(arena)
    rows, batch, context, drafts = 64, 2, 256, 3
    state = qwen_attn.QSAState.allocate(pages=1, slots=batch + 1, device="cpu", draft_tokens=drafts, kv_heads=1)
    metadata = qwen_attn.QSAMetadata.allocate(tokens=rows, batch=batch, context=context, device="cpu")
    scratch = qwen_attn.QSAScratch.allocate(rows, "cpu", world_size=2)
    fake_attention = SimpleNamespace(
        tokens=rows,
        q_heads=16,
        kv_heads=1,
        scratch=scratch,
        plan=SimpleNamespace(query=SimpleNamespace(max_speculative_tokens=drafts)),
        sparse=None,
        metadata=metadata,
        state=state,
        cache_page_capacity=64,
        module=SimpleNamespace(config=SimpleNamespace(rms_norm_eps=1e-6)),
        index_query=scratch.projected_index[:, :512].view(rows, 4, 128),
        index_key=scratch.projected_index[:, 512:],
        binding_kwargs={
            "index_q_norm_weight": torch.zeros(128),
            "index_k_norm_weight": torch.zeros(128),
            "rope_cos": torch.ones((context, 32)),
            "rope_sin": torch.zeros((context, 32)),
            "k_descale": torch.ones(1),
            "v_descale": torch.ones(1),
        },
    )
    select_plan = SimpleNamespace(
        scratch_specs=lambda: _specs(1024),
        request=lambda **kwargs: SimpleNamespace(retain_benchmark_call=False, **kwargs),
    )
    monkeypatch.setattr(qsa_sharded, "sharded_score_workspace_bytes", lambda *a, **kw: 1024)
    monkeypatch.setattr(qsa_sharded.qsa, "Caps", lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(qsa_sharded.qsa, "QsaConfig", lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(qsa_sharded.qsa, "invocation_from_tensors", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(qsa_sharded.qsa, "plan", lambda *a, **kw: select_plan)
    monkeypatch.setattr(qsa_sharded.qsa, "bind", lambda _plan, **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(qsa_sharded, "PreparedAllGather", lambda *a, **kw: SimpleNamespace())

    operator = qsa_sharded.PreparedShardedQSA(
        fake_attention,
        mode="row",
        rank=0,
        world_size=2,
        session=session,
        coordinator=None,
        gather_runtime=object(),
        workspace=arena,
        name="prefill.layer0.sharded_qsa",
    )
    arena.reserve(4096)
    materialized = SimpleNamespace(
        scratch_specs=lambda: _specs(4096),
        bind_for_preparation=lambda **kwargs: SimpleNamespace(**kwargs),
        run_for_preparation=lambda _binding, **kwargs: None,
    )
    call = session._recorded_requests["prefill.layer0.sharded_qsa.select_shard"].prepare_call(
        materialized
    )
    published_owners = tuple(call.owners)
    del call, materialized

    assert published_owners == (arena,)
    _assert_trim_releases_candidate_before_allocating_selection(
        monkeypatch, arena, selected_bytes=1024
    )
    assert operator.select_workspace is arena
    arena.freeze()
    arena.finalize()
    assert operator.select_workspace.data_ptr() == arena.tensor.data_ptr()
    assert operator.select_workspace.untyped_storage().nbytes() == 1024
