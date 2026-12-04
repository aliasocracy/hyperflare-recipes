# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for GLM-5.3 serial async-RoCE MoE SM reservation."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.mhc import MHCScratch
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.recurrent import DeltaMetadata
from hyperflare_recipes.recipes.glm53 import decoder, stack
from hyperflare_recipes.recipes.glm53.weights import MoEWeights


class _FakeRoceRuntime:
    def __init__(self, *, world_size=4, pipe_blocks=4, use_private_attr=False, pipe_bytes=64 << 20):
        self.world_size = world_size
        if use_private_attr:
            self._pipe_blocks = pipe_blocks
        else:
            self.pipe_blocks = pipe_blocks
        self.pipe_bytes = pipe_bytes
        self.rank = 0
        self.should_reduce_scatter = lambda source: True
        self.should_gather_shards = lambda source: True


class _FakeArena:
    def __init__(self, overlap=True):
        self.overlap = overlap


@pytest.mark.parametrize(
    ("mode", "is_roce", "overlap", "cur_rs", "next_rs", "pipe_blocks", "use_private_attr", "expected_reserve"),
    [
        # Layer L is row-sharded, layer L+1 is also row-sharded -> reserves pipe_blocks SMs.
        pytest.param("prefill", True, True, True, True, 4, False, 4, id="rs-before-rs-roce"),
        # Layer L is row-sharded, layer L+1 is non-row-sharded (or L is final row-sharded layer)
        # -> conservatively keeps pipe_blocks SMs (never drops from 4 to 0).
        pytest.param("prefill", True, True, True, False, 4, False, 4, id="rs-before-non-rs-or-last"),
        # Layer L is non-row-sharded (e.g. MLA when only KDA is row-sharded) but layer L+1
        # starts an async RoCE weight gather during layer L MoE -> reserves pipe_blocks SMs.
        pytest.param("prefill", True, True, False, True, 4, False, 4, id="non-rs-before-rs-roce"),
        pytest.param("prefill", True, True, False, True, 8, False, 8, id="non-rs-before-rs-roce-pipe8"),
        pytest.param("prefill", True, True, False, True, 8, True, 8, id="non-rs-before-rs-roce-private-pipe8"),
        pytest.param("prefill", True, True, False, True, None, False, 4, id="non-rs-before-rs-roce-default"),
        # Neither layer L nor layer L+1 is row-sharded (including non-row-sharded final layer) -> 0.
        pytest.param("prefill", True, True, False, False, 4, False, 0, id="non-rs-before-non-rs-or-last"),
        # Standalone PreparedGlmLayer fallback (next_row_shard_attention=None) preserves current-layer check.
        pytest.param("prefill", True, True, True, None, 4, False, 4, id="standalone-fallback-rs"),
        pytest.param("prefill", True, True, False, None, 4, False, 0, id="standalone-fallback-non-rs"),
        # Non-overlap, decode, or non-RoCE runtime -> 0.
        pytest.param("prefill", True, False, False, True, 4, False, 0, id="no-overlap"),
        pytest.param("decode", True, True, False, True, 4, False, 0, id="decode"),
        pytest.param("prefill", False, True, False, True, 4, False, 0, id="non-roce"),
    ],
)
def test_glm53_serial_layer_reserves_sms_for_next_layer_async_roce(
    monkeypatch, mode, is_roce, overlap, cur_rs, next_rs, pipe_blocks, use_private_attr, expected_reserve,
):
    captured = {}

    class _StubOp:
        plan = None
        fused_addend = False

        def __init__(self, *args, **kwargs):
            pass

    class _StubGlmMoe(_StubOp):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            captured["reserve_sms"] = kwargs.get("reserve_sms")

    monkeypatch.setattr(decoder, "_install_mhc", lambda *args, **kwargs: None)
    monkeypatch.setattr(decoder, "PreparedMHC", _StubOp)
    monkeypatch.setattr(decoder, "PreparedGatherShards", _StubOp)
    monkeypatch.setattr(decoder, "PreparedReduceScatter", _StubOp)
    monkeypatch.setattr(decoder, "PreparedAllReduce", _StubOp)
    monkeypatch.setattr(decoder, "PreparedMHCPost", _StubOp)
    monkeypatch.setattr(decoder, "PreparedGlmMLA", _StubOp)
    monkeypatch.setattr(decoder, "PreparedGlmKDA", _StubOp)
    monkeypatch.setattr(decoder, "PreparedGlmMoe", _StubGlmMoe)
    monkeypatch.setattr(decoder, "_roce", lambda rt: isinstance(rt, _FakeRoceRuntime))
    monkeypatch.setattr(decoder.PreparedGlmLayer, "_init_row_shard_kda", lambda self, *a, **kw: None)

    rows = 256 if mode == "prefill" else 4
    tokens = rows * 4 if mode == "prefill" else rows
    hc_attn = MHCScratch.allocate(rows, 4096, "meta")
    hc_mlp = MHCScratch.allocate(rows, 4096, "meta")
    branch = SimpleNamespace(output=torch.empty((tokens, 4096), dtype=torch.bfloat16, device="meta"))
    layer_scratch = SimpleNamespace(
        attention_hc=hc_attn,
        mlp_hc=hc_mlp,
        attention=branch,
        mlp=branch,
        attention_output=torch.empty((rows, 4096), dtype=torch.bfloat16, device="meta"),
        mlp_output=torch.empty((rows, 4096), dtype=torch.bfloat16, device="meta"),
    )
    module = SimpleNamespace(
        block_type="linear_attention",
        attn_hc=SimpleNamespace(input_norm=SimpleNamespace(eps=1e-6), hc_eps=1e-6, hc_sinkhorn_iters=20),
        ffn_hc=SimpleNamespace(),
        input_layernorm=SimpleNamespace(variance_epsilon=1e-6),
        post_attention_layernorm=SimpleNamespace(variance_epsilon=1e-6),
        self_attn=SimpleNamespace(),
        mlp=SimpleNamespace(),
    )
    moe_weights = MoEWeights(router=None, correction=None, experts=None, shared=None)
    source = torch.empty((rows, 4, 4096), dtype=torch.bfloat16, device="meta")
    output = torch.empty((rows, 4, 4096), dtype=torch.bfloat16, device="meta")
    gathered = torch.empty((tokens, 4096), dtype=torch.bfloat16, device="meta") if mode == "prefill" else None
    runtime = (
        _FakeRoceRuntime(pipe_blocks=pipe_blocks, use_private_attr=use_private_attr)
        if is_roce
        else object()
    )

    decoder.PreparedGlmLayer(
        module, None, moe_weights, None, source, output, layer_scratch, None, None,
        mode=mode, runtime=runtime, coordinator=None, session=None, name="layer",
        workspace=_FakeArena(overlap=overlap), defer_post=True, gathered_input=gathered,
        pipelined=False,
        row_shard_attention=cur_rs,
        replicated_attention=object() if cur_rs else None,
        rank_index=object() if cur_rs else None,
        segment_eye=object() if cur_rs else None,
        kda_segment_pool=object() if cur_rs else None,
        kda_local_conv=object() if cur_rs else None,
        next_row_shard_attention=next_rs,
    )
    assert captured["reserve_sms"] == expected_reserve


@pytest.mark.parametrize(
    ("kda_fits", "has_context_records"),
    [
        pytest.param(True, False, id="kda-only"),
        pytest.param(False, True, id="mla-only"),
        pytest.param(True, True, id="both"),
    ],
)
def test_glm53_stack_passes_next_row_shard_attention_per_layer(
    monkeypatch, kda_fits, has_context_records,
):
    tokens = 4096
    world = 4
    runtime = _FakeRoceRuntime(world_size=world)

    monkeypatch.setattr(stack, "_roce", lambda rt: isinstance(rt, _FakeRoceRuntime))
    monkeypatch.setattr(stack, "row_shard_surfaces", lambda rt: isinstance(rt, _FakeRoceRuntime))
    monkeypatch.setattr(stack, "ScratchArena", _FakeArena)
    monkeypatch.setattr(stack.PreparedReduceScatter, "fits",
                        staticmethod(lambda rt, src, dst: isinstance(rt, _FakeRoceRuntime)))

    class _StubGather:
        @staticmethod
        def fits(rt, src, dst):
            if not isinstance(rt, _FakeRoceRuntime):
                return False
            # Distinguish KDA scan_sh gather (width 128) from residual/final gathers (width 4096).
            if src.ndim == 2 and src.shape[1] != 4096:
                return kda_fits
            return True

        def __init__(self, *args, **kwargs):
            pass

    class _StubWeightGather:
        async_roce = True

        def __init__(self, *args, **kwargs):
            pass

        def register_parallel(self, *args, **kwargs):
            pass

        def functional(self, *args, **kwargs):
            pass

    monkeypatch.setattr(stack, "PreparedGatherShards", _StubGather)
    monkeypatch.setattr(stack, "AttentionWeightGatherer", _StubWeightGather)
    monkeypatch.setattr(stack, "PreparedEmbedding", lambda *a, **kw: lambda **k: None)
    monkeypatch.setattr(stack, "PreparedVocabularyProjection", lambda *a, **kw: lambda x: x)
    monkeypatch.setattr(stack, "full_mla_template", lambda *a, **kw: object())
    monkeypatch.setattr(stack, "full_kda_template", lambda *a, **kw: object())
    monkeypatch.setattr(stack, "_attention_format_key", lambda *a, **kw: "fmt")
    monkeypatch.setattr(stack.RowShardExchangeScratch, "allocate",
                        classmethod(lambda cls, *a, **kw: SimpleNamespace(
                            scan_sh=torch.empty((1024, 128), dtype=torch.bfloat16),
                            scan_full=torch.empty((4096, 128), dtype=torch.bfloat16),
                            mla_scratch=None,
                            kda_scratch=SimpleNamespace(rows=lambda n: SimpleNamespace(output=torch.empty((n, 4096)))),
                            kda_rank_index=torch.zeros(1, dtype=torch.int32),
                            kda_segment_eye=torch.zeros(1),
                            kda_segment_pool=torch.zeros(1),
                            kda_local_conv=torch.zeros(1),
                        )))
    monkeypatch.setattr(stack.MLAScratch, "allocate_row_shard",
                        classmethod(lambda cls, *a, **kw: SimpleNamespace(output=torch.empty((1024, 4096)))))

    full = torch.empty((tokens, 4096), dtype=torch.bfloat16)
    hc = MHCScratch.allocate(tokens, 4096, "cpu")
    branch = SimpleNamespace(
        output=torch.empty_like(full),
        index=SimpleNamespace(page_table=torch.empty(1, 1)),
        slab=torch.empty((1, 1)),
        rows=lambda n: SimpleNamespace(output=full[:n]),
    )
    scratch = stack.DecoderScratch(
        embedding=full, residual=torch.empty_like(hc.residual),
        selected_residual=hc.residual[:1], hidden=full[:1], local_logits=None, logits=None,
        attention_hc=hc, mlp_hc=MHCScratch.allocate(tokens, 4096, "cpu"),
        kda=branch, mla=branch, dense=branch, moe=branch,
        attention_output=torch.empty_like(full), mlp_output=torch.empty_like(full),
    )
    block_types = ["indexed_attention" if i % 4 == 3 else "linear_attention" for i in range(45)]
    language = SimpleNamespace(
        layers=[SimpleNamespace(block_type=bt) for bt in block_types],
        embed_tokens=SimpleNamespace(weight=None),
        hc_head=lambda value: value[:, :, 0],
        norm=SimpleNamespace(weight=None, variance_epsilon=1e-6),
    )
    weights = SimpleNamespace(
        tree=SimpleNamespace(model=SimpleNamespace(language_model=language)),
        layers=[SimpleNamespace(attention={"input_proj": object()}, mlp=None, residual=None) for _ in block_types],
        head=None,
        shard=TensorParallelShard(0, world),
        replicated_attention=None,
    )
    recurrent = DeltaMetadata.allocate(1, torch.device("cpu"))
    recurrent.num_seqs.fill_(1)
    recurrent.num_tokens.fill_(tokens)
    recurrent.query_start_loc[1] = tokens
    metadata = SimpleNamespace(
        token_ids=torch.arange(tokens), sample_indices=torch.zeros(1, dtype=torch.int64),
        recurrent=recurrent, indexed=None,
    )
    context = (
        SimpleNamespace(records=object(), shards=SimpleNamespace(world=world), remote=True)
        if has_context_records else None
    )

    recorded = []

    class _RecordLayer:
        def __init__(self, module, *args, row_shard_attention=False, next_row_shard_attention=None, **kw):
            recorded.append((row_shard_attention, next_row_shard_attention))
            self.attention = SimpleNamespace()
            self.mlp_hc = SimpleNamespace()
            self.mlp = SimpleNamespace()

    monkeypatch.setattr(stack, "PreparedGlmLayer", _RecordLayer)
    stack.PreparedDecoder(
        weights, scratch, SimpleNamespace(layers=[None] * len(block_types)), metadata,
        mode="prefill", runtime=runtime, vocabulary_runtime=None, coordinator=None, session=None,
        workspace=_FakeArena(overlap=True), name="text", context=context,
        row_shard_prefill=True, row_shard_attention=True,
    )

    expected_cur = [
        (has_context_records and bt == "indexed_attention") or (kda_fits and bt != "indexed_attention")
        for bt in block_types
    ]
    expected_next = [*expected_cur[1:], False]
    assert [cur for cur, _ in recorded] == expected_cur
    assert [nxt for _, nxt in recorded] == expected_next
    # Explicitly verify cross-type boundary (layer 3 is MLA, layer 4 is KDA; layer 2 is KDA, layer 3 is MLA)
    # and final layer (index == n_layers - 1, where next_row_shard_attention is always False).
    if kda_fits and not has_context_records:
        assert recorded[3] == (False, True)
        assert recorded[-1] == (True, False)
    elif has_context_records and not kda_fits:
        assert recorded[2] == (False, True)
        assert recorded[-1] == (False, False)
    else:
        assert recorded[-1] == (True, False)


@pytest.mark.parametrize("mlp_quarters", [False, True], ids=["half-microbatch", "quarter-microbatch"])
@pytest.mark.parametrize(
    ("is_roce", "pipe_blocks", "expected_floor", "expected_moe_reserve"),
    [
        pytest.param(False, 4, 2, 8, id="pcie"),
        pytest.param(True, 10, 10, 10, id="roce-pipe10"),
    ],
)
def test_glm53_pipelined_layer_registers_collective_reserve_sms(
    monkeypatch, mlp_quarters, is_roce, pipe_blocks, expected_floor, expected_moe_reserve,
):
    from ignition.preparation.scratch import ScratchArena
    from hyperflare_recipes.components import collectives

    monkeypatch.setattr(ScratchArena, "auxiliary_stream", property(lambda self: SimpleNamespace(cuda_stream=1)))
    monkeypatch.setattr(collectives, "_roce", lambda rt: isinstance(rt, _FakeRoceRuntime))
    monkeypatch.setattr(decoder, "_roce", lambda rt: isinstance(rt, _FakeRoceRuntime))
    monkeypatch.setattr(decoder, "_install_mhc", lambda *args, **kwargs: None)

    def _build(*, force_moe_reserve=None):
        arena = ScratchArena("cpu")
        captured = {}

        class _StubOp:
            def __init__(self, *args, runtime=None, **kwargs):
                self.single = False
                self.runtime = runtime
                self.plan = SimpleNamespace(name=kwargs.get("name", "op"))
                self.plans = (self.plan,)

        class _StubGlmMoe(_StubOp):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                captured["reserve_sms"] = kwargs.get("reserve_sms")
                declared = kwargs.get("reserve_sms", 0) if force_moe_reserve is None else force_moe_reserve
                arena.register_cooperative_plan(self.plan, reserve_sms=declared)

        monkeypatch.setattr(decoder, "PreparedMHC", _StubOp)
        monkeypatch.setattr(decoder, "PreparedGatherShards", _StubOp)
        monkeypatch.setattr(decoder, "PreparedReduceScatter", _StubOp)
        monkeypatch.setattr(decoder, "PreparedAllReduce", _StubOp)
        monkeypatch.setattr(decoder, "PreparedMHCPost", _StubOp)
        monkeypatch.setattr(decoder, "PreparedGlmMLA", _StubOp)
        monkeypatch.setattr(decoder, "PreparedGlmKDA", _StubOp)
        monkeypatch.setattr(decoder, "PreparedGlmMoe", _StubGlmMoe)

        q_rows = 64
        half_tokens = 256
        mlp_tokens = 128 if mlp_quarters else half_tokens
        hc_attn = MHCScratch.allocate(q_rows, 4096, "meta")
        hc_mlp = MHCScratch.allocate(q_rows, 4096, "meta")
        layer_scratch = SimpleNamespace(
            attention_hc=hc_attn,
            mlp_hc=hc_mlp,
            attention=SimpleNamespace(output=torch.empty((half_tokens, 4096), dtype=torch.bfloat16, device="meta")),
            mlp=SimpleNamespace(output=torch.empty((mlp_tokens, 4096), dtype=torch.bfloat16, device="meta")),
            attention_output=torch.empty((q_rows, 4096), dtype=torch.bfloat16, device="meta"),
            mlp_output=torch.empty((q_rows, 4096), dtype=torch.bfloat16, device="meta"),
        )
        module = SimpleNamespace(
            block_type="linear_attention",
            attn_hc=SimpleNamespace(input_norm=SimpleNamespace(eps=1e-6), hc_eps=1e-6, hc_sinkhorn_iters=20),
            ffn_hc=SimpleNamespace(),
            input_layernorm=SimpleNamespace(variance_epsilon=1e-6),
            post_attention_layernorm=SimpleNamespace(variance_epsilon=1e-6),
            self_attn=SimpleNamespace(),
            mlp=SimpleNamespace(),
        )
        moe_weights = MoEWeights(router=None, correction=None, experts=None, shared=None)
        source = torch.empty((q_rows, 4, 4096), dtype=torch.bfloat16, device="meta")
        output = torch.empty((q_rows, 4, 4096), dtype=torch.bfloat16, device="meta")
        gathered = torch.empty((half_tokens, 4096), dtype=torch.bfloat16, device="meta")
        gathered_mlp = torch.empty((mlp_tokens, 4096), dtype=torch.bfloat16, device="meta") if mlp_quarters else None
        row_shard_buffers = (
            SimpleNamespace(attn_norm=torch.empty((q_rows * 2, 4096), dtype=torch.bfloat16, device="meta"))
            if mlp_quarters
            else None
        )
        runtime = _FakeRoceRuntime(pipe_blocks=pipe_blocks) if is_roce else object()
        decoder.PreparedGlmLayer(
            module, None, moe_weights, None, source, output, layer_scratch, None, None,
            mode="prefill", runtime=runtime, coordinator=None, session=None, name="layer",
            workspace=arena, defer_post=True, gathered_input=gathered,
            pipelined=True, row_shard_attention=False,
            row_shard_buffers=row_shard_buffers,
            mlp_quarters=mlp_quarters, gathered_mlp=gathered_mlp,
        )
        return arena, captured

    arena, captured = _build()
    assert captured["reserve_sms"] == expected_moe_reserve
    assert arena.reserve_sms_floor == expected_floor

    # Under-reserved cooperative MoE must fail closed when pipelined collectives register parallel.
    with pytest.raises(ValueError, match=f"requires at least {expected_floor} reserved SMs"):
        _build(force_moe_reserve=0)
