# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, residency, staging, interpreter-parity, and SM103 cubin spill tests for Inkling-2 Parallax."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace

from google.protobuf.json_format import ParseDict
import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from hyperflare_recipes.components.causal_convolution import (
    PreparedBatchedCausalConvCommit,
    PreparedCausalConvolution,
    _commit as _conv_commit,
    _forward as _conv_forward,
    _forward_and_commit_decode as _conv_forward_decode,
)
from hyperflare_recipes.components.inkling2_sm103_attention import (
    PAGE_TOKENS_SM103,
    _clip_norm_write_kv_kernel,
    _fused_kv_conv_clip_write_kernel,
    _gate_sink_kernel,
    _log_scaling_tau_kernel,
    _qr_clip_shear_kernel,
    _qr_clip_shear_loop_kernel,
    _rel_decode_combine_kernel,
    _retain_local_kv_bf16_kernel,
    _rotated_ring_kernel,
    _stage_local_kv_bf16_kernel,
    _write_kv_interleaved_kernel,
    fused_kv_conv_clip_write,
    plan_decode_splits,
    qr_clip_and_shear,
    sm103_tml_fa4_prefill_attention,
)
from hyperflare_recipes.recipes.inkling2.config import ModelConfig
from hyperflare_recipes.recipes.inkling2.decoder import ResidualState
from hyperflare_recipes.recipes.inkling2.residual import (
    PreparedResidualMix,
    _mixture,
    _mixture_norm,
    _mixture_norm_split,
)
from hyperflare_recipes.recipes.inkling2_parallax.bootstrap import (
    ParallaxPreparationConfig,
    build_parallax_graph_signatures,
    create_parallax_prefill_stager,
    terminal_prefill_capacities,
)
from hyperflare_recipes.recipes.inkling2_parallax.contract import prepare as prepare_contract
from hyperflare_recipes.recipes.inkling2_parallax.decoder import (
    PreparedParallaxDecoder,
    PreparedParallaxLayer,
)
from hyperflare_recipes.recipes.inkling2_parallax.pool import (
    PAGE_TOKENS,
    RankGeometry,
    continuation_layout,
    page_specs,
)
from hyperflare_recipes.recipes.inkling2_parallax.sm103_blocks import (
    _bf16_linear,
    _bias_corrected_logits_kernel,
    _dspark_block8_merge_kernel,
    _pack_state_and_embed_kernel,
    _recurrent_gate_sum3_kernel,
    _softcap_mask_logits_inplace_kernel,
    _stage_draft_window_interleaved_kernel,
    allocate_sm103_decoder_scratch,
)
from hyperflare_recipes.recipes.inkling2_parallax.weights import (
    Inkling2ParallaxConfig,
    maybe_exact_bf16_router,
    select_initial_hbm_experts,
)
from ignition.components.capacity import prefill_capacities
from ignition.direct.scheduler import Layout
from ignition.preparation import runtime_core_pb2 as p
from scripts.inkling2.export_inkling2_parallax import build_parser as build_export_parser


FIXTURE_CONFIG = Path(__file__).parent / "fixtures" / "inkling2_small_nvfp4_config.json"
SNAPSHOT_PATH = Path("/data/checkpoints/Inkling-2-Small-NVFP4-CSF")


def _load_small_config() -> ModelConfig:
    return ModelConfig.from_dict(json.loads(FIXTURE_CONFIG.read_text()))


def _cpu_pool_stub(model: ModelConfig, *, drafting: bool = True):
    geometry = RankGeometry.of(model.text)
    draft = model.draft if drafting else None
    layout = continuation_layout(model.text, geometry, draft)
    pages = {
        name: torch.empty((2, shape[0]), dtype=torch.uint8, device="cpu")
        for name, shape in page_specs(model.text, geometry, draft)
    }
    return SimpleNamespace(layout=layout, pages=pages)


def test_parallax_config_defaults_and_export_cli():
    parallax_cfg = Inkling2ParallaxConfig()
    assert parallax_cfg.hbm_active_slots == 230
    assert parallax_cfg.spare_slots == 2
    assert parallax_cfg.hbm_slots == 232
    assert parallax_cfg.full_hbm_layers == ()
    assert parallax_cfg.pre_expanded_hbm_scales is True
    assert parallax_cfg.pre_expanded_host_scales is True
    assert parallax_cfg.max_score_multiplier == 0
    assert parallax_cfg.predictor_config().max_score_multiplier == 0
    assert parallax_cfg.predictor_config(max_enqueues=0).max_score_multiplier == 0

    cfg = ParallaxPreparationConfig()
    assert cfg.prefill_chunk_size == 24576
    assert cfg.prefill_stage_mode == "selective"
    assert cfg.prefill_stage_min_tokens == 128
    assert cfg.prefill_stage_min_cold == 8
    assert cfg.selective_stage_min_tokens == 128
    assert cfg.hbm_active_slots == 230
    assert cfg.spare_slots == 2
    assert cfg.full_hbm_layers == ()
    assert cfg.pre_expanded_hbm_scales is True
    assert cfg.parallax.hbm_slots == 232
    assert cfg.max_active == 16
    assert cfg.speculative_token_capacity == 128
    assert cfg.speculative_graph_budget == 32
    assert cfg.draft_head_quantization == "mxfp8"
    assert cfg.markov_head_quantization == "nvfp4"
    assert cfg.worker_sm_count == 8
    assert cfg.drafting is True

    with pytest.raises(ValueError, match="prefill_stage_mode"):
        ParallaxPreparationConfig(prefill_stage_mode="invalid")

    parser = build_export_parser()
    defaults = parser.parse_args([])
    assert defaults.hbm_active_slots == 230
    assert defaults.spare_slots == 2
    assert defaults.full_hbm_layers == ""
    assert defaults.pre_expanded_hbm_scales is True
    assert defaults.graph_budget == 32
    assert defaults.token_capacity == 128
    assert defaults.draft_head_quant == "mxfp8"
    assert defaults.markov_head_quant == "nvfp4"
    assert defaults.selective_stage_min_tokens == 128
    assert defaults.prefill_stage_mode == "selective"
    assert defaults.prefill_chunk == 24576
    assert defaults.max_active == 16

    for mode in ("selective", "pingpong", "off"):
        parsed = parser.parse_args(["--prefill-stage-mode", mode])
        assert parsed.prefill_stage_mode == mode

    sigs = build_parallax_graph_signatures(cfg, draft_window=1024, has_terminal_op=True)
    for b in (1, 2, 4, 8, 16):
        assert f"speculative{b}x1" in sigs
        assert sigs[f"speculative{b}x1"].draft_tokens == 0
        assert sigs[f"speculative{b}x1"].confidence_width == 0
    for p in range(2, 9):
        name = f"packed-speculative1x{p}-drafts{p - 1}-tokens{p}"
        assert name in sigs
        assert sigs[name].packed_token_capacity == p
        assert sigs[name].draft_tokens == p - 1
        assert sigs[name].confidence_width == p - 1
        assert "speculative_prefix_limits" in sigs[name].inputs
        assert "query_lengths" not in sigs[name].inputs
    assert "packed-speculative4x4-drafts3-tokens8" in sigs
    assert "packed-speculative4x4-drafts3-tokens12" in sigs
    assert "packed-speculative4x4-drafts3-tokens16" in sigs
    assert "packed-speculative8x4-drafts3-tokens12" in sigs
    assert "packed-speculative8x4-drafts3-tokens16" in sigs
    assert "packed-speculative8x4-drafts3-tokens20" not in sigs
    assert "packed-speculative16x2-drafts1-tokens20" not in sigs
    assert "packed-speculative16x2-drafts1-tokens24" not in sigs
    assert "speculative16x8-tokens128" not in sigs
    assert cfg.decode_tokens == 16
    assert cfg.decode_samples == 32


def test_select_initial_hbm_experts_and_checkpoint_correction_bias(monkeypatch):
    import hyperflare_recipes.recipes.inkling2_parallax.weights as weights_mod

    # Fallback without correction_bias preserves range(hbm_active_slots).
    assert select_initial_hbm_experts(384, 265, None) == tuple(range(265))

    # Suppressed low-numbered experts [0..119) vs hot experts [119..384).
    suppressed_low = torch.cat([
        torch.full((119,), -0.58, dtype=torch.float32),
        torch.linspace(-0.05, 0.15, steps=265, dtype=torch.float32),
    ])
    assert select_initial_hbm_experts(384, 265, suppressed_low) == tuple(range(119, 384))

    # Shuffled non-monotonic bias matches sorted topk(265).
    gen = torch.Generator().manual_seed(42)
    perm = torch.randperm(384, generator=gen)
    shuffled_bias = torch.linspace(-0.6, 0.2, steps=384, dtype=torch.float32)[perm]
    selected = select_initial_hbm_experts(384, 265, shuffled_bias)
    expected = tuple(sorted(int(i) for i in torch.topk(shuffled_bias, 265, largest=True).indices.tolist()))
    assert selected == expected
    cold_ids = sorted(set(range(384)) - set(selected))
    assert float(shuffled_bias[list(selected)].min()) > float(shuffled_bias[cold_ids].max())

    with pytest.raises(ValueError, match="hbm_active_slots"):
        select_initial_hbm_experts(384, 0, shuffled_bias)
    with pytest.raises(ValueError, match="correction_bias shape"):
        select_initial_hbm_experts(384, 265, torch.zeros(128))

    # Verify load_inkling2_parallax_weights passes correction_bias into load_inkling2_parallax_layer_experts.
    captured_biases: list[torch.Tensor] = []
    fake_bias = shuffled_bias.clone()

    class _FakeReader:
        def __init__(self, snapshot):
            self.snapshot = snapshot

        def tensor(self, name: str) -> torch.Tensor:
            if name.endswith(".mlp.gate.e_score_correction_bias"):
                return fake_bias
            if name.endswith(".mlp.gate.weight"):
                return torch.zeros((384, 16), dtype=torch.bfloat16)
            if name.endswith(".rel_logits_proj.proj"):
                return torch.zeros((16, 64), dtype=torch.bfloat16)
            if name.endswith(".query"):
                return torch.zeros((16,), dtype=torch.float32)
            if "embed_tokens" in name or "lm_head" in name:
                return torch.zeros((128, 16), dtype=torch.bfloat16)
            return torch.zeros((16, 16), dtype=torch.bfloat16)

        def close(self):
            pass

    fake_text = SimpleNamespace(
        layers=1, hidden=16, intermediate=32, vocabulary=128, heads=2, kv_heads=1,
        head_dim=8, convolution_width=4, experts=384, local=lambda idx: True,
    )
    monkeypatch.setattr(weights_mod.ModelConfig, "load", lambda snap: SimpleNamespace(text=fake_text))
    monkeypatch.setattr(weights_mod, "_trtllm_row_permutations", lambda h, i: (None, None, None, None))
    monkeypatch.setattr(weights_mod, "_ShardReader", _FakeReader)
    monkeypatch.setattr(weights_mod, "allocated_tensor_bytes", lambda dev: 0)
    monkeypatch.setattr(weights_mod, "Columns", SimpleNamespace(of=lambda *a, **kw: None))
    monkeypatch.setattr(weights_mod, "fuse_projections", lambda placed, cols, local: ())
    monkeypatch.setattr(weights_mod, "shift_rel_proj", lambda rel, is_local: rel)

    def _fake_load_layer_experts(*, correction_bias=None, **kw):
        assert correction_bias is not None
        captured_biases.append(correction_bias.clone())
        return SimpleNamespace(csf_row_bytes=256)

    monkeypatch.setattr(weights_mod, "load_inkling2_parallax_layer_experts", _fake_load_layer_experts)
    loaded = weights_mod.load_inkling2_parallax_weights(
        Path("."),
        torch.device("cpu"),
        parallax=Inkling2ParallaxConfig(
            full_hbm_layers=(),
            mxfp8_attention=False,
            mxfp8_lm_head=False,
            host_embed_tokens=False,
        ),
        storage=None,
        drafting=False,
        vision=False,
        decoder_layers=1,
    )
    assert len(captured_biases) == 1
    assert torch.equal(captured_biases[0], fake_bias)
    assert torch.equal(loaded.layers[0].correction, fake_bias)

    if (SNAPSHOT_PATH / "model.safetensors.index.json").is_file():
        from safetensors import safe_open

        index = json.loads((SNAPSHOT_PATH / "model.safetensors.index.json").read_text())
        key = "model.language_model.layers.0.mlp.gate.e_score_correction_bias"
        with safe_open(str(SNAPSHOT_PATH / index["weight_map"][key]), framework="pt", device="cpu") as handle:
            ckpt_bias = handle.get_tensor(key).float()
        ckpt_hot = select_initial_hbm_experts(384, 265, ckpt_bias)
        ckpt_cold = sorted(set(range(384)) - set(ckpt_hot))
        assert len(ckpt_hot) == 265
        assert sum(e >= 264 for e in ckpt_hot) > 0
        assert float(ckpt_bias[list(ckpt_hot)].min()) >= float(ckpt_bias[ckpt_cold].max())


def test_prefill_stage_modes_selective_pingpong_and_off(monkeypatch):
    import hyperflare_recipes.recipes.inkling2_parallax.decoder as pdec

    recorded_stagers: list[dict] = []

    class _FakeStager:
        def __init__(self, **kwargs):
            recorded_stagers.append(kwargs)
            self.num_buffers = kwargs["num_buffers"]
            self.max_staged_rows = kwargs["max_staged_rows"]
            self.events: list[tuple] = []

        def start(self, queue_header, moe_layer_idx, *, buf_idx=0, min_cold=8):
            del queue_header
            self.events.append(("start", moe_layer_idx, buf_idx, min_cold))

        def wait(self, queue_header, *, buf_idx=0):
            del queue_header
            self.events.append(("wait", buf_idx))

    cfg_sel = ParallaxPreparationConfig(prefill_stage_mode="selective")
    stager_sel = create_parallax_prefill_stager(
        cfg_sel, num_experts=384, hidden_size=4608, intermediate_size=1536,
        max_csf_row_bytes=2048, device=torch.device("cpu"), stager_cls=_FakeStager,
    )
    assert stager_sel is not None
    assert stager_sel.num_buffers == 1
    assert stager_sel.max_staged_rows == 384 - 230 + 4  # 158

    cfg_pp = ParallaxPreparationConfig(prefill_stage_mode="pingpong")
    stager_pp = create_parallax_prefill_stager(
        cfg_pp, num_experts=384, hidden_size=4608, intermediate_size=1536,
        max_csf_row_bytes=2048, device=torch.device("cpu"), stager_cls=_FakeStager,
    )
    assert stager_pp is not None and stager_pp.num_buffers == 2 and stager_pp.max_staged_rows == 158

    cfg_off = ParallaxPreparationConfig(prefill_stage_mode="off")
    assert (
        create_parallax_prefill_stager(
            cfg_off, num_experts=384, hidden_size=4608, intermediate_size=1536,
            max_csf_row_bytes=2048, device=torch.device("cpu"), stager_cls=_FakeStager,
        )
        is None
    )

    # Verify PreparedParallaxDecoder & PreparedParallaxLayer.forward stage dispatch + fused mlp_convolution.
    tokens, hidden, experts = 256, 16, 32
    moe_calls: list[dict] = []
    conv_calls: list[dict] = []

    class _FakeConv:
        def __init__(self, weight, history, *, dynamic_heads=0):
            del weight, history, dynamic_heads

        def __call__(self, source, metadata, *, dynamic=None, addend0=None, addend1=None, out=None):
            del metadata, dynamic
            conv_calls.append(dict(has_add0=addend0 is not None, has_add1=addend1 is not None, has_out=out is not None))
            res = source.float()
            if addend0 is not None:
                res = addend0.float() + res
            if addend1 is not None:
                res = res + addend1.float()
            res_bf16 = res.to(torch.bfloat16)
            if out is not None:
                out.copy_(res_bf16)
                return out, torch.zeros((1, 3, hidden), dtype=torch.bfloat16)
            return res_bf16, torch.zeros((1, 3, hidden), dtype=torch.bfloat16)

        def commit(self, previous, source, metadata, *, counts=None):
            del previous, source, metadata, counts

    class _FakeAttn(torch.nn.Module):
        def __init__(self, layer, *a, **kw):
            super().__init__()
            self.local = layer == 0

        def attend(self, streams, m, global_lengths=None, local_decode_ring=None):
            del m, global_lengths, local_decode_ring
            return streams[0].clone(), {}

        def commit(self, values, counts, m):
            pass

    class _FakeResMix:
        def __init__(self, source, queries, norms, **kw):
            del source, queries, kw
            self.streams = len(norms)

        def __call__(self, sources, *, addend=None):
            acc = sources[-1].float() + (0.0 if addend is None else addend.float())
            return tuple(acc.to(torch.bfloat16) for _ in range(self.streams))

    class _FakeMoERunner:
        def __init__(self, **kwargs):
            self.queue_header = kwargs["queue_header"]
            self.cold_stream = None

        def forward_layer(
            self, x_bf16, router_logits, correction_bias, layer, shared_fn, out, *,
            use_dekker=True, prefill_stager=None, stage_buf_idx=0, wait_stage=True,
            selective_stage=False, positions=None,
        ):
            del router_logits, correction_bias, layer, shared_fn, use_dekker, wait_stage, positions
            moe_calls.append(dict(
                has_stager=prefill_stager is not None,
                stage_buf_idx=stage_buf_idx,
                selective_stage=selective_stage,
            ))
            out.copy_(x_bf16)
            return out

    monkeypatch.setattr(pdec, "PreparedSm103Attention", _FakeAttn)
    monkeypatch.setattr(pdec, "PreparedCausalConvolution", _FakeConv)
    monkeypatch.setattr(pdec, "PreparedResidualMix", _FakeResMix)
    monkeypatch.setattr(pdec, "PreparedSm103Nvfp4CsfMoE", _FakeMoERunner)
    monkeypatch.setattr(
        pdec,
        "fi_rmsnorm",
        lambda x, w, eps=1e-6, out=None: (out.copy_(x) if out is not None else x.clone()),
    )
    monkeypatch.setattr(
        pdec,
        "mm_bf16",
        lambda a, b, *, out, out_dtype=torch.bfloat16, **kw: out.copy_((a.float() @ b.float()).to(out_dtype)),
    )

    import hyperflare_recipes.recipes.inkling2_parallax.sm103_blocks as kdec
    monkeypatch.setattr(kdec.Sm103LayerCache, "of", classmethod(lambda cls, pool, layer: SimpleNamespace()))

    text_stub = SimpleNamespace(
        hidden=hidden, intermediate=32, experts=experts, experts_per_token=4,
        route_scale=1.0, residual_block=6, eps=1e-6, window=128, valid_vocabulary=64, softcap=30.0,
    )
    layer_w = SimpleNamespace(
        attention=SimpleNamespace(),
        experts=SimpleNamespace(),
        router=torch.randn((experts, hidden), dtype=torch.bfloat16) * 0.1,
        correction=torch.zeros((experts,), dtype=torch.float32),
        attention_convolution=torch.zeros((hidden, 4), dtype=torch.bfloat16),
        mlp_convolution=torch.zeros((hidden, 4), dtype=torch.bfloat16),
        input_norms=(torch.ones((hidden,), dtype=torch.bfloat16),),
        mlp_norm=torch.ones((hidden,), dtype=torch.bfloat16),
        attention_query=torch.zeros((1, hidden), dtype=torch.float32),
        mlp_query=torch.zeros((1, hidden), dtype=torch.float32),
    )
    weights_stub = SimpleNamespace(
        config=SimpleNamespace(text=text_stub, draft=None),
        parallax=SimpleNamespace(hbm_slots=24),
        layers=(layer_w, layer_w),
        embedding=torch.randn((64, hidden), dtype=torch.bfloat16),
        embedding_norm=torch.ones((hidden,), dtype=torch.bfloat16),
        final_norm=torch.ones((hidden,), dtype=torch.bfloat16),
        output_query=torch.zeros((1, hidden), dtype=torch.float32),
        head=torch.randn((64, hidden), dtype=torch.bfloat16),
        draft=None,
    )
    meta = SimpleNamespace(
        positions=torch.arange(tokens, dtype=torch.int64),
        token_ids=torch.zeros(tokens, dtype=torch.int64),
        lengths=torch.tensor([tokens], dtype=torch.int32),
        starts=torch.tensor([0], dtype=torch.int64),
        state_rows=torch.tensor([0], dtype=torch.int64),
        sample_indices=torch.tensor([tokens - 1], dtype=torch.int64),
    )
    pool_stub = SimpleNamespace(history=lambda layer, kind: torch.zeros((2, 3, hidden), dtype=torch.bfloat16), ring_row_pages=4)
    queue_hdr = torch.zeros((64,), dtype=torch.int32)

    for stage_mode in ("selective", "pingpong", "off"):
        moe_calls.clear()
        conv_calls.clear()
        stager_sel.events.clear()
        stager_pp.events.clear()
        stager_arg = None if stage_mode == "off" else (stager_sel if stage_mode == "selective" else stager_pp)
        shared = {
            "mm_workspace": torch.zeros((64,), dtype=torch.uint8),
            "cold_mm_workspace": torch.zeros((64,), dtype=torch.uint8),
            "res_source_ex": torch.zeros((tokens, hidden), dtype=torch.bfloat16),
            "mlp_out": torch.zeros((tokens, hidden), dtype=torch.bfloat16),
            "router_logits": torch.zeros((tokens, experts), dtype=torch.float32),
        }
        dec = PreparedParallaxDecoder(
            weights_stub, None, SimpleNamespace(local_logits=None), meta, pool_stub,
            mode="prefill", session=None, workspace=None, name=f"prefill_{stage_mode}",
            scale_scratch=SimpleNamespace(), kernel_cache=Path("."),
            queue_header=queue_hdr, prefill_stager=stager_arg,
            prefill_stage_mode=stage_mode, shared_scratch=shared,
        )
        sampled_h, logits, aux, recs = dec(meta)
        assert sampled_h.shape == (1, hidden) and logits.shape == (1, 64) and aux is None and recs == ()
        assert len(moe_calls) == 2

        if stage_mode == "selective":
            assert stager_sel.events == []
            assert moe_calls == [
                dict(has_stager=True, stage_buf_idx=0, selective_stage=True),
                dict(has_stager=True, stage_buf_idx=0, selective_stage=True),
            ]
        elif stage_mode == "pingpong":
            assert stager_pp.events == [
                ("start", 0, 0, 8),
                ("start", 1, 1, 8),
                ("wait", 0),
                ("wait", 1),
            ]
            assert moe_calls == [
                dict(has_stager=True, stage_buf_idx=0, selective_stage=False),
                dict(has_stager=True, stage_buf_idx=1, selective_stage=False),
            ]
        else:
            assert moe_calls == [
                dict(has_stager=False, stage_buf_idx=0, selective_stage=False),
                dict(has_stager=False, stage_buf_idx=0, selective_stage=False),
            ]

        # Layer 0 (reset_block=True): attention_conv unfused + mlp_conv (addend0=attention, addend1=None)
        # Layer 1 (reset_block=False): attention_conv unfused + mlp_conv (addend0=state.partial, addend1=attention)
        assert conv_calls == [
            dict(has_add0=False, has_add1=False, has_out=False),
            dict(has_add0=True, has_add1=False, has_out=True),
            dict(has_add0=False, has_add1=False, has_out=False),
            dict(has_add0=True, has_add1=True, has_out=True),
        ]


def test_terminal_prefill_catalog_preserves_1024_swa_window_and_boundary_scheduling():
    model = _load_small_config()
    assert model.draft.window == 1024
    assert model.draft.local_layers == frozenset({0, 1, 3, 4})

    caps_8k = prefill_capacities(8192)
    assert caps_8k == (256, 512, 1024, 2048, 4096, 6144, 8192)
    term_8k = terminal_prefill_capacities(caps_8k, draft_window=model.draft.window, has_terminal_op=True)
    assert term_8k == (2048, 4096, 6144, 8192)
    assert terminal_prefill_capacities(caps_8k, draft_window=model.draft.window, has_terminal_op=False) == ()
    assert terminal_prefill_capacities(prefill_capacities(1024), draft_window=1024, has_terminal_op=True) == ()
    assert terminal_prefill_capacities(caps_8k, draft_window=None, has_terminal_op=True) == caps_8k[1:]

    cfg = ParallaxPreparationConfig(prefill_chunk_size=8192, max_active=16, drafting=True)
    signatures = build_parallax_graph_signatures(cfg, draft_window=model.draft.window, has_terminal_op=True)
    buffers: dict[str, torch.Tensor] = {
        "row_slot_ids": torch.zeros(16, dtype=torch.int32),
        "page_tables": torch.zeros((16, 128), dtype=torch.int32),
        "completion_records": torch.zeros((2, 16, 24), dtype=torch.int64),
    }
    pool = _cpu_pool_stub(model, drafting=True)
    contract_dict = prepare_contract(
        signatures, buffers, pool, vocabulary=model.text.valid_vocabulary, drafting=True
    )
    proto_contract = ParseDict(contract_dict, p.ModelContract())
    kinds_present = {g.kind for g in proto_contract.graphs}
    assert p.TERMINAL_PREFILL in kinds_present
    assert p.PREFILL in kinds_present

    model_stub = SimpleNamespace(
        max_active=16,
        signatures=signatures,
        buffers=buffers,
        server_config={
            "max_sequence_tokens": cfg.context,
            "pages": 256,
            "snapshots": 4,
            "prefill_chunk_size": cfg.prefill_chunk_size,
            "speculative_widths": (1, 2, 4, 8),
            "speculative_fixed_width": None,
            "frontend": {"eos_token_ids": [model.text.eos_token]},
            "model_contract": contract_dict,
        },
    )
    catalog = Layout.of(model_stub)
    assert catalog.capacities("prefill") == list(caps_8k)
    assert catalog.capacities("terminal_prefill") == list(term_8k)
    assert catalog.terminal_prefill_window == 1024

    assert catalog.prefill_kind(0, 8192, 8192) == "terminal_prefill"
    assert catalog.graph("terminal_prefill", 8192) == ("terminal_prefill8192", 1, 8192)

    assert catalog.prefill_kind(0, 8192, 8256) == "terminal_prefill"
    assert catalog.prefill_kind(8192, 64, 8256) == "prefill"
    assert catalog.graph("prefill", 64) == ("prefill256", 1, 256)

    assert catalog.prefill_kind(0, 8192, 9216) == "terminal_prefill"
    assert catalog.prefill_kind(8192, 1024, 9216) == "prefill"

    assert catalog.prefill_kind(0, 8192, 9217) == "prefill"
    assert catalog.prefill_kind(8192, 1025, 9217) == "terminal_prefill"
    assert catalog.graph("terminal_prefill", 1025) == ("terminal_prefill2048", 1, 2048)

    assert catalog.prefill_kind(0, 8192, 24576) == "prefill"
    assert catalog.prefill_kind(8192, 8192, 24576) == "prefill"
    assert catalog.prefill_kind(16384, 8192, 24576) == "terminal_prefill"


def test_maybe_exact_bf16_router_preserves_checkpoint_precision():
    exact_bf16_as_fp32 = torch.randn((384, 4608), dtype=torch.bfloat16).float()
    converted = maybe_exact_bf16_router(exact_bf16_as_fp32)
    assert converted.dtype == torch.bfloat16
    assert torch.equal(converted.float(), exact_bf16_as_fp32)

    non_exact_fp32 = exact_bf16_as_fp32.clone()
    non_exact_fp32[17, 103] = 1.0 + 2.0 ** -20
    preserved = maybe_exact_bf16_router(non_exact_fp32)
    assert preserved.dtype == torch.float32
    assert torch.equal(preserved, non_exact_fp32)

    already_bf16 = exact_bf16_as_fp32.to(torch.bfloat16)
    assert maybe_exact_bf16_router(already_bf16).dtype == torch.bfloat16

    if (SNAPSHOT_PATH / "model.safetensors.index.json").is_file():
        from safetensors import safe_open

        index = json.loads((SNAPSHOT_PATH / "model.safetensors.index.json").read_text())
        key = "model.language_model.layers.0.mlp.gate.weight"
        shard_file = SNAPSHOT_PATH / index["weight_map"][key]
        with safe_open(str(shard_file), framework="pt", device="cpu") as handle:
            ckpt_router = handle.get_tensor(key)
        ckpt_converted = maybe_exact_bf16_router(ckpt_router)
        assert ckpt_converted.dtype == torch.bfloat16
        assert torch.equal(ckpt_converted.float(), ckpt_router.float())


def test_plan_decode_splits_green_context_144_vs_160_sms():
    assert plan_decode_splits(False, 1, 1, 48, 8, 1024, 144) == 18
    assert plan_decode_splits(False, 1, 1, 48, 8, 1024, 160) == 20
    assert plan_decode_splits(False, 1, 8, 48, 8, 1024, 144) == 18
    assert plan_decode_splits(False, 1, 8, 48, 8, 1024, 160) == 20

    assert plan_decode_splits(False, 8, 1, 48, 8, 1024, 144) == 13
    assert plan_decode_splits(False, 8, 1, 48, 8, 1024, 160) == 15

    assert plan_decode_splits(False, 32, 1, 48, 8, 1024, 144) >= 1
    assert plan_decode_splits(True, 32, 1, 48, 8, 1024, 144) == 1
    assert plan_decode_splits(True, 1, 1, 48, 8, 1024, 144) == 9
    assert plan_decode_splits(False, 1, 8, 48, 8, 1024, 144, max_context=1048576) == 36
    assert plan_decode_splits(False, 1, 8, 48, 8, 1024, 160, max_context=1048576) == 40
    assert plan_decode_splits(True, 1, 8, 48, 8, 1024, 144, max_context=1048576) == 9


def test_sm103_triton_kernels_compile_offline_to_cubin_with_zero_spills():
    target = GPUTarget("cuda", 103, 32)
    nvidia_bin = Path(triton.__file__).parent / "backends" / "nvidia" / "bin"
    cuobjdump = nvidia_bin / "cuobjdump"
    ptxas = nvidia_bin / "ptxas-blackwell"

    cases: list[tuple[str, object, dict, dict, dict]] = []

    cases.append((
        "log_scaling_tau",
        _log_scaling_tau_kernel,
        {"Pos": "*i64", "Out": "*fp32", "n": "i32"},
        dict(FLOOR=4096, ALPHA=0.1, BLOCK=256),
        dict(num_warps=4, enable_fp_fusion=False),
    ))

    sig_qr = {
        "Q": "*bf16", "R": "*bf16", "QScale": "*bf16", "RScale": "*bf16", "Tau": "*fp32",
        "RelProj": "*bf16", "QOut": "*fp8e4nv", "RelOut": "*bf16", "SeqIdx": "*i64",
        "CuSeqlensQ": "*i32", "SeqLens": "*i32", "T": "i32", "stride_q": "i32",
        "stride_r": "i32", "q_threshold": "fp32", "r_threshold": "fp32", "eps": "fp32",
    }
    for block_h in (16, 64):
        cases.append((
            f"qr_clip_shear_bh{block_h}",
            _qr_clip_shear_kernel,
            sig_qr,
            dict(H=48, D=128, D_REL=16, E=1024, W=1536, HAS_TAU=True, BLOCK_H=block_h, BLOCK_E=128),
            dict(num_warps=4, enable_fp_fusion=False, launch_pdl=True),
        ))
    cases.append((
        "qr_clip_shear_loop",
        _qr_clip_shear_loop_kernel,
        sig_qr,
        dict(H=48, D=128, D_REL=16, E=1024, W=1536, CHUNKS=10, HAS_TAU=True, BLOCK_H=64, BLOCK_E=128),
        dict(num_warps=4, enable_fp_fusion=False, launch_pdl=True),
    ))

    for is_ring in (False, True):
        cases.append((
            f"clip_norm_write_kv_ring{int(is_ring)}",
            _clip_norm_write_kv_kernel,
            {
                "KIn": "*bf16", "VIn": "*bf16", "KVPool": "*fp8e4nv", "Positions": "*i64",
                "TokenPageTable": "*i64" if is_ring else "*i32", "Requests": "*i64", "StateRows": "*i64",
                "k_stride_t": "i32", "v_stride_t": "i32", "pool_stride_row": "i32",
                "pool_stride_tok": "i32", "tpt_stride_row": "i32", "num_blocks": "i32",
                "k_threshold": "fp32", "eps": "fp32",
            },
            dict(
                PAGE_TOKENS=PAGE_TOKENS_SM103, RING_LEN=1152, ROW_PAGES=900,
                HKV=8, D=128, BLOCK_D=128, IS_RING=is_ring, IS_FP8=True,
            ),
            dict(num_warps=2, enable_fp_fusion=False),
        ))

    cases.append((
        "rotated_ring",
        _rotated_ring_kernel,
        {
            "Starts": "*i64", "Lengths": "*i32", "StateRows": "*i64",
            "OutPages": "*i32", "OutLengths": "*i32", "R": "i32",
        },
        dict(PAGE_TOKENS=PAGE_TOKENS, COUNT=18, WINDOW=1024, ROW_PAGES=900, BLOCK_R=16, BLOCK_C=32),
        dict(num_warps=2),
    ))

    cases.append((
        "write_kv_interleaved",
        _write_kv_interleaved_kernel,
        {
            "KIn": "*bf16", "VIn": "*bf16", "KVPool": "*fp8e4nv", "Slots": "*i64",
            "k_stride_t": "i32", "v_stride_t": "i32", "pool_stride_row": "i32", "pool_stride_tok": "i32",
        },
        dict(ROW_LEN=64, HKV=8, D=128, BLOCK_D=128),
        dict(num_warps=4),
    ))

    cases.append((
        "stage_local_kv",
        _stage_local_kv_bf16_kernel,
        {
            "KVRings": "*fp8e4nv", "KIn": "*bf16", "VIn": "*bf16", "StateRows": "*i64",
            "Starts": "*i64", "Lengths": "*i32", "QueryStartLoc": "*i32",
            "OutKV": "*fp8e4nv", "OutLengths": "*i32", "k_stride_t": "i32", "v_stride_t": "i32",
            "k_threshold": "fp32", "eps": "fp32",
        },
        dict(
            RING_LEN=1152, RING_ROW_STRIDE=2000000, WINDOW=1024, CAPACITY=9216,
            HKV=8, D=128, MAX_TOKENS=8192, BLOCK_D=128, BLOCK_J=16, IS_FP8=True, CLIP_NORM=True,
        ),
        dict(num_warps=2, enable_fp_fusion=False),
    ))

    cases.append((
        "retain_local_kv",
        _retain_local_kv_bf16_kernel,
        {
            "KVRings": "*fp8e4nv", "KIn": "*bf16", "VIn": "*bf16", "StateRows": "*i64",
            "Starts": "*i64", "Counts": "*i32", "QueryStartLoc": "*i32", "k_stride_t": "i32",
            "v_stride_t": "i32", "k_threshold": "fp32", "eps": "fp32",
        },
        dict(
            RING_LEN=1152, RING_ROW_STRIDE=2000000, RETAIN_W=1152,
            HKV=8, D=128, MAX_TOKENS=8192, BLOCK_D=128, BLOCK_J=8, IS_FP8=True, CLIP_NORM=True,
        ),
        dict(num_warps=2, enable_fp_fusion=False),
    ))

    cases.append((
        "gate_sink",
        _gate_sink_kernel,
        {
            "X": "*bf16", "Gate": "*bf16", "LSE": "*fp32", "Sink": "*bf16", "Y": "*bf16",
            "stride_x": "i32", "stride_gate": "i32", "stride_lse_t": "i32", "stride_lse_h": "i32", "stride_sink": "i32",
        },
        dict(H=48, D=128, BLOCK=512),
        dict(num_warps=4, enable_fp_fusion=False),
    ))

    cases.append((
        "rel_decode_combine",
        _rel_decode_combine_kernel,
        {
            "OPart": "*fp32", "LsePart": "*fp32", "Gate": "*bf16", "Sink": "*bf16", "Y": "*bf16", "LseOut": "*fp32",
            "SeqLens": "*i32", "CuSeqlensQ": "*i32", "Aq": "*bf16", "Asf": "*bf16",
            "num_tokens": "i32", "stride_gate": "i32", "stride_sink": "i32",
        },
        dict(
            H=48, D=128, NUM_SPLITS=36, BLOCK_S=64, BLOCK_D=128, GATED=True, WRITE_LSE=False,
            WRITE_MXFP8=False, NUM_K_TILES=48,
            B=1, BLOCK_B=1, BLOCK_N=64, IS_LOCAL=False, DRAFT=False, WINDOW=1024,
        ),
        dict(num_warps=4, launch_pdl=True),
    ))
    cases.append((
        "rel_decode_combine_mxfp8",
        _rel_decode_combine_kernel,
        {
            "OPart": "*fp32", "LsePart": "*fp32", "Gate": "*bf16", "Sink": "*bf16", "Y": "*bf16", "LseOut": "*fp32",
            "SeqLens": "*i32", "CuSeqlensQ": "*i32", "Aq": "*fp8e4nv", "Asf": "*u8",
            "num_tokens": "i32", "stride_gate": "i32", "stride_sink": "i32",
        },
        dict(
            H=48, D=128, NUM_SPLITS=9, BLOCK_S=16, BLOCK_D=128, GATED=True, WRITE_LSE=False,
            WRITE_MXFP8=True, NUM_K_TILES=48,
            B=1, BLOCK_B=1, BLOCK_N=128, IS_LOCAL=True, DRAFT=False, WINDOW=1024,
        ),
        dict(num_warps=1, launch_pdl=True),
    ))

    sig_fused_kv = {
        "KIn": "*bf16", "VIn": "*bf16", "KWeight": "*fp32", "VWeight": "*fp32",
        "KDyn": "*bf16", "VDyn": "*bf16", "KHistory": "*bf16", "VHistory": "*bf16",
        "Requests": "*i64", "Positions": "*i64", "Starts": "*i64", "Lengths": "*i32",
        "QueryStarts": "*i32", "Slots": "*i64", "KVPool": "*fp8e4nv",
        "TokenPageTable": "*i32", "Tau": "*fp32", "KOut": "*bf16", "VOut": "*bf16",
        "KPrevious": "*bf16", "VPrevious": "*bf16",
        "k_stride_t": "i32", "v_stride_t": "i32", "k_ws0": "i32", "k_ws1": "i32",
        "v_ws0": "i32", "v_ws1": "i32", "k_ds0": "i32", "k_ds1": "i32", "k_ds2": "i32",
        "v_ds0": "i32", "v_ds1": "i32", "v_ds2": "i32",
        "k_hs0": "i32", "k_hs1": "i32", "v_hs0": "i32", "v_hs1": "i32",
        "pool_stride_row": "i32", "pool_stride_tok": "i32", "tpt_stride_row": "i32",
        "k_out_stride_t": "i32", "v_out_stride_t": "i32", "num_blocks": "i32",
        "k_threshold": "fp32", "eps": "fp32",
    }
    for is_decode in (True, False):
        for is_ring in (True, False):
            cases.append((
                f"fused_kv_conv_dec{int(is_decode)}_ring{int(is_ring)}",
                _fused_kv_conv_clip_write_kernel,
                sig_fused_kv,
                dict(
                    TOKENS=8, SEQS=1 if is_decode else 8, HKV=8, D=128, BLOCK_D=128, WIDTH=4,
                    DYNAMIC=not is_ring, SCALE=(9 if not is_ring else 5) ** -0.5,
                    HAS_TAU=not is_ring, LOG_FLOOR=4096, LOG_ALPHA=0.1,
                    IS_DECODE=is_decode, WRITE_PREVIOUS=not is_decode,
                    WRITE_BF16=False, WRITE_KV=True, IS_RING=is_ring, IS_FP8=True,
                    PAGE_TOKENS=PAGE_TOKENS_SM103, RING_LEN=1152, ROW_PAGES=18,
                ),
                dict(num_warps=2, enable_fp_fusion=False, launch_pdl=True),
            ))

    sig_norm = {f"Source{i}": "*bf16" for i in range(9)} | {
        "Queries": "*fp32", "Norm0": "*bf16", "Norm1": "*bf16", "Norm2": "*bf16",
        "Output0": "*bf16", "Output1": "*bf16", "Output2": "*bf16", "Addend": "*bf16",
    }
    ce_norm = dict(
        STRIDES=(4608,) * 9, HIDDEN=4608, SOURCES=9, STREAMS=3,
        ADD=True, ADD_STRIDE=4608, EPS=1e-6, BLOCK=8192,
    )
    sig_mix = {f"Source{i}": "*bf16" for i in range(9)} | {
        "Queries": "*fp32", "Output0": "*fp32", "Output1": "*fp32", "Output2": "*fp32", "Addend": "*bf16",
    }
    for add in (False, True):
        cases.append((
            f"mixture_add{int(add)}",
            _mixture,
            sig_mix,
            ce_norm | {"ADD": add},
            dict(num_warps=8, enable_fp_fusion=False),
        ))
        cases.append((
            f"mixture_norm_add{int(add)}",
            _mixture_norm,
            sig_norm,
            ce_norm | {"ADD": add},
            dict(num_warps=8, enable_fp_fusion=False),
        ))
        for streams in (2, 3):
            cases.append((
                f"mixture_norm_split_s{streams}_add{int(add)}",
                _mixture_norm_split,
                sig_norm,
                ce_norm | {"STREAMS": streams, "ADD": add},
                dict(num_warps=8, enable_fp_fusion=False),
            ))

    sig_conv_fwd = {
        "X": "*bf16", "Weight": "*fp32", "Dynamic": "*bf16", "History": "*bf16",
        "Requests": "*i64", "Positions": "*i64", "QueryStarts": "*i32", "Slots": "*i64",
        "Y": "*bf16", "Previous": "*bf16", "Add0": "*bf16", "Add1": "*bf16",
    }
    sig_conv_dec = {
        "X": "*bf16", "Weight": "*fp32", "Dynamic": "*bf16", "History": "*bf16",
        "Starts": "*i64", "QueryStarts": "*i32", "Slots": "*i64", "Lengths": "*i32",
        "Y": "*bf16", "Add0": "*bf16", "Add1": "*bf16",
    }
    for dynamic in (False, True):
        for add0, add1 in ((False, False), (True, False), (True, True)):
            ch = 1024 if dynamic else 4608
            ce_conv = dict(
                TOKENS=8, SEQS=8, CHANNELS=ch, WIDTH=4,
                XS=ch, WS0=ch if dynamic else 4, WS1=1,
                DS0=32 if dynamic else 0, DS1=4 if dynamic else 0, DS2=1 if dynamic else 0,
                HS0=ch * 3, HS1=ch,
                DYNAMIC=dynamic, GROUP=128 if dynamic else 1, SCALE=(9 if dynamic else 5) ** -0.5,
                BLOCK=128, HAS_ADD0=add0, HAS_ADD1=add1,
            )
            cases.append((
                f"conv_fwd_dyn{int(dynamic)}_add{int(add0)}{int(add1)}",
                _conv_forward,
                sig_conv_fwd,
                ce_conv,
                dict(num_warps=4, enable_fp_fusion=False, launch_pdl=add0),
            ))
            cases.append((
                f"conv_dec_dyn{int(dynamic)}_add{int(add0)}{int(add1)}",
                _conv_forward_decode,
                sig_conv_dec,
                ce_conv,
                dict(num_warps=4, enable_fp_fusion=False, launch_pdl=add0),
            ))
    cases.append((
        "conv_commit",
        _conv_commit,
        {
            "Previous": "*bf16", "X": "*bf16", "Starts": "*i64", "QueryStarts": "*i32",
            "Slots": "*i64", "Counts": "*i32", "History": "*bf16",
        },
        dict(TOKENS=64, CHANNELS=4608, LENGTH=3, XS=4608, HS0=4608 * 3, HS1=4608, BLOCK=128),
        dict(num_warps=4, enable_fp_fusion=False),
    ))

    for is_fp8 in (False, True):
        dtype_ptr = "*fp8e4nv" if is_fp8 else "*bf16"
        cases.append((
            f"stage_draft_window_fp8_{int(is_fp8)}",
            _stage_draft_window_interleaved_kernel,
            {
                "History": dtype_ptr, "KIn": "*bf16", "VIn": "*bf16", "StateRows": "*i64",
                "Starts": "*i64", "Lengths": "*i32", "QueryStartLoc": "*i32", "OutKV": dtype_ptr,
                "k_stride_t": "i32", "k_stride_h": "i32", "v_stride_t": "i32", "v_stride_h": "i32",
                "hist_stride_row": "i32",
            },
            dict(WINDOW=1024, CAP=1088, HKV=8, D=128, MAX_TOKENS=64, BLOCK_D=128, BLOCK_J=16, IS_FP8=is_fp8),
            dict(num_warps=2, enable_fp_fusion=False),
        ))

    cases.append((
        "dspark_block8_merge",
        _dspark_block8_merge_kernel,
        {
            "Q": "*bf16", "K": "*bf16", "V": "*bf16", "Out": "*bf16", "Lse": "*fp32",
            "q_stride_t": "i32", "q_stride_h": "i32",
            "k_stride_t": "i32", "k_stride_h": "i32",
            "v_stride_t": "i32", "v_stride_h": "i32",
            "out_stride_t": "i32", "out_stride_h": "i32",
            "lse_stride_t": "i32", "softmax_scale": "fp32",
        },
        dict(H=32, HKV=8, W=8, D=128),
        dict(num_warps=4, enable_fp_fusion=False, launch_pdl=True),
    ))

    cases.append((
        "pack_state_and_embed",
        _pack_state_and_embed_kernel,
        {
            "State": "*bf16", "Previous": "*i64", "EmbedW": "*bf16", "DynIn": "*bf16",
            "state_stride": "i32", "prev_stride": "i32", "embed_stride": "i32",
        },
        dict(VOCAB=201024, RANK=256, BLOCK=256),
        dict(num_warps=4),
    ))

    cases.append((
        "recurrent_gate_sum3",
        _recurrent_gate_sum3_kernel,
        {
            "DynProj": "*fp32", "HidProj": "*fp32", "CtxProj": "*fp32",
            "State": "*bf16", "StateNext": "*bf16", "Latent": "*bf16", "state_stride": "i32",
        },
        dict(RANK=256, BLOCK=128),
        dict(num_warps=4, enable_fp_fusion=False),
    ))

    for vocab_size in (200064, 201024):
        cases.append((
            f"bias_corrected_logits_v{vocab_size}",
            _bias_corrected_logits_kernel,
            {
                "Corr": "*bf16", "HeadBias": "*bf16", "Base": "*bf16", "Out": "*bf16",
                "corr_stride": "i32", "base_stride": "i32", "out_stride": "i32", "softcap": "fp32",
            },
            dict(V=vocab_size, BLOCK=1024),
            dict(num_warps=4, enable_fp_fusion=False),
        ))
    cases.append((
        "softcap_mask_logits_inplace",
        _softcap_mask_logits_inplace_kernel,
        {"Logits": "*fp32", "stride_r": "i32", "softcap": "fp32", "valid_vocab": "i32"},
        dict(TOTAL_V=201088, BLOCK=1024),
        dict(num_warps=4, enable_fp_fusion=False),
    ))

    for label, fn, sig, ce, opts in cases:
        cc = triton.compile(ASTSource(fn=fn, signature=sig, constexprs=ce), target=target, options=opts)
        assert len(cc.asm["cubin"]) > 0, f"{label} produced an empty cubin"
        assert cc.asm["ptx"].count(".local") == 0, f"{label} declared PTX .local memory"
        with tempfile.NamedTemporaryFile(suffix=".cubin") as cf, tempfile.NamedTemporaryFile(suffix=".ptx", mode="w") as pf:
            cf.write(cc.asm["cubin"])
            cf.flush()
            res = subprocess.check_output([str(cuobjdump), "-res-usage", cf.name], text=True)
            match_res = re.search(r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)", res)
            assert match_res is not None, f"Failed to parse cuobjdump output for {label}: {res}"
            assert int(match_res.group(4)) == 0, f"{label} allocated cubin LOCAL={match_res.group(4)}"
            pf.write(cc.asm["ptx"])
            pf.flush()
            pr = subprocess.run(
                [str(ptxas), "-v", "--gpu-name=sm_103a", pf.name, "-o", cf.name],
                capture_output=True, text=True, check=True,
            )
            match_sp = re.search(r"(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads", pr.stderr)
            assert match_sp is not None, f"Failed to parse ptxas spill info for {label}: {pr.stderr}"
            assert int(match_sp.group(1)) == 0 and int(match_sp.group(2)) == 0, (
                f"{label} spilled registers: {pr.stderr}"
            )


def test_sm103_single_station_dispatch_and_scratch_contracts(monkeypatch):
    import sys as _sys
    import types as _types
    import hyperflare_recipes.components.inkling2_sm103_attention as attn_mod
    import hyperflare_recipes.recipes.inkling2.residual as res_mod
    import hyperflare_recipes.recipes.inkling2_parallax.sm103_blocks as dec_mod

    model = _load_small_config()
    bufs = allocate_sm103_decoder_scratch(
        max_tokens=8192,
        max_requests=16,
        max_query_tokens=8192,
        text=model.text,
        device=torch.device("cpu"),
        draft=model.draft,
        decode_tokens=64,
        decode_width=8,
        compute_sms=144,
    )
    assert bufs["fa4_f32"].shape == (1024, model.text.heads, model.text.head_dim)
    assert bufs["fa4_f32"].dtype == torch.float32
    d_pages = (model.draft.window + model.draft.block_size + PAGE_TOKENS - 1) // PAGE_TOKENS
    assert bufs["draft_staged_kv"].shape == (
        16 * d_pages, PAGE_TOKENS, model.draft.kv_heads, 2, model.draft.head_dim
    )
    assert bufs["draft_staged_kv"].dtype == torch.float8_e4m3fn

    bufs_small = allocate_sm103_decoder_scratch(
        max_tokens=512,
        max_requests=8,
        max_query_tokens=512,
        text=model.text,
        device=torch.device("cpu"),
        draft=model.draft,
        compute_sms=144,
    )
    assert bufs_small["fa4_f32"].shape == (512, model.text.heads, model.text.head_dim)

    # PreparedSm103Attention prefill_splits & fa4_f32 binding across local/global and chunk sizes.
    monkeypatch.setattr(dec_mod, "PreparedCausalConvolution", lambda *a, **kw: SimpleNamespace())
    global_layer = min(model.text.global_layers)
    local_layer = min(model.text.local_layers)
    attn_weights_stub = SimpleNamespace(
        key_convolution=None,
        value_convolution=None,
        output=torch.empty((model.text.hidden, model.text.heads * model.text.head_dim), dtype=torch.bfloat16),
    )
    meta_1 = SimpleNamespace(lengths=torch.ones(1, dtype=torch.int32), max_query_tokens=128)
    for layer_id, tokens, exp_splits in (
        (local_layer, 128, 1),
        (local_layer, 2048, 1),
        (global_layer, 128, 8),
        (global_layer, 256, 8),
        (global_layer, 512, 4),
        (global_layer, 1024, 4),
        (global_layer, 1536, 1),
        (global_layer, 2048, 1),
        (global_layer, 8192, 1),
    ):
        is_loc = model.text.local(layer_id)
        cache_stub = SimpleNamespace(
            kv=torch.empty((1,), dtype=torch.float8_e4m3fn),
            key_history=torch.empty((1,), dtype=torch.bfloat16),
            value_history=torch.empty((1,), dtype=torch.bfloat16),
            ring_row_pages=18 if is_loc else 0,
            kv_rings=torch.empty((1,), dtype=torch.float8_e4m3fn) if is_loc else None,
        )
        attn_op = dec_mod.PreparedSm103Attention(
            layer_id, attn_weights_stub, model.text, cache_stub, meta_1,
            mode="prefill", tokens=tokens, mm_workspace=bufs["mm_workspace"],
            shared_attn_scratch=bufs, compute_sms=144,
        )
        assert attn_op.prefill_splits == exp_splits
        if exp_splits > 1:
            assert attn_op.fa4_f32 is not None and attn_op.fa4_f32.shape[0] == tokens
        else:
            assert attn_op.fa4_f32 is None

    # sm103_tml_fa4_prefill_attention routes num_splits == 1 directly into BF16 out_bf16 and num_splits > 1 into fa4_out_f32.
    fa4_calls = []
    gs_calls = []
    fake_fa_pkg = _types.ModuleType("flash_attn")
    fake_fa_cute = _types.ModuleType("flash_attn.cute")
    fake_fa_iface = _types.ModuleType("flash_attn.cute.interface")
    fake_fa_iface._flash_attn_fwd = lambda q, k, v, *, num_splits, out, **kw: fa4_calls.append((num_splits, out.dtype, out.shape))
    monkeypatch.setitem(_sys.modules, "flash_attn", fake_fa_pkg)
    monkeypatch.setitem(_sys.modules, "flash_attn.cute", fake_fa_cute)
    monkeypatch.setitem(_sys.modules, "flash_attn.cute.interface", fake_fa_iface)
    monkeypatch.setattr(attn_mod, "gate_sink", lambda fa_out, g, lse, s, res: gs_calls.append(fa_out.dtype) or res)

    q_fa = torch.empty((16, 48, 128), dtype=torch.float8_e4m3fn)
    kv_fa = torch.empty((2, 64, 8, 2, 128), dtype=torch.float8_e4m3fn)
    bias_fa = torch.empty((144, 48, 1280), dtype=torch.bfloat16)
    gate_fa = torch.empty((16, 48 * 128), dtype=torch.bfloat16)
    sink_fa = torch.empty((16, 48), dtype=torch.bfloat16)
    bt_fa = torch.zeros((1, 2), dtype=torch.int32)
    sl_fa = torch.tensor([16], dtype=torch.int32)
    cu_fa = torch.tensor([0, 16], dtype=torch.int32)
    out_bf16_fa = torch.empty((16, 48 * 128), dtype=torch.bfloat16)
    out_f32_fa = torch.empty((16, 48, 128), dtype=torch.float32)
    lse_fa = torch.empty((48, 16), dtype=torch.float32)

    sm103_tml_fa4_prefill_attention(
        q_fa, kv_fa, bias_fa, gate_fa, sink_fa, bt_fa, sl_fa, cu_fa,
        max_seqlen_q=16, softmax_scale=0.0883883476, is_local=False, window=1024,
        num_splits=1, fa4_out_f32=None, fa4_lse=lse_fa, out_bf16=out_bf16_fa,
    )
    assert fa4_calls[-1] == (1, torch.bfloat16, torch.Size([16, 48, 128]))
    assert gs_calls[-1] == torch.bfloat16

    sm103_tml_fa4_prefill_attention(
        q_fa, kv_fa, bias_fa, gate_fa, sink_fa, bt_fa, sl_fa, cu_fa,
        max_seqlen_q=16, softmax_scale=0.0883883476, is_local=False, window=1024,
        num_splits=4, fa4_out_f32=out_f32_fa, fa4_lse=lse_fa, out_bf16=out_bf16_fa,
    )
    assert fa4_calls[-1] == (4, torch.float32, torch.Size([16, 48, 128]))
    assert gs_calls[-1] == torch.float32

    # _bf16_linear selects cute-dsl (pdl=True) up to m <= 64 and cublaslt above 64.
    gemm_calls = []

    def fake_mm_bf16(a, b, *, out, backend, pdl=False, workspace_buffer=None, **kw):
        del a, b, workspace_buffer, kw
        gemm_calls.append((out.shape[0], backend, pdl))

    monkeypatch.setattr(dec_mod, "mm_bf16", fake_mm_bf16)
    ws = torch.empty(64, dtype=torch.uint8)
    w = torch.empty((128, 256), dtype=torch.bfloat16)
    for m, exp_backend, exp_pdl in (
        (1, "cute-dsl", True),
        (16, "cute-dsl", True),
        (64, "cute-dsl", True),
        (65, "cublaslt", False),
    ):
        _bf16_linear(torch.empty((m, 256), dtype=torch.bfloat16), w, ws)
        assert gemm_calls[-1] == (m, exp_backend, exp_pdl)

    # PreparedResidualMix selects _mixture_norm_split when tokens <= 64 and streams > 1.
    prep_calls = []
    launch_calls = []
    monkeypatch.setattr(
        res_mod,
        "prepare_triton",
        lambda kernel, args, grid, **opts: prep_calls.append((kernel, grid)) or SimpleNamespace(compiled=kernel),
    )
    monkeypatch.setattr(
        res_mod,
        "launch_triton",
        lambda kernel, compiled, args, grid, **opts: launch_calls.append((kernel, grid)),
    )
    for tokens, streams, exp_split in ((1, 3, True), (64, 3, True), (64, 1, False), (65, 3, False), (128, 3, False)):
        prep_calls.clear()
        launch_calls.clear()
        src = torch.empty((tokens, 128), dtype=torch.bfloat16)
        q = torch.empty((streams, 128), dtype=torch.float32)
        norms = tuple(torch.empty((128,), dtype=torch.bfloat16) for _ in range(streams))
        op = PreparedResidualMix(src, q, norms, sources=4, eps=1e-6, session=None, name="mix")
        op((src,) * 4)
        exp_kernel = _mixture_norm_split if exp_split else _mixture_norm
        exp_grid = (tokens, streams, 1) if exp_split else (tokens, 1, 1)
        assert prep_calls[-1] == (exp_kernel, exp_grid)
        assert launch_calls[-1] == (exp_kernel, exp_grid)

    # qr_clip_and_shear head-group tiling and PDL dispatch across T regimes.
    qr_launches = []

    class _FakeLauncher:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            def _run(*args, **kwargs):
                qr_launches.append((
                    self.name, grid, kwargs.get("BLOCK_H"), kwargs.get("launch_pdl"), kwargs.get("enable_fp_fusion")
                ))
            return _run

    monkeypatch.setattr(attn_mod, "_qr_clip_shear_kernel", _FakeLauncher("tiled"))
    monkeypatch.setattr(attn_mod, "_qr_clip_shear_loop_kernel", _FakeLauncher("loop"))
    for T, H, exp in (
        (1, 48, ("tiled", (1, 11, 3), 16, True, False)),
        (8, 48, ("tiled", (8, 11, 3), 16, True, False)),
        (64, 48, ("tiled", (64, 11, 3), 16, True, False)),
        (128, 48, ("tiled", (128, 11, 1), 64, True, False)),
        (256, 48, ("loop", (256, 3), 16, True, False)),
    ):
        qr_launches.clear()
        q_in = torch.empty((T, H, 128), dtype=torch.bfloat16)
        r_in = torch.empty((T, H, 16), dtype=torch.bfloat16)
        qs = torch.empty((H, 128), dtype=torch.bfloat16)
        rs = torch.empty((H, 16), dtype=torch.bfloat16)
        srel = torch.empty((8, 17, 1536), dtype=torch.bfloat16)
        idx = torch.zeros((T,), dtype=torch.int64)
        cu = torch.zeros((2,), dtype=torch.int32)
        sl = torch.ones((1,), dtype=torch.int32)
        qo = torch.empty((T, H, 128), dtype=torch.bfloat16)
        ro = torch.empty((T + 128, H, 1280), dtype=torch.bfloat16)
        qr_clip_and_shear(q_in, r_in, qs, rs, srel, idx, cu, sl, q_out=qo, rel_out=ro)
        assert qr_launches[-1] == exp

    # PreparedCausalConvolution validates residual addend and output contracts.
    import hyperflare_recipes.components.causal_convolution as conv_mod

    conv_pdl_flags = []

    class _FakeWrapTriton:
        def __getitem__(self, _grid):
            return lambda *a, **kw: conv_pdl_flags.append(kw.get("launch_pdl"))

    monkeypatch.setattr(conv_mod.torch.library, "wrap_triton", lambda fn: _FakeWrapTriton())
    monkeypatch.setattr(conv_mod, "record_numeric_tensor", lambda t: None)
    conv_obj = object.__new__(PreparedCausalConvolution)
    conv_obj.channels = 128
    conv_obj.width = 4
    conv_obj.dynamic_heads = 0
    conv_obj.scale = 5 ** -0.5
    conv_obj.weight = torch.zeros((128, 4), dtype=torch.float32)
    conv_obj.history = torch.zeros((2, 3, 128), dtype=torch.bfloat16)
    src_ok = torch.zeros((2, 128), dtype=torch.bfloat16)
    meta_stub = SimpleNamespace(
        requests=torch.zeros(2, dtype=torch.int64),
        positions=torch.zeros(2, dtype=torch.int64),
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        state_rows=torch.tensor([0, 1], dtype=torch.int64),
        starts=torch.zeros(2, dtype=torch.int64),
        lengths=torch.ones(2, dtype=torch.int32),
    )
    conv_obj(src_ok, meta_stub)
    conv_obj(src_ok, meta_stub, addend0=src_ok)
    conv_obj.forward_and_commit(src_ok, meta_stub)
    conv_obj.forward_and_commit(src_ok, meta_stub, addend0=src_ok, addend1=src_ok)
    assert conv_pdl_flags == [False, True, False, True]

    with pytest.raises(ValueError, match="addend1 requires addend0"):
        conv_obj(src_ok, meta_stub, addend1=src_ok)
    with pytest.raises(ValueError, match="contiguous BF16"):
        conv_obj(src_ok, meta_stub, addend0=torch.zeros((2, 256), dtype=torch.bfloat16)[:, :128])
    with pytest.raises(ValueError, match="output requires contiguous BF16"):
        conv_obj.forward_and_commit(src_ok, meta_stub, out=torch.zeros((2, 128), dtype=torch.float32))


_INTERPRETER_VERIFY_SCRIPT = r"""
from types import SimpleNamespace
import numpy as np
import torch
import triton
import triton.language as tl
import triton.runtime.interpreter as interp

_orig_convert = interp._convert_float


def _exact_convert_float(input, input_dtype, output_dtype, rounding_mode):
    if input_dtype == tl.float32 and output_dtype in (tl.bfloat16, tl.float8e4nv):
        t = torch.from_numpy(np.array(input, dtype=np.float32, copy=True))
        if output_dtype == tl.bfloat16:
            return t.to(torch.bfloat16).view(torch.uint16).numpy().astype(np.uint16)
        return t.to(torch.float8_e4m3fn).view(torch.uint8).numpy().astype(np.uint8)
    if input_dtype in (tl.bfloat16, tl.float8e4nv) and output_dtype == tl.float32:
        if input_dtype == tl.bfloat16:
            u = torch.from_numpy(np.array(input, dtype=np.uint16, copy=True)).view(torch.bfloat16)
        else:
            u = torch.from_numpy(np.array(input, dtype=np.uint8, copy=True)).view(torch.float8_e4m3fn)
        return u.to(torch.float32).numpy().astype(np.float32)
    return _orig_convert(input, input_dtype, output_dtype, rounding_mode)


interp._convert_float = _exact_convert_float
tl.extra.cuda.gdc_wait = lambda *a, **kw: None
tl.extra.cuda.gdc_launch_dependents = lambda *a, **kw: None
tl.extra.cuda.libdevice.tanh = lambda x: tl.where(
    tl.abs(x) < 1e-3,
    x - x * x * x / 3.0,
    tl.where(
        x >= 0.0,
        (1.0 - tl.exp(-2.0 * x)) / (1.0 + tl.exp(-2.0 * x)),
        (tl.exp(2.0 * x) - 1.0) / (tl.exp(2.0 * x) + 1.0),
    ),
)
tl.extra.cuda.libdevice.log = lambda x: tl.log(x)

import hyperflare_recipes.components.inkling2_sm103_attention as attn_mod
attn_mod._rsqrt_approx = lambda x: tl.where(x > 0, tl.rsqrt(x), 0.0)
attn_mod._sigmoid_fast = lambda x: tl.sigmoid(x)
attn_mod._ex2 = lambda x: tl.exp2(x)
attn_mod._lg2 = lambda x: tl.log2(x)

from hyperflare_recipes.components.causal_convolution import _forward, _forward_and_commit_decode
from hyperflare_recipes.components.inkling2_sm103_attention import (
    _clip_norm_write_kv_kernel,
    _gate_sink_kernel,
    _qr_clip_shear_kernel,
    _qr_clip_shear_loop_kernel,
    _rel_decode_combine_kernel,
    _retain_local_kv_bf16_kernel,
    _stage_local_kv_bf16_kernel,
    clip_norm_write_kv,
    compute_log_scaling_tau,
    fused_kv_conv_clip_write,
    rotated_ring_table,
    shift_rel_proj,
)
from hyperflare_recipes.components.recurrent_proposal import corrected_logits, recurrent_gate
from hyperflare_recipes.recipes.inkling2.arithmetic import l2_clip, residual_mix, rms_norm
from hyperflare_recipes.recipes.inkling2.attention import Columns
from hyperflare_recipes.recipes.inkling2.residual import _mixture, _mixture_norm, _mixture_norm_split
import hyperflare_recipes.recipes.inkling2_parallax.sm103_blocks as dec_mod
from hyperflare_recipes.recipes.inkling2_parallax.sm103_blocks import (
    PreparedSm103RecurrentProposalHead,
    _bias_corrected_logits_kernel,
    _dspark_block8_merge_kernel,
    _rotated_ring,
    _stage_draft_window_interleaved_kernel,
)

torch.manual_seed(2026)

# 1. srow == 0 active vs inactive (pos == -1 / count == 0 / srow == -1) KV write, stage, retain, & rotated_ring_table.
for is_fp8 in (False, True):
    kv_dtype = torch.float8_e4m3fn if is_fp8 else torch.bfloat16
    T_kv, HKV, D = 3, 2, 128
    ring_len, row_pages, page_tokens = 128, 3, 64
    kv_pool = torch.zeros(3 * row_pages, page_tokens, HKV, 2, D, dtype=kv_dtype)
    kv_orig = kv_pool.clone()
    k_tok = torch.randn(T_kv, HKV, D, dtype=torch.bfloat16) * 5.0
    v_tok = torch.randn(T_kv, HKV, D, dtype=torch.bfloat16) * 5.0
    positions = torch.tensor([5, -1, 10], dtype=torch.int64)
    requests = torch.tensor([0, 1, 2], dtype=torch.int64)
    state_rows = torch.tensor([0, 0, -1], dtype=torch.int64)
    _clip_norm_write_kv_kernel[(T_kv, HKV)](
        k_tok.reshape(T_kv, HKV * D), v_tok.reshape(T_kv, HKV * D), kv_pool,
        positions, positions, requests, state_rows,
        HKV * D, HKV * D, kv_pool.stride(0), kv_pool.stride(1), 0, 0,
        22.0, 1e-6,
        PAGE_TOKENS=page_tokens, RING_LEN=ring_len, ROW_PAGES=row_pages,
        HKV=HKV, D=D, BLOCK_D=128, IS_RING=True, IS_FP8=is_fp8,
    )
    k_exp0 = l2_clip(k_tok[0], 22.0, eps=1e-6)
    v_exp0 = rms_norm(v_tok[0], eps=1e-6)
    if is_fp8:
        k_exp0 = k_exp0.float().clamp(-448.0, 448.0).to(kv_dtype)
        v_exp0 = v_exp0.float().clamp(-448.0, 448.0).to(kv_dtype)
    assert torch.equal(kv_pool[0, 5, :, 0].view(torch.uint8), k_exp0.view(torch.uint8))
    assert torch.equal(kv_pool[0, 5, :, 1].view(torch.uint8), v_exp0.view(torch.uint8))
    assert torch.equal(kv_pool[0, 0].view(torch.uint8), kv_orig[0, 0].view(torch.uint8))
    assert torch.equal(kv_pool[row_pages:].view(torch.uint8), kv_orig[row_pages:].view(torch.uint8))

    kv_rings = torch.zeros(3, ring_len, HKV, 2, D, dtype=kv_dtype)
    counts = torch.tensor([2, 0, 1], dtype=torch.int32)
    starts_r = torch.tensor([0, 0, 0], dtype=torch.int64)
    qstarts_r = torch.tensor([0, 2, 2, 3], dtype=torch.int32)
    _retain_local_kv_bf16_kernel[(3, 2, HKV)](
        kv_rings, k_tok.reshape(T_kv, HKV * D), v_tok.reshape(T_kv, HKV * D),
        state_rows, starts_r, counts, qstarts_r,
        HKV * D, HKV * D, 22.0, 1e-6,
        RING_LEN=ring_len, RING_ROW_STRIDE=kv_rings.stride(0), RETAIN_W=2,
        HKV=HKV, D=D, MAX_TOKENS=T_kv, BLOCK_D=128, BLOCK_J=1, IS_FP8=is_fp8, CLIP_NORM=True,
    )
    assert (kv_rings[0, 0].float() != 0).any() and (kv_rings[0, 1].float() != 0).any()
    assert torch.equal(kv_rings[1:].view(torch.uint8), torch.zeros_like(kv_rings[1:]).view(torch.uint8))

    # Stage local KV with srow==0 active, count==0 inactive, and srow==-1 invalid.
    out_stage = torch.ones((3 * 2, page_tokens, HKV, 2, D), dtype=kv_dtype)
    out_lens = torch.full((3,), -1, dtype=torch.int32)
    _stage_local_kv_bf16_kernel[(3, 8, HKV)](
        kv_rings, k_tok.reshape(T_kv, HKV * D), v_tok.reshape(T_kv, HKV * D),
        state_rows, torch.tensor([2, 0, 2], dtype=torch.int64), counts, qstarts_r,
        out_stage, out_lens, HKV * D, HKV * D, 22.0, 1e-6,
        RING_LEN=ring_len, RING_ROW_STRIDE=kv_rings.stride(0), WINDOW=64, CAPACITY=128,
        HKV=HKV, D=D, MAX_TOKENS=T_kv, BLOCK_D=128, BLOCK_J=16, IS_FP8=is_fp8, CLIP_NORM=True,
    )
    assert out_lens.tolist() == [4, 0, 0]
    assert torch.equal(out_stage[2:].view(torch.uint8), torch.zeros_like(out_stage[2:]).view(torch.uint8))

m_rr = SimpleNamespace(
    starts=torch.tensor([0, 1500, 1086, 0], dtype=torch.int64),
    lengths=torch.tensor([1, 1, 8, 0], dtype=torch.int32),
    state_rows=torch.tensor([0, 2, 5, 0], dtype=torch.int64),
)
rr_pages = torch.empty((4, 18), dtype=torch.int32)
rr_lens = torch.empty((4,), dtype=torch.int32)
rotated_ring_table(m_rr.starts, m_rr.lengths, m_rr.state_rows, rr_pages, rr_lens, ring_len=1152, window=1024, row_pages=900)
ref_rr_pages, ref_rr_lens = _rotated_ring(m_rr, 1152, 1024, 900)
assert torch.equal(rr_pages, ref_rr_pages) and torch.equal(rr_lens, ref_rr_lens)

# 2. Non-contiguous gate / sink slices from Columns.split in _gate_sink_kernel & _rel_decode_combine_kernel.
T_g, H_g, D_g = 4, 48, 128
cols = Columns.of(True, H_g, 8, D_g, 4)
proj = torch.randn(T_g, cols.widths()[0], dtype=torch.bfloat16)
parts = cols.split([proj])
gate_nc = parts["gate"]
sink_nc = parts["sink"]
assert not gate_nc.is_contiguous() and not sink_nc.is_contiguous()
x_att = torch.randn(T_g, H_g, D_g, dtype=torch.bfloat16)
lse = torch.randn(H_g, T_g, dtype=torch.float32)
y_gs = torch.empty(T_g, H_g * D_g, dtype=torch.bfloat16)
_gate_sink_kernel[(T_g, triton.cdiv(H_g * D_g, 512))](
    x_att.reshape(T_g, H_g * D_g), gate_nc, lse, sink_nc, y_gs,
    H_g * D_g, gate_nc.stride(0), lse.stride(1), lse.stride(0), sink_nc.stride(0),
    H=H_g, D=D_g, BLOCK=512, enable_fp_fusion=False,
)
ref_gs = (
    x_att.float()
    * torch.sigmoid(gate_nc.view(T_g, H_g, D_g).float())
    * torch.sigmoid(lse.T[:, :, None] - sink_nc[:, :, None].float())
).to(torch.bfloat16).reshape(T_g, H_g * D_g)
assert torch.equal(y_gs, ref_gs)

o_part = torch.randn(4, T_g, H_g, D_g, dtype=torch.float32)
lse_part = torch.randn(4, T_g, H_g, dtype=torch.float32)
y_dc = torch.empty(T_g, H_g * D_g, dtype=torch.bfloat16)
lse_out = torch.empty(T_g, H_g, dtype=torch.float32)
seq_lens_dc = torch.tensor([256, 256], dtype=torch.int32)
cu_q_dc = torch.tensor([0, 2, 4], dtype=torch.int32)
_rel_decode_combine_kernel[(T_g, H_g, 1)](
    o_part, lse_part, gate_nc, sink_nc, y_dc, lse_out, seq_lens_dc, cu_q_dc, y_dc, y_dc,
    T_g, gate_nc.stride(0), sink_nc.stride(0),
    H=H_g, D=D_g, NUM_SPLITS=4, BLOCK_S=4, BLOCK_D=128, GATED=True, WRITE_LSE=True,
    WRITE_MXFP8=False, NUM_K_TILES=H_g,
    B=2, BLOCK_B=2, BLOCK_N=64, IS_LOCAL=False, DRAFT=False, WINDOW=1024,
)
w_dc = torch.exp2(lse_part - lse_part.max(0, keepdim=True).values)
w_sum = w_dc.sum(0, keepdim=True)
o_comb = (o_part * (w_dc / w_sum)[..., None]).sum(0)
lse_nat = (torch.log2(w_sum.squeeze(0)) + lse_part.max(0).values) * 0.6931471805599453
ref_dc = (
    o_comb
    * torch.sigmoid(gate_nc.view(T_g, H_g, D_g).float())
    * torch.sigmoid(lse_nat[:, :, None] - sink_nc[:, :, None].float())
).to(torch.bfloat16).reshape(T_g, H_g * D_g)
torch.testing.assert_close(y_dc, ref_dc, rtol=1e-3, atol=1e-3)

# 3. _mixture, _mixture_norm, and _mixture_norm_split exact parity.
for tokens in (1, 16, 64):
    for add in (False, True):
        sources = [torch.randn(tokens, 4608, dtype=torch.bfloat16) for _ in range(9)]
        q_mix = torch.randn(3, 4608, dtype=torch.float32) * (4608 ** -0.5)
        norms = [torch.randn(4608, dtype=torch.bfloat16) for _ in range(3)]
        addend = torch.randn(tokens, 4608, dtype=torch.bfloat16)
        out_mix = [torch.empty((tokens, 4608), dtype=torch.float32) for _ in range(3)]
        out_orig = [torch.empty_like(sources[0]) for _ in range(3)]
        out_split = [torch.empty_like(sources[0]) for _ in range(3)]
        opts = dict(
            HIDDEN=4608, SOURCES=9, STREAMS=3, ADD=add, ADD_STRIDE=4608,
            EPS=1e-6, BLOCK=8192, STRIDES=(4608,) * 9, num_warps=8, enable_fp_fusion=False,
        )
        _mixture[(tokens, 1, 1)](*sources, q_mix, *out_mix, addend, **opts)
        _mixture_norm[(tokens, 1, 1)](*sources, q_mix, *norms, *out_orig, addend, **opts)
        _mixture_norm_split[(tokens, 3, 1)](*sources, q_mix, *norms, *out_split, addend, **opts)
        ref_mix = residual_mix(sources, q_mix, addend=addend if add else None, eps=1e-6)
        for s_i in range(3):
            assert torch.equal(out_orig[s_i], out_split[s_i])
            torch.testing.assert_close(out_mix[s_i], ref_mix[s_i], rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(out_split[s_i], rms_norm(ref_mix[s_i], norms[s_i], eps=1e-6), rtol=1e-2, atol=1e-2)

# 4. Head-grouped _qr_clip_shear_kernel (BLOCK_H=16, H=48) & _qr_clip_shear_loop_kernel parity vs BLOCK_H=64.
for has_tau in (False, True):
    T_q, H_q, D_q, D_REL, E = 4, 48, 128, 16, 1024
    q_in = torch.randn(T_q, H_q, D_q, dtype=torch.bfloat16)
    r_in = torch.randn(T_q, H_q, D_REL, dtype=torch.bfloat16)
    qs = torch.randn(H_q, D_q, dtype=torch.bfloat16)
    rs = torch.randn(H_q, D_REL, dtype=torch.bfloat16)
    tau = torch.rand(T_q, dtype=torch.float32) + 0.5
    s_rel = shift_rel_proj(torch.randn(D_REL, E, dtype=torch.bfloat16), is_local=True)
    seq_idx = torch.tensor([0, 0, 1, 1], dtype=torch.int64)
    cu_q = torch.tensor([0, 2, 4], dtype=torch.int32)
    seqlens = torch.tensor([10, 50], dtype=torch.int32)
    q_o1 = torch.empty(T_q, H_q, D_q, dtype=torch.float8_e4m3fn)
    r_o1 = torch.empty(T_q + 128, H_q, E + 256, dtype=torch.bfloat16)
    q_o2 = torch.empty_like(q_o1)
    r_o2 = torch.empty_like(r_o1)
    q_o3 = torch.empty_like(q_o1)
    r_o3 = torch.empty_like(r_o1)
    chunks = (E + 256) // 128
    _qr_clip_shear_kernel[(T_q, 1 + chunks, 3)](
        q_in.reshape(T_q, -1), r_in.reshape(T_q, -1), qs, rs, tau, s_rel,
        q_o1, r_o1, seq_idx, cu_q, seqlens, T_q, H_q * D_q, H_q * D_REL,
        22.627416997969522, 8.0, 1e-6, H=H_q, D=D_q, D_REL=D_REL, E=E, W=s_rel.shape[-1],
        HAS_TAU=has_tau, BLOCK_H=16, BLOCK_E=128, enable_fp_fusion=False,
    )
    _qr_clip_shear_kernel[(T_q, 1 + chunks, 1)](
        q_in.reshape(T_q, -1), r_in.reshape(T_q, -1), qs, rs, tau, s_rel,
        q_o2, r_o2, seq_idx, cu_q, seqlens, T_q, H_q * D_q, H_q * D_REL,
        22.627416997969522, 8.0, 1e-6, H=H_q, D=D_q, D_REL=D_REL, E=E, W=s_rel.shape[-1],
        HAS_TAU=has_tau, BLOCK_H=64, BLOCK_E=128, enable_fp_fusion=False,
    )
    _qr_clip_shear_loop_kernel[(T_q,)](
        q_in.reshape(T_q, -1), r_in.reshape(T_q, -1), qs, rs, tau, s_rel,
        q_o3, r_o3, seq_idx, cu_q, seqlens, T_q, H_q * D_q, H_q * D_REL,
        22.627416997969522, 8.0, 1e-6, H=H_q, D=D_q, D_REL=D_REL, E=E, W=s_rel.shape[-1],
        CHUNKS=chunks, HAS_TAU=has_tau, BLOCK_H=64, BLOCK_E=128, enable_fp_fusion=False,
    )
    assert torch.equal(q_o1.view(torch.uint8), q_o2.view(torch.uint8))
    assert torch.equal(q_o1.view(torch.uint8), q_o3.view(torch.uint8))
    assert torch.equal(r_o1[:T_q], r_o2[:T_q])
    assert torch.equal(r_o1[:T_q], r_o3[:T_q])

# 5. Fused causal_convolution (addend0, addend1) across active and inactive rows.
T_c, R_c, C_c, W_c = 4, 4, 256, 4
x_c = torch.randn(T_c, C_c, dtype=torch.bfloat16)
w_c = torch.randn(C_c, W_c, dtype=torch.float32)
h_c = torch.randn(6, W_c - 1, C_c, dtype=torch.bfloat16)
a0_c = torch.randn(T_c, C_c, dtype=torch.bfloat16)
a1_c = torch.randn(T_c, C_c, dtype=torch.bfloat16)
lengths_c = torch.tensor([1, 0, 1, 0], dtype=torch.int32)
qstart_c = torch.tensor([0, 1, 1, 2, 2], dtype=torch.int32)
starts_c = torch.tensor([2, 0, 5, 0], dtype=torch.int32)
slots_c = torch.tensor([0, 2, -1, 4], dtype=torch.int64)
reqs_c = torch.tensor([0, 2, -1, -1], dtype=torch.int32)
pos_c = torch.tensor([2, 5, -1, -1], dtype=torch.int64)
slots_valid_c = torch.tensor([0, 2, 3, 4], dtype=torch.int64)
for has_add1 in (False, True):
    y_unfused = torch.empty_like(x_c)
    prev_c = torch.empty(R_c, W_c - 1, C_c, dtype=torch.bfloat16)
    _forward[(T_c, 2)](
        x_c, w_c, x_c, h_c.clone(), reqs_c, pos_c, qstart_c, slots_valid_c, y_unfused, prev_c, a0_c, a1_c,
        T_c, R_c, C_c, W_c, C_c, W_c, 1, 0, 0, 0, h_c.stride(0), h_c.stride(1),
        False, 1, (W_c + 1) ** -0.5, 128, False, False, enable_fp_fusion=False,
    )
    if has_add1:
        expected_c = (a0_c.float() + a1_c.float()) + y_unfused.float()
    else:
        expected_c = a0_c.float() + y_unfused.float()
    expected_c = expected_c.to(torch.bfloat16)

    y_fwd = torch.empty_like(x_c)
    _forward[(T_c, 2)](
        x_c, w_c, x_c, h_c.clone(), reqs_c, pos_c, qstart_c, slots_valid_c, y_fwd, prev_c, a0_c, a1_c,
        T_c, R_c, C_c, W_c, C_c, W_c, 1, 0, 0, 0, h_c.stride(0), h_c.stride(1),
        False, 1, (W_c + 1) ** -0.5, 128, True, has_add1, enable_fp_fusion=False,
    )
    assert torch.equal(y_fwd, expected_c)

    y_dec = torch.empty_like(x_c)
    h_dec = h_c.clone()
    _forward_and_commit_decode[(R_c, 2)](
        x_c, w_c, x_c, h_dec, starts_c, qstart_c, slots_valid_c, lengths_c, y_dec, a0_c, a1_c,
        T_c, R_c, C_c, W_c, C_c, W_c, 1, 0, 0, 0, h_dec.stride(0), h_dec.stride(1),
        False, 1, (W_c + 1) ** -0.5, 128, True, has_add1, enable_fp_fusion=False,
    )
    assert torch.equal(y_dec, expected_c)

    # Active-length request with invalid slot < 0 must zero conv contribution and preserve history.
    y_slot_neg = torch.empty_like(x_c)
    h_slot_neg = h_c.clone()
    _forward_and_commit_decode[(R_c, 2)](
        x_c, w_c, x_c, h_slot_neg, starts_c, qstart_c, slots_c, lengths_c, y_slot_neg, a0_c, a1_c,
        T_c, R_c, C_c, W_c, C_c, W_c, 1, 0, 0, 0, h_slot_neg.stride(0), h_slot_neg.stride(1),
        False, 1, (W_c + 1) ** -0.5, 128, True, has_add1, enable_fp_fusion=False,
    )
    expected_neg_row1 = (a0_c[1].float() + (a1_c[1].float() if has_add1 else 0.0)).to(torch.bfloat16)
    assert torch.equal(y_slot_neg[1], expected_neg_row1)
    assert torch.equal(h_slot_neg[3], h_c[3])

# 6. _dspark_block8_merge_kernel parity (finite lse_p and lse_p == -inf with NaN o_p).
B_d, H_d, HKV_d, W_d, D_d = 2, 8, 2, 8, 128
q_d = torch.randn(B_d * W_d, H_d, D_d, dtype=torch.bfloat16)
k_d = torch.randn(B_d * W_d, HKV_d, D_d, dtype=torch.bfloat16)
v_d = torch.randn(B_d * W_d, HKV_d, D_d, dtype=torch.bfloat16)
o_p = torch.randn(B_d * W_d, H_d, D_d, dtype=torch.bfloat16)
lse_p = torch.randn(B_d * W_d, H_d, dtype=torch.float32)
lse_p[W_d:] = float("-inf")
o_p[W_d:] = float("nan")
o_merged = o_p.clone()
_dspark_block8_merge_kernel[(B_d, H_d)](
    q_d, k_d, v_d, o_merged, lse_p,
    q_d.stride(0), q_d.stride(1), k_d.stride(0), k_d.stride(1), v_d.stride(0), v_d.stride(1),
    o_merged.stride(0), o_merged.stride(1), lse_p.stride(0), D_d ** -0.5,
    H=H_d, HKV=HKV_d, W=W_d, D=D_d,
)
q_ref = q_d.view(B_d, W_d, H_d, D_d).float()
k_ref = k_d.view(B_d, W_d, HKV_d, D_d).repeat_interleave(H_d // HKV_d, dim=2).float()
v_ref = v_d.view(B_d, W_d, HKV_d, D_d).repeat_interleave(H_d // HKV_d, dim=2).float()
scores_d = torch.einsum("bqhd,bkhd->bhqk", q_ref, k_ref) * (D_d ** -0.5)
lse_b = torch.logsumexp(scores_d, dim=-1).permute(0, 2, 1).reshape(B_d * W_d, H_d)
o_b = torch.einsum("bhqk,bkhd->bqhd", torch.softmax(scores_d, dim=-1), v_ref).reshape(B_d * W_d, H_d, D_d)
w_p = torch.where(lse_p == float("-inf"), 0.0, torch.sigmoid(lse_p - lse_b))[:, :, None]
o_p_safe = torch.where((lse_p == float("-inf"))[:, :, None], 0.0, o_p.float())
ref_merged = torch.where((lse_p == float("-inf"))[:, :, None], o_b, w_p * o_p_safe + (1.0 - w_p) * o_b).to(torch.bfloat16)
assert not torch.isnan(o_merged).any()
torch.testing.assert_close(o_merged, ref_merged, rtol=1e-2, atol=2e-2)

# 7. _stage_draft_window_interleaved_kernel parity (BF16 & FP8 with non-unit outer stride + srow==-1 guard).
for dtype in (torch.bfloat16, torch.float8_e4m3fn):
    rows_s, win_s, hkv_s, dim_s, pages_s = 4, 128, 8, 128, 3
    row_bytes = win_s * hkv_s * 2 * dim_s * dtype.itemsize + 512
    backing = torch.zeros(4, row_bytes, dtype=torch.uint8)
    hist_s = backing[:, :win_s * hkv_s * 2 * dim_s * dtype.itemsize].view(dtype).view(4, win_s, hkv_s, 2, dim_s)
    if dtype == torch.bfloat16:
        hist_s.copy_(torch.randn_like(hist_s))
    else:
        hist_s.copy_(torch.randn(4, win_s, hkv_s, 2, dim_s).clamp(-448, 448).to(dtype))
    k_s_in = torch.randn(16, hkv_s, dim_s, dtype=torch.bfloat16) * 500
    v_s_in = torch.randn(16, hkv_s, dim_s, dtype=torch.bfloat16) * 500
    starts_s = torch.tensor([130, 0, 5, 10], dtype=torch.int64)
    lengths_s = torch.tensor([8, 0, 8, 0], dtype=torch.int32)
    srows_s = torch.tensor([0, 2, 3, -1], dtype=torch.int64)
    qstart_s = torch.tensor([0, 8, 8, 16, 16], dtype=torch.int32)
    out_s = torch.empty(rows_s * pages_s, 64, hkv_s, 2, dim_s, dtype=dtype)
    _stage_draft_window_interleaved_kernel[(rows_s, (pages_s * 64 + 15) // 16, hkv_s)](
        hist_s, k_s_in, v_s_in, srows_s, starts_s, lengths_s, qstart_s, out_s,
        k_s_in.stride(0), k_s_in.stride(1), v_s_in.stride(0), v_s_in.stride(1), hist_s.stride(0),
        WINDOW=win_s, CAP=pages_s * 64, HKV=hkv_s, D=dim_s, MAX_TOKENS=16,
        BLOCK_D=128, BLOCK_J=16, IS_FP8=(dtype == torch.float8_e4m3fn), enable_fp_fusion=False,
    )
    cap_s = pages_s * 64
    offsets_s = torch.arange(cap_s)[None]
    prefix_s = starts_s.clamp(max=win_s)[:, None]
    positions_s = starts_s[:, None] - prefix_s + offsets_s
    safe_srows = srows_s.clamp_min(0)
    previous_s = hist_s[safe_srows[:, None], positions_s.remainder(win_s)]
    indices_s = (qstart_s[:-1, None] + offsets_s - prefix_s).clamp(0, k_s_in.shape[0] - 1)
    if dtype == torch.float8_e4m3fn:
        k_ref_s = k_s_in.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        v_ref_s = v_s_in.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        zero_s = torch.zeros((), dtype=torch.float8_e4m3fn)
    else:
        k_ref_s, v_ref_s = k_s_in, v_s_in
        zero_s = torch.zeros((), dtype=dtype)
    current_s = torch.stack((k_ref_s[indices_s], v_ref_s[indices_s]), dim=-2)
    valid_s = (lengths_s[:, None] > 0) & (srows_s[:, None] >= 0) & (offsets_s < prefix_s + lengths_s[:, None])
    ref_stage = torch.where(
        valid_s[:, :, None, None, None],
        torch.where((offsets_s < prefix_s)[:, :, None, None, None], previous_s, current_s),
        zero_s,
    ).view(rows_s * pages_s, 64, hkv_s, 2, dim_s)
    assert torch.equal(out_s.view(torch.uint8), ref_stage.view(torch.uint8))

# 8. _bias_corrected_logits_kernel exact V = 200064 non-power-of-2 vocabulary coverage (including tail [199680..200064)).
B_v, V_np2 = 2, 200064
corr_v = torch.randn(B_v, V_np2, dtype=torch.bfloat16)
hb_v = torch.randn(V_np2, dtype=torch.bfloat16)
base_v_backing = torch.randn(B_v, 2, V_np2, dtype=torch.bfloat16)
base_v = base_v_backing[:, 1]  # strided along dim 0
out_v = torch.full((B_v, V_np2), -999.0, dtype=torch.bfloat16)
_bias_corrected_logits_kernel[(B_v, triton.cdiv(V_np2, 1024))](
    corr_v, hb_v, base_v, out_v,
    corr_v.stride(0), base_v.stride(0), out_v.stride(0), 30.0,
    V=V_np2, BLOCK=1024, enable_fp_fusion=False,
)
ref_v = corrected_logits(base_v, corr_v + hb_v, 30.0)
assert torch.equal(out_v, ref_v)
assert torch.equal(out_v[:, 199680:], ref_v[:, 199680:])

# 9. PreparedSm103RecurrentProposalHead 7-step parity + context caching + in-place mutation invalidation.
B_r, rank_r, hid_r, vocab_r = 2, 256, 384, 2050
w_emb = torch.randn(vocab_r, rank_r, dtype=torch.bfloat16) * 0.1
w_state = torch.randn(3 * rank_r, 2 * rank_r, dtype=torch.bfloat16) * 0.05
w_ctx = torch.randn(3 * rank_r, 2 * hid_r, dtype=torch.bfloat16) * 0.05
bias_ctx = torch.randn(3 * rank_r, dtype=torch.float32) * 0.1
w_head = torch.randn(vocab_r, rank_r, dtype=torch.bfloat16) * 0.05
bias_head = torch.randn(vocab_r, dtype=torch.bfloat16) * 0.05
weights_r = SimpleNamespace(
    embedding=w_emb, state_weight=w_state, context_weight=w_ctx,
    bias=bias_ctx, head=w_head, head_bias=bias_head, softcap=30.0,
)

mm_log = []


def cpu_mm_bf16(a, b, *, out, out_dtype=torch.bfloat16, backend="cublaslt", workspace_buffer=None, **kw):
    del backend, workspace_buffer, kw
    mm_log.append(tuple(a.shape) + tuple(b.shape))
    out.copy_(torch.matmul(a.float(), b.float()).to(out_dtype))


def cpu_prepare_projection(latent_ex, weight, correction, *, bias=None, session=None, name=None, workspace=None):
    del latent_ex, correction, bias, session, name, workspace

    class _Proj:
        def functional(self, *, session=None):
            del session
            return self

        def __call__(self, x):
            return torch.matmul(x.float(), weight.T.float()).to(torch.bfloat16)

    return _Proj()


dec_mod.mm_bf16 = cpu_mm_bf16
dec_mod.prepare_projection = cpu_prepare_projection
shared_r = {"mm_workspace": torch.zeros((64,), dtype=torch.uint8)}
rec_head = PreparedSm103RecurrentProposalHead(
    weights_r, torch.zeros(B_r, dtype=torch.int64), session=None, name="rec", shared_scratch=shared_r
)
rec_head2 = PreparedSm103RecurrentProposalHead(
    weights_r, torch.zeros(B_r, dtype=torch.int64), session=None, name="rec2", shared_scratch=shared_r
)
assert rec_head.w_hidden.data_ptr() == rec_head2.w_hidden.data_ptr()
assert rec_head.w_context.data_ptr() == rec_head2.w_context.data_ptr()

context = torch.randn(B_r, hid_r, dtype=torch.bfloat16)
h_seq = torch.randn(B_r, 8, hid_r, dtype=torch.bfloat16)
base_seq = torch.randn(B_r, 8, vocab_r, dtype=torch.bfloat16)
tok_seq = torch.randint(-2, vocab_r + 3, (7, B_r), dtype=torch.int64)

mm_log.clear()
state = rec_head.begin(context)
ref_state = torch.zeros((B_r, rank_r), dtype=torch.bfloat16)
assert len(mm_log) == 1

for step_idx in range(7):
    h_i = h_seq[:, step_idx + 1].contiguous()
    base_i = base_seq[:, step_idx + 1]
    tok_i = tok_seq[step_idx]
    state, logits = rec_head.step(state, tok_i, h_i, context, base_i)

    hid_p = torch.matmul(h_i.float(), w_ctx[:, :hid_r].T.float())
    ctx_p = torch.matmul(context.float(), w_ctx[:, hid_r:].T.float()) + bias_ctx
    emb_i = w_emb[tok_i.clamp(0, vocab_r - 1)]
    dyn_p = torch.matmul(torch.cat((ref_state, emb_i), dim=-1).float(), w_state.T.float())
    ref_state, ref_latent = recurrent_gate(dyn_p + (hid_p + ctx_p), ref_state)
    ref_corr = torch.matmul(ref_latent.float(), w_head.T.float()).to(torch.bfloat16) + bias_head
    ref_logits = corrected_logits(base_i, ref_corr, 30.0)

    assert torch.equal(state, ref_state)
    assert torch.equal(logits, ref_logits)

assert len(mm_log) == 1 + 2 * 7

# In-place mutation of the same context buffer increments _version and triggers safe recomputation.
context.copy_(torch.randn_like(context))
state3, logits3 = rec_head.step(state, tok_seq[0], h_seq[:, 1].contiguous(), context, base_seq[:, 1])
hid_p3 = torch.matmul(h_seq[:, 1].float(), w_ctx[:, :hid_r].T.float())
ctx_p3 = torch.matmul(context.float(), w_ctx[:, hid_r:].T.float()) + bias_ctx
dyn_p3 = torch.matmul(torch.cat((ref_state, w_emb[tok_seq[0].clamp(0, vocab_r - 1)]), dim=-1).float(), w_state.T.float())
ref_s3, ref_l3 = recurrent_gate(dyn_p3 + (hid_p3 + ctx_p3), ref_state)
ref_c3 = torch.matmul(ref_l3.float(), w_head.T.float()).to(torch.bfloat16) + bias_head
assert torch.equal(state3, ref_s3)
assert torch.equal(logits3, corrected_logits(base_seq[:, 1], ref_c3, 30.0))
assert len(mm_log) == 1 + 2 * 7 + 3

# 10. _softcap_mask_logits_inplace_kernel exact softcap + padded tail -inf mask at V_total=201024, valid=200058.
from hyperflare_recipes.recipes.inkling2_parallax.sm103_blocks import (
    _softcap_mask_logits_inplace_kernel,
    _dspark_context_slots_kernel,
    _dspark_mix_features_rmsnorm_kernel,
    _dspark_ctx_kv_norm_rope_write_kernel,
    _dspark_qkv_rmsnorm_rope_kernel,
    _dspark_add_rmsnorm_kernel,
    _dspark_embed_norm_mask_kernel,
)
from hyperflare_recipes.recipes.inkling2.dspark_state import context_slots, mix_features, rotary
from hyperflare_recipes.components.inkling2_sm103_attention import write_kv_interleaved

logits_sc = torch.randn(4, 201024, dtype=torch.float32) * 45.0
ref_sc = 30.0 * torch.tanh(logits_sc[:, :200058] / 30.0)
_softcap_mask_logits_inplace_kernel[(4, triton.cdiv(201024, 1024))](
    logits_sc, logits_sc.stride(0), 30.0, 200058, TOTAL_V=201024, BLOCK=1024, enable_fp_fusion=False,
)
assert torch.allclose(logits_sc[:, :200058], ref_sc, atol=1e-5, rtol=1e-5)
assert (logits_sc[:, 200058:] == float("-inf")).all()
assert not torch.isnan(logits_sc).any()

# 11. DSpark fused Triton kernels: context_slots, mix_features, ctx KV norm+RoPE+write, QKV norm+RoPE, add+RMSNorm, embed+mask.
M_ds, B_ds, H_ds, TAPS_ds = 16, 2, 256, 5
meta_ds = SimpleNamespace(
    positions=torch.tensor([0, 1, 2, 3, 4, 5, -1, -1, 100, 101, 102, -1, -1, -1, -1, -1], dtype=torch.int64),
    requests=torch.tensor([0] * 8 + [1] * 8, dtype=torch.int64),
    starts=torch.tensor([0, 100], dtype=torch.int64),
    state_rows=torch.tensor([1, 2], dtype=torch.int64),
    query_start_loc=torch.tensor([0, 8, 16], dtype=torch.int32),
    token_page_table=torch.tensor([[3, 4]] * 8 + [[5, 6]] * 8, dtype=torch.int32),
)
counts_ds = torch.tensor([5, 2], dtype=torch.int64)
ref_full = context_slots(meta_ds, counts_ds, page_tokens=64)
ref_loc = context_slots(meta_ds, counts_ds, window=4, page_tokens=64)
out_full = torch.empty((M_ds,), dtype=torch.int64)
out_loc = torch.empty((M_ds,), dtype=torch.int64)
_dspark_context_slots_kernel[(1,)](
    meta_ds.positions, meta_ds.requests, meta_ds.starts, counts_ds, meta_ds.state_rows,
    meta_ds.token_page_table, out_full, out_loc, meta_ds.token_page_table.stride(0), M_ds,
    NUM_BLOCKS=2, PAGE_TOKENS=64, WINDOW=4, COMPUTE_LOCAL=True, BLOCK=256,
)
assert torch.equal(out_full, ref_full)
assert torch.equal(out_loc, ref_loc)

aux_ds = torch.randn(M_ds, TAPS_ds, H_ds, dtype=torch.bfloat16)
alpha_ds = torch.randn(TAPS_ds, dtype=torch.bfloat16)
w_mix = torch.randn(H_ds, dtype=torch.bfloat16)
ref_mix = mix_features(aux_ds, alpha_ds, w_mix, 1e-6)
out_mix = torch.empty((M_ds, H_ds), dtype=torch.bfloat16)
_dspark_mix_features_rmsnorm_kernel[(M_ds,)](
    aux_ds, alpha_ds, w_mix, out_mix, meta_ds.query_start_loc, counts_ds, meta_ds.state_rows,
    aux_ds.stride(0), aux_ds.stride(1), out_mix.stride(0), 1e-6,
    MAX_ROWS=M_ds, TAPS=TAPS_ds, H=H_ds, BLOCK_H=256, GATHER_LAST=False, enable_fp_fusion=False,
)
assert torch.allclose(out_mix.float(), ref_mix.float(), atol=2e-2, rtol=1e-2)

rnn_dst = torch.zeros((4, H_ds), dtype=torch.bfloat16)
_dspark_mix_features_rmsnorm_kernel[(B_ds,)](
    aux_ds, alpha_ds, w_mix, rnn_dst, meta_ds.query_start_loc, counts_ds, meta_ds.state_rows,
    aux_ds.stride(0), aux_ds.stride(1), rnn_dst.stride(0), 1e-6,
    MAX_ROWS=M_ds, TAPS=TAPS_ds, H=H_ds, BLOCK_H=256, GATHER_LAST=True, enable_fp_fusion=False,
)
idx_last = (meta_ds.query_start_loc[:-1].long() + counts_ds - 1).clamp(0, M_ds - 1)
ref_last = mix_features(aux_ds[idx_last], alpha_ds, w_mix, 1e-6)
assert torch.allclose(rnn_dst[1].float(), ref_last[0].float(), atol=2e-2, rtol=1e-2)
assert torch.allclose(rnn_dst[2].float(), ref_last[1].float(), atol=2e-2, rtol=1e-2)
assert (rnn_dst[0] == 0).all()

HQ_ds, HKV_ds, D_ds = 4, 2, 128
qkv_ds = torch.randn(M_ds, (HQ_ds + 2 * HKV_ds) * D_ds, dtype=torch.bfloat16)
qn_w = torch.randn(D_ds, dtype=torch.bfloat16)
kn_w = torch.randn(D_ds, dtype=torch.bfloat16)
inv_ds = 1.0 / (10000.0 ** (torch.arange(0, 64, dtype=torch.float32) / 64.0))
q_out_ds = torch.empty((M_ds, HQ_ds, D_ds), dtype=torch.bfloat16)
k_out_ds = torch.empty((M_ds, HKV_ds, D_ds), dtype=torch.bfloat16)
_dspark_qkv_rmsnorm_rope_kernel[(M_ds, HQ_ds + HKV_ds)](
    qkv_ds, qn_w, kn_w, meta_ds.positions, inv_ds, q_out_ds, k_out_ds,
    qkv_ds.stride(0), 1e-6, HQ=HQ_ds, HKV=HKV_ds, D=128, HALF=64, enable_fp_fusion=False,
)
def _ref_rmsnorm(x, w):
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6) * w.float()).bfloat16()
q_s, k_s, _ = qkv_ds.split((HQ_ds * D_ds, HKV_ds * D_ds, HKV_ds * D_ds), -1)
q_ref = rotary(_ref_rmsnorm(q_s.reshape(-1, D_ds), qn_w).view(M_ds, HQ_ds, D_ds), meta_ds.positions, inv_ds)
k_ref = rotary(_ref_rmsnorm(k_s.reshape(-1, D_ds), kn_w).view(M_ds, HKV_ds, D_ds), meta_ds.positions, inv_ds)
assert torch.allclose(q_out_ds.float(), q_ref.float(), atol=2e-2, rtol=1e-2)
assert torch.allclose(k_out_ds.float(), k_ref.float(), atol=2e-2, rtol=1e-2)

kv_ctx = torch.randn(M_ds, 2 * HKV_ds * D_ds, dtype=torch.bfloat16)
pool_fp8 = torch.zeros((8, 64, HKV_ds, 2, D_ds), dtype=torch.float8_e4m3fn)
pool_ref = torch.zeros_like(pool_fp8)
_dspark_ctx_kv_norm_rope_write_kernel[(M_ds, HKV_ds)](
    kv_ctx, kn_w, meta_ds.positions, inv_ds, pool_fp8, out_full,
    kv_ctx.stride(0), pool_fp8.stride(0), pool_fp8.stride(1), 1e-6,
    ROW_LEN=64, HKV=HKV_ds, D=128, HALF=64, IS_FP8=True, enable_fp_fusion=False,
)
kc, vc = kv_ctx.chunk(2, -1)
kc_ref = rotary(_ref_rmsnorm(kc.contiguous().view(-1, D_ds), kn_w).view(M_ds, HKV_ds, D_ds), meta_ds.positions, inv_ds)
write_kv_interleaved(kc_ref, vc.contiguous().view(M_ds, HKV_ds, D_ds), pool_ref, out_full)
assert torch.allclose(pool_fp8.float(), pool_ref.float(), atol=0.25, rtol=2e-2)

# Add+RMSNorm & Embed+Norm+Mask
a_ds = torch.randn(M_ds, H_ds, dtype=torch.bfloat16)
b_ds = torch.randn(M_ds, H_ds, dtype=torch.bfloat16)
sum_ds = torch.empty_like(a_ds)
nrm_ds = torch.empty_like(a_ds)
_dspark_add_rmsnorm_kernel[(M_ds,)](
    a_ds, b_ds, w_mix, sum_ds, nrm_ds, meta_ds.positions,
    a_ds.stride(0), b_ds.stride(0), sum_ds.stride(0), nrm_ds.stride(0), 1e-6,
    H=H_ds, BLOCK_H=256, HAS_B=True, WRITE_SUM=True, GATHER_SAMPLES=False, enable_fp_fusion=False,
)
ref_sum = (a_ds.float() + b_ds.float()).bfloat16()
assert torch.equal(sum_ds, ref_sum)
assert torch.allclose(nrm_ds.float(), _ref_rmsnorm(ref_sum, w_mix).float(), atol=2e-2, rtol=1e-2)

emb_w = torch.randn(64, H_ds, dtype=torch.bfloat16)
mask_emb = torch.randn(H_ds, dtype=torch.bfloat16)
ids_ds = torch.tensor([5, 1, 2, 3, 4, 5, 6, 7, -1, 9, 10, 11, 12, 13, 14, 15], dtype=torch.int64)
emb_out = torch.empty((M_ds, H_ds), dtype=torch.bfloat16)
_dspark_embed_norm_mask_kernel[(M_ds,)](
    ids_ds, emb_w, w_mix, mask_emb, emb_out, emb_w.stride(0), emb_out.stride(0), 1e-6,
    VOCAB=64, BLOCK_SIZE=8, H=H_ds, BLOCK_H=256, enable_fp_fusion=False,
)
assert torch.allclose(emb_out[0].float(), _ref_rmsnorm(emb_w[5:6], w_mix)[0].float(), atol=2e-2, rtol=1e-2)
assert torch.equal(emb_out[8], torch.zeros(H_ds, dtype=torch.bfloat16))
assert torch.equal(emb_out[1], mask_emb)

# 12. fused_kv_conv_clip_write bit-exact parity vs unfused causal_convolution + compute_log_scaling_tau + clip_norm_write_kv.
from hyperflare_recipes.components.causal_convolution import PreparedCausalConvolution
for is_local in (True, False):
    for is_decode in (True, False):
        R_f, T_f, HKV_f, D_f, W_f = (2, 2, 2, 128, 4) if is_decode else (2, 5, 2, 128, 4)
        CH_f = HKV_f * D_f
        k_raw_f = torch.randn((T_f, CH_f), dtype=torch.bfloat16)
        v_raw_f = torch.randn((T_f, CH_f), dtype=torch.bfloat16)
        kw_f = torch.randn((W_f, CH_f) if not is_local else (CH_f, W_f), dtype=torch.float32) * 0.2
        vw_f = torch.randn((W_f, CH_f) if not is_local else (CH_f, W_f), dtype=torch.float32) * 0.2
        k_dyn_f = None if is_local else torch.randn((T_f, HKV_f, W_f), dtype=torch.bfloat16) * 0.1
        v_dyn_f = None if is_local else torch.randn((T_f, HKV_f, W_f), dtype=torch.bfloat16) * 0.1
        kh_ref = torch.randn((3, W_f - 1, CH_f), dtype=torch.bfloat16)
        vh_ref = torch.randn((3, W_f - 1, CH_f), dtype=torch.bfloat16)
        kh_fused, vh_fused = kh_ref.clone(), vh_ref.clone()
        pool_ref = torch.zeros((60, 64, HKV_f, 2, D_f), dtype=torch.float8_e4m3fn)
        pool_fused = pool_ref.clone()
        if is_decode:
            m_f = SimpleNamespace(
                requests=torch.tensor([0, 1], dtype=torch.int64),
                positions=torch.tensor([10, 0], dtype=torch.int64),
                starts=torch.tensor([10, 0], dtype=torch.int64),
                lengths=torch.tensor([1, 1], dtype=torch.int32),
                query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
                state_rows=torch.tensor([0, 2], dtype=torch.int64),
                token_page_table=torch.tensor([[1, 2], [3, 4]], dtype=torch.int32),
            )
        else:
            m_f = SimpleNamespace(
                requests=torch.tensor([0, 0, 0, 1, 1], dtype=torch.int64),
                positions=torch.tensor([10, 11, 12, 0, -1], dtype=torch.int64),
                starts=torch.tensor([10, 0], dtype=torch.int64),
                lengths=torch.tensor([3, 1], dtype=torch.int32),
                query_start_loc=torch.tensor([0, 3, 4], dtype=torch.int32),
                state_rows=torch.tensor([0, 2], dtype=torch.int64),
                token_page_table=torch.tensor(
                    [[1, 2], [1, 2], [1, 2], [3, 4], [3, 4]], dtype=torch.int32
                ),
            )
        dyn_h = 0 if is_local else HKV_f
        def _cpu_conv(w, h):
            c = object.__new__(PreparedCausalConvolution)
            c.channels = CH_f
            c.width = W_f
            c.dynamic_heads = dyn_h
            c.scale = (W_f * (2 if dyn_h else 1) + 1) ** -0.5
            c.weight = w
            c.history = h
            c._sm103_ext = None
            return c
        kc = _cpu_conv(kw_f, kh_ref)
        vc = _cpu_conv(vw_f, vh_ref)
        if is_decode:
            k_unfused = kc.forward_and_commit(k_raw_f, m_f, dynamic=k_dyn_f)
            v_unfused = vc.forward_and_commit(v_raw_f, m_f, dynamic=v_dyn_f)
            kp_ref = vp_ref = None
        else:
            k_unfused, kp_ref = kc(k_raw_f, m_f, dynamic=k_dyn_f)
            v_unfused, vp_ref = vc(v_raw_f, m_f, dynamic=v_dyn_f)
        tau_ref = None if is_local else compute_log_scaling_tau(m_f.positions, 4096, 0.1)
        tau_fused = None if is_local else torch.empty_like(tau_ref)
        clip_norm_write_kv(
            k_unfused, v_unfused, pool_ref, m_f.positions,
            k_threshold=22.0, eps=1e-6,
            token_page_table=None if is_local else m_f.token_page_table,
            requests=m_f.requests if is_local else None,
            state_rows=m_f.state_rows if is_local else None,
            ring_len=1152 if is_local else 0,
            row_pages=18 if is_local else 0,
        )
        kp_fused, vp_fused = fused_kv_conv_clip_write(
            k_raw_f, v_raw_f, kw_f, vw_f, kh_fused, vh_fused, m_f,
            kv_pool=pool_fused, k_dyn=k_dyn_f, v_dyn=v_dyn_f,
            tau_out=tau_fused, log_floor=4096, log_alpha=0.1,
            k_threshold=22.0, eps=1e-6, decode=is_decode,
            token_page_table=None if is_local else m_f.token_page_table,
            ring_len=1152 if is_local else 0,
            row_pages=18 if is_local else 0,
        )
        assert torch.equal(pool_ref.view(torch.uint8), pool_fused.view(torch.uint8))
        assert torch.equal(kh_ref, kh_fused) and torch.equal(vh_ref, vh_fused)
        if not is_decode:
            assert torch.equal(kp_ref, kp_fused) and torch.equal(vp_ref, vp_fused)
        if not is_local:
            assert torch.equal(tau_ref, tau_fused)
"""


def test_sm103_optimized_kernels_cpu_interpreter_parity():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TRITON_INTERPRET="1")
    result = subprocess.run(
        [sys.executable, "-c", _INTERPRETER_VERIFY_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def test_cublaslt_consumer_kernels_omit_pdl_hazard():
    import inspect
    from hyperflare_recipes.recipes.inkling2_parallax import decoder as dec_mod
    from hyperflare_recipes.recipes.inkling2_parallax import sm103_blocks as blk_mod
    from hyperflare_recipes.recipes.inkling2_parallax import vision as vis_mod

    for kern in (
        blk_mod._softcap_mask_logits_inplace_kernel,
        blk_mod._pack_state_and_embed_kernel,
        blk_mod._recurrent_gate_sum3_kernel,
        blk_mod._bias_corrected_logits_kernel,
        blk_mod._dspark_ctx_kv_norm_rope_write_kernel,
        blk_mod._dspark_qkv_rmsnorm_rope_kernel,
        blk_mod._dspark_add_rmsnorm_kernel,
        vis_mod._vision_rope_qk_inplace_kernel,
    ):
        assert "gdc_wait" not in inspect.getsource(kern.fn)
    dec_src = inspect.getsource(dec_mod.PreparedParallaxDecoder.__call__)
    assert "launch_pdl" not in dec_src
    step_src = inspect.getsource(blk_mod.PreparedSm103RecurrentProposalHead.step)
    assert "launch_pdl" not in step_src


def test_sm103_vision_contract_and_selective_stage_defaults():
    from hyperflare_recipes.recipes.inkling2_parallax import contract as contract_mod
    from hyperflare_recipes.recipes.inkling2_parallax.vision import PATCH_CAPACITIES, VisionInputs
    from hyperflare_recipes.recipes.inkling2.frontend import IMAGE_TOKEN_ID
    from ignition.components.vision_state import PrefillVisionInputs
    from ignition.preparation.execution import GraphSignature

    cfg = ParallaxPreparationConfig()
    assert cfg.vision is True
    assert cfg.selective_stage_min_tokens == 128
    assert cfg.hbm_active_slots == 230
    assert cfg.spare_slots == 2

    vis_in = VisionInputs.allocate(torch.device("cpu"))
    pref_vis = PrefillVisionInputs.allocate(256, torch.device("cpu"))
    base_prefill = (
        "request_state_rows", "row_slot_ids", "row_generations", "live_rows",
        "page_tables", "sampling_grammar_mask", "sample_enabled", "query_lengths",
        "token_ids", *pref_vis.buffers(),
    )
    sigs = {
        "prefill2048": GraphSignature("prefill", 1, 2048, base_prefill, speculation_enabled=True),
        "terminal_prefill2048": GraphSignature("terminal_prefill", 1, 2048, base_prefill, speculation_enabled=True),
        **{
            f"vision{cap}": GraphSignature("vision", 1, cap, (*vis_in.buffers(), "vision_feature_slot"))
            for cap in PATCH_CAPACITIES
        },
    }
    fake_pool = SimpleNamespace(
        layout=SimpleNamespace(
            row_bytes=1024,
            region=lambda name: SimpleNamespace(offset=0, nbytes=8),
        ),
        pages={"global": torch.zeros((4, 64, 8, 2, 128), dtype=torch.float8_e4m3fn)},
    )
    buffers = {"cache.global": fake_pool.pages["global"]}
    mc = contract_mod.prepare(sigs, buffers, fake_pool, vocabulary=200058, image_slots=4, vision=True, drafting=True)
    assert mc["vision"]["feature_slots"] == 4
    assert mc["vision"]["patch_capacities"] == [64, 256, 1024, 4096, 16384, 65536]
    assert IMAGE_TOKEN_ID not in mc["frontend"].get("rejected_tokens", ())
    assert mc["frontend"]["image_tokens"]["feature_token"] == IMAGE_TOKEN_ID


def test_parallax_recipe_forwarding_and_dspark_mxfp8_support(monkeypatch):
    from hyperflare_recipes.recipes.inkling2 import dspark_weights as dw_mod
    from hyperflare_recipes.recipes.inkling2_parallax import bootstrap as boot_mod
    from hyperflare_recipes.recipes.inkling2_parallax import recipe as recipe_mod

    if recipe_mod._HAS_RECIPE_PARAMETERS:
        assert recipe_mod.RECIPE.parameters.max_concurrency == 32
        assert recipe_mod.RECIPE.parameters.speculation.token_capacity == 256
        assert recipe_mod.RECIPE.parameters.draft_quantization.draft_head_quantization == "mxfp8"
        assert recipe_mod.RECIPE.parameters.draft_quantization.markov_head_quantization == "nvfp4"
        assert "mxfp8" in recipe_mod.RECIPE.parameters.draft_quantization.markov_head_choices
    else:
        assert recipe_mod.RECIPE.concurrency == 32
        assert recipe_mod.RECIPE.speculation.token_capacity == 256

    captured: dict = {}

    def fake_prepare_single_gpu(snapshot, cfg, *, progress=None, core_storage=None):
        captured["snapshot"] = snapshot
        captured["config"] = cfg
        return cfg

    monkeypatch.setattr(boot_mod, "prepare_single_gpu", fake_prepare_single_gpu)
    from dataclasses import replace as _replace

    fake_params = _replace(
        recipe_mod.RECIPE.parameters,
        draft_quantization=_replace(
            recipe_mod.RECIPE.parameters.draft_quantization,
            draft_head_quantization="mxfp8",
            markov_head_quantization="mxfp8",
        ),
    )
    fake_plan = SimpleNamespace(
        world_size=1,
        gpus=(SimpleNamespace(index=0),),
        concurrency=32,
        compile_workers=16,
        autotune_effort="off",
        tuning_replica=False,
        native_dense_activations=False,
        lock_gpu_clocks=False,
        prefill_chunk=8192,
        declared_context=1048576,
        snapshots=1,
        headroom_bytes=0,
        reserve_bytes=0,
        costs=SimpleNamespace(state_row_bytes=1024),
        recipe=SimpleNamespace(context=1048576),
        speculation=SimpleNamespace(mtp_only=False, token_capacity=256, graph_budget=32),
        parameters=fake_params,
        hbm_active_slots=232,
        spare_slots=2,
        pre_expanded_hbm_scales=True,
        max_enqueues=4,
        selective_stage_min_tokens=128,
        autotune_moe=False,
        benchmark_selection=None,
    )
    cfg = recipe_mod.prepare(
        Path("/tmp/nonexistent-snapshot"),
        fake_plan,
        kernel_cache=Path("/tmp/kcache"),
        progress=None,
    )
    assert captured["config"] is cfg
    assert cfg.hbm_active_slots == 232
    assert cfg.pre_expanded_hbm_scales is True
    assert cfg.max_enqueues == 4
    assert cfg.selective_stage_min_tokens == 128
    assert cfg.autotune_moe is False
    assert cfg.draft_head_quantization == "mxfp8"
    assert cfg.markov_head_quantization == "mxfp8"
    assert cfg.speculative_token_capacity == 256
    assert cfg.speculative_graph_budget == 32

    with pytest.raises(ValueError, match="unsupported DSpark Markov head quantization"):
        dw_mod.DraftWeights.load(
            Path("."), SimpleNamespace(), torch.device("cpu"), None,
            target_head=torch.zeros(1, 1), markov_head_quantization="invalid",
        )


def test_parallax_decoder_compact_head_and_urgent_prefetch(monkeypatch):
    import hyperflare_recipes.recipes.inkling2_parallax.decoder as pdec

    hidden, experts, valid_vocab, padded_vocab = 16, 4, 24, 32
    tokens, b_w = 4, 8

    class _FakeMix:
        def __call__(self, inputs):
            return (inputs[0],)

    class _FakeLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attention = SimpleNamespace(local=False)

        def forward(self, s, m, **kw2):
            return s, None

        def commit(self, *a2, **kw2):
            pass

    monkeypatch.setattr(pdec, "PreparedResidualMix", lambda *a, **kw: _FakeMix())
    monkeypatch.setattr(pdec, "PreparedParallaxLayer", lambda *a, **kw: _FakeLayer())
    monkeypatch.setattr(pdec, "PreparedSm103Nvfp4CsfMoE", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(pdec, "fi_rmsnorm", lambda x, w, eps=1e-6: x)

    mm_calls: list[tuple[int, int, int]] = []

    def fake_mm_bf16(a, b, *, out, out_dtype=torch.bfloat16, backend="cublaslt", workspace_buffer=None, **kw):
        del backend, workspace_buffer, kw
        mm_calls.append((int(a.shape[0]), int(a.shape[1]), int(b.shape[1])))
        out.copy_((a.float() @ b.float()).to(out_dtype))
        return out

    monkeypatch.setattr(pdec, "mm_bf16", fake_mm_bf16)

    w_head = torch.randn((padded_vocab, hidden), dtype=torch.bfloat16)
    cfg = SimpleNamespace(
        text=SimpleNamespace(
            layers=1, hidden=hidden, intermediate=32, experts=experts, experts_per_token=2,
            local_layers=set(), heads=2, kv_heads=1, head_dim=8, eps=1e-6,
            route_scale=1.0, residual_block=6, window=128,
            valid_vocabulary=valid_vocab, softcap=30.0,
        ),
        draft=None,
    )
    weights = SimpleNamespace(
        config=cfg,
        parallax=SimpleNamespace(hbm_slots=4),
        embedding=torch.randn((valid_vocab, hidden), dtype=torch.bfloat16),
        embedding_norm=torch.ones((hidden,), dtype=torch.bfloat16),
        final_norm=torch.ones((hidden,), dtype=torch.bfloat16),
        output_query=None,
        head=w_head,
        residual=torch.ones((1, 2), dtype=torch.float32),
        layers=(SimpleNamespace(
            attention=None, experts=None, router=torch.zeros((experts, hidden), dtype=torch.bfloat16),
            correction=torch.zeros((experts,)), attention_convolution=None, mlp_convolution=None,
            input_norms=None, mlp_norm=None, attention_query=None, mlp_query=None,
        ),),
        draft=None,
    )
    pool = SimpleNamespace(history=lambda layer, kind: torch.zeros((2, 3, hidden), dtype=torch.bfloat16), ring_row_pages=4)
    scratch = SimpleNamespace(
        hidden=torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        residual=torch.zeros((tokens, hidden), dtype=torch.float32),
        mlp_residual_sources=(torch.zeros((tokens, hidden), dtype=torch.bfloat16),),
        mlp_residual_out=torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        local_logits=torch.zeros((tokens, valid_vocab), dtype=torch.float32),
    )
    shared = {
        "mm_workspace": torch.zeros((64,), dtype=torch.uint8),
        "cold_mm_workspace": torch.zeros((64,), dtype=torch.uint8),
        "res_source_ex": torch.zeros((16, hidden), dtype=torch.bfloat16),
    }
    sample_idx = torch.tensor([0, 1, 1, 2, 3, 3, 3, 0], dtype=torch.int64)
    meta_verify = SimpleNamespace(
        positions=torch.arange(tokens, dtype=torch.int32),
        token_ids=torch.zeros((tokens,), dtype=torch.int64),
        lengths=torch.ones((1,), dtype=torch.int32),
        starts=torch.zeros((1,), dtype=torch.int64),
        sample_indices=sample_idx,
    )
    dec_verify = pdec.PreparedParallaxDecoder(
        weights, None, scratch, meta_verify, pool,
        mode="verify", session=None, workspace=None, name="verify_pack",
        scale_scratch=None, kernel_cache=Path("."),
        queue_header=torch.zeros((16,), dtype=torch.int32),
        shared_scratch=shared,
        compute_sms=144,
    )
    assert dec_verify.compact_head is True
    assert dec_verify.use_urgent_prefetch is False
    assert dec_verify.compute_sms == 144

    meta_decode8 = SimpleNamespace(
        positions=torch.arange(8, dtype=torch.int32),
        lengths=torch.ones((1,), dtype=torch.int32),
        sample_indices=torch.arange(8, dtype=torch.int64),
    )
    dec_d8 = pdec.PreparedParallaxDecoder(
        weights, None, scratch, meta_decode8, pool,
        mode="decode", session=None, workspace=None, name="decode8",
        scale_scratch=None, kernel_cache=Path("."),
        queue_header=torch.zeros((16,), dtype=torch.int32),
        shared_scratch=shared,
    )
    assert dec_d8.use_urgent_prefetch is False

    meta_decode16 = SimpleNamespace(
        positions=torch.arange(16, dtype=torch.int32),
        lengths=torch.ones((1,), dtype=torch.int32),
        sample_indices=torch.arange(16, dtype=torch.int64),
    )
    dec_d16 = pdec.PreparedParallaxDecoder(
        weights, None, scratch, meta_decode16, pool,
        mode="decode", session=None, workspace=None, name="decode16",
        scale_scratch=None, kernel_cache=Path("."),
        queue_header=torch.zeros((16,), dtype=torch.int32),
        shared_scratch=shared,
    )
    assert dec_d16.use_urgent_prefetch is False

    sampled_hidden, logits, _, _ = dec_verify(meta_verify)
    assert len(mm_calls) == 1
    assert mm_calls[0][0] == tokens
    assert sampled_hidden.shape == (b_w, hidden)
    assert logits.shape == (b_w, valid_vocab)


def test_sm103_projection_swiglu_compute_sms_and_splitk(monkeypatch):
    from hyperflare_recipes.components import sm103_projection as proj_mod
    import flashinfer.utils as fi_utils

    q_swiglu = proj_mod.PackedProjectionQuery(
        recipe="mxfp8",
        rows=8,
        in_features=18432,
        padded_in_features=18432,
        out_features=4608,
        global_scale_kind="none",
        workspace_form="provided",
        source_activation="swiglu_bf16",
        compute_sms=144,
    )
    proj_mod._validate_query(q_swiglu, None)
    assert q_swiglu.mode == "quantized"
    assert proj_mod._cuda_quantizer(q_swiglu) is False
    assert proj_mod._quantize_constants(q_swiglu) == (18432, 18432, False, False, 32, 16, True)
    assert proj_mod._DENSE_BACKENDS[0] == "cublaslt"
    assert "cutlass" in proj_mod._DENSE_BACKENDS

    monkeypatch.setattr(fi_utils, "get_device_sm_count", lambda device=None: 152)
    tactic = proj_mod._resolve_mxfp8_splitk_tactic(
        q_swiglu, 8, True, torch.device("cpu"), "cute-dsl:-1", -1
    )
    assert tactic == ((128, 8), (1, 1), True, False, 4)


def test_speculative_commit_skips_logprobs_when_unrequested(monkeypatch):
    from hyperflare_recipes.components.speculation import PreparedSpeculativeStateCommit, SpeculativeAcceptance
    from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
    from ignition.components.sampling import DeviceRequestState

    cap, width, vocab = 4, 2, 16
    requests = DeviceRequestState.allocate(torch.device("cpu"), vocab_size=vocab, capacity=cap)
    completion = CompletionOutputs.allocate((2, cap, VECTOR_TOKENS_FIELD + width), device="cpu")
    acceptance = SpeculativeAcceptance.allocate(1, width, "cpu")
    input_ids = torch.zeros((1, width), dtype=torch.int64)
    slots = torch.tensor([0], dtype=torch.int32)
    gens = torch.tensor([0], dtype=torch.int64)
    live = torch.tensor([1], dtype=torch.int32)
    frame = torch.tensor([0], dtype=torch.int32)
    seq = torch.tensor([1], dtype=torch.int64)
    logits = torch.zeros((1, width, vocab), dtype=torch.float32)

    run_calls: list[int] = []

    class _FakeLogprobs:
        def prepare(self):
            pass

        def functional(self, *, session=None, dynamic_inputs=False):
            return self

        def __call__(self):
            run_calls.append(1)

        def run(self, *a, **kw):
            run_calls.append(1)

    commit = PreparedSpeculativeStateCommit(
        requests, acceptance, input_ids, slots, gens, live,
        completion, frame, seq, logprobs=_FakeLogprobs(),
    )
    commit.prepare()

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    completion.requested.zero_()
    commit()
    assert run_calls == []

    completion.requested[0] = 1
    commit()
    assert run_calls == [1]

    completion.requested.zero_()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    commit()
    assert run_calls == [1, 1]


def test_recurrent_precompute_hidden_and_correction_pmass_exit():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TRITON_INTERPRET="1")
    code = """
from types import SimpleNamespace
import numpy as np
import torch
import triton
import triton.language as tl
import triton.runtime.interpreter as interp

_orig_convert = interp._convert_float


def _exact_convert_float(input, input_dtype, output_dtype, rounding_mode):
    if input_dtype == tl.float32 and output_dtype in (tl.bfloat16, tl.float8e4nv):
        t = torch.from_numpy(np.array(input, dtype=np.float32, copy=True))
        if output_dtype == tl.bfloat16:
            return t.to(torch.bfloat16).view(torch.uint16).numpy().astype(np.uint16)
        return t.to(torch.float8_e4m3fn).view(torch.uint8).numpy().astype(np.uint8)
    if input_dtype in (tl.bfloat16, tl.float8e4nv) and output_dtype == tl.float32:
        if input_dtype == tl.bfloat16:
            u = torch.from_numpy(np.array(input, dtype=np.uint16, copy=True)).view(torch.bfloat16)
        else:
            u = torch.from_numpy(np.array(input, dtype=np.uint8, copy=True)).view(torch.float8_e4m3fn)
        return u.to(torch.float32).numpy().astype(np.float32)
    return _orig_convert(input, input_dtype, output_dtype, rounding_mode)


interp._convert_float = _exact_convert_float
tl.extra.cuda.libdevice.tanh = lambda x: tl.where(
    tl.abs(x) < 1e-3,
    x - x * x * x / 3.0,
    tl.where(
        x >= 0.0,
        (1.0 - tl.exp(-2.0 * x)) / (1.0 + tl.exp(-2.0 * x)),
        (tl.exp(2.0 * x) - 1.0) / (tl.exp(2.0 * x) + 1.0),
    ),
)
tl.extra.cuda.libdevice.log = lambda x: tl.log(x)
tl.extra.cuda.libdevice.log1p = lambda x: tl.log(1.0 + x)

import hyperflare_recipes.recipes.inkling2_parallax.sm103_blocks as blk_mod
from hyperflare_recipes.components.vocabulary_sampling import _correction_tiles

torch.manual_seed(7)
B, W_minus_1, H, R, V = 2, 3, 16, 8, 256
blk_mod.mm_bf16 = lambda a, b, *, out, out_dtype=torch.bfloat16, **kw: out.copy_((a.float() @ b.float()).to(out_dtype))

def cpu_prepare(latent_ex, weight, correction, *, bias=None, session=None, name=None, workspace=None):
    class _P:
        def functional(self, *, session=None):
            return self
        def __call__(self, x):
            return torch.matmul(x.float(), weight.T.float()).to(torch.bfloat16)
    return _P()

blk_mod.prepare_projection = cpu_prepare
weights = SimpleNamespace(
    embedding=torch.randn((V, R), dtype=torch.bfloat16),
    state_weight=torch.randn((3 * R, 2 * R), dtype=torch.bfloat16),
    context_weight=torch.randn((3 * R, 2 * H), dtype=torch.bfloat16),
    bias=torch.randn((3 * R,), dtype=torch.float32),
    head=torch.randn((V, R), dtype=torch.bfloat16),
    head_bias=torch.randn((V,), dtype=torch.bfloat16),
    softcap=30.0,
)

rec = blk_mod.PreparedSm103RecurrentProposalHead(
    weights, torch.zeros(B, dtype=torch.int64), session=None, name="rec",
    shared_scratch={"mm_workspace": torch.zeros((64,), dtype=torch.uint8)},
)
ctx = torch.randn((B, H), dtype=torch.bfloat16)
hidden_seq = torch.randn((W_minus_1, B, H), dtype=torch.bfloat16)
base_seq = torch.randn((B, W_minus_1, V), dtype=torch.bfloat16)
prev_seq = torch.randint(0, V, (W_minus_1, B), dtype=torch.int64)

s_ref = rec.begin(ctx)
s_fast = s_ref.clone()
hid_proj_all = rec.precompute_hidden(hidden_seq)
scores = torch.empty((B, W_minus_1, V), dtype=torch.bfloat16)
for i in range(W_minus_1):
    s_ref, out_ref = rec.step(s_ref, prev_seq[i], hidden_seq[i], ctx, base_seq[:, i])
    out_view = scores[:, i]
    s_fast, out_fast = rec.step(
        s_fast, prev_seq[i], hidden_seq[i], ctx, base_seq[:, i],
        hid_proj=hid_proj_all[i], out=out_view,
    )
    assert out_fast is out_view
    assert torch.equal(out_ref, out_fast)
    assert torch.equal(s_ref, s_fast)

# Check _correction_tiles zero-target-probability output
p = torch.zeros((1, 2, 256), dtype=torch.float32)
q = torch.full((1, 1, 256), 0.25, dtype=torch.float32)
partials = torch.full((1, 2, 3, 1), 999.0, dtype=torch.float32)
selected = torch.ones((1, 1, 16), dtype=torch.float32)
_correction_tiles[(1, 1, 1)](
    torch.tensor([0], dtype=torch.int32), p, q, selected, partials,
    torch.tensor([2], dtype=torch.int32),
    torch.tensor([123], dtype=torch.int64),
    torch.tensor([0], dtype=torch.int64),
    torch.tensor([0], dtype=torch.int64),
    torch.tensor([0], dtype=torch.int32),
    torch.tensor([0], dtype=torch.int64),
    torch.zeros((1, 2), dtype=torch.int64),
    torch.tensor([2], dtype=torch.int32),
    CAPACITY=1, LOCAL=256, VOCAB=256, WIDTH=2, POS_PAD=2, WORLD=1, RANK_PAD=1,
    BLOCKS=1, BLOCK=256, HAS_LIMITS=True, HAS_INDICES=False, WORDS=16,
)
assert torch.all(partials[0, :, 0, 0] == 0.0)
assert torch.all(partials[0, :, 1, 0] == -float("inf"))
assert torch.all(partials[0, :, 2, 0] == 0.0)
"""
    overlay = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = f"{overlay}:{env.get('PYTHONPATH', '')}"
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def test_decoder_fused_bf16_router_and_batched_verify_conv_commit(monkeypatch):
    import hyperflare_recipes.components.causal_convolution as conv_mod
    import hyperflare_recipes.recipes.inkling2_parallax.decoder as pdec
    import hyperflare_recipes.recipes.inkling2_parallax.sm103_blocks as blk_mod

    tokens, hidden, experts = 8, 16, 32
    mm_calls: list[tuple] = []
    moe_calls: list[dict] = []
    batched_commit_calls: list[tuple] = []

    class _FakeConv(PreparedCausalConvolution):
        def __init__(self, weight, history, *, dynamic_heads=0):
            self.weight = weight
            self.history = history
            self.channels = history.shape[2]
            self.width = history.shape[1] + 1
            self.dynamic_heads = dynamic_heads
            self.scale = 1.0

        def __call__(self, source, metadata, *, dynamic=None, addend0=None, addend1=None, out=None):
            del metadata, dynamic
            res = source.clone()
            if addend0 is not None:
                res = (addend0.float() + res.float()).to(torch.bfloat16)
            if out is not None:
                out.copy_(res)
                res = out
            return res, torch.zeros((1, self.width - 1, self.channels), dtype=torch.bfloat16)

        def commit(self, previous, source, metadata, *, counts=None):
            del previous, source, metadata, counts

    class _FakeBatchedCommit:
        def __init__(self, convolutions, *, kernel_cache=None):
            del kernel_cache
            self.convolutions = tuple(convolutions)

        def __call__(self, items, metadata, *, counts=None):
            batched_commit_calls.append((len(items), len(self.convolutions), counts, metadata))

    class _FakeAttn(torch.nn.Module):
        def __init__(self, layer, *a, **kw):
            super().__init__()
            self.local = layer == 0
            self.key_convolution = _FakeConv(torch.zeros((hidden, 4), dtype=torch.float32), torch.zeros((2, 3, hidden), dtype=torch.bfloat16))
            self.value_convolution = _FakeConv(torch.zeros((hidden, 4), dtype=torch.float32), torch.zeros((2, 3, hidden), dtype=torch.bfloat16))

        def attend(self, streams, m, global_lengths=None, local_decode_ring=None):
            del m, global_lengths, local_decode_ring
            prev = torch.zeros((1, 3, hidden), dtype=torch.bfloat16)
            raw = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
            return streams[0].clone(), {
                "key_previous": prev,
                "key_raw": raw,
                "value_previous": prev,
                "value_raw": raw,
            }

        def commit(self, values, counts, m):
            raise AssertionError("Per-layer attention.commit should be bypassed by batched_conv_commit")

    class _FakeResMix:
        def __init__(self, source, queries, norms, **kw):
            del source, queries, kw
            self.streams = len(norms)

        def __call__(self, sources, *, addend=None):
            acc = sources[-1].float() + (0.0 if addend is None else addend.float())
            return tuple(acc.to(torch.bfloat16) for _ in range(self.streams))

    class _FakeMoERunner:
        def __init__(self, **kwargs):
            self.queue_header = kwargs["queue_header"]
            self.cold_stream = None

        def supports_fused_bf16_router(self, router_weight=None):
            return router_weight is not None and router_weight.dtype == torch.bfloat16

        def forward_layer(
            self, x_bf16, router_logits, correction_bias, layer, shared_fn, out, *,
            use_dekker=True, prefill_stager=None, stage_buf_idx=0, wait_stage=True,
            selective_stage=False, positions=None, router_weight=None,
        ):
            del correction_bias, layer, shared_fn, use_dekker, prefill_stager, stage_buf_idx, wait_stage, selective_stage, positions
            moe_calls.append(dict(router_logits=router_logits, router_weight=router_weight))
            out.copy_(x_bf16)
            return out

    monkeypatch.setattr(pdec, "PreparedSm103Attention", _FakeAttn)
    monkeypatch.setattr(pdec, "PreparedCausalConvolution", _FakeConv)
    monkeypatch.setattr(pdec, "PreparedBatchedCausalConvCommit", _FakeBatchedCommit)
    monkeypatch.setattr(pdec, "PreparedResidualMix", _FakeResMix)
    monkeypatch.setattr(pdec, "PreparedSm103Nvfp4CsfMoE", _FakeMoERunner)
    monkeypatch.setattr(pdec, "fi_rmsnorm", lambda x, w, eps=1e-6, out=None: (out.copy_(x) if out is not None else x.clone()))
    monkeypatch.setattr(
        pdec,
        "rotated_ring_table",
        lambda starts, lengths, state_rows, out_pages, out_lengths, *, ring_len, window, row_pages, page_tokens=64: (
            blk_mod._rotated_ring(SimpleNamespace(starts=starts, lengths=lengths, state_rows=state_rows), ring_len, window, row_pages)
        ),
    )
    monkeypatch.setattr(
        pdec,
        "mm_bf16",
        lambda a, b, *, out, out_dtype=torch.bfloat16, **kw: mm_calls.append(a.shape) or out.copy_((a.float() @ b.float()).to(out_dtype)),
    )
    monkeypatch.setattr(blk_mod.Sm103LayerCache, "of", classmethod(lambda cls, pool, layer: SimpleNamespace()))

    text_stub = SimpleNamespace(
        hidden=hidden, intermediate=32, experts=experts, experts_per_token=4,
        route_scale=1.0, residual_block=6, eps=1e-6, window=128, valid_vocabulary=64, softcap=30.0,
    )
    layer_w = SimpleNamespace(
        attention=SimpleNamespace(),
        experts=SimpleNamespace(),
        router=torch.randn((experts, hidden), dtype=torch.bfloat16),
        correction=torch.zeros((experts,), dtype=torch.float32),
        attention_convolution=torch.zeros((hidden, 4), dtype=torch.bfloat16),
        mlp_convolution=torch.zeros((hidden, 4), dtype=torch.bfloat16),
        input_norms=(torch.ones((hidden,), dtype=torch.bfloat16),),
        mlp_norm=torch.ones((hidden,), dtype=torch.bfloat16),
        attention_query=torch.zeros((1, hidden), dtype=torch.float32),
        mlp_query=torch.zeros((1, hidden), dtype=torch.float32),
    )
    weights_stub = SimpleNamespace(
        config=SimpleNamespace(text=text_stub, draft=None),
        parallax=SimpleNamespace(hbm_slots=24),
        layers=(layer_w, layer_w),
        embedding=torch.randn((64, hidden), dtype=torch.bfloat16),
        embedding_norm=torch.ones((hidden,), dtype=torch.bfloat16),
        final_norm=torch.ones((hidden,), dtype=torch.bfloat16),
        output_query=torch.zeros((1, hidden), dtype=torch.float32),
        head=torch.randn((64, hidden), dtype=torch.bfloat16),
        draft=None,
    )
    meta = SimpleNamespace(
        positions=torch.arange(tokens, dtype=torch.int64),
        token_ids=torch.zeros(tokens, dtype=torch.int64),
        lengths=torch.tensor([tokens], dtype=torch.int32),
        starts=torch.tensor([0], dtype=torch.int64),
        state_rows=torch.tensor([0], dtype=torch.int64),
        sample_indices=torch.arange(tokens, dtype=torch.int64),
    )
    pool_stub = SimpleNamespace(history=lambda layer, kind: torch.zeros((2, 3, hidden), dtype=torch.bfloat16), ring_row_pages=18)
    shared = {
        "mm_workspace": torch.zeros((64,), dtype=torch.uint8),
        "cold_mm_workspace": torch.zeros((64,), dtype=torch.uint8),
        "res_source_ex": torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        "mlp_out": torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        "router_logits": torch.zeros((tokens, experts), dtype=torch.float32),
    }
    dec = pdec.PreparedParallaxDecoder(
        weights_stub, None, SimpleNamespace(local_logits=None), meta, pool_stub,
        mode="verify", session=None, workspace=None, name="verify_fused",
        scale_scratch=SimpleNamespace(), kernel_cache=Path("."),
        queue_header=None, shared_scratch=shared,
    )
    assert dec.batched_conv_commit is not None
    assert len(dec.batched_conv_commit.convolutions) == 8
    _, _, _, records = dec(meta)
    assert len(records) == 2
    assert len(mm_calls) == 1  # only lm_head; router GEMMs skipped by fused BF16 router
    assert len(moe_calls) == 2
    assert all(c["router_logits"] is None and c["router_weight"] is layer_w.router for c in moe_calls)
    dec.commit(torch.tensor([4], dtype=torch.int32), records, meta)
    assert len(batched_commit_calls) == 1
    assert batched_commit_calls[0][:2] == (8, 8)


def test_prefill_scratch_subchunk_aliasing_and_split_auxiliary_sizing():
    from hyperflare_recipes.recipes.inkling2_parallax.decoder import allocate_parallax_scratch
    from hyperflare_recipes.recipes.inkling2_parallax.sm103_blocks import PREFILL_ATTN_SUBCHUNK

    text = SimpleNamespace(
        hidden=256,
        intermediate=128,
        heads=8,
        kv_heads=2,
        head_dim=128,
        experts=16,
        experts_per_token=4,
        layers=8,
        residual_block=4,
        window=512,
        window_size=512,
        convolution_width=3,
        relative_buckets=64,
        global_layers=(7,),
    )
    draft = SimpleNamespace(
        layers=5,
        local_layers=(0, 1, 2, 4),
        taps=(1, 3, 5, 7, 8),
        window=1024,
        heads=8,
        kv_heads=2,
        head_dim=128,
        block_size=8,
    )
    parallax = SimpleNamespace(hbm_slots=12, full_hbm_layers=())
    bufs = allocate_parallax_scratch(
        max_tokens=12288,
        max_requests=4,
        max_query_tokens=8,
        text=text,
        parallax=parallax,
        device=torch.device("cpu"),
        draft=draft,
        decode_tokens=32,
        decode_width=8,
        compute_sms=144,
    )
    # Prefill attention scratch is capped at PREFILL_ATTN_SUBCHUNK (+128 FA4 tile pad) rather than max_tokens.
    assert PREFILL_ATTN_SUBCHUNK == 4096
    assert bufs["rel_buf"].shape[0] == PREFILL_ATTN_SUBCHUNK + 128
    assert bufs["q_buf"].shape[0] == PREFILL_ATTN_SUBCHUNK
    # Split prefill auxiliary caps backing to draft.window and tracks only global stages in FP32.
    assert bufs["auxiliary_backing"].shape == (5, 1024, 256)
    assert bufs["auxiliary_global_mix"].shape == (1, 12288, 256)
    assert bufs["auxiliary_global_mix"].dtype == torch.float32
    # Dead/disjoint 24K scratch buffers are aliased onto attn_proj_buf and moe_hbm_out is omitted.
    assert "moe_hbm_out" not in bufs
    assert bufs["mlp_out"].data_ptr() == bufs["attn_proj_buf"].data_ptr()
    assert bufs["moe_cold_out"].data_ptr() != bufs["mlp_out"].data_ptr()
    assert bufs["moe_cold_body_arena"].numel() == 64 << 20
    # Fused GraceCold TMA M<=128 packed scratch buffers are preallocated.
    assert bufs["moe_grace_cold_mid"].shape == (1024, 128)
    assert bufs["moe_grace_cold_rt_idx"].shape == (1024,)
    assert bufs["moe_grace_cold_rt_wt"].shape == (1024,)
    assert bufs["moe_grace_cold_rt_off"].shape == (17,)
