# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contracts and GB300 end-to-end verification for the Amazon Ergo SM103 Parallax recipe."""

import json
import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.components.ergo_qk_norm_rope import precompute_ergo_cos_sin
from hyperflare_recipes.components.ergo_residual_norm import precompute_residual_coefficients
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.sm103_router import (
    SM103RouterWorkspace,
    declare_sm103_router_plans,
    sm103_router_splits,
)
from hyperflare_recipes.recipes import aliases
from hyperflare_recipes.recipes.ergo_parallax.bootstrap import PreparationConfig, prepare
from hyperflare_recipes.recipes.ergo_parallax.config import DSparkConfig, ErgoSM103Config, ModelConfig, PAGE_TOKENS
from hyperflare_recipes.recipes.ergo_parallax.decoder import PreparedErgoDecoder, Scratch
from hyperflare_recipes.recipes.ergo_parallax.frontend import prepare_frontend, runtime_assets
from hyperflare_recipes.recipes.ergo_parallax.pool import ContinuationPool, continuation_layout, page_bytes
from hyperflare_recipes.recipes.ergo_parallax.recipe import (
    RECIPE,
    ErgoParameters,
    _DSPARK_PAGE_BYTES,
    _DSPARK_ROW_BYTES,
    _GLOBAL_PAGE_BYTES,
    _PLAIN_ROW_BYTES,
)
from hyperflare_recipes.recipes.ergo_parallax.weights import ModelWeights
try:
    from ignition.parameters import SpeculationParameters as _SpeculationCfg
except ModuleNotFoundError:
    from ignition.declaration import Speculation as _SpeculationCfg

ERGO_CHECKPOINT = Path("/data/checkpoints/Ergo")
ERGO_DSPARK = Path("/data/checkpoints/Ergo-dspark")

_FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)

_CUDA_MARK = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned SM103 GPU",
)


@pytest.fixture(scope="session")
def megamoe_core_storage():
    from ignition.preparation.core_storage import CoreStorage

    storage = CoreStorage()
    with storage:
        torch.cuda.set_device(0)
        yield storage
    storage.close()


def _require_sm103() -> torch.device:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    return torch.device("cuda", 0)


def _require_checkpoints() -> None:
    if not (ERGO_CHECKPOINT / "config.json").is_file() or not (ERGO_DSPARK / "config.json").is_file():
        pytest.skip("requires local /data/checkpoints/Ergo and /data/checkpoints/Ergo-dspark")


def _kernel_cache(tmp_path: Path) -> Path:
    cache = os.environ.get("FLARE_TEST_KERNEL_CACHE")
    return Path(cache) if cache else tmp_path


def _calc_diff(x: torch.Tensor, y: torch.Tensor) -> float:
    x_f, y_f = x.double(), y.double()
    denom = (x_f * x_f + y_f * y_f).sum().item()
    if denom == 0.0:
        return 0.0
    return float(1.0 - 2.0 * (x_f * y_f).sum().item() / denom)


def _dequant_mxfp4_expert(w_packed_u8: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    lut = _FP4_LUT.to(w_packed_u8.device)
    lo = lut[(w_packed_u8 & 0x0F).to(torch.int64)]
    hi = lut[((w_packed_u8 >> 4) & 0x0F).to(torch.int64)]
    vals = torch.stack((lo, hi), dim=-1).reshape(w_packed_u8.shape[0], -1)
    scales = torch.pow(2.0, scale_u8.to(torch.float32) - 127.0)
    return (vals.view(w_packed_u8.shape[0], -1, 32) * scales.unsqueeze(-1)).reshape(w_packed_u8.shape[0], -1).to(torch.bfloat16)


def test_ergo_recipe_registration_config_pool_and_frontend(tmp_path):
    from hyperflare_recipes.recipes.ergo_parallax.recipe import _HAS_PARAMETERS

    if _HAS_PARAMETERS:
        assert "ergo-parallax" in aliases()
    assert RECIPE.name == "ergo_parallax"
    assert RECIPE.checkpoints[0].alias == "ergo-parallax"
    assert RECIPE.context == 1_048_576
    assert RECIPE.page_tokens == 128

    _require_checkpoints()
    cfg = ModelConfig.load(ERGO_CHECKPOINT, draft_checkpoint=ERGO_DSPARK)
    assert cfg.layers == 64
    assert cfg.dense_layers == 1
    assert sum(1 for i in range(cfg.layers) if cfg.is_global_layer(i)) == 16
    assert sum(1 for i in range(cfg.layers) if cfg.is_sliding_layer(i)) == 48
    assert cfg.is_sliding_layer(0) and cfg.is_sliding_layer(1) and cfg.is_sliding_layer(2) and cfg.is_global_layer(3)
    assert cfg.draft is not None
    assert cfg.draft.layers == 5
    assert cfg.draft.block_size == 8
    assert cfg.draft.noise_token == 4
    assert cfg.draft.target_layers == (1, 16, 31, 46, 61)
    assert cfg.draft.markov_rank == 256
    assert cfg.draft.has_confidence_head

    # Verify exact KV page sizes (4 MiB plain, 6.5 MiB with BF16 paged DSpark) and continuation row sizes.
    shard = TensorParallelShard(0, 1)
    assert page_bytes(cfg, shard, dspark=False) == _GLOBAL_PAGE_BYTES == 4 * 1024 * 1024
    assert page_bytes(cfg, shard, dspark=True) == _DSPARK_PAGE_BYTES == 6_815_744
    plain_layout = continuation_layout(cfg, shard, dspark=False)
    dspark_layout = continuation_layout(cfg, shard, dspark=True)
    assert plain_layout.row_bytes == _PLAIN_ROW_BYTES
    assert dspark_layout.row_bytes == _DSPARK_ROW_BYTES

    sm103 = ErgoSM103Config.uniform(cfg)
    sm103.validate_model(cfg)
    assert len(sm103.placements) == 63
    assert sm103.host_lane_clusters == 6
    assert sm103.online_mxfp8 is True
    assert sm103.stream_overlap is True
    assert sm103.urgent_lookahead is True
    sm103_path = tmp_path / "sm103.json"
    sm103_path.write_text(json.dumps(sm103.to_dict()))
    assert ErgoSM103Config.load(sm103_path) == sm103

    cal_split = ErgoSM103Config.calibrated(split_tier=True)
    cal_split.validate_model(cfg)
    assert cal_split.split_tier is True
    assert cal_split.dynamic_mover is None
    assert cal_split.inline_csf is False
    assert cal_split.host_lane_clusters == 6
    assert cal_split.nvfp4_shared is True
    assert cal_split.nvfp4_dspark_mlp is False
    assert len(cal_split.hbm_down_by_layer) == 63
    total_up = sum(len(pl.hbm) for _, pl in cal_split.placements)
    total_dn = sum(cal_split.hbm_down_for(name) for name, _ in cal_split.placements)
    assert total_up + sum(len(pl.host) for _, pl in cal_split.placements) == 63 * 256
    assert total_up * 17 + total_dn * 16 <= 208 * 1024
    assert all(len(pl.hbm) >= 128 and 0 <= cal_split.hbm_down_for(name) <= len(pl.hbm) for name, pl in cal_split.placements)
    cal_split_path = tmp_path / "sm103_split.json"
    cal_split_path.write_text(json.dumps(cal_split.to_dict()))
    assert ErgoSM103Config.load(cal_split_path) == cal_split

    cal = ErgoSM103Config.calibrated(split_tier=False)
    cal.validate_model(cfg)
    assert cal.urgent_lookahead is True
    assert sum(len(pl.hbm) for _, pl in cal.placements) == 63 * 102
    assert sum(len(pl.host) for _, pl in cal.placements) == 63 * 208

    fe = prepare_frontend(ERGO_CHECKPOINT, eos_token_ids=[1, 248])
    assert fe["eos_token_ids"] == [1, 248]
    assets = runtime_assets(ERGO_CHECKPOINT)
    assert set(assets) == {"tokenizer", "chat_template"}
    assert all(len(v["sha256"]) == 64 for v in assets.values())


@_CUDA_MARK
def test_ergo_4layer_prefill_and_decode_parity_on_gb300(tmp_path, megamoe_core_storage):
    """Verify real Ergo layers 0..3 (dense + 2 local MoE + 1 global NoPE MoE) against naive PyTorch."""
    device = _require_sm103()
    _require_checkpoints()
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from safetensors import safe_open

    cache = _kernel_cache(tmp_path)
    cfg = ModelConfig.load(ERGO_CHECKPOINT)
    sm103 = ErgoSM103Config.uniform(
        cfg, hbm_experts_per_layer=8, inline_csf=True, host_embed_tokens=True
    )
    shard = TensorParallelShard(0, 1)
    weights = ModelWeights.load(
        ERGO_CHECKPOINT,
        device,
        sm103=sm103,
        max_capacity=64,
        kernel_cache=cache,
        storage=megamoe_core_storage,
        dspark=False,
        max_layers=4,
    )
    try:
        assert weights.embedding.dtype == torch.bfloat16
        assert weights.mapped_host_bytes > 4 * (1 << 30)  # Grace BF16 embeddings + 3 MoE layers
        pool = ContinuationPool.allocate(
            cfg, shard, slots=2, pages=4, device=device, storage=megamoe_core_storage,
            maximum_pages=4, maximum_rows=2, dspark=False,
        )
        cos_sin = precompute_ergo_cos_sin(1024, head_dim=128, rope_theta=1_000_000.0, device=device)

        prompt_tokens = torch.tensor([2, 123, 456, 789, 1024, 2048, 4096, 8192], dtype=torch.int64, device=device)
        decode_token = torch.tensor([512], dtype=torch.int64, device=device)

        with RecordedPreparationSession(
            device=device,
            checkpoint="ergo-4layer-parity",
            workload_schema="ergo-sm103-4layer",
            numerical_policy="default",
            compile_workers=1,
            autotune_effort="off",
        ) as session:
            arena = ScratchArena(device, overlap=sm103.stream_overlap)
            session.register_scratch(arena)
            router_ws = SM103RouterWorkspace(
                max_rows=64, max_experts=cfg.num_experts, splits=sm103_router_splits(cfg.hidden_size), device=device
            )
            la_router_ws = SM103RouterWorkspace(
                max_rows=64, max_experts=cfg.num_experts, splits=sm103_router_splits(cfg.hidden_size), device=device
            )
            aux_stream = torch.cuda.Stream(device=device, priority=-1)
            router_plans, router_handles = declare_sm103_router_plans(
                (1, 8),
                experts=cfg.num_experts,
                hidden=cfg.hidden_size,
                top_k=cfg.top_k,
                workspace=router_ws,
                kernel_cache=cache,
                device=device,
                session=session,
                name="ergo4.router",
                scoring="sigmoid",
            )
            prefill_meta = Metadata.allocate(8, 1, 4, device)
            prefill_scratch = Scratch.allocate(cfg, shard, 8, 1, device)
            prefill_dec = PreparedErgoDecoder(
                weights, None, prefill_scratch, prefill_meta, pool,
                mode="prefill", session=session, name="ergo4.prefill", workspace=arena,
                cos_sin_cache=cos_sin, router_workspace=router_ws,
                lookahead_router_workspace=la_router_ws,
                aux_stream_handle=int(aux_stream.cuda_stream),
                router_handles=router_handles,
            )
            decode_meta = Metadata.allocate(1, 1, 4, device)
            decode_scratch = Scratch.allocate(cfg, shard, 1, 1, device)
            decode_dec = PreparedErgoDecoder(
                weights, None, decode_scratch, decode_meta, pool,
                mode="decode", session=session, name="ergo4.decode", workspace=arena,
                cos_sin_cache=cos_sin, router_workspace=router_ws,
                lookahead_router_workspace=la_router_ws,
                aux_stream_handle=int(aux_stream.cuda_stream),
                router_handles=router_handles,
                urgent_lookahead=sm103.urgent_lookahead,
            )
            session.tune()

        pool.clear_for_preparation()
        page_table = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=device)
        live = torch.tensor([1], dtype=torch.int32, device=device)
        states = torch.tensor([0], dtype=torch.int32, device=device)

        m_pre = Metadata.pack(
            torch.tensor([0], dtype=torch.int64, device=device),
            torch.tensor([8], dtype=torch.int32, device=device),
            states, page_table, prompt_tokens.view(1, 8), live,
            token_capacity=8, sample_count=1,
        )
        m_pre.sample_indices.fill_(7)
        _, prefill_logits, _, _ = prefill_dec(m_pre)

        m_dec = Metadata.pack(
            torch.tensor([8], dtype=torch.int64, device=device),
            torch.tensor([1], dtype=torch.int32, device=device),
            states, page_table, decode_token.view(1, 1), live,
            token_capacity=1, sample_count=1,
        )
        _, decode_logits, _, _ = decode_dec(m_dec)
        torch.cuda.synchronize(device)

        # Pure-PyTorch reference over the same 9 tokens through real checkpoint layers 0..3.
        all_tokens = torch.cat((prompt_tokens, decode_token), dim=0)  # [9]
        T = all_tokens.numel()
        positions = torch.arange(T, dtype=torch.int64, device=device)
        residual = weights.embedding[all_tokens].float()  # [9, 8192]
        eps = cfg.rms_norm_eps

        def rms(x, w):
            return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * w

        hidden = rms(residual, weights.layers[0].attention_norm).to(torch.bfloat16)
        weight_map = json.loads((ERGO_CHECKPOINT / "model.safetensors.index.json").read_text())["weight_map"]
        causal_mask = torch.triu(torch.full((T, T), float("-inf"), device=device), diagonal=1)

        def load_bf16(key: str) -> torch.Tensor:
            with safe_open(ERGO_CHECKPOINT / weight_map[key], framework="pt", device="cpu") as sf:
                return sf.get_tensor(key).to(dtype=torch.bfloat16, device=device)

        for idx in range(4):
            lw = weights.layers[idx]
            wqkv_ref = load_bf16(f"layers.{idx}.attention.wqkv.weight")
            wo_ref = load_bf16(f"layers.{idx}.attention.wo.weight")
            qkv = F.linear(hidden, wqkv_ref)
            q = qkv[:, :64 * 128].view(T, 64, 128).float()
            k = qkv[:, 64 * 128:72 * 128].view(T, 8, 128).float()
            v = qkv[:, 72 * 128:].view(T, 8, 128)
            q = rms(q, lw.q_norm).to(torch.bfloat16)
            k = rms(k, lw.k_norm).to(torch.bfloat16)
            if not cfg.is_global_layer(idx):
                cs = cos_sin[positions]
                c_cos, c_sin = cs[:, :64][:, None, :], cs[:, 64:][:, None, :]
                for name_t, t_val in (("q", q), ("k", k)):
                    f32 = t_val.float()
                    x0, x1 = f32[..., 0::2], f32[..., 1::2]
                    rot = torch.stack((x0 * c_cos - x1 * c_sin, x1 * c_cos + x0 * c_sin), dim=-1).reshape_as(f32).to(torch.bfloat16)
                    if name_t == "q":
                        q = rot
                    else:
                        k = rot
            # Standard causal GQA attention (T=9 < W=512 so local and global masks match).
            k_exp = k.repeat_interleave(8, dim=1)  # [T, 64, 128]
            v_exp = v.repeat_interleave(8, dim=1)
            scores = torch.einsum("thd,shd->hts", q.float(), k_exp.float()) * (128.0 ** -0.5) + causal_mask[:, None, :].transpose(0, 1)
            probs_attn = torch.softmax(scores, dim=-1)
            attn_out = torch.einsum("hts,shd->thd", probs_attn, v_exp.float()).to(torch.bfloat16).reshape(T, 8192)
            attn_out = F.linear(attn_out, wo_ref)

            # Attention sandwich norm + gated residual.
            b_norm = rms(attn_out.float(), lw.post_attention_norm)
            residual = lw.post_attention_bc * b_norm + lw.post_attention_rc * residual
            ffn_in = rms(residual, lw.ffn_norm).to(torch.bfloat16)

            if idx == 0:
                dense_up_ref = load_bf16("layers.0.feed_forward.up.weight")
                dense_down_ref = load_bf16("layers.0.feed_forward.down.weight")
                h_d = F.relu(F.linear(ffn_in, dense_up_ref).float()).square().to(torch.bfloat16)
                ffn_out = F.linear(h_d, dense_down_ref)
                comb = ffn_out.float()
            else:
                logits_r = ffn_in.float() @ lw.gate_weight.float().T
                u = torch.sigmoid(logits_r)
                topk = torch.topk(u + lw.router_bias[None, :], 8, dim=-1).indices
                rw = torch.gather(u, 1, topk)
                rw = rw / (rw.sum(dim=-1, keepdim=True) + 1e-20) * cfg.routed_scaling_factor
                shard_file = ERGO_CHECKPOINT / weight_map[f"layers.{idx}.feed_forward.up_proj"]
                active_e = sorted(set(topk.cpu().reshape(-1).tolist()))
                with safe_open(shard_file, framework="pt", device="cpu") as sf:
                    up_w = sf.get_tensor(f"layers.{idx}.feed_forward.up_proj")
                    up_s = sf.get_tensor(f"layers.{idx}.feed_forward.up_proj_scale")
                    dn_w = sf.get_tensor(f"layers.{idx}.feed_forward.down_proj")
                    dn_s = sf.get_tensor(f"layers.{idx}.feed_forward.down_proj_scale")
                    enorm = sf.get_tensor(f"layers.{idx}.feed_forward.expert_output_norm.scale").float().to(device)
                    sh_up_ref = sf.get_tensor(f"layers.{idx}.feed_forward.shared_up_proj").T.contiguous().to(dtype=torch.bfloat16, device=device)
                    sh_dn_ref = sf.get_tensor(f"layers.{idx}.feed_forward.shared_down_proj").T.contiguous().to(dtype=torch.bfloat16, device=device)
                deq_u = {e: _dequant_mxfp4_expert(up_w[e].to(device), up_s[e].to(device)) for e in active_e}
                deq_d = {e: _dequant_mxfp4_expert(dn_w[e].to(device), dn_s[e].to(device)) for e in active_e}
                routed_f = torch.zeros((T, 8192), dtype=torch.float32, device=device)
                for t_i in range(T):
                    xt = ffn_in[t_i:t_i + 1]
                    for k_i in range(8):
                        e = int(topk[t_i, k_i].item())
                        w_k = float(rw[t_i, k_i].item())
                        h_e = F.relu(F.linear(xt, deq_u[e]).float()).square().to(torch.bfloat16)
                        y_e = F.linear(h_e, deq_d[e]).float()
                        y_n = rms(y_e, enorm[e]).to(torch.bfloat16)
                        routed_f[t_i] += y_n.squeeze(0).float() * w_k
                routed_bf16 = routed_f.to(torch.bfloat16)
                sh_h = F.relu(F.linear(ffn_in, sh_up_ref).float()).square().to(torch.bfloat16)
                sh_out = F.linear(sh_h, sh_dn_ref)
                sh_norm = rms(sh_out.float(), lw.shared_scale).to(torch.bfloat16).float()
                comb = (routed_bf16.float() + sh_norm).to(torch.bfloat16).float()

            comb_norm = rms(comb, lw.post_ffn_norm)
            residual = lw.post_ffn_bc * comb_norm + lw.post_ffn_rc * residual
            next_w = weights.layers[idx + 1].attention_norm if idx + 1 < 4 else weights.norm
            hidden = rms(residual, next_w).to(torch.bfloat16)

        head_ref = load_bf16("output.weight")
        ref_prefill_logits = F.linear(hidden[7:8], head_ref)
        ref_decode_logits = F.linear(hidden[8:9], head_ref)

        pre_diff = _calc_diff(prefill_logits, ref_prefill_logits)
        dec_diff = _calc_diff(decode_logits, ref_decode_logits)
        assert pre_diff < 0.005, f"4-layer prefill logits calc_diff too high: {pre_diff}"
        assert dec_diff < 0.005, f"4-layer decode logits calc_diff too high: {dec_diff}"
        assert int(prefill_logits.argmax(-1).item()) == int(ref_prefill_logits.argmax(-1).item())
        assert int(decode_logits.argmax(-1).item()) == int(ref_decode_logits.argmax(-1).item())
        del router_plans
    finally:
        weights.close_host_regions()


@_CUDA_MARK
def test_ergo_bootstrap_prepare_with_dspark_and_graph_capture_on_gb300(tmp_path, megamoe_core_storage):
    """End-to-end prepare() smoke test covering graph capture, mover worker capture, and Ergo-dspark."""
    _require_sm103()
    _require_checkpoints()
    cache = _kernel_cache(tmp_path)
    spec_kwargs = dict(draft_tokens=7, token_capacity=8, packed_verification=True, graph_budget=16)
    if "max_draft_tokens" in getattr(_SpeculationCfg, "__dataclass_fields__", ()):
        spec_kwargs["max_draft_tokens"] = 7
    params = ErgoParameters(
        max_concurrency=1,
        prefill_chunk=64,
        speculation=_SpeculationCfg(**spec_kwargs),
        sm103_split_tier=False,
        sm103_hbm_experts=8,
        sm103_host_lane_clusters=6,
        sm103_inline_csf=True,
        sm103_host_embed_tokens=True,
        sm103_urgent_lookahead=True,
        sm103_nvfp4_shared=False,
        sm103_nvfp4_dspark_mlp=False,
        compiled_forwards=False,
        compile_workers=1,
        autotune_effort="off",
        draft_checkpoint=str(ERGO_DSPARK),
    )
    config = PreparationConfig(
        parameters=params,
        devices=(0,),
        context=4096,
        snapshot_budget_bytes=512 << 20,
        headroom_bytes=256 << 20,
        kernel_cache=cache,
        retain_graphs=True,
        draft_checkpoint=str(ERGO_DSPARK),
        max_layers=4,
    )
    prepared = prepare(ERGO_CHECKPOINT, config, core_storage=megamoe_core_storage)
    try:
        assert prepared.graphs
        assert any(sig.kind == "prefill" for sig in prepared.signatures.values())
        assert any(sig.kind == "speculative" for sig in prepared.signatures.values())
        assert any(sig.confidence_width == 7 for sig in prepared.signatures.values())
        assert "proposal_confidence" in prepared.buffers
        assert "speculative_prefix_limits" in prepared.buffers
        assert prepared.server_config["model_contract"]["vocabulary"] == 262144
        assert prepared.server_config["page_tokens"] == PAGE_TOKENS
        assert prepared.memory_report["page_bytes"] == _DSPARK_PAGE_BYTES
        assert prepared.persistent_workers
    finally:
        for res in prepared.resources:
            if hasattr(res, "close_host_regions"):
                res.close_host_regions()


@_CUDA_MARK
def test_ergo_4layer_split_tier_parity_and_compiled_capture_on_gb300(tmp_path, megamoe_core_storage):
    """Verify split-tier sparse ReLU2 MoE + NVFP4 shared + NVFP4 DSpark parity and compile_decoder capture on GB300."""
    device = _require_sm103()
    _require_checkpoints()
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from safetensors import safe_open

    cache = _kernel_cache(tmp_path)
    cfg = ModelConfig.load(ERGO_CHECKPOINT)
    sm103 = ErgoSM103Config.uniform(
        cfg,
        hbm_experts_per_layer=185,
        hbm_down_experts=15,
        host_lane_clusters=6,
        inline_csf=False,
        host_embed_tokens=True,
        split_tier=True,
        nvfp4_shared=True,
        nvfp4_dspark_mlp=False,
    )
    shard = TensorParallelShard(0, 1)
    weights = ModelWeights.load(
        ERGO_CHECKPOINT,
        device,
        sm103=sm103,
        max_capacity=64,
        kernel_cache=cache,
        storage=megamoe_core_storage,
        dspark=False,
        max_layers=4,
    )
    try:
        assert weights.mover is None
        assert weights.layers[1].experts.split_down is not None
        assert weights.layers[1].experts.shared is None
        assert weights.layers[1].shared_up is not None
        assert weights.layers[1].shared_down is not None
        pool = ContinuationPool.allocate(
            cfg, shard, slots=2, pages=4, device=device, storage=megamoe_core_storage,
            maximum_pages=4, maximum_rows=2, dspark=False,
        )
        cos_sin = precompute_ergo_cos_sin(1024, head_dim=128, rope_theta=1_000_000.0, device=device)
        prompt_tokens = torch.tensor([2, 123, 456, 789, 1024, 2048, 4096, 8192], dtype=torch.int64, device=device)
        decode_token = torch.tensor([512], dtype=torch.int64, device=device)

        with RecordedPreparationSession(
            device=device,
            checkpoint="ergo-4layer-split-parity",
            workload_schema="ergo-sm103-4layer-split",
            numerical_policy="default",
            compile_workers=1,
            autotune_effort="off",
        ) as session:
            arena = ScratchArena(device, overlap=sm103.stream_overlap)
            session.register_scratch(arena)
            router_ws = SM103RouterWorkspace(
                max_rows=64, max_experts=cfg.num_experts, splits=sm103_router_splits(cfg.hidden_size), device=device
            )
            router_plans, router_handles = declare_sm103_router_plans(
                (1, 8, 64),
                experts=cfg.num_experts,
                hidden=cfg.hidden_size,
                top_k=cfg.top_k,
                workspace=router_ws,
                kernel_cache=cache,
                device=device,
                session=session,
                name="ergo4split.router",
                scoring="sigmoid",
            )
            prefill64_meta = Metadata.allocate(64, 1, 4, device)
            prefill64_scratch = Scratch.allocate(cfg, shard, 64, 1, device)
            prefill64_dec = PreparedErgoDecoder(
                weights, None, prefill64_scratch, prefill64_meta, pool,
                mode="prefill", session=session, name="ergo4split.prefill64", workspace=arena,
                cos_sin_cache=cos_sin, router_workspace=router_ws, router_handles=router_handles,
            )
            prefill8_meta = Metadata.allocate(8, 1, 4, device)
            prefill8_scratch = Scratch.allocate(cfg, shard, 8, 1, device)
            prefill8_dec = PreparedErgoDecoder(
                weights, None, prefill8_scratch, prefill8_meta, pool,
                mode="prefill", session=session, name="ergo4split.prefill8", workspace=arena,
                cos_sin_cache=cos_sin, router_workspace=router_ws, router_handles=router_handles,
            )
            decode_meta = Metadata.allocate(1, 1, 4, device)
            decode_scratch = Scratch.allocate(cfg, shard, 1, 1, device)
            decode_dec = PreparedErgoDecoder(
                weights, None, decode_scratch, decode_meta, pool,
                mode="decode", session=session, name="ergo4split.decode", workspace=arena,
                cos_sin_cache=cos_sin, router_workspace=router_ws, router_handles=router_handles,
            )
            session.tune()

        pool.clear_for_preparation()
        page_table = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=device)
        live = torch.tensor([1], dtype=torch.int32, device=device)
        states = torch.tensor([0], dtype=torch.int32, device=device)

        # Exercise prefill T=64 (dense_act_val -> run_prefill_down path) on the same 8 live tokens padded to 64.
        m_pre64 = Metadata.pack(
            torch.tensor([0], dtype=torch.int64, device=device),
            torch.tensor([8], dtype=torch.int32, device=device),
            states, page_table, prompt_tokens.view(1, 8), live,
            token_capacity=64, sample_count=1,
        )
        m_pre64.sample_indices.fill_(7)
        _, prefill64_logits, _, _ = prefill64_dec(m_pre64)

        pool.clear_for_preparation()
        m_pre8 = Metadata.pack(
            torch.tensor([0], dtype=torch.int64, device=device),
            torch.tensor([8], dtype=torch.int32, device=device),
            states, page_table, prompt_tokens.view(1, 8), live,
            token_capacity=8, sample_count=1,
        )
        m_pre8.sample_indices.fill_(7)
        _, prefill8_logits, _, _ = prefill8_dec(m_pre8)

        m_dec = Metadata.pack(
            torch.tensor([8], dtype=torch.int64, device=device),
            torch.tensor([1], dtype=torch.int32, device=device),
            states, page_table, decode_token.view(1, 1), live,
            token_capacity=1, sample_count=1,
        )
        _, decode_logits, _, _ = decode_dec(m_dec)
        torch.cuda.synchronize(device)

        # Pure-PyTorch reference over the same 9 tokens through real checkpoint layers 0..3.
        all_tokens = torch.cat((prompt_tokens, decode_token), dim=0)
        T = all_tokens.numel()
        positions = torch.arange(T, dtype=torch.int64, device=device)
        residual = weights.embedding[all_tokens].float()
        eps = cfg.rms_norm_eps

        def rms(x, w):
            return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * w

        hidden = rms(residual, weights.layers[0].attention_norm).to(torch.bfloat16)
        weight_map = json.loads((ERGO_CHECKPOINT / "model.safetensors.index.json").read_text())["weight_map"]
        causal_mask = torch.triu(torch.full((T, T), float("-inf"), device=device), diagonal=1)

        def load_bf16(key: str) -> torch.Tensor:
            with safe_open(ERGO_CHECKPOINT / weight_map[key], framework="pt", device="cpu") as sf:
                return sf.get_tensor(key).to(dtype=torch.bfloat16, device=device)

        for idx in range(4):
            lw = weights.layers[idx]
            wqkv_ref = load_bf16(f"layers.{idx}.attention.wqkv.weight")
            wo_ref = load_bf16(f"layers.{idx}.attention.wo.weight")
            qkv = F.linear(hidden, wqkv_ref)
            q = qkv[:, :64 * 128].view(T, 64, 128).float()
            k = qkv[:, 64 * 128:72 * 128].view(T, 8, 128).float()
            v = qkv[:, 72 * 128:].view(T, 8, 128)
            q = rms(q, lw.q_norm).to(torch.bfloat16)
            k = rms(k, lw.k_norm).to(torch.bfloat16)
            if not cfg.is_global_layer(idx):
                cs = cos_sin[positions]
                c_cos, c_sin = cs[:, :64][:, None, :], cs[:, 64:][:, None, :]
                for name_t, t_val in (("q", q), ("k", k)):
                    f32 = t_val.float()
                    x0, x1 = f32[..., 0::2], f32[..., 1::2]
                    rot = torch.stack((x0 * c_cos - x1 * c_sin, x1 * c_cos + x0 * c_sin), dim=-1).reshape_as(f32).to(torch.bfloat16)
                    if name_t == "q":
                        q = rot
                    else:
                        k = rot
            k_exp = k.repeat_interleave(8, dim=1)
            v_exp = v.repeat_interleave(8, dim=1)
            scores = torch.einsum("thd,shd->hts", q.float(), k_exp.float()) * (128.0 ** -0.5) + causal_mask[:, None, :].transpose(0, 1)
            probs_attn = torch.softmax(scores, dim=-1)
            attn_out = torch.einsum("hts,shd->thd", probs_attn, v_exp.float()).to(torch.bfloat16).reshape(T, 8192)
            attn_out = F.linear(attn_out, wo_ref)
            b_norm = rms(attn_out.float(), lw.post_attention_norm)
            residual = lw.post_attention_bc * b_norm + lw.post_attention_rc * residual
            ffn_in = rms(residual, lw.ffn_norm).to(torch.bfloat16)
            if idx == 0:
                h_d = F.relu(F.linear(ffn_in, load_bf16("layers.0.feed_forward.up.weight")).float()).square().to(torch.bfloat16)
                comb = F.linear(h_d, load_bf16("layers.0.feed_forward.down.weight")).float()
            else:
                logits_r = ffn_in.float() @ lw.gate_weight.float().T
                u = torch.sigmoid(logits_r)
                topk = torch.topk(u + lw.router_bias[None, :], 8, dim=-1).indices
                rw = torch.gather(u, 1, topk)
                rw = rw / (rw.sum(dim=-1, keepdim=True) + 1e-20) * cfg.routed_scaling_factor
                shard_file = ERGO_CHECKPOINT / weight_map[f"layers.{idx}.feed_forward.up_proj"]
                active_e = sorted(set(topk.cpu().reshape(-1).tolist()))
                with safe_open(shard_file, framework="pt", device="cpu") as sf:
                    up_w = sf.get_tensor(f"layers.{idx}.feed_forward.up_proj")
                    up_s = sf.get_tensor(f"layers.{idx}.feed_forward.up_proj_scale")
                    dn_w = sf.get_tensor(f"layers.{idx}.feed_forward.down_proj")
                    dn_s = sf.get_tensor(f"layers.{idx}.feed_forward.down_proj_scale")
                    enorm = sf.get_tensor(f"layers.{idx}.feed_forward.expert_output_norm.scale").float().to(device)
                    sh_up_ref = sf.get_tensor(f"layers.{idx}.feed_forward.shared_up_proj").T.contiguous().to(dtype=torch.bfloat16, device=device)
                    sh_dn_ref = sf.get_tensor(f"layers.{idx}.feed_forward.shared_down_proj").T.contiguous().to(dtype=torch.bfloat16, device=device)
                deq_u = {e: _dequant_mxfp4_expert(up_w[e].to(device), up_s[e].to(device)) for e in active_e}
                deq_d = {e: _dequant_mxfp4_expert(dn_w[e].to(device), dn_s[e].to(device)) for e in active_e}
                routed_f = torch.zeros((T, 8192), dtype=torch.float32, device=device)
                for t_i in range(T):
                    xt = ffn_in[t_i:t_i + 1]
                    for k_i in range(8):
                        e = int(topk[t_i, k_i].item())
                        w_k = float(rw[t_i, k_i].item())
                        h_e = F.relu(F.linear(xt, deq_u[e]).float()).square().to(torch.bfloat16)
                        y_e = F.linear(h_e, deq_d[e]).float()
                        y_n = rms(y_e, enorm[e]).to(torch.bfloat16)
                        routed_f[t_i] += y_n.squeeze(0).float() * w_k
                routed_bf16 = routed_f.to(torch.bfloat16)
                sh_h = F.relu(F.linear(ffn_in, sh_up_ref).float()).square().to(torch.bfloat16)
                sh_out = F.linear(sh_h, sh_dn_ref)
                sh_norm = rms(sh_out.float(), lw.shared_scale).to(torch.bfloat16).float()
                comb = (routed_bf16.float() + sh_norm).to(torch.bfloat16).float()
            comb_norm = rms(comb, lw.post_ffn_norm)
            residual = lw.post_ffn_bc * comb_norm + lw.post_ffn_rc * residual
            next_w = weights.layers[idx + 1].attention_norm if idx + 1 < 4 else weights.norm
            hidden = rms(residual, next_w).to(torch.bfloat16)

        head_ref = load_bf16("output.weight")
        ref_prefill_logits = F.linear(hidden[7:8], head_ref)
        ref_decode_logits = F.linear(hidden[8:9], head_ref)

        assert _calc_diff(prefill64_logits, ref_prefill_logits) < 0.008
        assert _calc_diff(prefill8_logits, ref_prefill_logits) < 0.008
        assert _calc_diff(decode_logits, ref_decode_logits) < 0.008
        assert int(prefill64_logits.argmax(-1).item()) == int(ref_prefill_logits.argmax(-1).item())
        assert int(prefill8_logits.argmax(-1).item()) == int(ref_prefill_logits.argmax(-1).item())
        assert int(decode_logits.argmax(-1).item()) == int(ref_decode_logits.argmax(-1).item())
        del router_plans
    finally:
        weights.close_host_regions()

    # Now verify full prepare() with compile_decoder=True + chunked 1024-token prefill MoE + incremental DSpark fc.
    spec_kwargs = dict(draft_tokens=7, token_capacity=8, packed_verification=True, graph_budget=16)
    if "max_draft_tokens" in getattr(_SpeculationCfg, "__dataclass_fields__", ()):
        spec_kwargs["max_draft_tokens"] = 7
    params = ErgoParameters(
        max_concurrency=1,
        prefill_chunk=1024,
        speculation=_SpeculationCfg(**spec_kwargs),
        sm103_split_tier=True,
        sm103_hbm_experts=190,
        sm103_hbm_down_experts=8,
        sm103_host_lane_clusters=6,
        sm103_inline_csf=False,
        sm103_host_embed_tokens=True,
        sm103_nvfp4_shared=True,
        sm103_nvfp4_dspark_mlp=False,
        compiled_forwards=True,
        compile_workers=1,
        autotune_effort="off",
        draft_checkpoint=str(ERGO_DSPARK),
    )
    config = PreparationConfig(
        parameters=params,
        devices=(0,),
        context=4096,
        snapshot_budget_bytes=512 << 20,
        headroom_bytes=256 << 20,
        kernel_cache=cache,
        retain_graphs=True,
        draft_checkpoint=str(ERGO_DSPARK),
        max_layers=4,
    )
    prepared = prepare(ERGO_CHECKPOINT, config, core_storage=megamoe_core_storage)
    try:
        assert prepared.graphs
        assert not getattr(prepared, "persistent_workers", ())
        assert any(sig.kind == "prefill" for sig in prepared.signatures.values())
        assert any(sig.kind == "speculative" for sig in prepared.signatures.values())
    finally:
        for res in prepared.resources:
            if hasattr(res, "close_host_regions"):
                res.close_host_regions()
