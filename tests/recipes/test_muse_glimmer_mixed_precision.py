# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and SM121 CUDA tests for Muse-Glimmer mixed-precision MXFP8/BF16 weights and calibrated FP8 KV."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.window_attention import commit_window, stage_windows
from hyperflare_recipes.recipes.muse_glimmer.attention import projection_activation_mode
from hyperflare_recipes.recipes.muse_glimmer.config import ModelConfig, PREFIX, glimmer_quantized_layers
from hyperflare_recipes.recipes.muse_glimmer.recipe import (
    RECIPE,
    MuseGlimmerCheckpoint,
    inspect_replacement,
)
from hyperflare_recipes.recipes.muse_glimmer.weights import GlimmerLoader
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.preparation.checkpoint import inspect_indexed_checkpoint


def _base_config(*, mixed_qad: bool = False, lm_head_mode: str = "w4a16", kv_algo: str | None = None) -> dict:
    qlayers: dict[str, dict] = {}
    if not mixed_qad:
        qlayers[PREFIX + ".embed_tokens"] = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
    if lm_head_mode == "w4a16":
        qlayers["lm_head"] = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
    elif lm_head_mode == "mxfp8":
        qlayers["lm_head"] = {"quant_algo": "MXFP8", "group_size": 32}
    elif lm_head_mode != "bf16":
        raise ValueError(lm_head_mode)

    attn_spec = {"quant_algo": "MXFP8", "group_size": 32} if mixed_qad else {"quant_algo": "W4A16_NVFP4", "group_size": 16}
    for layer in range(52):
        base = f"{PREFIX}.layers.{layer}"
        for role in ("q", "k", "v", "gate", "o"):
            qlayers[f"{base}.self_attn.{role}_proj"] = dict(attn_spec)
        for role in ("gate", "up", "down"):
            qlayers[f"{base}.mlp.{role}_proj"] = {"quant_algo": "NVFP4", "group_size": 16}

    fc1_spec = {"quant_algo": "MXFP8", "group_size": 32} if mixed_qad else {"quant_algo": "W4A16_NVFP4", "group_size": 16}
    for layer in range(50):
        vbase = f"model.vision_tower.layers.{layer}"
        for role in ("attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj", "mlp.fc2"):
            qlayers[f"{vbase}.{role}"] = {"quant_algo": "MXFP8", "group_size": 32}
        qlayers[f"{vbase}.mlp.fc1"] = dict(fc1_spec)

    return {
        "model_type": "muse_glimmer",
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "image_token_id": 200092,
        "video_token_id": 200091,
        "out_hidden_size": 6144,
        "projector_hidden_size": 4096,
        "projector_hidden_act": "gelu",
        "text_config": {
            "model_type": "muse_glimmer_text",
            "hidden_activation": "silu",
            "attention_bias": False,
            "tie_word_embeddings": False,
            "hidden_size": 6656,
            "intermediate_size": 19968,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "num_hidden_layers": 52,
            "vocab_size": 202048,
            "sliding_window": 2048,
            "layer_types": (["sliding_attention"] * 3 + ["full_attention"]) * 13,
            "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0] * 13,
            "rope_parameters": {"rope_type": "default"},
            "rms_norm_eps": 1e-6,
            "post_norm_eps": 1e-6,
            "qk_scale_factor": 1.0,
            "output_multiplier": 1.0,
            "final_logit_softcapping": 30.0,
            "max_position_embeddings": 1_048_576,
            "eos_token_id": [200001, 200008],
        },
        "vision_config": {
            "model_type": "muse_glimmer_vision",
            "hidden_size": 1536,
            "intermediate_size": 8960,
            "num_attention_heads": 16,
            "num_hidden_layers": 50,
            "patch_size": 14,
            "patch_temporal": 2,
            "merge_size": 2,
            "pos_emb_height": 32,
            "pos_emb_width": 32,
            "hidden_act": "gelu",
            "layer_types": ["window_attention"] * 46 + ["full_attention"] * 4,
            "layer_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 10000.0},
        },
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": kv_algo,
            "quantized_layers": qlayers,
        },
    }


def test_config_accepts_el8_mixed_precision_bf16_head_and_fp8_kv():
    raw = _base_config(mixed_qad=True, lm_head_mode="bf16", kv_algo="FP8")
    cfg = ModelConfig.from_dict(raw)
    assert cfg.kv_cache_quant_algo == "FP8"
    assert (PREFIX + ".embed_tokens") not in cfg.quantization
    assert "lm_head" not in cfg.quantization
    assert cfg.quantization[f"{PREFIX}.layers.0.self_attn.q_proj"]["quant_algo"] == "MXFP8"
    assert cfg.quantization["model.vision_tower.layers.0.mlp.fc1"]["quant_algo"] == "MXFP8"


def test_config_accepts_mxfp8_lm_head_and_weight_block_size():
    raw = _base_config(mixed_qad=True, lm_head_mode="mxfp8", kv_algo="FP8")
    raw["quantization_config"]["quantized_layers"]["lm_head"] = {
        "quant_algo": "MXFP8",
        "weight_block_size": [1, 32],
    }
    cfg = ModelConfig.from_dict(raw)
    assert cfg.quantization["lm_head"]["quant_algo"] == "MXFP8"


def test_config_rejects_unsupported_kv_algo_and_mismatched_qkv_group():
    raw = _base_config(mixed_qad=True, lm_head_mode="bf16", kv_algo="NVFP4")
    with pytest.raises(ValueError, match="kv_cache_quant_algo"):
        glimmer_quantized_layers(raw)

    mixed_qkv = _base_config(mixed_qad=True, lm_head_mode="bf16", kv_algo="FP8")
    mixed_qkv["quantization_config"]["quantized_layers"][
        f"{PREFIX}.layers.0.self_attn.k_proj"
    ] = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
    with pytest.raises(ValueError, match="share one quantization format"):
        ModelConfig.from_dict(mixed_qkv)


def test_inspect_replacement_and_online_mxfp8_validation(tmp_path):
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir()
    (meta_dir / "config.json").write_text(json.dumps(_base_config(mixed_qad=False, lm_head_mode="w4a16", kv_algo=None)))
    base_cp = RECIPE.checkpoints[0]
    meta_cp = inspect_replacement(meta_dir, base_cp)
    assert isinstance(meta_cp, MuseGlimmerCheckpoint)
    assert meta_cp.bf16_lm_head is False
    assert meta_cp.device_bytes == base_cp.device_bytes
    assert meta_cp.expansion_bytes == base_cp.expansion_bytes

    el8_dir = tmp_path / "el8"
    el8_dir.mkdir()
    (el8_dir / "config.json").write_text(json.dumps(_base_config(mixed_qad=True, lm_head_mode="bf16", kv_algo="FP8")))
    el8_cp = inspect_replacement(el8_dir, base_cp)
    assert isinstance(el8_cp, MuseGlimmerCheckpoint)
    assert el8_cp.bf16_lm_head is True
    assert el8_cp.expansion_bytes == 0
    assert meta_cp.online_quantized_device_bytes == {}
    # Checkpoint-native MXFP8 retains both scale_rows and scale_mma (34/32 B/elem), while BF16 lm_head is 64/32 B/elem.
    expected_attn_delta = 52 * ((32 * 128 * 2 + 2 * 128 * 2) + 32 * 128) * 6656 * (34 - 18) // 32
    expected_head_delta = 202048 * 6656 * (64 - 18) // 32
    expected_embed_delta = 202048 * 6656 * (32 - 9) // 16 - 4
    expected_vision_delta = 50 * 8960 * 1536 * (34 - 18) // 32
    assert el8_cp.device_bytes == meta_cp.device_bytes + expected_embed_delta + expected_head_delta + expected_attn_delta
    assert el8_cp.ranks[2].vision_bytes == meta_cp.ranks[2].vision_bytes + expected_vision_delta
    assert el8_cp.online_quantized_device_bytes["all"] == el8_cp.device_bytes - (202048 * 6656 * (64 - 33) // 32)

    params_on = replace(RECIPE.parameters, online_mxfp8=replace(RECIPE.parameters.online_mxfp8, enabled=True))
    ctx_meta = ParameterContext(recipe=RECIPE, checkpoint=meta_cp, world_size=2, root=params_on)
    with pytest.raises(UsageError, match="--online-mxfp8 requires"):
        params_on.validate(ctx_meta)

    ctx_el8 = ParameterContext(recipe=RECIPE, checkpoint=el8_cp, world_size=2, root=params_on)
    params_on.validate(ctx_el8)
    assert RECIPE.weights_bytes(el8_cp, 2, params_on) < RECIPE.weights_bytes(el8_cp, 2, RECIPE.parameters)
    manifest_keys = {k for k, _, _ in params_on.manifest_parameters(ctx_el8)}
    assert "speculation.draft_body_quantization" not in manifest_keys


def _cpu_loader(sources: dict[str, torch.Tensor]) -> GlimmerLoader:
    loader = GlimmerLoader.__new__(GlimmerLoader)
    loader._sources = sources
    loader.load_tensor = lambda name, **_: sources[name].clone()
    return loader


def test_kv_scale_loader_conventions_and_validation_cpu():
    attn = f"{PREFIX}.layers.0.self_attn"

    # 1. Flat self_attn.{k,v}_scale convention
    loader = _cpu_loader({f"{attn}.k_scale": torch.tensor(0.25), f"{attn}.v_scale": torch.tensor(0.5)})
    ks, vs = loader._load_kv_scales(attn, required=True)
    assert ks is not None and torch.allclose(ks, torch.tensor([0.25]))
    assert vs is not None and torch.allclose(vs, torch.tensor([0.5]))

    # 2. Nested k_proj.k_scale / v_proj.v_scale convention
    loader = _cpu_loader({f"{attn}.k_proj.k_scale": torch.tensor(0.125), f"{attn}.v_proj.v_scale": torch.tensor(0.75)})
    ks, vs = loader._load_kv_scales(attn, required=True)
    assert ks is not None and torch.allclose(ks, torch.tensor([0.125]))
    assert vs is not None and torch.allclose(vs, torch.tensor([0.75]))

    # 3. Reject missing when required, unpaired, ambiguous, and non-positive
    loader = _cpu_loader({})
    assert loader._load_kv_scales(attn, required=False) == (None, None)
    with pytest.raises(ValueError, match="requires paired"):
        loader._load_kv_scales(attn, required=True)

    loader = _cpu_loader({f"{attn}.k_scale": torch.tensor(0.25)})
    with pytest.raises(ValueError, match="must be paired"):
        loader._load_kv_scales(attn, required=True)

    loader = _cpu_loader({
        f"{attn}.k_scale": torch.tensor(0.25),
        f"{attn}.v_scale": torch.tensor(0.25),
        f"{attn}.k_proj.k_scale": torch.tensor(0.25),
        f"{attn}.v_proj.v_scale": torch.tensor(0.25),
    })
    with pytest.raises(ValueError, match="ambiguous"):
        loader._load_kv_scales(attn, required=True)

    loader = _cpu_loader({f"{attn}.k_scale": torch.tensor(0.0), f"{attn}.v_scale": torch.tensor(0.25)})
    with pytest.raises(ValueError, match="finite positive scalar"):
        loader._load_kv_scales(attn, required=True)

    # Multi-element, non-floating-point, and subnormal scales whose reciprocal overflows must raise ValueError.
    loader = _cpu_loader({f"{attn}.k_scale": torch.tensor([0.25, 0.5]), f"{attn}.v_scale": torch.tensor(0.25)})
    with pytest.raises(ValueError, match="finite positive scalar"):
        loader._load_kv_scales(attn, required=True)

    loader = _cpu_loader({f"{attn}.k_scale": torch.tensor(1, dtype=torch.int32), f"{attn}.v_scale": torch.tensor(0.25)})
    with pytest.raises(ValueError, match="finite positive scalar"):
        loader._load_kv_scales(attn, required=True)

    loader = _cpu_loader({f"{attn}.k_scale": torch.tensor(1e-39, dtype=torch.float32), f"{attn}.v_scale": torch.tensor(0.25)})
    with pytest.raises(ValueError, match="finite positive scalar"):
        loader._load_kv_scales(attn, required=True)


def test_head_activation_mode_threaded_to_resume_and_dflash_cpu(monkeypatch):
    from b12x.gemm.blockscaled import MXFP8LinearWeight, NVFP4LinearWeight
    from hyperflare_recipes.recipes.muse_glimmer import decoder as glimmer_decoder
    from hyperflare_recipes.recipes.muse_glimmer import dflash as glimmer_dflash

    seen_resume: list[str | None] = []

    def fake_resume_init(self, weights, *args, **kwargs):
        seen_resume.append(kwargs.get("activation_mode"))
        self.projection = lambda x: x

    monkeypatch.setattr(glimmer_decoder._PreparedResume, "__init__", fake_resume_init)
    dummy_cfg = SimpleNamespace(text={"output_multiplier": 1.0, "final_logit_softcapping": 30.0})

    mxfp8_head = MXFP8LinearWeight.__new__(MXFP8LinearWeight)
    w4a16_head = NVFP4LinearWeight.__new__(NVFP4LinearWeight)
    object.__setattr__(w4a16_head, 'activation_global_scale', None)
    bf16_head = torch.empty((4, 4), dtype=torch.bfloat16)

    glimmer_decoder.PreparedResume(SimpleNamespace(head=mxfp8_head, config=dummy_cfg))
    glimmer_decoder.PreparedResume(SimpleNamespace(head=bf16_head, config=dummy_cfg))
    glimmer_decoder.PreparedResume(SimpleNamespace(head=w4a16_head, config=dummy_cfg))
    assert seen_resume == ["auto", "auto", "a16"]

    seen_dflash: list[str | None] = []

    def fake_dflash_init(self, *args, **kwargs):
        seen_dflash.append(kwargs.get("head_activation_mode"))

    monkeypatch.setattr(glimmer_dflash.DFlash2Preparation, "__init__", fake_dflash_init)
    for head in (mxfp8_head, bf16_head, w4a16_head):
        w = SimpleNamespace(embedding=None, head=head, config=SimpleNamespace(vocabulary=202048))
        glimmer_dflash.SpeculativePreparation(w, None, None, None, None, embedding_runtime=None)
    assert seen_dflash == ["auto", "auto", "a16"]


def test_stage_and_commit_window_calibrated_fp8_scales_cpu():
    window = 4
    heads, dim = 1, 8
    scale = torch.tensor([0.05], dtype=torch.float32)

    hist_raw = torch.tensor([[[1.5, -2.0, 0.25, 3.0, -4.0, 0.5, 2.5, -1.0]],
                             [[-1.5, 2.5, 1.0, -0.5, 3.5, -2.5, 0.75, 4.0]]], dtype=torch.bfloat16)
    history = torch.zeros((2, window, heads, dim), dtype=torch.float8_e4m3fn)
    commit_window(history, hist_raw, torch.tensor(1, dtype=torch.int64), torch.tensor(0), torch.tensor(2), scale=scale)

    expected_hist = (hist_raw.float() / scale.float()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    assert torch.equal(history[1, :2], expected_hist)

    new_vals = torch.tensor([[[5.0, -6.0, 0.1, 10.0, -12.0, 1.25, -3.5, 8.0]],
                             [[-7.5, 9.0, 2.0, -11.0, 6.5, -0.25, 4.5, -9.5]]], dtype=torch.bfloat16)
    output = torch.zeros((1, 8, heads, dim), dtype=torch.float8_e4m3fn)
    meta = SimpleNamespace(
        starts=torch.tensor([2], dtype=torch.int64),
        lengths=torch.tensor([2], dtype=torch.int64),
        state_rows=torch.tensor([1], dtype=torch.int64),
        query_start_loc=torch.tensor([0, 2], dtype=torch.int64),
    )
    stage_windows(history, new_vals, output, meta, scale=scale)
    assert torch.equal(output[0, :2], expected_hist)
    expected_new = (new_vals.float() / scale.float()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    assert torch.equal(output[0, 2:4], expected_new)
    reconstructed = output[0, :4].float() * scale.float()
    reference = torch.cat([hist_raw, new_vals], dim=0).float()
    assert torch.allclose(reconstructed, reference, rtol=0.08, atol=0.1)

    commit_window(history, new_vals, torch.tensor(1, dtype=torch.int64), torch.tensor(2), torch.tensor(2), scale=scale)
    assert torch.equal(history[1, :2], expected_hist)
    assert torch.equal(history[1, 2:4], expected_new)

    # Verify BF16 history/output ignores scale cleanly.
    bf16_hist = torch.zeros((2, window, heads, dim), dtype=torch.bfloat16)
    commit_window(bf16_hist, hist_raw, torch.tensor(1, dtype=torch.int64), torch.tensor(0), torch.tensor(2), scale=scale)
    assert torch.equal(bf16_hist[1, :2], hist_raw)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1",
)
def test_el8_loader_and_kv_scales_cuda(tmp_path):
    from b12x.gemm.blockscaled import MXFP8LinearWeight, NVFP4LinearWeight
    from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch

    device = torch.device("cuda:0")
    vocab, hidden, inter = 256, 256, 256
    q_w = torch.randn((256, hidden), dtype=torch.bfloat16, device=device) * 0.1
    k_w = torch.randn((128, hidden), dtype=torch.bfloat16, device=device) * 0.1
    v_w = torch.randn((128, hidden), dtype=torch.bfloat16, device=device) * 0.1
    g_w = torch.randn((256, hidden), dtype=torch.bfloat16, device=device) * 0.1
    o_w = torch.randn((hidden, 256), dtype=torch.bfloat16, device=device) * 0.1

    tensors: dict[str, torch.Tensor] = {}
    embed_w = torch.randn((vocab, hidden), dtype=torch.bfloat16)
    head_w = torch.randn((vocab, hidden), dtype=torch.bfloat16)
    tensors[f"{PREFIX}.embed_tokens.weight"] = embed_w
    tensors["lm_head.weight"] = head_w
    tensors[f"{PREFIX}.norm.weight"] = torch.ones((hidden,), dtype=torch.bfloat16)

    base = f"{PREFIX}.layers.0"
    for name, mat in (("q", q_w), ("k", k_w), ("v", v_w), ("gate", g_w), ("o", o_w)):
        qblock = quantize_mxfp8_rows_torch(mat)
        tensors[f"{base}.self_attn.{name}_proj.weight"] = qblock.values.cpu()
        tensors[f"{base}.self_attn.{name}_proj.weight_scale_inv"] = (
            qblock.scale_rows.view(torch.uint8).reshape(mat.shape[0], hidden // 32).cpu()
        )

    tensors[f"{base}.self_attn.k_scale"] = torch.tensor(0.0625, dtype=torch.float32)
    tensors[f"{base}.self_attn.v_scale"] = torch.tensor(0.125, dtype=torch.float32)
    for ln in ("input", "post_attention", "pre_feedforward", "post_feedforward"):
        tensors[f"{base}.{ln}_layernorm.weight"] = torch.ones((hidden,), dtype=torch.bfloat16)
    for role, shape in (("gate", (inter, hidden)), ("up", (inter, hidden)), ("down", (hidden, inter))):
        tensors[f"{base}.mlp.{role}_proj.weight"] = torch.zeros((shape[0], shape[1] // 2), dtype=torch.uint8)
        tensors[f"{base}.mlp.{role}_proj.weight_scale"] = torch.ones((shape[0], shape[1] // 16), dtype=torch.float8_e4m3fn)
        tensors[f"{base}.mlp.{role}_proj.weight_scale_2"] = torch.tensor(1.0, dtype=torch.float32)
        tensors[f"{base}.mlp.{role}_proj.input_scale"] = torch.tensor(1.0, dtype=torch.float32)

    save_file(tensors, str(tmp_path / "model.safetensors"))
    qlayers = {
        f"{base}.self_attn.{r}_proj": {"quant_algo": "MXFP8", "group_size": 32}
        for r in ("q", "k", "v", "gate", "o")
    }
    for r in ("gate", "up", "down"):
        qlayers[f"{base}.mlp.{r}_proj"] = {"quant_algo": "NVFP4", "group_size": 16}
    (tmp_path / "config.json").write_text(json.dumps({
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": "FP8",
            "quantized_layers": qlayers,
        }
    }))

    tiny_cfg = ModelConfig(
        text={
            "hidden_size": hidden,
            "intermediate_size": inter,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 128,
            "num_hidden_layers": 1,
            "vocab_size": vocab,
            "sliding_window": 4,
            "layer_types": ["sliding_attention"],
            "layer_rope_theta": [500000.0],
        },
        quantization=qlayers,
        kv_cache_quant_algo="FP8",
    )
    manifest = inspect_indexed_checkpoint(tmp_path)
    shard = TensorParallelShard(0, 1)
    with GlimmerLoader(manifest, device, prefixes=(PREFIX + ".", "lm_head.")) as loader:
        emb = loader.load_embedding(tiny_cfg, shard)
        assert emb.dtype == torch.bfloat16 and torch.equal(emb.cpu(), embed_w)

        head_bf16 = loader.load_head(0, vocab, vocab, online_mxfp8=False)
        assert isinstance(head_bf16, torch.Tensor) and head_bf16.dtype == torch.bfloat16
        assert torch.equal(head_bf16.cpu(), head_w)
        assert projection_activation_mode(head_bf16) == "auto"

        head_mxfp8 = loader.load_head(0, vocab, vocab, online_mxfp8=True)
        assert isinstance(head_mxfp8, MXFP8LinearWeight)
        assert head_mxfp8.out_features == vocab
        assert projection_activation_mode(head_mxfp8) == "auto"

        layer = loader.load_layer(0, tiny_cfg, shard)
        assert isinstance(layer.qkv, MXFP8LinearWeight)
        assert isinstance(layer.output, MXFP8LinearWeight)
        assert isinstance(layer.mlp_gate_up, NVFP4LinearWeight)
        assert projection_activation_mode(layer.qkv) == "auto"
        assert projection_activation_mode(layer.output) == "auto"
        assert layer.k_scale is not None and torch.allclose(layer.k_scale.cpu(), torch.tensor([0.0625]))
        assert layer.v_scale is not None and torch.allclose(layer.v_scale.cpu(), torch.tensor([0.125]))

    # Verify calibrated FP8 SWA stage_windows + commit_window parity under CUDA & torch.compile(fullgraph=True).
    scale = torch.tensor([0.05], dtype=torch.float32, device=device)
    gen = torch.Generator(device=device).manual_seed(0)
    hist_raw = torch.randn((2, 1, 128), dtype=torch.bfloat16, device=device, generator=gen) * 4.0
    new_vals = torch.randn((2, 1, 128), dtype=torch.bfloat16, device=device, generator=gen) * 4.0
    history = torch.zeros((2, 4, 1, 128), dtype=torch.float8_e4m3fn, device=device)
    output = torch.zeros((1, 8, 1, 128), dtype=torch.float8_e4m3fn, device=device)
    meta = SimpleNamespace(
        starts=torch.tensor([2], dtype=torch.int64, device=device),
        lengths=torch.tensor([2], dtype=torch.int64, device=device),
        state_rows=torch.tensor([1], dtype=torch.int64, device=device),
        query_start_loc=torch.tensor([0, 2], dtype=torch.int64, device=device),
    )

    @torch.compile(fullgraph=True)
    def run_swa_step(h, v_init, v_new, out, row, start0, len0, s):
        commit_window(h, v_init, row, start0, len0, scale=s)
        stage_windows(h, v_new, out, meta, scale=s)
        return out

    staged = run_swa_step(
        history,
        hist_raw,
        new_vals,
        output,
        torch.tensor(1, dtype=torch.int64, device=device),
        torch.tensor(0, dtype=torch.int64, device=device),
        torch.tensor(2, dtype=torch.int64, device=device),
        scale,
    )
    reconstructed = staged[0, :4].float() * scale.float()
    reference = torch.cat([hist_raw, new_vals], dim=0).float()
    assert torch.allclose(reconstructed, reference, rtol=0.1, atol=0.15)
