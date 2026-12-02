# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for Amazon-FMR/Ergo configuration, frontend contract, and canonical reference."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.ergo.config import AttentionGeometry, ModelConfig
from hyperflare_recipes.recipes.ergo.frontend import (
    CONTROL_TOKEN_IDS,
    EOS_TOKEN_IDS,
    FRONTEND,
    SAMPLING_DEFAULTS,
    prepare_frontend,
    runtime_assets,
)
from hyperflare_recipes.reference.ergo import (
    create_synthetic_checkpoint,
    dequantize_mxfp4,
    dequantize_mxfp8,
    quantize_mxfp4,
    quantize_mxfp8,
    reference_forward,
)
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.core_proto import serving


ROOT = Path(__file__).resolve().parents[3]
TEMPLATE_PATH = ROOT / "hyperflare_recipes/recipes/ergo/assets/chat_template.jinja"


def _released_config(quantization: str) -> dict:
    base = {
        "architectures": ["ErgoForCausalLM"],
        "bos_token_id": 2,
        "eos_token_id": 1,
        "first_dense_intermediate_size": 32768,
        "global_attention_every_n_layers": 4,
        "global_attention_scale": None,
        "head_dim": 128,
        "hidden_size": 8192,
        "intermediate_size": 4096,
        "local_attention_window": 512,
        "max_position_embeddings": 1048576,
        "model_flavor": "55b",
        "model_type": "ergo",
        "moe_expert_output_rms_norm": True,
        "moe_intermediate_size": 4096,
        "moe_latent_size": 0,
        "moe_load_balance_strategy": "deepseek",
        "moe_routed_scaling_factor": 2.8284271247461903,
        "moe_routing_method": "sigmoid_topk",
        "num_attention_heads": 64,
        "num_dense_blocks": 1,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "num_hidden_layers": 64,
        "num_key_value_heads": 8,
        "pad_token_id": 0,
        "rms_norm_eps": 1e-12,
        "rope_theta": 1000000.0,
        "shared_intermediate_size": 8192,
        "source_tp_size": 1,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "vocab_size": 262144,
    }
    if quantization == "mxfp4":
        base["quantization_config"] = {"quant_method": "mxfp4"}
    elif quantization == "mxfp8":
        base["quantization_config"] = {
            "quant_method": "mxfp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [1, 32],
        }
    return base


@pytest.mark.parametrize("quantization", ["mxfp4", "mxfp8", "bf16"])
def test_model_config_parses_released_checkpoints_and_shards(quantization):
    config = ModelConfig.from_dict(_released_config(quantization))
    assert config.expert_quantization == quantization
    assert config.layers == 64
    assert config.hidden == 8192
    assert config.vocabulary == 262144
    assert config.head_dim == 128
    assert config.eps == 1e-12
    assert config.rope_theta == 1_000_000.0
    assert config.num_dense_blocks == 1
    assert config.first_dense_intermediate_size == 32768
    assert config.moe_intermediate_size == 4096
    assert config.shared_intermediate_size == 8192
    assert config.num_experts == 256
    assert config.top_k == 8
    assert config.routed_scaling_factor == pytest.approx(8**0.5)
    assert config.sliding_window == 512
    assert config.global_attention_every_n_layers == 4
    assert config.global_attention_scale is None
    assert config.draft is None

    for layer in range(config.layers):
        expected_local = (layer + 1) % 4 != 0
        assert config.is_local_layer(layer) is expected_local
        assert config.is_moe_layer(layer) is (layer >= 1)
        geom = config.attention(layer)
        assert geom == AttentionGeometry(
            heads=64,
            kv_heads=8,
            key_dim=128,
            value_dim=128,
            rotary_dim=128 if expected_local else 0,
            theta=1_000_000.0 if expected_local else 0.0,
            window=512 if expected_local else -1,
            global_attention_scale=None,
        )

    for world_size in (1, 2, 4, 8):
        covered = []
        for rank in range(world_size):
            shard = TensorParallelShard(rank=rank, world_size=world_size)
            config.validate_shard(shard)
            v0, v1, width = config.vocabulary_partition(shard)
            assert width % 64 == 0
            assert v0 == rank * width
            assert v1 == min((rank + 1) * width, config.vocabulary)
            covered.append((v0, v1))
        assert covered[0][0] == 0
        assert covered[-1][1] == config.vocabulary


def test_model_config_global_attention_scale_applies_only_to_global_layers():
    raw = _released_config("mxfp4")
    raw["global_attention_scale"] = 1.25
    config = ModelConfig.from_dict(raw)
    assert config.global_attention_scale == 1.25
    assert config.attention(0).global_attention_scale is None
    assert config.attention(3).global_attention_scale == 1.25


@pytest.mark.parametrize(
    "mutation,match",
    [
        ({"model_type": "qwen3"}, "model_type"),
        ({"architectures": ["LlamaForCausalLM"]}, "architectures"),
        ({"quantization_config": {"quant_method": "nvfp4"}}, "quant_method"),
        ({"quantization_config": {"quant_method": "mxfp8", "activation_scheme": "static", "weight_block_size": [1, 32]}}, "MXFP8"),
        ({"quantization_config": {"quant_method": "mxfp8", "activation_scheme": "dynamic", "weight_block_size": [1, 16]}}, "MXFP8"),
        ({"local_attention_window": 500}, "multiple of 128"),
        ({"local_attention_window": 0}, "multiple of 128"),
        ({"tie_word_embeddings": True}, "tie_word_embeddings"),
        ({"moe_routing_method": "softmax_topk"}, "moe_routing_method"),
        ({"moe_expert_output_rms_norm": False}, "moe_expert_output_rms_norm"),
        ({"moe_routed_scaling_factor": 0.0}, "moe_routed_scaling_factor"),
        ({"global_attention_scale": -1.0}, "global_attention_scale"),
        ({"num_key_value_heads": 6}, "divisible"),
        ({"num_experts_per_tok": 257}, "num_experts_per_tok"),
    ],
)
def test_model_config_rejects_invalid_configurations(mutation, match):
    raw = copy.deepcopy(_released_config("mxfp4"))
    raw.update(mutation)
    with pytest.raises(ValueError, match=match):
        ModelConfig.from_dict(raw)


def test_model_config_rejects_invalid_layer_and_shard():
    config = ModelConfig.from_dict(_released_config("mxfp4"))
    with pytest.raises(ValueError, match="layer index"):
        config.is_local_layer(64)
    with pytest.raises(ValueError, match="layer index"):
        config.is_moe_layer(-1)
    with pytest.raises(ValueError):
        config.validate_shard(TensorParallelShard(rank=0, world_size=3))


def test_bundled_chat_template_and_frontend_contract():
    template_text = TEMPLATE_PATH.read_text()
    assert template_text.count("{%- mark -%}") == 4
    assert "**{" not in template_text
    assert "selectattr" not in template_text

    assert SAMPLING_DEFAULTS.as_dict() == {
        "temperature": 1.0,
        "top_p": 0.99,
        "top_k": -1,
        "seed": 0,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
    }

    model_contract = c.model_contract(
        vocabulary=262144,
        page_tokens=128,
        page_tables=[],
        graphs=[],
        frontend=FRONTEND,
        regions=[],
    )
    server = {
        "model_id": "ergo",
        "served_names": ["Amazon-Ergo"],
        "reserve_bytes": 1 << 20,
        "queue_capacity": 16,
        "frontend_workers": 1,
        "max_body_bytes": 1 << 20,
        "context_hint": "1M",
        "capacity_hint": "8",
        "sampling_defaults": SAMPLING_DEFAULTS.as_dict(),
        "frontend": {"tokenizer": {"eos_token": "<ctrl100>"}, "eos_token_ids": list(EOS_TOKEN_IDS)},
        "assets": {"tokenizer": {}, "chat_template": {}},
        "model_contract": model_contract,
    }
    index = p.ModelIndex(version=4, ranks=[p.BundleIndex()])
    serving(index, server)
    exported = index.contract.model_contract.frontend
    assert exported.tools.kind == p.TAGGED_JSON
    assert exported.tools.open == "<ctrl3>"
    assert exported.tools.close == "<ctrl4>"
    assert exported.tools.wrapping_newlines == 0
    assert exported.reasoning.kind == p.THINK_TAGS
    assert exported.reasoning.open == "<ctrl1>"
    assert exported.reasoning.close == "<ctrl2>"
    assert exported.reasoning.wrapping_newlines == 0
    assert list(exported.reasoning.terminal_markers) == ["<ctrl3>"]
    assert exported.assistant_marker == "Assistant<ctrl0>"
    assert list(exported.message_end_markers) == ["<ctrl100>", "<eos>"]


def _write_minimal_tokenizer(snapshot: Path, token_ids: dict[str, int]) -> None:
    by_id = {i: f"tok_{i}" for i in range(max(token_ids.values()) + 1)}
    for token, idx in token_ids.items():
        by_id[idx] = token
    vocab = {token: idx for idx, token in by_id.items()}
    tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tokenizer.save(str(snapshot / "tokenizer.json"))
    (snapshot / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "bos_token": "<bos>",
                "eos_token": "<ctrl100>",
                "unk_token": "<unk>",
                "pad_token": "<pad>",
                "clean_up_tokenization_spaces": False,
            }
        )
    )


def test_prepare_frontend_validates_control_tokens_and_deduplicates_eos(tmp_path):
    _write_minimal_tokenizer(tmp_path, CONTROL_TOKEN_IDS)
    prepared = prepare_frontend(tmp_path, eos_token_ids=1)
    assert prepared["eos_token_ids"] == [1, 248]
    assert prepared["tokenizer"]["eos_token"] == "<ctrl100>"

    prepared_list = prepare_frontend(tmp_path, eos_token_ids=[248, 1])
    assert prepared_list["eos_token_ids"] == [248, 1]

    broken = dict(CONTROL_TOKEN_IDS)
    broken["<ctrl100>"] = 249
    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    _write_minimal_tokenizer(bad_dir, broken)
    with pytest.raises(ValueError, match="<ctrl100>"):
        prepare_frontend(bad_dir, eos_token_ids=1)

    (tmp_path / "chat_template.jinja").write_text("{{ messages }}")
    with pytest.raises(ValueError, match="checkpoint chat template does not match"):
        runtime_assets(tmp_path)


def test_mxfp4_and_mxfp8_quantization_dequantization_roundtrip():
    # Verify exact E2M1 low-nibble-first ordering and UE8M0 exponent scaling.
    # Nibbles [0b0010 (+1.0), 0b1100 (-2.0)] packed in one byte -> 0xC2.
    packed = torch.full((1, 16), 0xC2, dtype=torch.uint8)
    scales = torch.tensor([[128]], dtype=torch.uint8)  # 2^(128-127) = 2.0
    decoded = dequantize_mxfp4(packed, scales)
    expected = torch.tensor([[2.0, -4.0] * 16], dtype=torch.float32)
    assert torch.equal(decoded, expected)

    # Verify UE8M0 special values: 0 -> 2^-127, 255 -> NaN.
    codes = torch.ones((2, 32), dtype=torch.float8_e4m3fn)
    special_scales = torch.tensor([[0], [255]], dtype=torch.uint8)
    decoded_fp8 = dequantize_mxfp8(codes, special_scales)
    assert torch.equal(decoded_fp8[0], torch.full((32,), 2.0**-127, dtype=torch.float32))
    assert bool(torch.isnan(decoded_fp8[1]).all())

    gen = torch.Generator(device="cpu").manual_seed(7)
    x = torch.randn((4, 64), generator=gen, dtype=torch.float32) * 0.1
    p4, s4 = quantize_mxfp4(x)
    r4 = dequantize_mxfp4(p4, s4)
    assert r4.shape == x.shape and bool(torch.isfinite(r4).all())
    assert float((r4 - x).abs().max()) < 0.1

    c8, s8 = quantize_mxfp8(x)
    r8 = dequantize_mxfp8(c8, s8)
    assert r8.shape == x.shape and bool(torch.isfinite(r8).all())
    assert float((r8 - x).abs().max()) < 0.02


@pytest.mark.parametrize("quantization", ["mxfp4", "mxfp8", "bf16"])
def test_reference_forward_and_synthetic_checkpoints(tmp_path, quantization):
    snap = create_synthetic_checkpoint(
        tmp_path / quantization,
        quantization=quantization,
        layers=4,
        hidden=256,
        heads=8,
        kv_heads=2,
        head_dim=128,
        dense_intermediate=512,
        moe_intermediate=256,
        shared_intermediate=256,
        num_experts=16,
        top_k=8,
        vocab_size=512,
        sliding_window=128,
        seed=42,
    )
    config = ModelConfig.load(snap)
    assert config.expert_quantization == quantization
    config.validate_shard(TensorParallelShard(rank=0, world_size=1))
    config.validate_shard(TensorParallelShard(rank=1, world_size=2))

    tokens = [5, 17, 42, 99, 123, 250]
    logits, layer_outputs = reference_forward(snap, tokens, return_layer_outputs=True)
    assert logits.dtype == torch.float32
    assert logits.shape == (len(tokens), 512)
    assert bool(torch.isfinite(logits).all())
    assert len(layer_outputs) == 4
    assert all(out.dtype == torch.float32 and out.shape == (len(tokens), 256) for out in layer_outputs)

    # 2D batch input produces identical logits to 1D input.
    logits_2d = reference_forward(snap, [tokens])
    assert logits_2d.shape == (1, len(tokens), 512)
    assert torch.equal(logits_2d[0], logits)

    # Causal invariance: modifying a future token must not affect earlier positions.
    perturbed = list(tokens)
    perturbed[-1] = 301
    logits_p, layers_p = reference_forward(snap, perturbed, return_layer_outputs=True)
    assert torch.equal(logits[:-1], logits_p[:-1])
    for a, b in zip(layer_outputs, layers_p, strict=True):
        assert torch.equal(a[:-1], b[:-1])
    assert not torch.equal(logits[-1], logits_p[-1])


def test_reference_sliding_window_and_global_attention_receptive_fields(tmp_path):
    # Four layers with global_attention_every_n_layers=4: layers 0, 1, 2 use local
    # sliding-window attention (window=128), and layer 3 uses full global attention.
    # Across 3 local layers, maximum backward reach from token 0 is 3 * (128 - 1) = 381.
    # Therefore at position 385, changing token 0 leaves layers 0, 1, and 2 bit-identical
    # while layer 3 (global attention) observes token 0 directly.
    snap = create_synthetic_checkpoint(
        tmp_path / "window",
        quantization="mxfp4",
        layers=4,
        hidden=64,
        heads=2,
        kv_heads=1,
        head_dim=32,
        dense_intermediate=128,
        moe_intermediate=64,
        shared_intermediate=64,
        num_experts=8,
        top_k=4,
        vocab_size=128,
        sliding_window=128,
        global_attention_every_n_layers=4,
        global_attention_scale=1.1,
        seed=11,
    )
    seq_len = 386
    base_tokens = [(i * 7 + 3) % 128 for i in range(seq_len)]
    alt_tokens = list(base_tokens)
    alt_tokens[0] = (alt_tokens[0] + 1) % 128

    logits_a, layers_a = reference_forward(snap, base_tokens, return_layer_outputs=True)
    logits_b, layers_b = reference_forward(snap, alt_tokens, return_layer_outputs=True)

    # Layer 0 exact window boundary: position 127 sees token 0; position 128 does not.
    assert not torch.equal(layers_a[0][127], layers_b[0][127])
    assert torch.equal(layers_a[0][128], layers_b[0][128])

    # Beyond 3 local-layer hops (position 385 > 3 * 127), all three local layers are unaffected,
    # while the 4th (global) layer and final logits change.
    for local_layer in (0, 1, 2):
        assert torch.equal(layers_a[local_layer][385], layers_b[local_layer][385])
    assert not torch.equal(layers_a[3][385], layers_b[3][385])
    assert not torch.equal(logits_a[385], logits_b[385])
