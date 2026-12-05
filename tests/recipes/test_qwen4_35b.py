# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Qwen4-35B-A3B checkpoint contracts, FP8_E4M3_GLOBAL PLE, and 3D BF16 MTP experts."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.components.weights import DirectWeightLoader
from hyperflare_recipes.recipes.qwen38.checkpoint_schema import (
    PLE_PREFIX,
    expected_tensors,
    ple_quant_mode,
)
from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY
from hyperflare_recipes.recipes.qwen38.ple import PLETable
from hyperflare_recipes.recipes.qwen38.recipe import QWEN4_35B_RECIPE

CUDA = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires explicit CUDA_VISIBLE_DEVICES and FLARE_RUN_CUDA_TESTS=1",
)


def _lil_qwen4_quantization() -> dict:
    return {
        **{
            f"model.language_model.layers.{layer}.mlp.experts": {
                "quant_algo": "NVFP4",
                "group_size": 16,
            }
            for layer in range(QWEN4_35B_GEOMETRY.num_hidden_layers)
        },
        f"{PLE_PREFIX}.ngram_embedding": {"quant_algo": "FP8"},
    }


def test_qwen4_35b_geometry_and_ple_sizes():
    g = QWEN4_35B_GEOMETRY
    assert g.ple_embedding_dtype is None
    # NVFP4: 64 payload bytes + 8 FP8 group-16 scale bytes = 72 bytes/row.
    assert g.ple_row_bytes_for("nvfp4_group16") == 72
    assert g.ple_row_bytes_for("fp8_e4m3_per_tensor") == 128
    assert g.ple_table_bytes_for("fp8_e4m3_per_tensor") == 128 * 1_250_028 * 128
    with pytest.raises(ValueError, match="unsupported PLE quant_mode"):
        g.ple_row_bytes_for("bf16")


def test_ple_quant_mode_detection():
    assert ple_quant_mode(None) == "nvfp4_group16"
    with pytest.raises(ValueError, match="missing required quantization entry"):
        ple_quant_mode({})
    assert ple_quant_mode({f"{PLE_PREFIX}.ngram_embedding": {"quant_algo": "FP8"}}) == "fp8_e4m3_per_tensor"
    assert (
        ple_quant_mode({f"{PLE_PREFIX}.ngram_embedding": {"quant_algo": "NVFP4", "group_size": 16}})
        == "nvfp4_group16"
    )
    with pytest.raises(ValueError, match="unsupported PLE quantization"):
        ple_quant_mode({f"{PLE_PREFIX}.ngram_embedding": {"quant_algo": "MXFP8", "group_size": 32}})


def test_expected_tensors_for_lil_qwen4_nvfp4_layout():
    quant = _lil_qwen4_quantization()
    tensors = {name: (dtype, shape) for name, dtype, shape in expected_tensors(quant, QWEN4_35B_GEOMETRY)}
    # PLE: 128 FP8 shards + BF16 weight_scale, no per-shard weight_scale / weight_scale_2.
    assert tensors[f"{PLE_PREFIX}.ngram_embedding.shard_0.weight"] == ("F8_E4M3", (1_250_028, 128))
    assert tensors[f"{PLE_PREFIX}.ngram_embedding.weight_scale"] == (("BF16", "F32"), (1,))
    assert f"{PLE_PREFIX}.ngram_embedding.shard_0.weight_scale" not in tensors
    assert f"{PLE_PREFIX}.ngram_embedding.weight_scale_2" not in tensors
    # Dense decoder projections stay BF16 when omitted from quantized_layers.
    assert tensors["model.language_model.layers.3.self_attn.q_proj.weight"] == ("BF16", (8192, 2048))
    assert tensors["model.language_model.layers.0.mlp.shared_expert.gate_proj.weight"] == ("BF16", (512, 2048))
    # Routed decoder experts are NVFP4.
    assert tensors["model.language_model.layers.0.mlp.experts.0.gate_proj.weight"] == ("U8", (512, 1024))
    # MTP experts omitted from quantized_layers use fused 3D BF16 gate_up_proj / down_proj.
    assert tensors["mtp.layers.0.mlp.experts.gate_up_proj"] == ("BF16", (256, 1024, 2048))
    assert tensors["mtp.layers.0.mlp.experts.down_proj"] == ("BF16", (256, 2048, 512))


def test_ple_export_metadata_fp8_global_encoding(tmp_path):
    from ignition.preparation.runtime_core import FileSource

    quant_mode = "fp8_e4m3_per_tensor"
    expected_encoding = "FP8_E4M3_GLOBAL"
    expected_global_scale = 0.005126953125
    scale_tensor = torch.tensor([expected_global_scale], dtype=torch.bfloat16)
    g = QWEN4_35B_GEOMETRY
    geometry = SimpleNamespace(
        multipliers=(13, 17, 19, 23),
        prime_sizes=(29, 31, 37, 41),
        table_offsets=(0, 29, 60, 97),
    )
    layout = SimpleNamespace(
        weight_shape=(g.ple_table_rows, g.ple_embedding_width),
        caps=SimpleNamespace(
            eos_token_id=248044,
            quant_mode=quant_mode,
            tp_size=1,
            embedding_dim=g.ple_embed_dim,
            head_count=16,
        ),
        geometry=geometry,
    )
    shard = tmp_path / "weights-0"
    shard.write_bytes(bytes(128))
    sources = ((FileSource(shard, 16, 64),),)
    table = PLETable(
        dict(vocab_size=248320, ngram_size=3, heads_per_ngram=2),
        layout,
        None,
        scale_tensor,
        None,
        None,
        None,
        None,
        None,
        sources,
        expected_global_scale,
    )
    metadata = table.export_metadata()
    stored = metadata["tables"][0]
    assert stored["encoding"] == expected_encoding
    assert stored["rows"] == g.ple_table_rows
    assert stored["embedding_width"] == g.ple_embedding_width
    assert stored["scale_block"] == 0
    assert stored["global_scale"] == pytest.approx(expected_global_scale)
    assert "scales" not in stored
    assert stored["weights"] == [dict(path=str(shard), offset=16, nbytes=64)]


def test_qwen4_35b_recipe_sampling_defaults_and_ranges():
    defaults = QWEN4_35B_RECIPE.sampling_defaults
    assert defaults.temperature == 1.0
    assert defaults.top_p == 0.95
    assert defaults.top_k == 20
    assert defaults.presence_penalty == 0.0
    pp_range = defaults.ranges["presence_penalty"]
    assert (pp_range.min, pp_range.max) == (0.0, 1.5)
    by_alias = {ckpt.alias: ckpt for ckpt in QWEN4_35B_RECIPE.checkpoints}
    assert set(by_alias) == {"qwen4-35b-a3b", "qwen4-35b-a3b-mxfp8", "qwen4-35b-a3b-hybrid"}
    assert by_alias["qwen4-35b-a3b"].repository == "local-inference-lab/Qwen4-35B-A3B-NVFP4"
    assert by_alias["qwen4-35b-a3b"].revision == "42496ec4a707b56858943534cf3cd5b5aab93f15"
    assert by_alias["qwen4-35b-a3b-mxfp8"].repository == "eidonix/Qwen4-35B-A3B-MXFP8"
    assert by_alias["qwen4-35b-a3b-mxfp8"].revision == "f1feaf4809b74ff9cb0e1db87f6946a115f4b3d5"
    assert by_alias["qwen4-35b-a3b-hybrid"].repository == "eidonix/Qwen4-35B-A3B-NVFP4-MXFP8-Hybrid"
    assert by_alias["qwen4-35b-a3b-hybrid"].revision == "4590c68c1b492faeb5385458e517aa9746225192"


def test_expected_tensors_for_mixed_mxfp8_nvfp4_qwen4_layout():
    quant = _lil_qwen4_quantization()
    quant["model.language_model.layers.1.mlp.experts"] = {"quant_algo": "MXFP8", "group_size": 32}
    quant["model.language_model.layers.7.self_attn.q_proj"] = {"quant_algo": "MXFP8", "group_size": 32}
    quant[f"{PLE_PREFIX}.ngram_embedding"] = {"quant_algo": "NVFP4", "group_size": 16}
    tensors = {name: (dtype, shape) for name, dtype, shape in expected_tensors(quant, QWEN4_35B_GEOMETRY)}
    assert tensors["model.language_model.layers.1.mlp.experts.0.gate_proj.weight"] == ("F8_E4M3", (512, 2048))
    assert tensors["model.language_model.layers.1.mlp.experts.0.gate_proj.weight_scale"] == ("U8", (512, 64))
    assert tensors["model.language_model.layers.0.mlp.experts.0.gate_proj.weight"] == ("U8", (512, 1024))
    assert tensors["model.language_model.layers.7.self_attn.q_proj.weight"] == ("F8_E4M3", (8192, 2048))
    assert tensors["model.language_model.layers.7.self_attn.q_proj.weight_scale"] == ("U8", (8192, 64))
    assert tensors["model.language_model.layers.3.self_attn.q_proj.weight"] == ("BF16", (8192, 2048))
    assert tensors[f"{PLE_PREFIX}.ngram_embedding.shard_0.weight"] == ("U8", (1_250_028, 64))
    assert tensors[f"{PLE_PREFIX}.ngram_embedding.shard_0.weight_scale"] == ("F8_E4M3", (1_250_028, 8))
    assert tensors[f"{PLE_PREFIX}.ngram_embedding.weight_scale_2"] == ("F32", (1,))


def test_linear_format_allows_calibrated_kv_scales_on_bf16_projections():
    loader = DirectWeightLoader.__new__(DirectWeightLoader)
    loader.quantization = {}
    loader._sources = {
        "model.language_model.layers.3.self_attn.k_proj.weight": SimpleNamespace(dtype=torch.bfloat16, ndim=2),
        "model.language_model.layers.3.self_attn.k_proj.k_scale": SimpleNamespace(dtype=torch.float32, ndim=0),
        "model.language_model.layers.3.self_attn.v_proj.weight": SimpleNamespace(dtype=torch.bfloat16, ndim=2),
        "model.language_model.layers.3.self_attn.v_proj.v_scale": SimpleNamespace(dtype=torch.float32, ndim=0),
    }
    assert loader.linear_format("model.language_model.layers.3.self_attn.k_proj") == "bfloat16"
    assert loader.linear_format("model.language_model.layers.3.self_attn.v_proj") == "bfloat16"
    # Unrelated projections and mismatched scale suffixes must still be rejected.
    loader._sources["model.language_model.layers.3.self_attn.o_proj.weight"] = SimpleNamespace(dtype=torch.bfloat16, ndim=2)
    loader._sources["model.language_model.layers.3.self_attn.o_proj.k_scale"] = SimpleNamespace(dtype=torch.float32, ndim=0)
    with pytest.raises(ValueError, match="missing quantized_layers declaration"):
        loader.linear_format("model.language_model.layers.3.self_attn.o_proj")
    loader._sources["model.language_model.layers.3.self_attn.k_proj.v_scale"] = SimpleNamespace(dtype=torch.float32, ndim=0)
    with pytest.raises(ValueError, match="missing quantized_layers declaration"):
        loader.linear_format("model.language_model.layers.3.self_attn.k_proj")


@CUDA
def test_load_bf16_experts_as_nvfp4_fused_3d_gate_up_parity(tmp_path):
    from b12x.moe import fused_moe as moe
    from safetensors.torch import save_file

    device = torch.device("cuda:0")
    torch.manual_seed(0)
    num_experts, intermediate, hidden = 4, 256, 256
    gate = torch.randn((num_experts, intermediate, hidden), dtype=torch.bfloat16) * 0.25
    up = torch.randn((num_experts, intermediate, hidden), dtype=torch.bfloat16) * 0.25
    down = torch.randn((num_experts, hidden, intermediate), dtype=torch.bfloat16) * 0.25
    # Transformers Qwen4ExpTextExperts packs gate in [:I] and up in [I:].
    gate_up = torch.cat((gate, up), dim=1).contiguous()

    shard_name = "mtp.safetensors"
    shard_path = tmp_path / shard_name
    save_file(
        {
            "mtp.layers.0.mlp.experts.gate_up_proj": gate_up,
            "mtp.layers.0.mlp.experts.down_proj": down,
        },
        str(shard_path),
    )
    import json
    import struct

    raw = shard_path.read_bytes()
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + header_len])
    data_start = 8 + header_len
    records = {
        name: SimpleNamespace(
            shard=shard_name,
            dtype=meta["dtype"],
            shape=tuple(meta["shape"]),
            offset=data_start + meta["data_offsets"][0],
            nbytes=meta["data_offsets"][1] - meta["data_offsets"][0],
        )
        for name, meta in header.items()
        if name != "__metadata__"
    }
    manifest = SimpleNamespace(snapshot=tmp_path, tensors=records, shards=(shard_name,), index_path=None)

    with DirectWeightLoader(manifest, device) as loader:
        packed = loader.load_bf16_experts_as_nvfp4(
            "mtp.layers.0.mlp.experts",
            num_experts=num_experts,
            hidden_size=hidden,
            intermediate_size=intermediate,
        )
    assert packed.num_experts == num_experts
    assert packed.hidden_size == hidden
    assert packed.intermediate_size == intermediate
    assert packed.w1_fp4.nbytes == num_experts * 2 * intermediate * (hidden // 2)
    assert packed.w2_fp4.nbytes == num_experts * hidden * (intermediate // 2)

    from hyperflare_recipes.components.moe import PreparedRoutedExperts
    from hyperflare_recipes.recipes.qwen38.tuning import preparation_session

    x = torch.randn((4, hidden), dtype=torch.bfloat16, device=device)
    topk_ids = torch.tensor([[0], [1], [2], [3]], dtype=torch.int32, device=device)
    topk_weights = torch.ones((4, 1), dtype=torch.float32, device=device)
    out = torch.empty_like(x)
    with preparation_session(device=device, checkpoint="test-qwen4-35b-mtp") as session:
        routed = PreparedRoutedExperts(
            x, packed, topk_ids, topk_weights, out, session=session, name="test.mtp_experts"
        )
        session.tune()
    routed()
    torch.cuda.synchronize(device)

    # Compare each token's output against canonical BF16 F.silu(gate(x)) * up(x) @ down.T.
    for e in range(num_experts):
        xe = x[e : e + 1]
        ref = F.linear(F.silu(F.linear(xe, gate[e].to(device))) * F.linear(xe, up[e].to(device)), down[e].to(device))
        swapped = F.linear(F.silu(F.linear(xe, up[e].to(device))) * F.linear(xe, gate[e].to(device)), down[e].to(device))
        cos = F.cosine_similarity(out[e : e + 1].float().flatten(), ref.float().flatten(), dim=0).item()
        cos_swapped = F.cosine_similarity(out[e : e + 1].float().flatten(), swapped.float().flatten(), dim=0).item()
        assert cos > 0.97, f"expert {e} cosine {cos:.4f} too low (gate/up swap or scale error)"
        assert cos > cos_swapped + 0.15, f"expert {e} cosine {cos:.4f} not clearly above swapped {cos_swapped:.4f}"


def test_mtp_weight_loader_loads_and_validates_kv_scales() -> None:
    """MTPWeightLoader shares validated k_scale/v_scale loading with QwenWeightLoader."""
    from hyperflare_recipes.recipes.qwen38.mtp_weights import MTPWeightLoader

    k_path = "mtp.layers.0.self_attn.k_proj.k_scale"
    v_path = "mtp.layers.0.self_attn.v_proj.v_scale"
    tensors = {
        k_path: torch.tensor([0.25], dtype=torch.float32),
        v_path: torch.tensor([0.5], dtype=torch.float32),
    }
    loader = object.__new__(MTPWeightLoader)
    loader.manifest = SimpleNamespace(tensors=dict.fromkeys(tensors))
    loader.load_tensor = lambda path: tensors[path]

    scales = loader.load_qsa_kv_scales("mtp.layers.0.self_attn")
    assert set(scales) == {"k_scale", "v_scale"}
    assert scales["k_scale"].shape == (1,) and float(scales["k_scale"].item()) == 0.25
    assert scales["v_scale"].shape == (1,) and float(scales["v_scale"].item()) == 0.5

    # Absent scales return an empty dict.
    loader.manifest = SimpleNamespace(tensors={})
    assert loader.load_qsa_kv_scales("mtp.layers.0.self_attn") == {}

    # Non-positive or non-FP32 scales are rejected.
    loader.manifest = SimpleNamespace(tensors={k_path: object()})
    loader.load_tensor = lambda _: torch.tensor([0.0], dtype=torch.float32)
    with pytest.raises(ValueError, match="finite positive FP32"):
        loader.load_qsa_kv_scales("mtp.layers.0.self_attn")


def test_hybrid_mxfp8_nvfp4_load_experts_with_force_moe_decode_a16() -> None:
    """Hybrid checkpoints route MXFP8 layers to MXFP8 A8 even under force_moe_decode_a16."""
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY
    from hyperflare_recipes.recipes.qwen38.weights import QwenWeightLoader

    calls = []
    loader = object.__new__(QwenWeightLoader)
    loader.geometry = QWEN4_35B_GEOMETRY
    loader.shard = TensorParallelShard(0, 1)
    loader.force_moe_decode_a16 = True
    loader._require_open = lambda: None
    loader._sources = {
        f"model.language_model.layers.16.mlp.experts.{e}.{proj}.{suffix}": torch.tensor(1.0, dtype=torch.float32)
        for e in (0, 1)
        for proj in ("gate_proj", "up_proj", "down_proj")
        for suffix in ("weight_scale_2", "input_scale")
    }
    loader.quantization = {
        "model.language_model.layers.0.mlp.experts": {
            "quant_algo": "MXFP8",
            "group_size": 32,
        },
        "model.language_model.layers.16.mlp.experts": {
            "quant_algo": "NVFP4",
            "group_size": 16,
        },
    }
    loader.load_mxfp8_experts = lambda prefixes, **kw: calls.append(("mxfp8", len(prefixes), kw)) or "mxfp8_res"
    loader.load_fp4_experts = lambda prefixes, **kw: calls.append(("fp4", len(prefixes), kw)) or "fp4_res"

    assert loader.load_experts(0, expert_ids=(0, 1)) == "mxfp8_res"
    assert loader.load_experts(16, expert_ids=(0, 1)) == "fp4_res"
    assert calls[0][0] == "mxfp8" and calls[0][1] == 2 and calls[0][2]["intermediate_range"] == (0, 512)
    assert calls[1][0] == "fp4" and calls[1][2]["format"] == "nvfp4" and calls[1][2]["activation_mode"] == "a16"


def test_qwen_moe_weights_load_gates_experts_a4_prefill_by_layer_format() -> None:
    """QwenMoeWeights.load sets experts_a4_prefill only on NVFP4 routed layers, not MXFP8."""
    from hyperflare_recipes.recipes.qwen38 import moe as qwen_moe

    loader = SimpleNamespace(
        force_moe_decode_a16=True,
        device=torch.device("cpu"),
        quantization={
            "model.language_model.layers.0.mlp.experts": {"quant_algo": "MXFP8", "group_size": 32},
            "model.language_model.layers.16.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16},
        },
        load_tensor=lambda _name: torch.zeros(1),
        load_experts=lambda _layer, scale_scratch=None: "prepared_experts",
    )
    orig_shared = qwen_moe.SharedExpertWeights.load
    qwen_moe.SharedExpertWeights.load = classmethod(lambda cls, _l, _layer: "shared")
    try:
        mxfp8_w = qwen_moe.QwenMoeWeights.load(loader, 0)
        nvfp4_w = qwen_moe.QwenMoeWeights.load(loader, 16)
    finally:
        qwen_moe.SharedExpertWeights.load = orig_shared

    assert mxfp8_w.experts_a4_prefill is False
    assert nvfp4_w.experts_a4_prefill is True


def test_qwen4_validate_config_requires_decoder_experts_and_ple() -> None:
    """Relaxed Qwen4 validation still requires decoder routed experts and PLE quantization."""
    from hyperflare_recipes.recipes.qwen38.checkpoint import CheckpointError, _validate_config
    from hyperflare_recipes.recipes.qwen38.checkpoint_schema import ROPE_GEOMETRY

    g = QWEN4_35B_GEOMETRY
    base_cfg = {
        "model_type": g.model_type,
        "architectures": [g.architecture],
        "text_config": {
            **g.text_geometry,
            "max_position_embeddings": g.max_position_embeddings,
            "rope_parameters": {**ROPE_GEOMETRY, "rope_type": "default"},
            "layer_types": [
                "full_attention" if i % 4 == 3 else "linear_attention" for i in range(g.num_hidden_layers)
            ],
        },
        "vision_config": dict(g.vision_geometry),
        "quantization_config": {
            "quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
            "quantized_layers": _lil_qwen4_quantization(),
        },
    }
    # Valid relaxed Qwen4 config passes (dense L0-L3 and MTP experts omitted).
    assert _validate_config(base_cfg) is g

    # Missing decoder routed expert layer must fail both config and schema validation.
    no_exp_q = dict(_lil_qwen4_quantization())
    del no_exp_q["model.language_model.layers.5.mlp.experts"]
    no_exp = {**base_cfg, "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers": no_exp_q}}
    with pytest.raises(CheckpointError, match=r"missing required quantization entry.*layers\.5\.mlp\.experts"):
        _validate_config(no_exp)
    with pytest.raises(ValueError, match="missing expert quantization declaration"):
        list(expected_tensors(no_exp_q, g))

    # Missing PLE quantization entry must fail.
    no_ple_q = dict(_lil_qwen4_quantization())
    del no_ple_q[f"{PLE_PREFIX}.ngram_embedding"]
    no_ple = {**base_cfg, "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers": no_ple_q}}
    with pytest.raises(CheckpointError, match="missing required quantization entry.*ngram_embedding"):
        _validate_config(no_ple)
