# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stored tensor contract for the pinned Qwen3.8 Flash Next checkpoint."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.metadata

MODEL_ID = "nvidia/Qwen3.8-Flash-Next-FP4-Local"
REVISION = "b9ce18a6887e18c089fdea8509a33e63429a3300"
ARCHITECTURE = "Qwen4ExpForConditionalGeneration"
TRANSFORMERS_VERSION = "5.23.0"
CONFIG_SHA256 = "b50dbc52a0c83b0cd2a44a372c1fb6b5e0e6827d22f2611c97d4d030f92f6b28"
INDEX_SHA256 = "5fa166bbb1cf25adda455117563efa72a2072272001f459eedece131ffc913e1"
HEADERS_SHA256 = "b4884a790482d83fc86cf97eb01054780817d39e866c29013ca63cae881441aa"
GENERATION_SHA256 = "e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e"
FRONTEND_SHA256 = {
    "tokenizer.json": "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
    "tokenizer_config.json": "b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27",
    "chat_template.jinja": "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041",
    "preprocessor_config.json": "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516",
}
TEXT_PREFIX = "model.language_model"
PLE_PREFIX = f"{TEXT_PREFIX}.layers.1.ple.ple_embedding"
EXCLUDED_QUANTIZATION_ALIAS = "mtp.layers.48.mlp.experts"

TEXT_GEOMETRY = {
    "hidden_size": 2560,
    "vocab_size": 248320,
    "num_hidden_layers": 48,
    "num_attention_heads": 24,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "hc_count": 4,
    "hc_lowrank": 320,
    "num_experts": 512,
    "num_experts_per_tok": 10,
    "moe_intermediate_size": 640,
    "shared_expert_intermediate_size": 640,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 48,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "indexer_n_heads": 4,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 128,
    "indexer_compress_ratio": 4,
    "indexer_budget": 2048,
    "max_position_embeddings": 262144,
    "ngram_size": 3,
    "heads_per_ngram": 8,
    "split_ngram_parts": 128,
    "ple_embed_dim": 2560,
    "ple_conv_kernel_size": 4,
    "ple_layer_ids": [2],
    "ple_embedding_dtype": "nvfp4",
    "mtp_num_hidden_layers": 1,
}
# Rotary geometry every configuration shares, and the keys a YaRN configuration adds to it.
ROPE_GEOMETRY = {
    "mrope_interleaved": True,
    "mrope_section": [11, 11, 10],
    "partial_rotary_factor": 0.25,
    "rope_theta": 10000000,
}
YARN_KEYS = frozenset({"factor", "original_max_position_embeddings", "beta_fast", "beta_slow",
                       "attention_factor", "mscale", "mscale_all_dim", "truncate"})
# The longest YaRN-scaled context measured for this checkpoint.
MAX_SCALED_CONTEXT = 1048576
VISION_GEOMETRY = {
    "depth": 27,
    "hidden_size": 1152,
    "intermediate_size": 4304,
    "num_heads": 16,
    "out_hidden_size": 2560,
    "in_channels": 3,
    "patch_size": 16,
    "temporal_patch_size": 2,
    "spatial_merge_size": 2,
    "num_position_embeddings": 2304,
}


from .geometry import QWEN38_GEOMETRY, QwenGeometry


def require_transformers_version(purpose):
    """Reject an installed Transformers release other than the one that defines the Qwen3.8 module tree."""
    installed = importlib.metadata.version("transformers")
    if installed != TRANSFORMERS_VERSION:
        raise RuntimeError(f"{purpose} requires Transformers {TRANSFORMERS_VERSION}, found {installed}")


def expected_quantization(geometry: QwenGeometry = QWEN38_GEOMETRY):
    entries = {}
    for i in range(geometry.num_hidden_layers):
        prefix = f"{TEXT_PREFIX}.layers.{i}"
        entries[f"{prefix}.mlp.experts"] = {
            "quant_algo": "NVFP4", "group_size": 16, "weight_scale_encoding": "csf_32x2_v1"
        }
        for proj in ("gate_proj", "up_proj", "down_proj"):
            entries[f"{prefix}.mlp.shared_expert.{proj}"] = {"quant_algo": "MXFP8", "group_size": 32}
        attention = (
            ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj", "indexer.index_qk_proj"))
            if i % 4 == 3 else
            ("linear_attn", ("in_proj_a", "in_proj_b", "in_proj_qkv", "in_proj_z", "out_proj"))
        )
        for proj in attention[1]:
            entries[f"{prefix}.{attention[0]}.{proj}"] = {"quant_algo": "MXFP8", "group_size": 32}
    entries[f"{PLE_PREFIX}.ngram_embedding"] = {"quant_algo": "NVFP4", "group_size": 16}
    for prefix in ("mtp.layers.0.mlp.experts", geometry.excluded_quantization_alias):
        entries[prefix] = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
    for i in range(27):
        for proj in ("proj", "qkv"):
            entries[f"model.visual.blocks.{i}.attn.{proj}"] = {"quant_algo": "MXFP8", "group_size": 32}
        for proj in ("linear_fc1", "linear_fc2"):
            entries[f"model.visual.blocks.{i}.mlp.{proj}"] = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
    for proj in ("linear_fc1", "linear_fc2"):
        entries[f"model.visual.merger.{proj}"] = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
    return entries


@dataclass(frozen=True)
class PLEModeSpec:
    """Single-source storage and export descriptor for a supported PLE quantization mode."""

    quant_mode: str
    encoding: str
    scale_block: int
    weight_dtype: str
    scale_plane_dtype: str | None
    global_scale_tensor: str
    global_scale_dtypes: str | tuple[str, ...]
    plane_names: tuple[str, ...]

    def weight_width(self, geometry: Qwen38Geometry) -> int:
        return geometry.ple_packed_width if self.quant_mode == "nvfp4_group16" else geometry.ple_embedding_width

    def scale_plane_width(self, geometry: Qwen38Geometry) -> int | None:
        return geometry.ple_scale_width if self.scale_plane_dtype is not None else None

    def row_bytes(self, geometry: Qwen38Geometry) -> int:
        return self.weight_width(geometry) + (self.scale_plane_width(geometry) or 0)


PLE_MODE_SPECS: dict[str, PLEModeSpec] = {
    "nvfp4_group16": PLEModeSpec(
        quant_mode="nvfp4_group16",
        encoding="NVFP4_E4M3_GLOBAL",
        scale_block=16,
        weight_dtype="U8",
        scale_plane_dtype="F8_E4M3",
        global_scale_tensor="weight_scale_2",
        global_scale_dtypes="F32",
        plane_names=("weights", "scales"),
    ),
    "fp8_e4m3_per_tensor": PLEModeSpec(
        quant_mode="fp8_e4m3_per_tensor",
        encoding="FP8_E4M3_GLOBAL",
        scale_block=0,
        weight_dtype="F8_E4M3",
        scale_plane_dtype=None,
        global_scale_tensor="weight_scale",
        global_scale_dtypes=("BF16", "F32"),
        plane_names=("weights",),
    ),
}


def ple_mode_spec(quant_mode: str) -> PLEModeSpec:
    spec = PLE_MODE_SPECS.get(quant_mode)
    if spec is None:
        raise ValueError(f"unsupported PLE quant_mode {quant_mode!r}")
    return spec


def ple_quant_mode(quantization=None) -> str:
    """Resolve the b12x PLE storage mode from checkpoint quantization metadata."""
    if quantization is None:
        return "nvfp4_group16"
    entry = quantization.get(f"{PLE_PREFIX}.ngram_embedding")
    if entry is None:
        raise ValueError(f"missing required quantization entry: {PLE_PREFIX}.ngram_embedding")
    algo = entry.get("quant_algo")
    if algo == "NVFP4" and entry.get("group_size") == 16 and entry.get("weight_scale_encoding") is None:
        return "nvfp4_group16"
    if algo == "FP8" and entry.get("group_size") is None and entry.get("weight_scale_encoding") is None:
        return "fp8_e4m3_per_tensor"
    raise ValueError(f"quantized_layers.{PLE_PREFIX}.ngram_embedding: unsupported PLE quantization {entry!r}")


def _linear(prefix, rows, columns, quant=None, *, quantization=None):
    if quantization is not None:
        if prefix in quantization:
            from ignition.preparation.quantization import linear_format

            quant = {"mxfp8": "MXFP8", "mxfp4": "MXFP4", "nvfp4": quantization[prefix]["quant_algo"]}[linear_format(quantization, prefix)]
        else:
            quant = None
    if quant == "MXFP4":
        yield f"{prefix}.weight", "U8", (rows, columns // 2)
        yield f"{prefix}.weight_scale", "U8", (rows, columns // 32)
    elif quant == "MXFP8":
        yield f"{prefix}.weight", "F8_E4M3", (rows, columns)
        yield f"{prefix}.weight_scale", "U8", (rows, columns // 32)
    elif quant in ("CSF", "CSF_SLAB", "NVFP4", "W4A16_NVFP4"):
        yield f"{prefix}.weight", "U8", (rows, columns // 2)
        yield f"{prefix}.weight_scale_2", "F32", ()
        if quant == "CSF_SLAB":
            yield f"{prefix}.input_scale", "F32", ()
            yield f"{prefix}.weight_scale.nvfp4_csf_fixed", "U8", (rows // 16, 16 * (1 + columns // 32))
            yield f"{prefix}.weight_scale.nvfp4_csf_exceptions", "U32", (None,)
        elif quant == "CSF":
            yield f"{prefix}.input_scale", "F32", ()
            scale_columns = columns // 16
            groups = ((rows + 127) // 128) * ((scale_columns + 3) // 4)
            pages = (groups + 31) // 32
            blocks = (rows // 32) * ((scale_columns + 1) // 2)
            for field, dtype, size in (
                ("bases", "U8", rows), ("codes", "U8", rows * scale_columns // 2),
                ("page_bases", "U32", pages), ("offsets", "U16", blocks + pages),
                ("exceptions", "U16", None),
            ):
                yield f"{prefix}.weight_scale.csf32_{field}", dtype, (size,)
        else:
            yield f"{prefix}.weight_scale", "F8_E4M3", (rows, columns // 16)
            if quant == "NVFP4":
                yield f"{prefix}.input_scale", "F32", ()
    else:
        yield f"{prefix}.weight", "BF16", (rows, columns)


def _hyperconnection(prefix, geometry: QwenGeometry = QWEN38_GEOMETRY, *, block=True, norm_dtype=None):
    expected_norm = geometry.norm_weight_dtypes if norm_dtype is None else norm_dtype
    if isinstance(expected_norm, tuple) and len(expected_norm) == 1:
        expected_norm = expected_norm[0]
    residual = geometry.residual_width
    yield f"{prefix}.hc_norm.weight", expected_norm, (residual,)
    yield from _linear(f"{prefix}.input_mix_weight_down", geometry.hc_lowrank, residual)
    yield from _linear(f"{prefix}.input_mix_weight_up", residual, geometry.hc_lowrank)
    if block:
        yield from _linear(f"{prefix}.block_inject_weight", geometry.hc_count, residual)


def _sparse_attention(prefix, quant, geometry: QwenGeometry = QWEN38_GEOMETRY, *, quantization=None):
    hidden = geometry.hidden_size
    for proj, rows, cols in (
        ("q_proj", geometry.qsa_q_proj_width, hidden),
        ("k_proj", geometry.qsa_kv_proj_width, hidden),
        ("v_proj", geometry.qsa_kv_proj_width, hidden),
        ("o_proj", hidden, geometry.qsa_o_proj_width),
        ("indexer.index_qk_proj", 640, hidden),
    ):
        yield from _linear(f"{prefix}.{proj}", rows, cols, quant, quantization=quantization)
    for norm in ("q_norm", "k_norm"):
        yield f"{prefix}.{norm}.weight", "BF16", (geometry.head_dim,)
    for norm in ("q_layernorm", "k_layernorm"):
        yield f"{prefix}.indexer.{norm}.weight", "BF16", (128,)


def _mlp(prefix, geometry: QwenGeometry = QWEN38_GEOMETRY, *, mtp=False, quantization=None):
    hidden = geometry.hidden_size
    intermediate = geometry.moe_intermediate_size
    shared_intermediate = geometry.shared_expert_intermediate_size
    yield from _linear(f"{prefix}.gate", geometry.num_experts, hidden)
    yield from _linear(f"{prefix}.shared_expert_gate", 1, hidden)
    for proj, rows, columns in (
        ("gate_proj", shared_intermediate, hidden),
        ("up_proj", shared_intermediate, hidden),
        ("down_proj", hidden, shared_intermediate),
    ):
        yield from _linear(f"{prefix}.shared_expert.{proj}", rows, columns, None if mtp else "MXFP8",
                           quantization=quantization)
    if mtp and quantization is not None and f"{prefix}.experts" not in quantization:
        yield f"{prefix}.experts.gate_up_proj", "BF16", (geometry.num_experts, 2 * intermediate, hidden)
        yield f"{prefix}.experts.down_proj", "BF16", (geometry.num_experts, hidden, intermediate)
        return
    expert_quant = "W4A16_NVFP4" if mtp else "CSF"
    if quantization is not None:
        from ignition.preparation.quantization import expert_format

        fmt, mode = expert_format(quantization, f"{prefix}.experts")
        expert_quant = (
            ("CSF_SLAB" if quantization[f"{prefix}.experts"]["weight_scale_encoding"] == "csf" else "CSF")
            if fmt == "nvfp4_csf"
            else "MXFP8" if fmt == "mxfp8"
            else "MXFP4" if fmt == "mxfp4"
            else "W4A16_NVFP4" if mode == "a16"
            else "NVFP4"
        )
    for proj, rows, columns in (
        ("gate_proj", intermediate, hidden),
        ("up_proj", intermediate, hidden),
        ("down_proj", hidden, intermediate),
    ):
        for expert in range(geometry.num_experts):
            yield from _linear(f"{prefix}.experts.{expert}.{proj}", rows, columns, expert_quant)


def expected_tensors(quantization=None, geometry: QwenGeometry = QWEN38_GEOMETRY):
    """Yield every required stored tensor; None marks the CSF exception count."""
    hidden = geometry.hidden_size
    residual = geometry.residual_width
    yield from _linear("lm_head", geometry.vocab_size, hidden)
    yield from _linear(f"{TEXT_PREFIX}.embed_tokens", geometry.vocab_size, hidden)
    yield from _hyperconnection(f"{TEXT_PREFIX}.hyper_connection_mixer", geometry, block=False)
    for i in range(geometry.num_hidden_layers):
        prefix = f"{TEXT_PREFIX}.layers.{i}"
        for region in ("attn_hyper_connection", "mlp_hyper_connection"):
            yield from _hyperconnection(f"{prefix}.{region}", geometry)
        yield from _mlp(f"{prefix}.mlp", geometry, quantization=quantization)
        if i % 4 == 3:
            yield from _sparse_attention(f"{prefix}.self_attn", "MXFP8", geometry, quantization=quantization)
        else:
            prefix += ".linear_attn"
            for proj, rows, columns in (
                ("in_proj_a", geometry.linear_num_value_heads, hidden),
                ("in_proj_b", geometry.linear_num_value_heads, hidden),
                ("in_proj_qkv", geometry.gdn_conv_dim, hidden),
                ("in_proj_z", geometry.gdn_v_dim, hidden),
                ("out_proj", hidden, geometry.gdn_v_dim),
            ):
                yield from _linear(f"{prefix}.{proj}", rows, columns, "MXFP8", quantization=quantization)
            for name in ("A_log", "dt_bias"):
                yield f"{prefix}.{name}", "BF16", (geometry.linear_num_value_heads,)
            yield f"{prefix}.conv1d.weight", "BF16", (geometry.gdn_conv_dim, 1, 4)
            yield f"{prefix}.norm.weight", "BF16", (128,)

    ple = f"{TEXT_PREFIX}.layers.1.ple"
    ple_norm = geometry.norm_weight_dtypes[0] if len(geometry.norm_weight_dtypes) == 1 else geometry.norm_weight_dtypes
    yield f"{ple}.conv1d.weight", "BF16", (residual, 1, 4)
    yield from _linear(f"{ple}.key_proj", residual, geometry.ple_embed_dim)
    yield from _linear(f"{ple}.value_proj", hidden, geometry.ple_embed_dim)
    for norm in ("norm_conv", "norm_key", "norm_query"):
        yield f"{ple}.{norm}.weight", ple_norm, (residual,)
    for name, shape in (("layer_multipliers", (3,)), ("ngram_heads_offsets", (16,)), ("ngram_heads_vocab_sizes", (16,))):
        yield f"{PLE_PREFIX}.{name}", "I64", shape
    spec = ple_mode_spec(ple_quant_mode(quantization))
    yield f"{PLE_PREFIX}.ngram_embedding.{spec.global_scale_tensor}", spec.global_scale_dtypes, (1,)
    weight_width = spec.weight_width(geometry)
    scale_width = spec.scale_plane_width(geometry)
    for i in range(geometry.ple_table_planes):
        prefix = f"{PLE_PREFIX}.ngram_embedding.shard_{i}"
        yield f"{prefix}.weight", spec.weight_dtype, (geometry.ple_rows_per_plane, weight_width)
        if spec.scale_plane_dtype is not None:
            yield f"{prefix}.weight_scale", spec.scale_plane_dtype, (geometry.ple_rows_per_plane, scale_width)

    for i in range(27):
        prefix = f"model.visual.blocks.{i}"
        for name, rows, columns, quant in (
            ("attn.proj", 1152, 1152, "MXFP8"), ("attn.qkv", 3456, 1152, "MXFP8"),
            ("mlp.linear_fc1", 4304, 1152, "W4A16_NVFP4"),
            ("mlp.linear_fc2", 1152, 4304, "W4A16_NVFP4"),
        ):
            yield from _linear(f"{prefix}.{name}", rows, columns, quant, quantization=quantization)
            yield f"{prefix}.{name}.bias", "BF16", (rows,)
        for norm in ("norm1", "norm2"):
            for field in ("weight", "bias"):
                yield f"{prefix}.{norm}.{field}", "BF16", (1152,)
    for name, rows in (("linear_fc1", 4608), ("linear_fc2", geometry.vision_out_hidden_size)):
        yield from _linear(f"model.visual.merger.{name}", rows, 4608, "W4A16_NVFP4", quantization=quantization)
        yield f"model.visual.merger.{name}.bias", "BF16", (rows,)
    for field in ("weight", "bias"):
        yield f"model.visual.merger.norm.{field}", "BF16", (1152,)
    yield "model.visual.patch_embed.proj.weight", "BF16", (1152, 3, 2, 16, 16)
    yield "model.visual.patch_embed.proj.bias", "BF16", (1152,)
    yield "model.visual.pos_embed.weight", "BF16", (2304, 1152)

    for proj in ("fc_embedding", "fc_hidden"):
        yield from _linear(f"mtp.{proj}", hidden, hidden)
    yield "mtp.pre_fc_norm_embedding.weight", "BF16", (hidden,)
    yield "mtp.pre_fc_norm_hidden.weight", "BF16", (residual,)
    yield from _hyperconnection("mtp.hyper_connection_mixer", geometry, block=False, norm_dtype="BF16")
    for region in ("attn_hyper_connection", "mlp_hyper_connection"):
        yield from _hyperconnection(f"mtp.layers.0.{region}", geometry, norm_dtype="BF16")
    yield from _sparse_attention("mtp.layers.0.self_attn", None, geometry)
    yield from _mlp("mtp.layers.0.mlp", geometry, mtp=True, quantization=quantization)
