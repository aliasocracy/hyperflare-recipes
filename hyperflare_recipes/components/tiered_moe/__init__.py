# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Modular 3-tier (VRAM / Host RAM / NVMe) predictive MoE weight offloading package."""

from __future__ import annotations

from hyperflare_recipes.components.tiered_moe.experts import PreparedTieredRoutedExperts
from hyperflare_recipes.components.tiered_moe.ops import temporary_expert_loading
from hyperflare_recipes.components.tiered_moe.packer import (
    ALIGN_4K,
    DEFAULT_COMPLETION_SLOTS,
    DEFAULT_PREDICTOR_MODELS,
    DEFAULT_PREDICTOR_REPOSITORY,
    DEFAULT_PREDICTOR_REVISION,
    DEFAULT_RING_CAPACITY,
    EMBED_RESHAPER_KEYS,
    ExpertSlabLayout,
    MAX_SHADOW_LAYERS,
    MAX_SUPPORTED_EXPERTS,
    OffloadedLayerScales,
    ROUTER_SCORE_MODES,
    SEGMENT_TARGET_BYTES,
    SHADOW_ATTN_DIM,
    SHADOW_LAYER_KEYS,
    SHADOW_LAYER_NVME_KEYS,
    SHADOW_LAYER_QUANT_KEYS,
    SHADOW_LAYER_REQUIRED_KEYS,
    SHADOW_SHARED_KEYS,
    TieredExpertExtentPacker,
    TieredMoeConfig,
    parse_hf_weights_uri,
    quantize_rowwise_int8_packed,
    resolve_predictor_weights,
    validate_offload_checkpoint,
)
from hyperflare_recipes.components.tiered_moe.runtime import (
    TIERED_MOE_NAMESPACE_KEYS,
    TieredMoeAttachment,
    TieredMoeRuntime,
    supports_direct_pool_nvfp4,
)

__all__ = [
    "ALIGN_4K",
    "DEFAULT_COMPLETION_SLOTS",
    "DEFAULT_PREDICTOR_MODELS",
    "DEFAULT_PREDICTOR_REPOSITORY",
    "DEFAULT_PREDICTOR_REVISION",
    "DEFAULT_RING_CAPACITY",
    "EMBED_RESHAPER_KEYS",
    "ExpertSlabLayout",
    "MAX_SHADOW_LAYERS",
    "MAX_SUPPORTED_EXPERTS",
    "OffloadedLayerScales",
    "PreparedTieredRoutedExperts",
    "ROUTER_SCORE_MODES",
    "SEGMENT_TARGET_BYTES",
    "SHADOW_ATTN_DIM",
    "SHADOW_LAYER_KEYS",
    "SHADOW_LAYER_NVME_KEYS",
    "SHADOW_LAYER_QUANT_KEYS",
    "SHADOW_LAYER_REQUIRED_KEYS",
    "SHADOW_SHARED_KEYS",
    "TIERED_MOE_NAMESPACE_KEYS",
    "TieredExpertExtentPacker",
    "TieredMoeAttachment",
    "TieredMoeConfig",
    "TieredMoeRuntime",
    "parse_hf_weights_uri",
    "quantize_rowwise_int8_packed",
    "resolve_predictor_weights",
    "supports_direct_pool_nvfp4",
    "temporary_expert_loading",
    "validate_offload_checkpoint",
]
