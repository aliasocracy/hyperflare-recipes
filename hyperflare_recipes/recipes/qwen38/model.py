# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical Transformers module structure for Qwen graph preparation."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

from ignition.preparation.checkpoint import CheckpointError
from hyperflare_recipes.recipes.qwen38.checkpoint import CheckpointManifest
from .checkpoint_schema import require_transformers_version

if TYPE_CHECKING:
    from transformers import Qwen4ExpForConditionalGeneration


def create_model_tree(manifest: CheckpointManifest) -> Qwen4ExpForConditionalGeneration:
    """Construct the pinned canonical module tree on meta storage without loading weights.

    The returned tree supplies module names, geometry, and canonical component
    methods. Quantized weights and prepared forwards must be attached before
    execution; Transformers' generic ModelOpt checkpoint loader is unsupported.
    """
    require_transformers_version("Qwen preparation")
    raw = (manifest.snapshot / "config.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest.metadata_sha256["config.json"]:
        raise CheckpointError("config.json changed after checkpoint inspection")

    from transformers import Qwen4ExpConfig, Qwen4ExpForConditionalGeneration

    from hyperflare_recipes.components.model import canonical_tree
    from .geometry import adapt_qwen4_config_dict

    return canonical_tree(Qwen4ExpForConditionalGeneration,
                          Qwen4ExpConfig.from_dict(adapt_qwen4_config_dict(json.loads(raw))))
