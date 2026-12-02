# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical Transformers structure for prepared model components."""

import torch


def canonical_tree(model_type, config):
    """Construct geometry and component methods without allocating model weights.

    Recipes replace execution and attach checkpoint tensors before capture.
    The canonical attention setting supplies module construction semantics;
    serving executes only the recipe's captured graphs.
    """
    config._attn_implementation = "eager"
    with torch.device("meta"):
        model = model_type(config)
    return model.eval().requires_grad_(False)


def validate_max_position_embeddings(metadata_path, context: int, *, recipe: str) -> int | None:
    """Reject a requested context exceeding the checkpoint's declared max_position_embeddings."""
    import json
    from pathlib import Path

    raw = json.loads((Path(metadata_path) / "config.json").read_text())
    text = raw.get("text_config", raw) if isinstance(raw.get("text_config"), dict) else raw
    limit = text.get("max_position_embeddings", raw.get("max_position_embeddings"))
    if limit is None:
        return None
    if type(limit) is not int or limit <= 0:
        raise ValueError(f"{recipe}: invalid checkpoint max_position_embeddings {limit!r}")
    if context > limit:
        raise ValueError(
            f"{recipe} context {context} exceeds checkpoint max_position_embeddings {limit}"
        )
    return limit
