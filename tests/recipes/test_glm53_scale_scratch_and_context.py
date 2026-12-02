# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for GLM expert scale scratch gating and checkpoint max_position_embeddings checks."""

import json
import pytest

from hyperflare_recipes.components.model import validate_max_position_embeddings
from hyperflare_recipes.recipes.glm53.weights import GlmWeightLoader


def _fake_glm_loader(layer_entry, mtp_entry=None):
    loader = object.__new__(GlmWeightLoader)
    quant = {
        f"model.language_model.layers.{layer}.mlp.experts": layer_entry
        for layer in range(3, 45)
    }
    if mtp_entry is not None:
        quant["model.language_model.layers.45.mlp.experts"] = mtp_entry
    loader.quantization = quant
    return loader


def test_glm53_expert_scale_scratch_gated_on_nvfp4_csf():
    mxfp8 = {"quant_algo": "MXFP8", "group_size": 32}
    nvfp4 = {"quant_algo": "NVFP4", "group_size": 16}
    csf = {"quant_algo": "NVFP4", "group_size": 16, "weight_scale_encoding": "csf"}

    assert not _fake_glm_loader(mxfp8, mtp_entry=mxfp8).needs_expert_scale_scratch(45, mtp=True)
    assert not _fake_glm_loader(nvfp4, mtp_entry=mxfp8).needs_expert_scale_scratch(45, mtp=True)
    assert _fake_glm_loader(csf, mtp_entry=mxfp8).needs_expert_scale_scratch(45, mtp=False)
    assert _fake_glm_loader(nvfp4, mtp_entry=csf).needs_expert_scale_scratch(45, mtp=True)
    assert not _fake_glm_loader(nvfp4, mtp_entry=csf).needs_expert_scale_scratch(45, mtp=False)


def test_validate_max_position_embeddings_enforces_checkpoint_limit(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"text_config": {"max_position_embeddings": 131072}}))
    assert validate_max_position_embeddings(tmp_path, 131072, recipe="GLM") == 131072
    with pytest.raises(ValueError, match="exceeds checkpoint max_position_embeddings 131072"):
        validate_max_position_embeddings(tmp_path, 262144, recipe="GLM")

    (tmp_path / "config.json").write_text(json.dumps({"max_position_embeddings": 65536}))
    assert validate_max_position_embeddings(tmp_path, 32768, recipe="DeepSeek V4") == 65536
    with pytest.raises(ValueError, match="exceeds checkpoint max_position_embeddings 65536"):
        validate_max_position_embeddings(tmp_path, 131072, recipe="DeepSeek V4")

    (tmp_path / "config.json").write_text(json.dumps({"max_position_embeddings": 0}))
    with pytest.raises(ValueError, match="invalid checkpoint max_position_embeddings"):
        validate_max_position_embeddings(tmp_path, 1024, recipe="Kimi")

    (tmp_path / "config.json").write_text(json.dumps({}))
    assert validate_max_position_embeddings(tmp_path, 1024, recipe="MiMo") is None
