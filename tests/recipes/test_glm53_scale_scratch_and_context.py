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


def test_glm53_empty_scratch_allocations_preserve_layouts():
    from dataclasses import fields

    from hyperflare_recipes.recipes.glm53.indexer import IndexScratch
    from hyperflare_recipes.recipes.glm53.mla import MLAScratch

    for mode, context_ranks, remote, gather_context in (
        ("decode", 1, False, False),
        ("prefill", 2, False, False),
        ("prefill", 2, False, True),
        ("prefill", 2, True, True),
    ):
        z_idx = IndexScratch.allocate(16, 4, mode, "cpu", context_ranks=context_ranks, empty=False)
        e_idx = IndexScratch.allocate(16, 4, mode, "cpu", context_ranks=context_ranks, empty=True)
        if context_ranks > 1:
            assert (z_idx.global_pools == -1).all()
        for f in fields(IndexScratch):
            tz, te = getattr(z_idx, f.name), getattr(e_idx, f.name)
            if tz is None:
                assert te is None
            else:
                assert te.shape == tz.shape and te.dtype == tz.dtype and te.stride() == tz.stride()

        z_mla = MLAScratch.allocate(
            16, 32, 4, mode, "cpu", context_ranks=context_ranks, remote=remote,
            gather_context=gather_context, empty=False,
        )
        e_mla = MLAScratch.allocate(
            16, 32, 4, mode, "cpu", context_ranks=context_ranks, remote=remote,
            gather_context=gather_context, empty=True,
        )
        for f in fields(MLAScratch):
            if f.name == "index":
                continue
            tz, te = getattr(z_mla, f.name), getattr(e_mla, f.name)
            assert te.shape == tz.shape and te.dtype == tz.dtype and te.stride() == tz.stride()
        # Preserve split views over projected_input and CP prefill query/expanded aliasing.
        assert e_mla.query_input.untyped_storage().data_ptr() == e_mla.projected_input.untyped_storage().data_ptr()
        assert e_mla.latent_input.untyped_storage().data_ptr() == e_mla.projected_input.untyped_storage().data_ptr()
        if context_ranks > 1 and mode == "prefill":
            assert e_mla.expanded is e_mla.query
        else:
            assert e_mla.expanded is not e_mla.query
