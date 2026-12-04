# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Packed multi-request prefill parameter, catalog, and non-CUDA component contracts."""

from dataclasses import replace

import pytest
import torch

from hyperflare_recipes.components.dspark import PreparedFeedbackCapture
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig, _prefill_dma_tokens
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters


def test_deepseek41_packed_prefill_parameter_and_catalog_filtering():
    default_cfg = PreparationConfig()
    assert default_cfg.packed_prefill is True
    assert default_cfg.packed_prefill_shapes != ()

    disabled_cfg = PreparationConfig(
        parameters=replace(default_cfg.parameters, packed_prefill=False)
    )
    assert disabled_cfg.packed_prefill is False
    assert disabled_cfg.packed_prefill_shapes == ()
    assert disabled_cfg.packed_prefill_max_tokens == 0
    assert disabled_cfg.packed_prefill_max_batch == 1

    with pytest.raises(TypeError):
        DeepSeek41Parameters(packed_prefill=1)

    c16 = PreparationConfig(
        parameters=replace(default_cfg.parameters, max_concurrency=16, prefill_chunk=4096)
    )
    assert c16.packed_prefill_shapes == (
        (4, 128, 512),
        (4, 256, 1024),
        (8, 128, 1024),
        (8, 256, 2048),
        (16, 128, 1024),
        (16, 128, 2048),
    )
    assert c16.packed_prefill_max_tokens == 2048
    assert c16.packed_prefill_max_batch == 16

    c8_1024 = PreparationConfig(
        parameters=replace(default_cfg.parameters, max_concurrency=8, prefill_chunk=1024, packed_prefill=True)
    )
    assert c8_1024.packed_prefill_shapes == (
        (4, 128, 512),
        (4, 256, 1024),
        (8, 128, 1024),
    )

    c2 = PreparationConfig(
        parameters=replace(default_cfg.parameters, max_concurrency=2, prefill_chunk=512, packed_prefill=True)
    )
    assert c2.packed_prefill_shapes == ((2, 128, 256),)

    c1 = PreparationConfig(
        parameters=replace(default_cfg.parameters, max_concurrency=1, prefill_chunk=512, packed_prefill=True)
    )
    assert c1.packed_prefill_shapes == ()

    # Row-sharded DMA buffer sizing covers non-row-sharded packed prefill capacities >= 512.
    c_rs = PreparationConfig(
        parameters=replace(
            default_cfg.parameters,
            max_concurrency=16,
            prefill_chunk=4096,
            row_shard_prefill=True,
            packed_prefill=True,
        )
    )
    assert _prefill_dma_tokens(c_rs) >= 2496


def test_feedback_capture_retains_all_rows_for_packed_prefill():
    device = torch.device("cpu")
    single = PreparedFeedbackCapture(Metadata.allocate(512, 1, 2, device), 5120, compact_prefill=True)
    assert single.compact is True
    assert single.shape == (128, 5120)

    packed = PreparedFeedbackCapture(
        Metadata.allocate(512, 4, 2, device, max_query_tokens=128), 5120, compact_prefill=True
    )
    assert packed.compact is False
    assert packed.shape == (512, 5120)
