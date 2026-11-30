# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared round metadata must outlive both sequential sampling workspaces."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.packed_speculation import PreparedPackedSpeculativeRound


def operands(*, distribution_confidence=False, confidence_head=None, device="cpu"):
    b = 4
    owner = SimpleNamespace(inputs=SimpleNamespace(query_lengths=torch.zeros(b, dtype=torch.int32, device=device)),
        requests=SimpleNamespace(capacity=b), pool=SimpleNamespace(backing=torch.empty(0, device=device)),
        weights=SimpleNamespace(shard=SimpleNamespace(world_size=1), draft=SimpleNamespace(confidence_head=confidence_head)),
        collectives=dict(runtime=None, vocabulary_runtime=None, coordinator=None), session=None)
    source = SimpleNamespace(batch=b, width=3, owner=owner, active=torch.zeros(b, dtype=torch.bool, device=device),
        rows=torch.arange(b, device=device), distribution_confidence=distribution_confidence,
        validator=SimpleNamespace(validation_input=torch.zeros((1, 8), dtype=torch.bfloat16, device=device)))
    target = SimpleNamespace(batch=b, width=6, owner=owner, target_token_capacity=8)
    return source, target


@pytest.mark.parametrize("independent_descriptor", [False, True])
def test_prefix_limits_cannot_alias_mutable_query_lengths(independent_descriptor):
    source, target = operands()
    backing = torch.zeros(5, dtype=torch.int32)
    limits = backing[:4]
    queries = backing[1:]
    if independent_descriptor:
        queries = torch.empty(0, dtype=torch.int32).set_(backing.untyped_storage()[4:], 0, (4,), (1,))
        assert queries.untyped_storage()._cdata != limits.untyped_storage()._cdata
    source.owner.inputs.query_lengths = queries
    with pytest.raises(ValueError, match="must not overlap"):
        PreparedPackedSpeculativeRound(source, target, limits, torch.zeros((2, 4, 2)), name="round")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_distribution_confidence_skips_redundant_broadcast():
    from unittest.mock import patch

    source, target = operands(distribution_confidence=True, confidence_head=None, device="cuda")
    limits = torch.zeros(4, dtype=torch.int32, device="cuda")
    round_op = PreparedPackedSpeculativeRound(
        source, target, limits, torch.zeros((2, 4, 2), device="cuda"), name="round",
    )
    assert round_op.confidence_head is None
    assert round_op.broadcast is None

    source_head, target_head = operands(
        distribution_confidence=False,
        confidence_head=torch.zeros((1, 4), device="cuda"),
        device="cuda",
    )
    with patch("hyperflare_recipes.components.packed_speculation.PreparedDraftConfidence", return_value=object()):
        round_with_head = PreparedPackedSpeculativeRound(
            source_head, target_head, limits, torch.zeros((2, 4, 2), device="cuda"), name="round_head",
        )
    assert round_with_head.confidence_head is not None
    assert round_with_head.broadcast is not None
