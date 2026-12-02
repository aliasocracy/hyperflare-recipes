# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for speculation memory-profile knobs and draft_sampling NaN rejection."""

import os
import pytest
import torch

from hyperflare_recipes.components.draft_sampling import PreparedDraftDistribution
from hyperflare_recipes.components.speculation import (
    PreparedSpeculativeDistributions,
    PreparedStochasticVerification,
    SpeculativeRngState,
)
from ignition.components.sampling import DeviceRequestState


def test_speculative_distribution_chunk_width_bounds_scratch_footprint():
    full = PreparedSpeculativeDistributions.scratch_layout(batch=1, width=8, vocab=131072)
    chunked = PreparedSpeculativeDistributions.scratch_layout(batch=1, width=8, vocab=131072, chunk_width=1)
    assert full["scores"][0] == (1, 8, 131072)
    assert chunked["scores"][0] == (1, 1, 131072)
    assert chunked["probabilities"][0] == (1, 8, 131072)
    assert chunked["packed_top_k"][0] == (1,)
    assert chunked["packed_top_p"][0] == (1,)
    with pytest.raises(ValueError, match="chunk_width"):
        PreparedSpeculativeDistributions.scratch_layout(batch=1, width=8, vocab=131072, chunk_width=0)


def test_stochastic_verification_inplace_mask_omits_safe_prob_copies():
    copied = PreparedStochasticVerification.scratch_layout(batch=2, width=4, vocab=64)
    inplace = PreparedStochasticVerification.scratch_layout(batch=2, width=4, vocab=64, inplace_mask=True)
    assert "safe_draft_probs" in copied and "safe_target_probs" in copied
    assert "safe_draft_probs" not in inplace and "safe_target_probs" not in inplace

    requests = DeviceRequestState.allocate("cpu", vocab_size=32, capacity=4)
    rng = SpeculativeRngState.allocate("cpu", capacity=4)
    verification = PreparedStochasticVerification(
        torch.full((2, 2, 32), 1.0 / 32),
        torch.zeros((2, 2), dtype=torch.int64),
        torch.full((2, 3, 32), 1.0 / 32),
        requests,
        torch.zeros(2, dtype=torch.int32),
        torch.zeros(2, dtype=torch.int64),
        torch.tensor([2], dtype=torch.int32),
        rng=rng,
        inplace_mask=True,
    )
    assert verification.probability_masks == ()
    assert verification.dummy is None


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA",
)
def test_draft_distribution_rejects_nan_logits():
    device = torch.device("cuda")
    vocab = 8192
    requests = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=4)
    requests.status[0] = 1
    requests.generation[0] = 1
    requests.top_k[0] = 16
    requests.parameters[0] = torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 0.0], device=device)

    logits = torch.zeros((1, 1, vocab), dtype=torch.float32, device=device)
    logits[0, 0, 5] = 2.0
    logits[0, 0, 5000] = float("nan")
    slots = torch.tensor([0], dtype=torch.int32, device=device)
    generations = torch.tensor([1], dtype=torch.int64, device=device)
    live_rows = torch.tensor([1], dtype=torch.int32, device=device)
    prefix = torch.zeros((1, 1), dtype=torch.int64, device=device)
    seed = torch.tensor([123], dtype=torch.int64, device=device)
    offset = torch.tensor([0], dtype=torch.int64, device=device)
    sampled = torch.zeros((1,), dtype=torch.int64, device=device)

    dist = PreparedDraftDistribution(
        logits, requests, slots, generations, live_rows, prefix,
        seed=seed, offset=offset, sampled=sampled,
    )
    dist.prepare()
    dist()
    assert not bool(dist.valid[0, 0].item()), "NaN draft logit must mark row invalid"

    dist_bound = PreparedDraftDistribution(
        torch.zeros_like(logits), requests, slots, generations, live_rows, prefix,
        seed=seed, offset=offset, sampled=sampled,
    )
    dist_bound.bind_logits(logits[:, 0].contiguous())
    dist_bound.prepare()
    dist_bound()
    assert not bool(dist_bound.valid[0, 0].item()), "NaN bound draft logit must mark row invalid"
