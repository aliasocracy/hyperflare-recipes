# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""MiMo routed experts exclude the packed input's padded suffix per invocation."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.recipes.mimo_v2.decoder import PreparedFeedForward
from hyperflare_recipes.components.paged_batch import Metadata


class RecordingRouter:
    """Records the valid-token count each invocation supplies."""

    def __init__(self, logits, scratch, *, session, name, **options):
        self.dynamic_options = tuple(name for name, value in options.items() if value is not None)
        self.plan = SimpleNamespace(query=SimpleNamespace(has_valid_tokens=self.dynamic_options))

    def functional(self, *, session):
        return self

    def __call__(self, logits, *, image_mask=None, num_valid_tokens=None):
        self.invocations = (*getattr(self, "invocations", ()), num_valid_tokens)
        return SimpleNamespace(ids=torch.zeros((logits.shape[0], 1), dtype=torch.int32),
                               weights=torch.zeros((logits.shape[0], 1)))


class RecordingExperts:
    def __init__(self, source, experts, ids, weights, output, *, session, name, workspace, router_plan):
        pass

    def functional(self, *, session):
        return self

    def __call__(self, source, ids, weights, *, num_valid_tokens=None):
        self.invocations = (*getattr(self, "invocations", ()), num_valid_tokens)
        return torch.zeros((source.shape[0], source.shape[1]))


class RecordingReduction:
    def __init__(self, source, output, *, runtime, coordinator, session, name):
        self.output = output

    def functional(self, *, session):
        return self

    def __call__(self, value):
        return self.output


class RecordingMLP:
    def __init__(self, *args, workspace=None, **kwargs):
        pass

    def functional(self, *, session):
        return self

    def __call__(self, source):
        return torch.zeros_like(source)


@dataclass
class FakeScratch:
    normalized: torch.Tensor
    dense: object
    router_logits: torch.Tensor
    router: object
    reduced: torch.Tensor


@pytest.fixture()
def feed_forward(monkeypatch):
    """A prepared MoE feed-forward over recorded routing components."""
    import hyperflare_recipes.recipes.mimo_v2.decoder as module

    monkeypatch.setattr(module, "PreparedRouter", RecordingRouter)
    monkeypatch.setattr(module, "PreparedRoutedExperts", RecordingExperts)
    monkeypatch.setattr(module, "PreparedAllReduce", RecordingReduction)
    monkeypatch.setattr(module, "UnquantizedProjection",
                        lambda source, weight, output, *, session, name: RecordingMLP())
    scratch = FakeScratch(
        normalized=torch.zeros((8, 128)),
        dense=SimpleNamespace(output=torch.zeros((8, 128))),
        router_logits=torch.zeros((8, 16)),
        router=SimpleNamespace(ids=torch.zeros((8, 1), dtype=torch.int32),
                               weights=torch.zeros((8, 1))),
        reduced=torch.zeros((8, 128)))
    weights = SimpleNamespace(mlp=None, router=torch.zeros((16, 128)), correction=None,
                              experts=object())
    config = SimpleNamespace(text={"scoring_func": "sigmoid", "norm_topk_prob": True,
                                   "routed_scaling_factor": None})
    return PreparedFeedForward(weights, config, scratch, runtime=SimpleNamespace(), coordinator=None,
        session=None, name="test", workspace=None, num_valid_tokens=torch.zeros((1,)))


def test_router_receives_each_invocation_valid_token_count(feed_forward):
    """The router and experts route with the metadata's live-token count."""
    first, second = Metadata.allocate(8, 2, 4, "cpu"), Metadata.allocate(8, 2, 4, "cpu")
    first.live_counts.copy_(torch.tensor((5, 2)))
    second.live_counts.copy_(torch.tensor((8, 2)))
    hidden = torch.zeros((8, 128))
    feed_forward.forward(hidden, first)
    feed_forward.forward(hidden, second)
    router_count, expert_count = feed_forward.router.invocations
    assert router_count.data_ptr() == first.live_counts.data_ptr()
    assert router_count.item() == 5
    assert feed_forward.experts.invocations[0].item() == 5
    assert feed_forward.router.invocations[1].item() == 8
    assert feed_forward.experts.invocations[1].item() == 8


def test_dense_feed_forward_ignores_metadata(feed_forward):
    """A dense layer runs the prepared MLP without routing."""
    module = feed_forward
    module.dense = RecordingMLP()
    module.router = module.experts = module.reduction = None
    hidden = torch.zeros((8, 128))
    output = module.forward(hidden, Metadata.allocate(8, 2, 4, "cpu"))
    assert torch.equal(output, hidden)
