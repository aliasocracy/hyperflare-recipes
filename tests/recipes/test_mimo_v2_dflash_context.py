# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""MiMo draft context projects accepted features per invocation."""

from types import SimpleNamespace

import pytest
import torch

import hyperflare_recipes.recipes.mimo_v2.dflash as module
from hyperflare_recipes.components.paged_batch import Metadata


class FakeProjection:
    def __init__(self, source, weight, output, *, session, name):
        self.width = output.shape[-1]

    def functional(self, *, session, release_weight=False):
        return self

    def __call__(self, source):
        return torch.zeros((source.shape[0], self.width))


class NonZeroProjection:
    """Projection stub returning a deterministic non-zero result per invocation."""

    def __init__(self, source, weight, output, *, session, name):
        self.width = output.shape[-1]

    def functional(self, *, session, release_weight=False):
        return self

    def __call__(self, source):
        return torch.ones((source.shape[0], self.width)) + source[:, :1]


class FakeGather:
    def __init__(self, source, output, *, runtime, coordinator, session, name):
        self.width = output.shape[-1]

    def functional(self, *, session):
        return self

    def __call__(self, source):
        return torch.zeros((source.shape[0], self.width))


class RecordingWriter:
    def __init__(self, key, value, key_cache, value_cache, slots, *, session, name):
        self.slots = slots

    def functional(self):
        return self

    def __call__(self, key, value, slots):
        self.invocations = getattr(self, "invocations", 0) + 1
        self.last = (key, value, slots)


class FakePool:
    def __init__(self, layers):
        self.regions = {f"draft{index}.{kind}": torch.zeros((8, 2, 128), dtype=torch.float8_e4m3fn)
                        for index in range(layers) for kind in ("key", "value")}

    def reserved_region(self, name):
        return self.regions[name]


def draft_context(*, layers=2, tokens=8, window=1024, projection=FakeProjection):
    draft_attention = SimpleNamespace(heads=4, kv_heads=2, key_dim=64, value_dim=64,
                                      window=window, rotary_dim=32, theta=10000., sinks=False,
                                      local=lambda shard: (4, 2))
    draft = SimpleNamespace(
        attention=draft_attention,
        hidden_size=32,
        text={"hidden_size": 32, "rms_norm_eps": 1e-6, "dflash_config": {}},
        projection=torch.zeros((32, 32)),
        context_kv=torch.zeros((layers * (2 * 64 + 2 * 64), 32)),
        hidden_norm=torch.ones(32),
        layers=[SimpleNamespace(key_norm=torch.ones(64)) for _ in range(layers)])
    draft_weights = SimpleNamespace(
        projection=torch.zeros((32, 32)),
        context_kv=torch.zeros((layers * (2 * 64 + 2 * 64), 32)),
        hidden_norm=torch.ones(32),
        layers=[SimpleNamespace(key_norm=torch.ones(64)) for _ in range(layers)])
    weights = SimpleNamespace(
        config=SimpleNamespace(draft=draft,
                               text={"dflash_config": {}, "hidden_size": 32, "rms_norm_eps": 1e-6}),
        draft=draft_weights,
        shard=SimpleNamespace(world_size=1))
    auxiliary = torch.zeros((tokens, 32))
    pool = FakePool(layers)
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(module, "UnquantizedProjection", projection)
        patched.setattr(module, "PreparedAllGather", FakeGather)
        patched.setattr(module, "PreparedPagedKVWriter", RecordingWriter)
        context = module.PreparedContext(weights, auxiliary, None, pool, session=None,
            name="test", workspace=None, runtime=None, coordinator=None)
    return context, pool


def test_context_writes_slots_from_per_call_metadata():
    """The context computes draft window slots from each invocation's metadata."""
    context, pool = draft_context(layers=1, tokens=8, window=1024)
    first, second = Metadata.allocate(8, 2, 4, "cpu"), Metadata.allocate(8, 2, 4, "cpu")
    first.positions.copy_(torch.tensor((100, 101, 102, 103, 104, 105, -1, -1)))
    first.starts.copy_(torch.tensor((95, 99)))
    first.lengths.copy_(torch.tensor((4, 2)))
    first.state_rows.copy_(torch.tensor((1, 2)))
    first.requests.copy_(torch.tensor((0, 1, 1, 1, 1, 1, 0, 0)))
    counts = torch.tensor((3, 4))
    context(torch.zeros((8, 32)), counts, first)
    # Live tokens inside the accepted window map to their circular slot.
    offset = first.positions - first.starts[first.requests]
    live = (first.positions >= 0) & (offset < counts[first.requests]) & \
        (offset >= (counts[first.requests] - 1024).clamp_min(0))
    expected = torch.where(live, first.state_rows[first.requests] * 1024 + first.positions % 1024, -1)
    assert torch.equal(context.slots, expected)
    assert context.stages[0][1].invocations == 1


def test_context_accepts_the_three_argument_generation_call():
    """The generation and speculative round protocol supplies counts and metadata."""
    context, _ = draft_context(layers=1, tokens=4)
    metadata = Metadata.allocate(4, 1, 4, "cpu")
    context(torch.zeros((4, 32)), torch.tensor((1,)), metadata)
    assert context.stages[0][1].invocations == 1


def test_context_feeds_the_projected_kv_result_to_the_cache_writers():
    """The context projection's invocation-local result, not the zeroed example, reaches the writers.

    The functionalized projection returns a fresh tensor per call, so the
    per-layer chunk views must read that result; reading the never-written
    declaration example wrote all-zero keys and values into every draft layer's
    context cache.
    """
    context, _ = draft_context(layers=2, tokens=8, projection=NonZeroProjection)
    metadata = Metadata.allocate(8, 2, 4, "cpu")
    context(torch.zeros((8, 32)), torch.tensor((2, 2)), metadata)
    key, value, slots = context.stages[0][1].last
    assert torch.any(key != 0) and torch.any(value != 0)
    key, value, _ = context.stages[1][1].last
    assert torch.any(key != 0) and torch.any(value != 0)


def test_functional_releases_projection_examples_but_keeps_slots():
    """Functionalization drops projected rows; slot storage stays for the writers."""
    context, pool = draft_context(layers=2, tokens=8)
    released = context.functional(session=None)
    assert released is context
    assert context.release_outputs() is context
    # The slots and staged key/value keep their storage; the projection examples
    # are construction-only and never reach the retained scratch.
    assert context.slots.shape == (8,)
    scratch = context.scratch_tensors()
    assert len(scratch) == 3
    assert not hasattr(context, "local") and not hasattr(context, "projected")
    assert not hasattr(context, "kv")
