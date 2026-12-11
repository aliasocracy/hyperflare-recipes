# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""MiMo generation execution order, sampling paths, and draft context wiring."""

from types import SimpleNamespace

import pytest
import torch

import hyperflare_recipes.components.paged_generation as module
from hyperflare_recipes.components.paged_batch import Metadata

VOCABULARY = 152576


class FakeAllReduce:
    def __init__(self, source, output, *, runtime, coordinator, session, name):
        self.source, self.output = source, output

    def functional(self, *, session):
        return self

    def __call__(self, value):
        return value * 2


class FakeSampling:
    def __init__(self, logits, *args, sample_enabled=None):
        self.logits = logits
        self.calls = []

    def prepare(self):
        pass

    def functional(self, *, session, dynamic_inputs=False):
        return self

    def run(self, logits):
        self.calls.append(("run", logits))

    def record_completion(self):
        self.calls.append(("record",))


class FakeContext:
    def __init__(self):
        self.calls = []

    def functional(self):
        return self

    def __call__(self, auxiliary, counts, metadata):
        self.calls.append((auxiliary, counts, metadata))


def fake_batch(metadata):
    rows = metadata.starts.numel()
    return SimpleNamespace(
        rows=rows,
        validation_input=torch.zeros((1, 8), dtype=torch.bfloat16),
        validation_sum=torch.zeros((1, 8), dtype=torch.bfloat16),
        requests=SimpleNamespace(capacity=4),
        metadata=metadata,
        inputs=SimpleNamespace(
            row_slot_ids=torch.zeros(rows, dtype=torch.int32),
            row_generations=torch.zeros(rows, dtype=torch.int64),
            live_rows=torch.ones(1, dtype=torch.int32),
            sample_enabled=torch.zeros(rows, dtype=torch.int32),
        ),
        functional=lambda: None,
        validate=lambda: (torch.zeros((1, 8), dtype=torch.bfloat16), torch.ones(rows, dtype=torch.bool)),
        begin=lambda totals, present: metadata,
        finish=lambda m: None,
    )


class FakeDecoder:
    def __init__(self, *, logits_shape=(2, 8), draft=None):
        self.scratch = SimpleNamespace(logits=torch.zeros(logits_shape, dtype=torch.float32))
        self.head = SimpleNamespace(gather=SimpleNamespace(runtime=object()))
        self.weights = SimpleNamespace(draft=draft)
        self.auxiliary = torch.zeros((2, 4))
        self.pool = SimpleNamespace(last_hidden=torch.zeros((4, 8)))
        self.calls = []

    def release_outputs(self, *, session=None):
        return self

    def __call__(self, metadata):
        self.calls.append(metadata)
        return torch.ones_like(self.pool.last_hidden[: metadata.sample_indices.numel()]), \
            torch.zeros((metadata.sample_indices.numel(), 8)), self.auxiliary, None


def generation(monkeypatch, *, sample=True, draft=None, context_factory=None, absorb_context=None):
    monkeypatch.setattr(module, "PreparedAllReduce", FakeAllReduce)
    monkeypatch.setattr(module, "PreparedSampling", FakeSampling)
    monkeypatch.setattr(module, "prepare_sampling_broadcast", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "save_hidden", lambda *args: None)
    decoder = FakeDecoder(draft=draft)
    metadata = Metadata.allocate(2, 2, 4, "cpu")
    batch = fake_batch(metadata)
    gen = module.PreparedGeneration(decoder, batch, None, None, None,
        runtime=object(), coordinator=None, session=None, name="test", workspace=None,
        context_factory=context_factory, sample=sample, absorb_context=absorb_context)
    return gen, decoder, batch, metadata


def test_sampled_generation_runs_validate_decode_finish_sample(monkeypatch):
    """The sampled path commits the span before sampling and saves the hidden state."""
    gen, decoder, batch, metadata = generation(monkeypatch)
    events = []
    batch.validate = lambda: events.append("validate") or (torch.zeros((1, 8), dtype=torch.bfloat16), torch.ones(4, dtype=torch.bool))
    batch.begin = lambda totals, present: events.append("begin") or metadata
    batch.finish = lambda m: events.append("finish")
    gen()
    assert events == ["validate", "begin", "finish"]
    assert decoder.calls == [metadata]
    assert gen.completion.calls[0][0] == "run"
    assert gen.compilation_variant == "sample"


def test_record_generation_skips_sampling_and_hidden_save(monkeypatch):
    """The record path finishes without sampling or hidden-state writes."""
    gen, decoder, batch, metadata = generation(monkeypatch, sample=False)
    assert gen.compilation_variant == "record"
    gen()
    assert gen.completion.calls == [("record",)]


def test_record_generation_with_draft_builds_the_context(monkeypatch):
    """A record-only draft generation keeps the context for its variant name."""
    contexts = []

    def context_factory(weights, auxiliary, metadata, pool, *, session, name, workspace):
        context = FakeContext()
        contexts.append(context)
        return context

    gen, decoder, batch, metadata = generation(monkeypatch, sample=False, draft=object(),
                                               context_factory=context_factory, absorb_context=True)
    assert gen.compilation_variant == "record_context"
    gen()
    assert len(gen.context.calls) == 1


def test_speculative_generation_builds_and_calls_the_draft_context(monkeypatch):
    """A draft-bearing generation prepares the context and feeds it per call."""
    contexts = []

    def context_factory(weights, auxiliary, metadata, pool, *, session, name, workspace):
        context = FakeContext()
        contexts.append(context)
        return context

    gen, decoder, batch, metadata = generation(monkeypatch, draft=object(), context_factory=context_factory)
    assert gen.compilation_variant == "sample"
    assert gen.context in contexts
    gen()
    auxiliary, counts, context_metadata = gen.context.calls[0]
    assert counts is metadata.lengths and context_metadata is metadata
    assert torch.equal(auxiliary, decoder.auxiliary)


def test_sampled_generation_requires_a_context_factory_with_draft(monkeypatch):
    """A draft-bearing sampled generation cannot build without a context factory."""
    with pytest.raises(ValueError, match="context factory"):
        generation(monkeypatch, draft=object(), context_factory=None)


def test_observe_returns_packed_metadata_and_outputs(monkeypatch):
    """Diagnostic observation exposes the packed span fields and forward outputs."""
    gen, decoder, batch, metadata = generation(monkeypatch)
    observed = gen.observe()
    for name in ("live_counts", "starts", "lengths", "query_start_loc", "token_ids", "positions"):
        assert observed[f"target.{name}"] is getattr(metadata, name)
    assert observed["target.hidden"].shape == (2, 8)
    assert observed["target.logits"].shape == (2, 8)
