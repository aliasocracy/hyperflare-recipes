# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""MiMo decoder lifecycle: per-call outputs, functionalization, and speculative records."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.paged_batch import Metadata


class FakeLayer(torch.nn.Module):
    """A prepared layer that records its metadata and functionalization."""

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.metadata_calls = []
        self.functional_calls = 0

    def functional(self, *, session):
        self.functional_calls += 1
        return self

    def __call__(self, *arguments):
        # The decoder's fused layer calls its feed-forward with (hidden, metadata);
        # the plain layer call passes (residual, normalized, metadata).
        self.metadata_calls.append(arguments[-1])
        return arguments[0] + 1


class FakeAttention:
    def __init__(self, *args, **kwargs):
        self.calls = []
        self.functional_calls = 0

    def functional(self, *, session):
        self.functional_calls += 1
        return self

    def __call__(self, hidden, metadata):
        self.calls.append(metadata)
        return hidden + 1, (hidden, hidden)

    def commit(self, counts, records, metadata):
        self.commits = (*getattr(self, "commits", ()), (counts, records, metadata))


class FakeEmbedding:
    def __init__(self, *args, **kwargs):
        self.functional_calls = 0
        self.calls = []

    def functional(self, *, session, dynamic_inputs=False):
        assert dynamic_inputs
        self.functional_calls += 1
        return self

    def __call__(self, *, token_ids, num_rows):
        self.calls.append((token_ids, num_rows))
        return torch.zeros((token_ids.shape[0], 8))


class FakeHead:
    def __init__(self, *args, **kwargs):
        self.functional_calls = 0
        self.calls = []

    def functional(self, *, session):
        self.functional_calls += 1
        return self

    def __call__(self, source):
        self.calls.append(source)
        return torch.zeros((source.shape[0], 4))


class FakeFusedLayer(FakeLayer):
    """The fused composition routes through its attention and feed-forward."""

    def __init__(self, attention, mlp, weights, scratch, epsilon, *, runtime, coordinator, session, name,
                 first, next_norm):
        super().__init__()
        self.self_attn, self.mlp = attention, mlp
        self.input_norm = FakeFirstNorm(None, None, None, eps=epsilon, session=session, name=name) if first else None

    def __call__(self, residual, normalized, metadata):
        hidden = self.input_norm(residual) if self.input_norm is not None else normalized
        attended, record = self.self_attn(hidden, metadata)
        mlp_out = self.mlp(hidden if normalized is None else normalized, metadata)
        # The fused collectives update the residual in place; the returned value is
        # the updated residual the decoder taps and feeds forward, with the
        # attention's verification record.
        return residual + mlp_out, mlp_out, record


class FakeFirstNorm(torch.nn.Module):
    def __init__(self, source, weight, output, *, eps, session, name):
        super().__init__()

    def functional(self):
        return self

    def __call__(self, source):
        return source + 1


class FakeNorm(torch.nn.Module):
    """Stand-in for the canonical Transformers norm module."""

    def __init__(self, features, eps):
        super().__init__()
        self.features = features
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.ones(features))

    def forward(self, hidden):
        return hidden / hidden.shape[-1]


def decoder(monkeypatch, *, target_layers=()):
    import hyperflare_recipes.recipes.mimo_v2.decoder as module

    monkeypatch.setattr(module, "PreparedEmbedding", FakeEmbedding)
    monkeypatch.setattr(module, "PreparedVocabularyProjection", FakeHead)
    monkeypatch.setattr(module, "PreparedAttention", FakeAttention)
    monkeypatch.setattr(module, "PreparedFeedForward", FakeLayer)
    monkeypatch.setattr(module, "PreparedAllReduceRMSNorm", SimpleNamespace(fits=lambda runtime, source: True))
    monkeypatch.setattr(module, "PreparedRMSNorm", FakeFirstNorm)
    monkeypatch.setattr(module, "_FusedDecoderLayer", FakeFusedLayer)
    weights = SimpleNamespace(
        layers=tuple(SimpleNamespace(input_norm=torch.ones(8), post_attention_norm=torch.ones(8)) for _ in range(2)),
        config=SimpleNamespace(text={"hidden_size": 8, "vocab_size": 16, "layernorm_epsilon": 1e-6},
                               draft=SimpleNamespace(target_layers=target_layers) if target_layers else None),
        norm=torch.ones(8), head=torch.zeros((4, 8)), embedding=torch.zeros((16, 8)), shard=None,
        draft=None if not target_layers else object())
    environment = SimpleNamespace(canonical=(FakeLayer, FakeNorm), vision=None)
    scratch = SimpleNamespace(
        embedding=torch.zeros((8, 8)), normalized=torch.zeros((8, 8)),
        attention=object(), dense=SimpleNamespace(output=torch.zeros((8, 8))),
        hidden=torch.zeros((2, 8)), local_logits=torch.zeros((2, 4)), logits=torch.zeros((2, 4)))
    decoder = module.PreparedDecoder(weights, environment, scratch, Metadata.allocate(8, 2, 4, "cpu"),
        None, mode="prefill", runtime=SimpleNamespace(), vocabulary_runtime=SimpleNamespace(),
        coordinator=None, session=None, name="test", workspace=None)
    return decoder


def test_decoder_returns_outputs_and_consume_per_call_metadata(monkeypatch):
    """The decoder call returns sampled hidden rows, logits, auxiliary, and records."""
    d = decoder(monkeypatch)
    first, second = Metadata.allocate(8, 2, 4, "cpu"), Metadata.allocate(8, 2, 4, "cpu")
    first.sample_indices.copy_(torch.tensor((0, 3)))
    second.sample_indices.copy_(torch.tensor((1, 6)))
    hidden, logits, auxiliary, records = d(first)
    # The returned hidden holds the sampled rows (one per sample index), the
    # layout the speculative round groups and the generation maps to requests.
    assert hidden.shape == (2, 8) and logits.shape == (2, 4)
    assert auxiliary is None and records is None
    hidden, logits, auxiliary, records = d(second)
    assert d.embedding.calls[-1][0].data_ptr() == second.token_ids.data_ptr()
    assert d.embedding.calls[-1][1].item() == second.live_counts[0].item()
    # Every layer's attention consumed the invocation's metadata.
    assert all(layer.self_attn.calls[-1] is second for layer in d.layers)


def test_auxiliary_taps_target_layers_per_call(monkeypatch):
    """Speculative feature taps write each call's target-layer rows into fresh storage."""
    d = decoder(monkeypatch, target_layers=(0, 1))
    assert d.auxiliary_width == 16
    first = Metadata.allocate(8, 2, 4, "cpu")
    _, _, auxiliary, _ = d(first)
    assert auxiliary.shape == (8, 16)
    # Each target layer's post-layer rows occupy their column block: the first layer's
    # updated residual is 2 (embedding 1 + attention 1 via the composition), the
    # second's accumulates the first's feed-forward and attention into 5.
    assert torch.equal(auxiliary[:, :8], torch.full((8, 8), 2.))
    assert torch.equal(auxiliary[:, 8:], torch.full((8, 8), 5.))
    _, _, second_auxiliary, _ = d(Metadata.allocate(8, 2, 4, "cpu"))
    assert second_auxiliary.data_ptr() != auxiliary.data_ptr()
    # The construction example stays bound until functionalization; the draft
    # context reads the tap's width, which survives as an integer.
    assert d.auxiliary.shape == (8, 16) and d.auxiliary_width == 16


def test_functional_drops_decoder_state_and_releases_layers(monkeypatch):
    """Functionalization unbinds the embedding and head and drops scratch/metadata."""
    d = decoder(monkeypatch, target_layers=(0, 1))
    metadata = Metadata.allocate(8, 2, 4, "cpu")
    d(metadata)
    released = d.functional(session=None)
    assert released is d
    assert d.embedding.functional_calls == 1
    assert d.head.functional_calls == 1
    assert all(layer.self_attn.functional_calls == 1 and layer.mlp.functional_calls == 1
               for layer in d.layers)
    assert d.scratch is None and d.metadata is None
    # A non-zero tap's construction-only auxiliary example frees with the decoder
    # state; the draft context reads the tap width, which survives as an integer.
    assert d.auxiliary is None and d.auxiliary_width == 16
    assert d.release_outputs() is d


def test_commit_fans_out_to_every_layer(monkeypatch):
    """Speculative commits reach each layer's attention with its own record."""
    d = decoder(monkeypatch)
    counts = torch.tensor((2, 4))
    metadata = Metadata.allocate(8, 2, 4, "cpu")
    records = tuple(f"record{index}" for index in range(len(d.layers)))
    d.commit(counts, records, metadata)
    for index, layer in enumerate(d.layers):
        layer_counts, layer_records, layer_metadata = layer.self_attn.commits[-1]
        assert layer_counts is counts and layer_records == f"record{index}" and layer_metadata is metadata


def test_verify_decoder_returns_per_layer_records(monkeypatch):
    """A verify-mode decoder collects each layer's record into the returned records."""
    d = decoder(monkeypatch)
    d.verify = True
    metadata = Metadata.allocate(8, 2, 4, "cpu")
    _, _, _, records = d(metadata)
    assert len(records) == len(d.layers)
    assert all(record is not None for record in records)
