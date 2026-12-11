# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""MiMo's draft factories match the speculative round framework's call signatures."""

import inspect

import pytest

from hyperflare_recipes.components.parallel_draft import (
    _draft_accepts_param,
    _supports_compact_logits,
)
from hyperflare_recipes.recipes.mimo_v2 import dflash
from hyperflare_recipes.recipes.mimo_v2.decoder import PreparedDecoder


def test_decoder_factory_accepts_the_round_call():
    """The target decoder factory accepts every keyword the round passes."""
    signature = inspect.signature(PreparedDecoder.__init__)
    for keyword in ("mode", "session", "name", "workspace", "runtime",
                    "vocabulary_runtime", "coordinator"):
        assert keyword in signature.parameters, keyword
    # The round passes compact_logits only when the decoder declares support.
    assert not _supports_compact_logits(PreparedDecoder)


def test_draft_factory_accepts_the_round_call():
    """The draft factory accepts the round's positional and keyword arguments."""
    signature = inspect.signature(dflash.PreparedDraft.__init__)
    for keyword in ("runtime", "vocabulary_runtime", "coordinator", "session", "name", "workspace"):
        assert keyword in signature.parameters, keyword
    # The draft accepts no logit slice or backbone; the round only passes them
    # when the factory declares the parameter.
    assert not _draft_accepts_param(dflash.PreparedDraft, "logit_slice")
    assert not _draft_accepts_param(dflash.PreparedDraft, "backbone")


def test_context_factory_binds_the_round_collectives():
    """The context factory receives the draft context runtime at preparation."""
    forwards = dflash.DraftForwards(dflash.PreparedDecoder,
        __import__("functools").partial(dflash.PreparedContext, runtime=object(), coordinator=object()))
    signature = inspect.signature(forwards.context.func.__init__)
    for keyword in ("runtime", "coordinator", "session", "name", "workspace"):
        assert keyword in signature.parameters, keyword


def test_owner_surface_supports_packed_verification():
    """The speculative preparation accepts the owner call the bootstrap issues."""
    signature = inspect.signature(dflash.SpeculativePreparation.__init__)
    for parameter in ("weights", "canonical", "pool", "requests", "inputs", "scratch",
                      "completion", "frame", "sequence", "session", "workspace", "runtime",
                      "vocabulary_runtime", "context_runtime", "coordinator"):
        assert parameter in signature.parameters, parameter
    # The round checks vocabulary-parallel sampling on the owner.
    assert not getattr(dflash.SpeculativePreparation, "vocabulary_parallel_sampling", False)


def test_verification_metadata_binds_the_widest_request_span():
    """Packed verification metadata carries the widest per-request token width."""
    from hyperflare_recipes.components.paged_batch import Metadata

    metadata = Metadata.allocate(8, 2, 4, "cpu", samples=4, max_query_tokens=3)
    assert metadata.max_query_tokens == 3 and metadata.sample_indices.numel() == 4
