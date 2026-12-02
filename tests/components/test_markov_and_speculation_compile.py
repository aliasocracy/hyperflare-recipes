# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for Markov draft broadcast import and compiled speculative logprob gating."""

import torch

from hyperflare_recipes.components import collectives, markov_sampling
from hyperflare_recipes.components.speculation import PreparedSpeculativeStateCommit


def test_prepared_draft_token_broadcast_imports_recipes_collectives(monkeypatch):
    captured = {}

    class _FakeBroadcast:
        def __init__(self, tensors, *, runtime, session, coordinator, name):
            captured["tensors"] = tensors
            captured["kwargs"] = {
                "runtime": runtime,
                "session": session,
                "coordinator": coordinator,
                "name": name,
            }

        def functional(self, *, session):
            captured["functional_session"] = session
            return lambda payload: payload

    monkeypatch.setattr(collectives, "PreparedBroadcast", _FakeBroadcast)

    tokens = torch.zeros((2, 4), dtype=torch.int64)
    valid = torch.zeros((2, 4), dtype=torch.bool)
    sampled = torch.zeros((2, 4), dtype=torch.float32)
    broadcast = markov_sampling.PreparedDraftTokenBroadcast(
        tokens,
        valid,
        sampled,
        runtime="rt",
        session="sess",
        coordinator="coord",
        name="draft.broadcast",
    )
    assert broadcast.broadcast is not None
    assert captured["tensors"] == (tokens, valid)
    assert captured["kwargs"] == {
        "runtime": "rt",
        "session": "sess",
        "coordinator": "coord",
        "name": "draft.broadcast",
    }
    assert captured["functional_session"] == "sess"


def test_speculative_logprobs_requested_traces_under_fullgraph_compile():
    commit = object.__new__(PreparedSpeculativeStateCommit)
    commit.requested = torch.zeros((4,), dtype=torch.int32)

    slots = torch.tensor([0, 1], dtype=torch.int32)
    live_rows = torch.tensor([2], dtype=torch.int32)

    # Eager execution with no requested logprobs returns False.
    assert commit._logprobs_requested(slots, live_rows) is False

    # Under torch.compile(fullgraph=True), Dynamo must not hit is_current_stream_capturing()
    # and must trace the capture branch unconditionally (returning True).
    @torch.compile(fullgraph=True, backend="eager")
    def compiled_branch(s, lr):
        return s + 1 if commit._logprobs_requested(s, lr) else s

    assert torch.equal(compiled_branch(slots, live_rows), slots + 1)

    # When requested is None, both eager and compiled paths skip logprobs.
    commit.requested = None
    assert commit._logprobs_requested(slots, live_rows) is False
    assert torch.equal(compiled_branch(slots, live_rows), slots)
