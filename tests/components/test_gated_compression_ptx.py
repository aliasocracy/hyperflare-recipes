# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline SM120 PTX and host contract tests for gated_compression._pool and _commit."""

import os
from types import SimpleNamespace

import pytest
import torch
import triton.compiler
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from hyperflare_recipes.components import gated_compression
from hyperflare_recipes.components.gated_compression import _commit, _pool


class _GridProxy:
    def __init__(self, launches):
        self._launches = launches

    def __getitem__(self, grid):
        def _launch(*args, **kwargs):
            self._launches.append((grid, args, kwargs))

        return _launch


def test_commit_sm120_ptx_emits_evict_first():
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("offline PTX compilation is unavailable under TRITON_INTERPRET=1")

    signature = {
        "Values": "*bf16",
        "Scores": "*bf16",
        "StateValues": "*bf16",
        "StateScores": "*bf16",
        "Starts": "*i32",
        "Begins": "*i32",
        "Counts": "*i32",
        "StateRows": "*i32",
    }
    constexprs = {
        "SS": 1024 * 1536,
        "TS": 1536,
        "WIDTH": 1536,
        "EXTENT": 1024,
        "BLOCK": 256,
        "NUM_TOKENS": 128,
        "NUM_STATE_ROWS": 8,
    }
    compiled = triton.compiler.compile(
        ASTSource(fn=_commit, signature=signature, constexprs=constexprs),
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": 4},
    )
    ptx = compiled.asm["ptx"]
    evict_loads = [line for line in ptx.splitlines() if "ld.global" in line and "evict_first" in line]
    evict_stores = [line for line in ptx.splitlines() if "st.global" in line and "evict_first" in line]
    assert len(evict_loads) >= 2, f"expected >=2 evict_first ld.global in _commit PTX, got {len(evict_loads)}"
    assert len(evict_stores) >= 2, f"expected >=2 evict_first st.global in _commit PTX, got {len(evict_stores)}"


@pytest.mark.parametrize(("ratio", "head", "overlap"), [(4, 128, True), (128, 512, False)])
def test_pool_sm120_ptx_compiles_with_explicit_bounds(ratio, head, overlap):
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("offline PTX compilation is unavailable under TRITON_INTERPRET=1")

    extent = ratio * (2 if overlap else 1)
    width = head * (2 if overlap else 1)
    signature = {
        "Values": "*fp32",
        "Scores": "*fp32",
        "Ape": "*fp32",
        "StateValues": "*fp32",
        "StateScores": "*fp32",
        "Requests": "*i64",
        "Positions": "*i64",
        "Starts": "*i64",
        "Begins": "*i32",
        "StateRows": "*i64",
        "Output": "*bf16",
    }
    constexprs = {
        "SS": extent * width,
        "TS": width,
        "HEAD": head,
        "RATIO": ratio,
        "OVERLAP": overlap,
        "BLOCK": 32,
        "NUM_REQUESTS": 4,
        "NUM_TOKENS": 32,
        "NUM_STATE_ROWS": 6,
    }
    compiled = triton.compiler.compile(
        ASTSource(fn=_pool, signature=signature, constexprs=constexprs),
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": 4, "enable_fp_fusion": False},
    )
    assert ".entry _pool" in compiled.asm["ptx"]


def test_pool_and_commit_gated_forward_bounds_and_validate_host_shapes(monkeypatch):
    launches = []
    monkeypatch.setattr(torch.library, "wrap_triton", lambda _fn: _GridProxy(launches))

    values = torch.zeros((16, 256), dtype=torch.float32)
    scores = torch.zeros((16, 256), dtype=torch.float32)
    ape = torch.zeros((4, 256), dtype=torch.float32)
    state_values = torch.zeros((5, 8, 256), dtype=torch.float32)
    state_scores = torch.zeros((5, 8, 256), dtype=torch.float32)
    output = torch.zeros((16, 128), dtype=torch.bfloat16)
    metadata = SimpleNamespace(
        requests=torch.zeros(16, dtype=torch.int64),
        positions=torch.full((16,), -1, dtype=torch.int64),
        starts=torch.zeros(3, dtype=torch.int64),
        query_start_loc=torch.zeros(4, dtype=torch.int32),
        state_rows=torch.ones(3, dtype=torch.int64),
    )

    gated_compression.pool_gated(values, scores, ape, state_values, state_scores, metadata, output, ratio=4)
    assert len(launches) == 1
    grid, args, kwargs = launches[0]
    assert grid == (16, 4)
    assert args[-9:] == (2048, 256, 128, 4, True, 32, 3, 16, 5)
    assert kwargs["enable_fp_fusion"] is False

    launches.clear()
    counts = torch.tensor([2, 3, 1], dtype=torch.int32)
    gated_compression.commit_gated(values, scores, state_values, state_scores, metadata, counts)
    assert len(launches) == 1
    grid, args, _ = launches[0]
    assert grid == (3, 8, 1)
    assert args[-7:] == (2048, 256, 256, 8, 256, 16, 5)

    with pytest.raises(ValueError, match="matching values and scores"):
        gated_compression.pool_gated(values[:8], scores, ape, state_values, state_scores, metadata, output[:8], ratio=4)
    with pytest.raises(ValueError, match="must match token count"):
        gated_compression.pool_gated(values, scores, ape, state_values, state_scores, metadata, output[:8], ratio=4)
    with pytest.raises(ValueError, match="must cover every token"):
        bad_meta = SimpleNamespace(**{**metadata.__dict__, "requests": torch.zeros(8, dtype=torch.int64)})
        gated_compression.pool_gated(values, scores, ape, state_values, state_scores, bad_meta, output, ratio=4)
    with pytest.raises(ValueError, match="must cover every counted request"):
        gated_compression.commit_gated(values, scores, state_values, state_scores, metadata, torch.zeros(4, dtype=torch.int32))
