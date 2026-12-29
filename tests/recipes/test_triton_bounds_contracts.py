# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU contract and offline SM120 PTX compilation tests for qwen38 and step5 Triton index bounds."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from hyperflare_recipes.recipes.qwen38.decoder_state import _metadata
from hyperflare_recipes.recipes.qwen38.speculative_state import _verification_metadata
from hyperflare_recipes.recipes.step5 import compression as step5_compression


class _GridProxy:
    def __init__(self, record):
        self._record = record

    def __getitem__(self, grid):
        def _launch(*args, **kwargs):
            self._record.append((grid, args, kwargs))

        return _launch


def _step5_metadata(
    *,
    tokens: int = 12,
    rows: int = 3,
    pages: int = 64,
    requests_len: int | None = None,
    positions_len: int | None = None,
):
    return SimpleNamespace(
        requests=torch.zeros(tokens if requests_len is None else requests_len, dtype=torch.int64),
        positions=torch.full((tokens if positions_len is None else positions_len,), -1, dtype=torch.int64),
        starts=torch.zeros(rows, dtype=torch.int64),
        query_start_loc=torch.zeros(rows + 1, dtype=torch.int32),
        state_rows=torch.ones(rows, dtype=torch.int64),
        page_table=torch.full((rows, pages), -1, dtype=torch.int32),
    )


def test_step5_compress_passes_explicit_bounds_and_validates_host_shapes(monkeypatch):
    launches = []
    monkeypatch.setattr(torch.library, "wrap_triton", lambda _fn: _GridProxy(launches))

    key = torch.zeros((12, 256), dtype=torch.bfloat16)
    gate = torch.zeros((12, 256), dtype=torch.bfloat16)
    history_key = torch.zeros((5, 8, 1, 256), dtype=torch.bfloat16)
    history_gate = torch.zeros((5, 8, 1, 256), dtype=torch.bfloat16)
    metadata = _step5_metadata(tokens=12, rows=3, pages=64)
    output = torch.zeros((16, 16, 256), dtype=torch.float8_e4m3fn)

    step5_compression.compress(key, gate, history_key, history_gate, metadata, output)
    assert len(launches) == 1
    grid, args, kwargs = launches[0]
    assert grid == (12,)
    # Trailing constexpr bounds: (KS, ZS, HS, PS, NUM_REQUESTS, NUM_TOKENS, NUM_HISTORY_ROWS, NUM_PAGES, NUM_OUTPUT_PAGES).
    assert args[-9:] == (256, 256, 2048, 64, 3, 12, 5, 64, 16)
    assert kwargs["num_warps"] == 8
    assert kwargs["enable_fp_fusion"] is False

    # Zero-token invocation exits cleanly without launching.
    launches.clear()
    empty = torch.zeros((0, 256), dtype=torch.bfloat16)
    step5_compression.compress(empty, empty, history_key, history_gate, _step5_metadata(tokens=0), output)
    assert launches == []

    # Host validation rejects mismatched key/gate, history shapes/strides, and short metadata.
    with pytest.raises(ValueError, match="matching key and gate"):
        step5_compression.compress(key[:8], gate, history_key, history_gate, metadata, output)
    with pytest.raises(ValueError, match="matching history_key and history_gate"):
        step5_compression.compress(key, gate, history_key[:4], history_gate, metadata, output)
    with pytest.raises(ValueError, match="matching history_key and history_gate"):
        strided_history_gate = torch.zeros((5, 8, 2, 256), dtype=torch.bfloat16)[:, :, :1, :]
        step5_compression.compress(key, gate, history_key, strided_history_gate, metadata, output)
    with pytest.raises(ValueError, match="must cover every token"):
        step5_compression.compress(key, gate, history_key, history_gate, _step5_metadata(tokens=12, requests_len=8), output)
    with pytest.raises(ValueError, match="must cover every token"):
        step5_compression.compress(key, gate, history_key, history_gate, _step5_metadata(tokens=12, positions_len=8), output)


@pytest.mark.parametrize("prefill", [True, False])
def test_qwen38_decoder_metadata_offline_sm120_ptx(prefill):
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("offline PTX compilation requires the Triton compiler backend")
    signature = {
        "Slots": "*i32",
        "Live": "*i32",
        "Lengths": "*i32",
        "Pending": "*i64",
        "Positions": "*i64",
        "Active": "*i32",
        "Delta": "*i64",
        "Tokens": "*i64",
        "InputRope": "*i64",
        "Cu": "*i32",
        "ConvSlots": "*i64",
        "Fresh": "*i1",
        "StateIndices": "*i64",
        "Initial": "*i64",
        "Final": "*i64",
        "Checkpoint": "*i64",
        "Offset": "*i32",
        "NumSeqs": "*i32",
        "NumTokens": "*i32",
        "RequestIds": "*i64",
        "QueryPositions": "*i64",
        "Rope": "*i64",
        "SequenceLengths": "*i32",
        "SlotMapping": "*i64",
        "PhysicalPages": "*i32",
        "PackedPages": "*i32",
        "IsPrefilling": "*i1",
        "StateRows": "*i64",
        "RawSlots": "*i64",
    }
    constexprs = {
        "ROWS": 1 if prefill else 4,
        "TOKENS": 128 if prefill else 4,
        "PAGES": 4,
        "DELTA_STRIDE": 1,
        "PREFILL": prefill,
        "BLOCK": 128,
        "SLOTS": 4,
        "HAS_INPUT_ROPE": prefill,
    }
    compiled = triton.compiler.compile(
        ASTSource(fn=_metadata, signature=signature, constexprs=constexprs),
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": 4},
    )
    assert ".entry _metadata" in compiled.asm["ptx"]


@pytest.mark.parametrize("limited", [False, True])
def test_qwen38_verification_metadata_offline_sm120_ptx(limited):
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("offline PTX compilation requires the Triton compiler backend")
    signature = {
        "Slots": "*i32",
        "Live": "*i32",
        "Active": "*i32",
        "Positions": "*i64",
        "Pending": "*i64",
        "Candidates": "*i64",
        "PreviousAccepted": "*i32",
        "Delta": "*i64",
        "Tokens": "*i64",
        "Cu": "*i32",
        "ConvSlots": "*i64",
        "Fresh": "*i1",
        "StateIndices": "*i64",
        "Accepted": "*i32",
        "NumSeqs": "*i32",
        "NumTokens": "*i32",
        "RequestIds": "*i64",
        "QueryPositions": "*i64",
        "Rope": "*i64",
        "SequenceLengths": "*i32",
        "SlotMapping": "*i64",
        "PhysicalPages": "*i32",
        "PackedPages": "*i32",
        "Limits": "*i32",
        "StateRows": "*i64",
        "RawSlots": "*i64",
    }
    constexprs = {
        "LIMITED": limited,
        "ROWS": 4,
        "ROWS_P2": 4,
        "WIDTH": 8,
        "TOKENS": 32,
        "CANDIDATE_STRIDE": 8,
        "PAGES": 4,
        "DELTA_STRIDE": 1,
        "BLOCK": 128,
        "SLOTS": 4,
    }
    compiled = triton.compiler.compile(
        ASTSource(fn=_verification_metadata, signature=signature, constexprs=constexprs),
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": 4},
    )
    assert ".entry _verification_metadata" in compiled.asm["ptx"]


@pytest.mark.parametrize("output_type", ["*fp8e4nv", "*bf16"])
def test_step5_compress_offline_sm120_ptx(output_type):
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("offline PTX compilation requires the Triton compiler backend")
    signature = {
        "K": "*bf16",
        "Z": "*bf16",
        "HistoryK": "*bf16",
        "HistoryZ": "*bf16",
        "Requests": "*i64",
        "Positions": "*i64",
        "Starts": "*i64",
        "Begins": "*i32",
        "Rows": "*i64",
        "Pages": "*i32",
        "Output": output_type,
    }
    constexprs = {
        "KS": 256,
        "ZS": 256,
        "HS": 2048,
        "PS": 64,
        "NUM_REQUESTS": 4,
        "NUM_TOKENS": 32,
        "NUM_HISTORY_ROWS": 3,
        "NUM_PAGES": 64,
        "NUM_OUTPUT_PAGES": 64,
    }
    compiled = triton.compiler.compile(
        ASTSource(fn=step5_compression._compress, signature=signature, constexprs=constexprs),
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": 8, "enable_fp_fusion": False},
    )
    assert ".entry _compress" in compiled.asm["ptx"]
