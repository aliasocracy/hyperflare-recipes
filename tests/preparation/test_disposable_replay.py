# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the shared export-disposable zeroing replay check."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from qualify.disposable_replay import (
    DisposableReplayError,
    check_disposable_zeroing_replay,
    collect_disposable_ranges,
    split_ranges_at_allocation_boundaries,
    zero_disposable_ranges,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _run_cuda_snippet(code: str) -> None:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}:{existing}" if existing else str(REPO_ROOT)
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


class _PoolStub:
    def __init__(self, pool_id: tuple[int, int]):
        self.id = pool_id


class _StorageStub:
    def __init__(
        self,
        *,
        device: int = 0,
        dynamic_regions=(),
        graph_pool_id=(0, 10),
        cublas_pool_id=(0, 11),
        warmup_pool_id=(0, 12),
        unused=(),
    ):
        self.device = device
        self.dynamic_regions = tuple(dynamic_regions)
        self.graph_pool = _PoolStub(graph_pool_id)
        self._cublas_workspace_pool = (
            None if cublas_pool_id is None else _PoolStub(cublas_pool_id)
        )
        self._warmup_pool = (
            None if warmup_pool_id is None else _PoolStub(warmup_pool_id)
        )
        self._unused = tuple(unused)

    def unused_ranges(self, *, snapshot=None):
        return self._unused


def test_collect_disposable_ranges_excludes_dynamic_and_includes_pools_and_unused():
    dynamic = SimpleNamespace(address=0x5000, extent=0x1000)
    storage = _StorageStub(
        device=0,
        dynamic_regions=(dynamic,),
        graph_pool_id=(0, 10),
        cublas_pool_id=(0, 11),
        warmup_pool_id=(0, 12),
        unused=((0x9000, 0x9400), (0xA000, 0xA000)),
    )
    prepared = SimpleNamespace(
        export_zero_ranges=(
            (0x1000, 0x200),
            (0x1000, 0x200),
            (0x2000, 0),
            (0x5200, 0x100),
        )
    )
    snapshot = [
        {
            "device": 0,
            "segment_pool_id": (0, 10),
            "address": 0x6000,
            "total_size": 0x800,
        },
        {
            "device": 0,
            "segment_pool_id": (0, 11),
            "address": 0x7000,
            "total_size": 0x400,
        },
        {
            "device": 0,
            "segment_pool_id": (0, 12),
            "address": 0x8000,
            "total_size": 0x400,
        },
        {
            "device": 1,
            "segment_pool_id": (0, 10),
            "address": 0xB000,
            "total_size": 0x400,
        },
        {
            "device": 0,
            "segment_pool_id": (0, 99),
            "address": 0xC000,
            "total_size": 0x400,
        },
    ]

    ranges = collect_disposable_ranges(prepared, storage=storage, snapshot=snapshot)
    assert ranges == (
        (0x1000, 0x200),
        (0x6000, 0x800),
        (0x7000, 0x400),
        (0x8000, 0x400),
        (0x9000, 0x400),
    )

    no_pools = collect_disposable_ranges(
        prepared,
        storage=storage,
        include_pools=False,
        include_unused=False,
        snapshot=snapshot,
    )
    assert no_pools == ((0x1000, 0x200),)

    with pytest.raises(ValueError, match="nonnegative"):
        collect_disposable_ranges(SimpleNamespace(export_zero_ranges=((0x1000, -4),)))
    with pytest.raises(ValueError, match="positive address"):
        collect_disposable_ranges(SimpleNamespace(export_zero_ranges=((0, 16),)))
    with pytest.raises(TypeError, match="integers"):
        collect_disposable_ranges(SimpleNamespace(export_zero_ranges=((True, 16),)))


def test_split_ranges_at_allocation_boundaries_never_merges_across_allocations():
    allocations = [
        (0x1000, 0x1000),
        (0x2000, 0x1000),
        (0x5000, 0x2000),
    ]

    def query(addr: int) -> tuple[int, int]:
        for base, size in allocations:
            if base <= addr < base + size:
                return base, size
        raise ValueError(f"unmapped {addr:#x}")

    split = split_ranges_at_allocation_boundaries(
        [
            (0x1800, 0x1000),
            (0x1000, 0x900),
            (0x5100, 0x200),
            (0x5200, 0x300),
        ],
        query_allocation=query,
    )
    assert split == (
        (0x1000, 0x1000),
        (0x2000, 0x800),
        (0x5100, 0x400),
    )

    with pytest.raises(ValueError, match="unmapped"):
        split_ranges_at_allocation_boundaries([(0x9000, 64)], query_allocation=query)

    with pytest.raises(ValueError, match="invalid range"):
        split_ranges_at_allocation_boundaries(
            [(0x1000, 64)], query_allocation=lambda _: (0x2000, 64)
        )


def test_check_disposable_zeroing_replay_order_and_step_input_restore():
    events: list[tuple[str, object]] = []
    step_input = torch.tensor([7, 11], dtype=torch.int32)
    scratch = torch.full((4,), 99, dtype=torch.int32)
    output = torch.full((2,), 55, dtype=torch.int32)
    state_pool = torch.tensor([[1, 2], [3, 4], [999, 999]], dtype=torch.int32)
    memory_capacity = torch.tensor([2, 1], dtype=torch.int32)

    backing_by_addr = {
        step_input.data_ptr(): step_input,
        scratch.data_ptr(): scratch,
        output.data_ptr(): output,
    }

    def query(addr: int) -> tuple[int, int]:
        t = backing_by_addr[addr]
        return t.data_ptr(), t.nbytes

    def fake_memset(addr: int, fill_byte: int, size: int) -> None:
        t = backing_by_addr[addr]
        assert size == t.nbytes
        t.view(torch.uint8).fill_(fill_byte)
        events.append(("memset", addr))

    class _CleanGraph:
        def __init__(self, name: str, scale: int):
            self.name = name
            self.scale = scale

        def replay(self):
            events.append(("replay", self.name))
            scratch[:2].copy_(step_input * self.scale)
            output.copy_(scratch[:2] + state_pool[0])
            state_pool[0].add_(10)

    prepared = SimpleNamespace(
        serving_graphs={
            "prefill64": _CleanGraph("prefill64", 2),
            "decode1": _CleanGraph("decode1", 3),
        },
        signatures={
            "prefill64": SimpleNamespace(kind="prefill", inputs=("token_ids",)),
            "decode1": SimpleNamespace(kind="decode", inputs=("token_ids",)),
        },
        buffers={
            "token_ids": step_input,
            "completion_records": output,
            "state_pool": state_pool,
            "memory_capacity": memory_capacity,
        },
        export_zero_ranges=(
            (step_input.data_ptr(), step_input.nbytes),
            (scratch.data_ptr(), scratch.nbytes),
            (output.data_ptr(), output.nbytes),
        ),
        device=None,
    )

    report = check_disposable_zeroing_replay(
        prepared,
        query_allocation=query,
        memset_fn=fake_memset,
    )
    assert [g.name for g in report.graphs] == ["prefill64", "decode1"]
    assert all(
        g.checked_outputs == ("completion_records", "memory_capacity", "state_pool")
        for g in report.graphs
    )
    assert report.disposable_ranges == 3
    assert report.cleared_ranges_per_graph == 3
    assert (
        report.cleared_bytes_per_graph
        == step_input.nbytes + scratch.nbytes + output.nbytes
    )
    replay_indices = [i for i, ev in enumerate(events) if ev[0] == "replay"]
    memset_indices = [i for i, ev in enumerate(events) if ev[0] == "memset"]
    assert len(replay_indices) == 4
    assert len(memset_indices) == 6
    assert replay_indices[0] < memset_indices[0] < replay_indices[1]
    assert replay_indices[2] < memset_indices[3] < replay_indices[3]
    assert state_pool[2].tolist() == [999, 999]


def test_check_disposable_zeroing_replay_catches_stale_scratch_dependency():
    step_input = torch.tensor([5, 6], dtype=torch.int32)
    scratch = torch.tensor([42, 43], dtype=torch.int32)
    output = torch.zeros((2,), dtype=torch.int32)

    backing_by_addr = {
        scratch.data_ptr(): scratch,
        output.data_ptr(): output,
    }

    def query(addr: int) -> tuple[int, int]:
        t = backing_by_addr[addr]
        return t.data_ptr(), t.nbytes

    def fake_memset(addr: int, fill_byte: int, size: int) -> None:
        backing_by_addr[addr].view(torch.uint8).fill_(fill_byte)

    class _BuggyGraph:
        def replay(self):
            output.copy_(step_input + scratch)

    prepared = SimpleNamespace(
        serving_graphs={"decode1": _BuggyGraph()},
        signatures={"decode1": SimpleNamespace(kind="decode", inputs=("token_ids",))},
        buffers={"token_ids": step_input, "logits": output},
        export_zero_ranges=(
            (scratch.data_ptr(), scratch.nbytes),
            (output.data_ptr(), output.nbytes),
        ),
        device=None,
    )

    with pytest.raises(DisposableReplayError, match="decode1.*logits.*diverged"):
        check_disposable_zeroing_replay(
            prepared,
            query_allocation=query,
            memset_fn=fake_memset,
        )


def test_default_output_reader_catches_persistent_state_divergence_and_clamps_device_region():
    step_input = torch.tensor([2, 3], dtype=torch.int32)
    scratch = torch.tensor([10, 20], dtype=torch.int32)
    # 4 rows virtual extent (32 bytes), only first 2 rows (16 bytes) physically mapped.
    kv_state = torch.tensor([[1, 2], [3, 4], [900, 901], [902, 903]], dtype=torch.int32)
    region = SimpleNamespace(address=kv_state.data_ptr(), nbytes=16, extent=32)
    storage = _StorageStub(device=0, dynamic_regions=(region,))

    backing_by_addr = {scratch.data_ptr(): scratch}

    def query(addr: int) -> tuple[int, int]:
        t = backing_by_addr[addr]
        return t.data_ptr(), t.nbytes

    def fake_memset(addr: int, fill_byte: int, size: int) -> None:
        backing_by_addr[addr].view(torch.uint8).fill_(fill_byte)

    class _StateBugGraph:
        def replay(self):
            # Bug: writes stale disposable scratch into persistent kv_state row 0 (mapped prefix).
            kv_state[0].copy_(step_input + scratch)

    prepared = SimpleNamespace(
        serving_graphs={"prefill64": _StateBugGraph()},
        signatures={
            "prefill64": SimpleNamespace(kind="prefill", inputs=("token_ids",))
        },
        buffers={"token_ids": step_input, "kv_state": kv_state},
        export_zero_ranges=((scratch.data_ptr(), scratch.nbytes),),
        device=None,
    )

    with pytest.raises(DisposableReplayError, match="prefill64.*kv_state.*diverged"):
        check_disposable_zeroing_replay(
            prepared,
            storage=storage,
            include_pools=False,
            include_unused=False,
            query_allocation=query,
            memset_fn=fake_memset,
        )
    # Unmapped tail rows 2..3 were never read or overwritten by restore.
    assert kv_state[2:].tolist() == [[900, 901], [902, 903]]


def test_check_disposable_zeroing_replay_rejects_empty_or_unknown_graphs():
    with pytest.raises(ValueError, match="empty"):
        check_disposable_zeroing_replay(
            SimpleNamespace(serving_graphs={}), memset_fn=lambda *_: None
        )

    prepared = SimpleNamespace(
        serving_graphs={"decode1": SimpleNamespace(replay=lambda: None)},
        export_zero_ranges=(),
        buffers={},
        signatures={},
    )
    with pytest.raises(KeyError, match="missing_graph"):
        check_disposable_zeroing_replay(
            prepared, graph_names=("missing_graph",), memset_fn=lambda *_: None
        )
    with pytest.raises(ValueError, match="fill_byte"):
        zero_disposable_ranges([], fill_byte=256, memset_fn=lambda *_: None)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires explicit CUDA test opt-in (FLARE_RUN_CUDA_TESTS=1)",
)
def test_cuda_zero_disposable_ranges_clears_core_storage_pools_and_adjacent_allocations():
    _run_cuda_snippet(
        """
from types import SimpleNamespace
import torch
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.persistent import persistent_empty
from qualify.disposable_replay import collect_disposable_ranges, zero_disposable_ranges

device = torch.device("cuda:0")
torch.cuda.set_device(device)
storage = CoreStorage(device=0)
try:
    with storage:
        keep = persistent_empty((4096,), torch.uint8, device)
        keep.fill_(0x33)
        disposable_persistent = persistent_empty((4096,), torch.uint8, device)
        disposable_persistent.fill_(0x77)
        host_region = storage.host_allocate("disposable_host", (4096,), torch.uint8)
        host_region.host_view.fill_(0x66)
        with torch.cuda.use_mem_pool(storage.graph_pool):
            pool_tensor = torch.full((4096,), 0x55, dtype=torch.uint8, device=device)
        extra_a = torch.full((4096,), 0x44, dtype=torch.uint8, device=device)
        extra_b = torch.full((4096,), 0x22, dtype=torch.uint8, device=device)
        torch.cuda.synchronize(device)

        prepared = SimpleNamespace(
            export_zero_ranges=(
                (disposable_persistent.data_ptr(), disposable_persistent.nbytes),
                (host_region.address, host_region.extent),
                (extra_a.data_ptr(), extra_a.nbytes),
                (extra_b.data_ptr(), extra_b.nbytes),
            )
        )
        ranges = collect_disposable_ranges(prepared, storage=storage)
        summary = zero_disposable_ranges(ranges, device=device)
        assert summary.cleared_ranges >= 4
        assert summary.cleared_bytes >= 5 * 4096
        assert int(disposable_persistent.sum().item()) == 0
        assert int(host_region.host_view.sum().item()) == 0
        assert int(pool_tensor.sum().item()) == 0
        assert int(extra_a.sum().item()) == 0
        assert int(extra_b.sum().item()) == 0
        assert torch.all(keep == 0x33)
finally:
    storage.close()
"""
    )


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires explicit CUDA test opt-in (FLARE_RUN_CUDA_TESTS=1)",
)
def test_cuda_check_disposable_zeroing_replay_passes_clean_catalog_and_catches_buggy_graph():
    _run_cuda_snippet(
        """
from types import SimpleNamespace
import torch
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.persistent import persistent_empty
from qualify.disposable_replay import DisposableReplayError, check_disposable_zeroing_replay

device = torch.device("cuda:0")
torch.cuda.set_device(device)
storage = CoreStorage(device=0)
try:
    with storage:
        weight = persistent_empty((64,), torch.float32, device)
        weight.fill_(2.5)
        token_input = persistent_empty((64,), torch.float32, device)
        token_input.copy_(torch.arange(64, dtype=torch.float32, device=device))
        scratch = persistent_empty((64,), torch.float32, device)
        logits = persistent_empty((64,), torch.float32, device)

        stream = torch.cuda.Stream(device=device)

        def capture(fn):
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream), torch.cuda.use_mem_pool(storage.graph_pool):
                fn()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=storage.graph_pool, stream=stream):
                fn()
            return graph

        def clean_prefill():
            tmp = token_input * weight
            scratch.copy_(tmp)
            logits.copy_(scratch + 1.0)

        def clean_decode():
            scratch.copy_(token_input + weight)
            logits.copy_(scratch * 3.0)

        def buggy_decode():
            logits.copy_(token_input + scratch)

        g_prefill = capture(clean_prefill)
        g_decode = capture(clean_decode)
        g_buggy = capture(buggy_decode)
        try:
            scratch.fill_(13.0)
            logits.fill_(-9.0)
            torch.cuda.synchronize(device)

            clean_prepared = SimpleNamespace(
                serving_graphs={"prefill64": g_prefill, "decode1": g_decode},
                signatures={
                    "prefill64": SimpleNamespace(kind="prefill", inputs=("token_ids",)),
                    "decode1": SimpleNamespace(kind="decode", inputs=("token_ids",)),
                },
                buffers={"token_ids": token_input, "logits": logits},
                export_zero_ranges=(
                    (token_input.data_ptr(), token_input.nbytes),
                    (scratch.data_ptr(), scratch.nbytes),
                    (logits.data_ptr(), logits.nbytes),
                ),
                device=device,
            )
            report = check_disposable_zeroing_replay(clean_prepared, storage=storage)
            assert [g.name for g in report.graphs] == ["prefill64", "decode1"]
            assert report.cleared_bytes_per_graph >= scratch.nbytes + logits.nbytes
            assert all(g.checked_outputs == ("logits",) for g in report.graphs)

            scratch.fill_(13.0)
            torch.cuda.synchronize(device)
            buggy_prepared = SimpleNamespace(
                serving_graphs={"decode1": g_buggy},
                signatures={"decode1": SimpleNamespace(kind="decode", inputs=("token_ids",))},
                buffers={"token_ids": token_input, "logits": logits},
                export_zero_ranges=(
                    (token_input.data_ptr(), token_input.nbytes),
                    (scratch.data_ptr(), scratch.nbytes),
                    (logits.data_ptr(), logits.nbytes),
                ),
                device=device,
            )
            try:
                check_disposable_zeroing_replay(buggy_prepared, storage=storage)
            except DisposableReplayError as exc:
                assert "decode1" in str(exc) and "logits" in str(exc)
            else:
                raise AssertionError("buggy graph relying on disposable scratch was not caught")
        finally:
            torch.cuda.synchronize(device)
            g_prefill.reset()
            g_decode.reset()
            g_buggy.reset()
finally:
    storage.close()
"""
    )
