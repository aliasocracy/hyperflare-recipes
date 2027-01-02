# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU device-scoping, rollback, and fail-closed IPC teardown tests for SharedColumnReads."""

from __future__ import annotations

from contextlib import contextmanager

import pytest
import torch
import torch.distributed as dist

from hyperflare_recipes.components.weights import SharedColumnReads


class _FakePeerStorage:
    def __init__(self, *, current_device: int = 0, expose_get_device: bool = True):
        self.current_device = current_device
        self.set_device_calls: list[int] = []
        self.malloc_calls: list[tuple[int, int]] = []
        self.get_handle_calls: list[tuple[int, int]] = []
        self.open_calls: list[tuple[bytes, int]] = []
        self.close_calls: list[tuple[int, int]] = []
        self.free_calls: list[tuple[int, int]] = []
        self.fail_get_handle: bool = False
        self.fail_open_handles: dict[bytes, int] = {}
        self.fail_open_keyboard_interrupt: bytes | None = None
        self.fail_close_ptrs: dict[int, int] = {}
        self.fail_free_times: int = 0
        self.fail_set_device_times: int = 0
        self.fail_set_device_targets: dict[int, int] = {}
        self._next_local_ptr = 0x1000
        self._open_map: dict[bytes, int] = {
            b"h1": 0x2000,
            b"h2": 0x3000,
            b"h3": 0x4000,
        }
        if not expose_get_device:
            self.cudaGetDevice = None  # type: ignore[assignment]

    def cudaGetDevice(self) -> int:
        return self.current_device

    def cudaSetDevice(self, idx: int) -> None:
        self.set_device_calls.append(idx)
        if self.fail_set_device_times > 0:
            self.fail_set_device_times -= 1
            raise RuntimeError(f"cudaSetDevice({idx}) boom")
        remaining = self.fail_set_device_targets.get(idx, 0)
        if remaining > 0:
            self.fail_set_device_targets[idx] = remaining - 1
            raise RuntimeError(f"cudaSetDevice({idx}) restore boom")
        self.current_device = idx

    def cudaMalloc(self, nbytes: int) -> int:
        ptr = self._next_local_ptr
        self._next_local_ptr += 0x1000
        self.malloc_calls.append((nbytes, self.current_device))
        return ptr

    def cudaIpcGetMemHandleBytes(self, ptr: int) -> bytes:
        self.get_handle_calls.append((ptr, self.current_device))
        if self.fail_get_handle:
            raise RuntimeError("cudaIpcGetMemHandleBytes boom")
        return b"h0"

    def cudaIpcOpenMemHandleBytes(self, handle: bytes) -> int:
        self.open_calls.append((handle, self.current_device))
        if self.fail_open_keyboard_interrupt == handle:
            raise KeyboardInterrupt()
        remaining = self.fail_open_handles.get(handle, 0)
        if remaining > 0:
            self.fail_open_handles[handle] = remaining - 1
            raise RuntimeError(f"cudaIpcOpenMemHandleBytes({handle!r}) boom")
        return self._open_map[handle]

    def cudaIpcCloseMemHandle(self, ptr: int) -> None:
        self.close_calls.append((ptr, self.current_device))
        remaining = self.fail_close_ptrs.get(ptr, 0)
        if remaining > 0:
            self.fail_close_ptrs[ptr] = remaining - 1
            raise RuntimeError(f"cudaIpcCloseMemHandle({ptr}) boom")

    def cudaFree(self, ptr: int) -> None:
        self.free_calls.append((ptr, self.current_device))
        if self.fail_free_times > 0:
            self.fail_free_times -= 1
            raise RuntimeError(f"cudaFree({ptr}) boom")


def _patch_dist(
    monkeypatch,
    *,
    rank: int = 0,
    world_size: int = 2,
    peer_handles: tuple[bytes | None, ...] | None = None,
    peer_statuses: list[list[bool]] | None = None,
):
    """Patch torch.distributed collectives and CUDA sync hooks for deterministic CPU unit tests."""
    gather_calls: list[object] = []
    queued_statuses = list(peer_statuses or [])
    handles_by_rank = (
        tuple(f"h{r}".encode() for r in range(world_size))
        if peer_handles is None
        else peer_handles
    )

    def _fake_all_gather_object(out_list, obj, group=None):
        gather_calls.append(obj)
        if isinstance(obj, bool):
            if queued_statuses:
                vals = queued_statuses.pop(0)
                for i, v in enumerate(vals):
                    out_list[i] = v
            else:
                for i in range(len(out_list)):
                    out_list[i] = obj if i == rank else False
            return
        # Handle exchange: rank supplies its own handle (or None on local alloc failure).
        for i in range(len(out_list)):
            out_list[i] = obj if i == rank else handles_by_rank[i]

    monkeypatch.setattr(dist, "get_rank", lambda group=None: rank)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: world_size)
    monkeypatch.setattr(dist, "all_gather_object", _fake_all_gather_object)
    monkeypatch.setattr(dist, "barrier", lambda group=None: None)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev: None)
    return gather_calls


def test_shared_column_reads_scopes_all_ipc_calls_to_target_device_and_restores_caller(monkeypatch):
    """Non-CUDA rejects, unindexed 'cuda' resolves via current_device(), and all IPC ops run on target device."""
    _patch_dist(monkeypatch, world_size=2)
    with pytest.raises(ValueError, match="CUDA device"):
        SharedColumnReads("g", _FakePeerStorage(), "cpu", 4096)

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    ipc = _FakePeerStorage(current_device=0)
    reads = SharedColumnReads("g", ipc, "cuda", 4096)

    assert reads.device == torch.device("cuda", 2)
    assert ipc.malloc_calls == [(4096, 2)]
    assert ipc.get_handle_calls == [(0x1000, 2)]
    assert ipc.open_calls == [(b"h1", 2)]
    assert ipc.current_device == 0

    reads.close()
    assert ipc.close_calls == [(0x2000, 2)]
    assert ipc.free_calls == [(0x1000, 2)]
    assert ipc.current_device == 0

    # Idempotent repeat close performs zero additional IPC calls.
    reads.close()
    assert ipc.close_calls == [(0x2000, 2)]
    assert ipc.free_calls == [(0x1000, 2)]

    # Operational guard: view() fails closed after close.
    with pytest.raises(RuntimeError, match="after close"):
        reads.view(0, 0, (4,), torch.uint8)


def test_shared_column_reads_fallback_device_scoping_without_cuda_get_or_set_device(monkeypatch):
    """Fallback device capture/restore works when peer_storage lacks cudaGetDevice or cudaSetDevice."""
    _patch_dist(monkeypatch, world_size=2)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)

    ipc = _FakePeerStorage(current_device=3, expose_get_device=False)
    reads = SharedColumnReads("g", ipc, "cuda:1", 4096)
    assert ipc.malloc_calls == [(4096, 1)]
    assert ipc.open_calls == [(b"h1", 1)]
    assert ipc.current_device == 3
    reads.close()
    assert ipc.close_calls == [(0x2000, 1)]
    assert ipc.free_calls == [(0x1000, 1)]
    assert ipc.current_device == 3

    entered: list[int] = []
    exited: list[int] = []

    @contextmanager
    def _fake_cuda_device(idx: int):
        entered.append(int(idx))
        try:
            yield
        finally:
            exited.append(int(idx))

    monkeypatch.setattr(torch.cuda, "device", _fake_cuda_device)

    class _NoSetDevicePeerStorage:
        def __init__(self):
            self.closed: list[int] = []
            self.freed: list[int] = []

        def cudaMalloc(self, _nbytes: int) -> int:
            return 0x1000

        def cudaIpcGetMemHandleBytes(self, _ptr: int) -> bytes:
            return b"h0"

        def cudaIpcOpenMemHandleBytes(self, _handle: bytes) -> int:
            return 0x2000

        def cudaIpcCloseMemHandle(self, ptr: int) -> None:
            self.closed.append(ptr)

        def cudaFree(self, ptr: int) -> None:
            self.freed.append(ptr)

    ipc_no_set = _NoSetDevicePeerStorage()
    reads_no_set = SharedColumnReads("g", ipc_no_set, "cuda:1", 4096)
    reads_no_set.close()
    assert entered == [1, 1, 1, 1] and exited == [1, 1, 1, 1]
    assert ipc_no_set.closed == [0x2000] and ipc_no_set.freed == [0x1000]


def test_shared_column_reads_close_withholds_free_on_unmap_failure_and_retries_cleanly(monkeypatch):
    """Peer or partial local unmap failure retains failed handles, withholds cudaFree, and retries without double-close."""
    statuses = [
        [False, False],  # init open-status exchange
        [False, False],  # close #1 sync
        [False, True],   # close #1 unmap (peer failed -> withhold cudaFree)
        [False, False],  # close #2 sync
        [False, False],  # close #2 unmap
        [False, False],  # close #2 free
    ]
    _patch_dist(monkeypatch, world_size=2, peer_statuses=statuses)
    ipc = _FakePeerStorage(current_device=0)
    reads = SharedColumnReads("g", ipc, "cuda:1", 4096)

    with pytest.raises(RuntimeError, match="retaining SharedColumnReads local export"):
        reads.close()
    assert ipc.close_calls == [(0x2000, 1)]
    assert ipc.free_calls == []
    with pytest.raises(RuntimeError, match="after close"):
        reads.view(0, 0, (4,), torch.uint8)

    reads.close()
    assert ipc.close_calls == [(0x2000, 1)]
    assert ipc.free_calls == [(0x1000, 1)]

    # Multi-peer partial unmap failure: 0x2000 succeeds, 0x3000 & 0x4000 fail -> secondary note attached,
    # cudaFree withheld, and retry closes only 0x3000 & 0x4000 before freeing 0x1000.
    _patch_dist(monkeypatch, world_size=4)
    ipc_multi = _FakePeerStorage(current_device=0)
    ipc_multi.fail_close_ptrs[0x3000] = 1
    ipc_multi.fail_close_ptrs[0x4000] = 1
    reads_multi = SharedColumnReads("g", ipc_multi, "cuda:1", 4096)
    ipc_multi.set_device_calls.clear()

    with pytest.raises(RuntimeError, match=f"cudaIpcCloseMemHandle\\({0x3000}\\) boom") as exc_info:
        reads_multi.close()
    assert any(f"cudaIpcCloseMemHandle({0x4000}) boom" in n for n in getattr(exc_info.value, "__notes__", ()))
    assert ipc_multi.set_device_calls == [1, 0]
    assert ipc_multi.free_calls == []

    reads_multi.close()
    assert ipc_multi.close_calls == [
        (0x2000, 1),
        (0x3000, 1),
        (0x4000, 1),
        (0x3000, 1),
        (0x4000, 1),
    ]
    assert ipc_multi.free_calls == [(0x1000, 1)]


def test_shared_column_reads_restore_and_free_errors_never_double_close_or_double_free(monkeypatch):
    """Device-restore or cudaFree failures remain retryable without double-closing or double-freeing."""
    # 1. Restore failure after succeeding cudaIpcCloseMemHandle must not double-close on retry.
    _patch_dist(monkeypatch, world_size=2)
    ipc_u = _FakePeerStorage(current_device=0)
    reads_u = SharedColumnReads("g", ipc_u, "cuda:1", 4096)
    ipc_u.fail_set_device_targets[0] = 1
    with pytest.raises(RuntimeError, match="cudaSetDevice\\(0\\) restore boom"):
        reads_u.close()
    assert ipc_u.close_calls == [(0x2000, 1)]
    assert ipc_u.free_calls == []

    reads_u.close()
    assert ipc_u.close_calls == [(0x2000, 1)]
    assert ipc_u.free_calls == [(0x1000, 1)]

    # 2. cudaFree failure retains pointer for retry and never double-closes remote handles.
    _patch_dist(monkeypatch, world_size=2)
    ipc_f = _FakePeerStorage(current_device=0)
    reads_f = SharedColumnReads("g", ipc_f, "cuda:1", 4096)
    ipc_f.fail_free_times = 1
    with pytest.raises(RuntimeError, match=f"cudaFree\\({0x1000}\\) boom"):
        reads_f.close()
    assert ipc_f.close_calls == [(0x2000, 1)]
    assert ipc_f.free_calls == [(0x1000, 1)]

    reads_f.close()
    assert ipc_f.close_calls == [(0x2000, 1)]
    assert ipc_f.free_calls == [(0x1000, 1), (0x1000, 1)]

    # 3. Restore failure after succeeding cudaFree must not double-free on retry, and retry must still drive collectives.
    gathers_fr = _patch_dist(monkeypatch, world_size=2)
    ipc_fr = _FakePeerStorage(current_device=0)
    reads_fr = SharedColumnReads("g", ipc_fr, "cuda:1", 4096)
    orig_set = ipc_fr.cudaSetDevice
    restore_count = 0

    def _fail_second_restore(idx: int) -> None:
        nonlocal restore_count
        if idx == 0:
            restore_count += 1
            if restore_count == 2:
                ipc_fr.set_device_calls.append(idx)
                raise RuntimeError("cudaSetDevice(0) free restore boom")
        orig_set(idx)

    ipc_fr.cudaSetDevice = _fail_second_restore  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="free restore boom"):
        reads_fr.close()
    assert ipc_fr.free_calls == [(0x1000, 1)]
    assert reads_fr._local_freed is True
    assert reads_fr._closed is False
    gathers_before_retry = len(gathers_fr)

    reads_fr.close()
    assert ipc_fr.free_calls == [(0x1000, 1)]
    assert len(gathers_fr) == gathers_before_retry + 3
    assert reads_fr._closed is True


def test_shared_column_reads_peer_free_failure_retries_collectives_without_double_free(monkeypatch):
    """When local cudaFree succeeds but a peer fails, retry close() still participates in all collectives without double-freeing."""
    statuses = [
        [False, False],  # init open-status exchange
        [False, False],  # close #1 sync
        [False, False],  # close #1 unmap
        [False, True],   # close #1 free (peer failed -> keep _closed=False)
        [False, False],  # close #2 sync
        [False, False],  # close #2 unmap
        [False, False],  # close #2 free (peer recovered)
    ]
    gathers = _patch_dist(monkeypatch, world_size=2, peer_statuses=statuses)
    ipc = _FakePeerStorage(current_device=0)
    reads = SharedColumnReads("g", ipc, "cuda:1", 4096)

    with pytest.raises(RuntimeError, match="peer rank failed to free SharedColumnReads local staging buffer"):
        reads.close()
    assert ipc.close_calls == [(0x2000, 1)]
    assert ipc.free_calls == [(0x1000, 1)]
    assert reads._local_freed is True
    assert reads._closed is False
    assert gathers == [b"h0", False, False, False, False]

    # Retry must still participate in all 3 collective status exchanges without double-closing or double-freeing.
    reads.close()
    assert ipc.close_calls == [(0x2000, 1)]
    assert ipc.free_calls == [(0x1000, 1)]
    assert reads._closed is True
    assert gathers == [b"h0", False, False, False, False, False, False, False]

    # Subsequent close() is a no-op once all ranks have confirmed completion.
    reads.close()
    assert len(gathers) == 8


def test_shared_column_reads_init_rollback_coordinates_peer_unmap_and_skips_collective_on_kb_interrupt(monkeypatch):
    """Post-exchange open failure coordinates collective close(); pre-exchange failure frees local only; KB interrupt skips collectives."""
    # 1. Pre-exchange failure (peer sent None handle): frees local allocation on target device, opens no peer handles.
    _patch_dist(monkeypatch, world_size=2, peer_handles=(b"h0", None))
    ipc_pre = _FakePeerStorage(current_device=0)
    with pytest.raises(RuntimeError, match="peer rank failed during SharedColumnReads allocation"):
        SharedColumnReads("g", ipc_pre, "cuda:1", 4096)
    assert ipc_pre.open_calls == []
    assert ipc_pre.close_calls == []
    assert ipc_pre.free_calls == [(0x1000, 1)]
    assert ipc_pre.current_device == 0

    # 2. Post-exchange open failure on handle h2 after h1 succeeded: coordinates collective close() so peers unmap before free.
    gathers = _patch_dist(monkeypatch, world_size=3)
    ipc_open = _FakePeerStorage(current_device=0)
    ipc_open.fail_open_handles[b"h2"] = 1
    with pytest.raises(RuntimeError, match="cudaIpcOpenMemHandleBytes\\(b'h2'\\) boom"):
        SharedColumnReads("g", ipc_open, "cuda:1", 4096)
    # Gathers: handle exchange (b"h0"), open status (True), then collective close (sync=False, unmap=False, free=False).
    assert gathers == [b"h0", True, False, False, False]
    assert ipc_open.close_calls == [(0x2000, 1)]
    assert ipc_open.free_calls == [(0x1000, 1)]
    assert ipc_open.current_device == 0

    # 3. KeyboardInterrupt during peer open must NOT enter blocking collective rollback or free exported pointer.
    gathers_kb = _patch_dist(monkeypatch, world_size=3)
    ipc_kb = _FakePeerStorage(current_device=0)
    ipc_kb.fail_open_keyboard_interrupt = b"h2"
    with pytest.raises(KeyboardInterrupt):
        SharedColumnReads("g", ipc_kb, "cuda:1", 4096)
    assert gathers_kb == [b"h0"]
    assert ipc_kb.free_calls == []


def test_shared_column_reads_sync_failure_and_close_local_retry_safety(monkeypatch):
    """Sync failure aborts close() before unmap/free; close_local() scopes device, retains failures for retry, and blocks close()."""
    _patch_dist(monkeypatch, world_size=2)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _dev: (_ for _ in ()).throw(RuntimeError("sync boom")))
    ipc_sync = _FakePeerStorage(current_device=0)
    reads_sync = SharedColumnReads("g", ipc_sync, "cuda:1", 4096)
    with pytest.raises(RuntimeError, match="sync boom"):
        reads_sync.close()
    assert ipc_sync.close_calls == []
    assert ipc_sync.free_calls == []
    with pytest.raises(RuntimeError, match="after close"):
        reads_sync.view(0, 0, (4,), torch.uint8)

    # close_local() scopes IPC ops to target device, retries failed unmap/free without double-close, and forbids close().
    _patch_dist(monkeypatch, world_size=3)
    ipc_loc = _FakePeerStorage(current_device=0)
    ipc_loc.fail_close_ptrs[0x3000] = 1
    ipc_loc.fail_free_times = 1
    reads_loc = SharedColumnReads("g", ipc_loc, "cuda:1", 4096)

    with pytest.raises(RuntimeError, match=f"cudaIpcCloseMemHandle\\({0x3000}\\) boom") as exc_info:
        reads_loc.close_local()
    assert any(f"cudaFree({0x1000}) boom" in n for n in getattr(exc_info.value, "__notes__", ()))
    assert ipc_loc.close_calls == [(0x2000, 1), (0x3000, 1)]
    assert ipc_loc.free_calls == [(0x1000, 1)]
    assert ipc_loc.current_device == 0

    # Retry close_local() closes only 0x3000 and frees 0x1000 once.
    reads_loc.close_local()
    assert ipc_loc.close_calls == [(0x2000, 1), (0x3000, 1), (0x3000, 1)]
    assert ipc_loc.free_calls == [(0x1000, 1), (0x1000, 1)]

    # Further close_local() is a no-op; collective close() fails closed.
    reads_loc.close_local()
    assert len(ipc_loc.close_calls) == 3 and len(ipc_loc.free_calls) == 2
    with pytest.raises(RuntimeError, match="cannot be called after close_local"):
        reads_loc.close()


def test_weight_loaders_exit_preserves_withheld_export_and_runs_super_exit_on_close_failure(monkeypatch):
    """DeepSeekWeightLoader and Glm54WeightLoader must not call close_local() when collective close() fails, and must still run super().__exit__()."""
    from hyperflare_recipes.recipes.deepseek41.weights import DeepSeekWeightLoader
    from hyperflare_recipes.recipes.glm54.weights import Glm54WeightLoader

    for loader_cls in (DeepSeekWeightLoader, Glm54WeightLoader):
        base_cls = loader_cls.__mro__[1]
        close_local_calls: list[str] = []
        super_exit_calls: list[tuple] = []

        class _FailingShared:
            def close(self):
                raise RuntimeError("peer rank failed to close CUDA IPC handle; retaining SharedColumnReads local export")

            def close_local(self):
                close_local_calls.append("close_local")

        monkeypatch.setattr(base_cls, "__exit__", lambda self, *exc: super_exit_calls.append(exc) or False)

        loader = loader_cls.__new__(loader_cls)
        loader.shared_columns = _FailingShared()
        if loader_cls is DeepSeekWeightLoader:
            loader._exl3_cache = {}
            loader._expert_scale_scratch = {}
            loader._replicated_attention = {}

        with pytest.raises(RuntimeError, match="retaining SharedColumnReads local export"):
            loader.__exit__(None, None, None)

        assert close_local_calls == []
        assert len(super_exit_calls) == 1
        assert super_exit_calls[0][0] is RuntimeError
        assert loader.shared_columns is None
