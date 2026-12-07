# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA integration tests for the 3-tier MoE offload and ShadowRecurDepthAttn kernels."""

from __future__ import annotations

import os
import struct
import threading
import time

import pytest
import torch

if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
    pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run CUDA tiered MoE kernel tests", allow_module_level=True)

from b12x.sequence import MappedHostAllocation
from hyperflare_recipes.components.tiered_moe_kernel import initialize as init_tiered_kernel

ABI_VERSION = 1
OPCODE_DISK_TO_HOST = 1
OPCODE_HOST_TO_DEV = 2
OPCODE_DISK_TO_DEV = 3
OPCODE_DEV_TO_HOST = 5
PRIO_DEMAND = 0
PRIO_PREFETCH = 1
PRIO_WARM = 2
STATE_RUNNING = 1
STATE_STOPPED = 2
FLAG_DEVICE_COMPLETIONS = 1 << 0
BOUNCE_HOST_OFFSET = (1 << 64) - 1

HEADER_FMT = "<IIIIIIQQQQQ"  # Cache line 0 (0..64)
CMD_FMT = "<IIIIQQQQQQ"  # 64 bytes


class _HostTransferWorker:
    """In-process host worker implementing Helios AsyncTransfer ABI v1 for CUDA kernel tests."""

    def __init__(
        self,
        *,
        control: MappedHostAllocation,
        device_pool: torch.Tensor,
        device_completions: torch.Tensor,
        disk_slabs: torch.Tensor,
        host_pool_bytes: int,
        ring_capacity: int,
        completion_slots: int,
        use_device_completions: bool,
    ) -> None:
        self.control = control
        self.host_buf = control.host_view.numpy()
        self.device_pool = device_pool
        self.device_completions = device_completions
        self.disk_slabs = disk_slabs.contiguous().cpu().pin_memory()
        self.host_pool = torch.zeros((max(host_pool_bytes, 4096),), dtype=torch.uint8, pin_memory=True)
        self._signal_buf = torch.zeros((1,), dtype=torch.int64, pin_memory=True)
        self.ring_capacity = ring_capacity
        self.completion_slots = completion_slots
        self.use_device_completions = use_device_completions
        self.device = device_pool.device
        self.commands_seen: list[tuple[int, int, int, int]] = []
        self.command_meta: list[tuple[int, int, int, int, int]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        flags = FLAG_DEVICE_COMPLETIONS if use_device_completions else 0
        struct.pack_into(
            HEADER_FMT,
            self.host_buf,
            0,
            ABI_VERSION,
            flags,
            ring_capacity,
            completion_slots,
            int(disk_slabs.shape[0]),
            4096,
            device_pool.data_ptr(),
            device_pool.numel() * device_pool.element_size(),
            host_pool_bytes,
            device_completions.data_ptr() if use_device_completions else 0,
            0,
        )
        struct.pack_into("<Q", self.host_buf, 64, 0)  # cmd_tail
        struct.pack_into("<Q", self.host_buf, 72, 1)  # active_epoch
        struct.pack_into("<QII", self.host_buf, 128, 0, STATE_RUNNING, 0)  # cmd_head, worker_state, last_error

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        struct.pack_into("<I", self.host_buf, 136, STATE_STOPPED)
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def wait_idle(self, timeout_s: float = 2.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            (tail,) = struct.unpack_from("<Q", self.host_buf, 64)
            (head,) = struct.unpack_from("<Q", self.host_buf, 128)
            if head >= tail:
                return
            time.sleep(0.0005)
        raise TimeoutError("host worker did not drain queued commands in time")

    def _run(self) -> None:
        torch.cuda.set_device(self.device)
        copy_stream = torch.cuda.Stream(device=self.device)
        head = 0
        mask = self.ring_capacity - 1
        comp_offset = 256 + self.ring_capacity * 64
        flat_dev = self.device_pool.view(-1)

        while not self._stop.is_set():
            (tail,) = struct.unpack_from("<Q", self.host_buf, 64)
            if head == tail:
                time.sleep(0.0001)
                continue
            while head < tail:
                slot_off = 256 + (head & mask) * 64
                (
                    opcode,
                    _prio,
                    extent_id,
                    comp_slot,
                    host_off,
                    dev_off,
                    nbytes,
                    _epoch,
                    signal_value,
                    _res,
                ) = struct.unpack_from(CMD_FMT, self.host_buf, slot_off)
                self.commands_seen.append((opcode, extent_id, host_off, dev_off))
                self.command_meta.append((opcode, _prio, comp_slot, signal_value, _res))

                if opcode == OPCODE_DISK_TO_HOST:
                    self.host_pool[host_off : host_off + nbytes].copy_(self.disk_slabs[extent_id, :nbytes])
                elif opcode == OPCODE_HOST_TO_DEV:
                    with torch.cuda.stream(copy_stream):
                        flat_dev[dev_off : dev_off + nbytes].copy_(
                            self.host_pool[host_off : host_off + nbytes], non_blocking=True,
                        )
                    copy_stream.synchronize()
                elif opcode == OPCODE_DISK_TO_DEV:
                    src = self.disk_slabs[extent_id, :nbytes]
                    if host_off != BOUNCE_HOST_OFFSET:
                        self.host_pool[host_off : host_off + nbytes].copy_(src)
                    with torch.cuda.stream(copy_stream):
                        flat_dev[dev_off : dev_off + nbytes].copy_(src, non_blocking=True)
                    copy_stream.synchronize()
                elif opcode == OPCODE_DEV_TO_HOST:
                    with torch.cuda.stream(copy_stream):
                        tmp = flat_dev[dev_off : dev_off + nbytes].clone()
                    copy_stream.synchronize()
                    self.host_pool[host_off : host_off + nbytes].copy_(tmp.cpu())

                if self.use_device_completions:
                    self._signal_buf[0] = signal_value
                    with torch.cuda.stream(copy_stream):
                        self.device_completions[comp_slot : comp_slot + 1].copy_(self._signal_buf, non_blocking=True)
                    copy_stream.synchronize()
                else:
                    struct.pack_into("<Q", self.host_buf, comp_offset + comp_slot * 8, signal_value)

                head += 1
                struct.pack_into("<Q", self.host_buf, 128, head)


def _alloc_harness(
    *,
    device: torch.device,
    L: int,
    E: int,
    slab_bytes: int,
    vram_slots: int,
    s_active: int,
    ring_capacity: int = 64,
    completion_slots: int = 256,
):
    total_exp = L * E
    control_bytes = 256 + ring_capacity * 64 + completion_slots * 8
    control = MappedHostAllocation((control_bytes,), torch.uint8, device)
    control.host_view.zero_()
    device_pool = torch.zeros((vram_slots, slab_bytes), dtype=torch.uint8, device=device)
    dev_comp = torch.zeros((completion_slots,), dtype=torch.int64, device=device)
    dir_meta = torch.zeros((16 + 4 * L,), dtype=torch.int64, device=device)
    status_out = torch.full((1,), -1, dtype=torch.int32, device=device)

    layer_weights = torch.full((L,), 1.0 / L, dtype=torch.float32, device=device)
    priority_order = torch.arange(E, dtype=torch.int32, device=device).unsqueeze(0).expand(L, E).contiguous()

    state = [
        control.device_view,
        dev_comp,
        dir_meta,
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # vram_slot
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # ram_slot
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # inflight_slot
        torch.zeros((total_exp,), dtype=torch.int32, device=device),      # inflight_is_bypass
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # inflight_comp
        torch.zeros((total_exp,), dtype=torch.int64, device=device),      # inflight_cookie
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # ram_inflight_slot
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # ram_inflight_comp
        torch.zeros((total_exp,), dtype=torch.int64, device=device),      # ram_inflight_cookie
        torch.zeros((total_exp,), dtype=torch.int32, device=device),      # admit_score
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # vram_owner
        torch.zeros((total_exp,), dtype=torch.int64, device=device),      # vram_last_use
        torch.zeros((total_exp,), dtype=torch.int64, device=device),      # vram_pin_step
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # vram_slot_comp
        torch.zeros((total_exp,), dtype=torch.int64, device=device),      # vram_slot_cookie
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # ram_owner
        torch.zeros((total_exp,), dtype=torch.int64, device=device),      # ram_last_use
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # ram_slot_comp
        torch.zeros((total_exp,), dtype=torch.int64, device=device),      # ram_slot_cookie
    ]
    active = [
        torch.zeros((1,), dtype=torch.int32, device=device),
        torch.zeros((s_active,), dtype=torch.int32, device=device),
        torch.zeros((s_active,), dtype=torch.int32, device=device),
        torch.full((s_active,), -1, dtype=torch.int32, device=device),
        torch.zeros((s_active,), dtype=torch.int64, device=device),
    ]
    return control, device_pool, status_out, layer_weights, priority_order, state, active


def _assert_gathered_matches(
    *,
    layer: int,
    E: int,
    active_count: int,
    active_ids: list[int],
    disk_slabs: torch.Tensor,
    layer_scales: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    staging: list[torch.Tensor],
    b_w1: int,
    b_w2: int,
    b_w1s: int,
    b_w2s: int,
) -> None:
    stg_w1, stg_w2, stg_w1s, stg_w2s, stg_a1g, stg_w1a, stg_a2g, stg_w2a = [t.cpu() for t in staging]
    a1g, w1a, a2g, w2a = [t.cpu() for t in layer_scales]
    for u in range(active_count):
        e = active_ids[u]
        slab = disk_slabs[layer * E + e]
        assert torch.equal(stg_w1[u].reshape(-1), slab[0:b_w1])
        assert torch.equal(stg_w2[u].reshape(-1), slab[b_w1 : b_w1 + b_w2])
        assert torch.equal(stg_w1s[u].reshape(-1), slab[b_w1 + b_w2 : b_w1 + b_w2 + b_w1s])
        assert torch.equal(stg_w2s[u].reshape(-1), slab[b_w1 + b_w2 + b_w1s : b_w1 + b_w2 + b_w1s + b_w2s])
        assert stg_a1g[u].item() == a1g[e].item()
        assert stg_w1a[u].item() == w1a[e].item()
        assert stg_a2g[u].item() == a2g[e].item()
        assert stg_w2a[u].item() == w2a[e].item()


@pytest.fixture(scope="module")
def kernel_cache_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("tiered_moe_kernel_cache")


@pytest.fixture(scope="module")
def kernel_mod(kernel_cache_dir):
    return init_tiered_kernel(kernel_cache_dir)


def test_tiered_moe_cuda_non_live_noop_and_undersized_pool_rejection(kernel_mod):
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E, slab_bytes, s_active = 2, 8, 4096, 4
    control, device_pool, status_out, layer_weights, priority_order, state, active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=2, s_active=s_active,
    )
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0
        assert state[2][0].item() == 0

        # Non-zero control headers with non-running worker states or incompatible ABI must fail
        # startup instead of being masked as the zeroed warmup no-op.
        for abi_val, worker_state in (
            (ABI_VERSION, 0),                  # Live Idle header before the host worker reaches Running.
            (ABI_VERSION, STATE_STOPPED),      # Live header after the host worker stops.
            (ABI_VERSION + 1, STATE_RUNNING),  # Incompatible ABI version.
            (0, STATE_RUNNING),                # Malformed zero ABI with non-zero state.
        ):
            status_out.fill_(-1)
            struct.pack_into(
                HEADER_FMT, control.host_view.numpy(), 0,
                abi_val, 0, 64, 256, L * E, 4096,
                device_pool.data_ptr(), L * E * slab_bytes, 0, 0, 0,
            )
            struct.pack_into("<QII", control.host_view.numpy(), 128, 0, worker_state, 0)
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_init(
                    state[0], state[1], state[2], layer_weights, priority_order,
                    *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
                )
            compute_stream.synchronize()
            assert status_out.item() == 1
            assert state[2][0].item() == 0

        status_out.fill_(-1)
        struct.pack_into(
            HEADER_FMT, control.host_view.numpy(), 0,
            ABI_VERSION, 0, 64, 256, L * E, 4096,
            device_pool.data_ptr(), 2 * slab_bytes, 0, 0, 0,
        )
        struct.pack_into("<QII", control.host_view.numpy(), 128, 0, STATE_RUNNING, 0)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 1
    finally:
        control.close()


@pytest.mark.parametrize("use_device_completions", [True, False])
def test_tiered_moe_cuda_end_to_end_3tier_decode_eviction_and_tiled_prefill(kernel_mod, use_device_completions):
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E = 2, 8
    b_w1, b_w2, b_w1s, b_w2s = 1024, 1024, 512, 512
    slab_bytes = 4096
    s_active = 4
    vram_slots = 8   # bypass_cap=4, persist_vram=4 -> vcap=[2, 2]
    ram_slots = 10   # exclusive partial -> rcap=[5, 5], VRAM=[0..1], RAM=[2..6], disk-only=[7]

    gen = torch.Generator().manual_seed(2026)
    disk_slabs = torch.randint(0, 256, (L * E, slab_bytes), dtype=torch.uint8, generator=gen)
    layer_scales = [
        tuple(torch.arange(E, dtype=torch.float32, device=device) + 100.0 * l + 10.0 * k for k in range(4))
        for l in range(L)
    ]

    control, device_pool, status_out, layer_weights, priority_order, state, active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=vram_slots, s_active=s_active,
    )
    staging = [
        torch.zeros((s_active, b_w1), dtype=torch.uint8, device=device),
        torch.zeros((s_active, b_w2), dtype=torch.uint8, device=device),
        torch.zeros((s_active, b_w1s), dtype=torch.uint8, device=device),
        torch.zeros((s_active, b_w2s), dtype=torch.uint8, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
    ]
    worker = _HostTransferWorker(
        control=control,
        device_pool=device_pool,
        device_completions=state[1],
        disk_slabs=disk_slabs,
        host_pool_bytes=ram_slots * slab_bytes,
        ring_capacity=64,
        completion_slots=256,
        use_device_completions=use_device_completions,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0
        meta = state[2].cpu().tolist()
        assert meta[3] == vram_slots and meta[4] == ram_slots and meta[6] == 4 and meta[12] == 0
        assert (meta[17], meta[21]) == (2, 2)
        assert (meta[19], meta[23]) == (5, 5)
        vram_slot_l0 = state[3][:E].cpu().tolist()
        ram_slot_l0 = state[4][:E].cpu().tolist()
        assert all(s >= 0 for s in vram_slot_l0[:2]) and all(s == -1 for s in vram_slot_l0[2:])
        assert all(s == -1 for s in ram_slot_l0[:2])
        assert all(s >= 0 for s in ram_slot_l0[2:7]) and ram_slot_l0[7] == -1

        def run_step(
            layer: int, route_ids_list: list[list[int]], valid_tokens: int | None,
            tile_start: int = -1, tile_end: int = -1,
        ):
            r_ids = torch.tensor(route_ids_list, dtype=torch.int32, device=device)
            r_wts = torch.full(r_ids.shape, 0.5, dtype=torch.float32, device=device)
            nv = None if valid_tokens is None else torch.tensor([valid_tokens], dtype=torch.int32, device=device)
            out_ids = torch.full_like(r_ids, -1)
            out_wts = torch.full_like(r_wts, -1.0)
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_demand_and_remap(
                    *state, r_ids, r_wts, nv, out_ids, out_wts, *active,
                    layer, E, s_active, tile_start, tile_end,
                )
                mod.tiered_moe_wait_and_gather(
                    state[0], state[1], state[2], device_pool,
                    state[3], state[4], state[5], state[6],
                    state[9], state[10],
                    state[13], state[16], state[18], state[20],
                    *active, *staging, *layer_scales[layer],
                    layer, E, slab_bytes, b_w1, b_w2, b_w1s, b_w2s,
                )
            compute_stream.synchronize()
            u = active[0].item()
            e_ids = active[1][:u].cpu().tolist()
            _assert_gathered_matches(
                layer=layer, E=E, active_count=u, active_ids=e_ids,
                disk_slabs=disk_slabs, layer_scales=layer_scales[layer],
                staging=staging, b_w1=b_w1, b_w2=b_w2, b_w1s=b_w1s, b_w2s=b_w2s,
            )
            return out_ids.cpu(), out_wts.cpu(), u, e_ids

        cmds_before = len(worker.commands_seen)
        out_ids, out_wts, u, e_ids = run_step(0, [[0, 1], [6, 7]], valid_tokens=1)
        assert len(worker.commands_seen) == cmds_before
        assert u == 2 and e_ids == [0, 1]
        assert out_ids[0].tolist() == [0, 1]
        assert out_wts[0].tolist() == [0.5, 0.5]
        assert out_wts[1].tolist() == [0.0, 0.0]

        cmds_before = len(worker.commands_seen)
        _, _, u, e_ids = run_step(0, [[2, 0]], valid_tokens=1)
        assert u == 2 and set(e_ids) == {2, 0}
        new_cmds = worker.commands_seen[cmds_before:]
        assert len(new_cmds) == 1 and new_cmds[0][0] == OPCODE_HOST_TO_DEV and new_cmds[0][1] == 2
        assert state[3][2].item() == -1

        cmds_before = len(worker.commands_seen)
        run_step(0, [[2, 0]], valid_tokens=1)
        new_cmds = worker.commands_seen[cmds_before:]
        assert len(new_cmds) == 1 and new_cmds[0][0] == OPCODE_HOST_TO_DEV and new_cmds[0][1] == 2
        assert state[3][2].item() >= 0
        assert state[3][0].item() >= 0 and state[3][1].item() == -1

        cmds_before = len(worker.commands_seen)
        run_step(0, [[2, 0]], valid_tokens=1)
        assert len(worker.commands_seen) == cmds_before

        cmds_before = len(worker.commands_seen)
        run_step(0, [[6, 7]], valid_tokens=1)
        new_cmds = worker.commands_seen[cmds_before:]
        assert len(new_cmds) == 2
        by_ext = {ext: (op, h_off) for op, ext, h_off, _ in new_cmds}
        assert by_ext[6][0] == OPCODE_HOST_TO_DEV
        assert by_ext[7][0] == OPCODE_DISK_TO_DEV and by_ext[7][1] != BOUNCE_HOST_OFFSET
        assert state[4][6].item() >= 0 and state[4][7].item() >= 0

        vram_before = state[3][:E].cpu().tolist()
        ram_before = state[4][:E].cpu().tolist()
        prefill_routes = [[(t * 2) % E, (t * 2 + 1) % E] for t in range(16)]
        for tile_start in range(0, E, s_active):
            tile_end = min(E, tile_start + s_active)
            out_ids, out_wts, u, e_ids = run_step(
                0, prefill_routes, valid_tokens=16, tile_start=tile_start, tile_end=tile_end,
            )
            assert u == s_active and e_ids == list(range(tile_start, tile_end))
        assert state[3][:E].cpu().tolist() == vram_before
        assert state[4][:E].cpu().tolist() == ram_before
    finally:
        worker.stop()
        control.close()


def test_tiered_moe_cuda_full_resident_fast_path(kernel_mod):
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E = 2, 4
    b_w1, b_w2, b_w1s, b_w2s = 1024, 1024, 512, 512
    slab_bytes = 4096
    s_active = 4

    gen = torch.Generator().manual_seed(99)
    disk_slabs = torch.randint(0, 256, (L * E, slab_bytes), dtype=torch.uint8, generator=gen)
    layer_scales = tuple(torch.arange(E, dtype=torch.float32, device=device) + 5.0 * k for k in range(4))

    control, device_pool, status_out, layer_weights, priority_order, state, active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=L * E, s_active=s_active,
    )
    staging = [
        torch.zeros((s_active, b_w1), dtype=torch.uint8, device=device),
        torch.zeros((s_active, b_w2), dtype=torch.uint8, device=device),
        torch.zeros((s_active, b_w1s), dtype=torch.uint8, device=device),
        torch.zeros((s_active, b_w2s), dtype=torch.uint8, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
    ]
    worker = _HostTransferWorker(
        control=control,
        device_pool=device_pool,
        device_completions=state[1],
        disk_slabs=disk_slabs,
        host_pool_bytes=0,
        ring_capacity=64,
        completion_slots=256,
        use_device_completions=True,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0
        assert state[2][12].item() == 1

        cmds_after_init = len(worker.commands_seen)
        r_ids = torch.tensor([[3, 1], [0, 2]], dtype=torch.int32, device=device)
        r_wts = torch.full_like(r_ids, 0.5, dtype=torch.float32)
        out_ids = torch.zeros_like(r_ids)
        out_wts = torch.zeros_like(r_wts)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_demand_and_remap(
                *state, r_ids, r_wts, None, out_ids, out_wts, *active, 1, E, s_active, -1, -1,
            )
            mod.tiered_moe_wait_and_gather(
                state[0], state[1], state[2], device_pool,
                state[3], state[4], state[5], state[6],
                state[9], state[10],
                state[13], state[16], state[18], state[20],
                *active, *staging, *layer_scales,
                1, E, slab_bytes, b_w1, b_w2, b_w1s, b_w2s,
            )
        compute_stream.synchronize()
        assert len(worker.commands_seen) == cmds_after_init
        u = active[0].item()
        assert u == 4
        _assert_gathered_matches(
            layer=1, E=E, active_count=u, active_ids=active[1][:u].cpu().tolist(),
            disk_slabs=disk_slabs, layer_scales=layer_scales,
            staging=staging, b_w1=b_w1, b_w2=b_w2, b_w1s=b_w1s, b_w2s=b_w2s,
        )
    finally:
        worker.stop()
        control.close()


def test_tiered_moe_cuda_shadow_recur_embed_and_direct_prefetch(kernel_mod):
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E, H, D, R_in, E_dim, D_attn = 6, 16, 32, 32, 16, 16, 256
    slab_bytes = 4096
    s_active = 4
    vram_slots = 4 + L * 2   # bypass=4, persist vcap=2 per layer (experts 0, 1 in VRAM)
    ram_slots = L * 6        # inclusive RAM rcap=6 per layer (experts 0..5 in RAM, 6..15 disk-only)

    gen = torch.Generator().manual_seed(777)
    disk_slabs = torch.randint(0, 256, (L * E, slab_bytes), dtype=torch.uint8, generator=gen)
    control, device_pool, status_out, layer_weights, priority_order, state, _active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=vram_slots, s_active=s_active,
        ring_capacity=128, completion_slots=512,
    )
    worker = _HostTransferWorker(
        control=control,
        device_pool=device_pool,
        device_completions=state[1],
        disk_slabs=disk_slabs,
        host_pool_bytes=ram_slots * slab_bytes,
        ring_capacity=128,
        completion_slots=512,
        use_device_completions=True,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0

        feat_scratch = torch.zeros((2, 8, D), dtype=torch.bfloat16, device=device)
        logits_scratch = torch.zeros((2 * 8 * E + 4 * 8 * D + 2 * 8 * 512,), dtype=torch.float32, device=device)
        shadow_state = torch.zeros((8, D), dtype=torch.float32, device=device)
        shadow_kv_cache = torch.zeros((L, 2, 8, D_attn), dtype=torch.float32, device=device)

        h_in = torch.ones((2, H), dtype=torch.bfloat16, device=device)
        route_ids = torch.tensor([[0, 1], [1, 2]], dtype=torch.int32, device=device)
        route_weights = torch.full((2, 2), 0.5, dtype=torch.float32, device=device)
        nv = torch.tensor([2], dtype=torch.int32, device=device)

        # Build 44 shared ShadowRecurDepthAttn tensors on GPU.
        shared_w = [
            torch.zeros((D, H), dtype=torch.bfloat16, device=device),         # 0: p_in
            torch.zeros((D, E_dim), dtype=torch.bfloat16, device=device),     # 1: e_up
            torch.ones((D,), dtype=torch.bfloat16, device=device),            # 2: gru_ns
            torch.ones((D,), dtype=torch.bfloat16, device=device),            # 3: gru_nu
            torch.zeros((D, 2 * D), dtype=torch.bfloat16, device=device),     # 4: gru_gz_w
            torch.zeros((D,), dtype=torch.bfloat16, device=device),           # 5: gru_gz_b
            torch.zeros((D, 2 * D), dtype=torch.bfloat16, device=device),     # 6: gru_gr_w
            torch.zeros((D,), dtype=torch.bfloat16, device=device),           # 7: gru_gr_b
            torch.zeros((D, 2 * D), dtype=torch.bfloat16, device=device),     # 8: gru_gc_w
            torch.zeros((D,), dtype=torch.bfloat16, device=device),           # 9: gru_gc_b
            torch.ones((D,), dtype=torch.bfloat16, device=device),            # 10: da_nw
            torch.zeros((D_attn, D), dtype=torch.bfloat16, device=device),    # 11: da_qw
            torch.zeros((2 * D_attn, D), dtype=torch.bfloat16, device=device),  # 12: da_kvw
            torch.zeros((D, D_attn), dtype=torch.bfloat16, device=device),    # 13: da_ow
        ]
        for _ in range(5):  # b0..b3 + nv
            shared_w.extend([
                torch.ones((D,), dtype=torch.bfloat16, device=device),        # nw
                torch.zeros((D, D), dtype=torch.bfloat16, device=device),     # gw
                torch.zeros((D,), dtype=torch.bfloat16, device=device),       # gb
                torch.zeros((D, D), dtype=torch.bfloat16, device=device),     # uw
                torch.zeros((D,), dtype=torch.bfloat16, device=device),       # ub
                torch.zeros((D, D), dtype=torch.bfloat16, device=device),     # dw
            ])
        assert len(shared_w) == 44

        lora_a = torch.zeros((R_in, H), dtype=torch.bfloat16, device=device)
        lora_b = torch.zeros((D, R_in), dtype=torch.bfloat16, device=device)
        p_in_b = torch.ones((D,), dtype=torch.bfloat16, device=device)
        e_emb = torch.zeros((E, E_dim), dtype=torch.bfloat16, device=device)
        film_g = torch.zeros((4, D), dtype=torch.bfloat16, device=device)
        film_b = torch.zeros((4, D), dtype=torch.bfloat16, device=device)
        nv_film_g = torch.zeros((D,), dtype=torch.bfloat16, device=device)
        nv_film_b = torch.zeros((D,), dtype=torch.bfloat16, device=device)

        # 1. Embed-Reshaper prefetches expert 3 (RAM->VRAM) and expert 8 (NVMe->RAM) for layer 0.
        fc1_w = torch.zeros((D, H), dtype=torch.bfloat16, device=device)
        fc1_b = torch.zeros((D,), dtype=torch.bfloat16, device=device)
        fc2_w = torch.zeros((E, D), dtype=torch.bfloat16, device=device)
        fc2_b = torch.full((E,), -5.0, dtype=torch.bfloat16, device=device)
        fc2_b[3] = 8.0
        fc2_b[8] = 8.0
        w_router_zero = torch.zeros((E, H), dtype=torch.bfloat16, device=device)

        cmds_before = len(worker.commands_seen)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_embed_prefetch(
                state[0], state[1], state[2],
                state[3], state[4],
                state[5], state[6], state[7], state[8],
                state[9], state[10], state[11],
                state[12],
                state[13], state[14], state[15], state[16], state[17],
                state[18], state[19], state[20], state[21],
                h_in, nv, feat_scratch, logits_scratch,
                fc1_w, fc1_b, fc2_w, fc2_b,
                w_router_zero, None,
                0, 4, 4, 2, 0, 48, 1.0, 2.0, 0.0, 1, 2,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        embed_cmds = worker.commands_seen[cmds_before:]
        assert any(op == OPCODE_HOST_TO_DEV and ext == 3 for op, ext, _, _ in embed_cmds)
        assert any(op == OPCODE_DISK_TO_HOST and ext == 8 for op, ext, _, _ in embed_cmds)

        # 2. ShadowRecurDepthAttn runs layer 0 (init shadow_state + kv_cache[0]) and layer 1
        #    (cross-layer GRU update + causal depth attention over layers 0..1) and issues
        #    both DMA prefetch (RAM->VRAM at l+2) and NVMe warm (NVMe->RAM at l+4).
        q_dma_w = torch.zeros((E, D), dtype=torch.bfloat16, device=device)
        q_dma_b = torch.full((E,), -5.0, dtype=torch.bfloat16, device=device)
        q_dma_b[0] = 8.0  # already in VRAM; pairs with expert 4 so top_k_margin=2 threshold is +1.5
        q_dma_b[4] = 8.0  # in RAM -> triggers HOST_TO_DEV at target layer
        q_nvme_w = torch.zeros((E, D), dtype=torch.bfloat16, device=device)
        q_nvme_b = torch.full((E,), -5.0, dtype=torch.bfloat16, device=device)
        q_nvme_b[0] = 8.0
        q_nvme_b[10] = 8.0  # disk-only -> triggers DISK_TO_HOST at target layer

        for layer in (0, 1):
            tl_dma = layer + 2
            tl_nvme = layer + 4
            cmds_before = len(worker.commands_seen)
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_predict_shadow_recur_and_issue(
                    state[0], state[1], state[2],
                    state[3], state[4],
                    state[5], state[6], state[7], state[8],
                    state[9], state[10], state[11],
                    state[12],
                    state[13], state[14], state[15], state[16], state[17],
                    state[18], state[19], state[20], state[21],
                    h_in, route_ids, route_weights, nv,
                    feat_scratch, logits_scratch, shadow_state, shadow_kv_cache,
                    shared_w, lora_a, lora_b, p_in_b, e_emb, film_g, film_b,
                    w_router_zero, None, q_dma_w, q_dma_b,
                    layer, tl_dma, 4,
                    nv_film_g, nv_film_b, w_router_zero, None, q_nvme_w, q_nvme_b,
                    tl_nvme, 4,
                    2, 0, 48, 1.0, 1.0, 1.0, 2.0, 0.0, 2.0, 0.0, 1, 2,
                )
            compute_stream.synchronize()
            worker.wait_idle()
            step_cmds = worker.commands_seen[cmds_before:]
            assert any(op == OPCODE_HOST_TO_DEV and ext == tl_dma * E + 4 for op, ext, _, _ in step_cmds)
            assert any(op == OPCODE_DISK_TO_HOST and ext == tl_nvme * E + 10 for op, ext, _, _ in step_cmds)

        # 3. Direct zero-weight router projection issues DMA prefetch for layer 1 expert 5.
        w_router_direct = torch.full((E, H), -1.0, dtype=torch.bfloat16, device=device)
        w_router_direct[5, :] = 10.0
        cmds_before = len(worker.commands_seen)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_direct_prefetch(
                state[0], state[1], state[2],
                state[3], state[4],
                state[5], state[6], state[7], state[8],
                state[9], state[10], state[11],
                state[12],
                state[13], state[14], state[15], state[16], state[17],
                state[18], state[19], state[20], state[21],
                h_in, nv, logits_scratch,
                w_router_direct, None, 1, 4,
                None, None, -1, 0,
                2, 0, 48,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        direct_cmds = worker.commands_seen[cmds_before:]
        assert any(op == OPCODE_HOST_TO_DEV and ext == 1 * E + 5 for op, ext, _, _ in direct_cmds)

        # 4. sqrtsoftplus router scoring (mode=2, DeepSeek V4.1 Flash) computes sqrt(softplus(x)) + bias
        #    and issues DMA prefetch for RAM-resident expert 3 on layer 4.
        w_router_sp = torch.zeros((E, H), dtype=torch.bfloat16, device=device)
        bias_sp = torch.full((E,), -2.0, dtype=torch.float32, device=device)
        bias_sp[3] = 6.0  # in RAM -> triggers HOST_TO_DEV at layer 4
        cmds_before = len(worker.commands_seen)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_direct_prefetch(
                state[0], state[1], state[2],
                state[3], state[4],
                state[5], state[6], state[7], state[8],
                state[9], state[10], state[11],
                state[12],
                state[13], state[14], state[15], state[16], state[17],
                state[18], state[19], state[20], state[21],
                h_in, nv, logits_scratch,
                w_router_sp, bias_sp, 4, 4,
                None, None, -1, 0,
                2, 2, 48,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        import math
        expected_sp_3 = math.sqrt(math.log(2.0)) + 6.0
        assert abs(float(logits_scratch[3].item()) - expected_sp_3) < 1e-4
        sp_cmds = worker.commands_seen[cmds_before:]
        assert any(op == OPCODE_HOST_TO_DEV and ext == 4 * E + 3 for op, ext, _, _ in sp_cmds)
    finally:
        worker.stop()
        control.close()


def test_tiered_moe_cuda_mxfp4_packer_and_b12x_exact_parity(tmp_path, kernel_cache_dir):
    """Pack real b12x MXFP4 QMMA_REPACKED experts (DeepSeek V4.1 Flash layout) and verify exact numerical parity."""
    from b12x.moe import fused_moe as moe
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.moe import PreparedRoutedExperts
    from hyperflare_recipes.components.tiered_moe_offload import (
        TieredExpertExtentPacker,
        TieredMoeConfig,
        TieredMoeRuntime,
    )

    device = torch.device("cuda:0")
    L, E, H, I_local, top_k = 2, 16, 512, 256, 4
    T = 4
    torch.manual_seed(42)

    plan = moe.plan_weights(
        source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w31"),
        activation=moe.ActivationSpec(
            mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16, swiglu_limit=10.0,
        ),
        geometry=moe.MoEGeometry(num_experts=E, hidden_size=H, intermediate_size=I_local),
    )

    ref_experts = []
    for _ in range(L):
        packed = moe.PackedWeights(
            w13=torch.randint(0, 256, (E, 2 * I_local, H // 2), dtype=torch.uint8, device=device),
            w2=torch.randint(0, 256, (E, H, I_local // 2), dtype=torch.uint8, device=device),
            w13_block_scales=torch.randint(120, 132, (E, 2 * I_local, H // 32), dtype=torch.uint8, device=device),
            w2_block_scales=torch.randint(120, 132, (E, H, I_local // 32), dtype=torch.uint8, device=device),
            w13_global_scales=torch.ones(E, dtype=torch.float32, device=device),
            w2_global_scales=torch.ones(E, dtype=torch.float32, device=device),
        )
        ref_experts.append(moe.prepare_weights(plan=plan, weights=packed))

    cfg = TieredMoeConfig(
        num_layers=L, num_experts=E, hidden_size=H, intermediate_size=I_local, top_k=top_k,
        extents_dir=tmp_path / "mxfp4_ext", predictor_mode="none",
        s_active_decode=16, s_active_prefill=16, router_score_mode="sqrtsoftplus",
        rank=1, world_size=2,
    )
    packer = TieredExpertExtentPacker(cfg)
    scales = [packer.ingest_layer(l, ref_experts[l], device=device) for l in range(L)]

    routers = tuple(torch.randn((E, H), dtype=torch.bfloat16, device=device) * 0.05 for _ in range(L))
    biases = tuple(torch.zeros((E,), dtype=torch.float32, device=device) for _ in range(L))
    rt = TieredMoeRuntime(
        cfg, packer, router_weights=routers, router_biases=biases,
        device=device, kernel_cache=kernel_cache_dir, core_storage=None,
    )
    # Build backing slab tensor from the serialized segments so _HostTransferWorker serves real packed slabs.
    slab_bytes = rt.layout.slab_bytes
    seg_raw = [p.read_bytes() for p in rt.seg_paths]
    dir_raw = rt.dir_path.read_bytes()
    disk_slabs = torch.empty((L * E, slab_bytes), dtype=torch.uint8)
    for idx in range(L * E):
        seg_idx, _rsv, off, nb = struct.unpack_from("<IIQQ", dir_raw, idx * 24)
        disk_slabs[idx, :nb].copy_(torch.frombuffer(bytearray(seg_raw[seg_idx][off : off + nb]), dtype=torch.uint8))

    # Populate control header for a 3-tier split (bypass=16 + 8 persistent VRAM slots, 16 RAM slots -> forces misses!).
    vram_slots = min(rt.device_pool.shape[0], 24)
    ram_slots = 16
    worker = _HostTransferWorker(
        control=rt.control_region,
        device_pool=rt.device_pool[:vram_slots],
        device_completions=rt.device_completions,
        disk_slabs=disk_slabs,
        host_pool_bytes=ram_slots * slab_bytes,
        ring_capacity=cfg.ring_capacity,
        completion_slots=cfg.completion_slots,
        use_device_completions=True,
    )
    compute_stream = torch.cuda.Stream(device=device)
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            rt.mod.tiered_moe_init(
                rt.control_tensor, rt.device_completions, rt.dir_meta,
                rt.layer_weights, rt.priority_order,
                rt.vram_slot, rt.ram_slot,
                rt.inflight_slot, rt.inflight_is_bypass, rt.inflight_comp, rt.inflight_cookie,
                rt.ram_inflight_slot, rt.ram_inflight_comp, rt.ram_inflight_cookie,
                rt.admit_score,
                rt.vram_owner, rt.vram_last_use, rt.vram_pin_step, rt.vram_slot_comp, rt.vram_slot_cookie,
                rt.ram_owner, rt.ram_last_use, rt.ram_slot_comp, rt.ram_slot_cookie,
                rt.init_status,
                L, E, slab_bytes, rt.max_vram_slots, rt.max_ram_slots, 16, 16,
            )
        compute_stream.synchronize()
        assert int(rt.init_status.item()) == 0

        x = torch.randn((T, H), dtype=torch.bfloat16, device=device)
        ids = torch.tensor([[0, 3, 9, 15], [1, 4, 10, 14], [2, 5, 11, 13], [0, 7, 12, 15]], dtype=torch.int32, device=device)
        wts = torch.full((T, top_k), 1.5 / top_k, dtype=torch.float32, device=device)
        out_ref = torch.empty((T, H), dtype=torch.bfloat16, device=device)
        out_off = torch.empty((T, H), dtype=torch.bfloat16, device=device)

        with RecordedPreparationSession(
            device=device,
            checkpoint="mxfp4-offload-parity",
            workload_schema="mxfp4-offload",
            numerical_policy="default",
            autotune_effort="off",
        ) as session:
            arena = ScratchArena(device)
            session.register_scratch(arena)
            ref_ops = [
                PreparedRoutedExperts(
                    x, ref_experts[l], ids, wts, out_ref, session=session, name=f"ref_l{l}", workspace=arena,
                ).functional(session=session)
                for l in range(L)
            ]
            off_ops = [
                PreparedRoutedExperts(
                    x, scales[l], ids, wts, out_off, session=session, name=f"off_l{l}", workspace=arena,
                ).functional(session=session)
                for l in range(L)
            ]
            session.tune(show_progress=False)
            session.freeze()

            for l in range(L):
                with torch.cuda.stream(compute_stream):
                    y_ref = ref_ops[l](x, ids, wts)
                    y_off = off_ops[l](x, ids, wts)
                compute_stream.synchronize()
                u = int(rt.active_count.item())
                eids = rt.active_expert_ids[:u].cpu().tolist()
                impl = ref_experts[l]._impl
                # Verify bit-exact 3-tier slab gathering across VRAM, RAM, and Disk tiers.
                for i, e in enumerate(eids):
                    assert torch.equal(rt.stg_w1[i], impl.w1_fp4[e])
                    assert torch.equal(rt.stg_w2[i], impl.w2_fp4[e])
                    assert torch.equal(rt.stg_w1s[i], impl.w1_blockscale[e])
                    assert torch.equal(rt.stg_w2s[i], impl.w2_blockscale[e])
                # Single-slot routing isolates cross-expert atomicAdd order -> exact 0.0 bit-parity on all 4 slots.
                for k in range(top_k):
                    wts_single = torch.zeros_like(wts)
                    wts_single[:, k] = wts[:, k]
                    with torch.cuda.stream(compute_stream):
                        y_ref_1 = ref_ops[l](x, ids, wts_single)
                        y_off_1 = off_ops[l](x, ids, wts_single)
                    compute_stream.synchronize()
                    assert torch.equal(y_off_1, y_ref_1), f"layer {l} slot {k} single-expert MXFP4 mismatch"
                # Full top_k=4 routing matches within BF16 cross-expert atomicAdd reduction order.
                rel_l2 = (y_off.float() - y_ref.float()).norm() / y_ref.float().norm().clamp_min(1e-6)
                assert float(rel_l2.item()) < 5e-3, f"layer {l} MXFP4 rel_l2={rel_l2.item():.6f}"
                assert off_ops[l].accepts_prequant_mxfp8 == ref_ops[l].accepts_prequant_mxfp8
    finally:
        worker.stop()
        rt.close()


def test_tiered_moe_cuda_w4a16_mxfp4_situ_packer_and_b12x_exact_parity(tmp_path, kernel_cache_dir):
    """Pack real b12x W4A16 MXFP4 SiTU experts (Kimi K3.1 Pro TP8 layout) and verify exact numerical parity."""
    from b12x.moe import fused_moe as moe
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.moe import PreparedRoutedExperts
    from hyperflare_recipes.components.tiered_moe_offload import (
        TieredExpertExtentPacker,
        TieredMoeConfig,
        TieredMoeRuntime,
    )

    device = torch.device("cuda:0")
    L, E, H_decoder, H_expert, I_local, top_k = 2, 16, 7168, 3584, 384, 4
    T = 4
    torch.manual_seed(137)

    plan = moe.plan_weights(
        source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w31"),
        activation=moe.ActivationSpec(mode="a16", nonlinearity="situ", io_dtype=torch.bfloat16),
        geometry=moe.MoEGeometry(num_experts=E, hidden_size=H_expert, intermediate_size=I_local),
        constraints=moe.WeightPlanConstraints(scale_compression=None),
    )

    ref_experts = []
    for _ in range(L):
        packed = moe.PackedWeights(
            w13=torch.randint(0, 256, (E, 2 * I_local, H_expert // 2), dtype=torch.uint8, device=device),
            w2=torch.randint(0, 256, (E, H_expert, I_local // 2), dtype=torch.uint8, device=device),
            w13_block_scales=torch.randint(120, 132, (E, 2 * I_local, H_expert // 32), dtype=torch.uint8, device=device),
            w2_block_scales=torch.randint(120, 132, (E, H_expert, I_local // 32), dtype=torch.uint8, device=device),
            w13_global_scales=torch.ones(E, dtype=torch.float32, device=device),
            w2_global_scales=torch.ones(E, dtype=torch.float32, device=device),
        )
        ref_experts.append(moe.prepare_weights(plan=plan, weights=packed))

    cfg = TieredMoeConfig(
        num_layers=L, num_experts=E, hidden_size=H_decoder, intermediate_size=I_local, top_k=top_k,
        extents_dir=tmp_path / "kimi31_w4a16_ext", predictor_mode="none",
        s_active_decode=16, s_active_prefill=16, router_score_mode="sigmoid",
        rank=3, world_size=8,
    )
    packer = TieredExpertExtentPacker(cfg)
    scales = [packer.ingest_layer(l, ref_experts[l], device=device) for l in range(L)]

    # Verify predictor_mode="none" works cleanly with empty router_weights=() (no replicated routers).
    rt = TieredMoeRuntime(
        cfg, packer, router_weights=(), router_biases=None,
        device=device, kernel_cache=kernel_cache_dir, core_storage=None,
    )
    assert rt.layout.slab_bytes == 2_195_456
    assert rt.stg_rep_workspace is not None
    assert any(ptr == rt.stg_rep_workspace.data_ptr() for ptr, _ in rt.zero_ranges())

    slab_bytes = rt.layout.slab_bytes
    seg_raw = [p.read_bytes() for p in rt.seg_paths]
    dir_raw = rt.dir_path.read_bytes()
    disk_slabs = torch.empty((L * E, slab_bytes), dtype=torch.uint8)
    for idx in range(L * E):
        seg_idx, _rsv, off, nb = struct.unpack_from("<IIQQ", dir_raw, idx * 24)
        disk_slabs[idx, :nb].copy_(torch.frombuffer(bytearray(seg_raw[seg_idx][off : off + nb]), dtype=torch.uint8))

    vram_slots = min(rt.device_pool.shape[0], 24)
    ram_slots = 16
    worker = _HostTransferWorker(
        control=rt.control_region,
        device_pool=rt.device_pool[:vram_slots],
        device_completions=rt.device_completions,
        disk_slabs=disk_slabs,
        host_pool_bytes=ram_slots * slab_bytes,
        ring_capacity=cfg.ring_capacity,
        completion_slots=cfg.completion_slots,
        use_device_completions=True,
    )
    compute_stream = torch.cuda.Stream(device=device)
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            rt.mod.tiered_moe_init(
                rt.control_tensor, rt.device_completions, rt.dir_meta,
                rt.layer_weights, rt.priority_order,
                rt.vram_slot, rt.ram_slot,
                rt.inflight_slot, rt.inflight_is_bypass, rt.inflight_comp, rt.inflight_cookie,
                rt.ram_inflight_slot, rt.ram_inflight_comp, rt.ram_inflight_cookie,
                rt.admit_score,
                rt.vram_owner, rt.vram_last_use, rt.vram_pin_step, rt.vram_slot_comp, rt.vram_slot_cookie,
                rt.ram_owner, rt.ram_last_use, rt.ram_slot_comp, rt.ram_slot_cookie,
                rt.init_status,
                L, E, slab_bytes, rt.max_vram_slots, rt.max_ram_slots, 16, 16,
            )
        compute_stream.synchronize()
        assert int(rt.init_status.item()) == 0

        latent = torch.randn((T, H_expert), dtype=torch.bfloat16, device=device) * 0.1
        dec_hidden = torch.randn((T, H_decoder), dtype=torch.bfloat16, device=device) * 0.1
        ids = torch.tensor([[0, 3, 9, 15], [1, 4, 10, 14], [2, 5, 11, 13], [0, 7, 12, 15]], dtype=torch.int32, device=device)
        wts = torch.full((T, top_k), 1.0 / top_k, dtype=torch.float32, device=device)
        out_ref = torch.empty((T, H_expert), dtype=torch.bfloat16, device=device)
        out_off = torch.empty((T, H_expert), dtype=torch.bfloat16, device=device)

        with RecordedPreparationSession(
            device=device,
            checkpoint="w4a16-mxfp4-situ-offload-parity",
            workload_schema="w4a16-offload",
            numerical_policy="default",
            autotune_effort="off",
        ) as session:
            arena = ScratchArena(device)
            session.register_scratch(arena)
            ref_ops = [
                PreparedRoutedExperts(
                    latent, ref_experts[l], ids, wts, out_ref,
                    session=session, name=f"ref_w4a16_l{l}", workspace=arena, reserve_sms=4,
                ).functional(session=session)
                for l in range(L)
            ]
            off_ops = [
                PreparedRoutedExperts(
                    latent, scales[l], ids, wts, out_off,
                    session=session, name=f"off_w4a16_l{l}", workspace=arena, reserve_sms=4,
                ).functional(session=session)
                for l in range(L)
            ]
            session.tune(show_progress=False)
            session.freeze()

            for l in range(L):
                with torch.cuda.stream(compute_stream):
                    y_ref = ref_ops[l](latent, ids, wts)
                    y_off = off_ops[l](latent, ids, wts, predictor_hidden=dec_hidden)
                compute_stream.synchronize()
                u = int(rt.active_count.item())
                eids = rt.active_expert_ids[:u].cpu().tolist()
                impl = ref_experts[l]._impl
                for i, e in enumerate(eids):
                    assert torch.equal(rt.stg_w1[i], impl.w1_fp4[e])
                    assert torch.equal(rt.stg_w2[i], impl.w2_fp4[e])
                    assert torch.equal(rt.stg_w1s[i], impl.w1_blockscale[e])
                    assert torch.equal(rt.stg_w2s[i], impl.w2_blockscale[e])
                for k in range(top_k):
                    wts_single = torch.zeros_like(wts)
                    wts_single[:, k] = wts[:, k]
                    with torch.cuda.stream(compute_stream):
                        y_ref_1 = ref_ops[l](latent, ids, wts_single)
                        y_off_1 = off_ops[l](latent, ids, wts_single, predictor_hidden=dec_hidden)
                    compute_stream.synchronize()
                    assert torch.equal(y_off_1, y_ref_1), f"layer {l} slot {k} single-expert W4A16 mismatch"
                rel_l2 = (y_off.float() - y_ref.float()).norm() / y_ref.float().norm().clamp_min(1e-6)
                assert float(rel_l2.item()) < 5e-3, f"layer {l} W4A16 rel_l2={rel_l2.item():.6f}"

            # Verify TorchInductor AOT compilation succeeds with float8_e8m0fnu block scales
            # (both direct decode and tiled prefill).
            from ignition.preparation.aot import aot_forward
            from ignition.runtime_patches import apply as apply_runtime_patches

            apply_runtime_patches()
            assert rt.staging_tensors[2].dtype == torch.uint8
            assert rt.staging_tensors[3].dtype == torch.uint8
            assert rt.stg_w1s.dtype == torch.float8_e8m0fnu
            assert rt.stg_w2s.dtype == torch.float8_e8m0fnu

            def _compiled_decode():
                return off_ops[0](latent, ids, wts, predictor_hidden=dec_hidden)

            compiled = aot_forward(_compiled_decode)
            with torch.cuda.stream(compute_stream):
                y_aot = compiled(_compiled_decode)
                y_eager = off_ops[0](latent, ids, wts, predictor_hidden=dec_hidden)
            compute_stream.synchronize()
            aot_rel_l2 = (y_aot.float() - y_eager.float()).norm() / y_eager.float().norm().clamp_min(1e-6)
            assert float(aot_rel_l2.item()) < 5e-3, f"AOT decode mismatch rel_l2={aot_rel_l2.item():.6f}"
    finally:
        worker.stop()
        rt.close()


def test_tiered_moe_cuda_exclusive_disjoint_ram_and_bypass_prefetch(kernel_mod):
    """Verify priority-ordered exclusive RAM, strictly disjoint eviction, and zero-eviction bypass prefetch."""
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E = 2, 64
    b_w1, b_w2, b_w1s, b_w2s = 1024, 1024, 512, 512
    slab_bytes = 4096
    s_active = 64  # bypass_cap = 64 triggers zero-eviction bypass prefetch
    # Persist VRAM = 48 (vcap=[32, 16] with 2:1 layer_weights), total RAM = 24 (exclusive: rcap=[16, 8]).
    vram_slots = s_active + 48
    ram_slots = 24

    gen = torch.Generator().manual_seed(31415)
    disk_slabs = torch.randint(0, 256, (L * E, slab_bytes), dtype=torch.uint8, generator=gen)
    layer_scales = [
        tuple(torch.arange(E, dtype=torch.float32, device=device) + 100.0 * l + 10.0 * k for k in range(4))
        for l in range(L)
    ]

    control, device_pool, status_out, layer_weights, priority_order, state, active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=vram_slots, s_active=s_active,
        ring_capacity=128, completion_slots=512,
    )
    layer_weights.copy_(torch.tensor([2.0 / 3.0, 1.0 / 3.0], dtype=torch.float32, device=device))
    staging = [
        torch.zeros((s_active, b_w1), dtype=torch.uint8, device=device),
        torch.zeros((s_active, b_w2), dtype=torch.uint8, device=device),
        torch.zeros((s_active, b_w1s), dtype=torch.uint8, device=device),
        torch.zeros((s_active, b_w2s), dtype=torch.uint8, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
    ]
    worker = _HostTransferWorker(
        control=control,
        device_pool=device_pool,
        device_completions=state[1],
        disk_slabs=disk_slabs,
        host_pool_bytes=ram_slots * slab_bytes,
        ring_capacity=128,
        completion_slots=512,
        use_device_completions=True,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0
        meta = state[2].cpu().tolist()
        assert meta[6] == s_active
        # Joint knapsack allocation: layer 0 (2x weight) gets 2x both persistent VRAM and exclusive RAM.
        assert (meta[17], meta[21]) == (32, 16)
        assert (meta[19], meta[23]) == (16, 8)
        # Priority order preserved in initial timestamps (hottest expert 0 > coldest expert vcap-1).
        vram_lu = state[14].cpu().tolist()
        ram_lu = state[19].cpu().tolist()
        # Clean-ring init: layer 0 reserves 4 free slots (v_warm=28 -> [0..27]), RAM=[28..43], disk=[44..63].
        assert vram_lu[0] == 28 and vram_lu[27] == 1 and vram_lu[28] == 0
        assert ram_lu[0] == 16 and ram_lu[15] == 1
        assert all(s >= 0 for s in state[3][:28].cpu().tolist())
        assert all(s == -1 for s in state[3][28:E].cpu().tolist())
        assert all(s == -1 for s in state[4][:28].cpu().tolist())
        assert all(s >= 0 for s in state[4][28:44].cpu().tolist())

        def run_step(layer: int, route_ids_list: list[list[int]]):
            r_ids = torch.tensor(route_ids_list, dtype=torch.int32, device=device)
            r_wts = torch.full(r_ids.shape, 0.5, dtype=torch.float32, device=device)
            out_ids = torch.full_like(r_ids, -1)
            out_wts = torch.full_like(r_wts, -1.0)
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_demand_and_remap(
                    *state, r_ids, r_wts, None, out_ids, out_wts, *active, layer, E, s_active, -1, -1,
                )
                mod.tiered_moe_wait_and_gather(
                    state[0], state[1], state[2], device_pool,
                    state[3], state[4], state[5], state[6],
                    state[9], state[10],
                    state[13], state[16], state[18], state[20],
                    *active, *staging, *layer_scales[layer],
                    layer, E, slab_bytes, b_w1, b_w2, b_w1s, b_w2s,
                )
            compute_stream.synchronize()
            u = active[0].item()
            e_ids = active[1][:u].cpu().tolist()
            _assert_gathered_matches(
                layer=layer, E=E, active_count=u, active_ids=e_ids,
                disk_slabs=disk_slabs, layer_scales=layer_scales[layer],
                staging=staging, b_w1=b_w1, b_w2=b_w2, b_w1s=b_w1s, b_w2s=b_w2s,
            )

        # 1. Exclusive 2Q admission: a cold first-touch NVMe miss (expert 50) routes through bypass
        #    VRAM and populates Host RAM (probation queue) with zero persistent VRAM eviction and
        #    zero DEV_TO_HOST traffic.
        cmds_before = len(worker.commands_seen)
        run_step(0, [[0, 50]])
        worker.wait_idle()
        new_cmds = worker.commands_seen[cmds_before:]
        assert any(op == OPCODE_DISK_TO_DEV and ext == 50 and h_off != BOUNCE_HOST_OFFSET for op, ext, h_off, _ in new_cmds)
        assert not any(op == OPCODE_DEV_TO_HOST for op, _, _, _ in new_cmds)
        assert state[3][50].item() == -1   # Not admitted to persistent VRAM on first touch
        assert state[4][50].item() >= 0    # Resident in Host RAM probation tier
        assert state[3][27].item() >= 0    # Coldest VRAM resident preserved
        assert state[3][0].item() >= 0

        # Second touch of expert 50 hits Host RAM (zero NVMe read), promotes into a clean free
        # VRAM slot via HOST_TO_DEV, and demotes coldest VRAM victim (27) to RAM via DEV_TO_HOST.
        cmds_before = len(worker.commands_seen)
        run_step(0, [[0, 50]])
        worker.wait_idle()
        new_cmds = worker.commands_seen[cmds_before:]
        assert any(op == OPCODE_HOST_TO_DEV and ext == 50 for op, ext, _, _ in new_cmds)
        assert not any(op == OPCODE_DISK_TO_DEV for op, _, _, _ in new_cmds)
        assert any(op == OPCODE_DEV_TO_HOST and ext == 27 for op, ext, _, _ in new_cmds)
        assert state[3][50].item() >= 0    # Promoted into persistent VRAM on second touch
        assert state[4][50].item() == -1   # Strictly exclusive: old RAM slot released
        assert state[3][27].item() == -1   # Coldest VRAM victim (27) evicted from VRAM

        # Demoted victim (27) must now hit Host RAM (zero NVMe read!) with bit-exact demoted weights!
        cmds_before = len(worker.commands_seen)
        run_step(0, [[0, 27]])
        worker.wait_idle()
        new_cmds = worker.commands_seen[cmds_before:]
        assert any(op == OPCODE_HOST_TO_DEV and ext == 27 for op, ext, _, _ in new_cmds)
        assert not any(op == OPCODE_DISK_TO_DEV for op, _, _, _ in new_cmds)
        assert any(op == OPCODE_DEV_TO_HOST and ext == 26 for op, ext, _, _ in new_cmds)
        assert state[3][27].item() >= 0    # Back in persistent VRAM with verified bit-exact slab!
        assert state[4][27].item() == -1   # Old RAM slot released cleanly!

        # 2. RAM hit (expert 33) promotes directly into persistent VRAM via HOST_TO_DEV + DEV_TO_HOST.
        cmds_before = len(worker.commands_seen)
        run_step(0, [[0, 33]])
        worker.wait_idle()
        new_cmds = worker.commands_seen[cmds_before:]
        assert any(op == OPCODE_HOST_TO_DEV and ext == 33 for op, ext, _, _ in new_cmds)
        assert any(op == OPCODE_DEV_TO_HOST and ext == 25 for op, ext, _, _ in new_cmds)
        assert state[3][33].item() >= 0
        assert state[4][33].item() == -1
        assert state[3][25].item() == -1

        # 3. Exclusive 2Q prefetch: RAM-resident expert 15 promotes via HOST_TO_DEV + DEV_TO_HOST,
        #    while cold disk expert 40 warms Host RAM via DISK_TO_HOST (zero NVMe demand on Layer 1).
        H = 32
        h_in = torch.ones((2, H), dtype=torch.bfloat16, device=device)
        nv = torch.tensor([2], dtype=torch.int32, device=device)
        logits_scratch = torch.zeros((2 * 8 * E,), dtype=torch.float32, device=device)
        w_router_l1 = torch.full((E, H), -1.0, dtype=torch.bfloat16, device=device)
        w_router_l1[15, :] = 10.0  # layer 1 expert 15 is in RAM (12..19)
        w_router_nv = torch.full((E, H), -1.0, dtype=torch.bfloat16, device=device)
        w_router_nv[40, :] = 10.0  # layer 1 expert 40 is on disk (20..63)
        cmds_before = len(worker.commands_seen)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_direct_prefetch(
                state[0], state[1], state[2],
                state[3], state[4],
                state[5], state[6], state[7], state[8],
                state[9], state[10], state[11],
                state[12],
                state[13], state[14], state[15], state[16], state[17],
                state[18], state[19], state[20], state[21],
                h_in, nv, logits_scratch,
                w_router_l1, None, 1, 4,
                w_router_nv, None, 1, 4,
                2, 0, 48,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        pref_cmds = worker.commands_seen[cmds_before:]
        assert any(op == OPCODE_HOST_TO_DEV and ext == E + 15 for op, ext, _, _ in pref_cmds)
        assert any(op == OPCODE_DISK_TO_HOST and ext == E + 40 for op, ext, _, _ in pref_cmds)
        assert any(op == OPCODE_DEV_TO_HOST for op, _, _, _ in pref_cmds)

        # Layer 1 consumes expert 15 from VRAM (zero transfer) and promotes warmed expert 40 from RAM
        # (zero NVMe read) with exact slab data!
        cmds_before = len(worker.commands_seen)
        run_step(1, [[0, 15], [1, 40]])
        worker.wait_idle()
        step1_cmds = worker.commands_seen[cmds_before:]
        assert not any(op == OPCODE_DISK_TO_DEV for op, _, _, _ in step1_cmds)
        assert any(op == OPCODE_HOST_TO_DEV and ext == E + 40 for op, ext, _, _ in step1_cmds)
        assert state[3][E + 15].item() >= 0
        assert state[3][E + 40].item() >= 0
    finally:
        worker.stop()
        control.close()


def test_tiered_moe_cuda_high_e_warp_topk_and_2q_horizon_prefetch(kernel_mod):
    """Verify warp-parallel top-16 margin, direct clean-ring promotion, and 2-hop DISK_TO_HOST at E=896."""
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E, H, R = 2, 896, 32, 32
    slab_bytes = 4096
    s_active = 128
    # Persist VRAM = 2 * 400 (v_warm=392 + 8 clean_ring), exclusive RAM = 2 * 120 -> VRAM=[0..391], RAM=[392..511], disk=[512..895].
    vram_slots = s_active + 800
    ram_slots = 240

    gen = torch.Generator().manual_seed(896)
    disk_slabs = torch.randint(0, 256, (L * E, slab_bytes), dtype=torch.uint8, generator=gen)
    control, device_pool, status_out, layer_weights, priority_order, state, _active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=vram_slots, s_active=s_active,
        ring_capacity=256, completion_slots=1024,
    )
    worker = _HostTransferWorker(
        control=control,
        device_pool=device_pool,
        device_completions=state[1],
        disk_slabs=disk_slabs,
        host_pool_bytes=ram_slots * slab_bytes,
        ring_capacity=256,
        completion_slots=1024,
        use_device_completions=True,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0

        # First run a tiled prefill (`tile_start >= 0`) touching 8 cold disk experts; it must route
        # through bypass and preserve all 8 clean_ring slots (`vram_owner == -1`) for decode.
        pf_ids = torch.arange(520, 528, dtype=torch.int32, device=device).view(1, 8)
        pf_wts = torch.ones((1, 8), dtype=torch.float32, device=device)
        out_loc = torch.zeros((1, 8), dtype=torch.int32, device=device)
        out_wts = torch.zeros((1, 8), dtype=torch.float32, device=device)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_demand_and_remap(
                state[0], state[1], state[2],
                state[3], state[4],
                state[5], state[6], state[7], state[8],
                state[9], state[10], state[11],
                state[12],
                state[13], state[14], state[15], state[16], state[17],
                state[18], state[19], state[20], state[21],
                pf_ids, pf_wts, None, out_loc, out_wts,
                _active[0], _active[1], _active[2], _active[3], _active[4],
                0, E, s_active, 512, 640,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        assert (state[13][392:400] == -1).all(), "tiled prefill must not steal clean_ring free slots"

        # High-confidence RAM (410) promotes directly into a clean-ring persistent VRAM slot via
        # HOST_TO_DEV + full-duplex DEV_TO_HOST victim demotion; cold disk experts (700..708) warm
        # Host RAM via DISK_TO_HOST on the NVMe horizon without issuing 1-hop DISK_TO_DEV reads.
        h_in = torch.ones((8, H), dtype=torch.bfloat16, device=device)
        nv = torch.tensor([8], dtype=torch.int32, device=device)
        feat_scratch = torch.zeros((2, 8, R), dtype=torch.bfloat16, device=device)
        logits_scratch = torch.zeros((2 * 8 * E,), dtype=torch.float32, device=device)
        fc1_w = torch.zeros((R, H), dtype=torch.bfloat16, device=device)
        fc1_b = torch.zeros((R,), dtype=torch.bfloat16, device=device)
        fc2_w = torch.zeros((E, R), dtype=torch.bfloat16, device=device)
        fc2_b = torch.full((E,), -5.0, dtype=torch.bfloat16, device=device)
        for e in list(range(6)) + [410] + list(range(700, 709)):
            fc2_b[e] = 8.0
        w_router_zero = torch.zeros((E, H), dtype=torch.bfloat16, device=device)

        cmds_before = len(worker.commands_seen)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_embed_prefetch(
                state[0], state[1], state[2],
                state[3], state[4],
                state[5], state[6], state[7], state[8],
                state[9], state[10], state[11],
                state[12],
                state[13], state[14], state[15], state[16], state[17],
                state[18], state[19], state[20], state[21],
                h_in, nv, feat_scratch, logits_scratch,
                fc1_w, fc1_b, fc2_w, fc2_b,
                w_router_zero, None,
                0, 24, 24, 8, 1, 48, 1.0, 2.0, 0.0, 1, 16,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        cmds = worker.commands_seen[cmds_before:]
        assert any(op == OPCODE_HOST_TO_DEV and ext == 410 for op, ext, _, _ in cmds)
        assert any(op == OPCODE_DEV_TO_HOST and ext == 391 for op, ext, _, _ in cmds)
        assert any(op == OPCODE_DISK_TO_HOST and ext == 700 for op, ext, _, _ in cmds)
        assert not any(op == OPCODE_DISK_TO_DEV for op, _, _, _ in cmds)
        assert state[5][410].item() < 800 and state[6][410].item() == 0
        assert state[9][700].item() >= 0
    finally:
        worker.stop()
        control.close()


def test_tiered_moe_cuda_fork_persists_num_valid_across_main_stream_overwrite(kernel_mod):
    """Verify _op_fork_direct_prefetch isolates transient num_valid_tokens from concurrent main-stream reuse."""
    from pathlib import Path
    from hyperflare_recipes.components.tiered_moe.ops import (
        _op_fork_direct_prefetch,
        _op_join_predict,
    )
    from hyperflare_recipes.components.tiered_moe.runtime import (
        _create_dedicated_stream,
    )
    from cuda.bindings import driver as cuda

    device = torch.device("cuda:0")
    cache_dir = str(Path(kernel_mod.__file__).resolve().parents[2])
    mod = kernel_mod
    L, E, H = 2, 64, 32
    slab_bytes = 4096
    s_active = 16
    vram_slots = s_active + 32
    ram_slots = 48  # 16 VRAM/layer ([0..11] + 4 clean ring), 24 exclusive RAM/layer ([12..35]) -> expert 20 is in RAM only
    disk_slabs = torch.randint(0, 256, (L * E, slab_bytes), dtype=torch.uint8)
    control, device_pool, status_out, layer_weights, priority_order, state, _active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=vram_slots, s_active=s_active,
        ring_capacity=128, completion_slots=512,
    )
    worker = _HostTransferWorker(
        control=control, device_pool=device_pool, device_completions=state[1],
        disk_slabs=disk_slabs, host_pool_bytes=ram_slots * slab_bytes,
        ring_capacity=128, completion_slots=512, use_device_completions=True,
    )
    worker.start()
    aux_handle, aux_raw = _create_dedicated_stream(device)
    try:
        mod.tiered_moe_init(
            state[0], state[1], state[2], layer_weights, priority_order,
            *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
        )
        torch.cuda.synchronize()
        assert status_out.item() == 0

        dir_meta = state[2]
        state_reads = [t for i, t in enumerate(state) if i != 2]
        feat_scratch = torch.zeros((1,), dtype=torch.bfloat16, device=device)
        logits_scratch = torch.zeros((2 * 8 * E,), dtype=torch.float32, device=device)
        shadow_state = torch.zeros((1,), dtype=torch.float32, device=device)
        shadow_kv = torch.zeros((1,), dtype=torch.float32, device=device)
        pred_num_valid = torch.zeros((1,), dtype=torch.int32, device=device)
        pred_reads = [logits_scratch, shadow_state, shadow_kv, pred_num_valid]

        h_in = torch.ones((1, H), dtype=torch.bfloat16, device=device)
        w_router_l1 = torch.full((E, H), -1.0, dtype=torch.bfloat16, device=device)
        w_router_l1[20, :] = 10.0  # layer 1 expert 20 is in RAM
        dummy_ids = torch.zeros((1, 4), dtype=torch.int32, device=device)
        dummy_wts = torch.ones((1, 4), dtype=torch.float32, device=device)
        transient_nv = torch.tensor([1], dtype=torch.int32, device=device)
        clobber_neg = torch.tensor([-1082130432], dtype=torch.int32, device=device)  # negative BF16 bits

        cmds_before = len(worker.commands_seen)
        _op_fork_direct_prefetch(
            dir_meta, state_reads, feat_scratch, pred_reads,
            h_in, transient_nv, dummy_ids,
            w_router_l1, None, None, None,
            1, 4, -1, 0, 1, 0, 48, aux_handle, cache_dir,
        )
        # Immediately clobber the caller's transient buffer on the main stream before joining.
        transient_nv.copy_(clobber_neg)
        _op_join_predict(dir_meta, feat_scratch, h_in, dummy_ids, dummy_wts, None, h_in, aux_handle)
        torch.cuda.synchronize()
        worker.wait_idle()

        assert pred_num_valid.item() == 1
        assert transient_nv.item() == -1082130432
        cmds = worker.commands_seen[cmds_before:]
        assert any(op == OPCODE_HOST_TO_DEV and ext == E + 20 for op, ext, _, _ in cmds)
    finally:
        with torch.cuda.device(device):
            cuda.cuStreamDestroy(aux_raw)
        worker.stop()
        control.close()


def test_tiered_moe_cuda_int8_shadow_recur_and_router_parity(kernel_mod):
    """Verify per-row INT8 packed ShadowRecur + INT8 full_router matches BF16 within quantization noise."""
    from hyperflare_recipes.components.tiered_moe_offload import quantize_rowwise_int8_packed

    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E, H, D, R_in, E_dim, top_k = 4, 64, 128, 64, 64, 64, 4
    D_attn = 256
    slab_bytes = 4096
    s_active = 16
    vram_slots = s_active + 16 * L
    ram_slots = 16 * L

    gen = torch.Generator(device=device).manual_seed(1234)
    disk_slabs = torch.randint(0, 256, (L * E, slab_bytes), dtype=torch.uint8)
    control, device_pool, status_out, layer_weights, priority_order, state, _active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=vram_slots, s_active=s_active,
        ring_capacity=128, completion_slots=512,
    )
    worker = _HostTransferWorker(
        control=control, device_pool=device_pool, device_completions=state[1],
        disk_slabs=disk_slabs, host_pool_bytes=ram_slots * slab_bytes,
        ring_capacity=128, completion_slots=512, use_device_completions=True,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0

        def rbf(shape):
            return (torch.randn(shape, device=device, generator=gen) * 0.1).to(torch.bfloat16).contiguous()

        shared_bf16 = [
            rbf((D, H)), rbf((D, E_dim)),
            rbf((D,)), rbf((D,)),
            rbf((D, 2 * D)), rbf((D,)),
            rbf((D, 2 * D)), rbf((D,)),
            rbf((D, 2 * D)), rbf((D,)),
            rbf((D,)), rbf((D_attn, D)), rbf((2 * D_attn, D)), rbf((D, D_attn)),
        ]
        for _ in range(5):
            shared_bf16.extend([rbf((D,)), rbf((D, D)), rbf((D,)), rbf((D, D)), rbf((D,)), rbf((D, D))])
        shared_i8 = [quantize_rowwise_int8_packed(t) if t.ndim == 2 else t for t in shared_bf16]

        lora_a = rbf((R_in, H)); lora_b = rbf((D, R_in)); p_in_b = rbf((D,)); e_emb = rbf((E, E_dim))
        film_g = rbf((4, D)); film_b = rbf((4, D))
        w_rd = rbf((E, H)); w_rn = rbf((E, H))
        q_dw = rbf((E, D)); q_db = rbf((E,))
        nv_fg = rbf((D,)); nv_fb = rbf((D,)); q_nw = rbf((E, D)); q_nb = rbf((E,))

        h_in = rbf((3, H))
        r_ids = torch.randint(0, E, (3, top_k), device=device, dtype=torch.int32)
        r_wts = torch.full((3, top_k), 1.0 / top_k, device=device, dtype=torch.float32)
        nv = torch.tensor([3], dtype=torch.int32, device=device)

        outs = {}
        for tag, sw, la, lb, ee, wrd, wrn, qdw, qnw in [
            ("bf16", shared_bf16, lora_a, lora_b, e_emb, w_rd, w_rn, q_dw, q_nw),
            ("int8", shared_i8, quantize_rowwise_int8_packed(lora_a), quantize_rowwise_int8_packed(lora_b),
             quantize_rowwise_int8_packed(e_emb), quantize_rowwise_int8_packed(w_rd),
             quantize_rowwise_int8_packed(w_rn), quantize_rowwise_int8_packed(q_dw),
             quantize_rowwise_int8_packed(q_nw)),
        ]:
            feat = torch.zeros((2, 8, D), dtype=torch.bfloat16, device=device)
            logits = torch.zeros((2 * 8 * E + 4 * 8 * D + 2 * 8 * 512,), dtype=torch.float32, device=device)
            s_st = torch.zeros((8, D), dtype=torch.float32, device=device)
            kv_c = torch.zeros((L, 2, 8, D_attn), dtype=torch.float32, device=device)
            for l_idx in (0, 1):
                with torch.cuda.stream(compute_stream):
                    mod.tiered_moe_predict_shadow_recur_and_issue(
                        state[0], state[1], state[2], state[3], state[4],
                        state[5], state[6], state[7], state[8],
                        state[9], state[10], state[11], state[12],
                        state[13], state[14], state[15], state[16], state[17],
                        state[18], state[19], state[20], state[21],
                        h_in, r_ids, r_wts, nv, feat, logits, s_st, kv_c,
                        sw, la, lb, p_in_b, ee, film_g, film_b,
                        wrd, None, qdw, q_db,
                        l_idx, l_idx + 1, 0,
                        nv_fg, nv_fb, wrn, None, qnw, q_nb,
                        l_idx + 2, 0,
                        3, 0, 48, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0, 0,
                    )
                compute_stream.synchronize()
            # Run one scoring pass with m_dma=1, m_nvme=1 to populate logits_dma and logits_nvme
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_predict_shadow_recur_and_issue(
                    state[0], state[1], state[2], state[3], state[4],
                    state[5], state[6], state[7], state[8],
                    state[9], state[10], state[11], state[12],
                    state[13], state[14], state[15], state[16], state[17],
                    state[18], state[19], state[20], state[21],
                    h_in, r_ids, r_wts, nv, feat, logits, s_st, kv_c,
                    sw, la, lb, p_in_b, ee, film_g, film_b,
                    wrd, None, qdw, q_db,
                    1, 2, 1,
                    nv_fg, nv_fb, wrn, None, qnw, q_nb,
                    3, 1,
                    3, 0, 48, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0, 0,
                )
            compute_stream.synchronize()
            worker.wait_idle()
            outs[tag] = (logits[: 3 * E].clone(), logits[8 * E : 8 * E + 3 * E].clone())

        cos_d = torch.nn.functional.cosine_similarity(outs["bf16"][0].flatten(), outs["int8"][0].flatten(), dim=0).item()
        cos_n = torch.nn.functional.cosine_similarity(outs["bf16"][1].flatten(), outs["int8"][1].flatten(), dim=0).item()
        assert cos_d > 0.999, f"INT8 DMA logits cosine similarity too low: {cos_d}"
        assert cos_n > 0.999, f"INT8 NVMe logits cosine similarity too low: {cos_n}"
    finally:
        worker.stop()
        control.close()


def test_tiered_moe_cuda_exclusive_ram_full_coverage_skips_nvme(kernel_mod):
    """When total_ram < L*E covers every non-VRAM expert (v_warm + rcap == E), 100% live in VRAM+RAM."""
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E = 2, 32
    slab_bytes = 4096
    s_active = 8
    # bypass=8, persist_vram=32 -> vcap=16/layer, clean_ring=2 -> v_warm=14, need=18/layer.
    # ram_slots=36 (< L*E=64) gives rcap=18/layer so v_warm + rcap == 32 == E (zero disk-only experts).
    vram_slots = 8 + 32
    ram_slots = 36

    disk_slabs = torch.randint(0, 256, (L * E, slab_bytes), dtype=torch.uint8)
    control, device_pool, status_out, layer_weights, priority_order, state, _active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=vram_slots, s_active=s_active,
        ring_capacity=128, completion_slots=512,
    )
    worker = _HostTransferWorker(
        control=control, device_pool=device_pool, device_completions=state[1],
        disk_slabs=disk_slabs, host_pool_bytes=ram_slots * slab_bytes,
        ring_capacity=128, completion_slots=512, use_device_completions=True,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0
        meta = state[2].cpu().tolist()
        assert (meta[17], meta[21]) == (16, 16)
        assert (meta[19], meta[23]) == (18, 18)
        for l in range(L):
            v_l = state[3][l * E : (l + 1) * E].cpu().tolist()
            r_l = state[4][l * E : (l + 1) * E].cpu().tolist()
            assert all(s >= 0 for s in v_l[:14]) and all(s == -1 for s in v_l[14:])
            assert all(s == -1 for s in r_l[:14]) and all(s >= 0 for s in r_l[14:])

        # Direct prefetch with NVMe horizon enabled must skip NVMe warm completely when v_warm + rcap == E.
        logits_scratch = torch.zeros((2 * 8 * E,), dtype=torch.float32, device=device)
        h_in = torch.ones((2, 32), dtype=torch.bfloat16, device=device)
        w_router = torch.ones((E, 32), dtype=torch.bfloat16, device=device)
        cmds_before = len(worker.commands_seen)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_direct_prefetch(
                *state, h_in, None, logits_scratch,
                w_router, None, 1, 0,
                w_router, None, 1, 8,
                2, 0, 48,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        assert len(worker.commands_seen) == cmds_before
    finally:
        worker.stop()
        control.close()


def test_tiered_moe_cuda_wait_only_and_direct_pool_decode_parity(kernel_mod):
    """Verify tiered_moe_wait_only + b12x::nvfp4_decode_tc_direct_pool matches dense NVFP4 decode MoE."""
    if torch.cuda.get_device_capability(0)[0] < 12:
        pytest.skip("SM120+ required")
    from b12x.moe._shared.kernels.nvfp4_decode_tc import (
        launch_nvfp4_decode_tc,
        nvfp4_decode_tc_scratch_layout,
    )

    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E, K, inter, top_k = 1, 16, 512, 256, 4
    b_w1 = 2 * inter * (K // 2)
    b_w2 = K * (inter // 2)
    b_w1s = 2 * inter * (K // 16)
    b_w2s = K * (inter // 16)
    slab_bytes = ((b_w1 + b_w2 + b_w1s + b_w2s + 4095) // 4096) * 4096
    s_active = 16
    vram_slots = 16  # full-resident

    g = torch.Generator(device=device).manual_seed(4242)
    w1_fp4 = torch.randint(0, 256, (E, 2 * inter, K // 2), dtype=torch.uint8, device=device, generator=g)
    w2_fp4 = torch.randint(0, 256, (E, K, inter // 2), dtype=torch.uint8, device=device, generator=g)
    w1_s = torch.randint(48, 80, (E, 2 * inter, K // 16), dtype=torch.uint8, device=device, generator=g)
    w2_s = torch.randint(48, 80, (E, K, inter // 16), dtype=torch.uint8, device=device, generator=g)
    a1_g = torch.full((E,), 1.0, dtype=torch.float32, device=device)
    w1_a = torch.full((E,), 0.02, dtype=torch.float32, device=device)
    a2_g = torch.full((E,), 1.0, dtype=torch.float32, device=device)
    w2_a = torch.full((E,), 0.02, dtype=torch.float32, device=device)

    disk_slabs = torch.zeros((E, slab_bytes), dtype=torch.uint8)
    disk_slabs[:, 0:b_w1].copy_(w1_fp4.reshape(E, b_w1).cpu())
    disk_slabs[:, b_w1 : b_w1 + b_w2].copy_(w2_fp4.reshape(E, b_w2).cpu())
    disk_slabs[:, b_w1 + b_w2 : b_w1 + b_w2 + b_w1s].copy_(w1_s.reshape(E, b_w1s).cpu())
    disk_slabs[:, b_w1 + b_w2 + b_w1s : b_w1 + b_w2 + b_w1s + b_w2s].copy_(w2_s.reshape(E, b_w2s).cpu())

    control, device_pool, status_out, layer_weights, priority_order, state, active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=vram_slots, s_active=s_active,
    )
    worker = _HostTransferWorker(
        control=control, device_pool=device_pool, device_completions=state[1],
        disk_slabs=disk_slabs, host_pool_bytes=0,
        ring_capacity=64, completion_slots=256, use_device_completions=True,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, E, E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0

        for m in (1, 6):
            a = torch.randn((m, K), dtype=torch.bfloat16, device=device, generator=g) * 0.5
            r_ids = torch.stack([torch.randperm(E, device=device, generator=g)[:top_k] for _ in range(m)]).to(torch.int32)
            r_wts = torch.softmax(torch.randn((m, top_k), dtype=torch.float32, device=device, generator=g), dim=-1)
            local_ids = torch.empty_like(r_ids)
            local_wts = torch.empty_like(r_wts)
            _, req_bytes = nvfp4_decode_tc_scratch_layout(m, K, inter, top_k)
            scratch = torch.empty((req_bytes,), dtype=torch.uint8, device=device)
            out_dp = torch.empty((m, K), dtype=torch.bfloat16, device=device)
            out_ref = torch.empty((m, K), dtype=torch.bfloat16, device=device)

            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_demand_and_remap(
                    *state, r_ids, r_wts, None, local_ids, local_wts, *active,
                    0, E, s_active, -1, -1,
                )
                mod.tiered_moe_wait_only(
                    state[0], state[1], state[2],
                    state[3], state[4], state[5], state[6],
                    state[9], state[10],
                    state[13], state[16], state[18], state[20],
                    active[0], active[1], active[3], active[4],
                    0, E,
                )
                torch.ops.b12x.nvfp4_decode_tc_direct_pool(
                    a, local_ids, local_wts, device_pool,
                    active[0], active[1], active[2],
                    a1_g, w1_a, a2_g, w2_a,
                    scratch, out_dp,
                    E, inter, slab_bytes,
                    0, b_w1, b_w1 + b_w2, b_w1 + b_w2 + b_w1s,
                    "w13", 1.0e30, False,
                )
                launch_nvfp4_decode_tc(
                    a=a, topk_ids=r_ids, topk_weights=r_wts,
                    w1_base=w1_fp4, w1s_base=w1_s, w2_base=w2_fp4, w2s_base=w2_s,
                    w1_alphas=w1_a, w2_alphas=w2_a, a1_gscale=a1_g, a2_gscale=a2_g,
                    scratch=scratch, output=out_ref, num_experts=E, inter=inter,
                    w13_layout="w13", fast_math=True,
                )
            compute_stream.synchronize()
            cos = torch.nn.functional.cosine_similarity(
                out_dp.float().flatten(), out_ref.float().flatten(), dim=0
            ).item()
            max_abs = float(out_ref.float().abs().max().item())
            max_diff = float((out_dp.float() - out_ref.float()).abs().max().item())
            assert cos > 0.99999, f"direct-pool decode parity cosine too low: {cos}"
            # BF16 atomicAdd across top_k experts can differ by up to 1-2 ULPs of the peak addend.
            assert max_diff <= max(2e-2, 0.01 * max_abs), f"max_diff={max_diff} vs max_abs={max_abs}"
    finally:
        worker.stop()
        control.close()


def test_tiered_moe_cuda_prefill_next_tile_async_prefetch(kernel_mod):
    """Prefetching tile k+1 before tile k compute turns tile k+1 misses into zero-demand hits."""
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E = 1, 16
    b_w1, b_w2, b_w1s, b_w2s = 1024, 1024, 512, 512
    slab_bytes = 4096
    s_active = 8
    vram_slots = 10  # bypass=8, persist_vram=2 -> experts 0,1 in VRAM; 2..15 in RAM
    ram_slots = 14   # exclusive RAM holds all 14 remaining experts [2..15]

    gen = torch.Generator().manual_seed(555)
    disk_slabs = torch.randint(0, 256, (E, slab_bytes), dtype=torch.uint8, generator=gen)
    layer_scales = tuple(torch.arange(E, dtype=torch.float32, device=device) + 10.0 * k for k in range(4))
    control, device_pool, status_out, layer_weights, priority_order, state, active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=vram_slots, s_active=s_active,
        ring_capacity=128, completion_slots=512,
    )
    staging = [
        torch.zeros((s_active, b_w1), dtype=torch.uint8, device=device),
        torch.zeros((s_active, b_w2), dtype=torch.uint8, device=device),
        torch.zeros((s_active, b_w1s), dtype=torch.uint8, device=device),
        torch.zeros((s_active, b_w2s), dtype=torch.uint8, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
    ]
    worker = _HostTransferWorker(
        control=control, device_pool=device_pool, device_completions=state[1],
        disk_slabs=disk_slabs, host_pool_bytes=ram_slots * slab_bytes,
        ring_capacity=128, completion_slots=512, use_device_completions=True,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, E, E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0

        r_ids = torch.tensor([[e, (e + 1) % E] for e in range(E)], dtype=torch.int32, device=device)
        r_wts = torch.full_like(r_ids, 0.5, dtype=torch.float32)
        out_ids = torch.empty_like(r_ids)
        out_wts = torch.empty_like(r_wts)

        # Tile 0: [0, 8)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_demand_and_remap(*state, r_ids, r_wts, None, out_ids, out_wts, *active, 0, E, s_active, 0, 8)
            mod.tiered_moe_wait_and_gather(
                state[0], state[1], state[2], device_pool,
                state[3], state[4], state[5], state[6],
                state[9], state[10],
                state[13], state[16], state[18], state[20],
                *active, *staging, *layer_scales,
                0, E, slab_bytes, b_w1, b_w2, b_w1s, b_w2s,
            )
        compute_stream.synchronize()
        _assert_gathered_matches(
            layer=0, E=E, active_count=active[0].item(), active_ids=active[1][:active[0].item()].cpu().tolist(),
            disk_slabs=disk_slabs, layer_scales=layer_scales,
            staging=staging, b_w1=b_w1, b_w2=b_w2, b_w1s=b_w1s, b_w2s=b_w2s,
        )

        # Prefetch Tile 1 [8, 16) asynchronously right after Tile 0 wait_and_gather!
        cmds_before_pf = len(worker.commands_seen)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_prefill_prefetch_tile(
                state[0], state[1], state[2],
                state[3], state[4],
                state[5], state[6], state[7], state[8],
                state[9], state[10], state[11],
                state[13], state[14], state[15], state[16], state[17],
                state[18], state[19], state[20], state[21],
                r_ids, None, 0, E, 8, 16,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        pf_cmds = worker.commands_seen[cmds_before_pf:]
        assert len(pf_cmds) == 8
        assert all(op == OPCODE_HOST_TO_DEV and 8 <= ext < 16 for op, ext, _, _ in pf_cmds)

        # Tile 1 demand_and_remap + wait_and_gather must issue ZERO new transfer commands!
        cmds_before_t1 = len(worker.commands_seen)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_demand_and_remap(*state, r_ids, r_wts, None, out_ids, out_wts, *active, 0, E, s_active, 8, 16)
            mod.tiered_moe_wait_and_gather(
                state[0], state[1], state[2], device_pool,
                state[3], state[4], state[5], state[6],
                state[9], state[10],
                state[13], state[16], state[18], state[20],
                *active, *staging, *layer_scales,
                0, E, slab_bytes, b_w1, b_w2, b_w1s, b_w2s,
            )
        compute_stream.synchronize()
        assert len(worker.commands_seen) == cmds_before_t1
        assert active[0].item() == 8
        _assert_gathered_matches(
            layer=0, E=E, active_count=8, active_ids=active[1][:8].cpu().tolist(),
            disk_slabs=disk_slabs, layer_scales=layer_scales,
            staging=staging, b_w1=b_w1, b_w2=b_w2, b_w1s=b_w1s, b_w2s=b_w2s,
        )
    finally:
        worker.stop()
        control.close()


def test_tiered_moe_cuda_demand_and_wait_single_kernel_and_m1_fast_path(kernel_mod):
    """Verify tiered_moe_demand_and_wait handles M=1 fast path (valid, masked, duplicate, n_tok=0) and inline waits."""
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E, slab_bytes, s_active = 1, 16, 4096, 8

    gen = torch.Generator().manual_seed(777)
    disk_slabs = torch.randint(0, 256, (E, slab_bytes), dtype=torch.uint8, generator=gen)

    # 1. Full-resident M=1 fast path (valid, duplicate, masked, and n_tok=0).
    control, device_pool, status_out, layer_weights, priority_order, state, active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=E, s_active=s_active,
        ring_capacity=64, completion_slots=256,
    )
    worker = _HostTransferWorker(
        control=control, device_pool=device_pool, device_completions=state[1],
        disk_slabs=disk_slabs, host_pool_bytes=0,
        ring_capacity=64, completion_slots=256, use_device_completions=True,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, E, E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0
        assert state[2][12].item() == 1
        step_before = state[2][7].item()
        cmds_before = len(worker.commands_seen)

        # Duplicate + masked route in one token: [5, 2, 5, -1].
        r_ids = torch.tensor([[5, 2, 5, -1]], dtype=torch.int32, device=device)
        r_wts = torch.tensor([[0.4, 0.3, 0.2, 0.1]], dtype=torch.float32, device=device)
        out_ids = torch.empty_like(r_ids)
        out_wts = torch.empty_like(r_wts)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_demand_and_wait(*state, r_ids, r_wts, None, out_ids, out_wts, *active, 0, E, s_active, -1, -1)
        compute_stream.synchronize()

        assert state[2][7].item() == step_before, "full_resident M=1 fast path must not mutate dir_meta[7]"
        assert len(worker.commands_seen) == cmds_before
        assert active[0].item() == 2
        assert active[1][:2].cpu().tolist() == [5, 2]
        assert out_ids[0].cpu().tolist() == [0, 1, 0, 0]
        assert out_wts[0].cpu().tolist() == pytest.approx([0.4, 0.3, 0.2, 0.0])
        assert active[2][0].item() == state[3][5].item()
        assert active[2][1].item() == state[3][2].item()

        # n_tok == 0 must zero output weights and set active_count == 0.
        nv_zero = torch.tensor([0], dtype=torch.int32, device=device)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_demand_and_wait(*state, r_ids, r_wts, nv_zero, out_ids, out_wts, *active, 0, E, s_active, -1, -1)
        compute_stream.synchronize()
        assert active[0].item() == 0
        assert out_wts[0].cpu().tolist() == [0.0, 0.0, 0.0, 0.0]
    finally:
        worker.stop()
        control.close()

    # 2. Partial-VRAM demand_and_wait must submit misses and retire them inline in one kernel.
    control2, device_pool2, status_out2, lw2, po2, state2, active2 = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=12, s_active=s_active,
        ring_capacity=64, completion_slots=256,
    )
    worker2 = _HostTransferWorker(
        control=control2, device_pool=device_pool2, device_completions=state2[1],
        disk_slabs=disk_slabs, host_pool_bytes=E * slab_bytes,
        ring_capacity=64, completion_slots=256, use_device_completions=True,
    )
    worker2.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state2[0], state2[1], state2[2], lw2, po2,
                *state2[3:], status_out2, L, E, slab_bytes, E, E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out2.item() == 0
        assert state2[2][12].item() == 0

        # Request cold experts [10, 11, 12, 13] via fused demand_and_wait.
        r_ids = torch.tensor([[10, 11, 12, 13]], dtype=torch.int32, device=device)
        r_wts = torch.full((1, 4), 0.25, dtype=torch.float32, device=device)
        out_ids = torch.empty_like(r_ids)
        out_wts = torch.empty_like(r_wts)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_demand_and_wait(*state2, r_ids, r_wts, None, out_ids, out_wts, *active2, 0, E, s_active, -1, -1)
        compute_stream.synchronize()

        assert active2[0].item() == 4
        for i, e in enumerate((10, 11, 12, 13)):
            slot = int(active2[2][i].item())
            assert torch.equal(device_pool2[slot].cpu(), disk_slabs[e])
            assert state2[5][e].item() == -1, "inline wait must retire inflight_slot"
    finally:
        worker2.stop()
        control2.close()


def test_tiered_moe_cuda_congestion_throttling_and_static_layer_skip(kernel_mod):
    """Verify closed-loop queue throttling at E=512 and static-residency layer skip."""
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E, H, R = 2, 512, 32, 32
    slab_bytes, s_active = 4096, 128
    # Layer 0 weight=0.95 -> all 512 experts resident in VRAM; Layer 1 weight=0.05 -> partial VRAM + disk.
    vram_slots = s_active + 600
    ram_slots = 0

    disk_slabs = torch.randint(0, 256, (L * E, slab_bytes), dtype=torch.uint8, generator=torch.Generator().manual_seed(512))
    control, device_pool, status_out, _, priority_order, state, _active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=vram_slots, s_active=s_active,
        ring_capacity=256, completion_slots=1024,
    )
    layer_weights = torch.tensor([0.95, 0.05], dtype=torch.float32, device=device)
    worker = _HostTransferWorker(
        control=control, device_pool=device_pool, device_completions=state[1],
        disk_slabs=disk_slabs, host_pool_bytes=ram_slots * slab_bytes,
        ring_capacity=256, completion_slots=1024, use_device_completions=True,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0
        # Confirm layer 0 is 100% resident in VRAM (`vcap == E`, `rcap == 0`), layer 1 is partial.
        assert state[2][16 + 1].item() == E
        assert state[2][16 + 3].item() == 0
        assert state[2][16 + 4 + 1].item() < E

        h_in = torch.ones((1, H), dtype=torch.bfloat16, device=device)
        nv = torch.tensor([1], dtype=torch.int32, device=device)
        feat_scratch = torch.zeros((2, 8, R), dtype=torch.bfloat16, device=device)
        logits_scratch = torch.zeros((2 * 8 * E,), dtype=torch.float32, device=device)
        fc1_w = torch.zeros((R, H), dtype=torch.bfloat16, device=device)
        fc1_b = torch.zeros((R,), dtype=torch.bfloat16, device=device)
        fc2_w = torch.zeros((E, R), dtype=torch.bfloat16, device=device)
        fc2_b = torch.full((E,), -5.0, dtype=torch.bfloat16, device=device)
        for e in range(400, 410):
            fc2_b[e] = 8.0
        w_router_zero = torch.zeros((E, H), dtype=torch.bfloat16, device=device)

        # 1. Layer 0 is statically 100% resident -> embed_prefetch issues 0 commands.
        cmds_before = len(worker.commands_seen)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_embed_prefetch(
                *state, h_in, nv, feat_scratch, logits_scratch,
                fc1_w, fc1_b, fc2_w, fc2_b, w_router_zero, None,
                0, 16, 0, 1, 0, 48, 1.0, 2.0, 0.0, 1, 10,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        assert len(worker.commands_seen) == cmds_before

        # 2. Layer 1 with synthetic saturation `active_inflight = 20` (>= nvme_cap=20) -> 0 commands!
        struct.pack_into("<Q", worker.host_buf, 248, 20)
        cmds_before = len(worker.commands_seen)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_embed_prefetch(
                *state, h_in, nv, feat_scratch, logits_scratch,
                fc1_w, fc1_b, fc2_w, fc2_b, w_router_zero, None,
                1, 16, 0, 1, 0, 48, 1.0, 2.0, 0.0, 1, 10,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        assert len(worker.commands_seen) == cmds_before, "saturated NVMe queue must pause speculative prefetch"

        # 3. Clear saturation (`active_inflight = 0`) -> high-confidence predictions issue DISK_TO_DEV!
        struct.pack_into("<Q", worker.host_buf, 248, 0)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_embed_prefetch(
                *state, h_in, nv, feat_scratch, logits_scratch,
                fc1_w, fc1_b, fc2_w, fc2_b, w_router_zero, None,
                1, 16, 0, 1, 0, 48, 1.0, 2.0, 0.0, 1, 10,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        assert len(worker.commands_seen) > cmds_before
    finally:
        worker.stop()
        control.close()


def test_tiered_moe_cuda_nvfp4_direct_pool_zero_staging_decode_and_prefill_parity(tmp_path, kernel_cache_dir):
    """Verify SM120 NVFP4 direct-pool decode + resident-first prefill allocate 0 B staging and match b12x across all 3 tiers."""
    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device)[0] < 12:
        pytest.skip("SM120+ required for NVFP4 direct-pool kernels")

    from b12x.moe import fused_moe as moe
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.moe import PreparedRoutedExperts
    from hyperflare_recipes.components.tiered_moe_offload import (
        TieredExpertExtentPacker,
        TieredMoeConfig,
        TieredMoeRuntime,
    )

    L, E, H, I_local, top_k = 2, 24, 512, 256, 4
    torch.manual_seed(123)

    plan = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=moe.ActivationSpec(mode="a4", nonlinearity="silu", io_dtype=torch.bfloat16),
        geometry=moe.MoEGeometry(num_experts=E, hidden_size=H, intermediate_size=I_local),
    )

    ref_experts = []
    for _ in range(L):
        packed = moe.PackedWeights(
            w13=torch.randint(0, 256, (E, 2 * I_local, H // 2), dtype=torch.uint8, device=device),
            w2=torch.randint(0, 256, (E, H, I_local // 2), dtype=torch.uint8, device=device),
            w13_block_scales=torch.randint(36, 68, (E, 2 * I_local, H // 16), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn),
            w2_block_scales=torch.randint(36, 68, (E, H, I_local // 16), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn),
            w13_global_scales=torch.full((E,), 1.0, dtype=torch.float32, device=device),
            w2_global_scales=torch.full((E,), 1.0, dtype=torch.float32, device=device),
            input_scale=torch.full((E,), 1.0, dtype=torch.float32, device=device),
            intermediate_scale=torch.full((E,), 1.0, dtype=torch.float32, device=device),
        )
        ref_experts.append(moe.prepare_weights(plan=plan, weights=packed))

    cfg = TieredMoeConfig(
        num_layers=L, num_experts=E, hidden_size=H, intermediate_size=I_local, top_k=top_k,
        extents_dir=tmp_path / "nvfp4_dp_ext", predictor_mode="none",
        s_active_decode=8, s_active_prefill=16, max_decode_tokens=4,
    )
    packer = TieredExpertExtentPacker(cfg)
    scales = [packer.ingest_layer(l, ref_experts[l], device=device) for l in range(L)]
    routers = tuple(torch.randn((E, H), dtype=torch.bfloat16, device=device) * 0.05 for _ in range(L))
    rt = TieredMoeRuntime(
        cfg, packer, router_weights=routers, router_biases=None,
        device=device, kernel_cache=kernel_cache_dir, core_storage=None,
    )
    try:
        assert rt.direct_pool_nvfp4 is True
        assert rt.staging_tensors == []
        assert rt.staged_experts_weights is None
        assert rt.stg_w1 is None
        assert rt.prefill_wave_cap == 8

        slab_bytes = rt.layout.slab_bytes
        seg_raw = [p.read_bytes() for p in rt.seg_paths]
        dir_raw = rt.dir_path.read_bytes()
        disk_slabs = torch.empty((L * E, slab_bytes), dtype=torch.uint8)
        for idx in range(L * E):
            seg_idx, _rsv, off, nb = struct.unpack_from("<IIQQ", dir_raw, idx * 24)
            disk_slabs[idx, :nb].copy_(torch.frombuffer(bytearray(seg_raw[seg_idx][off : off + nb]), dtype=torch.uint8))

        x_dec = torch.randn((1, H), dtype=torch.bfloat16, device=device) * 0.25
        ids_dec = torch.tensor([[1, 7, 15, 23]], dtype=torch.int32, device=device)
        wts_dec = torch.tensor([[0.35, 0.25, 0.25, 0.15]], dtype=torch.float32, device=device)
        out_dec_ref = torch.empty((1, H), dtype=torch.bfloat16, device=device)
        out_dec_off = torch.empty((1, H), dtype=torch.bfloat16, device=device)

        T_pre = 36
        x_pre = torch.randn((T_pre, H), dtype=torch.bfloat16, device=device) * 0.25
        ids_pre = torch.stack(
            [torch.randperm(E, device=device)[:top_k].to(torch.int32) for _ in range(T_pre)],
            dim=0,
        )
        wts_pre = torch.softmax(torch.randn((T_pre, top_k), dtype=torch.float32, device=device), dim=-1)
        out_pre_ref = torch.empty((T_pre, H), dtype=torch.bfloat16, device=device)
        out_pre_off = torch.empty((T_pre, H), dtype=torch.bfloat16, device=device)

        with RecordedPreparationSession(
            device=device,
            checkpoint="nvfp4-direct-pool-parity",
            workload_schema="nvfp4-direct-pool",
            numerical_policy="default",
            autotune_effort="off",
        ) as session:
            arena = ScratchArena(device)
            session.register_scratch(arena)
            ref_dec = [
                PreparedRoutedExperts(
                    x_dec, ref_experts[l], ids_dec, wts_dec, out_dec_ref,
                    session=session, name=f"ref_dec_l{l}", workspace=arena,
                ).functional(session=session)
                for l in range(L)
            ]
            off_dec = [
                PreparedRoutedExperts(
                    x_dec, scales[l], ids_dec, wts_dec, out_dec_off,
                    session=session, name=f"off_dec_l{l}", workspace=arena,
                ).functional(session=session)
                for l in range(L)
            ]
            ref_pre = [
                PreparedRoutedExperts(
                    x_pre, ref_experts[l], ids_pre, wts_pre, out_pre_ref,
                    session=session, name=f"ref_pre_l{l}", workspace=arena,
                ).functional(session=session)
                for l in range(L)
            ]
            off_pre = [
                PreparedRoutedExperts(
                    x_pre, scales[l], ids_pre, wts_pre, out_pre_off,
                    session=session, name=f"off_pre_l{l}", workspace=arena,
                ).functional(session=session)
                for l in range(L)
            ]
            session.tune(show_progress=False)
            session.freeze()

            # Confirm zero staging buffers were allocated even after preparing decode and prefill ops.
            assert rt.staging_tensors == []
            assert rt.staged_experts_weights is None
            for l in range(L):
                assert off_dec[l]._use_direct_pool_decode is True
                assert off_dec[l].staged is None
                assert off_pre[l]._use_direct_pool_prefill is True
                assert off_pre[l].staged is None

            compute_stream = torch.cuda.Stream(device=device)
            # Test across 3 residency regimes: 100% VRAM, partial VRAM + RAM, and 0% persistent VRAM (pure bypass).
            for regime, vram_slots, ram_slots in (
                ("full_vram", L * E, 0),
                ("partial_vram_ram", 16 + 16, 24),
                ("pure_bypass_disk", 16, 0),
            ):
                worker = _HostTransferWorker(
                    control=rt.control_region,
                    device_pool=rt.device_pool[:vram_slots],
                    device_completions=rt.device_completions,
                    disk_slabs=disk_slabs,
                    host_pool_bytes=ram_slots * slab_bytes,
                    ring_capacity=cfg.ring_capacity,
                    completion_slots=cfg.completion_slots,
                    use_device_completions=True,
                )
                worker.start()
                try:
                    with torch.cuda.stream(compute_stream):
                        rt.mod.tiered_moe_init(
                            rt.control_tensor, rt.device_completions, rt.dir_meta,
                            rt.layer_weights, rt.priority_order,
                            rt.vram_slot, rt.ram_slot,
                            rt.inflight_slot, rt.inflight_is_bypass, rt.inflight_comp, rt.inflight_cookie,
                            rt.ram_inflight_slot, rt.ram_inflight_comp, rt.ram_inflight_cookie,
                            rt.admit_score,
                            rt.vram_owner, rt.vram_last_use, rt.vram_pin_step, rt.vram_slot_comp, rt.vram_slot_cookie,
                            rt.ram_owner, rt.ram_last_use, rt.ram_slot_comp, rt.ram_slot_cookie,
                            rt.init_status,
                            L, E, slab_bytes, rt.max_vram_slots, rt.max_ram_slots, 16, 16,
                        )
                    compute_stream.synchronize()
                    assert int(rt.init_status.item()) == 0
                    cmds_after_init = len(worker.commands_seen)

                    for l in range(L):
                        with torch.cuda.stream(compute_stream):
                            y_dec_ref = ref_dec[l](x_dec, ids_dec, wts_dec)
                            y_dec_off = off_dec[l](x_dec, ids_dec, wts_dec)
                            y_pre_ref = ref_pre[l](x_pre, ids_pre, wts_pre)
                            y_pre_off = off_pre[l](x_pre, ids_pre, wts_pre)
                        compute_stream.synchronize()

                        cos_dec = torch.nn.functional.cosine_similarity(
                            y_dec_off.float().reshape(-1), y_dec_ref.float().reshape(-1), dim=0
                        ).item()
                        assert cos_dec >= 0.9995, f"{regime} L{l} decode cos={cos_dec:.6f}"

                        cos_pre = torch.nn.functional.cosine_similarity(
                            y_pre_off.float().reshape(-1), y_pre_ref.float().reshape(-1), dim=0
                        ).item()
                        assert cos_pre >= 0.9999, f"{regime} L{l} prefill cos={cos_pre:.6f}"

                        # Verify partial num_valid_tokens and zero num_valid_tokens on prefill.
                        nv_part = torch.tensor([20], dtype=torch.int32, device=device)
                        with torch.cuda.stream(compute_stream):
                            y_part_off = off_pre[l](x_pre, ids_pre, wts_pre, num_valid_tokens=nv_part)
                            y_zero_off = off_pre[l](
                                x_pre, ids_pre, wts_pre,
                                num_valid_tokens=torch.tensor([0], dtype=torch.int32, device=device),
                            )
                        compute_stream.synchronize()
                        cos_part = torch.nn.functional.cosine_similarity(
                            y_part_off[:20].float().reshape(-1), y_pre_ref[:20].float().reshape(-1), dim=0
                        ).item()
                        assert cos_part >= 0.9999, f"{regime} L{l} prefill partial cos={cos_part:.6f}"
                        assert torch.all(y_part_off[20:] == 0), f"{regime} L{l} invalid rows must be zero"
                        assert torch.all(y_zero_off == 0), f"{regime} L{l} zero valid tokens must yield zero"

                    if regime == "full_vram":
                        assert len(worker.commands_seen) == cmds_after_init, "full_vram must issue 0 transfer commands"
                    else:
                        assert len(worker.commands_seen) > cmds_after_init, f"{regime} must issue bypass transfers"
                finally:
                    worker.stop()
    finally:
        rt.close()


def test_tiered_moe_cuda_completion_slot_partition_and_ring_coherency(kernel_mod):
    """Verify Demand vs Background completion-slot partitioning and full ring-command coherency."""
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E = 2, 16
    slab_bytes = 4096
    s_active = 4
    vram_slots = s_active + 4 * L  # 4 persistent VRAM slots/layer
    ram_slots = E * L              # all experts in RAM
    comp_slots = 256               # [0, 128) PRIO_DEMAND, [128, 256) PRIO_PREFETCH/PRIO_WARM
    half = comp_slots // 2

    disk_slabs = torch.randint(0, 256, (L * E, slab_bytes), dtype=torch.uint8)
    control, device_pool, status_out, layer_weights, priority_order, state, active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=vram_slots, s_active=s_active,
        ring_capacity=64, completion_slots=comp_slots,
    )
    worker = _HostTransferWorker(
        control=control, device_pool=device_pool, device_completions=state[1],
        disk_slabs=disk_slabs, host_pool_bytes=ram_slots * slab_bytes,
        ring_capacity=64, completion_slots=comp_slots, use_device_completions=True,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0

        # Interleave demand transfers (PRIO_DEMAND) and background prefetches (PRIO_PREFETCH)
        # across > 128 demand transfers so the demand partition wraps cleanly without touching [128, 256).
        logits_scratch = torch.zeros((2 * 8 * E,), dtype=torch.float32, device=device)
        h_in = torch.ones((1, 16), dtype=torch.bfloat16, device=device)
        w_router = torch.zeros((E, 16), dtype=torch.bfloat16, device=device)
        out_ids = torch.zeros((1, 2), dtype=torch.int32, device=device)
        out_wts = torch.zeros((1, 2), dtype=torch.float32, device=device)

        for step in range(80):
            e_a = 4 + (step * 2) % (E - 4)
            e_b = 4 + (step * 2 + 1) % (E - 4)
            r_ids = torch.tensor([[e_a, e_b]], dtype=torch.int32, device=device)
            r_wts = torch.tensor([[0.5, 0.5]], dtype=torch.float32, device=device)
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_demand_and_remap(
                    *state, r_ids, r_wts, None, out_ids, out_wts, *active,
                    0, E, s_active, -1, -1,
                )
                mod.tiered_moe_wait_only(
                    state[0], state[1], state[2],
                    state[3], state[4], state[5], state[6],
                    state[9], state[10],
                    state[13], state[16], state[18], state[20],
                    active[0], active[1], active[3], active[4], 0, E,
                )
            compute_stream.synchronize()
            # Trigger background prefetch on layer 1 for a cold expert
            w_router.zero_()
            w_router[4 + (step % (E - 4)), :] = 10.0
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_direct_prefetch(
                    *state, h_in, None, logits_scratch,
                    w_router, None, 1, 2,
                    w_router, None, 1, 0,
                    1, 0, 16,
                )
            compute_stream.synchronize()
            worker.wait_idle()

        demand_slots = [cs for (_, prio, cs, _, _) in worker.command_meta if prio == PRIO_DEMAND]
        bg_slots = [cs for (_, prio, cs, _, _) in worker.command_meta if prio in (PRIO_PREFETCH, PRIO_WARM)]
        assert len(demand_slots) >= 130, f"expected >= 130 demand commands, got {len(demand_slots)}"
        assert len(bg_slots) >= 8, f"expected >= 8 background commands, got {len(bg_slots)}"
        assert all(0 <= cs < half for cs in demand_slots), f"demand leaked outside [0, {half}): {demand_slots[:16]}"
        assert all(half <= cs < comp_slots for cs in bg_slots), f"bg leaked outside [{half}, {comp_slots}): {bg_slots[:16]}"
        # Verify wrap-around occurred in the demand partition and all ring metadata is coherent
        assert len(set(demand_slots)) == half
        prev_sig = 0
        for op, prio, cs, sig, res in worker.command_meta:
            assert op in (OPCODE_DISK_TO_HOST, OPCODE_HOST_TO_DEV, OPCODE_DISK_TO_DEV, OPCODE_DEV_TO_HOST)
            assert res == 0
            assert sig > prev_sig
            prev_sig = sig
    finally:
        worker.stop()
        control.close()
