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
    ram_slots = 10   # inclusive partial -> rcap=[5, 5], experts [5..7] stay disk-only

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
        assert all(s >= 0 for s in ram_slot_l0[:5]) and all(s == -1 for s in ram_slot_l0[5:])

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
        assert all(op == OPCODE_DISK_TO_DEV and h_off != BOUNCE_HOST_OFFSET for op, _, h_off, _ in new_cmds)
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
    from hyperflare_recipes.components.tiered_moe_offload import (
        _create_dedicated_stream,
        _op_fork_direct_prefetch,
        _op_join_predict,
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


def _ref_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    r = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    return xf * r * w.float()


def _ref_shadow_init_ctx(
    ctx_in: torch.Tensor | None,
    *,
    ctx_norm_w: torch.Tensor,
    ctx_fc1_w: torch.Tensor,
    ctx_fc1_b: torch.Tensor,
    ctx_fc2_w: torch.Tensor,
    ctx_fc2_b: torch.Tensor,
    ctx_h0_gate: torch.Tensor | None,
    ctx_h0_null: torch.Tensor | None,
    da_nw: torch.Tensor,
    da_kvw: torch.Tensor,
    ctx_mode: int,
    t_count: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Pure-PyTorch FP32 reference for tiered_moe_shadow_init_ctx."""
    if ctx_in is not None:
        xn = _ref_rms_norm(ctx_in, ctx_norm_w)
        a = torch.nn.functional.silu(xn @ ctx_fc1_w.float().T + ctx_fc1_b.float())
        s_ctx = a @ ctx_fc2_w.float().T + ctx_fc2_b.float()
        # Matches shadow_depth_attn_qkv_kernel's BF16 activation staging into shared memory.
        x_da = _ref_rms_norm(s_ctx, da_nw).to(torch.bfloat16).float()
        d_attn = da_kvw.shape[0] // 2
        k0 = x_da @ da_kvw[:d_attn].float().T
        v0 = x_da @ da_kvw[d_attn:].float().T
        if ctx_mode == 1:
            s_state = s_ctx.clone()
        elif ctx_mode == 2:
            g = ctx_h0_gate.float() if ctx_h0_gate is not None else torch.ones_like(s_ctx[0])
            s_state = s_ctx * g[None, :]
        else:
            s_state = None
        return k0, v0, s_state
    if ctx_mode == 1 and ctx_h0_null is not None:
        return None, None, ctx_h0_null.float()[None, :].expand(t_count, -1).clone()
    return None, None, None


def _ref_shadow_recur_step(
    h_in: torch.Tensor,
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    *,
    shared_w: list[torch.Tensor],
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    p_in_b: torch.Tensor,
    e_emb: torch.Tensor,
    film_g: torch.Tensor,
    film_b: torch.Tensor,
    w_router_dma: torch.Tensor,
    q_dma_w: torch.Tensor,
    q_dma_b: torch.Tensor,
    s_prev: torch.Tensor | None,
    kv_slots: dict[int, tuple[torch.Tensor, torch.Tensor]],
    layer: int,
    kv_slot_offset: int,
    start_slot: int,
    run_l0_gru: int,
    l0_add_ctx: int,
    inv_h_scale: float = 1.0,
    gamma_dma: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch FP32 reference for one ShadowRecurDepthAttn layer step."""
    t_cnt = h_in.shape[0]
    hf = h_in.float()
    a_in = hf @ lora_a.float().T
    e_in = (route_weights.float().unsqueeze(-1) * e_emb[route_ids.long()].float()).sum(dim=1)
    u = (
        inv_h_scale * (hf @ shared_w[0].float().T)
        + a_in @ lora_b.float().T
        + e_in @ shared_w[1].float().T
        + p_in_b.float()
    )

    do_gru = (layer > 0) or (run_l0_gru != 0)
    do_l0_add = (layer == 0) and (not do_gru) and (l0_add_ctx != 0)
    if do_gru:
        assert s_prev is not None
        sn = _ref_rms_norm(s_prev, shared_w[2]).to(torch.bfloat16).float()
        un = _ref_rms_norm(u, shared_w[3]).to(torch.bfloat16).float()
        cat_su = torch.cat([sn, un], dim=-1)
        z = torch.sigmoid(cat_su @ shared_w[4].float().T + shared_w[5].float())
        r = torch.sigmoid(cat_su @ shared_w[6].float().T + shared_w[7].float())
        cand = torch.nn.functional.silu(
            torch.cat([(r * sn).to(torch.bfloat16).float(), un], dim=-1) @ shared_w[8].float().T + shared_w[9].float()
        )
        s = (1.0 - z) * s_prev + z * cand
    elif do_l0_add:
        assert s_prev is not None
        s = s_prev + u
    else:
        s = u

    kv_slot = layer + kv_slot_offset
    x_da = _ref_rms_norm(s, shared_w[10]).to(torch.bfloat16).float()
    d_attn = shared_w[11].shape[0]
    q = x_da @ shared_w[11].float().T
    k = x_da @ shared_w[12][:d_attn].float().T
    v = x_da @ shared_w[12][d_attn:].float().T
    kv_slots[kv_slot] = (k, v)

    qh = q.view(t_cnt, 4, 64)
    ks = torch.stack([kv_slots[j][0].view(t_cnt, 4, 64) for j in range(start_slot, kv_slot + 1)], dim=0)
    vs = torch.stack([kv_slots[j][1].view(t_cnt, 4, 64) for j in range(start_slot, kv_slot + 1)], dim=0)
    scores = torch.einsum("thd,jthd->thj", qh, ks) * 0.125
    probs = torch.softmax(scores, dim=-1)
    attn = torch.einsum("thj,jthd->thd", probs, vs).reshape(t_cnt, d_attn)
    cur = s + attn @ shared_w[13].float().T

    for bi in range(4):
        wi = 14 + bi * 6
        xn = _ref_rms_norm(cur, shared_w[wi + 0])
        xm = (xn * (1.0 + film_g[bi].float()) + film_b[bi].float()).to(torch.bfloat16).float()
        gate = torch.nn.functional.silu(xm @ shared_w[wi + 1].float().T + shared_w[wi + 2].float())
        up = xm @ shared_w[wi + 3].float().T + shared_w[wi + 4].float()
        cur = cur + (gate * up).to(torch.bfloat16).float() @ shared_w[wi + 5].float().T

    feat_dma = cur.to(torch.bfloat16)
    logits_dma = gamma_dma * (hf @ w_router_dma.float().T) + feat_dma.float() @ q_dma_w.float().T + q_dma_b.float()
    return s, feat_dma, logits_dma


def test_tiered_moe_cuda_shadow_slot0_and_ctx_modes_parity(kernel_mod):
    """Numerical parity for tiered_moe_shadow_init_ctx + Slot-0 depth attention across v1, has_ctx=0, and ctx_modes 0/1/2."""
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E, H, D, R_in, E_dim, D_attn, R_ctx, T = 6, 16, 64, 32, 16, 16, 256, 32, 3
    slab_bytes = 4096
    s_active = 4
    vram_slots = 4 + L * 2
    ram_slots = L * 6

    gen_cpu = torch.Generator().manual_seed(2026)
    disk_slabs = torch.randint(0, 256, (L * E, slab_bytes), dtype=torch.uint8, generator=gen_cpu)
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

        torch.manual_seed(1337)

        def _rand_bf16(shape, scale: float = 0.2) -> torch.Tensor:
            return (torch.randn(shape, device=device) * scale).to(torch.bfloat16).contiguous()

        shared_w = [
            _rand_bf16((D, H), 0.15),         # 0: p_in
            _rand_bf16((D, E_dim), 0.2),      # 1: e_up
            _rand_bf16((D,), 0.2) + 1.0,      # 2: gru_ns
            _rand_bf16((D,), 0.2) + 1.0,      # 3: gru_nu
            _rand_bf16((D, 2 * D), 0.15),     # 4: gru_gz_w
            _rand_bf16((D,), 0.1),            # 5: gru_gz_b
            _rand_bf16((D, 2 * D), 0.15),     # 6: gru_gr_w
            _rand_bf16((D,), 0.1),            # 7: gru_gr_b
            _rand_bf16((D, 2 * D), 0.15),     # 8: gru_gc_w
            _rand_bf16((D,), 0.1),            # 9: gru_gc_b
            _rand_bf16((D,), 0.2) + 1.0,      # 10: da_nw
            _rand_bf16((D_attn, D), 0.2),     # 11: da_qw
            _rand_bf16((2 * D_attn, D), 0.2), # 12: da_kvw
            _rand_bf16((D, D_attn), 0.15),    # 13: da_ow
        ]
        for _ in range(5):
            shared_w.extend([
                _rand_bf16((D,), 0.1) + 1.0,
                _rand_bf16((D, D), 0.15), _rand_bf16((D,), 0.1),
                _rand_bf16((D, D), 0.15), _rand_bf16((D,), 0.1),
                _rand_bf16((D, D), 0.15),
            ])
        assert len(shared_w) == 44

        layer_params = []
        for _ in range(2):
            layer_params.append(dict(
                lora_a=_rand_bf16((R_in, H), 0.15),
                lora_b=_rand_bf16((D, R_in), 0.2),
                p_in_b=_rand_bf16((D,), 0.1),
                e_emb=_rand_bf16((E, E_dim), 0.25),
                film_g=_rand_bf16((4, D), 0.2),
                film_b=_rand_bf16((4, D), 0.1),
                w_router_dma=_rand_bf16((E, H), 0.15),
                q_dma_w=_rand_bf16((E, D), 0.2),
                q_dma_b=_rand_bf16((E,), 0.1),
                h_in=_rand_bf16((T, H), 0.5),
            ))

        route_ids = torch.tensor([[0, 3], [2, 5], [1, 7]], dtype=torch.int32, device=device)
        route_weights = torch.tensor([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5]], dtype=torch.float32, device=device)
        nv = torch.tensor([T], dtype=torch.int32, device=device)

        ctx_in = _rand_bf16((T, H), 0.6)
        ctx_norm_w = (_rand_bf16((H,), 0.2) + 1.0).to(torch.bfloat16)
        ctx_fc1_w = _rand_bf16((R_ctx, H), 0.15)
        ctx_fc1_b = _rand_bf16((R_ctx,), 0.1)
        ctx_fc2_w = _rand_bf16((D, R_ctx), 0.2)
        ctx_fc2_b = _rand_bf16((D,), 0.1)
        ctx_h0_gate = _rand_bf16((D,), 0.4)
        ctx_h0_null = _rand_bf16((D,), 0.3)

        def _run_cuda_2layers(
            *,
            init_ctx: bool,
            ctx_tensor: torch.Tensor | None,
            ctx_mode: int,
            h0_gate: torch.Tensor | None,
            h0_null: torch.Tensor | None,
            kv_slot_offset: int,
            start_slot: int,
            run_l0_gru: int,
            l0_add_ctx: int,
            poison_slot0: bool = False,
        ):
            feat_scratch = torch.zeros((2, 8, D), dtype=torch.bfloat16, device=device)
            logits_scratch = torch.zeros((2 * 8 * E + 4 * 8 * D + 2 * 8 * 512,), dtype=torch.float32, device=device)
            shadow_state = torch.zeros((8, D), dtype=torch.float32, device=device)
            shadow_kv_cache = torch.zeros((L + 1, 2, 8, D_attn), dtype=torch.float32, device=device)
            if poison_slot0:
                shadow_kv_cache[0, 0].fill_(1e4)
                shadow_kv_cache[0, 1].fill_(-1e4)

            if init_ctx:
                with torch.cuda.stream(compute_stream):
                    mod.tiered_moe_shadow_init_ctx(
                        state[0], state[2], ctx_tensor, nv,
                        logits_scratch, shadow_state, shadow_kv_cache,
                        ctx_norm_w, ctx_fc1_w, ctx_fc1_b, ctx_fc2_w, ctx_fc2_b,
                        h0_gate, h0_null,
                        shared_w[10], shared_w[12],
                        ctx_mode, T,
                    )
                compute_stream.synchronize()

            slot0_k = shadow_kv_cache[0, 0, :T].clone()
            slot0_v = shadow_kv_cache[0, 1, :T].clone()
            states_out, feats_out, logits_out = [], [], []
            for l in (0, 1):
                lp = layer_params[l]
                with torch.cuda.stream(compute_stream):
                    mod.tiered_moe_predict_shadow_recur_and_issue(
                        state[0], state[1], state[2],
                        state[3], state[4],
                        state[5], state[6], state[7], state[8],
                        state[9], state[10], state[11], state[12],
                        state[13], state[14], state[15], state[16], state[17],
                        state[18], state[19], state[20], state[21],
                        lp["h_in"], route_ids, route_weights, nv,
                        feat_scratch, logits_scratch, shadow_state, shadow_kv_cache,
                        shared_w,
                        lp["lora_a"], lp["lora_b"], lp["p_in_b"], lp["e_emb"],
                        lp["film_g"], lp["film_b"],
                        lp["w_router_dma"], None, lp["q_dma_w"], lp["q_dma_b"],
                        l, l + 2, 4,
                        None, None, None, None, None, None,
                        -1, 0,
                        T, 0, 48, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0, 2,
                        kv_slot_offset, start_slot,
                        run_l0_gru if l == 0 else 0,
                        l0_add_ctx if l == 0 else 0,
                    )
                compute_stream.synchronize()
                worker.wait_idle()
                states_out.append(shadow_state[:T].clone())
                feats_out.append(feat_scratch[0, :T, :D].clone())
                logits_out.append(logits_scratch[: T * E].view(T, E).clone())
            return slot0_k, slot0_v, states_out, feats_out, logits_out

        def _assert_matches_ref(
            *,
            init_ctx: bool,
            ctx_tensor: torch.Tensor | None,
            ctx_mode: int,
            h0_gate: torch.Tensor | None,
            h0_null: torch.Tensor | None,
            kv_slot_offset: int,
            start_slot: int,
            run_l0_gru: int,
            l0_add_ctx: int,
            poison_slot0: bool = False,
        ):
            slot0_k, slot0_v, states, feats, logits = _run_cuda_2layers(
                init_ctx=init_ctx, ctx_tensor=ctx_tensor, ctx_mode=ctx_mode,
                h0_gate=h0_gate, h0_null=h0_null,
                kv_slot_offset=kv_slot_offset, start_slot=start_slot,
                run_l0_gru=run_l0_gru, l0_add_ctx=l0_add_ctx,
                poison_slot0=poison_slot0,
            )
            kv_ref: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            s_ref = None
            if init_ctx:
                k0_ref, v0_ref, s_ref = _ref_shadow_init_ctx(
                    ctx_tensor,
                    ctx_norm_w=ctx_norm_w, ctx_fc1_w=ctx_fc1_w, ctx_fc1_b=ctx_fc1_b,
                    ctx_fc2_w=ctx_fc2_w, ctx_fc2_b=ctx_fc2_b,
                    ctx_h0_gate=h0_gate, ctx_h0_null=h0_null,
                    da_nw=shared_w[10], da_kvw=shared_w[12],
                    ctx_mode=ctx_mode, t_count=T,
                )
                if k0_ref is not None and v0_ref is not None:
                    kv_ref[0] = (k0_ref, v0_ref)
                    torch.testing.assert_close(slot0_k, k0_ref, atol=2e-3, rtol=2e-3)
                    torch.testing.assert_close(slot0_v, v0_ref, atol=2e-3, rtol=2e-3)

            for l in (0, 1):
                lp = layer_params[l]
                s_ref, feat_ref, logit_ref = _ref_shadow_recur_step(
                    lp["h_in"], route_ids, route_weights,
                    shared_w=shared_w,
                    lora_a=lp["lora_a"], lora_b=lp["lora_b"], p_in_b=lp["p_in_b"], e_emb=lp["e_emb"],
                    film_g=lp["film_g"], film_b=lp["film_b"],
                    w_router_dma=lp["w_router_dma"], q_dma_w=lp["q_dma_w"], q_dma_b=lp["q_dma_b"],
                    s_prev=s_ref, kv_slots=kv_ref,
                    layer=l, kv_slot_offset=kv_slot_offset, start_slot=start_slot,
                    run_l0_gru=run_l0_gru if l == 0 else 0,
                    l0_add_ctx=l0_add_ctx if l == 0 else 0,
                )
                torch.testing.assert_close(states[l], s_ref, atol=3e-3, rtol=3e-3)
                torch.testing.assert_close(feats[l].float(), feat_ref.float(), atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(logits[l], logit_ref, atol=2e-2, rtol=2e-2)
            return states, feats, logits

        # 1. v1 mode (kv_slot_offset=0, start_slot=0)
        v1_states, v1_feats, v1_logits = _assert_matches_ref(
            init_ctx=False, ctx_tensor=None, ctx_mode=0, h0_gate=None, h0_null=None,
            kv_slot_offset=0, start_slot=0, run_l0_gru=0, l0_add_ctx=0,
        )

        # 2. has_ctx=0 with poisoned Slot 0 (kv_slot_offset=1, start_slot=1) -> bit-exact v1 parity, ZERO sink bleed!
        noctx_states, noctx_feats, noctx_logits = _assert_matches_ref(
            init_ctx=False, ctx_tensor=None, ctx_mode=0, h0_gate=None, h0_null=None,
            kv_slot_offset=1, start_slot=1, run_l0_gru=0, l0_add_ctx=0, poison_slot0=True,
        )
        for l in (0, 1):
            assert torch.equal(noctx_states[l], v1_states[l])
            assert torch.equal(noctx_feats[l], v1_feats[l])
            assert torch.equal(noctx_logits[l], v1_logits[l])

        # 3a. has_ctx=1, ctx_mode=0 (Slot-0 KV only)
        m0_states, _, m0_logits = _assert_matches_ref(
            init_ctx=True, ctx_tensor=ctx_in, ctx_mode=0, h0_gate=None, h0_null=None,
            kv_slot_offset=1, start_slot=0, run_l0_gru=0, l0_add_ctx=0,
        )
        assert not torch.allclose(m0_logits[0], v1_logits[0], atol=1e-3)

        # 3b. has_ctx=1, ctx_mode=1 (GRU at l=0 initialized from s_ctx)
        _assert_matches_ref(
            init_ctx=True, ctx_tensor=ctx_in, ctx_mode=1, h0_gate=None, h0_null=ctx_h0_null,
            kv_slot_offset=1, start_slot=0, run_l0_gru=1, l0_add_ctx=0,
        )

        # 3b-fallback. has_ctx=0, ctx_mode=1 with h0_null fallback + Slot 0 poisoned & masked out!
        _assert_matches_ref(
            init_ctx=True, ctx_tensor=None, ctx_mode=1, h0_gate=None, h0_null=ctx_h0_null,
            kv_slot_offset=1, start_slot=1, run_l0_gru=1, l0_add_ctx=0, poison_slot0=True,
        )

        # 3c. has_ctx=1, ctx_mode=2 (Slot-0 KV + gated residual s_0 = u_0 + g * s_ctx)
        _assert_matches_ref(
            init_ctx=True, ctx_tensor=ctx_in, ctx_mode=2, h0_gate=ctx_h0_gate, h0_null=None,
            kv_slot_offset=1, start_slot=0, run_l0_gru=0, l0_add_ctx=1,
        )

        # 3c-warmstart. ctx_mode=2 with h0_gate=0 keeps s_0 bit-identical to u_0 while still attending Slot 0!
        zero_gate = torch.zeros((D,), dtype=torch.bfloat16, device=device)
        ws_states, _, _ = _assert_matches_ref(
            init_ctx=True, ctx_tensor=ctx_in, ctx_mode=2, h0_gate=zero_gate, h0_null=None,
            kv_slot_offset=1, start_slot=0, run_l0_gru=0, l0_add_ctx=1,
        )
        assert torch.equal(ws_states[0], v1_states[0])

        # 4. v2 embed_prefetch with fc1_ctx_w + gamma_ctx numerical parity
        emb_in = _rand_bf16((T, H), 0.4)
        fc1_w = _rand_bf16((R_ctx, H), 0.15)
        fc1_ctx_w = _rand_bf16((R_ctx, H), 0.15)
        fc1_b = _rand_bf16((R_ctx,), 0.1)
        fc2_w = _rand_bf16((E, R_ctx), 0.2)
        fc2_b = _rand_bf16((E,), 0.1)
        w_router_e = _rand_bf16((E, H), 0.15)
        gamma_e, gamma_ctx = 0.8, 0.35
        feat_s = torch.zeros((2, 8, R_ctx), dtype=torch.bfloat16, device=device)
        logits_s = torch.zeros((2 * 8 * E,), dtype=torch.float32, device=device)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_embed_prefetch(
                state[0], state[1], state[2],
                state[3], state[4],
                state[5], state[6], state[7], state[8],
                state[9], state[10], state[11], state[12],
                state[13], state[14], state[15], state[16], state[17],
                state[18], state[19], state[20], state[21],
                emb_in, nv, feat_s, logits_s,
                fc1_w, fc1_b, fc2_w, fc2_b,
                w_router_e, None,
                0, 0, 0, T, 0, 48,
                gamma_e, 0.0, 0.0, 0, 2,
                ctx_in, fc1_ctx_w, gamma_ctx,
            )
        compute_stream.synchronize()
        feat_ref = torch.nn.functional.silu(
            emb_in.float() @ fc1_w.float().T + ctx_in.float() @ fc1_ctx_w.float().T + fc1_b.float()
        ).to(torch.bfloat16)
        logits_ref = (
            gamma_e * (emb_in.float() @ w_router_e.float().T)
            + gamma_ctx * (ctx_in.float() @ w_router_e.float().T)
            + feat_ref.float() @ fc2_w.float().T
            + fc2_b.float()
        )
        torch.testing.assert_close(feat_s[0, :T, :R_ctx].float(), feat_ref.float(), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(logits_s[: T * E].view(T, E), logits_ref, atol=2e-2, rtol=2e-2)
    finally:
        worker.stop()
        control.close()


def test_tiered_moe_cuda_ram_far_dma_and_live_tok_surv(kernel_mod):
    """Verify 100%-RAM ram_far_dma (embed_L2 + ShadowRecur k=4) and live tok_surv large-slab unlock."""
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)

    # 1. 100% RAM-resident (rcap == E): embed_L2 and ShadowRecur k=4 issue HOST_TO_DEV with 0 DISK_TO_HOST.
    L, E, H, D, R_in, E_dim, D_attn = 6, 16, 32, 32, 16, 16, 256
    slab_bytes, s_active = 4096, 4
    vram_slots, ram_slots = 4 + L * 2, L * E
    disk_slabs = torch.zeros((L * E, slab_bytes), dtype=torch.uint8)
    control, device_pool, status_out, layer_weights, priority_order, state, _ = _alloc_harness(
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

        feat_scratch = torch.zeros((2, 8, D), dtype=torch.bfloat16, device=device)
        logits_scratch = torch.zeros((2 * 8 * E + 4 * 8 * D + 2 * 8 * 512,), dtype=torch.float32, device=device)
        shadow_state = torch.zeros((8, D), dtype=torch.float32, device=device)
        shadow_kv_cache = torch.zeros((L, 2, 8, D_attn), dtype=torch.float32, device=device)
        tok_surv = torch.zeros((8,), dtype=torch.float32, device=device)
        h_in = torch.ones((1, H), dtype=torch.bfloat16, device=device)
        nv = torch.tensor([1], dtype=torch.int32, device=device)
        w_zero = torch.zeros((E, H), dtype=torch.bfloat16, device=device)
        fc1_w = torch.zeros((D, H), dtype=torch.bfloat16, device=device)
        fc1_b = torch.zeros((D,), dtype=torch.bfloat16, device=device)
        fc2_w = torch.zeros((E, D), dtype=torch.bfloat16, device=device)
        fc2_b = torch.full((E,), -5.0, dtype=torch.bfloat16, device=device)
        fc2_b[0] = 8.0
        fc2_b[9] = 8.0

        cmds0 = len(worker.commands_seen)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_embed_prefetch(
                state[0], state[1], state[2], state[3], state[4],
                state[5], state[6], state[7], state[8], state[9], state[10], state[11], state[12],
                state[13], state[14], state[15], state[16], state[17],
                state[18], state[19], state[20], state[21],
                h_in, nv, feat_scratch, logits_scratch,
                fc1_w, fc1_b, fc2_w, fc2_b, w_zero, None,
                2, 0, 4, 1, 0, 48, 1.0, 2.0, 2.0, 1, 2,
                None, None, 0.0, None, None, None, None, 1, tok_surv,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        cmds = worker.commands_seen[cmds0:]
        assert any(op == OPCODE_HOST_TO_DEV and ext == 2 * E + 9 for op, ext, _, _ in cmds)
        assert not any(op == OPCODE_DISK_TO_HOST for op, _, _, _ in cmds)
    finally:
        worker.stop()
        control.close()

    # 2. Large slab (>= 2 MiB): live tok_surv[5]=0.85 unlocks token t=5 (starved under fixed surv[5]=0.20 < 0.52).
    L2, E2, H2, D2 = 2, 16, 32, 16
    slab_lg = 2 * 1024 * 1024
    disk_lg = torch.zeros((L2 * E2, slab_lg), dtype=torch.uint8)

    def _run_large_slab(surv_vals):
        ctrl, dpool, st_out, lw, po, st, _ = _alloc_harness(
            device=device, L=L2, E=E2, slab_bytes=slab_lg, vram_slots=4 + L2 * 2, s_active=4,
            ring_capacity=128, completion_slots=512,
        )
        wrk = _HostTransferWorker(
            control=ctrl, device_pool=dpool, device_completions=st[1],
            disk_slabs=disk_lg, host_pool_bytes=L2 * E2 * slab_lg,
            ring_capacity=128, completion_slots=512, use_device_completions=True,
        )
        wrk.start()
        try:
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_init(
                    st[0], st[1], st[2], lw, po, *st[3:], st_out, L2, E2, slab_lg, L2 * E2, L2 * E2, 4, 4,
                )
            compute_stream.synchronize()
            ts = torch.zeros((8,), dtype=torch.float32, device=device)
            if surv_vals is not None:
                with torch.cuda.stream(compute_stream):
                    mod.tiered_moe_set_tok_surv(
                        st[2], ts, torch.tensor(surv_vals, dtype=torch.float32, device=device),
                        torch.tensor([len(surv_vals)], dtype=torch.int32, device=device),
                    )
            hx = torch.zeros((6, H2), dtype=torch.bfloat16, device=device)
            hx[5, 0] = 2.0
            f1w = torch.zeros((D2, H2), dtype=torch.bfloat16, device=device)
            f1w[0, 0] = 2.0
            f2w = torch.zeros((E2, D2), dtype=torch.bfloat16, device=device)
            f2w[12, 0] = 6.0
            f2b = torch.full((E2,), -6.0, dtype=torch.bfloat16, device=device)
            f2b[0] = 6.0
            f2b[1] = 6.0
            c0 = len(wrk.commands_seen)
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_embed_prefetch(
                    st[0], st[1], st[2], st[3], st[4],
                    st[5], st[6], st[7], st[8], st[9], st[10], st[11], st[12],
                    st[13], st[14], st[15], st[16], st[17],
                    st[18], st[19], st[20], st[21],
                    hx, torch.tensor([6], dtype=torch.int32, device=device),
                    torch.zeros((2, 8, D2), dtype=torch.bfloat16, device=device),
                    torch.zeros((2 * 8 * E2 + 4 * 8 * D2 + 2 * 8 * 512,), dtype=torch.float32, device=device),
                    f1w, torch.zeros((D2,), dtype=torch.bfloat16, device=device),
                    f2w, f2b, torch.zeros((E2, H2), dtype=torch.bfloat16, device=device), None,
                    0, 4, 0, 6, 0, 48, 0.0, 2.0, 2.0, 1, 2,
                    None, None, 0.0, None, None, None, None, 1, ts,
                )
            compute_stream.synchronize()
            wrk.wait_idle()
            return [(op, ext) for op, ext, _, _ in wrk.commands_seen[c0:]]
        finally:
            wrk.stop()
            ctrl.close()

    assert not any(ext == 12 for _, ext in _run_large_slab(None))
    assert any(op == OPCODE_HOST_TO_DEV and ext == 12 for op, ext in _run_large_slab([1.0, 0.95, 0.92, 0.90, 0.88, 0.85]))
    assert not any(ext == 12 for _, ext in _run_large_slab([1.0, 0.95, 0.92, 0.90, 0.88, 0.0]))


def test_tiered_moe_cuda_int8_mma_slot0_and_ram_far_dma(kernel_mod):
    """Verify SM120 INT8 Tensor Core ShadowRecur with Slot-0 ctx modes (0/1/2), BF16+INT8 routers, and ram_far_dma."""
    from hyperflare_recipes.components.tiered_moe_offload import quantize_rowwise_int8_packed

    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E, H, D, R_in, E_dim, D_attn, R_ctx, T, top_k = 6, 64, 128, 64, 64, 64, 256, 64, 4, 4
    slab_bytes = 4096
    s_active = 16
    vram_slots = s_active + L * 8
    ram_slots = L * E  # 100% RAM-resident -> exercises ram_far_dma on tl_nvme!

    disk_slabs = torch.zeros((L * E, slab_bytes), dtype=torch.uint8)
    control, device_pool, status_out, layer_weights, priority_order, state, _active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=vram_slots, s_active=s_active,
        ring_capacity=256, completion_slots=1024,
    )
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

        gen = torch.Generator(device=device).manual_seed(4242)

        def rbf(shape, scale: float = 0.12):
            return (torch.randn(shape, device=device, generator=gen) * scale).to(torch.bfloat16).contiguous()

        shared_bf16 = [
            rbf((D, H)), rbf((D, E_dim)),
            rbf((D,)) + 1.0, rbf((D,)) + 1.0,
            rbf((D, 2 * D)), rbf((D,)),
            rbf((D, 2 * D)), rbf((D,)),
            rbf((D, 2 * D)), rbf((D,)),
            rbf((D,)) + 1.0, rbf((D_attn, D)), rbf((2 * D_attn, D)), rbf((D, D_attn)),
        ]
        for _ in range(5):
            shared_bf16.extend([rbf((D,)) + 1.0, rbf((D, D)), rbf((D,)), rbf((D, D)), rbf((D,)), rbf((D, D))])
        shared_i8 = [quantize_rowwise_int8_packed(t) if t.ndim == 2 else t for t in shared_bf16]

        lps_bf16 = []
        lps_i8 = []
        for _ in range(2):
            lp = dict(
                lora_a=rbf((R_in, H)), lora_b=rbf((D, R_in)), p_in_b=rbf((D,)), e_emb=rbf((E, E_dim)),
                film_g=rbf((4, D)), film_b=rbf((4, D)),
                w_rd=rbf((E, H)), q_dw=rbf((E, D)), q_db=rbf((E,)),
                nv_fg=rbf((D,)), nv_fb=rbf((D,)), w_rn=rbf((E, H)), q_nw=rbf((E, D)), q_nb=rbf((E,)),
                h_in=rbf((T, H), 0.4),
            )
            lps_bf16.append(lp)
            lps_i8.append(dict(
                lora_a=quantize_rowwise_int8_packed(lp["lora_a"]),
                lora_b=quantize_rowwise_int8_packed(lp["lora_b"]),
                p_in_b=lp["p_in_b"],
                e_emb=quantize_rowwise_int8_packed(lp["e_emb"]),
                film_g=lp["film_g"], film_b=lp["film_b"],
                w_rd_bf16=lp["w_rd"],
                w_rd_i8=quantize_rowwise_int8_packed(lp["w_rd"]),
                q_dw=quantize_rowwise_int8_packed(lp["q_dw"]),
                q_db=lp["q_db"],
                nv_fg=lp["nv_fg"], nv_fb=lp["nv_fb"],
                w_rn_bf16=lp["w_rn"],
                w_rn_i8=quantize_rowwise_int8_packed(lp["w_rn"]),
                q_nw=quantize_rowwise_int8_packed(lp["q_nw"]),
                q_nb=lp["q_nb"],
                h_in=lp["h_in"],
            ))

        ctx_in = rbf((T, H), 0.5)
        ctx_norm_w = (rbf((H,), 0.1) + 1.0).to(torch.bfloat16)
        ctx_fc1_w = rbf((R_ctx, H))
        ctx_fc1_b = rbf((R_ctx,))
        ctx_fc2_w = rbf((D, R_ctx))
        ctx_fc2_b = rbf((D,))
        ctx_h0_gate = rbf((D,), 0.4)
        ctx_h0_null = rbf((D,), 0.3)

        r_ids = torch.randint(0, E, (T, top_k), device=device, dtype=torch.int32)
        r_wts = torch.full((T, top_k), 1.0 / top_k, device=device, dtype=torch.float32)
        nv = torch.tensor([T], dtype=torch.int32, device=device)

        def _run_2layers(*, use_i8: bool, router_i8: bool, ctx_mode: int, has_ctx: bool, poison_slot0: bool = False):
            sw = shared_i8 if use_i8 else shared_bf16
            feat = torch.zeros((2, 8, D), dtype=torch.bfloat16, device=device)
            logits = torch.zeros((2 * 8 * E + 4 * 8 * D + 2 * 8 * 512,), dtype=torch.float32, device=device)
            s_st = torch.zeros((8, D), dtype=torch.float32, device=device)
            kv_c = torch.zeros((L + 1, 2, 8, D_attn), dtype=torch.float32, device=device)
            if poison_slot0:
                kv_c[0, 0].fill_(1e4)
                kv_c[0, 1].fill_(-1e4)

            if has_ctx or ctx_mode == 1:
                with torch.cuda.stream(compute_stream):
                    mod.tiered_moe_shadow_init_ctx(
                        state[0], state[2], ctx_in if has_ctx else None, nv,
                        logits, s_st, kv_c,
                        ctx_norm_w, ctx_fc1_w, ctx_fc1_b, ctx_fc2_w, ctx_fc2_b,
                        ctx_h0_gate if ctx_mode == 2 else None,
                        ctx_h0_null if ctx_mode == 1 else None,
                        sw[10], sw[12], ctx_mode, T,
                    )
                compute_stream.synchronize()

            start_slot = 0 if has_ctx else 1
            run_l0_gru = 1 if ctx_mode == 1 else 0
            l0_add_ctx = 1 if (ctx_mode == 2 and has_ctx) else 0
            for l in (0, 1):
                lp = lps_i8[l] if use_i8 else lps_bf16[l]
                w_rd = (lp["w_rd_i8"] if router_i8 else lp["w_rd_bf16"]) if use_i8 else lp["w_rd"]
                w_rn = (lp["w_rn_i8"] if router_i8 else lp["w_rn_bf16"]) if use_i8 else lp["w_rn"]
                with torch.cuda.stream(compute_stream):
                    mod.tiered_moe_predict_shadow_recur_and_issue(
                        state[0], state[1], state[2], state[3], state[4],
                        state[5], state[6], state[7], state[8],
                        state[9], state[10], state[11], state[12],
                        state[13], state[14], state[15], state[16], state[17],
                        state[18], state[19], state[20], state[21],
                        lp["h_in"], r_ids, r_wts, nv, feat, logits, s_st, kv_c,
                        sw, lp["lora_a"], lp["lora_b"], lp["p_in_b"], lp["e_emb"],
                        lp["film_g"], lp["film_b"],
                        w_rd, None, lp["q_dw"], lp["q_db"],
                        l, l + 1, 1 if l == 1 else 0,
                        lp["nv_fg"], lp["nv_fb"], w_rn, None, lp["q_nw"], lp["q_nb"],
                        l + 4, 1 if l == 1 else 0,
                        T, 0, 48, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0, 0,
                        1, start_slot, run_l0_gru if l == 0 else 0, l0_add_ctx if l == 0 else 0,
                    )
                compute_stream.synchronize()
            worker.wait_idle()
            return (
                s_st[:T].clone(),
                logits[: T * E].clone(),
                logits[8 * E : 8 * E + T * E].clone(),
            )

        # 1. Parity across ctx_mode 0, 1, 2 for BOTH BF16 router (DS4.1) and INT8 router (Kimi31) on INT8 MMA trunk!
        for ctx_mode in (0, 1, 2):
            s_ref, ld_ref, ln_ref = _run_2layers(use_i8=False, router_i8=False, ctx_mode=ctx_mode, has_ctx=True)
            for router_i8 in (False, True):
                s_i8, ld_i8, ln_i8 = _run_2layers(use_i8=True, router_i8=router_i8, ctx_mode=ctx_mode, has_ctx=True)
                cos_s = torch.nn.functional.cosine_similarity(s_ref.flatten(), s_i8.flatten(), dim=0).item()
                cos_d = torch.nn.functional.cosine_similarity(ld_ref.flatten(), ld_i8.flatten(), dim=0).item()
                cos_n = torch.nn.functional.cosine_similarity(ln_ref.flatten(), ln_i8.flatten(), dim=0).item()
                assert cos_s > 0.997, f"ctx_mode={ctx_mode} router_i8={router_i8} state cos={cos_s}"
                assert cos_d > 0.997, f"ctx_mode={ctx_mode} router_i8={router_i8} dma cos={cos_d}"
                assert cos_n > 0.997, f"ctx_mode={ctx_mode} router_i8={router_i8} nvme/ram_far_dma cos={cos_n}"

        # 2. Poisoned Slot-0 with has_ctx=False must have ZERO sink bleed on INT8 MMA path!
        s_clean, ld_clean, _ = _run_2layers(use_i8=True, router_i8=False, ctx_mode=0, has_ctx=False, poison_slot0=False)
        s_pois, ld_pois, _ = _run_2layers(use_i8=True, router_i8=False, ctx_mode=0, has_ctx=False, poison_slot0=True)
        assert torch.equal(s_clean, s_pois)
        assert torch.equal(ld_clean, ld_pois)

        # 3. Verify ram_far_dma on tl_nvme=4 executes under INT8 MMA when rcap == E (issues HOST_TO_DEV, 0 DISK_TO_HOST)!
        q_nw_hot = torch.zeros((E, D), dtype=torch.bfloat16, device=device)
        q_nb_hot = torch.full((E,), -5.0, dtype=torch.bfloat16, device=device)
        q_nb_hot[0] = 8.0
        q_nb_hot[25] = 8.0  # layer 4 expert 25 is RAM-only (vcap=8 -> [0..7] in VRAM, [8..63] RAM-only)
        w_zero_i8 = quantize_rowwise_int8_packed(torch.zeros((E, H), dtype=torch.bfloat16, device=device))
        q_nw_hot_i8 = quantize_rowwise_int8_packed(q_nw_hot)
        feat = torch.zeros((2, 8, D), dtype=torch.bfloat16, device=device)
        logits = torch.zeros((2 * 8 * E + 4 * 8 * D + 2 * 8 * 512,), dtype=torch.float32, device=device)
        s_st = torch.zeros((8, D), dtype=torch.float32, device=device)
        kv_c = torch.zeros((L + 1, 2, 8, D_attn), dtype=torch.float32, device=device)
        cmds0 = len(worker.commands_seen)
        lp = lps_i8[0]
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_predict_shadow_recur_and_issue(
                state[0], state[1], state[2], state[3], state[4],
                state[5], state[6], state[7], state[8],
                state[9], state[10], state[11], state[12],
                state[13], state[14], state[15], state[16], state[17],
                state[18], state[19], state[20], state[21],
                lp["h_in"], r_ids, r_wts, nv, feat, logits, s_st, kv_c,
                shared_i8, lp["lora_a"], lp["lora_b"], lp["p_in_b"], lp["e_emb"],
                lp["film_g"], lp["film_b"],
                w_zero_i8, None, q_nw_hot_i8, q_nb_hot,
                0, 1, 0,
                lp["nv_fg"], lp["nv_fb"], w_zero_i8, None, q_nw_hot_i8, q_nb_hot,
                4, 4,
                T, 0, 48, 1.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0, 1, 2,
                0, 0, 0, 0,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        cmds = worker.commands_seen[cmds0:]
        assert any(op == OPCODE_HOST_TO_DEV and ext == 4 * E + 25 for op, ext, _, _ in cmds), f"INT8 MMA ram_far_dma failed: {cmds}"
        assert not any(op == OPCODE_DISK_TO_HOST for op, _, _, _ in cmds)
    finally:
        worker.stop()
        control.close()


def test_tiered_moe_cuda_bounded_lfu_lru_scan_resistance(kernel_mod):
    """Verify vram_evict_score shields multi-hit hot experts against 1-hit scans, ages out stale experts,
    and keeps cold unconsumed prefetches (lu == 1) highest eviction priority."""
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E = 2, 8
    b_w1, b_w2, b_w1s, b_w2s = 1024, 1024, 512, 512
    slab_bytes = 4096
    s_active = 4
    vram_slots = 4 + L * 3  # bypass_cap=4, persist vcap=3/layer -> [0, 1, 2] initially resident at layer 0
    ram_slots = L * E       # 100% RAM-resident -> all misses are inclusive RAM->VRAM

    gen = torch.Generator().manual_seed(2027)
    disk_slabs = torch.randint(0, 256, (L * E, slab_bytes), dtype=torch.uint8, generator=gen)
    layer_scales = [
        tuple(torch.arange(E, dtype=torch.float32, device=device) + 100.0 * l + 10.0 * k for k in range(4))
        for l in range(L)
    ]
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
                *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0

        def run_step(layer: int, experts: list[int]) -> None:
            r_ids = torch.tensor([experts], dtype=torch.int32, device=device)
            r_wts = torch.full_like(r_ids, 1.0 / len(experts), dtype=torch.float32)
            nv = torch.tensor([1], dtype=torch.int32, device=device)
            out_ids = torch.full_like(r_ids, -1)
            out_wts = torch.full_like(r_wts, -1.0)
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_demand_and_remap(
                    *state, r_ids, r_wts, nv, out_ids, out_wts, *active, layer, E, s_active, -1, -1,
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
            _assert_gathered_matches(
                layer=layer, E=E, active_count=u, active_ids=active[1][:u].cpu().tolist(),
                disk_slabs=disk_slabs, layer_scales=layer_scales[layer],
                staging=staging, b_w1=b_w1, b_w2=b_w2, b_w1s=b_w1s, b_w2s=b_w2s,
            )

        # 1. Heat expert 0 (6 hits -> admit_score=8 -> +6*2*L = +24 virtual recency ticks),
        #    then touch experts 1 and 2 more recently so vram_last_use[0] < vram_last_use[1] < vram_last_use[2].
        for _ in range(6):
            run_step(0, [0])
        run_step(0, [1])
        run_step(0, [2])
        s0 = state[3][0].item()
        s1 = state[3][1].item()
        s2 = state[3][2].item()
        assert s0 >= 0 and s1 >= 0 and s2 >= 0
        assert state[14][s0].item() < state[14][s1].item() < state[14][s2].item()
        assert state[12][0].item() == 8

        # Promote expert 3 (2 demand hits): under pure LRU expert 0 (oldest lu=6) would evict first,
        # but Bounded-LFU-LRU shields hot expert 0 (score=6+24=30) and evicts expert 1 (score=7+4=11).
        run_step(0, [3])
        run_step(0, [3])
        assert state[3][0].item() >= 0 and state[3][2].item() >= 0 and state[3][3].item() >= 0
        assert state[3][1].item() == -1
        # Evicted inclusive expert resets to ADMIT_THRESHOLD (2) so stale frequency bonus is cleared.
        assert state[12][1].item() == 2

        # Promote expert 4 (2 demand hits): expert 3 entered probation (admit_score=2, bonus=0, score=10),
        # so scan newcomer 3 evicts BEFORE both hot expert 0 (score=30) AND warmed expert 2 (score=12)!
        run_step(0, [4])
        run_step(0, [4])
        assert state[3][0].item() >= 0 and state[3][2].item() >= 0 and state[3][4].item() >= 0
        assert state[3][3].item() == -1
        assert state[12][3].item() == 2

        # 2. Bounded shield age-out: keep touching [2, 4] until step_clock overtakes expert 0's bonus (+24 ticks),
        #    then promote expert 5 -> stale expert 0 MUST now cleanly evict and reset admit_score[0] == 2.
        for _ in range(30):
            run_step(0, [2, 4])
        run_step(0, [5])
        run_step(0, [5])
        assert state[3][0].item() == -1, "Stale frequency-shielded expert failed to age out"
        assert state[3][5].item() >= 0 and state[3][2].item() >= 0 and state[3][4].item() >= 0
        assert state[12][0].item() == 2

        # 3. Cold unconsumed prefetch (vram_last_use == 1) still evicts before any touched resident.
        #    Prefetch expert 6 to layer 0, advance step_clock past pin_horizon on layer 1, then promote expert 7.
        H = 32
        h_in = torch.ones((1, H), dtype=torch.bfloat16, device=device)
        nv1 = torch.tensor([1], dtype=torch.int32, device=device)
        logits_scratch = torch.zeros((2 * 8 * E + 4 * 8 * 32 + 2 * 8 * 512,), dtype=torch.float32, device=device)
        w_router = torch.full((E, H), -1.0, dtype=torch.bfloat16, device=device)
        w_router[6, :] = 10.0
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_direct_prefetch(
                state[0], state[1], state[2],
                state[3], state[4],
                state[5], state[6], state[7], state[8],
                state[9], state[10], state[11],
                state[12],
                state[13], state[14], state[15], state[16], state[17],
                state[18], state[19], state[20], state[21],
                h_in, nv1, logits_scratch,
                w_router, None, 0, 1,
                None, None, -1, 0,
                1, 0, 48,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        # Expert 6 is now inflight/resident in persistent VRAM with vram_last_use == 1.
        s6 = state[5][6].item()
        assert s6 >= 0 and state[14][s6].item() == 1
        # Advance step_clock past default pin_horizon (5) without touching layer 0.
        for _ in range(7):
            run_step(1, [0])
        # Promote expert 7 (2 hits): cold unconsumed expert 6 (score == 1) must be the victim!
        residents_before = {e for e in range(E) if state[3][e].item() >= 0}
        run_step(0, [7])
        run_step(0, [7])
        assert state[3][7].item() >= 0
        assert state[3][6].item() == -1 and state[5][6].item() == -1
        for e in residents_before:
            assert state[3][e].item() >= 0, f"Touched resident {e} was evicted before cold prefetch 6"
    finally:
        worker.stop()
        control.close()
