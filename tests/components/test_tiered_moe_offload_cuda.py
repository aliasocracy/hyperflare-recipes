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
def kernel_mod(tmp_path_factory):
    return init_tiered_kernel(tmp_path_factory.mktemp("tiered_moe_kernel_cache"))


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
    finally:
        worker.stop()
        control.close()
