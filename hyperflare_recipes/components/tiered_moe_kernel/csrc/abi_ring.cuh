// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

// Helios AsyncTransfer ABI v1 definitions, command ring staging helpers,
// parallel SMEM reductions, and persistent directory metadata layout.
#pragma once

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace tiered_moe {

// ==================== Helios AsyncTransfer ABI v1 (matches helios/src/async_transfer/ring.rs) ====================

constexpr uint32_t ABI_VERSION = 1;
constexpr uint32_t OPCODE_DISK_TO_HOST = 1;
constexpr uint32_t OPCODE_HOST_TO_DEV = 2;
constexpr uint32_t OPCODE_DISK_TO_DEV = 3;
constexpr uint32_t OPCODE_CANCEL_EPOCH = 4;
constexpr uint32_t OPCODE_DEV_TO_HOST = 5;

constexpr uint32_t PRIO_DEMAND = 0;
constexpr uint32_t PRIO_PREFETCH = 1;
constexpr uint32_t PRIO_WARM = 2;

constexpr uint32_t STATE_RUNNING = 1;
constexpr uint32_t FLAG_DEVICE_COMPLETIONS = 1u << 0;
constexpr uint64_t BOUNCE_HOST_OFFSET = 0xffffffffffffffffULL;

constexpr int SMEM_CAP = 1024;
constexpr int MAX_STAGING_SLOTS = 256;

struct alignas(64) ControlHeader {
    // Cache line 0 (0..64): startup geometry populated by Helios before tuning graphs run.
    uint32_t abi_version;
    uint32_t flags;
    uint32_t ring_capacity;
    uint32_t completion_slots;
    uint32_t extent_count;
    uint32_t alignment;
    uint64_t device_pool_base;
    uint64_t device_pool_bytes;
    uint64_t host_pool_bytes;
    uint64_t device_completions_base;
    uint64_t _pad0;
    // Cache line 1 (64..128): GPU producer doorbells.
    uint64_t cmd_tail;
    uint64_t active_epoch;
    uint64_t _pad1[6];
    // Cache line 2 (128..192): host consumer progress and status.
    uint64_t cmd_head;
    uint32_t worker_state;
    uint32_t last_error;
    uint64_t _pad2[6];
    // Cache line 3 (192..256): host telemetry counters.
    uint64_t submitted_cmds;
    uint64_t completed_cmds;
    uint64_t canceled_cmds;
    uint64_t rejected_cmds;
    uint64_t bytes_disk_to_host;
    uint64_t bytes_host_to_dev;
    uint64_t bytes_disk_to_dev;
    uint64_t active_inflight;
};
static_assert(sizeof(ControlHeader) == 256, "ControlHeader ABI size mismatch");

struct alignas(64) TransferCommand {
    uint32_t opcode;
    uint32_t priority;
    uint32_t extent_id;
    uint32_t completion_slot;
    uint64_t host_offset;
    uint64_t device_offset;
    uint64_t nbytes;
    uint64_t epoch;
    uint64_t signal_value;
    uint64_t _reserved;
};
static_assert(sizeof(TransferCommand) == 64, "TransferCommand ABI size mismatch");

__device__ __forceinline__ uint64_t ld_acquire_sys_u64(const uint64_t* ptr) {
    uint64_t v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ uint64_t ld_acquire_gpu_u64(const uint64_t* ptr) {
    uint64_t v;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ uint64_t ld_comp_u64(const uint64_t* ptr, bool is_dev) {
    return is_dev ? ld_acquire_gpu_u64(ptr) : ld_acquire_sys_u64(ptr);
}

__device__ __forceinline__ uint64_t shfl_down_u64(uint64_t v, int off) {
    unsigned long long ull = static_cast<unsigned long long>(v);
    return static_cast<uint64_t>(__shfl_down_sync(0xffffffffu, ull, off));
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void st_release_sys_u64(uint64_t* ptr, uint64_t v) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(v) : "memory");
}

__device__ __forceinline__ bool is_dev_completions(const ControlHeader* hdr, const uint64_t* dev_comp) {
    return (dev_comp != nullptr) && ((hdr->flags & FLAG_DEVICE_COMPLETIONS) != 0);
}

__device__ __forceinline__ uint64_t* completions_ptr(ControlHeader* hdr, uint64_t* dev_comp) {
    if (is_dev_completions(hdr, dev_comp)) {
        return dev_comp;
    }
    return reinterpret_cast<uint64_t*>(
        reinterpret_cast<uint8_t*>(hdr) + 256 + static_cast<size_t>(hdr->ring_capacity) * 64);
}

__device__ __forceinline__ TransferCommand* ring_ptr(ControlHeader* hdr) {
    return reinterpret_cast<TransferCommand*>(reinterpret_cast<uint8_t*>(hdr) + 256);
}

__device__ __forceinline__ void commit_ring_tail(ControlHeader* hdr, uint64_t new_tail);

// Ensure `need` ring slots are available without flushing uncommitted commands unnecessarily.
__device__ __forceinline__ bool ring_ensure_space(
    ControlHeader* hdr,
    uint64_t ring_cap,
    uint64_t tail,
    uint64_t& cached_head,
    uint64_t need,
    bool blocking
) {
    const uint64_t limit = blocking ? ring_cap : (ring_cap * 3 / 4);
    if (need > limit) return false;
    uint32_t spins = 0;
    while ((tail - cached_head) + need > limit) {
        if (blocking) {
            commit_ring_tail(hdr, tail);
        }
        cached_head = ld_acquire_sys_u64(&hdr->cmd_head);
        if ((tail - cached_head) + need <= limit) break;
        if (!blocking) return false;
        if ((++spins & 0xffffu) == 0u) {
            if (ld_acquire_sys_u32(&hdr->worker_state) != STATE_RUNNING) return false;
        }
#if __CUDA_ARCH__ >= 700
        __nanosleep(128);
#endif
    }
    return true;
}

// Stage one command into the ring without flushing the PCIe doorbell yet.
// Caller commits a whole batch with ONE `__threadfence_system() + st_release_sys_u64(&hdr->cmd_tail, tail)`.
__device__ __forceinline__ bool stage_cmd(
    ControlHeader* hdr,
    uint64_t ring_cap,
    uint64_t& tail,
    uint64_t& cached_head,
    const TransferCommand& cmd,
    bool blocking
) {
    const uint64_t mask = ring_cap - 1;
    if (!ring_ensure_space(hdr, ring_cap, tail, cached_head, 1, blocking)) {
        return false;
    }
    TransferCommand* slot = ring_ptr(hdr) + (tail & mask);
    slot->opcode = cmd.opcode;
    slot->priority = cmd.priority;
    slot->extent_id = cmd.extent_id;
    slot->completion_slot = cmd.completion_slot;
    slot->host_offset = cmd.host_offset;
    slot->device_offset = cmd.device_offset;
    slot->nbytes = cmd.nbytes;
    slot->epoch = cmd.epoch;
    slot->signal_value = cmd.signal_value;
    slot->_reserved = 0;
    ++tail;
    return true;
}

__device__ __forceinline__ void commit_ring_tail(ControlHeader* hdr, uint64_t new_tail) {
    __threadfence_system();
    st_release_sys_u64(&hdr->cmd_tail, new_tail);
}

// Single-thread command ring enqueue (used by startup init).
__device__ __forceinline__ bool push_cmd(
    ControlHeader* hdr,
    const TransferCommand& cmd,
    bool blocking
) {
    uint64_t ring_cap = static_cast<uint64_t>(hdr->ring_capacity);
    uint64_t tail = hdr->cmd_tail;
    uint64_t cached_head = ld_acquire_sys_u64(&hdr->cmd_head);
    if (!stage_cmd(hdr, ring_cap, tail, cached_head, cmd, blocking)) return false;
    commit_ring_tail(hdr, tail);
    return true;
}

__device__ __forceinline__ bool wait_cookie(
    ControlHeader* hdr,
    uint64_t* comp,
    uint32_t slot,
    uint64_t expected,
    bool is_dev
) {
    uint32_t spins = 0;
    while (ld_comp_u64(comp + slot, is_dev) < expected) {
        if ((++spins & 0x3ffffu) == 0u) {
            if (ld_acquire_sys_u32(&hdr->worker_state) != STATE_RUNNING) return false;
        }
#if __CUDA_ARCH__ >= 700
        __nanosleep(64);
#endif
    }
    return true;
}

// Parallel 256-thread argmin over SMEM u64 array `scores[0..cap)`.
// Writes winning index (`-1` if all `UINT64_MAX`) and score into `out_idx`, `out_val`.
__device__ __forceinline__ void smem_pick_min_u64(
    const uint64_t* s_scores,
    int cap,
    int tid,
    uint64_t* s_red_v,
    int32_t* s_red_i,
    int32_t& out_idx,
    uint64_t& out_val
) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    uint64_t bv = UINT64_MAX;
    int32_t bi = -1;
    for (int i = tid; i < cap; i += 256) {
        uint64_t v = s_scores[i];
        if (v < bv) { bv = v; bi = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint64_t ov = shfl_down_u64(bv, off);
        int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov < bv) { bv = ov; bi = oi; }
    }
    if (lane == 0) {
        s_red_v[warp] = bv;
        s_red_i[warp] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        uint64_t gv = UINT64_MAX;
        int32_t gi = -1;
        for (int w = 0; w < 8; ++w) {
            if (s_red_v[w] < gv) { gv = s_red_v[w]; gi = s_red_i[w]; }
        }
        s_red_v[0] = gv;
        s_red_i[0] = gi;
    }
    __syncthreads();
    out_val = s_red_v[0];
    out_idx = s_red_i[0];
}

// Parallel 256-thread argmin over SMEM u64 array `scores[0..cap)`, ignoring 0ULL (clean free slots)
// so only occupied resident slots (`score in [1, UINT64_MAX)`) are eligible as demotion victims.
__device__ __forceinline__ void smem_pick_min_ge1_u64(
    const uint64_t* s_scores,
    int cap,
    int tid,
    uint64_t* s_red_v,
    int32_t* s_red_i,
    int32_t& out_idx,
    uint64_t& out_val
) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    uint64_t bv = UINT64_MAX;
    int32_t bi = -1;
    for (int i = tid; i < cap; i += 256) {
        uint64_t v = s_scores[i];
        if (v == 0ULL) v = UINT64_MAX;
        if (v < bv) { bv = v; bi = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint64_t ov = shfl_down_u64(bv, off);
        int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov < bv) { bv = ov; bi = oi; }
    }
    if (lane == 0) {
        s_red_v[warp] = bv;
        s_red_i[warp] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        uint64_t gv = UINT64_MAX;
        int32_t gi = -1;
        for (int w = 0; w < 8; ++w) {
            if (s_red_v[w] < gv) { gv = s_red_v[w]; gi = s_red_i[w]; }
        }
        s_red_v[0] = gv;
        s_red_i[0] = gi;
    }
    __syncthreads();
    out_val = s_red_v[0];
    out_idx = s_red_i[0];
}

// ==================== Persistent Directory Metadata Layout ====================
// dir_meta (int64[16 + 4*L]):
//   [0]=L, [1]=E, [2]=slab_bytes, [3]=total_vram_slots, [4]=total_ram_slots,
//   [5]=bypass_base, [6]=bypass_cap, [7]=step_clock, [8]=bypass_cursor,
//   [9]=next_cookie, [10]=current_epoch, [11]=comp_cursor, [12]=full_resident_flag,
//   [13]=vram_hits_stat, [14]=ram_hits_stat, [15]=nvme_misses_stat
// Per layer l (offset 16 + 4*l):
//   [0]=vram_base, [1]=vram_cap, [2]=ram_base, [3]=ram_cap

constexpr int META_HEADER = 16;
constexpr int ADMIT_THRESHOLD = 2;

__device__ __forceinline__ int64_t& m_vram_base(int64_t* m, int l) { return m[META_HEADER + 4 * l + 0]; }
__device__ __forceinline__ int64_t& m_vram_cap(int64_t* m, int l)  { return m[META_HEADER + 4 * l + 1]; }
__device__ __forceinline__ int64_t& m_ram_base(int64_t* m, int l)  { return m[META_HEADER + 4 * l + 2]; }
__device__ __forceinline__ int64_t& m_ram_cap(int64_t* m, int l)   { return m[META_HEADER + 4 * l + 3]; }

__device__ __forceinline__ int64_t excl_clean_ring(int64_t vcap) {
    return (vcap >= 16) ? min(int64_t{8}, vcap / 8) : ((vcap >= 8) ? int64_t{2} : int64_t{0});
}

__device__ __forceinline__ bool is_exclusive_ram_layer(int64_t vcap, int64_t rcap, int E) {
    return rcap > 0 && rcap < E && vcap > 0;
}

__device__ __forceinline__ bool layer_no_nvme_needed(int64_t vcap, int64_t rcap, int E) {
    if (rcap <= 0 || rcap >= E) return true;
    return (vcap > 0) && ((vcap - excl_clean_ring(vcap)) + rcap >= E);
}

__device__ __forceinline__ void next_cookie_slot(
    ControlHeader* hdr,
    int64_t* dir_meta,
    uint32_t& out_cslot,
    uint64_t& out_cookie
) {
    uint64_t c = static_cast<uint64_t>(++dir_meta[9]);
    uint32_t cs = static_cast<uint32_t>(dir_meta[11]++ % static_cast<int64_t>(hdr->completion_slots));
    out_cslot = cs;
    out_cookie = c;
}


}  // namespace tiered_moe
