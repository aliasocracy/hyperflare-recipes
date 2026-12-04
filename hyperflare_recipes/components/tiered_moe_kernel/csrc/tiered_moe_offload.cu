// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

// GPU-resident 3-tier (VRAM / Host RAM / NVMe) predictive MoE weight offload kernels.
//
// Communicates exclusively through Helios's domain-agnostic AsyncTransfer ABI v1
// (mapped-host command ring, VRAM or mapped-host completion slots, and runtime-sized
// DEVICE_POOL and HOST_POOL byte pools). Supports arbitrary model geometry up to
// 1024 experts per layer with 4 KiB-aligned 4-tensor packed NVFP4 slabs, demand
// paging, zero-weight direct lookahead, and the ShadowRecurDepthAttn + Embed-Reshaper
// learned lookahead predictor.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

// ==================== Helios AsyncTransfer ABI v1 (matches helios/src/async_transfer/ring.rs) ====================

constexpr uint32_t ABI_VERSION = 1;
constexpr uint32_t OPCODE_DISK_TO_HOST = 1;
constexpr uint32_t OPCODE_HOST_TO_DEV = 2;
constexpr uint32_t OPCODE_DISK_TO_DEV = 3;
constexpr uint32_t OPCODE_CANCEL_EPOCH = 4;

constexpr uint32_t PRIO_DEMAND = 0;
constexpr uint32_t PRIO_PREFETCH = 1;
constexpr uint32_t PRIO_WARM = 2;

constexpr uint32_t STATE_RUNNING = 1;
constexpr uint32_t FLAG_DEVICE_COMPLETIONS = 1u << 0;
constexpr uint64_t BOUNCE_HOST_OFFSET = 0xffffffffffffffffULL;

constexpr int SMEM_CAP = 1024;
constexpr int MAX_STAGING_SLOTS = 128;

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
    const uint64_t limit = blocking ? ring_cap : (ring_cap * 3 / 4);
    uint32_t spins = 0;
    while ((tail - cached_head) >= limit) {
        cached_head = ld_acquire_sys_u64(&hdr->cmd_head);
        if ((tail - cached_head) < limit) break;
        if (!blocking) return false;
        if ((++spins & 0xffffu) == 0u) {
            if (ld_acquire_sys_u32(&hdr->worker_state) != STATE_RUNNING) return false;
        }
#if __CUDA_ARCH__ >= 700
        __nanosleep(128);
#endif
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

// ==================== Kernel 1: Startup Tuning Graph Initialization & Pre-Warm ====================

__global__ void tiered_moe_init_kernel(
    uint8_t* control_raw,
    uint64_t* dev_comp,
    int64_t* dir_meta,
    const float* layer_weights,
    const int32_t* priority_order,
    int32_t* vram_slot,
    int32_t* ram_slot,
    int32_t* inflight_slot,
    int32_t* inflight_is_bypass,
    int32_t* inflight_comp,
    uint64_t* inflight_cookie,
    int32_t* ram_inflight_slot,
    int32_t* ram_inflight_comp,
    uint64_t* ram_inflight_cookie,
    int32_t* admit_score,
    int32_t* vram_owner,
    uint64_t* vram_last_use,
    uint64_t* vram_pin_step,
    int32_t* vram_slot_comp,
    uint64_t* vram_slot_cookie,
    int32_t* ram_owner,
    uint64_t* ram_last_use,
    int32_t* ram_slot_comp,
    uint64_t* ram_slot_cookie,
    int32_t* status_out,
    int L, int E, int64_t slab_bytes, int max_vram_slots, int max_ram_slots, int min_bypass, int s_active_max
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    auto* hdr = reinterpret_cast<ControlHeader*>(control_raw);
    const uint32_t state = ld_acquire_sys_u32(&hdr->worker_state);
    const uint32_t abi = ld_acquire_sys_u32(&hdr->abi_version);
    if (abi == 0 && state == 0) {
        // Warmup/capture outside Helios runs against a zeroed control region.
        *status_out = 0;
        return;
    }
    if (abi != ABI_VERSION || state != STATE_RUNNING) {
        // Non-zero control header with non-running worker or incompatible ABI must fail startup.
        *status_out = 1;
        return;
    }

    if (L <= 0 || E <= 0 || E > SMEM_CAP || slab_bytes <= 0 || hdr->ring_capacity < 2 || hdr->completion_slots < 2) {
        *status_out = 1;
        return;
    }

    const bool is_dev = is_dev_completions(hdr, dev_comp);
    uint64_t* comp = completions_ptr(hdr, dev_comp);
    int64_t total_vram = static_cast<int64_t>(hdr->device_pool_bytes / static_cast<uint64_t>(slab_bytes));
    int64_t total_ram = static_cast<int64_t>(hdr->host_pool_bytes / static_cast<uint64_t>(slab_bytes));
    if (total_vram > max_vram_slots) total_vram = max_vram_slots;
    if (total_ram > max_ram_slots) total_ram = max_ram_slots;

    const int64_t total_exp = static_cast<int64_t>(L) * static_cast<int64_t>(E);
    const int64_t min_step_slots = min(static_cast<int64_t>(E), static_cast<int64_t>(min(s_active_max, MAX_STAGING_SLOTS)));
    if (total_vram < min_step_slots) {
        *status_out = 1;
        return;
    }

    const bool full_resident = (total_vram >= total_exp);
    int64_t bypass_cap = 0;
    if (!full_resident) {
        // Guarantee bypass_cap >= min_step_slots so a single step's active experts can always
        // be pinned simultaneously even when a layer receives zero persistent VRAM slots.
        bypass_cap = max(static_cast<int64_t>(min_bypass), min_step_slots);
        if (bypass_cap > total_vram / 4) {
            bypass_cap = max(min_step_slots, total_vram / 4);
        }
        if (bypass_cap > total_vram) bypass_cap = total_vram;
    }
    const int64_t persist_vram = total_vram - bypass_cap;

    dir_meta[0] = L;
    dir_meta[1] = E;
    dir_meta[2] = slab_bytes;
    dir_meta[3] = total_vram;
    dir_meta[4] = total_ram;
    dir_meta[5] = persist_vram;  // bypass_base
    dir_meta[6] = bypass_cap;
    dir_meta[7] = 1;  // step_clock
    dir_meta[8] = 0;  // bypass_cursor
    dir_meta[9] = 0;  // next_cookie
    dir_meta[10] = 1; // current_epoch
    dir_meta[11] = 0; // comp_cursor
    dir_meta[12] = full_resident ? 1 : 0;
    dir_meta[13] = 0;
    dir_meta[14] = 0;
    dir_meta[15] = 0;

    // Reset tables
    for (int i = 0; i < L * E; ++i) {
        vram_slot[i] = -1;
        ram_slot[i] = -1;
        inflight_slot[i] = -1;
        inflight_is_bypass[i] = 0;
        inflight_comp[i] = -1;
        inflight_cookie[i] = 0;
        ram_inflight_slot[i] = -1;
        ram_inflight_comp[i] = -1;
        ram_inflight_cookie[i] = 0;
        admit_score[i] = 0;
    }
    for (int64_t s = 0; s < total_vram; ++s) {
        vram_owner[s] = -1;
        vram_last_use[s] = 0;
        vram_pin_step[s] = 0;
        vram_slot_comp[s] = -1;
        vram_slot_cookie[s] = 0;
    }
    for (int64_t s = 0; s < total_ram; ++s) {
        ram_owner[s] = -1;
        ram_last_use[s] = 0;
        ram_slot_comp[s] = -1;
        ram_slot_cookie[s] = 0;
    }

    // Partition persistent VRAM slots non-uniformly by layer_weights[L]
    float w_sum = 0.0f;
    for (int l = 0; l < L; ++l) w_sum += (layer_weights[l] > 0.0f ? layer_weights[l] : (1.0f / static_cast<float>(L)));
    int64_t v_assigned = 0;
    for (int l = 0; l < L; ++l) {
        float wl = (layer_weights[l] > 0.0f ? layer_weights[l] : (1.0f / static_cast<float>(L)));
        int64_t cap = full_resident
            ? E
            : static_cast<int64_t>(floorf((wl / w_sum) * static_cast<float>(persist_vram)));
        if (cap > E) cap = E;
        if (cap < 0) cap = 0;
        m_vram_cap(dir_meta, l) = cap;
        v_assigned += cap;
    }
    // Distribute remainder round-robin to layers below E
    for (int pass = 0; pass < 4 && v_assigned < persist_vram; ++pass) {
        for (int l = 0; l < L && v_assigned < persist_vram; ++l) {
            if (m_vram_cap(dir_meta, l) < E) {
                m_vram_cap(dir_meta, l) += 1;
                v_assigned += 1;
            }
        }
    }
    int64_t v_cur = 0;
    for (int l = 0; l < L; ++l) {
        m_vram_base(dir_meta, l) = v_cur;
        v_cur += m_vram_cap(dir_meta, l);
    }

    // Partition RAM slots across layers.
    //   - When total_ram >= L * E (full-inclusive backing tier), give every layer E RAM slots
    //     so runtime NVMe misses drop to exact zero (100% PCIe Gen5 H2D hits).
    //   - When persist_vram <= total_ram < L * E (inclusive partial RAM tier), allocate RAM
    //     proportionally to layer_weights (capped at E, >= vram_cap[l]) so hot VRAM-evicted
    //     experts stay backed in RAM instead of thrashing back to NVMe.
    //   - When 0 < total_ram < persist_vram (small RAM extension), allocate exclusively for
    //     the remaining (E - vram_cap[l]) cold experts so RAM is not shadowed by VRAM.
    int64_t r_assigned = 0;
    if (!full_resident && total_ram > 0) {
        if (total_ram >= total_exp) {
            for (int l = 0; l < L; ++l) {
                m_ram_cap(dir_meta, l) = E;
                r_assigned += E;
            }
        } else if (total_ram >= persist_vram) {
            for (int l = 0; l < L; ++l) {
                float wl = (layer_weights[l] > 0.0f ? layer_weights[l] : (1.0f / static_cast<float>(L)));
                int64_t cap = static_cast<int64_t>(floorf((wl / w_sum) * static_cast<float>(total_ram)));
                if (cap < m_vram_cap(dir_meta, l)) cap = m_vram_cap(dir_meta, l);
                if (cap > E) cap = E;
                m_ram_cap(dir_meta, l) = cap;
                r_assigned += cap;
            }
            // Trim any tiny rounding overshoot above total_ram from layers above vram_cap
            for (int l = L - 1; l >= 0 && r_assigned > total_ram; --l) {
                int64_t slack = m_ram_cap(dir_meta, l) - m_vram_cap(dir_meta, l);
                if (slack > 0) {
                    int64_t dec = min(slack, r_assigned - total_ram);
                    m_ram_cap(dir_meta, l) -= dec;
                    r_assigned -= dec;
                }
            }
            // Distribute any remainder round-robin up to E
            for (int pass = 0; pass < 4 && r_assigned < total_ram; ++pass) {
                for (int l = 0; l < L && r_assigned < total_ram; ++l) {
                    if (m_ram_cap(dir_meta, l) < E) {
                        m_ram_cap(dir_meta, l) += 1;
                        r_assigned += 1;
                    }
                }
            }
        } else {
            int64_t rem_exp_total = 0;
            for (int l = 0; l < L; ++l) rem_exp_total += (E - m_vram_cap(dir_meta, l));
            if (rem_exp_total > 0) {
                for (int l = 0; l < L; ++l) {
                    int64_t need = E - m_vram_cap(dir_meta, l);
                    int64_t cap = static_cast<int64_t>(floorf(
                        (static_cast<float>(need) / static_cast<float>(rem_exp_total)) * static_cast<float>(total_ram)));
                    if (cap > need) cap = need;
                    if (cap < 0) cap = 0;
                    m_ram_cap(dir_meta, l) = cap;
                    r_assigned += cap;
                }
                for (int pass = 0; pass < 4 && r_assigned < total_ram; ++pass) {
                    for (int l = 0; l < L && r_assigned < total_ram; ++l) {
                        if (m_ram_cap(dir_meta, l) < E - m_vram_cap(dir_meta, l)) {
                            m_ram_cap(dir_meta, l) += 1;
                            r_assigned += 1;
                        }
                    }
                }
            } else {
                for (int l = 0; l < L; ++l) m_ram_cap(dir_meta, l) = 0;
            }
        }
    } else {
        for (int l = 0; l < L; ++l) m_ram_cap(dir_meta, l) = 0;
    }
    int64_t r_cur = 0;
    for (int l = 0; l < L; ++l) {
        m_ram_base(dir_meta, l) = r_cur;
        r_cur += m_ram_cap(dir_meta, l);
    }

    // Pre-warm VRAM + RAM experts in pipelined batches.
    // Every command receives a distinct completion slot and cookie so out-of-order
    // io_uring completions are all verified before startup marks status=0.
    // When inclusive (rcap >= vcap), stream [0 .. rcap) from NVMe into RAM once,
    // flush, and copy [0 .. vcap) from RAM -> VRAM over PCIe Gen5 (~54 GB/s) to
    // avoid reading VRAM experts twice from NVMe and keep every VRAM expert backed in RAM.
    constexpr int MAX_INIT_BATCH = 256;
    uint32_t batch_cslots[MAX_INIT_BATCH];
    uint64_t batch_cookies[MAX_INIT_BATCH];
    int batch_cnt = 0;
    const int batch_limit = max(1, min(MAX_INIT_BATCH, min(
        static_cast<int>(hdr->ring_capacity / 2),
        static_cast<int>(hdr->completion_slots / 2))));

    auto flush_init_batch = [&]() -> bool {
        for (int b = 0; b < batch_cnt; ++b) {
            if (!wait_cookie(hdr, comp, batch_cslots[b], batch_cookies[b], is_dev)) return false;
        }
        batch_cnt = 0;
        return true;
    };

    for (int l = 0; l < L; ++l) {
        const int64_t vbase = m_vram_base(dir_meta, l);
        const int64_t vcap = m_vram_cap(dir_meta, l);
        const int64_t rbase = m_ram_base(dir_meta, l);
        const int64_t rcap = m_ram_cap(dir_meta, l);
        const bool inclusive = (!full_resident && rcap >= vcap && rcap > 0);

        if (inclusive) {
            // 1. Stream top rcap experts [0 .. rcap) from NVMe into Host RAM
            for (int64_t i = 0; i < rcap; ++i) {
                int e = priority_order[l * E + i];
                int32_t rs = static_cast<int32_t>(rbase + i);
                uint32_t cslot = 0;
                uint64_t cookie = 0;
                next_cookie_slot(hdr, dir_meta, cslot, cookie);

                TransferCommand cmd{};
                cmd.opcode = OPCODE_DISK_TO_HOST;
                cmd.priority = PRIO_DEMAND;
                cmd.extent_id = static_cast<uint32_t>(l * E + e);
                cmd.completion_slot = cslot;
                cmd.host_offset = static_cast<uint64_t>(rs) * static_cast<uint64_t>(slab_bytes);
                cmd.device_offset = 0;
                cmd.nbytes = static_cast<uint64_t>(slab_bytes);
                cmd.epoch = 1;
                cmd.signal_value = cookie;
                if (!push_cmd(hdr, cmd, true)) { *status_out = 4; return; }

                ram_slot[l * E + e] = rs;
                ram_owner[rs] = e;
                // Preserve priority recency so colder RAM experts evict before hot VRAM experts
                ram_last_use[rs] = static_cast<uint64_t>(rcap - i);
                batch_cslots[batch_cnt] = cslot;
                batch_cookies[batch_cnt] = cookie;
                if (++batch_cnt >= batch_limit) {
                    if (!flush_init_batch()) { *status_out = 5; return; }
                }
            }
            // Wait for this layer's RAM loads before DMA-copying [0 .. vcap) into VRAM
            if (!flush_init_batch()) { *status_out = 5; return; }

            // 2. Copy top vcap experts [0 .. vcap) from Host RAM -> VRAM over PCIe Gen5
            for (int64_t i = 0; i < vcap; ++i) {
                int e = priority_order[l * E + i];
                int32_t rs = static_cast<int32_t>(rbase + i);
                int32_t vs = static_cast<int32_t>(vbase + i);
                uint32_t cslot = 0;
                uint64_t cookie = 0;
                next_cookie_slot(hdr, dir_meta, cslot, cookie);

                TransferCommand cmd{};
                cmd.opcode = OPCODE_HOST_TO_DEV;
                cmd.priority = PRIO_DEMAND;
                cmd.extent_id = static_cast<uint32_t>(l * E + e);
                cmd.completion_slot = cslot;
                cmd.host_offset = static_cast<uint64_t>(rs) * static_cast<uint64_t>(slab_bytes);
                cmd.device_offset = static_cast<uint64_t>(vs) * static_cast<uint64_t>(slab_bytes);
                cmd.nbytes = static_cast<uint64_t>(slab_bytes);
                cmd.epoch = 1;
                cmd.signal_value = cookie;
                if (!push_cmd(hdr, cmd, true)) { *status_out = 2; return; }

                vram_slot[l * E + e] = vs;
                vram_owner[vs] = e;
                vram_last_use[vs] = static_cast<uint64_t>(vcap - i);
                admit_score[l * E + e] = ADMIT_THRESHOLD;
                batch_cslots[batch_cnt] = cslot;
                batch_cookies[batch_cnt] = cookie;
                if (++batch_cnt >= batch_limit) {
                    if (!flush_init_batch()) { *status_out = 3; return; }
                }
            }
            continue;
        }

        for (int64_t i = 0; i < vcap; ++i) {
            int e = priority_order[l * E + i];
            int32_t s = static_cast<int32_t>(vbase + i);
            uint32_t cslot = 0;
            uint64_t cookie = 0;
            next_cookie_slot(hdr, dir_meta, cslot, cookie);

            TransferCommand cmd{};
            cmd.opcode = OPCODE_DISK_TO_DEV;
            cmd.priority = PRIO_DEMAND;
            cmd.extent_id = static_cast<uint32_t>(l * E + e);
            cmd.completion_slot = cslot;
            cmd.host_offset = BOUNCE_HOST_OFFSET;
            cmd.device_offset = static_cast<uint64_t>(s) * static_cast<uint64_t>(slab_bytes);
            cmd.nbytes = static_cast<uint64_t>(slab_bytes);
            cmd.epoch = 1;
            cmd.signal_value = cookie;
            if (!push_cmd(hdr, cmd, true)) { *status_out = 2; return; }

            vram_slot[l * E + e] = s;
            vram_owner[s] = e;
            vram_last_use[s] = 1;
            admit_score[l * E + e] = ADMIT_THRESHOLD;
            batch_cslots[batch_cnt] = cslot;
            batch_cookies[batch_cnt] = cookie;
            if (++batch_cnt >= batch_limit) {
                if (!flush_init_batch()) { *status_out = 3; return; }
            }
        }

        // Disjoint RAM pre-warm (when 0 < rcap < vcap): cold experts [vcap .. min(E, vcap + rcap))
        for (int64_t i = 0; i < rcap && (vcap + i) < E; ++i) {
            int e = priority_order[l * E + vcap + i];
            int32_t s = static_cast<int32_t>(rbase + i);
            uint32_t cslot = 0;
            uint64_t cookie = 0;
            next_cookie_slot(hdr, dir_meta, cslot, cookie);

            TransferCommand cmd{};
            cmd.opcode = OPCODE_DISK_TO_HOST;
            cmd.priority = PRIO_DEMAND;
            cmd.extent_id = static_cast<uint32_t>(l * E + e);
            cmd.completion_slot = cslot;
            cmd.host_offset = static_cast<uint64_t>(s) * static_cast<uint64_t>(slab_bytes);
            cmd.device_offset = 0;
            cmd.nbytes = static_cast<uint64_t>(slab_bytes);
            cmd.epoch = 1;
            cmd.signal_value = cookie;
            if (!push_cmd(hdr, cmd, true)) { *status_out = 4; return; }

            ram_slot[l * E + e] = s;
            ram_owner[s] = e;
            ram_last_use[s] = 1;
            batch_cslots[batch_cnt] = cslot;
            batch_cookies[batch_cnt] = cookie;
            if (++batch_cnt >= batch_limit) {
                if (!flush_init_batch()) { *status_out = 5; return; }
            }
        }
    }

    if (!flush_init_batch()) { *status_out = 6; return; }
    // Advance step_clock past initial priority timestamps so runtime touches strictly dominate startup order.
    dir_meta[7] = static_cast<int64_t>(E) + 2;

    *status_out = 0;
}

// ==================== Kernel 2: Parallel 256-Thread Demand Miss Resolution, Remap & Active List ====================
// Runs immediately after router top-k so Layer l demand misses begin DMA/NVMe transfer
// in a single batched ring doorbell before any concurrent lookahead predictor runs.
// All slot-table scans and victim selections execute in parallel across 256 threads in SMEM.

__global__ void tiered_moe_demand_and_remap_kernel(
    uint8_t* control_raw,
    uint64_t* dev_comp,
    int64_t* dir_meta,
    int32_t* vram_slot,
    int32_t* ram_slot,
    int32_t* inflight_slot,
    int32_t* inflight_is_bypass,
    int32_t* inflight_comp,
    uint64_t* inflight_cookie,
    int32_t* ram_inflight_slot,
    int32_t* ram_inflight_comp,
    uint64_t* ram_inflight_cookie,
    int32_t* admit_score,
    int32_t* vram_owner,
    uint64_t* vram_last_use,
    uint64_t* vram_pin_step,
    int32_t* vram_slot_comp,
    uint64_t* vram_slot_cookie,
    int32_t* ram_owner,
    uint64_t* ram_last_use,
    int32_t* ram_slot_comp,
    uint64_t* ram_slot_cookie,
    const int32_t* route_ids,
    const float* route_weights,
    const int32_t* num_valid_tokens_ptr,
    int32_t* out_local_ids,
    float* out_weights,
    int32_t* active_count_out,
    int32_t* active_expert_ids,
    int32_t* gather_src_slots,
    int32_t* wait_comp_slots,
    uint64_t* wait_cookies,
    int layer, int E, int T_cap, int top_k, int S_active,
    int tile_start, int tile_end
) {
    if (blockIdx.x != 0) return;
    const int tid = threadIdx.x;
    const int n_tok = (num_valid_tokens_ptr != nullptr)
        ? min(T_cap, max(0, *num_valid_tokens_ptr))
        : T_cap;

    const bool live = (dir_meta[0] > 0);
    if (!live) {
        const int total_rk = T_cap * top_k;
        for (int i = tid; i < total_rk; i += 256) {
            int t = i / top_k;
            int k = i - t * top_k;
            int e = route_ids[i];
            if (t < n_tok && e >= 0 && e < E && (tile_start < 0 || (e >= tile_start && e < tile_end))) {
                out_local_ids[i] = (tile_start >= 0) ? (e - tile_start) : (k % S_active);
                out_weights[i] = route_weights[i];
            } else {
                out_local_ids[i] = k % S_active;
                out_weights[i] = 0.0f;
            }
        }
        if (tid == 0) *active_count_out = 0;
        return;
    }

    __shared__ int16_t s_exp_to_loc[SMEM_CAP];
    __shared__ int32_t s_active_e[MAX_STAGING_SLOTS];
    __shared__ int8_t s_resolved[MAX_STAGING_SLOTS];
    __shared__ int32_t s_miss_u[MAX_STAGING_SLOTS];
    __shared__ int32_t s_U;
    __shared__ int32_t s_M;
    __shared__ uint64_t s_step_clock;
    __shared__ int64_t s_vbase, s_vcap, s_rbase, s_rcap;
    __shared__ uint64_t s_vscore[SMEM_CAP];
    __shared__ uint64_t s_rscore[SMEM_CAP];
    __shared__ uint64_t s_red_v[8];
    __shared__ int32_t s_red_i[8];
    __shared__ int32_t s_is_dev;
    __shared__ uint64_t* s_comp;
    __shared__ uint64_t s_ring_cap;
    __shared__ uint64_t s_comp_slots;

    auto* hdr = reinterpret_cast<ControlHeader*>(control_raw);

    for (int e = tid; e < E; e += 256) s_exp_to_loc[e] = -1;
    if (tid == 0) {
        s_step_clock = static_cast<uint64_t>(++dir_meta[7]);
        s_vbase = m_vram_base(dir_meta, layer);
        s_vcap = m_vram_cap(dir_meta, layer);
        s_rbase = m_ram_base(dir_meta, layer);
        s_rcap = m_ram_cap(dir_meta, layer);
        s_U = 0;
        s_M = 0;
    }
    __syncthreads();

    const int s_cap = min(S_active, MAX_STAGING_SLOTS);
    const int total_rk = T_cap * top_k;
    const int valid_rk = n_tok * top_k;

    // Phase 1: Deterministic deduplication & local-id remapping
    if (T_cap <= 8 && tile_start < 0) {
        // Fast decode path (<= 80 pairs): O(1) SMEM map on tid 0 (~0.4 us), parallel zero-pad tail
        if (tid == 0) {
            int U = 0;
            for (int i = 0; i < valid_rk; ++i) {
                int e = route_ids[i];
                if (e < 0 || e >= E) {
                    out_local_ids[i] = 0;
                    out_weights[i] = 0.0f;
                    continue;
                }
                int16_t loc = s_exp_to_loc[e];
                if (loc < 0) {
                    if (U < s_cap) {
                        loc = static_cast<int16_t>(U);
                        s_exp_to_loc[e] = loc;
                        s_active_e[U] = e;
                        active_expert_ids[U] = e;
                        ++U;
                    } else {
                        out_local_ids[i] = 0;
                        out_weights[i] = 0.0f;
                        continue;
                    }
                }
                out_local_ids[i] = static_cast<int32_t>(loc);
                out_weights[i] = route_weights[i];
            }
            s_U = U;
            *active_count_out = U;
        }
        for (int i = valid_rk + tid; i < total_rk; i += 256) {
            out_local_ids[i] = 0;
            out_weights[i] = 0.0f;
        }
        __syncthreads();
    } else {
        // Parallel prefill/tiled path: mark active experts across 256 threads -> compact -> parallel remap
        for (int i = tid; i < valid_rk; i += 256) {
            int e = route_ids[i];
            if (e >= 0 && e < E && (tile_start < 0 || (e >= tile_start && e < tile_end))) {
                s_exp_to_loc[e] = 1;
            }
        }
        __syncthreads();
        if (tid == 0) {
            int U = 0;
            const int e_lo = (tile_start >= 0) ? tile_start : 0;
            const int e_hi = (tile_start >= 0) ? min(E, tile_end) : E;
            for (int e = e_lo; e < e_hi; ++e) {
                if (s_exp_to_loc[e] > 0 && U < s_cap) {
                    s_exp_to_loc[e] = static_cast<int16_t>(U);
                    s_active_e[U] = e;
                    active_expert_ids[U] = e;
                    ++U;
                } else {
                    s_exp_to_loc[e] = -1;
                }
            }
            s_U = U;
            *active_count_out = U;
        }
        __syncthreads();
        for (int i = tid; i < total_rk; i += 256) {
            if (i < valid_rk) {
                int e = route_ids[i];
                int16_t loc = (e >= 0 && e < E) ? s_exp_to_loc[e] : static_cast<int16_t>(-1);
                if (loc >= 0) {
                    out_local_ids[i] = static_cast<int32_t>(loc);
                    out_weights[i] = route_weights[i];
                    continue;
                }
            }
            out_local_ids[i] = 0;
            out_weights[i] = 0.0f;
        }
        __syncthreads();
    }

    const int U = s_U;
    if (U == 0) return;

    // Fast path for 100%-resident VRAM: avoid PCIe ControlHeader reads completely!
    const uint64_t step_clock = s_step_clock;
    if (dir_meta[12] != 0) {
        if (tid < U) {
            int e = s_active_e[tid];
            int idx = layer * E + e;
            int32_t s = vram_slot[idx];
            gather_src_slots[tid] = s;
            wait_comp_slots[tid] = -1;
            wait_cookies[tid] = 0;
        }
        return;
    }

    if (tid == 0) {
        bool dev_c = is_dev_completions(hdr, dev_comp);
        s_is_dev = dev_c ? 1 : 0;
        s_comp = dev_c ? dev_comp : completions_ptr(hdr, dev_comp);
        s_ring_cap = static_cast<uint64_t>(hdr->ring_capacity);
        s_comp_slots = static_cast<uint64_t>(hdr->completion_slots);
    }
    __syncthreads();
    const bool is_dev = (s_is_dev != 0);
    uint64_t* comp = s_comp;

    // Phase 2: Parallel Pass 1 across U threads — retire completed inflight transfers & pin all active hits
    if (tid < U) {
        int e = s_active_e[tid];
        int idx = layer * E + e;
        int32_t r_inf = ram_inflight_slot[idx];
        if (r_inf >= 0 && ld_comp_u64(comp + ram_inflight_comp[idx], is_dev) >= ram_inflight_cookie[idx]) {
            ram_slot[idx] = r_inf;
            ram_owner[r_inf] = e;
            ram_slot_comp[r_inf] = -1;
            ram_inflight_slot[idx] = -1;
        }
        int32_t v_inf = inflight_slot[idx];
        if (v_inf >= 0 && ld_comp_u64(comp + inflight_comp[idx], is_dev) >= inflight_cookie[idx]) {
            if (inflight_is_bypass[idx] == 0) {
                vram_slot[idx] = v_inf;
                vram_owner[v_inf] = e;
            }
            vram_slot_comp[v_inf] = -1;
            inflight_slot[idx] = -1;
        }
        admit_score[idx] += 1;
        int32_t vs = vram_slot[idx];
        if (vs >= 0) {
            vram_pin_step[vs] = step_clock;
            vram_last_use[vs] = step_clock;
            int32_t rs_hit = ram_slot[idx];
            if (rs_hit >= 0) ram_last_use[rs_hit] = step_clock;
            gather_src_slots[tid] = vs;
            wait_comp_slots[tid] = -1;
            wait_cookies[tid] = 0;
            s_resolved[tid] = 1;
        } else if (inflight_slot[idx] >= 0) {
            int32_t s = inflight_slot[idx];
            vram_pin_step[s] = step_clock;
            vram_last_use[s] = step_clock;
            int32_t rs_hit = ram_slot[idx];
            if (rs_hit >= 0) ram_last_use[rs_hit] = step_clock;
            gather_src_slots[tid] = s;
            wait_comp_slots[tid] = inflight_comp[idx];
            wait_cookies[tid] = inflight_cookie[idx];
            s_resolved[tid] = 1;
        } else {
            s_resolved[tid] = 0;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int M = 0;
        for (int u = 0; u < U; ++u) {
            if (!s_resolved[u]) s_miss_u[M++] = u;
        }
        s_M = M;
        dir_meta[13] += (U - M);
    }
    __syncthreads();
    const int M = s_M;
    if (M == 0) return;

    // Phase 3: Parallel snapshot of layer's VRAM & RAM eviction scores into SMEM (~1 us total!)
    const int vcap = static_cast<int>(min(s_vcap, static_cast<int64_t>(SMEM_CAP)));
    const int rcap = static_cast<int>(min(s_rcap, static_cast<int64_t>(SMEM_CAP)));
    const int64_t vbase = s_vbase;
    const int64_t rbase = s_rbase;

    for (int i = tid; i < vcap; i += 256) {
        int32_t s = static_cast<int32_t>(vbase + i);
        uint64_t sc = UINT64_MAX;
        if (vram_pin_step[s] < step_clock) {
            int32_t cs = vram_slot_comp[s];
            bool busy = false;
            if (cs >= 0) {
                if (ld_comp_u64(comp + cs, is_dev) < vram_slot_cookie[s]) {
                    busy = true;
                } else {
                    vram_slot_comp[s] = -1;
                }
            }
            if (!busy) {
                int32_t own = vram_owner[s];
                sc = (own < 0) ? uint64_t{0} : (vram_last_use[s] > 1 ? vram_last_use[s] : uint64_t{1});
            }
        }
        s_vscore[i] = sc;
    }
    for (int i = tid; i < rcap; i += 256) {
        int32_t s = static_cast<int32_t>(rbase + i);
        uint64_t sc = UINT64_MAX;
        int32_t cs = ram_slot_comp[s];
        bool busy = false;
        if (cs >= 0) {
            if (ld_comp_u64(comp + cs, is_dev) < ram_slot_cookie[s]) {
                busy = true;
            } else {
                ram_slot_comp[s] = -1;
            }
        }
        if (!busy) {
            int32_t own = ram_owner[s];
            if (own < 0) {
                sc = 0ULL;
            } else if (s_exp_to_loc[own] < 0) {
                // Never evict a RAM expert that is active in this step (needed for a concurrent RAM hit!).
                // When RAM is inclusive (rcap >= vcap), use pure recency LRU so hot VRAM-resident
                // experts keep their RAM backing copy instead of dropping to NVMe upon VRAM eviction.
                uint64_t lu = ram_last_use[s] > 1 ? ram_last_use[s] : uint64_t{1};
                sc = (rcap >= vcap)
                    ? lu
                    : ((vram_slot[layer * E + own] >= 0) ? lu : ((1ULL << 62) | lu));
            }
        }
        s_rscore[i] = sc;
    }
    __syncthreads();

    // Phase 4: Parallel victim selection + batched DEMAND submission across M misses
    __shared__ uint64_t s_tail;
    __shared__ uint64_t s_cached_head;
    __shared__ uint64_t s_start_tail;
    __shared__ int32_t s_need_ram;
    if (tid == 0) {
        s_start_tail = hdr->cmd_tail;
        s_tail = s_start_tail;
        s_cached_head = ld_acquire_sys_u64(&hdr->cmd_head);
    }
    __syncthreads();

    const int64_t slab_bytes = dir_meta[2];
    const uint64_t epoch = static_cast<uint64_t>(dir_meta[10]);
    const int64_t bypass_base = dir_meta[5];
    const int64_t bypass_cap = dir_meta[6];
    const uint64_t ring_cap = s_ring_cap;
    const uint64_t comp_slots = s_comp_slots;

    for (int m = 0; m < M; ++m) {
        const int u = s_miss_u[m];
        const int e = s_active_e[u];
        const int idx = layer * E + e;

        int32_t best_vi = -1;
        uint64_t best_vv = UINT64_MAX;
        if (vcap > 0) {
            smem_pick_min_u64(s_vscore, vcap, tid, s_red_v, s_red_i, best_vi, best_vv);
        }

        if (tid == 0) {
            // Non-polluting prefill policy: tiled prefill sweeps (tile_start >= 0) touch all E
            // experts sequentially and must not evict the hot decode working set from Host RAM.
            s_need_ram = (tile_start < 0 && ram_slot[idx] < 0 && ram_inflight_slot[idx] < 0 && rcap > 0) ? 1 : 0;
        }
        __syncthreads();

        int32_t best_ri = -1;
        uint64_t best_rv = UINT64_MAX;
        if (s_need_ram) {
            smem_pick_min_u64(s_rscore, rcap, tid, s_red_v, s_red_i, best_ri, best_rv);
        }

        if (tid == 0) {
            const bool want_promote = (vcap > 0) && (tile_start < 0)
                && (admit_score[idx] >= ADMIT_THRESHOLD || bypass_cap == 0);
            int32_t dst_vram = -1;
            bool is_bypass = false;

            if (best_vi >= 0 && (want_promote || best_vv == 0ULL)) {
                dst_vram = static_cast<int32_t>(vbase + best_vi);
                s_vscore[best_vi] = UINT64_MAX;
                int32_t old_e = vram_owner[dst_vram];
                if (old_e >= 0) {
                    int old_idx = layer * E + old_e;
                    if (vram_slot[old_idx] == dst_vram) vram_slot[old_idx] = -1;
                    if (inflight_slot[old_idx] == dst_vram) inflight_slot[old_idx] = -1;
                }
                vram_owner[dst_vram] = e;
            }
            if (dst_vram < 0 && bypass_cap > 0) {
                // Non-blocking scan for a free/completed bypass slot first!
                for (int64_t try_i = 0; try_i < bypass_cap; ++try_i) {
                    int32_t cand = static_cast<int32_t>(bypass_base + (dir_meta[8]++ % bypass_cap));
                    if (vram_pin_step[cand] == step_clock) continue;
                    int32_t cs = vram_slot_comp[cand];
                    if (cs >= 0) {
                        if (ld_comp_u64(comp + cs, is_dev) < vram_slot_cookie[cand]) continue;
                        vram_slot_comp[cand] = -1;
                    }
                    dst_vram = cand;
                    is_bypass = true;
                    break;
                }
                // Rare fallback: if all bypass slots are simultaneously in-flight, wait on one unpinned slot
                if (dst_vram < 0) {
                    for (int64_t try_i = 0; try_i < bypass_cap; ++try_i) {
                        int32_t cand = static_cast<int32_t>(bypass_base + (dir_meta[8]++ % bypass_cap));
                        if (vram_pin_step[cand] == step_clock) continue;
                        int32_t cs = vram_slot_comp[cand];
                        if (cs >= 0) {
                            wait_cookie(hdr, comp, static_cast<uint32_t>(cs), vram_slot_cookie[cand], is_dev);
                            vram_slot_comp[cand] = -1;
                        }
                        dst_vram = cand;
                        is_bypass = true;
                        break;
                    }
                }
            }
            if (dst_vram < 0 && best_vi >= 0) {
                dst_vram = static_cast<int32_t>(vbase + best_vi);
                s_vscore[best_vi] = UINT64_MAX;
                int32_t old_e = vram_owner[dst_vram];
                if (old_e >= 0) {
                    int old_idx = layer * E + old_e;
                    if (vram_slot[old_idx] == dst_vram) vram_slot[old_idx] = -1;
                    if (inflight_slot[old_idx] == dst_vram) inflight_slot[old_idx] = -1;
                }
                vram_owner[dst_vram] = e;
                is_bypass = false;
            }
            if (dst_vram < 0 && vcap > 0) {
                // Last resort (only if bypass_cap == 0 and every persistent slot was future-pinned by prefetch)
                for (int i = 0; i < vcap; ++i) {
                    int32_t s = static_cast<int32_t>(vbase + i);
                    if (vram_pin_step[s] == step_clock) continue;
                    int32_t cs = vram_slot_comp[s];
                    if (cs >= 0 && ld_comp_u64(comp + cs, is_dev) < vram_slot_cookie[s]) continue;
                    vram_slot_comp[s] = -1;
                    int32_t old_e = vram_owner[s];
                    if (old_e >= 0) {
                        int old_idx = layer * E + old_e;
                        if (vram_slot[old_idx] == s) vram_slot[old_idx] = -1;
                        if (inflight_slot[old_idx] == s) inflight_slot[old_idx] = -1;
                    }
                    vram_owner[s] = e;
                    dst_vram = s;
                    is_bypass = false;
                    break;
                }
            }

            vram_pin_step[dst_vram] = step_clock;
            vram_last_use[dst_vram] = step_clock;

            uint64_t cookie = static_cast<uint64_t>(++dir_meta[9]);
            uint32_t cslot = static_cast<uint32_t>(dir_meta[11]++ % static_cast<int64_t>(comp_slots));

            TransferCommand cmd{};
            cmd.priority = PRIO_DEMAND;
            cmd.extent_id = static_cast<uint32_t>(idx);
            cmd.completion_slot = cslot;
            cmd.device_offset = static_cast<uint64_t>(dst_vram) * static_cast<uint64_t>(slab_bytes);
            cmd.nbytes = static_cast<uint64_t>(slab_bytes);
            cmd.epoch = epoch;
            cmd.signal_value = cookie;

            int32_t rslot = ram_slot[idx];
            if (rslot >= 0) {
                cmd.opcode = OPCODE_HOST_TO_DEV;
                cmd.host_offset = static_cast<uint64_t>(rslot) * static_cast<uint64_t>(slab_bytes);
                ram_last_use[rslot] = step_clock;
                ram_slot_comp[rslot] = static_cast<int32_t>(cslot);
                ram_slot_cookie[rslot] = cookie;
                if (rslot >= rbase && rslot < rbase + rcap) {
                    s_rscore[rslot - rbase] = UINT64_MAX;
                }
                dir_meta[14] += 1;
            } else {
                cmd.opcode = OPCODE_DISK_TO_DEV;
                int32_t new_rslot = -1;
                if (best_ri >= 0) {
                    new_rslot = static_cast<int32_t>(rbase + best_ri);
                    s_rscore[best_ri] = UINT64_MAX;
                    int32_t old_re = ram_owner[new_rslot];
                    if (old_re >= 0) {
                        int old_ridx = layer * E + old_re;
                        if (ram_slot[old_ridx] == new_rslot) ram_slot[old_ridx] = -1;
                        if (ram_inflight_slot[old_ridx] == new_rslot) ram_inflight_slot[old_ridx] = -1;
                    }
                    cmd.host_offset = static_cast<uint64_t>(new_rslot) * static_cast<uint64_t>(slab_bytes);
                    ram_owner[new_rslot] = e;
                    ram_last_use[new_rslot] = step_clock;
                    ram_slot_comp[new_rslot] = static_cast<int32_t>(cslot);
                    ram_slot_cookie[new_rslot] = cookie;
                    ram_inflight_slot[idx] = new_rslot;
                    ram_inflight_comp[idx] = static_cast<int32_t>(cslot);
                    ram_inflight_cookie[idx] = cookie;
                } else {
                    cmd.host_offset = BOUNCE_HOST_OFFSET;
                }
                dir_meta[15] += 1;
            }

            stage_cmd(hdr, ring_cap, s_tail, s_cached_head, cmd, true);
            vram_slot_comp[dst_vram] = static_cast<int32_t>(cslot);
            vram_slot_cookie[dst_vram] = cookie;
            inflight_slot[idx] = dst_vram;
            inflight_is_bypass[idx] = is_bypass ? 1 : 0;
            inflight_comp[idx] = static_cast<int32_t>(cslot);
            inflight_cookie[idx] = cookie;
            gather_src_slots[u] = dst_vram;
            wait_comp_slots[u] = static_cast<int32_t>(cslot);
            wait_cookies[u] = cookie;
        }
        __syncthreads();
    }

    if (tid == 0 && s_tail > s_start_tail) {
        commit_ring_tail(hdr, s_tail);
    }
}

// ==================== Shared BF16/FP32 Vectorized Dot-Product Helpers ====================

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ float dot_bf16_uint4(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    int H, int lane, int stride
) {
    // Coalesced 16-byte (8 x bf16) vectorized dot product; H must be a multiple of 8.
    const uint4* a4 = reinterpret_cast<const uint4*>(a);
    const uint4* b4 = reinterpret_cast<const uint4*>(b);
    const int n4 = H >> 3;
    float acc = 0.0f;
    for (int i = lane; i < n4; i += stride) {
        uint4 va = a4[i];
        uint4 vb = b4[i];
        const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&va);
        const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&vb);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fa = __bfloat1622float2(pa[k]);
            float2 fb = __bfloat1622float2(pb[k]);
            acc += fa.x * fb.x + fa.y * fb.y;
        }
    }
    return acc;
}

__device__ __forceinline__ float dot_f32_bf16_uint4(
    const float* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    int H, int lane, int stride
) {
    const uint4* b4 = reinterpret_cast<const uint4*>(b);
    const int n4 = H >> 3;
    float acc = 0.0f;
    for (int i = lane; i < n4; i += stride) {
        uint4 vb = b4[i];
        const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&vb);
        const int base = i << 3;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fb = __bfloat1622float2(pb[k]);
            acc += a[base + 2 * k] * fb.x + a[base + 2 * k + 1] * fb.y;
        }
    }
    return acc;
}

template <int MAX_T>
__device__ __forceinline__ void dot_f32_bf16_uint4_multi(
    const float* __restrict__ a_mat,  // [tc, stride_a], stride_a multiple of 8
    const __nv_bfloat16* __restrict__ b,
    int H, int stride_a, int tc, int lane, float out[MAX_T]
) {
    const uint4* b4 = reinterpret_cast<const uint4*>(b);
    const int n4 = H >> 3;
    const int sa4 = stride_a >> 2;
    const float4* a4 = reinterpret_cast<const float4*>(a_mat);
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) out[t] = 0.0f;
    for (int i = lane; i < n4; i += 32) {
        uint4 vb = b4[i];
        const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&vb);
        float2 f0 = __bfloat1622float2(pb[0]);
        float2 f1 = __bfloat1622float2(pb[1]);
        float2 f2 = __bfloat1622float2(pb[2]);
        float2 f3 = __bfloat1622float2(pb[3]);
        const int i2 = i << 1;
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < tc) {
                float4 r0 = a4[t * sa4 + i2];
                float4 r1 = a4[t * sa4 + i2 + 1];
                out[t] += r0.x * f0.x + r0.y * f0.y + r0.z * f1.x + r0.w * f1.y
                        + r1.x * f2.x + r1.y * f2.y + r1.z * f3.x + r1.w * f3.y;
            }
        }
    }
}

template <int MAX_T>
__device__ __forceinline__ void dot_bf16_uint4_multi(
    const __nv_bfloat16* __restrict__ a_mat,  // [tc, H]
    const __nv_bfloat16* __restrict__ b,
    int H, int tc, int lane, float out[MAX_T]
) {
    const uint4* b4 = reinterpret_cast<const uint4*>(b);
    const int n4 = H >> 3;
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) out[t] = 0.0f;
    for (int i = lane; i < n4; i += 32) {
        uint4 vb = b4[i];
        const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&vb);
        float2 fb0 = __bfloat1622float2(pb[0]);
        float2 fb1 = __bfloat1622float2(pb[1]);
        float2 fb2 = __bfloat1622float2(pb[2]);
        float2 fb3 = __bfloat1622float2(pb[3]);
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < tc) {
                uint4 va = reinterpret_cast<const uint4*>(a_mat + static_cast<size_t>(t) * H)[i];
                const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&va);
                float2 fa0 = __bfloat1622float2(pa[0]);
                float2 fa1 = __bfloat1622float2(pa[1]);
                float2 fa2 = __bfloat1622float2(pa[2]);
                float2 fa3 = __bfloat1622float2(pa[3]);
                out[t] += fa0.x * fb0.x + fa0.y * fb0.y
                        + fa1.x * fb1.x + fa1.y * fb1.y
                        + fa2.x * fb2.x + fa2.y * fb2.y
                        + fa3.x * fb3.x + fa3.y * fb3.y;
            }
        }
    }
}

// ==================== Kernel 3: ShadowRecurDepthAttn Predictor (D <= 1024) ====================
// Shared canonical input + per-layer LoRA-r + expert embedding -> continuous cross-layer GRU
// state s_l -> 4-head causal depth-axis self-attention over [s_0..s_l] -> shared 4-block
// FiLM-modulated SwiGLU trunk -> optional NVMe block -> folded Q_eff dual-horizon scoring.

__global__ void shadow_encode_lo_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    const __nv_bfloat16* __restrict__ h_in,     // [T, H]
    const int32_t* __restrict__ route_ids,      // [T, top_k]
    const float* __restrict__ route_weights,    // [T, top_k]
    const int32_t* __restrict__ num_valid_ptr,
    const __nv_bfloat16* __restrict__ lora_a,   // [R_in, H] (1/h_scale pre-folded!)
    const __nv_bfloat16* __restrict__ e_emb,    // [E, E_dim]
    float* __restrict__ a_out,                  // [T, R_in]
    float* __restrict__ e_out,                  // [T, E_dim]
    int T_cap, int H, int E, int top_k, int R_in, int E_dim
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    const int n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    if (n_tok <= 0) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c = blockIdx.x * 8 + warp;

    if (c < R_in) {
        const __nv_bfloat16* wa = lora_a + static_cast<size_t>(c) * H;
        for (int t0 = 0; t0 < n_tok; t0 += 4) {
            const int tc = min(4, n_tok - t0);
            float acc[4];
            dot_bf16_uint4_multi<4>(h_in + static_cast<size_t>(t0) * H, wa, H, tc, lane, acc);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k < tc) {
                    float s = warp_sum(acc[k]);
                    if (lane == 0) a_out[(t0 + k) * R_in + c] = s;
                }
            }
        }
    }
    if (c < E_dim && lane == 0) {
        for (int t = 0; t < n_tok; ++t) {
            float val = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                int e = route_ids[t * top_k + k];
                float wk = route_weights[t * top_k + k];
                if (e >= 0 && e < E && wk != 0.0f) {
                    val += wk * __bfloat162float(e_emb[static_cast<size_t>(e) * E_dim + c]);
                }
            }
            e_out[t * E_dim + c] = val;
        }
    }
}

__global__ void shadow_encode_hi_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    const __nv_bfloat16* __restrict__ h_in,         // [T, H]
    const float* __restrict__ a_in,                 // [T, R_in]
    const float* __restrict__ e_in,                 // [T, E_dim]
    const int32_t* __restrict__ num_valid_ptr,
    const __nv_bfloat16* __restrict__ shared_pin,   // [D, H]
    const __nv_bfloat16* __restrict__ lora_b,       // [D, R_in]
    const __nv_bfloat16* __restrict__ e_up,         // [D, E_dim]
    const __nv_bfloat16* __restrict__ p_in_b,       // [D]
    float* __restrict__ u_out,                      // [T, D] (or shadow_state directly if layer == 0!)
    int T_cap, int H, int D, int R_in, int E_dim, float inv_h_scale
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    const int n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    if (n_tok <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = blockIdx.x * 8 + warp;

    __shared__ float s_a[4 * 512];
    __shared__ float s_e[4 * 512];

    const __nv_bfloat16* wp = (d < D) ? (shared_pin + static_cast<size_t>(d) * H) : nullptr;
    const __nv_bfloat16* wb = (d < D) ? (lora_b + static_cast<size_t>(d) * R_in) : nullptr;
    const __nv_bfloat16* we = (d < D) ? (e_up + static_cast<size_t>(d) * E_dim) : nullptr;
    const float bd = (d < D) ? __bfloat162float(p_in_b[d]) : 0.0f;

    for (int t0 = 0; t0 < n_tok; t0 += 4) {
        const int tc = min(4, n_tok - t0);
        for (int k = 0; k < tc; ++k) {
            for (int j = tid; j < R_in; j += 256) s_a[k * R_in + j] = a_in[(t0 + k) * R_in + j];
            for (int j = tid; j < E_dim; j += 256) s_e[k * E_dim + j] = e_in[(t0 + k) * E_dim + j];
        }
        __syncthreads();
        if (d < D) {
            float dp[4], db[4], de[4];
            dot_bf16_uint4_multi<4>(h_in + static_cast<size_t>(t0) * H, wp, H, tc, lane, dp);
            dot_f32_bf16_uint4_multi<4>(s_a, wb, R_in, R_in, tc, lane, db);
            dot_f32_bf16_uint4_multi<4>(s_e, we, E_dim, E_dim, tc, lane, de);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k < tc) {
                    float sp = warp_sum(dp[k]);
                    float sb = warp_sum(db[k]);
                    float se = warp_sum(de[k]);
                    if (lane == 0) u_out[(t0 + k) * D + d] = inv_h_scale * sp + sb + se + bd;
                }
            }
        }
        __syncthreads();
    }
}

__global__ void shadow_gru_norm_gate_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    const float* __restrict__ s_prev,          // [T, D]
    const float* __restrict__ u_in,            // [T, D]
    const int32_t* __restrict__ num_valid_ptr,
    const __nv_bfloat16* __restrict__ ns_w,    // [D]
    const __nv_bfloat16* __restrict__ nu_w,    // [D]
    const __nv_bfloat16* __restrict__ wz,      // [D, 2*D]
    const __nv_bfloat16* __restrict__ bz,      // [D]
    const __nv_bfloat16* __restrict__ wr,      // [D, 2*D]
    const __nv_bfloat16* __restrict__ br,      // [D]
    float* __restrict__ z_out,                 // [T, D]
    float* __restrict__ rsn_out,               // [T, D]
    float* __restrict__ un_out,                // [T, D]
    int T_cap, int D
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    const int n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    if (n_tok <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = blockIdx.x * 8 + warp;
    const float inv_D = 1.0f / static_cast<float>(D);

    __shared__ float s_sn[2 * 1024];
    __shared__ float s_un[2 * 1024];
    __shared__ float s_red1[8];
    __shared__ float s_red2[8];

    for (int t0 = 0; t0 < n_tok; t0 += 2) {
        const int tc = min(2, n_tok - t0);
        for (int k = 0; k < tc; ++k) {
            const int t = t0 + k;
            float sq_s = 0.0f, sq_u = 0.0f;
            for (int j = tid; j < D; j += 256) {
                float vs = s_prev[t * D + j];
                float vu = u_in[t * D + j];
                s_sn[k * D + j] = vs;
                s_un[k * D + j] = vu;
                sq_s += vs * vs;
                sq_u += vu * vu;
            }
            sq_s = warp_sum(sq_s);
            sq_u = warp_sum(sq_u);
            if (lane == 0) { s_red1[warp] = sq_s; s_red2[warp] = sq_u; }
            __syncthreads();
            if (tid == 0) {
                float ts = 0.0f, tu = 0.0f;
                for (int w = 0; w < 8; ++w) { ts += s_red1[w]; tu += s_red2[w]; }
                s_red1[0] = rsqrtf(ts * inv_D + 1e-5f);
                s_red2[0] = rsqrtf(tu * inv_D + 1e-5f);
            }
            __syncthreads();
            const float rs = s_red1[0];
            const float ru = s_red2[0];
            for (int j = tid; j < D; j += 256) {
                s_sn[k * D + j] = s_sn[k * D + j] * rs * __bfloat162float(ns_w[j]);
                s_un[k * D + j] = s_un[k * D + j] * ru * __bfloat162float(nu_w[j]);
            }
            __syncthreads();
        }

        if (d < D) {
            const size_t row_off = static_cast<size_t>(d) * (2 * D);
            float dz0[2], dz1[2], dr0[2], dr1[2];
            dot_f32_bf16_uint4_multi<2>(s_sn, wz + row_off, D, D, tc, lane, dz0);
            dot_f32_bf16_uint4_multi<2>(s_un, wz + row_off + D, D, D, tc, lane, dz1);
            dot_f32_bf16_uint4_multi<2>(s_sn, wr + row_off, D, D, tc, lane, dr0);
            dot_f32_bf16_uint4_multi<2>(s_un, wr + row_off + D, D, D, tc, lane, dr1);
            const float bzd = __bfloat162float(bz[d]);
            const float brd = __bfloat162float(br[d]);
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                if (k < tc) {
                    float dz = warp_sum(dz0[k] + dz1[k]);
                    float dr = warp_sum(dr0[k] + dr1[k]);
                    if (lane == 0) {
                        const int t = t0 + k;
                        float z = 1.0f / (1.0f + expf(-(dz + bzd)));
                        float r = 1.0f / (1.0f + expf(-(dr + brd)));
                        z_out[t * D + d] = z;
                        rsn_out[t * D + d] = r * s_sn[k * D + d];
                        un_out[t * D + d] = s_un[k * D + d];
                    }
                }
            }
        }
        __syncthreads();
    }
}

__global__ void shadow_gru_cand_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    float* __restrict__ s_state,               // [T, D] updated in-place!
    const float* __restrict__ z_in,            // [T, D]
    const float* __restrict__ rsn_in,          // [T, D]
    const float* __restrict__ un_in,           // [T, D]
    const int32_t* __restrict__ num_valid_ptr,
    const __nv_bfloat16* __restrict__ wc,      // [D, 2*D]
    const __nv_bfloat16* __restrict__ bc,      // [D]
    int T_cap, int D
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    const int n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    if (n_tok <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = blockIdx.x * 8 + warp;

    __shared__ float s_rsn[2 * 1024];
    __shared__ float s_un[2 * 1024];

    for (int t0 = 0; t0 < n_tok; t0 += 2) {
        const int tc = min(2, n_tok - t0);
        for (int k = 0; k < tc; ++k) {
            const int t = t0 + k;
            for (int j = tid; j < D; j += 256) {
                s_rsn[k * D + j] = rsn_in[t * D + j];
                s_un[k * D + j] = un_in[t * D + j];
            }
        }
        __syncthreads();
        if (d < D) {
            const size_t row_off = static_cast<size_t>(d) * (2 * D);
            float dc0[2], dc1[2];
            dot_f32_bf16_uint4_multi<2>(s_rsn, wc + row_off, D, D, tc, lane, dc0);
            dot_f32_bf16_uint4_multi<2>(s_un, wc + row_off + D, D, D, tc, lane, dc1);
            const float bcd = __bfloat162float(bc[d]);
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                if (k < tc) {
                    float dc = warp_sum(dc0[k] + dc1[k]);
                    if (lane == 0) {
                        const int t = t0 + k;
                        float cand = silu_f(dc + bcd);
                        float z = z_in[t * D + d];
                        float prev = s_state[t * D + d];
                        s_state[t * D + d] = (1.0f - z) * prev + z * cand;
                    }
                }
            }
        }
        __syncthreads();
    }
}

__global__ void shadow_depth_attn_qkv_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    const float* __restrict__ s_state,         // [T, D]
    const int32_t* __restrict__ num_valid_ptr,
    const __nv_bfloat16* __restrict__ da_nw,   // [D]
    const __nv_bfloat16* __restrict__ da_qw,   // [D_attn, D]
    const __nv_bfloat16* __restrict__ da_kvw,  // [2*D_attn, D]
    float* __restrict__ q_out,                 // [T, D_attn]
    float* __restrict__ kv_cache,              // [L, 2, 8, D_attn]
    int layer, int T_cap, int D, int D_attn
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    const int n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    if (n_tok <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c = blockIdx.x * 8 + warp;
    const float inv_D = 1.0f / static_cast<float>(D);

    __shared__ float s_x[1024];
    __shared__ float s_red[8];

    const size_t k_layer_base = (static_cast<size_t>(layer) * 2) * 8 * D_attn;
    const size_t v_layer_base = (static_cast<size_t>(layer) * 2 + 1) * 8 * D_attn;

    for (int t = 0; t < n_tok; ++t) {
        float sq = 0.0f;
        for (int j = tid; j < D; j += 256) {
            float v = s_state[t * D + j];
            s_x[j] = v;
            sq += v * v;
        }
        sq = warp_sum(sq);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_red[w];
            s_red[0] = rsqrtf(tot * inv_D + 1e-5f);
        }
        __syncthreads();
        const float r = s_red[0];
        for (int j = tid; j < D; j += 256) s_x[j] = s_x[j] * r * __bfloat162float(da_nw[j]);
        __syncthreads();

        if (c < D_attn) {
            float dq = warp_sum(dot_f32_bf16_uint4(s_x, da_qw + static_cast<size_t>(c) * D, D, lane, 32));
            float dk = warp_sum(dot_f32_bf16_uint4(s_x, da_kvw + static_cast<size_t>(c) * D, D, lane, 32));
            float dv = warp_sum(dot_f32_bf16_uint4(s_x, da_kvw + static_cast<size_t>(D_attn + c) * D, D, lane, 32));
            if (lane == 0) {
                q_out[t * D_attn + c] = dq;
                kv_cache[k_layer_base + static_cast<size_t>(t) * D_attn + c] = dk;
                kv_cache[v_layer_base + static_cast<size_t>(t) * D_attn + c] = dv;
            }
        }
        __syncthreads();
    }
}

// 4 CTAs (1 per head), 64 threads (hd = 64): causal scaled dot-product attention over j = 0 .. layer!
__global__ void shadow_depth_attn_sdpa_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    const float* __restrict__ q_in,            // [T, D_attn]
    const float* __restrict__ kv_cache,        // [L, 2, 8, D_attn]
    const int32_t* __restrict__ num_valid_ptr,
    float* __restrict__ attn_out,              // [T, D_attn]
    int layer, int T_cap, int D_attn
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    const int n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    if (n_tok <= 0) return;

    const int head = blockIdx.x;  // 0..3
    const int i = threadIdx.x;    // 0..63
    const int warp = i >> 5;
    const int lane = i & 31;
    const int c = head * 64 + i;
    const int depth = layer + 1;

    __shared__ float s_w[2];
    __shared__ float s_scores[128];
    const float scale = 0.125f;  // 1 / sqrt(64)

    for (int t = 0; t < n_tok; ++t) {
        const float qv = q_in[t * D_attn + c];
        for (int j = 0; j < depth; ++j) {
            const size_t k_off = (static_cast<size_t>(j) * 2) * 8 * D_attn + static_cast<size_t>(t) * D_attn + c;
            float prod = qv * kv_cache[k_off];
            prod = warp_sum(prod);
            if (lane == 0) s_w[warp] = prod;
            __syncthreads();
            if (i == 0) s_scores[j] = (s_w[0] + s_w[1]) * scale;
            __syncthreads();
        }
        // Softmax across 0 .. depth - 1 on thread 0 (depth <= 48, < 0.2 us)
        if (i == 0) {
            float mx = -1e30f;
            for (int j = 0; j < depth; ++j) mx = fmaxf(mx, s_scores[j]);
            float sum = 0.0f;
            for (int j = 0; j < depth; ++j) {
                float e = expf(s_scores[j] - mx);
                s_scores[j] = e;
                sum += e;
            }
            float inv = 1.0f / fmaxf(sum, 1e-12f);
            for (int j = 0; j < depth; ++j) s_scores[j] *= inv;
        }
        __syncthreads();
        float acc = 0.0f;
        for (int j = 0; j < depth; ++j) {
            const size_t v_off = (static_cast<size_t>(j) * 2 + 1) * 8 * D_attn + static_cast<size_t>(t) * D_attn + c;
            acc += s_scores[j] * kv_cache[v_off];
        }
        attn_out[t * D_attn + c] = acc;
        __syncthreads();
    }
}

__global__ void shadow_depth_attn_out_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    const float* __restrict__ s_state,         // [T, D]
    const float* __restrict__ attn_in,         // [T, D_attn]
    const int32_t* __restrict__ num_valid_ptr,
    const __nv_bfloat16* __restrict__ da_ow,   // [D, D_attn]
    float* __restrict__ cur_out,               // [T, D]
    int T_cap, int D, int D_attn
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    const int n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    if (n_tok <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = blockIdx.x * 8 + warp;

    __shared__ float s_a[256];
    for (int t = 0; t < n_tok; ++t) {
        if (tid < D_attn) s_a[tid] = attn_in[t * D_attn + tid];
        __syncthreads();
        if (d < D) {
            float da = warp_sum(dot_f32_bf16_uint4(s_a, da_ow + static_cast<size_t>(d) * D_attn, D_attn, lane, 32));
            if (lane == 0) cur_out[t * D + d] = s_state[t * D + d] + da;
        }
        __syncthreads();
    }
}

__global__ void shadow_film_swiglu_gate_up_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    const float* __restrict__ cur_in,            // [T, D]
    const int32_t* __restrict__ num_valid_ptr,
    const __nv_bfloat16* __restrict__ nw,        // [D]
    const __nv_bfloat16* __restrict__ film_g,    // [D]
    const __nv_bfloat16* __restrict__ film_b,    // [D]
    const __nv_bfloat16* __restrict__ wg,        // [D, D]
    const __nv_bfloat16* __restrict__ bg,        // [D]
    const __nv_bfloat16* __restrict__ wu,        // [D, D]
    const __nv_bfloat16* __restrict__ bu,        // [D]
    float* __restrict__ mid_out,                 // [T, D]
    int T_cap, int E, int D, int tl_nvme_guard   // >= 0 means skip when rcap <= 0 || rcap >= E
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    if (tl_nvme_guard >= 0) {
        const int64_t rcap_nvme = m_ram_cap(const_cast<int64_t*>(dir_meta), tl_nvme_guard);
        if (rcap_nvme <= 0 || rcap_nvme >= E) return;
    }
    const int n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    if (n_tok <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = blockIdx.x * 8 + warp;
    const float inv_D = 1.0f / static_cast<float>(D);

    __shared__ float s_u[4 * 1024];
    __shared__ float s_red[8];

    for (int t0 = 0; t0 < n_tok; t0 += 4) {
        const int tc = min(4, n_tok - t0);
        for (int k = 0; k < tc; ++k) {
            const int t = t0 + k;
            float sq = 0.0f;
            for (int j = tid; j < D; j += 256) {
                float v = cur_in[t * D + j];
                s_u[k * D + j] = v;
                sq += v * v;
            }
            sq = warp_sum(sq);
            if (lane == 0) s_red[warp] = sq;
            __syncthreads();
            if (tid == 0) {
                float tot = 0.0f;
                for (int w = 0; w < 8; ++w) tot += s_red[w];
                s_red[0] = rsqrtf(tot * inv_D + 1e-5f);
            }
            __syncthreads();
            const float r = s_red[0];
            for (int j = tid; j < D; j += 256) {
                float xn = s_u[k * D + j] * r * __bfloat162float(nw[j]);
                s_u[k * D + j] = xn * (1.0f + __bfloat162float(film_g[j])) + __bfloat162float(film_b[j]);
            }
            __syncthreads();
        }

        if (d < D) {
            float dg[4], du[4];
            dot_f32_bf16_uint4_multi<4>(s_u, wg + static_cast<size_t>(d) * D, D, D, tc, lane, dg);
            dot_f32_bf16_uint4_multi<4>(s_u, wu + static_cast<size_t>(d) * D, D, D, tc, lane, du);
            const float bgd = __bfloat162float(bg[d]);
            const float bud = __bfloat162float(bu[d]);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k < tc) {
                    float sg = warp_sum(dg[k]);
                    float su = warp_sum(du[k]);
                    if (lane == 0) {
                        mid_out[(t0 + k) * D + d] = silu_f(sg + bgd) * (su + bud);
                    }
                }
            }
        }
        __syncthreads();
    }
}

__global__ void shadow_swiglu_down_res_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    const float* __restrict__ cur_in,            // [T, D]
    const float* __restrict__ mid_in,            // [T, D]
    const int32_t* __restrict__ num_valid_ptr,
    const __nv_bfloat16* __restrict__ wd,        // [D, D]
    float* __restrict__ out_fp32,                // optional FP32 output (in-place cur_in allowed!)
    __nv_bfloat16* __restrict__ out_bf16,        // optional BF16 output
    int T_cap, int E, int D, int tl_nvme_guard
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    if (tl_nvme_guard >= 0) {
        const int64_t rcap_nvme = m_ram_cap(const_cast<int64_t*>(dir_meta), tl_nvme_guard);
        if (rcap_nvme <= 0 || rcap_nvme >= E) return;
    }
    const int n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    if (n_tok <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = blockIdx.x * 8 + warp;

    __shared__ float s_m[4 * 1024];
    for (int t0 = 0; t0 < n_tok; t0 += 4) {
        const int tc = min(4, n_tok - t0);
        for (int k = 0; k < tc; ++k) {
            for (int j = tid; j < D; j += 256) s_m[k * D + j] = mid_in[(t0 + k) * D + j];
        }
        __syncthreads();
        if (d < D) {
            float dd[4];
            dot_f32_bf16_uint4_multi<4>(s_m, wd + static_cast<size_t>(d) * D, D, D, tc, lane, dd);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k < tc) {
                    float sd = warp_sum(dd[k]);
                    if (lane == 0) {
                        const int t = t0 + k;
                        float val = cur_in[t * D + d] + sd;
                        if (out_fp32 != nullptr) out_fp32[t * D + d] = val;
                        if (out_bf16 != nullptr) out_bf16[t * D + d] = __float2bfloat16(val);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Dual-horizon parallel scorer: blockIdx.y == 0 scores DMA horizon, blockIdx.y == 1 scores NVMe horizon SIMULTANEOUSLY!
// Router scoring activation matching b12x/moe/_shared/routing.py:
//   0 = softmax (raw logit), 1 = sigmoid + bias, 2 = sqrtsoftplus + bias.
__device__ __forceinline__ float router_score_activate(float lg, float rb, int score_mode) {
    if (score_mode == 1) {
        return 1.0f / (1.0f + expf(-lg)) + rb;
    }
    if (score_mode == 2) {
        float sp = fmaxf(lg, 0.0f) + log1pf(expf(-fabsf(lg)));
        return sqrtf(sp) + rb;
    }
    return lg;
}

__global__ void score_horizons_dual_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    const __nv_bfloat16* __restrict__ h_in,          // [T, H]
    const __nv_bfloat16* __restrict__ feat_dma_in,   // [T, D_b] or nullptr
    const __nv_bfloat16* __restrict__ feat_nvme_in,  // [T, D_b] or nullptr
    const int32_t* __restrict__ num_valid_ptr,
    const __nv_bfloat16* __restrict__ w_router_dma,  // [E, H]
    const float* __restrict__ bias_dma,
    const __nv_bfloat16* __restrict__ q_dma_w,       // [E, D_b] or nullptr
    const __nv_bfloat16* __restrict__ q_dma_b,
    const __nv_bfloat16* __restrict__ w_router_nvme, // [E, H] or nullptr
    const float* __restrict__ bias_nvme,
    const __nv_bfloat16* __restrict__ q_nvme_w,      // [E, D_b] or nullptr
    const __nv_bfloat16* __restrict__ q_nvme_b,
    float* __restrict__ logits_dma_out,              // [T, E]
    float* __restrict__ logits_nvme_out,             // [T, E] or nullptr
    int T_cap, int H, int E, int D_b, int is_sigmoid, int tl_nvme,
    float gamma_dma, float gamma_nvme
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;

    const bool is_nvme = (blockIdx.y == 1);
    if (is_nvme) {
        if (w_router_nvme == nullptr || logits_nvme_out == nullptr) return;
        const int64_t rcap_nvme = m_ram_cap(const_cast<int64_t*>(dir_meta), tl_nvme);
        if (rcap_nvme <= 0 || rcap_nvme >= E) return;
    }

    const int n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    if (n_tok <= 0) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int e = blockIdx.x * 8 + warp;
    if (e >= E) return;

    const __nv_bfloat16* w_base = (is_nvme ? w_router_nvme : w_router_dma) + static_cast<size_t>(e) * H;
    const __nv_bfloat16* feat_cur = is_nvme ? feat_nvme_in : feat_dma_in;
    const __nv_bfloat16* q_w_base = is_nvme ? q_nvme_w : q_dma_w;
    const __nv_bfloat16* q_e = (q_w_base != nullptr) ? (q_w_base + static_cast<size_t>(e) * D_b) : nullptr;
    const __nv_bfloat16* q_b_base = is_nvme ? q_nvme_b : q_dma_b;
    const float qb = (q_b_base != nullptr) ? __bfloat162float(q_b_base[e]) : 0.0f;
    const float* rb_base = is_nvme ? bias_nvme : bias_dma;
    const float rb = (rb_base != nullptr) ? rb_base[e] : 0.0f;
    const float gamma = is_nvme ? gamma_nvme : gamma_dma;
    float* out_base = is_nvme ? logits_nvme_out : logits_dma_out;

    for (int t0 = 0; t0 < n_tok; t0 += 4) {
        const int tc = min(4, n_tok - t0);
        float acc_h[4], acc_q[4];
        dot_bf16_uint4_multi<4>(h_in + static_cast<size_t>(t0) * H, w_base, H, tc, lane, acc_h);
        if (q_e != nullptr && feat_cur != nullptr) {
            dot_bf16_uint4_multi<4>(feat_cur + static_cast<size_t>(t0) * D_b, q_e, D_b, tc, lane, acc_q);
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) acc_q[k] = 0.0f;
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k < tc) {
                float sh = warp_sum(acc_h[k]);
                float sq = warp_sum(acc_q[k]);
                if (lane == 0) {
                    float lg = gamma * sh + sq + qb;
                    out_base[(t0 + k) * E + e] = router_score_activate(lg, rb, is_sigmoid);
                }
            }
        }
    }
}

__global__ void issue_prefetch_kernel(
    uint8_t* control_raw,
    uint64_t* dev_comp,
    int64_t* dir_meta,
    int32_t* vram_slot,
    int32_t* ram_slot,
    int32_t* inflight_slot,
    int32_t* inflight_is_bypass,
    int32_t* inflight_comp,
    uint64_t* inflight_cookie,
    int32_t* ram_inflight_slot,
    int32_t* ram_inflight_comp,
    uint64_t* ram_inflight_cookie,
    int32_t* vram_owner,
    uint64_t* vram_last_use,
    uint64_t* vram_pin_step,
    int32_t* vram_slot_comp,
    uint64_t* vram_slot_cookie,
    int32_t* ram_owner,
    uint64_t* ram_last_use,
    int32_t* ram_slot_comp,
    uint64_t* ram_slot_cookie,
    const float* __restrict__ logits_in,   // [T, E]
    const int32_t* __restrict__ num_valid_ptr,
    int target_layer, int E, int T_cap, int spec_width,
    int budget_m, int is_nvme_warm, int is_sigmoid, int max_bg_inflight,
    float cal_alpha, float cal_beta, int use_calibrated,
    int top_k_margin, int pin_horizon
) {
    if (blockIdx.x != 0 || threadIdx.x >= 256) return;

    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;

    const int n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    if (n_tok <= 0 || budget_m <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    auto* hdr = reinterpret_cast<ControlHeader*>(control_raw);

    __shared__ uint64_t s_active_inflight;
    __shared__ int64_t s_vbase, s_vcap, s_rbase, s_rcap;
    __shared__ int32_t s_is_dev;
    __shared__ uint64_t* s_comp;
    __shared__ uint64_t s_ring_cap;
    __shared__ uint64_t s_comp_slots;
    if (tid == 0) {
        s_vbase = m_vram_base(dir_meta, target_layer);
        s_vcap = m_vram_cap(dir_meta, target_layer);
        s_rbase = m_ram_base(dir_meta, target_layer);
        s_rcap = m_ram_cap(dir_meta, target_layer);
        s_active_inflight = ld_acquire_sys_u64(&hdr->active_inflight);
        bool dev_c = is_dev_completions(hdr, dev_comp);
        s_is_dev = dev_c ? 1 : 0;
        s_comp = dev_c ? dev_comp : completions_ptr(hdr, dev_comp);
        s_ring_cap = static_cast<uint64_t>(hdr->ring_capacity);
        s_comp_slots = static_cast<uint64_t>(hdr->completion_slots);
    }
    __syncthreads();

    const bool has_ram_tier = (s_rcap > 0);
    const int nvme_cap = min(max_bg_inflight, 8);
    // Strict background pacing: preserve 24/32 io_uring slots for DEMAND misses.
    // Skip NVMe warm completely when target layer is 100% RAM-resident (rcap >= E).
    if (is_nvme_warm) {
        if (!has_ram_tier || s_rcap >= E) return;
        if (s_active_inflight >= static_cast<uint64_t>(nvme_cap)) return;
    } else {
        if (s_vcap <= 0) return;
        if (!has_ram_tier && s_active_inflight >= static_cast<uint64_t>(nvme_cap)) return;
        if (has_ram_tier && s_active_inflight >= static_cast<uint64_t>(max_bg_inflight)) return;
    }

    __shared__ float s_union[SMEM_CAP];
    __shared__ float s_tmp[SMEM_CAP];
    __shared__ float s_red[8];
    __shared__ int32_t s_red_idx[8];
    __shared__ float s_sk;
    __shared__ float s_skp1;
    __shared__ int32_t s_pick_done;
    __shared__ int32_t s_top_ids[32];
    __shared__ int32_t s_top_cnt;
    __shared__ uint64_t s_slot_scores[SMEM_CAP];
    __shared__ uint64_t s_red_u64[8];
    __shared__ int32_t s_red_u64_i[8];

    const float surv[8] = {1.0f, 0.72f, 0.52f, 0.37f, 0.27f, 0.20f, 0.15f, 0.12f};

    const int tok_lim = min(n_tok, 8);
    const int64_t slab_bytes_gate = dir_meta[2];
    const bool large_slab = (slab_bytes_gate >= (8LL << 20));
    float min_prob = 0.0f;

    if (use_calibrated != 0) {
        // Exact Platt-calibrated marginal union probability:
        //   When top_k_margin > 0: shift row by exact top-k rank boundary 0.5 * (s_(k) + s_(k+1))
        //   before applying sigmoid(cal_alpha * margin + cal_beta).
        //   P_union(e) = 1 - prod_{t=0..tok_lim-1} (1 - surv[t] * p_{t,e})
        for (int e = tid; e < E; e += 256) s_union[e] = 1.0f;
        __syncthreads();
        for (int t = 0; t < tok_lim; ++t) {
            const float* row = logits_in + t * E;
            float thresh = 0.0f;
            if (top_k_margin > 0 && top_k_margin < E) {
                for (int e = tid; e < E; e += 256) s_tmp[e] = row[e];
                __syncthreads();
                for (int r = 0; r <= top_k_margin; ++r) {
                    float bv = -1e30f;
                    int bi = -1;
                    for (int e = tid; e < E; e += 256) {
                        float v = s_tmp[e];
                        if (v > bv) { bv = v; bi = e; }
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        float ov = __shfl_down_sync(0xffffffffu, bv, off);
                        int oi = __shfl_down_sync(0xffffffffu, bi, off);
                        if (ov > bv) { bv = ov; bi = oi; }
                    }
                    if (lane == 0) { s_red[warp] = bv; s_red_idx[warp] = bi; }
                    __syncthreads();
                    if (tid == 0) {
                        float gv = -1e30f;
                        int gi = -1;
                        for (int w = 0; w < 8; ++w) {
                            if (s_red[w] > gv) { gv = s_red[w]; gi = s_red_idx[w]; }
                        }
                        if (gi >= 0) s_tmp[gi] = -1e30f;
                        if (r == top_k_margin - 1) s_sk = gv;
                        if (r == top_k_margin) s_skp1 = gv;
                    }
                    __syncthreads();
                }
                thresh = 0.5f * (s_sk + s_skp1);
            }
            const float sw = surv[(spec_width > 1) ? (t % min(spec_width, 8)) : 0];
            for (int e = tid; e < E; e += 256) {
                float sc_m = row[e] - thresh;
                float p_te = 1.0f / (1.0f + expf(-(cal_alpha * sc_m + cal_beta)));
                s_union[e] *= (1.0f - sw * p_te);
            }
            __syncthreads();
        }
        for (int e = tid; e < E; e += 256) s_union[e] = 1.0f - s_union[e];
        __syncthreads();
        // Hardware-geometry precision gate:
        // - Large slabs (>= 8 MiB): tau_dma=0.52 for RAM->VRAM (~6% FP overhead at 90% PCIe Gen5),
        //   tau_nvme=0.58 when RAM covers >=60% of experts else 0.78 in NVMe-saturated regimes,
        //   tau_2tier=0.78 when no RAM tier is present.
        // - Small slabs (< 8 MiB): aggressive prefetching (0.22 / 0.30 / 0.38).
        min_prob = is_nvme_warm
            ? (large_slab ? ((s_rcap * 5 >= static_cast<int64_t>(E) * 3) ? 0.58f : 0.78f) : 0.30f)
            : (has_ram_tier ? (large_slab ? 0.52f : 0.22f) : (large_slab ? 0.78f : 0.38f));
    } else {
        for (int e = tid; e < E; e += 256) s_union[e] = 0.0f;
        __syncthreads();
        // Scale-invariant ReLU z-margin fallback for uncalibrated / direct routing
        const float inv_E = 1.0f / static_cast<float>(E);
        for (int t = 0; t < tok_lim; ++t) {
            const float* row = logits_in + t * E;
            float sum1 = 0.0f;
            float sum2 = 0.0f;
            for (int e = tid; e < E; e += 256) {
                float v = row[e];
                s_tmp[e] = v;
                sum1 += v;
                sum2 += v * v;
            }
            sum1 = warp_sum(sum1);
            sum2 = warp_sum(sum2);
            if (lane == 0) { s_red[warp] = sum1; s_red_idx[warp] = __float_as_int(sum2); }
            __syncthreads();
            if (tid == 0) {
                float gs1 = 0.0f, gs2 = 0.0f;
                for (int w = 0; w < 8; ++w) {
                    gs1 += s_red[w];
                    gs2 += __int_as_float(s_red_idx[w]);
                }
                float mu = gs1 * inv_E;
                float var = fmaxf(gs2 * inv_E - mu * mu, 1e-4f);
                s_red[0] = mu;
                s_red[1] = rsqrtf(var);
            }
            __syncthreads();
            float mu = s_red[0];
            float inv_sd = s_red[1];
            float sw = surv[(spec_width > 1) ? (t % min(spec_width, 8)) : 0];
            for (int e = tid; e < E; e += 256) {
                float margin = (s_tmp[e] - mu) * inv_sd - 1.5f;
                if (margin > 0.0f) s_union[e] += sw * margin;
            }
            __syncthreads();
        }
        min_prob = is_nvme_warm
            ? (large_slab ? 1.25f : 1.05f)
            : (has_ram_tier ? (large_slab ? 0.95f : 0.65f) : (large_slab ? 1.55f : 1.35f));
    }

    const bool is_dev = (s_is_dev != 0);
    uint64_t* comp = s_comp;
    const int eff_tok = min(n_tok, 8);
    const int dyn_cap = is_nvme_warm
        ? max(4, eff_tok * 2)
        : (has_ram_tier ? (large_slab ? max(6, eff_tok * 2 + 4) : max(6, eff_tok * 3 + 3))
                        : max(3, eff_tok * 2 - 2));
    const int cap_m = min(min(budget_m, dyn_cap), 20);

    // Parallel filter across 256 threads: retire completed inflight transfers & apply confidence gate
    for (int e = tid; e < E; e += 256) {
        int idx = target_layer * E + e;
        int32_t r_inf = ram_inflight_slot[idx];
        if (r_inf >= 0 && ld_comp_u64(comp + ram_inflight_comp[idx], is_dev) >= ram_inflight_cookie[idx]) {
            ram_slot[idx] = r_inf;
            ram_owner[r_inf] = e;
            ram_slot_comp[r_inf] = -1;
            ram_inflight_slot[idx] = -1;
        }
        int32_t v_inf = inflight_slot[idx];
        if (v_inf >= 0 && ld_comp_u64(comp + inflight_comp[idx], is_dev) >= inflight_cookie[idx]) {
            if (inflight_is_bypass[idx] == 0) {
                vram_slot[idx] = v_inf;
                vram_owner[v_inf] = e;
            }
            vram_slot_comp[v_inf] = -1;
            inflight_slot[idx] = -1;
        }
        bool skip = (s_union[e] < min_prob) || (vram_slot[idx] >= 0) || (inflight_slot[idx] >= 0);
        if (!skip) {
            if (!is_nvme_warm) {
                if (ram_slot[idx] < 0 && has_ram_tier) skip = true;
            } else {
                if (ram_slot[idx] >= 0 || ram_inflight_slot[idx] >= 0) skip = true;
            }
        }
        if (skip) s_union[e] = -1.0f;
    }
    if (tid == 0) { s_top_cnt = 0; s_pick_done = 0; }
    __syncthreads();

    // Parallel warp-reduced top-m extraction (~0.1 us/pick)
    for (int pick = 0; pick < cap_m; ++pick) {
        float best_v = -1.0f;
        int best_i = -1;
        for (int e = tid; e < E; e += 256) {
            float v = s_union[e];
            if (v > best_v) { best_v = v; best_i = e; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            int oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if (ov > best_v) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) { s_red[warp] = best_v; s_red_idx[warp] = best_i; }
        __syncthreads();
        if (tid == 0) {
            float gv = -1.0f;
            int gi = -1;
            for (int w = 0; w < 8; ++w) {
                if (s_red[w] > gv) { gv = s_red[w]; gi = s_red_idx[w]; }
            }
            if (gi >= 0) {
                s_top_ids[s_top_cnt++] = gi;
                s_union[gi] = -1.0f;
                s_pick_done = 0;
            } else {
                s_pick_done = 1;
            }
        }
        __syncthreads();
        if (s_pick_done) break;
    }

    const int top_cnt = s_top_cnt;
    if (top_cnt <= 0) return;

    // Parallel 256-thread snapshot of target layer's VRAM or RAM slot eviction scores (~0.5 us!)
    const uint64_t step_clock = static_cast<uint64_t>(dir_meta[7]);
    const int64_t slab_bytes = dir_meta[2];
    const uint64_t epoch = static_cast<uint64_t>(dir_meta[10]);
    const int cap = static_cast<int>(min(is_nvme_warm ? s_rcap : s_vcap, static_cast<int64_t>(SMEM_CAP)));
    const int64_t base = is_nvme_warm ? s_rbase : s_vbase;

    if (!is_nvme_warm) {
        for (int i = tid; i < cap; i += 256) {
            int32_t s = static_cast<int32_t>(base + i);
            uint64_t sc = UINT64_MAX;
            if (vram_pin_step[s] < step_clock) {
                int32_t cs = vram_slot_comp[s];
                bool busy = false;
                if (cs >= 0) {
                    if (ld_comp_u64(comp + cs, is_dev) < vram_slot_cookie[s]) {
                        busy = true;
                    } else {
                        vram_slot_comp[s] = -1;
                    }
                }
                if (!busy) {
                    int32_t own = vram_owner[s];
                    sc = (own < 0) ? uint64_t{0} : (vram_last_use[s] > 1 ? vram_last_use[s] : uint64_t{1});
                }
            }
            s_slot_scores[i] = sc;
        }
    } else {
        for (int i = tid; i < cap; i += 256) {
            int32_t s = static_cast<int32_t>(base + i);
            uint64_t sc = UINT64_MAX;
            int32_t cs = ram_slot_comp[s];
            bool busy = false;
            if (cs >= 0) {
                if (ld_comp_u64(comp + cs, is_dev) < ram_slot_cookie[s]) {
                    busy = true;
                } else {
                    ram_slot_comp[s] = -1;
                }
            }
            if (!busy) {
                int32_t own = ram_owner[s];
                if (own < 0) {
                    sc = 0ULL;
                } else {
                    uint64_t lu = ram_last_use[s] > 1 ? ram_last_use[s] : uint64_t{1};
                    sc = (s_rcap >= s_vcap)
                        ? lu
                        : ((vram_slot[target_layer * E + own] >= 0) ? lu : ((1ULL << 62) | lu));
                }
            }
            s_slot_scores[i] = sc;
        }
    }
    __syncthreads();

    __shared__ uint64_t s_tail;
    __shared__ uint64_t s_cached_head;
    __shared__ uint64_t s_start_tail;
    __shared__ int32_t s_stop;
    if (tid == 0) {
        s_start_tail = hdr->cmd_tail;
        s_tail = s_start_tail;
        s_cached_head = ld_acquire_sys_u64(&hdr->cmd_head);
        s_stop = 0;
    }
    __syncthreads();

    const uint64_t ring_cap = s_ring_cap;
    const uint64_t comp_slots = s_comp_slots;

    // Parallel SMEM argmin + horizon-pinned staging + single batched ring commit (~3 us total!)
    for (int p = 0; p < top_cnt; ++p) {
        if (s_stop) break;
        int32_t chosen_i = -1;
        uint64_t chosen_v = UINT64_MAX;
        smem_pick_min_u64(s_slot_scores, cap, tid, s_red_u64, s_red_u64_i, chosen_i, chosen_v);
        if (chosen_i < 0) break;

        if (tid == 0) {
            s_slot_scores[chosen_i] = UINT64_MAX;
            int best_e = s_top_ids[p];
            int idx = target_layer * E + best_e;
            int32_t dst = static_cast<int32_t>(base + chosen_i);
            uint64_t cookie = static_cast<uint64_t>(++dir_meta[9]);
            uint32_t cslot = static_cast<uint32_t>(dir_meta[11]++ % static_cast<int64_t>(comp_slots));

            TransferCommand cmd{};
            cmd.extent_id = static_cast<uint32_t>(idx);
            cmd.completion_slot = cslot;
            cmd.nbytes = static_cast<uint64_t>(slab_bytes);
            cmd.epoch = epoch;
            cmd.signal_value = cookie;

            if (!is_nvme_warm) {
                cmd.priority = PRIO_PREFETCH;
                cmd.device_offset = static_cast<uint64_t>(dst) * static_cast<uint64_t>(slab_bytes);
                int32_t rslot = ram_slot[idx];
                if (rslot >= 0) {
                    cmd.opcode = OPCODE_HOST_TO_DEV;
                    cmd.host_offset = static_cast<uint64_t>(rslot) * static_cast<uint64_t>(slab_bytes);
                } else {
                    cmd.opcode = OPCODE_DISK_TO_DEV;
                    cmd.host_offset = BOUNCE_HOST_OFFSET;
                }
                if (!stage_cmd(hdr, ring_cap, s_tail, s_cached_head, cmd, false)) {
                    s_stop = 1;
                } else {
                    int32_t old_e = vram_owner[dst];
                    if (old_e >= 0) {
                        int old_idx = target_layer * E + old_e;
                        if (vram_slot[old_idx] == dst) vram_slot[old_idx] = -1;
                        if (inflight_slot[old_idx] == dst) inflight_slot[old_idx] = -1;
                    }
                    if (rslot >= 0) {
                        ram_last_use[rslot] = step_clock + 3;
                        ram_slot_comp[rslot] = static_cast<int32_t>(cslot);
                        ram_slot_cookie[rslot] = cookie;
                    }
                    // Horizon-pinned cold-LRU: protected across the prefetch horizon (step_clock + 5)
                    // so later picks/layers NEVER cannibalize this prefetch before target_layer runs
                    // (supporting k_dma up to 3), while false positives expire immediately after (last_use = 1).
                    vram_owner[dst] = best_e;
                    vram_pin_step[dst] = step_clock + static_cast<uint64_t>(pin_horizon > 0 ? pin_horizon : 5);
                    vram_last_use[dst] = 1;
                    vram_slot_comp[dst] = static_cast<int32_t>(cslot);
                    vram_slot_cookie[dst] = cookie;
                    inflight_slot[idx] = dst;
                    inflight_is_bypass[idx] = 0;
                    inflight_comp[idx] = static_cast<int32_t>(cslot);
                    inflight_cookie[idx] = cookie;
                }
            } else {
                cmd.opcode = OPCODE_DISK_TO_HOST;
                cmd.priority = PRIO_WARM;
                cmd.host_offset = static_cast<uint64_t>(dst) * static_cast<uint64_t>(slab_bytes);
                cmd.device_offset = 0;
                if (!stage_cmd(hdr, ring_cap, s_tail, s_cached_head, cmd, false)) {
                    s_stop = 1;
                } else {
                    int32_t old_e = ram_owner[dst];
                    if (old_e >= 0) {
                        int old_idx = target_layer * E + old_e;
                        if (ram_slot[old_idx] == dst) ram_slot[old_idx] = -1;
                        if (ram_inflight_slot[old_idx] == dst) ram_inflight_slot[old_idx] = -1;
                    }
                    ram_owner[dst] = best_e;
                    ram_last_use[dst] = step_clock + 7;
                    ram_slot_comp[dst] = static_cast<int32_t>(cslot);
                    ram_slot_cookie[dst] = cookie;
                    ram_inflight_slot[idx] = dst;
                    ram_inflight_comp[idx] = static_cast<int32_t>(cslot);
                    ram_inflight_cookie[idx] = cookie;
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0 && s_tail > s_start_tail) {
        commit_ring_tail(hdr, s_tail);
    }
}

// ==================== Kernel 4: Wait on Pending Demand Cookies & Coalesced 188-SM uint4 Gather ====================

__global__ void tiered_moe_wait_kernel(
    uint8_t* control_raw,
    uint64_t* dev_comp,
    const int64_t* dir_meta,
    int32_t* vram_slot,
    int32_t* ram_slot,
    int32_t* inflight_slot,
    int32_t* inflight_is_bypass,
    int32_t* ram_inflight_slot,
    int32_t* ram_inflight_comp,
    int32_t* vram_owner,
    int32_t* vram_slot_comp,
    int32_t* ram_owner,
    int32_t* ram_slot_comp,
    const int32_t* active_count_ptr,
    const int32_t* active_expert_ids,
    const int32_t* wait_comp_slots,
    const uint64_t* wait_cookies,
    int layer, int E
) {
    if (blockIdx.x != 0) return;
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;

    const int U = *active_count_ptr;
    const int tid = threadIdx.x;
    if (tid >= U) return;

    auto* hdr = reinterpret_cast<ControlHeader*>(control_raw);
    const bool is_dev = is_dev_completions(hdr, dev_comp);
    uint64_t* comp = completions_ptr(hdr, dev_comp);
    for (int u = tid; u < U; u += blockDim.x) {
        int32_t cs = wait_comp_slots[u];
        if (cs < 0) continue;
        if (!wait_cookie(hdr, comp, static_cast<uint32_t>(cs), wait_cookies[u], is_dev)) {
            continue;
        }
        int e = active_expert_ids[u];
        int idx = layer * E + e;
        int32_t s = inflight_slot[idx];
        if (s >= 0) {
            if (inflight_is_bypass[idx] == 0) {
                vram_slot[idx] = s;
                vram_owner[s] = e;
            }
            vram_slot_comp[s] = -1;
            inflight_slot[idx] = -1;
        }
        int32_t rs = ram_inflight_slot[idx];
        if (rs >= 0 && ram_inflight_comp[idx] == cs) {
            ram_slot[idx] = rs;
            ram_owner[rs] = e;
            ram_slot_comp[rs] = -1;
            ram_inflight_slot[idx] = -1;
        } else {
            int32_t rhit = ram_slot[idx];
            if (rhit >= 0 && ram_slot_comp[rhit] == cs) {
                ram_slot_comp[rhit] = -1;
            }
        }
    }
}

// 188-SM coalesced 16-byte (uint4) copy from DEVICE_POOL slots into shared contiguous b12x staging buffers.
// Zero int64 divisions and zero inner-loop branches for full GDDR7 saturation (~1.6 TB/s).
__global__ void tiered_moe_gather_kernel(
    const uint8_t* __restrict__ device_pool,
    const int32_t* __restrict__ active_count_ptr,
    const int32_t* __restrict__ active_expert_ids,
    const int32_t* __restrict__ gather_src_slots,
    uint8_t* __restrict__ stg_w1,
    uint8_t* __restrict__ stg_w2,
    uint8_t* __restrict__ stg_w1s,
    uint8_t* __restrict__ stg_w2s,
    float* __restrict__ stg_a1g,
    float* __restrict__ stg_w1a,
    float* __restrict__ stg_a2g,
    float* __restrict__ stg_w2a,
    const float* __restrict__ layer_a1g,
    const float* __restrict__ layer_w1a,
    const float* __restrict__ layer_a2g,
    const float* __restrict__ layer_w2a,
    int64_t slab_bytes,
    int64_t b_w1, int64_t b_w2, int64_t b_w1s, int64_t b_w2s
) {
    const int U = *active_count_ptr;
    if (U <= 0) return;

    // Copy per-expert FP32 scales on block 0
    if (blockIdx.x == 0 && threadIdx.x < U) {
        int u = threadIdx.x;
        int e = active_expert_ids[u];
        stg_a1g[u] = layer_a1g[e];
        stg_w1a[u] = layer_w1a[e];
        stg_a2g[u] = layer_a2g[e];
        stg_w2a[u] = layer_w2a[e];
    }

    const int64_t v_w1 = b_w1 >> 4;
    const int64_t v_w2 = b_w2 >> 4;
    const int64_t v_w1s = b_w1s >> 4;
    const int64_t v_w2s = b_w2s >> 4;
    const int64_t off_w2 = v_w1;
    const int64_t off_w1s = v_w1 + v_w2;
    const int64_t off_w2s = off_w1s + v_w1s;

    uint4* dst_w1 = reinterpret_cast<uint4*>(stg_w1);
    uint4* dst_w2 = reinterpret_cast<uint4*>(stg_w2);
    uint4* dst_w1s = reinterpret_cast<uint4*>(stg_w1s);
    uint4* dst_w2s = reinterpret_cast<uint4*>(stg_w2s);

    const int tiles_per_exp = max(1, (static_cast<int>(gridDim.x) + U - 1) / U);
    const int total_tiles = U * tiles_per_exp;
    const int64_t stride = static_cast<int64_t>(tiles_per_exp) * blockDim.x;

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        const int u = tile_id / tiles_per_exp;
        const int sub = tile_id - u * tiles_per_exp;
        const int64_t start = static_cast<int64_t>(sub) * blockDim.x + threadIdx.x;
        const int32_t src_slot = gather_src_slots[u];
        const uint4* src = reinterpret_cast<const uint4*>(
            device_pool + static_cast<int64_t>(src_slot) * slab_bytes);

        uint4* d1 = dst_w1 + static_cast<int64_t>(u) * v_w1;
        for (int64_t i = start; i < v_w1; i += stride) d1[i] = __ldg(src + i);

        const uint4* s2 = src + off_w2;
        uint4* d2 = dst_w2 + static_cast<int64_t>(u) * v_w2;
        for (int64_t i = start; i < v_w2; i += stride) d2[i] = __ldg(s2 + i);

        const uint4* s1s = src + off_w1s;
        uint4* d1s = dst_w1s + static_cast<int64_t>(u) * v_w1s;
        for (int64_t i = start; i < v_w1s; i += stride) d1s[i] = __ldg(s1s + i);

        const uint4* s2s = src + off_w2s;
        uint4* d2s = dst_w2s + static_cast<int64_t>(u) * v_w2s;
        for (int64_t i = start; i < v_w2s; i += stride) d2s[i] = __ldg(s2s + i);
    }
}

// ==================== Kernel 5: Early-Layer Embed-Reshaper (Layers 0..3 Draft-Window Warmup) ====================

__global__ void embed_reshaper_feat_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    const __nv_bfloat16* __restrict__ emb_in,   // [T, H]
    const int32_t* __restrict__ num_valid_ptr,
    const __nv_bfloat16* __restrict__ fc1_w,    // [R, H]
    const __nv_bfloat16* __restrict__ fc1_b,    // [R]
    __nv_bfloat16* __restrict__ feat_out,       // [T, R]
    int T_cap, int H, int R
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;

    const int n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= R) return;

    const __nv_bfloat16* wr = fc1_w + static_cast<size_t>(r) * H;
    const float br = __bfloat162float(fc1_b[r]);
    for (int t = 0; t < n_tok; ++t) {
        float acc = warp_sum(dot_bf16_uint4(emb_in + static_cast<size_t>(t) * H, wr, H, lane, 32));
        if (lane == 0) {
            feat_out[t * R + r] = __float2bfloat16(silu_f(acc + br));
        }
    }
}

// ==================== PyTorch C++ Entry Points ====================

void tiered_moe_init(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta,
    torch::Tensor layer_weights, torch::Tensor priority_order,
    torch::Tensor vram_slot, torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor inflight_comp, torch::Tensor inflight_cookie,
    torch::Tensor ram_inflight_slot, torch::Tensor ram_inflight_comp, torch::Tensor ram_inflight_cookie,
    torch::Tensor admit_score,
    torch::Tensor vram_owner, torch::Tensor vram_last_use, torch::Tensor vram_pin_step,
    torch::Tensor vram_slot_comp, torch::Tensor vram_slot_cookie,
    torch::Tensor ram_owner, torch::Tensor ram_last_use,
    torch::Tensor ram_slot_comp, torch::Tensor ram_slot_cookie,
    torch::Tensor status_out,
    int L, int E, int64_t slab_bytes, int max_vram_slots, int max_ram_slots, int min_bypass, int s_active_max
) {
    auto stream = c10::cuda::getCurrentCUDAStream();
    tiered_moe_init_kernel<<<1, 1, 0, stream>>>(
        control.data_ptr<uint8_t>(),
        reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
        dir_meta.data_ptr<int64_t>(),
        layer_weights.data_ptr<float>(),
        priority_order.data_ptr<int32_t>(),
        vram_slot.data_ptr<int32_t>(), ram_slot.data_ptr<int32_t>(),
        inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
        inflight_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(inflight_cookie.data_ptr<int64_t>()),
        ram_inflight_slot.data_ptr<int32_t>(), ram_inflight_comp.data_ptr<int32_t>(),
        reinterpret_cast<uint64_t*>(ram_inflight_cookie.data_ptr<int64_t>()),
        admit_score.data_ptr<int32_t>(),
        vram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_last_use.data_ptr<int64_t>()),
        reinterpret_cast<uint64_t*>(vram_pin_step.data_ptr<int64_t>()),
        vram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_slot_cookie.data_ptr<int64_t>()),
        ram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_last_use.data_ptr<int64_t>()),
        ram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_slot_cookie.data_ptr<int64_t>()),
        status_out.data_ptr<int32_t>(),
        L, E, slab_bytes, max_vram_slots, max_ram_slots, min_bypass, s_active_max);
}

void tiered_moe_demand_and_remap(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta,
    torch::Tensor vram_slot, torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor inflight_comp, torch::Tensor inflight_cookie,
    torch::Tensor ram_inflight_slot, torch::Tensor ram_inflight_comp, torch::Tensor ram_inflight_cookie,
    torch::Tensor admit_score,
    torch::Tensor vram_owner, torch::Tensor vram_last_use, torch::Tensor vram_pin_step,
    torch::Tensor vram_slot_comp, torch::Tensor vram_slot_cookie,
    torch::Tensor ram_owner, torch::Tensor ram_last_use,
    torch::Tensor ram_slot_comp, torch::Tensor ram_slot_cookie,
    torch::Tensor route_ids, torch::Tensor route_weights,
    c10::optional<torch::Tensor> num_valid_tokens,
    torch::Tensor out_local_ids, torch::Tensor out_weights,
    torch::Tensor active_count, torch::Tensor active_expert_ids,
    torch::Tensor gather_src_slots, torch::Tensor wait_comp_slots, torch::Tensor wait_cookies,
    int layer, int E, int S_active, int tile_start, int tile_end
) {
    auto stream = c10::cuda::getCurrentCUDAStream();
    int T_cap = static_cast<int>(route_ids.size(0));
    int top_k = static_cast<int>(route_ids.size(1));
    const int32_t* nv_ptr = num_valid_tokens.has_value() ? num_valid_tokens->data_ptr<int32_t>() : nullptr;
    tiered_moe_demand_and_remap_kernel<<<1, 256, 0, stream>>>(
        control.data_ptr<uint8_t>(),
        reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
        dir_meta.data_ptr<int64_t>(),
        vram_slot.data_ptr<int32_t>(), ram_slot.data_ptr<int32_t>(),
        inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
        inflight_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(inflight_cookie.data_ptr<int64_t>()),
        ram_inflight_slot.data_ptr<int32_t>(), ram_inflight_comp.data_ptr<int32_t>(),
        reinterpret_cast<uint64_t*>(ram_inflight_cookie.data_ptr<int64_t>()),
        admit_score.data_ptr<int32_t>(),
        vram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_last_use.data_ptr<int64_t>()),
        reinterpret_cast<uint64_t*>(vram_pin_step.data_ptr<int64_t>()),
        vram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_slot_cookie.data_ptr<int64_t>()),
        ram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_last_use.data_ptr<int64_t>()),
        ram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_slot_cookie.data_ptr<int64_t>()),
        route_ids.data_ptr<int32_t>(), route_weights.data_ptr<float>(), nv_ptr,
        out_local_ids.data_ptr<int32_t>(), out_weights.data_ptr<float>(),
        active_count.data_ptr<int32_t>(), active_expert_ids.data_ptr<int32_t>(),
        gather_src_slots.data_ptr<int32_t>(), wait_comp_slots.data_ptr<int32_t>(),
        reinterpret_cast<uint64_t*>(wait_cookies.data_ptr<int64_t>()),
        layer, E, T_cap, top_k, S_active, tile_start, tile_end);
}

void tiered_moe_direct_prefetch(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta,
    torch::Tensor vram_slot, torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor inflight_comp, torch::Tensor inflight_cookie,
    torch::Tensor ram_inflight_slot, torch::Tensor ram_inflight_comp, torch::Tensor ram_inflight_cookie,
    torch::Tensor vram_owner, torch::Tensor vram_last_use, torch::Tensor vram_pin_step,
    torch::Tensor vram_slot_comp, torch::Tensor vram_slot_cookie,
    torch::Tensor ram_owner, torch::Tensor ram_last_use,
    torch::Tensor ram_slot_comp, torch::Tensor ram_slot_cookie,
    torch::Tensor h_in,
    c10::optional<torch::Tensor> num_valid_tokens,
    torch::Tensor logits_scratch,
    torch::Tensor w_router_dma, c10::optional<torch::Tensor> bias_dma,
    int tl_dma, int m_dma,
    c10::optional<torch::Tensor> w_router_nvme, c10::optional<torch::Tensor> bias_nvme,
    int tl_nvme, int m_nvme,
    int spec_width, int is_sigmoid, int max_bg_inflight
) {
    auto stream = c10::cuda::getCurrentCUDAStream();
    int T_cap = static_cast<int>(h_in.size(0));
    int H = static_cast<int>(h_in.size(1));
    int E = static_cast<int>(w_router_dma.size(0));
    TORCH_CHECK(H > 0 && (H % 8) == 0, "direct_prefetch H must be a positive multiple of 8, got ", H);
    TORCH_CHECK(E > 0 && E <= SMEM_CAP, "direct_prefetch E must be in [1, ", SMEM_CAP, "], got ", E);
    TORCH_CHECK(logits_scratch.numel() >= static_cast<int64_t>(2 * 8 * E), "logits_scratch too small");

    const int32_t* nv_ptr = num_valid_tokens.has_value() ? num_valid_tokens->data_ptr<int32_t>() : nullptr;
    int tok_grid = std::min(T_cap, 8);
    int score_blocks = (E + 7) / 8;
    const bool do_dma = (tl_dma >= 0 && m_dma > 0);
    const bool do_nvme = (tl_nvme >= 0 && m_nvme > 0 && w_router_nvme.has_value());
    float* lg_dma_ptr = logits_scratch.data_ptr<float>();
    float* lg_nvme_ptr = lg_dma_ptr + static_cast<size_t>(8) * E;

    if (do_dma || do_nvme) {
        dim3 grid_s(score_blocks, do_nvme ? 2 : 1, 1);
        score_horizons_dual_kernel<<<grid_s, 256, 0, stream>>>(
            control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
            reinterpret_cast<const __nv_bfloat16*>(h_in.data_ptr<at::BFloat16>()),
            nullptr, nullptr, nv_ptr,
            reinterpret_cast<const __nv_bfloat16*>(w_router_dma.data_ptr<at::BFloat16>()),
            bias_dma.has_value() ? bias_dma->data_ptr<float>() : nullptr,
            nullptr, nullptr,
            do_nvme ? reinterpret_cast<const __nv_bfloat16*>(w_router_nvme->data_ptr<at::BFloat16>()) : nullptr,
            bias_nvme.has_value() ? bias_nvme->data_ptr<float>() : nullptr,
            nullptr, nullptr,
            lg_dma_ptr, do_nvme ? lg_nvme_ptr : nullptr,
            tok_grid, H, E, 0, is_sigmoid, do_nvme ? tl_nvme : 0,
            1.0f, 1.0f);
    }
    if (do_dma) {
        issue_prefetch_kernel<<<1, 256, 0, stream>>>(
            control.data_ptr<uint8_t>(), reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
            dir_meta.data_ptr<int64_t>(), vram_slot.data_ptr<int32_t>(), ram_slot.data_ptr<int32_t>(),
            inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
            inflight_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(inflight_cookie.data_ptr<int64_t>()),
            ram_inflight_slot.data_ptr<int32_t>(), ram_inflight_comp.data_ptr<int32_t>(),
            reinterpret_cast<uint64_t*>(ram_inflight_cookie.data_ptr<int64_t>()),
            vram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_last_use.data_ptr<int64_t>()),
            reinterpret_cast<uint64_t*>(vram_pin_step.data_ptr<int64_t>()),
            vram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_slot_cookie.data_ptr<int64_t>()),
            ram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_last_use.data_ptr<int64_t>()),
            ram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_slot_cookie.data_ptr<int64_t>()),
            lg_dma_ptr, nv_ptr,
            tl_dma, E, tok_grid, spec_width, m_dma, 0, is_sigmoid, max_bg_inflight,
            0.0f, 0.0f, 0, 0, 5);
    }
    if (do_nvme) {
        issue_prefetch_kernel<<<1, 256, 0, stream>>>(
            control.data_ptr<uint8_t>(), reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
            dir_meta.data_ptr<int64_t>(), vram_slot.data_ptr<int32_t>(), ram_slot.data_ptr<int32_t>(),
            inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
            inflight_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(inflight_cookie.data_ptr<int64_t>()),
            ram_inflight_slot.data_ptr<int32_t>(), ram_inflight_comp.data_ptr<int32_t>(),
            reinterpret_cast<uint64_t*>(ram_inflight_cookie.data_ptr<int64_t>()),
            vram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_last_use.data_ptr<int64_t>()),
            reinterpret_cast<uint64_t*>(vram_pin_step.data_ptr<int64_t>()),
            vram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_slot_cookie.data_ptr<int64_t>()),
            ram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_last_use.data_ptr<int64_t>()),
            ram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_slot_cookie.data_ptr<int64_t>()),
            lg_nvme_ptr, nv_ptr,
            tl_nvme, E, tok_grid, spec_width, m_nvme, 1, is_sigmoid, max_bg_inflight,
            0.0f, 0.0f, 0, 0, 7);
    }
}

void tiered_moe_predict_shadow_recur_and_issue(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta,
    torch::Tensor vram_slot, torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor inflight_comp, torch::Tensor inflight_cookie,
    torch::Tensor ram_inflight_slot, torch::Tensor ram_inflight_comp, torch::Tensor ram_inflight_cookie,
    torch::Tensor vram_owner, torch::Tensor vram_last_use, torch::Tensor vram_pin_step,
    torch::Tensor vram_slot_comp, torch::Tensor vram_slot_cookie,
    torch::Tensor ram_owner, torch::Tensor ram_last_use,
    torch::Tensor ram_slot_comp, torch::Tensor ram_slot_cookie,
    torch::Tensor h_in, torch::Tensor route_ids, torch::Tensor route_weights,
    c10::optional<torch::Tensor> num_valid_tokens,
    torch::Tensor feat_scratch, torch::Tensor logits_scratch,
    torch::Tensor shadow_state, torch::Tensor shadow_kv_cache,
    std::vector<torch::Tensor> shared_w,  // 44 shared BF16 tensors (L2-resident!)
    torch::Tensor lora_a, torch::Tensor lora_b, torch::Tensor p_in_b, torch::Tensor e_emb,
    torch::Tensor film_g, torch::Tensor film_b,
    torch::Tensor w_router_dma, c10::optional<torch::Tensor> bias_dma,
    torch::Tensor q_dma_w, torch::Tensor q_dma_b,
    int layer, int tl_dma, int m_dma,
    c10::optional<torch::Tensor> nv_film_g, c10::optional<torch::Tensor> nv_film_b,
    c10::optional<torch::Tensor> w_router_nvme, c10::optional<torch::Tensor> bias_nvme,
    c10::optional<torch::Tensor> q_nvme_w, c10::optional<torch::Tensor> q_nvme_b,
    int tl_nvme, int m_nvme,
    int spec_width, int is_sigmoid, int max_bg_inflight,
    double inv_h_scale, double gamma_dma, double gamma_nvme,
    double cal_alpha_dma, double cal_beta_dma,
    double cal_alpha_nvme, double cal_beta_nvme,
    int use_calibrated, int top_k_margin
) {
    auto stream = c10::cuda::getCurrentCUDAStream();
    TORCH_CHECK(shared_w.size() == 44, "shadow_recur expects 44 shared tensors, got ", shared_w.size());
    int T_cap = static_cast<int>(h_in.size(0));
    int H = static_cast<int>(h_in.size(1));
    int E = static_cast<int>(w_router_dma.size(0));
    int top_k = static_cast<int>(route_ids.size(1));
    int D = static_cast<int>(shared_w[0].size(0));
    int R_in = static_cast<int>(lora_a.size(0));
    int E_dim = static_cast<int>(e_emb.size(1));
    int D_attn = static_cast<int>(shared_w[11].size(0));
    TORCH_CHECK(H > 0 && (H % 8) == 0, "shadow_recur H must be a positive multiple of 8, got ", H);
    TORCH_CHECK(E > 0 && E <= SMEM_CAP, "shadow_recur E must be in [1, ", SMEM_CAP, "], got ", E);
    TORCH_CHECK(D > 0 && D <= 1024 && (D % 8) == 0, "shadow_recur D must be a multiple of 8 in (0, 1024], got ", D);
    TORCH_CHECK(R_in > 0 && R_in <= 512 && (R_in % 8) == 0 && E_dim > 0 && E_dim <= 512 && (E_dim % 8) == 0, "R_in/E_dim must be multiples of 8 in (0, 512]");
    TORCH_CHECK(D_attn == 256, "shadow_recur expects D_attn == 256 (4 heads x 64)");
    TORCH_CHECK(layer >= 0 && layer < 128, "shadow_recur layer must be in [0, 128), got ", layer);
    TORCH_CHECK(logits_scratch.numel() >= static_cast<int64_t>(2 * 8 * E + 4 * 8 * D + 2 * 8 * 512), "logits_scratch too small");
    TORCH_CHECK(feat_scratch.numel() >= static_cast<int64_t>(2 * 8 * D), "feat_scratch too small");
    TORCH_CHECK(shadow_state.numel() >= static_cast<int64_t>(8 * D), "shadow_state too small");
    TORCH_CHECK(shadow_kv_cache.numel() >= static_cast<int64_t>((layer + 1) * 2 * 8 * D_attn), "shadow_kv_cache too small");

    const int32_t* nv_ptr = num_valid_tokens.has_value() ? num_valid_tokens->data_ptr<int32_t>() : nullptr;
    int tok_grid = std::min(T_cap, 8);
    int d_blocks = (D + 7) / 8;
    int lo_blocks = (std::max(R_in, E_dim) + 7) / 8;

    const bool do_dma = (tl_dma >= 0 && m_dma > 0);
    const bool do_nvme = (
        tl_nvme >= 0 && m_nvme > 0
        && w_router_nvme.has_value() && q_nvme_w.has_value()
        && nv_film_g.has_value() && nv_film_b.has_value()
    );

    float* lg_dma_ptr = logits_scratch.data_ptr<float>();
    float* lg_nvme_ptr = lg_dma_ptr + static_cast<size_t>(8) * E;
    float* u_buf = lg_dma_ptr + static_cast<size_t>(2 * 8) * E;
    float* z_buf = u_buf + static_cast<size_t>(8) * D;
    float* rsn_buf = z_buf + static_cast<size_t>(8) * D;
    float* un_buf = rsn_buf + static_cast<size_t>(8) * D;
    float* aux_lo = un_buf + static_cast<size_t>(8) * D;
    float* a_buf = aux_lo;
    float* e_buf = aux_lo + static_cast<size_t>(8) * 512;
    float* q_buf = aux_lo;
    float* attn_out = aux_lo + static_cast<size_t>(8) * 512;

    float* s_ptr = shadow_state.data_ptr<float>();
    float* kv_ptr = shadow_kv_cache.data_ptr<float>();
    __nv_bfloat16* feat_dma = reinterpret_cast<__nv_bfloat16*>(feat_scratch.data_ptr<at::BFloat16>());
    __nv_bfloat16* feat_nvme = feat_dma + static_cast<size_t>(8) * D;

    auto bf16 = [](const torch::Tensor& t) -> const __nv_bfloat16* {
        return reinterpret_cast<const __nv_bfloat16*>(t.data_ptr<at::BFloat16>());
    };

    // 1. Input encoding: a = lora_A(h), e = sum_k w_k e_emb[ids_k], u = inv_s*shared_pin(h) + lora_B(a) + e_up(e) + b
    shadow_encode_lo_kernel<<<lo_blocks, 256, 0, stream>>>(
        control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
        bf16(h_in), route_ids.data_ptr<int32_t>(), route_weights.data_ptr<float>(), nv_ptr,
        bf16(lora_a), bf16(e_emb), a_buf, e_buf,
        tok_grid, H, E, top_k, R_in, E_dim);

    shadow_encode_hi_kernel<<<d_blocks, 256, 0, stream>>>(
        control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
        bf16(h_in), a_buf, e_buf, nv_ptr,
        bf16(shared_w[0]), bf16(lora_b), bf16(shared_w[1]), bf16(p_in_b),
        (layer == 0) ? s_ptr : u_buf,
        tok_grid, H, D, R_in, E_dim, static_cast<float>(inv_h_scale));

    // 2. Continuous cross-layer GRU update (layer 0 already initialized shadow_state = u)
    if (layer > 0) {
        shadow_gru_norm_gate_kernel<<<d_blocks, 256, 0, stream>>>(
            control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
            s_ptr, u_buf, nv_ptr,
            bf16(shared_w[2]), bf16(shared_w[3]),
            bf16(shared_w[4]), bf16(shared_w[5]),
            bf16(shared_w[6]), bf16(shared_w[7]),
            z_buf, rsn_buf, un_buf, tok_grid, D);

        shadow_gru_cand_kernel<<<d_blocks, 256, 0, stream>>>(
            control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
            s_ptr, z_buf, rsn_buf, un_buf, nv_ptr,
            bf16(shared_w[8]), bf16(shared_w[9]), tok_grid, D);
    }

    // 3. Depth-axis 4-head causal self-attention over [s_0 .. s_layer]
    shadow_depth_attn_qkv_kernel<<<(D_attn + 7) / 8, 256, 0, stream>>>(
        control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
        s_ptr, nv_ptr, bf16(shared_w[10]), bf16(shared_w[11]), bf16(shared_w[12]),
        q_buf, kv_ptr, layer, tok_grid, D, D_attn);

    shadow_depth_attn_sdpa_kernel<<<4, 64, 0, stream>>>(
        control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
        q_buf, kv_ptr, nv_ptr, attn_out, layer, tok_grid, D_attn);

    shadow_depth_attn_out_kernel<<<d_blocks, 256, 0, stream>>>(
        control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
        s_ptr, attn_out, nv_ptr, bf16(shared_w[13]), u_buf, tok_grid, D, D_attn);

    // 4. Shared 4-block FiLM-modulated SwiGLU trunk (u_buf updated in-place; block 3 also writes feat_dma BF16)
    const __nv_bfloat16* fg_base = bf16(film_g);
    const __nv_bfloat16* fb_base = bf16(film_b);
    for (int bi = 0; bi < 4; ++bi) {
        const int wi = 14 + bi * 6;
        shadow_film_swiglu_gate_up_kernel<<<d_blocks, 256, 0, stream>>>(
            control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
            u_buf, nv_ptr,
            bf16(shared_w[wi + 0]),
            fg_base + static_cast<size_t>(bi) * D,
            fb_base + static_cast<size_t>(bi) * D,
            bf16(shared_w[wi + 1]), bf16(shared_w[wi + 2]),
            bf16(shared_w[wi + 3]), bf16(shared_w[wi + 4]),
            z_buf, tok_grid, E, D, -1);

        shadow_swiglu_down_res_kernel<<<d_blocks, 256, 0, stream>>>(
            control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
            u_buf, z_buf, nv_ptr, bf16(shared_w[wi + 5]),
            u_buf, (bi == 3) ? feat_dma : nullptr,
            tok_grid, E, D, -1);
    }

    // 5. Optional NVMe k=4 FiLM-SwiGLU block (early-exits in 10 ns whenever rcap <= 0 || rcap >= E!)
    if (do_nvme) {
        shadow_film_swiglu_gate_up_kernel<<<d_blocks, 256, 0, stream>>>(
            control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
            u_buf, nv_ptr,
            bf16(shared_w[38]), bf16(*nv_film_g), bf16(*nv_film_b),
            bf16(shared_w[39]), bf16(shared_w[40]),
            bf16(shared_w[41]), bf16(shared_w[42]),
            z_buf, tok_grid, E, D, tl_nvme);

        shadow_swiglu_down_res_kernel<<<d_blocks, 256, 0, stream>>>(
            control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
            u_buf, z_buf, nv_ptr, bf16(shared_w[43]),
            nullptr, feat_nvme, tok_grid, E, D, tl_nvme);
    }

    // 6. Dual-horizon folded Q_eff scoring + row-relative top-k margin calibrated prefetch issue
    int score_blocks = (E + 7) / 8;
    if (do_dma || do_nvme) {
        dim3 grid_s(score_blocks, do_nvme ? 2 : 1, 1);
        score_horizons_dual_kernel<<<grid_s, 256, 0, stream>>>(
            control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
            bf16(h_in), feat_dma, do_nvme ? feat_nvme : nullptr, nv_ptr,
            bf16(w_router_dma),
            bias_dma.has_value() ? bias_dma->data_ptr<float>() : nullptr,
            bf16(q_dma_w), bf16(q_dma_b),
            do_nvme ? bf16(*w_router_nvme) : nullptr,
            bias_nvme.has_value() ? bias_nvme->data_ptr<float>() : nullptr,
            do_nvme ? bf16(*q_nvme_w) : nullptr,
            (do_nvme && q_nvme_b.has_value()) ? bf16(*q_nvme_b) : nullptr,
            lg_dma_ptr, do_nvme ? lg_nvme_ptr : nullptr,
            tok_grid, H, E, D, is_sigmoid, do_nvme ? tl_nvme : 0,
            static_cast<float>(gamma_dma), static_cast<float>(gamma_nvme));
    }
    const int dma_pin = std::max(3, (tl_dma - layer) + 2);
    if (do_dma) {
        issue_prefetch_kernel<<<1, 256, 0, stream>>>(
            control.data_ptr<uint8_t>(), reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
            dir_meta.data_ptr<int64_t>(), vram_slot.data_ptr<int32_t>(), ram_slot.data_ptr<int32_t>(),
            inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
            inflight_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(inflight_cookie.data_ptr<int64_t>()),
            ram_inflight_slot.data_ptr<int32_t>(), ram_inflight_comp.data_ptr<int32_t>(),
            reinterpret_cast<uint64_t*>(ram_inflight_cookie.data_ptr<int64_t>()),
            vram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_last_use.data_ptr<int64_t>()),
            reinterpret_cast<uint64_t*>(vram_pin_step.data_ptr<int64_t>()),
            vram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_slot_cookie.data_ptr<int64_t>()),
            ram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_last_use.data_ptr<int64_t>()),
            ram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_slot_cookie.data_ptr<int64_t>()),
            lg_dma_ptr, nv_ptr,
            tl_dma, E, tok_grid, spec_width, m_dma, 0, is_sigmoid, max_bg_inflight,
            static_cast<float>(cal_alpha_dma), static_cast<float>(cal_beta_dma), use_calibrated,
            top_k_margin, dma_pin);
    }
    if (do_nvme) {
        issue_prefetch_kernel<<<1, 256, 0, stream>>>(
            control.data_ptr<uint8_t>(), reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
            dir_meta.data_ptr<int64_t>(), vram_slot.data_ptr<int32_t>(), ram_slot.data_ptr<int32_t>(),
            inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
            inflight_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(inflight_cookie.data_ptr<int64_t>()),
            ram_inflight_slot.data_ptr<int32_t>(), ram_inflight_comp.data_ptr<int32_t>(),
            reinterpret_cast<uint64_t*>(ram_inflight_cookie.data_ptr<int64_t>()),
            vram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_last_use.data_ptr<int64_t>()),
            reinterpret_cast<uint64_t*>(vram_pin_step.data_ptr<int64_t>()),
            vram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_slot_cookie.data_ptr<int64_t>()),
            ram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_last_use.data_ptr<int64_t>()),
            ram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_slot_cookie.data_ptr<int64_t>()),
            lg_nvme_ptr, nv_ptr,
            tl_nvme, E, tok_grid, spec_width, m_nvme, 1, is_sigmoid, max_bg_inflight,
            static_cast<float>(cal_alpha_nvme), static_cast<float>(cal_beta_nvme), use_calibrated,
            top_k_margin, 7);
    }
}

void tiered_moe_embed_prefetch(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta,
    torch::Tensor vram_slot, torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor inflight_comp, torch::Tensor inflight_cookie,
    torch::Tensor ram_inflight_slot, torch::Tensor ram_inflight_comp, torch::Tensor ram_inflight_cookie,
    torch::Tensor vram_owner, torch::Tensor vram_last_use, torch::Tensor vram_pin_step,
    torch::Tensor vram_slot_comp, torch::Tensor vram_slot_cookie,
    torch::Tensor ram_owner, torch::Tensor ram_last_use,
    torch::Tensor ram_slot_comp, torch::Tensor ram_slot_cookie,
    torch::Tensor emb_in, c10::optional<torch::Tensor> num_valid_tokens,
    torch::Tensor feat_scratch, torch::Tensor logits_scratch,
    torch::Tensor fc1_w, torch::Tensor fc1_b, torch::Tensor fc2_w, torch::Tensor fc2_b,
    torch::Tensor w_router_tgt, c10::optional<torch::Tensor> bias_tgt,
    int target_layer, int m_dma, int m_nvme, int spec_width, int is_sigmoid, int max_bg_inflight,
    double gamma_e, double cal_alpha, double cal_beta, int use_calibrated, int top_k_margin
) {
    auto stream = c10::cuda::getCurrentCUDAStream();
    int T_cap = std::min(static_cast<int>(emb_in.size(0)), 8);
    int H = static_cast<int>(emb_in.size(1));
    int R = static_cast<int>(fc1_w.size(0));
    int E = static_cast<int>(w_router_tgt.size(0));
    TORCH_CHECK(H > 0 && (H % 8) == 0, "embed_prefetch H must be a positive multiple of 8, got ", H);
    TORCH_CHECK(R > 0 && (R % 8) == 0, "embed_prefetch R must be a positive multiple of 8, got ", R);
    TORCH_CHECK(E > 0 && E <= SMEM_CAP, "embed_prefetch E must be in [1, ", SMEM_CAP, "], got ", E);
    TORCH_CHECK(feat_scratch.numel() >= static_cast<int64_t>(8 * R), "feat_scratch too small");
    TORCH_CHECK(logits_scratch.numel() >= static_cast<int64_t>(8 * E), "logits_scratch too small");
    const int32_t* nv_ptr = num_valid_tokens.has_value() ? num_valid_tokens->data_ptr<int32_t>() : nullptr;

    int r_blocks = (R + 7) / 8;
    embed_reshaper_feat_kernel<<<r_blocks, 256, 0, stream>>>(
        control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
        reinterpret_cast<const __nv_bfloat16*>(emb_in.data_ptr<at::BFloat16>()),
        nv_ptr,
        reinterpret_cast<const __nv_bfloat16*>(fc1_w.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(fc1_b.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(feat_scratch.data_ptr<at::BFloat16>()),
        T_cap, H, R);

    int score_blocks = (E + 7) / 8;
    score_horizons_dual_kernel<<<dim3(score_blocks, 1, 1), 256, 0, stream>>>(
        control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
        reinterpret_cast<const __nv_bfloat16*>(emb_in.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(feat_scratch.data_ptr<at::BFloat16>()),
        nullptr,
        nv_ptr,
        reinterpret_cast<const __nv_bfloat16*>(w_router_tgt.data_ptr<at::BFloat16>()),
        bias_tgt.has_value() ? bias_tgt->data_ptr<float>() : nullptr,
        reinterpret_cast<const __nv_bfloat16*>(fc2_w.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(fc2_b.data_ptr<at::BFloat16>()),
        nullptr, nullptr, nullptr, nullptr,
        logits_scratch.data_ptr<float>(), nullptr,
        T_cap, H, E, R, is_sigmoid, 0,
        static_cast<float>(gamma_e), 1.0f);

    if (m_dma > 0) {
        issue_prefetch_kernel<<<1, 256, 0, stream>>>(
            control.data_ptr<uint8_t>(), reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
            dir_meta.data_ptr<int64_t>(), vram_slot.data_ptr<int32_t>(), ram_slot.data_ptr<int32_t>(),
            inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
            inflight_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(inflight_cookie.data_ptr<int64_t>()),
            ram_inflight_slot.data_ptr<int32_t>(), ram_inflight_comp.data_ptr<int32_t>(),
            reinterpret_cast<uint64_t*>(ram_inflight_cookie.data_ptr<int64_t>()),
            vram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_last_use.data_ptr<int64_t>()),
            reinterpret_cast<uint64_t*>(vram_pin_step.data_ptr<int64_t>()),
            vram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_slot_cookie.data_ptr<int64_t>()),
            ram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_last_use.data_ptr<int64_t>()),
            ram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_slot_cookie.data_ptr<int64_t>()),
            logits_scratch.data_ptr<float>(), nv_ptr,
            target_layer, E, T_cap, spec_width, m_dma, 0, is_sigmoid, max_bg_inflight,
            static_cast<float>(cal_alpha), static_cast<float>(cal_beta), use_calibrated, top_k_margin, 5);
    }
    if (m_nvme > 0) {
        issue_prefetch_kernel<<<1, 256, 0, stream>>>(
            control.data_ptr<uint8_t>(), reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
            dir_meta.data_ptr<int64_t>(), vram_slot.data_ptr<int32_t>(), ram_slot.data_ptr<int32_t>(),
            inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
            inflight_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(inflight_cookie.data_ptr<int64_t>()),
            ram_inflight_slot.data_ptr<int32_t>(), ram_inflight_comp.data_ptr<int32_t>(),
            reinterpret_cast<uint64_t*>(ram_inflight_cookie.data_ptr<int64_t>()),
            vram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_last_use.data_ptr<int64_t>()),
            reinterpret_cast<uint64_t*>(vram_pin_step.data_ptr<int64_t>()),
            vram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_slot_cookie.data_ptr<int64_t>()),
            ram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_last_use.data_ptr<int64_t>()),
            ram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_slot_cookie.data_ptr<int64_t>()),
            logits_scratch.data_ptr<float>(), nv_ptr,
            target_layer, E, T_cap, spec_width, m_nvme, 1, is_sigmoid, max_bg_inflight,
            static_cast<float>(cal_alpha), static_cast<float>(cal_beta), use_calibrated, top_k_margin, 7);
    }
}

void tiered_moe_wait_and_gather(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta, torch::Tensor device_pool,
    torch::Tensor vram_slot, torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor ram_inflight_slot, torch::Tensor ram_inflight_comp,
    torch::Tensor vram_owner, torch::Tensor vram_slot_comp,
    torch::Tensor ram_owner, torch::Tensor ram_slot_comp,
    torch::Tensor active_count, torch::Tensor active_expert_ids,
    torch::Tensor gather_src_slots, torch::Tensor wait_comp_slots, torch::Tensor wait_cookies,
    torch::Tensor stg_w1, torch::Tensor stg_w2, torch::Tensor stg_w1s, torch::Tensor stg_w2s,
    torch::Tensor stg_a1g, torch::Tensor stg_w1a, torch::Tensor stg_a2g, torch::Tensor stg_w2a,
    torch::Tensor layer_a1g, torch::Tensor layer_w1a, torch::Tensor layer_a2g, torch::Tensor layer_w2a,
    int layer, int E, int64_t slab_bytes, int64_t b_w1, int64_t b_w2, int64_t b_w1s, int64_t b_w2s
) {
    // Materialize tiered_moe_gather_kernel before tiered_moe_wait_kernel launches so
    // CUDA lazy module loading cannot serialize against the concurrent host DMA stream.
    static uint64_t gather_loaded_mask = 0;
    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev >= 0 && cur_dev < 64) {
        const uint64_t bit = uint64_t{1} << cur_dev;
        if ((gather_loaded_mask & bit) == 0) {
            cudaFuncAttributes gather_attr{};
            if (cudaFuncGetAttributes(&gather_attr, tiered_moe_gather_kernel) == cudaSuccess) {
                gather_loaded_mask |= bit;
            }
        }
    }
    auto stream = c10::cuda::getCurrentCUDAStream();
    tiered_moe_wait_kernel<<<1, 128, 0, stream>>>(
        control.data_ptr<uint8_t>(),
        reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
        dir_meta.data_ptr<int64_t>(),
        vram_slot.data_ptr<int32_t>(), ram_slot.data_ptr<int32_t>(),
        inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
        ram_inflight_slot.data_ptr<int32_t>(), ram_inflight_comp.data_ptr<int32_t>(),
        vram_owner.data_ptr<int32_t>(), vram_slot_comp.data_ptr<int32_t>(),
        ram_owner.data_ptr<int32_t>(), ram_slot_comp.data_ptr<int32_t>(),
        active_count.data_ptr<int32_t>(), active_expert_ids.data_ptr<int32_t>(),
        wait_comp_slots.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(wait_cookies.data_ptr<int64_t>()),
        layer, E);

    tiered_moe_gather_kernel<<<752, 256, 0, stream>>>(
        device_pool.data_ptr<uint8_t>(),
        active_count.data_ptr<int32_t>(), active_expert_ids.data_ptr<int32_t>(),
        gather_src_slots.data_ptr<int32_t>(),
        reinterpret_cast<uint8_t*>(stg_w1.data_ptr()), reinterpret_cast<uint8_t*>(stg_w2.data_ptr()),
        reinterpret_cast<uint8_t*>(stg_w1s.data_ptr()), reinterpret_cast<uint8_t*>(stg_w2s.data_ptr()),
        stg_a1g.data_ptr<float>(), stg_w1a.data_ptr<float>(),
        stg_a2g.data_ptr<float>(), stg_w2a.data_ptr<float>(),
        layer_a1g.data_ptr<float>(), layer_w1a.data_ptr<float>(),
        layer_a2g.data_ptr<float>(), layer_w2a.data_ptr<float>(),
        slab_bytes, b_w1, b_w2, b_w1s, b_w2s);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("tiered_moe_init", &tiered_moe_init);
    m.def("tiered_moe_demand_and_remap", &tiered_moe_demand_and_remap);
    m.def("tiered_moe_direct_prefetch", &tiered_moe_direct_prefetch);
    m.def("tiered_moe_predict_shadow_recur_and_issue", &tiered_moe_predict_shadow_recur_and_issue);
    m.def("tiered_moe_embed_prefetch", &tiered_moe_embed_prefetch);
    m.def("tiered_moe_wait_and_gather", &tiered_moe_wait_and_gather);
}
