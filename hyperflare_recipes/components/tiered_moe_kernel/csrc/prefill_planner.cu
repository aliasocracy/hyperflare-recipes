// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

// Resident-first direct-pool prefill planner, double-buffered cold-wave DMA
// pipelining, and legacy staged-tile prefill prefetch.
#include "abi_ring.cuh"
#include "kernels_decl.cuh"

namespace tiered_moe {

// Enqueue one wave of cold prefill experts into bypass_ring[buf_idx] with a single
// batched doorbell commit. Caller executes this on thread 0 only.
__device__ __forceinline__ void issue_prefill_wave_dma(
    ControlHeader* hdr,
    uint64_t* comp,
    bool is_dev,
    int64_t* dir_meta,
    int32_t* ram_slot,
    int32_t* inflight_slot,
    int32_t* inflight_is_bypass,
    int32_t* vram_owner,
    uint64_t* vram_last_use,
    uint64_t* vram_pin_step,
    int32_t* vram_slot_comp,
    uint64_t* vram_slot_cookie,
    uint64_t* ram_last_use,
    int32_t* ram_slot_comp,
    uint64_t* ram_slot_cookie,
    const int32_t* cold_experts,
    int32_t* wave_slots,
    int32_t* wave_comp,
    uint64_t* wave_cookies,
    int32_t* wave_rslots,
    int layer, int E, int w_start, int w_cnt, int buf_idx, int wave_cap, uint64_t step_clock
) {
    if (w_cnt <= 0) return;
    const int64_t bypass_base = dir_meta[5];
    const int64_t bypass_cap = dir_meta[6];
    const int64_t slab_bytes = dir_meta[2];
    const uint64_t epoch = static_cast<uint64_t>(dir_meta[10]);
    const uint64_t ring_cap = static_cast<uint64_t>(hdr->ring_capacity);
    const uint64_t comp_slots = static_cast<uint64_t>(hdr->completion_slots);
    const int base_off = buf_idx * wave_cap;
    const int64_t slot_off = (bypass_cap >= static_cast<int64_t>(2 * wave_cap))
        ? static_cast<int64_t>(base_off)
        : int64_t{0};

    uint64_t start_tail = hdr->cmd_tail;
    uint64_t tail = start_tail;
    uint64_t cached_head = ld_acquire_sys_u64(&hdr->cmd_head);

    for (int i = 0; i < w_cnt; ++i) {
        const int e = cold_experts[w_start + i];
        const int idx = layer * E + e;
        const int32_t dst_slot = static_cast<int32_t>(bypass_base + slot_off + i);

        // Drain any prior transfer targeting this bypass slot before overwriting it.
        int32_t prev_cs = vram_slot_comp[dst_slot];
        if (prev_cs >= 0) {
            if (tail > start_tail) {
                commit_ring_tail(hdr, ring_cap, tail);
                start_tail = tail;
            }
            wait_cookie(hdr, comp, static_cast<uint32_t>(prev_cs), vram_slot_cookie[dst_slot], is_dev);
            vram_slot_comp[dst_slot] = -1;
        }
        int32_t old_idx = vram_owner[dst_slot];
        if (old_idx >= 0 && inflight_slot[old_idx] == dst_slot && inflight_is_bypass[old_idx] == 1) {
            inflight_slot[old_idx] = -1;
            inflight_is_bypass[old_idx] = 0;
        }
        vram_owner[dst_slot] = -1;
        vram_pin_step[dst_slot] = step_clock;
        vram_last_use[dst_slot] = step_clock;

        uint32_t cslot = 0;
        uint64_t cookie = 0;
        next_cookie_slot(static_cast<uint32_t>(comp_slots), dir_meta, cslot, cookie, PRIO_DEMAND);

        TransferCommand cmd{};
        cmd.priority = PRIO_DEMAND;
        cmd.extent_id = static_cast<uint32_t>(idx);
        cmd.completion_slot = cslot;
        cmd.device_offset = static_cast<uint64_t>(dst_slot) * static_cast<uint64_t>(slab_bytes);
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
            dir_meta[14] += 1;
        } else {
            cmd.opcode = OPCODE_DISK_TO_DEV;
            cmd.host_offset = BOUNCE_HOST_OFFSET;
            dir_meta[15] += 1;
        }

        vram_slot_comp[dst_slot] = static_cast<int32_t>(cslot);
        vram_slot_cookie[dst_slot] = cookie;
        wave_slots[base_off + i] = dst_slot;
        wave_comp[base_off + i] = static_cast<int32_t>(cslot);
        wave_cookies[base_off + i] = cookie;
        wave_rslots[base_off + i] = rslot;

        stage_cmd(hdr, ring_cap, tail, cached_head, cmd, true);
    }

    if (tail > start_tail) {
        commit_ring_tail(hdr, ring_cap, tail);
    }
}

// Partition active prefill experts (read in O(E) from expert_tile_base) into
// resident Pass-0 hits (slot_map[e] >= 0) and cold misses (cold_experts[0..n_cold)),
// then immediately kick off Cold Wave 0 DMA into bypass_ring[0] so transfers
// overlap with Pass-0 resident compute.
__global__ void tiered_moe_prefill_plan_kernel(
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
    const int32_t* expert_tile_base,
    int32_t* slot_map,
    int32_t* active_flag,
    int32_t* cold_experts,
    int32_t* cold_count,
    int32_t* wave_slots,
    int32_t* wave_comp,
    uint64_t* wave_cookies,
    int32_t* wave_rslots,
    int layer, int E, int wave_cap
) {
    if (blockIdx.x != 0) return;
    const int tid = threadIdx.x;

    // Warmup/capture outside Helios runs against a zeroed directory header.
    if (dir_meta[0] <= 0) {
        for (int e = tid; e < E; e += 256) {
            slot_map[e] = -1;
        }
        if (tid == 0) {
            active_flag[0] = 0;
            cold_count[0] = 0;
        }
        return;
    }

    // 100%-resident fast path: zero ControlHeader reads, zero DMA, single Pass 0.
    if (dir_meta[12] != 0) {
        const int total_tiles = expert_tile_base[E];
        for (int e = tid; e < E; e += 256) {
            const bool active = (expert_tile_base[e + 1] > expert_tile_base[e]);
            slot_map[e] = active ? vram_slot[layer * E + e] : -1;
        }
        if (tid == 0) {
            active_flag[0] = (total_tiles > 0) ? 1 : 0;
            cold_count[0] = 0;
        }
        return;
    }

    __shared__ uint8_t s_cold_flag[SMEM_CAP];
    __shared__ uint64_t s_step_clock;
    __shared__ int32_t s_is_dev;
    __shared__ uint64_t* s_comp;

    auto* hdr = reinterpret_cast<ControlHeader*>(control_raw);
    if (tid == 0) {
        s_step_clock = static_cast<uint64_t>(++dir_meta[7]);
        bool dev_c = is_dev_completions(hdr, dev_comp);
        s_is_dev = dev_c ? 1 : 0;
        s_comp = dev_c ? dev_comp : completions_ptr(hdr, dev_comp);
    }
    __syncthreads();

    const uint64_t step_clock = s_step_clock;
    const bool is_dev = (s_is_dev != 0);
    uint64_t* comp = s_comp;

    for (int e = tid; e < E; e += 256) {
        const bool active = (expert_tile_base[e + 1] > expert_tile_base[e]);
        if (!active) {
            slot_map[e] = -1;
            s_cold_flag[e] = 0;
            continue;
        }
        const int idx = layer * E + e;
        // Retire completed background RAM or persistent-VRAM transfers before classifying.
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
            } else {
                if (vram_owner[v_inf] == idx) vram_owner[v_inf] = -1;
            }
            vram_slot_comp[v_inf] = -1;
            inflight_slot[idx] = -1;
            inflight_is_bypass[idx] = 0;
        }

        int32_t vs = vram_slot[idx];
        if (vs >= 0) {
            vram_pin_step[vs] = step_clock;
            vram_last_use[vs] = step_clock;
            int32_t rs_hit = ram_slot[idx];
            if (rs_hit >= 0) ram_last_use[rs_hit] = step_clock;
            slot_map[e] = vs;
            s_cold_flag[e] = 0;
        } else {
            slot_map[e] = -1;
            s_cold_flag[e] = 1;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int res_cnt = 0;
        int n_cold = 0;
        for (int e = 0; e < E; ++e) {
            if (slot_map[e] >= 0) {
                ++res_cnt;
            } else if (s_cold_flag[e] != 0) {
                cold_experts[n_cold++] = e;
            }
        }
        dir_meta[13] += res_cnt;
        active_flag[0] = (res_cnt > 0) ? 1 : 0;
        cold_count[0] = n_cold;

        if (n_cold > 0) {
            const int w0_cnt = min(wave_cap, n_cold);
            issue_prefill_wave_dma(
                hdr, comp, is_dev, dir_meta,
                ram_slot, inflight_slot, inflight_is_bypass,
                vram_owner, vram_last_use, vram_pin_step, vram_slot_comp, vram_slot_cookie,
                ram_last_use, ram_slot_comp, ram_slot_cookie,
                cold_experts, wave_slots, wave_comp, wave_cookies, wave_rslots,
                layer, E, 0, w0_cnt, 0, wave_cap, step_clock
            );
        }
    }
}

// Prepare Cold Wave `wave_idx`: enqueue Cold Wave `wave_idx + 1` into the
// alternate bypass ring buffer (when double-buffering fits), wait for Cold Wave
// `wave_idx` completions in parallel, and publish `slot_map` for direct-pool compute.
__global__ void tiered_moe_prefill_wave_prepare_kernel(
    uint8_t* control_raw,
    uint64_t* dev_comp,
    int64_t* dir_meta,
    int32_t* ram_slot,
    int32_t* inflight_slot,
    int32_t* inflight_is_bypass,
    int32_t* vram_owner,
    uint64_t* vram_last_use,
    uint64_t* vram_pin_step,
    int32_t* vram_slot_comp,
    uint64_t* vram_slot_cookie,
    uint64_t* ram_last_use,
    int32_t* ram_slot_comp,
    uint64_t* ram_slot_cookie,
    int32_t* slot_map,
    int32_t* active_flag,
    const int32_t* cold_experts,
    const int32_t* cold_count,
    int32_t* wave_slots,
    int32_t* wave_comp,
    uint64_t* wave_cookies,
    int32_t* wave_rslots,
    int layer, int E, int wave_idx, int wave_cap
) {
    if (blockIdx.x != 0) return;
    const int tid = threadIdx.x;

    if (dir_meta[0] <= 0 || dir_meta[12] != 0) {
        if (tid == 0) active_flag[0] = 0;
        return;
    }

    const int n_cold = cold_count[0];
    const int w_start = wave_idx * wave_cap;
    if (w_start >= n_cold) {
        if (tid == 0) active_flag[0] = 0;
        return;
    }

    const int w_cnt = min(wave_cap, n_cold - w_start);
    const int64_t bypass_cap = dir_meta[6];
    const bool double_buf = (bypass_cap >= static_cast<int64_t>(2 * wave_cap));
    const int cur_buf = double_buf ? (wave_idx & 1) : 0;
    const int nxt_buf = cur_buf ^ 1;
    const int cur_off = cur_buf * wave_cap;

    __shared__ int32_t s_is_dev;
    __shared__ uint64_t* s_comp;

    auto* hdr = reinterpret_cast<ControlHeader*>(control_raw);
    if (tid == 0) {
        bool dev_c = is_dev_completions(hdr, dev_comp);
        s_is_dev = dev_c ? 1 : 0;
        s_comp = dev_c ? dev_comp : completions_ptr(hdr, dev_comp);
        const uint64_t step_clock = static_cast<uint64_t>(dir_meta[7]);

        if (double_buf) {
            const int w_next_start = (wave_idx + 1) * wave_cap;
            if (w_next_start < n_cold) {
                const int w_next_cnt = min(wave_cap, n_cold - w_next_start);
                issue_prefill_wave_dma(
                    hdr, s_comp, dev_c, dir_meta,
                    ram_slot, inflight_slot, inflight_is_bypass,
                    vram_owner, vram_last_use, vram_pin_step, vram_slot_comp, vram_slot_cookie,
                    ram_last_use, ram_slot_comp, ram_slot_cookie,
                    cold_experts, wave_slots, wave_comp, wave_cookies, wave_rslots,
                    layer, E, w_next_start, w_next_cnt, nxt_buf, wave_cap, step_clock
                );
            }
        } else if (wave_idx > 0) {
            issue_prefill_wave_dma(
                hdr, s_comp, dev_c, dir_meta,
                ram_slot, inflight_slot, inflight_is_bypass,
                vram_owner, vram_last_use, vram_pin_step, vram_slot_comp, vram_slot_cookie,
                ram_last_use, ram_slot_comp, ram_slot_cookie,
                cold_experts, wave_slots, wave_comp, wave_cookies, wave_rslots,
                layer, E, w_start, w_cnt, 0, wave_cap, step_clock
            );
        }
    }
    __syncthreads();

    const bool is_dev = (s_is_dev != 0);
    uint64_t* comp = s_comp;

    for (int i = tid; i < w_cnt; i += 256) {
        const int32_t cs = wave_comp[cur_off + i];
        if (cs >= 0) {
            wait_cookie(hdr, comp, static_cast<uint32_t>(cs), wave_cookies[cur_off + i], is_dev);
            const int32_t dst_slot = wave_slots[cur_off + i];
            if (vram_slot_comp[dst_slot] == cs) {
                vram_slot_comp[dst_slot] = -1;
            }
            const int32_t rslot = wave_rslots[cur_off + i];
            if (rslot >= 0 && ram_slot_comp[rslot] == cs) {
                ram_slot_comp[rslot] = -1;
            }
        }
    }

    for (int e = tid; e < E; e += 256) {
        slot_map[e] = -1;
    }
    __syncthreads();

    for (int i = tid; i < w_cnt; i += 256) {
        const int e = cold_experts[w_start + i];
        slot_map[e] = wave_slots[cur_off + i];
    }
    if (tid == 0) {
        active_flag[0] = 1;
    }
}

// Asynchronous exact next-tile prefetch for staged tiled prefill sweeps (non-direct-pool formats).
__global__ void tiered_moe_prefill_prefetch_tile_kernel(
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
    const int32_t* route_ids,
    const int32_t* num_valid_ptr,
    int layer, int E, int T_cap, int top_k, int next_tile_start, int next_tile_end
) {
    if (blockIdx.x != 0 || threadIdx.x >= 256) return;
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;

    const int64_t bypass_base = dir_meta[5];
    const int64_t bypass_cap = dir_meta[6];
    if (bypass_cap <= 0 || next_tile_start < 0 || next_tile_start >= E) return;

    const int tid = threadIdx.x;
    const int e_hi = min(E, next_tile_end);
    __shared__ uint8_t s_active[SMEM_CAP];
    __shared__ int32_t s_n_tok;
    if (tid == 0) {
        s_n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    }
    for (int e = next_tile_start + tid; e < e_hi; e += 256) {
        s_active[e] = 0;
    }
    __syncthreads();

    const int valid_rk = s_n_tok * top_k;
    for (int i = tid; i < valid_rk; i += 256) {
        int e = route_ids[i];
        if (e >= next_tile_start && e < e_hi) {
            s_active[e] = 1;
        }
    }
    __syncthreads();

    if (tid != 0) return;

    auto* hdr = reinterpret_cast<ControlHeader*>(control_raw);
    const bool is_dev = is_dev_completions(hdr, dev_comp);
    uint64_t* comp = is_dev ? dev_comp : completions_ptr(hdr, dev_comp);
    const uint64_t ring_cap = static_cast<uint64_t>(hdr->ring_capacity);
    const uint64_t comp_slots = static_cast<uint64_t>(hdr->completion_slots);
    const int64_t slab_bytes = dir_meta[2];
    const uint64_t cur_step = static_cast<uint64_t>(dir_meta[7]);
    const uint64_t next_step = cur_step + 1;
    const uint64_t epoch = static_cast<uint64_t>(dir_meta[10]);

    uint64_t start_tail = hdr->cmd_tail;
    uint64_t tail = start_tail;
    uint64_t cached_head = ld_acquire_sys_u64(&hdr->cmd_head);
    const int64_t max_sub = min(
        bypass_cap,
        min(static_cast<int64_t>(ring_cap / 2), static_cast<int64_t>(comp_slots / 2)));
    int64_t submitted = 0;

    for (int e = next_tile_start; e < e_hi && submitted < max_sub; ++e) {
        if (s_active[e] == 0) continue;
        const int idx = layer * E + e;

        int32_t r_inf = ram_inflight_slot[idx];
        if (r_inf >= 0 && ld_comp_u64(comp + ram_inflight_comp[idx], is_dev) >= ram_inflight_cookie[idx]) {
            ram_slot[idx] = r_inf;
            ram_owner[r_inf] = e;
            ram_slot_comp[r_inf] = -1;
            ram_inflight_slot[idx] = -1;
        }
        if (vram_slot[idx] >= 0 || inflight_slot[idx] >= 0) continue;

        if (!ring_ensure_space(hdr, ring_cap, tail, cached_head, 1, false)) break;

        int32_t dst_vram = -1;
        for (int64_t try_i = 0; try_i < bypass_cap; ++try_i) {
            int32_t cand = static_cast<int32_t>(bypass_base + (dir_meta[8]++ % bypass_cap));
            if (vram_pin_step[cand] > cur_step) continue;
            int32_t cs = vram_slot_comp[cand];
            if (cs >= 0) {
                if (ld_comp_u64(comp + cs, is_dev) < vram_slot_cookie[cand]) continue;
                vram_slot_comp[cand] = -1;
            }
            dst_vram = cand;
            break;
        }
        if (dst_vram < 0) break;

        int32_t old_idx = vram_owner[dst_vram];
        if (old_idx >= 0) {
            if (inflight_slot[old_idx] == dst_vram && inflight_is_bypass[old_idx] == 1) {
                inflight_slot[old_idx] = -1;
                inflight_is_bypass[old_idx] = 0;
            }
        }
        vram_owner[dst_vram] = idx;
        vram_pin_step[dst_vram] = next_step;
        vram_last_use[dst_vram] = next_step;

        uint32_t cslot = 0;
        uint64_t cookie = 0;
        next_cookie_slot(static_cast<uint32_t>(comp_slots), dir_meta, cslot, cookie, PRIO_PREFETCH);

        TransferCommand cmd{};
        cmd.priority = PRIO_PREFETCH;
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
            ram_last_use[rslot] = next_step;
            ram_slot_comp[rslot] = static_cast<int32_t>(cslot);
            ram_slot_cookie[rslot] = cookie;
        } else {
            cmd.opcode = OPCODE_DISK_TO_DEV;
            cmd.host_offset = BOUNCE_HOST_OFFSET;
        }

        vram_slot_comp[dst_vram] = static_cast<int32_t>(cslot);
        vram_slot_cookie[dst_vram] = cookie;
        inflight_slot[idx] = dst_vram;
        inflight_is_bypass[idx] = 1;
        inflight_comp[idx] = static_cast<int32_t>(cslot);
        inflight_cookie[idx] = cookie;

        stage_cmd(hdr, ring_cap, tail, cached_head, cmd, false);
        ++submitted;
    }

    if (tail > start_tail) {
        commit_ring_tail(hdr, ring_cap, tail);
    }
}

void tiered_moe_prefill_plan(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta,
    torch::Tensor vram_slot, torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor inflight_comp, torch::Tensor inflight_cookie,
    torch::Tensor ram_inflight_slot, torch::Tensor ram_inflight_comp, torch::Tensor ram_inflight_cookie,
    torch::Tensor vram_owner, torch::Tensor vram_last_use, torch::Tensor vram_pin_step,
    torch::Tensor vram_slot_comp, torch::Tensor vram_slot_cookie,
    torch::Tensor ram_owner, torch::Tensor ram_last_use,
    torch::Tensor ram_slot_comp, torch::Tensor ram_slot_cookie,
    torch::Tensor expert_tile_base,
    torch::Tensor slot_map, torch::Tensor active_flag,
    torch::Tensor cold_experts, torch::Tensor cold_count,
    torch::Tensor wave_slots, torch::Tensor wave_comp, torch::Tensor wave_cookies, torch::Tensor wave_rslots,
    int layer, int E, int wave_cap
) {
    auto stream = c10::cuda::getCurrentCUDAStream();
    tiered_moe_prefill_plan_kernel<<<1, 256, 0, stream>>>(
        control.data_ptr<uint8_t>(),
        reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
        dir_meta.data_ptr<int64_t>(),
        vram_slot.data_ptr<int32_t>(), ram_slot.data_ptr<int32_t>(),
        inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
        inflight_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(inflight_cookie.data_ptr<int64_t>()),
        ram_inflight_slot.data_ptr<int32_t>(), ram_inflight_comp.data_ptr<int32_t>(),
        reinterpret_cast<uint64_t*>(ram_inflight_cookie.data_ptr<int64_t>()),
        vram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_last_use.data_ptr<int64_t>()),
        reinterpret_cast<uint64_t*>(vram_pin_step.data_ptr<int64_t>()),
        vram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_slot_cookie.data_ptr<int64_t>()),
        ram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_last_use.data_ptr<int64_t>()),
        ram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_slot_cookie.data_ptr<int64_t>()),
        expert_tile_base.data_ptr<int32_t>(),
        slot_map.data_ptr<int32_t>(), active_flag.data_ptr<int32_t>(),
        cold_experts.data_ptr<int32_t>(), cold_count.data_ptr<int32_t>(),
        wave_slots.data_ptr<int32_t>(), wave_comp.data_ptr<int32_t>(),
        reinterpret_cast<uint64_t*>(wave_cookies.data_ptr<int64_t>()),
        wave_rslots.data_ptr<int32_t>(),
        layer, E, wave_cap);
}

void tiered_moe_prefill_wave_prepare(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta,
    torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor vram_owner, torch::Tensor vram_last_use, torch::Tensor vram_pin_step,
    torch::Tensor vram_slot_comp, torch::Tensor vram_slot_cookie,
    torch::Tensor ram_last_use, torch::Tensor ram_slot_comp, torch::Tensor ram_slot_cookie,
    torch::Tensor slot_map, torch::Tensor active_flag,
    torch::Tensor cold_experts, torch::Tensor cold_count,
    torch::Tensor wave_slots, torch::Tensor wave_comp, torch::Tensor wave_cookies, torch::Tensor wave_rslots,
    int layer, int E, int wave_idx, int wave_cap
) {
    auto stream = c10::cuda::getCurrentCUDAStream();
    tiered_moe_prefill_wave_prepare_kernel<<<1, 256, 0, stream>>>(
        control.data_ptr<uint8_t>(),
        reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
        dir_meta.data_ptr<int64_t>(),
        ram_slot.data_ptr<int32_t>(),
        inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
        vram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_last_use.data_ptr<int64_t>()),
        reinterpret_cast<uint64_t*>(vram_pin_step.data_ptr<int64_t>()),
        vram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_slot_cookie.data_ptr<int64_t>()),
        reinterpret_cast<uint64_t*>(ram_last_use.data_ptr<int64_t>()),
        ram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_slot_cookie.data_ptr<int64_t>()),
        slot_map.data_ptr<int32_t>(), active_flag.data_ptr<int32_t>(),
        cold_experts.data_ptr<int32_t>(), cold_count.data_ptr<int32_t>(),
        wave_slots.data_ptr<int32_t>(), wave_comp.data_ptr<int32_t>(),
        reinterpret_cast<uint64_t*>(wave_cookies.data_ptr<int64_t>()),
        wave_rslots.data_ptr<int32_t>(),
        layer, E, wave_idx, wave_cap);
}

void tiered_moe_prefill_prefetch_tile(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta,
    torch::Tensor vram_slot, torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor inflight_comp, torch::Tensor inflight_cookie,
    torch::Tensor ram_inflight_slot, torch::Tensor ram_inflight_comp, torch::Tensor ram_inflight_cookie,
    torch::Tensor vram_owner, torch::Tensor vram_last_use, torch::Tensor vram_pin_step,
    torch::Tensor vram_slot_comp, torch::Tensor vram_slot_cookie,
    torch::Tensor ram_owner, torch::Tensor ram_last_use,
    torch::Tensor ram_slot_comp, torch::Tensor ram_slot_cookie,
    torch::Tensor route_ids, c10::optional<torch::Tensor> num_valid_tokens,
    int layer, int E, int next_tile_start, int next_tile_end
) {
    auto stream = c10::cuda::getCurrentCUDAStream();
    int T_cap = static_cast<int>(route_ids.size(0));
    int top_k = static_cast<int>(route_ids.size(1));
    const int32_t* nv_ptr = num_valid_tokens.has_value() ? num_valid_tokens->data_ptr<int32_t>() : nullptr;
    tiered_moe_prefill_prefetch_tile_kernel<<<1, 256, 0, stream>>>(
        control.data_ptr<uint8_t>(),
        reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
        dir_meta.data_ptr<int64_t>(),
        vram_slot.data_ptr<int32_t>(), ram_slot.data_ptr<int32_t>(),
        inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
        inflight_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(inflight_cookie.data_ptr<int64_t>()),
        ram_inflight_slot.data_ptr<int32_t>(), ram_inflight_comp.data_ptr<int32_t>(),
        reinterpret_cast<uint64_t*>(ram_inflight_cookie.data_ptr<int64_t>()),
        vram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_last_use.data_ptr<int64_t>()),
        reinterpret_cast<uint64_t*>(vram_pin_step.data_ptr<int64_t>()),
        vram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_slot_cookie.data_ptr<int64_t>()),
        ram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_last_use.data_ptr<int64_t>()),
        ram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_slot_cookie.data_ptr<int64_t>()),
        route_ids.data_ptr<int32_t>(), nv_ptr,
        layer, E, T_cap, top_k, next_tile_start, next_tile_end);
}

}  // namespace tiered_moe
