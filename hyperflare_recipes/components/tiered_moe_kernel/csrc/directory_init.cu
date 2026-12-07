// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include "abi_ring.cuh"
#include "kernels_decl.cuh"

namespace tiered_moe {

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

    const uint32_t comp_slots = hdr->completion_slots;
    if (L <= 0 || E <= 0 || E > SMEM_CAP || slab_bytes <= 0 || hdr->ring_capacity < 2 || comp_slots < 2) {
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

    // Reset tables and completion slots so re-initialization starts from clean cookie state.
    for (uint32_t i = 0; i < comp_slots; ++i) {
        comp[i] = 0;
    }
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
    //   - When 0 < total_ram < L * E (partial RAM tier), allocate RAM strictly exclusively across
    //     each layer's non-VRAM experts (E - (vram_cap[l] - clean_ring[l])) so Host RAM never
    //     duplicates VRAM-resident experts and effective VRAM+RAM coverage is maximized.
    int64_t r_assigned = 0;
    if (!full_resident && total_ram > 0) {
        if (total_ram >= total_exp) {
            for (int l = 0; l < L; ++l) {
                m_ram_cap(dir_meta, l) = E;
                r_assigned += E;
            }
        } else {
            int64_t rem_exp_total = 0;
            float rem_w_sum = 0.0f;
            for (int l = 0; l < L; ++l) {
                const int64_t vcap_l = m_vram_cap(dir_meta, l);
                const int64_t v_warm_l = vcap_l - ((vcap_l > 0) ? excl_clean_ring(vcap_l) : int64_t{0});
                const int64_t need = E - v_warm_l;
                if (need > 0) {
                    rem_exp_total += need;
                    rem_w_sum += (layer_weights[l] > 0.0f ? layer_weights[l] : (1.0f / static_cast<float>(L)));
                }
                m_ram_cap(dir_meta, l) = 0;
            }
            const int64_t r_target = min(total_ram, rem_exp_total);
            if (rem_w_sum > 0.0f && r_target > 0) {
                for (int l = 0; l < L; ++l) {
                    const int64_t vcap_l = m_vram_cap(dir_meta, l);
                    const int64_t v_warm_l = vcap_l - ((vcap_l > 0) ? excl_clean_ring(vcap_l) : int64_t{0});
                    const int64_t need = E - v_warm_l;
                    if (need <= 0) continue;
                    float wl = (layer_weights[l] > 0.0f ? layer_weights[l] : (1.0f / static_cast<float>(L)));
                    int64_t cap = static_cast<int64_t>(floorf((wl / rem_w_sum) * static_cast<float>(r_target)));
                    if (cap > need) cap = need;
                    if (cap < 0) cap = 0;
                    m_ram_cap(dir_meta, l) = cap;
                    r_assigned += cap;
                }
                while (r_assigned < r_target) {
                    int64_t prev = r_assigned;
                    for (int l = 0; l < L && r_assigned < r_target; ++l) {
                        const int64_t vcap_l = m_vram_cap(dir_meta, l);
                        const int64_t v_warm_l = vcap_l - ((vcap_l > 0) ? excl_clean_ring(vcap_l) : int64_t{0});
                        if (m_ram_cap(dir_meta, l) < E - v_warm_l) {
                            m_ram_cap(dir_meta, l) += 1;
                            r_assigned += 1;
                        }
                    }
                    if (r_assigned == prev) break;
                }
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
        static_cast<int>(comp_slots / 2))));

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
        const bool inclusive = (!full_resident && rcap >= E);

        if (inclusive) {
            // 1. Stream top rcap experts [0 .. rcap) from NVMe into Host RAM
            for (int64_t i = 0; i < rcap; ++i) {
                int e = priority_order[l * E + i];
                int32_t rs = static_cast<int32_t>(rbase + i);
                uint32_t cslot = 0;
                uint64_t cookie = 0;
                next_cookie_slot(comp_slots, dir_meta, cslot, cookie, PRIO_DEMAND);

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
                next_cookie_slot(comp_slots, dir_meta, cslot, cookie, PRIO_DEMAND);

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

        const bool exclusive_ram_l = (!full_resident && is_exclusive_ram_layer(vcap, rcap, E));
        // Reserve up to 8 clean free VRAM slots per exclusive layer so runtime promotions can write
        // into a clean free slot while simultaneously demoting the LRU resident victim to Host RAM
        // via full-duplex OPCODE_DEV_TO_HOST with zero data hazard or stall.
        const int64_t clean_ring = exclusive_ram_l ? excl_clean_ring(vcap) : int64_t{0};
        const int64_t v_warm = vcap - clean_ring;

        for (int64_t i = 0; i < v_warm; ++i) {
            int e = priority_order[l * E + i];
            int32_t s = static_cast<int32_t>(vbase + i);
            uint32_t cslot = 0;
            uint64_t cookie = 0;
            next_cookie_slot(comp_slots, dir_meta, cslot, cookie, PRIO_DEMAND);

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
            // Preserve priority order so coldest initial experts evict before hottest experts.
            vram_last_use[s] = static_cast<uint64_t>(v_warm - i);
            admit_score[l * E + e] = ADMIT_THRESHOLD;
            batch_cslots[batch_cnt] = cslot;
            batch_cookies[batch_cnt] = cookie;
            if (++batch_cnt >= batch_limit) {
                if (!flush_init_batch()) { *status_out = 3; return; }
            }
        }

        // Disjoint RAM pre-warm (when 0 < rcap < vcap): cold experts [v_warm .. min(E, v_warm + rcap))
        for (int64_t i = 0; i < rcap && (v_warm + i) < E; ++i) {
            int e = priority_order[l * E + v_warm + i];
            int32_t s = static_cast<int32_t>(rbase + i);
            uint32_t cslot = 0;
            uint64_t cookie = 0;
            next_cookie_slot(comp_slots, dir_meta, cslot, cookie, PRIO_DEMAND);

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
            ram_last_use[s] = static_cast<uint64_t>(rcap - i);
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

}  // namespace tiered_moe
