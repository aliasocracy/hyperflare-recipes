// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

// SM103 split-tier ReLU2 sparse down_proj + branchless 4-bit delta scale decode + fused post-expert RMSNorm/combine.
// Supports both decode/verify (T <= 32, 1D-TMA neuron-major sparse gather over HBM T1 + Grace T2/T3)
// and prefill (T > 32, zero-skipped neuron-major down_proj over the exact same W_down_T layout).

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>

namespace ergo_split {

constexpr int kHidden = 8192;
constexpr int kIntermediate = 4096;
constexpr int kNTiles = kHidden / 128;          // 64
constexpr int kGroups = kIntermediate / 32;     // 128
constexpr int kMetaStride = 258;                // [expert_id, valid_m, (tok<<8)|slot ...]
constexpr int kDecodeBlockM = 16;

__device__ __forceinline__ __half2 cvt_e2m1x2_to_f16x2(uint32_t byte_val) {
    __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2(
        static_cast<__nv_fp4x2_storage_t>(byte_val), __NV_E2M1);
    return *reinterpret_cast<__half2*>(&h2);
}

__device__ __forceinline__ float e8m0_to_f32(uint32_t e) {
    return __uint_as_float(e == 0u ? 0u : (e << 23));
}

__device__ __forceinline__ void mbarrier_init(uint64_t* mbar, uint32_t arrive_count) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(addr), "r"(arrive_count));
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
                 :: "r"(addr), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void mbarrier_wait_parity(uint64_t* mbar, uint32_t phase) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "LAB_WAIT:\n"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1;\n"
        "@!P1 bra LAB_WAIT;\n"
        "}\n"
        :: "r"(addr), "r"(phase) : "memory"
    );
}

__device__ __forceinline__ void cp_async_bulk_1d(void* smem_dst, const void* gmem_src, uint32_t bytes, uint64_t* mbar) {
    uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
        :: "r"(dst_addr), "l"(gmem_src), "r"(bytes), "r"(mbar_addr) : "memory"
    );
}

// Branchless 4-bit delta scale decode: 1 base byte per (e, grp) + 1 coalesced uint16_t (4 nibbles) per (warp, lane).
__device__ __forceinline__ void decode_scales_4bit_lane(
    const uint8_t* __restrict__ s_base,  // [E, 128] U8
    const uint8_t* __restrict__ s_delta, // [E, 128, 4096] U8 ([E, 128, 64 n_tiles, 32 lanes, 2 bytes])
    int e_id,
    int grp,
    int nt,
    int lane,
    float s_out[4]
) {
    const uint32_t base_e = static_cast<uint32_t>(__ldg(s_base + static_cast<size_t>(e_id) * kGroups + grp));
    const uint16_t sp = __ldg(reinterpret_cast<const uint16_t*>(
        s_delta + (static_cast<size_t>(e_id) * kGroups + grp) * 4096ull + nt * 64 + lane * 2));
    s_out[0] = e8m0_to_f32(base_e + ((sp >>  0) & 0xFu));
    s_out[1] = e8m0_to_f32(base_e + ((sp >>  4) & 0xFu));
    s_out[2] = e8m0_to_f32(base_e + ((sp >>  8) & 0xFu));
    s_out[3] = e8m0_to_f32(base_e + ((sp >> 12) & 0xFu));
}

// ---------------------------------------------------------------------------
// Kernel 1 (Decode/Verify T <= 32): Batched-K 1D-TMA sparse down_proj
// Grid: (16, gy, max_blocks), Block: 128 threads (4 warps = 4 n_tiles = 512 channels = 256 bytes/neuron)
// Uses fixed k_chunk=32 strided K-tiling (when k_chunk > 0) to eliminate tail stragglers across
// skewed active-neuron counts (e.g., K=150..1476 across expert blocks).
// ---------------------------------------------------------------------------
template <int STAGES, int BATCH_K, int MAX_M_REG>
__global__ void ergo_sparse_down_decode_kernel(
    const uint8_t*     __restrict__ w_hbm,          // [N_hbm_down, 4096, 4096] packed-tile neuron-major U8
    const uint8_t*     __restrict__ w_host,         // [N_host_down, 4096, 4096] packed-tile neuron-major U8
    const int32_t*     __restrict__ down_slot_map,  // [E] >=0: HBM index; <0: host index -(slot+1)
    const uint8_t*     __restrict__ s_base,         // [E, 128] HBM U8 base exponent per (expert, grp)
    const uint8_t*     __restrict__ s_delta,        // [E, 128, 4096] HBM U8 4-bit deltas
    const uint16_t*    __restrict__ sparse_act_idx, // [max_blocks, 4096]
    const int32_t*     __restrict__ sparse_act_cnt, // [max_blocks]
    const nv_bfloat16* __restrict__ sparse_act_val, // [max_blocks, 4096, 16]
    const int32_t*     __restrict__ sparse_meta,    // [max_blocks, 258]
    const int32_t*     __restrict__ sparse_num_blks,// [1]
    float*             __restrict__ v_buf,          // [max_blocks, 16, 8192] FP32 (zeroed by combine!)
    int k_chunk
) {
    const int pb = blockIdx.z;
    const int num_blocks = (__ldg(sparse_num_blks) & 0xFFFF) - 1;
    if (pb >= num_blocks) return;

    const int k_total = __ldg(sparse_act_cnt + pb);
    if (k_total <= 0) return;

    const int k_beg0 = blockIdx.y * k_chunk;
    if (k_beg0 >= k_total) return;

    constexpr int BYTES_PER_CTA = 256;
    __shared__ alignas(128) uint8_t smem_w[STAGES][BATCH_K][BYTES_PER_CTA];
    __shared__ alignas(8) uint64_t mbar[STAGES];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h_block = blockIdx.x;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) mbarrier_init(&mbar[s], 1);
    }
    __syncthreads();

    const int32_t* meta = sparse_meta + static_cast<size_t>(pb) * kMetaStride;
    const int e_id = __ldg(meta + 0);
    const int valid_m = min(__ldg(meta + 1), MAX_M_REG);
    const int32_t slot = __ldg(down_slot_map + e_id);
    const uint8_t* w_exp = (slot >= 0)
        ? (w_hbm + static_cast<size_t>(slot) * (4096ull * 4096ull))
        : (w_host + static_cast<size_t>(-(slot + 1)) * (4096ull * 4096ull));

    const int byte_off = h_block * BYTES_PER_CTA;
    const uint16_t* idx_row = sparse_act_idx + static_cast<size_t>(pb) * kIntermediate;
    const nv_bfloat16* val_row = sparse_act_val + static_cast<size_t>(pb) * kIntermediate * kDecodeBlockM;
    const int nt = h_block * 4 + warp;

    float acc[MAX_M_REG][4];
    #pragma unroll
    for (int m = 0; m < MAX_M_REG; ++m) {
        acc[m][0] = 0.0f; acc[m][1] = 0.0f; acc[m][2] = 0.0f; acc[m][3] = 0.0f;
    }

    int last_grp = -1;
    float s_cached[4];
    const int k_stride = gridDim.y * k_chunk;
    uint32_t total_batch_idx = 0;

    for (int k_beg = k_beg0; k_beg < k_total; k_beg += k_stride) {
        const int k_end = min(k_beg + k_chunk, k_total);
        const int num_k = k_end - k_beg;
        const int num_batches = (num_k + BATCH_K - 1) / BATCH_K;

        auto issue_batch = [&](int b_idx, int stage) {
            int b_start = k_beg + b_idx * BATCH_K;
            int b_cnt = min(BATCH_K, k_end - b_start);
            mbarrier_arrive_expect_tx(&mbar[stage], static_cast<uint32_t>(b_cnt * BYTES_PER_CTA));
            #pragma unroll
            for (int bk = 0; bk < BATCH_K; ++bk) {
                if (bk < b_cnt) {
                    uint32_t j = static_cast<uint32_t>(__ldg(idx_row + b_start + bk));
                    cp_async_bulk_1d(&smem_w[stage][bk][0], w_exp + static_cast<size_t>(j) * 4096ull + byte_off,
                                     BYTES_PER_CTA, &mbar[stage]);
                }
            }
        };

        int prime = min(num_batches, STAGES);
        if (tid == 0) {
            for (int p = 0; p < prime; ++p) issue_batch(p, static_cast<int>((total_batch_idx + p) % STAGES));
        }

        for (int b = 0; b < num_batches; ++b) {
            uint32_t g_idx = total_batch_idx + static_cast<uint32_t>(b);
            int stage = static_cast<int>(g_idx % STAGES);
            uint32_t phase = (g_idx / STAGES) & 1u;
            mbarrier_wait_parity(&mbar[stage], phase);

            int b_start = k_beg + b * BATCH_K;
            int b_cnt = min(BATCH_K, k_end - b_start);

            #pragma unroll
            for (int bk = 0; bk < BATCH_K; ++bk) {
                if (bk >= b_cnt) break;
                int ki = b_start + bk;
                uint32_t j = static_cast<uint32_t>(__ldg(idx_row + ki));
                int grp = static_cast<int>(j >> 5);
                if (grp != last_grp) {
                    last_grp = grp;
                    decode_scales_4bit_lane(s_base, s_delta, e_id, grp, nt, lane, s_cached);
                }

                const uint16_t packed = reinterpret_cast<const uint16_t*>(&smem_w[stage][bk][warp * 64])[lane];
                float2 f01 = __half22float2(cvt_e2m1x2_to_f16x2(packed & 0xFFu));
                float2 f23 = __half22float2(cvt_e2m1x2_to_f16x2(packed >> 8));
                float w0 = f01.x * s_cached[0];
                float w1 = f01.y * s_cached[1];
                float w2 = f23.x * s_cached[2];
                float w3 = f23.y * s_cached[3];

                const nv_bfloat16* v_ptr = val_row + static_cast<size_t>(ki) * kDecodeBlockM;
                if constexpr (MAX_M_REG == 1) {
                    float a0 = __bfloat162float(__ldg(v_ptr));
                    acc[0][0] = fmaf(a0, w0, acc[0][0]);
                    acc[0][1] = fmaf(a0, w1, acc[0][1]);
                    acc[0][2] = fmaf(a0, w2, acc[0][2]);
                    acc[0][3] = fmaf(a0, w3, acc[0][3]);
                } else {
                    if (valid_m == 1) {
                        float a0 = __bfloat162float(__ldg(v_ptr));
                        acc[0][0] = fmaf(a0, w0, acc[0][0]);
                        acc[0][1] = fmaf(a0, w1, acc[0][1]);
                        acc[0][2] = fmaf(a0, w2, acc[0][2]);
                        acc[0][3] = fmaf(a0, w3, acc[0][3]);
                    } else {
                        for (int m = 0; m < valid_m; ++m) {
                            float am = __bfloat162float(__ldg(v_ptr + m));
                            acc[m][0] = fmaf(am, w0, acc[m][0]);
                            acc[m][1] = fmaf(am, w1, acc[m][1]);
                            acc[m][2] = fmaf(am, w2, acc[m][2]);
                            acc[m][3] = fmaf(am, w3, acc[m][3]);
                        }
                    }
                }
            }

            __syncthreads();
            if (tid == 0 && b + STAGES < num_batches) {
                issue_batch(b + STAGES, stage);
            }
        }
        total_batch_idx += static_cast<uint32_t>(num_batches);
    }

    const int h_tile_base = nt * 128 + lane;
    for (int m = 0; m < valid_m; ++m) {
        float* dst = v_buf + (static_cast<size_t>(pb) * kDecodeBlockM + m) * kHidden + h_tile_base;
        if (gridDim.y == 1) {
            dst[0]  = acc[m][0];
            dst[32] = acc[m][1];
            dst[64] = acc[m][2];
            dst[96] = acc[m][3];
        } else {
            atomicAdd(dst + 0,  acc[m][0]);
            atomicAdd(dst + 32, acc[m][1]);
            atomicAdd(dst + 64, acc[m][2]);
            atomicAdd(dst + 96, acc[m][3]);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 1b (Decode/Verify T <= 32, Pipelined PDL): Persistent 1D-TMA sparse down_proj
// Launched via Blackwell PDL (cudaLaunchAttributeProgrammaticStreamSerialization=1) right after
// 128-SM MegaMoE L1 so its 240 persistent CTAs run concurrently on the remaining 24 free SMs,
// consuming completed expert blocks from sparse_ready_chunks as soon as L1 finishes Wave 1.
// ---------------------------------------------------------------------------
__device__ __forceinline__ int32_t ld_acquire_gpu_s32(const int32_t* ptr) {
    int32_t v;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

template <int STAGES, int BATCH_K, int MAX_M_REG>
__global__ void ergo_sparse_down_decode_pdl_kernel(
    const uint8_t*     __restrict__ w_hbm,
    const uint8_t*     __restrict__ w_host,
    const int32_t*     __restrict__ down_slot_map,
    const uint8_t*     __restrict__ s_base,
    const uint8_t*     __restrict__ s_delta,
    const uint16_t*    __restrict__ sparse_act_idx,
    const int32_t*     __restrict__ sparse_act_cnt,
    const nv_bfloat16* __restrict__ sparse_act_val,
    const int32_t*     __restrict__ sparse_meta,
    const int32_t*     __restrict__ sparse_num_blks,
    const int32_t*     __restrict__ sparse_ready_chunks,
    const int32_t*     __restrict__ sparse_ready_chunk_tail,
    const int32_t*     __restrict__ sparse_published_blocks,
    int32_t*           __restrict__ sparse_task_cursor,
    float*             __restrict__ v_buf
) {
    constexpr int BYTES_PER_CTA = 256;
    constexpr int K_CHUNK = 64;
    __shared__ alignas(128) uint8_t smem_w[STAGES][BATCH_K][BYTES_PER_CTA];
    __shared__ alignas(8) uint64_t mbar[STAGES];
    __shared__ int32_t smem_num_blocks;
    __shared__ int32_t smem_packed;
    __shared__ int32_t smem_h_block;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) mbarrier_init(&mbar[s], 1);
        int32_t nb_raw;
        while ((nb_raw = ld_acquire_gpu_s32(sparse_num_blks)) == 0) {
            __nanosleep(64);
        }
        smem_num_blocks = (nb_raw & 0xFFFF) - 1;
    }
    __syncthreads();

    const int32_t num_blocks = smem_num_blocks;
    if (num_blocks <= 0) return;

    uint32_t total_batch_idx = 0;
    while (true) {
        if (tid == 0) {
            int32_t item = atomicAdd(sparse_task_cursor, 1);
            int32_t c_idx = item >> 4;
            smem_h_block = item & 15;
            int32_t packed = -1;
            while (true) {
                int32_t done_b = ld_acquire_gpu_s32(sparse_published_blocks) & 0xFFFF;
                int32_t c_tail = ld_acquire_gpu_s32(sparse_ready_chunk_tail);
                if (c_idx < c_tail) {
                    int32_t packed_plus1 = ld_acquire_gpu_s32(sparse_ready_chunks + c_idx);
                    if (packed_plus1 > 0) {
                        packed = packed_plus1 - 1;
                        break;
                    }
                } else if (done_b >= num_blocks) {
                    if (c_idx >= ld_acquire_gpu_s32(sparse_ready_chunk_tail)) {
                        packed = -1;
                        break;
                    }
                }
                __nanosleep(64);
            }
            smem_packed = packed;
        }
        __syncthreads();

        const int32_t packed = smem_packed;
        if (packed < 0) break;

        const int pb = packed >> 8;
        const int chunk = packed & 0xFF;
        const int h_block = smem_h_block;
        const int k_total = __ldg(sparse_act_cnt + pb);
        const int k_beg = chunk * K_CHUNK;
        if (k_beg >= k_total) continue;
        const int k_end = min(k_beg + K_CHUNK, k_total);
        const int num_k = k_end - k_beg;
        const int num_batches = (num_k + BATCH_K - 1) / BATCH_K;

        const int32_t* meta = sparse_meta + static_cast<size_t>(pb) * kMetaStride;
        const int e_id = __ldg(meta + 0);
        const int valid_m = min(__ldg(meta + 1), MAX_M_REG);
        const int32_t slot = __ldg(down_slot_map + e_id);
        const uint8_t* w_exp = (slot >= 0)
            ? (w_hbm + static_cast<size_t>(slot) * (4096ull * 4096ull))
            : (w_host + static_cast<size_t>(-(slot + 1)) * (4096ull * 4096ull));

        const int byte_off = h_block * BYTES_PER_CTA;
        const uint16_t* idx_row = sparse_act_idx + static_cast<size_t>(pb) * kIntermediate;
        const nv_bfloat16* val_row = sparse_act_val + static_cast<size_t>(pb) * kIntermediate * kDecodeBlockM;
        const int nt = h_block * 4 + warp;

        auto issue_batch = [&](int b_idx, int stage) {
            int b_start = k_beg + b_idx * BATCH_K;
            int b_cnt = min(BATCH_K, k_end - b_start);
            mbarrier_arrive_expect_tx(&mbar[stage], static_cast<uint32_t>(b_cnt * BYTES_PER_CTA));
            #pragma unroll
            for (int bk = 0; bk < BATCH_K; ++bk) {
                if (bk < b_cnt) {
                    uint32_t j = static_cast<uint32_t>(__ldg(idx_row + b_start + bk));
                    cp_async_bulk_1d(&smem_w[stage][bk][0], w_exp + static_cast<size_t>(j) * 4096ull + byte_off,
                                     BYTES_PER_CTA, &mbar[stage]);
                }
            }
        };

        int prime = min(num_batches, STAGES);
        if (tid == 0) {
            for (int p = 0; p < prime; ++p) issue_batch(p, static_cast<int>((total_batch_idx + p) % STAGES));
        }

        float acc[MAX_M_REG][4];
        #pragma unroll
        for (int m = 0; m < MAX_M_REG; ++m) {
            acc[m][0] = 0.0f; acc[m][1] = 0.0f; acc[m][2] = 0.0f; acc[m][3] = 0.0f;
        }

        int last_grp = -1;
        float s_cached[4];

        for (int b = 0; b < num_batches; ++b) {
            uint32_t g_idx = total_batch_idx + static_cast<uint32_t>(b);
            int stage = static_cast<int>(g_idx % STAGES);
            uint32_t phase = (g_idx / STAGES) & 1u;
            mbarrier_wait_parity(&mbar[stage], phase);

            int b_start = k_beg + b * BATCH_K;
            int b_cnt = min(BATCH_K, k_end - b_start);

            #pragma unroll
            for (int bk = 0; bk < BATCH_K; ++bk) {
                if (bk >= b_cnt) break;
                int ki = b_start + bk;
                uint32_t j = static_cast<uint32_t>(__ldg(idx_row + ki));
                int grp = static_cast<int>(j >> 5);
                if (grp != last_grp) {
                    last_grp = grp;
                    decode_scales_4bit_lane(s_base, s_delta, e_id, grp, nt, lane, s_cached);
                }

                const uint16_t packed_w = reinterpret_cast<const uint16_t*>(&smem_w[stage][bk][warp * 64])[lane];
                float2 f01 = __half22float2(cvt_e2m1x2_to_f16x2(packed_w & 0xFFu));
                float2 f23 = __half22float2(cvt_e2m1x2_to_f16x2(packed_w >> 8));
                float w0 = f01.x * s_cached[0];
                float w1 = f01.y * s_cached[1];
                float w2 = f23.x * s_cached[2];
                float w3 = f23.y * s_cached[3];

                const nv_bfloat16* v_ptr = val_row + static_cast<size_t>(ki) * kDecodeBlockM;
                if constexpr (MAX_M_REG == 1) {
                    float a0 = __bfloat162float(__ldg(v_ptr));
                    acc[0][0] = fmaf(a0, w0, acc[0][0]);
                    acc[0][1] = fmaf(a0, w1, acc[0][1]);
                    acc[0][2] = fmaf(a0, w2, acc[0][2]);
                    acc[0][3] = fmaf(a0, w3, acc[0][3]);
                } else {
                    if (valid_m == 1) {
                        float a0 = __bfloat162float(__ldg(v_ptr));
                        acc[0][0] = fmaf(a0, w0, acc[0][0]);
                        acc[0][1] = fmaf(a0, w1, acc[0][1]);
                        acc[0][2] = fmaf(a0, w2, acc[0][2]);
                        acc[0][3] = fmaf(a0, w3, acc[0][3]);
                    } else {
                        for (int m = 0; m < valid_m; ++m) {
                            float am = __bfloat162float(__ldg(v_ptr + m));
                            acc[m][0] = fmaf(am, w0, acc[m][0]);
                            acc[m][1] = fmaf(am, w1, acc[m][1]);
                            acc[m][2] = fmaf(am, w2, acc[m][2]);
                            acc[m][3] = fmaf(am, w3, acc[m][3]);
                        }
                    }
                }
            }

            __syncthreads();
            if (tid == 0 && b + STAGES < num_batches) {
                issue_batch(b + STAGES, stage);
            }
        }
        total_batch_idx += static_cast<uint32_t>(num_batches);

        const int h_tile_base = nt * 128 + lane;
        for (int m = 0; m < valid_m; ++m) {
            float* dst = v_buf + (static_cast<size_t>(pb) * kDecodeBlockM + m) * kHidden + h_tile_base;
            atomicAdd(dst + 0,  acc[m][0]);
            atomicAdd(dst + 32, acc[m][1]);
            atomicAdd(dst + 64, acc[m][2]);
            atomicAdd(dst + 96, acc[m][3]);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Kernel 2a (Decode/Verify): Per-(pb, m) post-expert RMSNorm + topk_weight -> slot_out[tok, slot, 8192]
// Also zeroes v_buf[pb, m, :], sparse_act_cnt[pb], and optional sparse_tile_done[pb] so ZERO cudaMemsetAsync is needed!
// ---------------------------------------------------------------------------
__global__ void ergo_decode_norm_scatter_kernel(
    float*             __restrict__ v_buf,
    int32_t*           __restrict__ sparse_act_cnt,
    int32_t*           __restrict__ sparse_tile_done,
    const int32_t*     __restrict__ sparse_meta,
    const int32_t*     __restrict__ sparse_num_blks,
    const nv_bfloat16* __restrict__ post_norm_w,
    const float*       __restrict__ topk_weights,
    nv_bfloat16*       __restrict__ slot_out,
    int num_topk,
    float eps
) {
    const int pb = blockIdx.x;
    const int num_blocks = (__ldg(sparse_num_blks) & 0xFFFF) - 1;
    if (pb >= num_blocks) return;

    const int tid = threadIdx.x;
    const int32_t* meta = sparse_meta + static_cast<size_t>(pb) * kMetaStride;
    const int e_id = __ldg(meta + 0);
    const int valid_m = __ldg(meta + 1);
    const nv_bfloat16* w_ptr = post_norm_w + static_cast<size_t>(e_id) * kHidden;

    __shared__ float smem_sq[8];

    for (int m = 0; m < valid_m; ++m) {
        const int packed_ts = __ldg(meta + 2 + m);
        const int tok = packed_ts >> 8;
        const int slot = packed_ts & 0xFF;
        const float weight = __ldg(topk_weights + tok * num_topk + slot);

        float* row = v_buf + (static_cast<size_t>(pb) * kDecodeBlockM + m) * kHidden;
        float vals[32];
        float local_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int col = (i * 256 + tid) * 4;
            float4 v4 = *reinterpret_cast<const float4*>(row + col);
            *reinterpret_cast<float4*>(row + col) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float2 a = __bfloat1622float2(__float22bfloat162_rn(make_float2(v4.x, v4.y)));
            float2 b = __bfloat1622float2(__float22bfloat162_rn(make_float2(v4.z, v4.w)));
            vals[i * 4 + 0] = a.x; vals[i * 4 + 1] = a.y;
            vals[i * 4 + 2] = b.x; vals[i * 4 + 3] = b.y;
            local_sq = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(b.x, b.x, fmaf(b.y, b.y, local_sq))));
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) local_sq += __shfl_down_sync(0xffffffffu, local_sq, off);
        if ((tid & 31) == 0) smem_sq[tid >> 5] = local_sq;
        __syncthreads();
        float total_sq = (tid < 8) ? smem_sq[tid] : 0.0f;
        if (tid < 32) {
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) total_sq += __shfl_down_sync(0xffffffffu, total_sq, off);
            if (tid == 0) smem_sq[0] = rsqrtf(total_sq / static_cast<float>(kHidden) + eps);
        }
        __syncthreads();
        const float inv_rms = smem_sq[0];

        nv_bfloat16* dst = slot_out + (static_cast<size_t>(tok) * num_topk + slot) * kHidden;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int col = (i * 256 + tid) * 4;
            uint2 w4 = __ldg(reinterpret_cast<const uint2*>(w_ptr + col));
            float2 w01 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&w4.x));
            float2 w23 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&w4.y));
            float2 n01 = __bfloat1622float2(__float22bfloat162_rn(
                make_float2(vals[i * 4 + 0] * inv_rms * w01.x, vals[i * 4 + 1] * inv_rms * w01.y)));
            float2 n23 = __bfloat1622float2(__float22bfloat162_rn(
                make_float2(vals[i * 4 + 2] * inv_rms * w23.x, vals[i * 4 + 3] * inv_rms * w23.y)));
            uint2 out4;
            *reinterpret_cast<nv_bfloat162*>(&out4.x) = __float22bfloat162_rn(make_float2(n01.x * weight, n01.y * weight));
            *reinterpret_cast<nv_bfloat162*>(&out4.y) = __float22bfloat162_rn(make_float2(n23.x * weight, n23.y * weight));
            *reinterpret_cast<uint2*>(dst + col) = out4;
        }
    }
    if (tid == 0) {
        sparse_act_cnt[pb] = 0;
        if (sparse_tile_done != nullptr) {
            sparse_tile_done[pb] = 0;
        }
    }
}

__global__ void ergo_slot_reduce_kernel(
    const nv_bfloat16* __restrict__ slot_out,
    const int64_t*     __restrict__ topk_idx,
    const nv_bfloat16* __restrict__ shared_out,
    nv_bfloat16*       __restrict__ y_out,
    int num_topk,
    int32_t*           __restrict__ sparse_ready_chunks,
    int32_t*           __restrict__ sparse_ready_chunk_tail,
    int32_t*           __restrict__ sparse_published_blocks,
    int32_t*           __restrict__ sparse_task_cursor,
    int32_t*           __restrict__ sparse_num_blocks
) {
    const int tok = blockIdx.x;
    const int col = (blockIdx.y * 256 + threadIdx.x) * 4;
    if (blockIdx.x == 0 && blockIdx.y == 0) {
        if (sparse_ready_chunks != nullptr) {
            const int c_tail = *sparse_ready_chunk_tail;
            for (int i = threadIdx.x; i < c_tail; i += blockDim.x) {
                sparse_ready_chunks[i] = 0;
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                *sparse_ready_chunk_tail = 0;
                *sparse_published_blocks = 0;
                *sparse_task_cursor = 0;
            }
        }
        if (threadIdx.x == 0 && sparse_num_blocks != nullptr) {
            *sparse_num_blocks = 0;
        }
    }
    if (col >= kHidden) return;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    const int64_t* tk_row = topk_idx + static_cast<size_t>(tok) * num_topk;
    for (int k = 0; k < num_topk; ++k) {
        if (__ldg(tk_row + k) >= 0) {
            const nv_bfloat16* src = slot_out + (static_cast<size_t>(tok) * num_topk + k) * kHidden + col;
            uint2 v4 = __ldg(reinterpret_cast<const uint2*>(src));
            float2 f01 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&v4.x));
            float2 f23 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&v4.y));
            s0 += f01.x; s1 += f01.y; s2 += f23.x; s3 += f23.y;
        }
    }
    if (shared_out != nullptr) {
        uint2 sv4 = __ldg(reinterpret_cast<const uint2*>(shared_out + static_cast<size_t>(tok) * kHidden + col));
        float2 sf01 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&sv4.x));
        float2 sf23 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&sv4.y));
        s0 += sf01.x; s1 += sf01.y; s2 += sf23.x; s3 += sf23.y;
    }
    uint2 o4;
    *reinterpret_cast<nv_bfloat162*>(&o4.x) = __float22bfloat162_rn(make_float2(s0, s1));
    *reinterpret_cast<nv_bfloat162*>(&o4.y) = __float22bfloat162_rn(make_float2(s2, s3));
    *reinterpret_cast<uint2*>(y_out + static_cast<size_t>(tok) * kHidden + col) = o4;
}

// ---------------------------------------------------------------------------
// Kernel 3 (Prefill T > 32): Zero-skipped 1D-TMA neuron-major down_proj with branchless 4-bit scales!
// ---------------------------------------------------------------------------
template <int STAGES, int BATCH_K>
__global__ void ergo_prefill_down_kernel(
    const uint8_t*     __restrict__ w_hbm,
    const uint8_t*     __restrict__ w_host,
    const int32_t*     __restrict__ down_slot_map,
    const uint8_t*     __restrict__ s_base,
    const uint8_t*     __restrict__ s_delta,
    const nv_bfloat16* __restrict__ dense_act_val,
    const int32_t*     __restrict__ sparse_meta,
    const int32_t*     __restrict__ sparse_num_blks,
    nv_bfloat16*       __restrict__ slot_out,
    float*             __restrict__ sum_sq_buf,
    int block_m,
    int num_topk
) {
    const int pb = blockIdx.z;
    const int num_blocks = (__ldg(sparse_num_blks) & 0xFFFF) - 1;
    if (pb >= num_blocks) return;

    const int32_t* meta = sparse_meta + static_cast<size_t>(pb) * kMetaStride;
    const int valid_m = __ldg(meta + 1);
    const int m_tile = blockIdx.y;
    const int m_beg = m_tile * 16;
    if (m_beg >= valid_m) return;
    const int m_cnt = min(16, valid_m - m_beg);

    constexpr int BYTES_PER_CTA = 256;
    __shared__ alignas(128) uint8_t smem_w[STAGES][BATCH_K][BYTES_PER_CTA];
    __shared__ alignas(8) uint64_t mbar[STAGES];
    __shared__ uint16_t smem_active_k[kIntermediate];
    __shared__ int smem_num_active;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h_block = blockIdx.x;

    if (tid == 0) {
        smem_num_active = 0;
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) mbarrier_init(&mbar[s], 1);
    }
    __syncthreads();

    const nv_bfloat16* act_base = dense_act_val + static_cast<size_t>(pb * block_m + m_beg) * kIntermediate;
    for (int j_base = 0; j_base < kIntermediate; j_base += 128) {
        int j = j_base + tid;
        bool act = false;
        for (int m = 0; m < m_cnt; ++m) {
            uint16_t bits = __bfloat16_as_ushort(__ldg(act_base + static_cast<size_t>(m) * kIntermediate + j));
            act = act || ((bits & 0x7FFFu) != 0u);
        }
        uint32_t mask = __ballot_sync(0xffffffffu, act);
        if (mask != 0u) {
            int base = 0;
            if (lane == 0) base = atomicAdd(&smem_num_active, __popc(mask));
            base = __shfl_sync(0xffffffffu, base, 0);
            if (act) {
                int pos = base + __popc(mask & ((1u << lane) - 1u));
                smem_active_k[pos] = static_cast<uint16_t>(j);
            }
        }
    }
    __syncthreads();

    const int num_k = smem_num_active;
    const int e_id = __ldg(meta + 0);
    const int32_t slot = __ldg(down_slot_map + e_id);
    const uint8_t* w_exp = (slot >= 0)
        ? (w_hbm + static_cast<size_t>(slot) * (4096ull * 4096ull))
        : (w_host + static_cast<size_t>(-(slot + 1)) * (4096ull * 4096ull));
    const int byte_off = h_block * BYTES_PER_CTA;
    const int nt = h_block * 4 + warp;

    const int num_batches = (num_k + BATCH_K - 1) / BATCH_K;
    auto issue_batch = [&](int b_idx, int stage) {
        int b_start = b_idx * BATCH_K;
        int b_cnt = min(BATCH_K, num_k - b_start);
        mbarrier_arrive_expect_tx(&mbar[stage], static_cast<uint32_t>(b_cnt * BYTES_PER_CTA));
        #pragma unroll
        for (int bk = 0; bk < BATCH_K; ++bk) {
            if (bk < b_cnt) {
                uint32_t j = smem_active_k[b_start + bk];
                cp_async_bulk_1d(&smem_w[stage][bk][0], w_exp + static_cast<size_t>(j) * 4096ull + byte_off,
                                 BYTES_PER_CTA, &mbar[stage]);
            }
        }
    };

    int prime = min(num_batches, STAGES);
    if (tid == 0) {
        for (int p = 0; p < prime; ++p) issue_batch(p, p);
    }

    float acc[16][4];
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        acc[m][0] = 0.0f; acc[m][1] = 0.0f; acc[m][2] = 0.0f; acc[m][3] = 0.0f;
    }

    int last_grp = -1;
    float s_cached[4];

    for (int b = 0; b < num_batches; ++b) {
        int stage = b % STAGES;
        uint32_t phase = static_cast<uint32_t>(b / STAGES) & 1u;
        mbarrier_wait_parity(&mbar[stage], phase);

        int b_start = b * BATCH_K;
        int b_cnt = min(BATCH_K, num_k - b_start);
        #pragma unroll
        for (int bk = 0; bk < BATCH_K; ++bk) {
            if (bk >= b_cnt) break;
            uint32_t j = smem_active_k[b_start + bk];
            int grp = static_cast<int>(j >> 5);
            if (grp != last_grp) {
                last_grp = grp;
                decode_scales_4bit_lane(s_base, s_delta, e_id, grp, nt, lane, s_cached);
            }
            const uint16_t packed = reinterpret_cast<const uint16_t*>(&smem_w[stage][bk][warp * 64])[lane];
            float2 f01 = __half22float2(cvt_e2m1x2_to_f16x2(packed & 0xFFu));
            float2 f23 = __half22float2(cvt_e2m1x2_to_f16x2(packed >> 8));
            float w0 = f01.x * s_cached[0];
            float w1 = f01.y * s_cached[1];
            float w2 = f23.x * s_cached[2];
            float w3 = f23.y * s_cached[3];

            for (int m = 0; m < m_cnt; ++m) {
                float am = __bfloat162float(__ldg(act_base + static_cast<size_t>(m) * kIntermediate + j));
                acc[m][0] = fmaf(am, w0, acc[m][0]);
                acc[m][1] = fmaf(am, w1, acc[m][1]);
                acc[m][2] = fmaf(am, w2, acc[m][2]);
                acc[m][3] = fmaf(am, w3, acc[m][3]);
            }
        }
        __syncthreads();
        if (tid == 0 && b + STAGES < num_batches) issue_batch(b + STAGES, stage);
    }

    const int h_tile_base = nt * 128 + lane;
    for (int m = 0; m < m_cnt; ++m) {
        const int packed_ts = __ldg(meta + 2 + m_beg + m);
        const int tok = packed_ts >> 8;
        const int tk_slot = packed_ts & 0xFF;
        nv_bfloat16* dst = slot_out + (static_cast<size_t>(tok) * num_topk + tk_slot) * kHidden + h_tile_base;
        nv_bfloat16 b0 = __float2bfloat16_rn(acc[m][0]);
        nv_bfloat16 b1 = __float2bfloat16_rn(acc[m][1]);
        nv_bfloat16 b2 = __float2bfloat16_rn(acc[m][2]);
        nv_bfloat16 b3 = __float2bfloat16_rn(acc[m][3]);
        dst[0] = b0; dst[32] = b1; dst[64] = b2; dst[96] = b3;

        float r0 = __bfloat162float(b0), r1 = __bfloat162float(b1);
        float r2 = __bfloat162float(b2), r3 = __bfloat162float(b3);
        float sq = r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
        if (lane == 0) atomicAdd(sum_sq_buf + tok * num_topk + tk_slot, sq);
    }
}

__global__ void ergo_prefill_norm_reduce_kernel(
    const nv_bfloat16* __restrict__ slot_out,
    float*             __restrict__ sum_sq_buf,
    const int64_t*     __restrict__ topk_idx,
    const float*       __restrict__ topk_weights,
    const nv_bfloat16* __restrict__ post_norm_w,
    const nv_bfloat16* __restrict__ shared_out,
    nv_bfloat16*       __restrict__ y_out,
    int32_t*           __restrict__ sparse_num_blocks,
    int num_topk,
    float eps
) {
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && sparse_num_blocks != nullptr) {
        *sparse_num_blocks = 0;
    }
    const int tok = blockIdx.x;
    const int col = (blockIdx.y * 256 + threadIdx.x) * 4;
    if (col >= kHidden) return;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    const int64_t* tk_row = topk_idx + static_cast<size_t>(tok) * num_topk;
    const float* tw_row = topk_weights + static_cast<size_t>(tok) * num_topk;
    for (int k = 0; k < num_topk; ++k) {
        int64_t e_id = __ldg(tk_row + k);
        if (e_id >= 0) {
            float sq = __ldg(sum_sq_buf + tok * num_topk + k);
            float inv_rms = rsqrtf(sq / static_cast<float>(kHidden) + eps);
            float wt = __ldg(tw_row + k);
            uint2 v4 = __ldg(reinterpret_cast<const uint2*>(
                slot_out + (static_cast<size_t>(tok) * num_topk + k) * kHidden + col));
            uint2 w4 = __ldg(reinterpret_cast<const uint2*>(
                post_norm_w + static_cast<size_t>(e_id) * kHidden + col));
            float2 vf01 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&v4.x));
            float2 vf23 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&v4.y));
            float2 wf01 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&w4.x));
            float2 wf23 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&w4.y));
            float2 n01 = __bfloat1622float2(__float22bfloat162_rn(
                make_float2(vf01.x * inv_rms * wf01.x, vf01.y * inv_rms * wf01.y)));
            float2 n23 = __bfloat1622float2(__float22bfloat162_rn(
                make_float2(vf23.x * inv_rms * wf23.x, vf23.y * inv_rms * wf23.y)));
            s0 = fmaf(n01.x, wt, s0); s1 = fmaf(n01.y, wt, s1);
            s2 = fmaf(n23.x, wt, s2); s3 = fmaf(n23.y, wt, s3);
        }
    }
    if (shared_out != nullptr) {
        uint2 sv4 = __ldg(reinterpret_cast<const uint2*>(shared_out + static_cast<size_t>(tok) * kHidden + col));
        float2 sf01 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&sv4.x));
        float2 sf23 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&sv4.y));
        s0 += sf01.x; s1 += sf01.y; s2 += sf23.x; s3 += sf23.y;
    }
    uint2 o4;
    *reinterpret_cast<nv_bfloat162*>(&o4.x) = __float22bfloat162_rn(make_float2(s0, s1));
    *reinterpret_cast<nv_bfloat162*>(&o4.y) = __float22bfloat162_rn(make_float2(s2, s3));
    *reinterpret_cast<uint2*>(y_out + static_cast<size_t>(tok) * kHidden + col) = o4;
}

__global__ void pack_down_neuron_major_kernel(
    const uint8_t* __restrict__ src,
    uint8_t*       __restrict__ dst,
    int num_experts
) {
    const int nt = blockIdx.x;
    const int j = blockIdx.y * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int e = blockIdx.z;

    const int j_byte = j >> 1;
    const int j_shift = (j & 1) << 2;

    const uint8_t* src_e = src + static_cast<size_t>(e) * (8192ull * 2048ull);
    const int h0 = nt * 128 + lane;
    uint8_t n0 = (src_e[static_cast<size_t>(h0 +  0) * 2048ull + j_byte] >> j_shift) & 0xFu;
    uint8_t n1 = (src_e[static_cast<size_t>(h0 + 32) * 2048ull + j_byte] >> j_shift) & 0xFu;
    uint8_t n2 = (src_e[static_cast<size_t>(h0 + 64) * 2048ull + j_byte] >> j_shift) & 0xFu;
    uint8_t n3 = (src_e[static_cast<size_t>(h0 + 96) * 2048ull + j_byte] >> j_shift) & 0xFu;

    uint8_t* dst_ptr = dst + static_cast<size_t>(e) * (4096ull * 4096ull)
                           + static_cast<size_t>(j) * 4096ull
                           + static_cast<size_t>(nt) * 64ull
                           + static_cast<size_t>(lane) * 2ull;
    dst_ptr[0] = static_cast<uint8_t>(n0 | (n1 << 4));
    dst_ptr[1] = static_cast<uint8_t>(n2 | (n3 << 4));
}

// Fast GPU packer: packs down_proj_scale [E, 8192, 128] U8 into:
//   s_base  [E, 128] U8 (min exponent clamped to max_exp - 15 so large exponents are 100% lossless)
//   s_delta [E, 128, 4096] U8 ([E, 128, 64 n_tiles, 32 lanes, 2 bytes], 4-bit delta per channel)
__global__ void pack_down_scales_4bit_kernel(
    const uint8_t* __restrict__ src,    // [E, 8192, 128] U8
    uint8_t*       __restrict__ s_base, // [E, 128] U8
    uint8_t*       __restrict__ s_delta // [E, 128, 4096] U8
) {
    // Grid: (128 groups, E experts), Block: 256 threads
    const int grp = blockIdx.x;
    const int e = blockIdx.y;
    const int tid = threadIdx.x;
    const uint8_t* src_e = src + static_cast<size_t>(e) * (8192ull * 128ull);

    int local_max = 0;
    int local_min = 255;
    for (int h = tid; h < kHidden; h += 256) {
        int v = static_cast<int>(src_e[static_cast<size_t>(h) * 128ull + grp]);
        if (v > local_max) local_max = v;
        if (v < local_min) local_min = v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = max(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
        local_min = min(local_min, __shfl_down_sync(0xffffffffu, local_min, off));
    }
    __shared__ int sm_max[8], sm_min[8];
    if ((tid & 31) == 0) { sm_max[tid >> 5] = local_max; sm_min[tid >> 5] = local_min; }
    __syncthreads();
    if (tid == 0) {
        int gmax = 0, gmin = 255;
        for (int i = 0; i < 8; ++i) { gmax = max(gmax, sm_max[i]); gmin = min(gmin, sm_min[i]); }
        int base = max(gmin, gmax - 15);
        sm_min[0] = base;
        s_base[static_cast<size_t>(e) * kGroups + grp] = static_cast<uint8_t>(base);
    }
    __syncthreads();
    const int base = sm_min[0];

    // Pack 64 n_tiles * 32 lanes = 2048 pairs across 256 threads (8 per thread)
    uint8_t* dst_grp = s_delta + (static_cast<size_t>(e) * kGroups + grp) * 4096ull;
    for (int idx = tid; idx < kNTiles * 32; idx += 256) {
        int nt = idx >> 5;
        int lane = idx & 31;
        int h0 = nt * 128 + lane;
        int d0 = max(0, min(15, static_cast<int>(src_e[static_cast<size_t>(h0 +  0) * 128ull + grp]) - base));
        int d1 = max(0, min(15, static_cast<int>(src_e[static_cast<size_t>(h0 + 32) * 128ull + grp]) - base));
        int d2 = max(0, min(15, static_cast<int>(src_e[static_cast<size_t>(h0 + 64) * 128ull + grp]) - base));
        int d3 = max(0, min(15, static_cast<int>(src_e[static_cast<size_t>(h0 + 96) * 128ull + grp]) - base));
        dst_grp[nt * 64 + lane * 2 + 0] = static_cast<uint8_t>(d0 | (d1 << 4));
        dst_grp[nt * 64 + lane * 2 + 1] = static_cast<uint8_t>(d2 | (d3 << 4));
    }
}

} // namespace ergo_split

void pack_down_neuron_major(torch::Tensor src, torch::Tensor dst) {
    TORCH_CHECK(src.is_cuda() && dst.is_cuda(), "pack_down_neuron_major requires CUDA tensors");
    int num_experts = static_cast<int>(src.size(0));
    auto stream = at::cuda::getCurrentCUDAStream(src.device().index()).stream();
    ergo_split::pack_down_neuron_major_kernel<<<dim3(64, 1024, num_experts), 128, 0, stream>>>(
        src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), num_experts);
}

void pack_down_scales_4bit(torch::Tensor src, torch::Tensor s_base, torch::Tensor s_delta) {
    TORCH_CHECK(src.is_cuda() && s_base.is_cuda() && s_delta.is_cuda(), "pack_down_scales_4bit requires CUDA tensors");
    int num_experts = static_cast<int>(src.size(0));
    auto stream = at::cuda::getCurrentCUDAStream(src.device().index()).stream();
    ergo_split::pack_down_scales_4bit_kernel<<<dim3(128, num_experts), 256, 0, stream>>>(
        src.data_ptr<uint8_t>(), s_base.data_ptr<uint8_t>(), s_delta.data_ptr<uint8_t>());
}

void run_sparse_down_decode(
    torch::Tensor w_hbm,
    torch::Tensor w_host,
    torch::Tensor down_slot_map,
    torch::Tensor s_base,
    torch::Tensor s_delta,
    torch::Tensor sparse_act_idx,
    torch::Tensor sparse_act_cnt,
    torch::Tensor sparse_act_val,
    torch::Tensor sparse_meta,
    torch::Tensor sparse_num_blocks,
    torch::Tensor post_norm_w,
    torch::Tensor topk_idx,
    torch::Tensor topk_weights,
    torch::Tensor v_buf,
    torch::Tensor slot_out,
    c10::optional<torch::Tensor> shared_out,
    torch::Tensor y_out,
    int64_t split_k,
    double eps
) {
    auto stream = at::cuda::getCurrentCUDAStream(y_out.device().index()).stream();
    const int max_blocks = static_cast<int>(sparse_act_cnt.size(0));
    const int num_tokens = static_cast<int>(y_out.size(0));
    const int max_m = std::min(num_tokens, 16);
    const int num_topk = static_cast<int>(topk_weights.size(1));
    const int sk = static_cast<int>(split_k);

    const int k_chunk = (sk <= 1) ? ergo_split::kIntermediate : 32;
    const int gy = (sk <= 1) ? 1 : 48;

    const uint8_t* w_hbm_ptr = w_hbm.numel() > 0 ? w_hbm.data_ptr<uint8_t>() : nullptr;
    const uint8_t* w_host_ptr = w_host.numel() > 0 ? w_host.data_ptr<uint8_t>() : nullptr;

    if (max_m <= 1) {
        ergo_split::ergo_sparse_down_decode_kernel<4, 4, 1><<<dim3(16, gy, max_blocks), 128, 0, stream>>>(
            w_hbm_ptr, w_host_ptr, down_slot_map.data_ptr<int32_t>(),
            s_base.data_ptr<uint8_t>(), s_delta.data_ptr<uint8_t>(),
            reinterpret_cast<const uint16_t*>(sparse_act_idx.data_ptr()), sparse_act_cnt.data_ptr<int32_t>(),
            reinterpret_cast<const nv_bfloat16*>(sparse_act_val.data_ptr()), sparse_meta.data_ptr<int32_t>(),
            sparse_num_blocks.data_ptr<int32_t>(), v_buf.data_ptr<float>(), k_chunk);
    } else if (max_m <= 4) {
        ergo_split::ergo_sparse_down_decode_kernel<4, 4, 4><<<dim3(16, gy, max_blocks), 128, 0, stream>>>(
            w_hbm_ptr, w_host_ptr, down_slot_map.data_ptr<int32_t>(),
            s_base.data_ptr<uint8_t>(), s_delta.data_ptr<uint8_t>(),
            reinterpret_cast<const uint16_t*>(sparse_act_idx.data_ptr()), sparse_act_cnt.data_ptr<int32_t>(),
            reinterpret_cast<const nv_bfloat16*>(sparse_act_val.data_ptr()), sparse_meta.data_ptr<int32_t>(),
            sparse_num_blocks.data_ptr<int32_t>(), v_buf.data_ptr<float>(), k_chunk);
    } else if (max_m <= 8) {
        ergo_split::ergo_sparse_down_decode_kernel<4, 4, 8><<<dim3(16, gy, max_blocks), 128, 0, stream>>>(
            w_hbm_ptr, w_host_ptr, down_slot_map.data_ptr<int32_t>(),
            s_base.data_ptr<uint8_t>(), s_delta.data_ptr<uint8_t>(),
            reinterpret_cast<const uint16_t*>(sparse_act_idx.data_ptr()), sparse_act_cnt.data_ptr<int32_t>(),
            reinterpret_cast<const nv_bfloat16*>(sparse_act_val.data_ptr()), sparse_meta.data_ptr<int32_t>(),
            sparse_num_blocks.data_ptr<int32_t>(), v_buf.data_ptr<float>(), k_chunk);
    } else {
        ergo_split::ergo_sparse_down_decode_kernel<4, 4, 16><<<dim3(16, gy, max_blocks), 128, 0, stream>>>(
            w_hbm_ptr, w_host_ptr, down_slot_map.data_ptr<int32_t>(),
            s_base.data_ptr<uint8_t>(), s_delta.data_ptr<uint8_t>(),
            reinterpret_cast<const uint16_t*>(sparse_act_idx.data_ptr()), sparse_act_cnt.data_ptr<int32_t>(),
            reinterpret_cast<const nv_bfloat16*>(sparse_act_val.data_ptr()), sparse_meta.data_ptr<int32_t>(),
            sparse_num_blocks.data_ptr<int32_t>(), v_buf.data_ptr<float>(), k_chunk);
    }

    ergo_split::ergo_decode_norm_scatter_kernel<<<dim3(max_blocks), 256, 0, stream>>>(
        v_buf.data_ptr<float>(),
        sparse_act_cnt.data_ptr<int32_t>(),
        nullptr,
        sparse_meta.data_ptr<int32_t>(),
        sparse_num_blocks.data_ptr<int32_t>(),
        reinterpret_cast<const nv_bfloat16*>(post_norm_w.data_ptr()),
        topk_weights.data_ptr<float>(),
        reinterpret_cast<nv_bfloat16*>(slot_out.data_ptr()),
        num_topk,
        static_cast<float>(eps)
    );

    const nv_bfloat16* shared_ptr = shared_out.has_value()
        ? reinterpret_cast<const nv_bfloat16*>(shared_out->data_ptr())
        : nullptr;
    ergo_split::ergo_slot_reduce_kernel<<<dim3(num_tokens, 8), 256, 0, stream>>>(
        reinterpret_cast<const nv_bfloat16*>(slot_out.data_ptr()),
        topk_idx.data_ptr<int64_t>(),
        shared_ptr,
        reinterpret_cast<nv_bfloat16*>(y_out.data_ptr()),
        num_topk,
        nullptr, nullptr, nullptr, nullptr, sparse_num_blocks.data_ptr<int32_t>()
    );
}

void run_sparse_down_decode_pdl(
    torch::Tensor w_hbm,
    torch::Tensor w_host,
    torch::Tensor down_slot_map,
    torch::Tensor s_base,
    torch::Tensor s_delta,
    torch::Tensor sparse_act_idx,
    torch::Tensor sparse_act_cnt,
    torch::Tensor sparse_act_val,
    torch::Tensor sparse_meta,
    torch::Tensor sparse_num_blocks,
    torch::Tensor sparse_tile_done,
    torch::Tensor sparse_ready_chunks,
    torch::Tensor sparse_ready_chunk_tail,
    torch::Tensor sparse_published_blocks,
    torch::Tensor sparse_task_cursor,
    torch::Tensor post_norm_w,
    torch::Tensor topk_idx,
    torch::Tensor topk_weights,
    torch::Tensor v_buf,
    torch::Tensor slot_out,
    c10::optional<torch::Tensor> shared_out,
    torch::Tensor y_out,
    int64_t persistent_ctas,
    double eps
) {
    auto stream = at::cuda::getCurrentCUDAStream(y_out.device().index()).stream();
    const int max_blocks = static_cast<int>(sparse_act_cnt.size(0));
    const int num_tokens = static_cast<int>(y_out.size(0));
    const int max_m = std::min(num_tokens, 16);
    const int num_topk = static_cast<int>(topk_weights.size(1));
    const int ctas = static_cast<int>(persistent_ctas > 0 ? persistent_ctas : 240);

    const uint8_t* w_hbm_ptr = w_hbm.numel() > 0 ? w_hbm.data_ptr<uint8_t>() : nullptr;
    const uint8_t* w_host_ptr = w_host.numel() > 0 ? w_host.data_ptr<uint8_t>() : nullptr;

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(ctas, 1, 1);
    cfg.blockDim = dim3(128, 1, 1);
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    auto launch_pdl = [&](auto kernel_fn) {
        cudaLaunchKernelEx(
            &cfg, kernel_fn,
            w_hbm_ptr, w_host_ptr, down_slot_map.data_ptr<int32_t>(),
            s_base.data_ptr<uint8_t>(), s_delta.data_ptr<uint8_t>(),
            reinterpret_cast<const uint16_t*>(sparse_act_idx.data_ptr()),
            sparse_act_cnt.data_ptr<int32_t>(),
            reinterpret_cast<const nv_bfloat16*>(sparse_act_val.data_ptr()),
            sparse_meta.data_ptr<int32_t>(),
            sparse_num_blocks.data_ptr<int32_t>(),
            sparse_ready_chunks.data_ptr<int32_t>(),
            sparse_ready_chunk_tail.data_ptr<int32_t>(),
            sparse_published_blocks.data_ptr<int32_t>(),
            sparse_task_cursor.data_ptr<int32_t>(),
            v_buf.data_ptr<float>()
        );
    };

    if (max_m <= 1) {
        launch_pdl(ergo_split::ergo_sparse_down_decode_pdl_kernel<4, 4, 1>);
    } else if (max_m <= 4) {
        launch_pdl(ergo_split::ergo_sparse_down_decode_pdl_kernel<4, 4, 4>);
    } else if (max_m <= 8) {
        launch_pdl(ergo_split::ergo_sparse_down_decode_pdl_kernel<4, 4, 8>);
    } else {
        launch_pdl(ergo_split::ergo_sparse_down_decode_pdl_kernel<4, 4, 16>);
    }

    ergo_split::ergo_decode_norm_scatter_kernel<<<dim3(max_blocks), 256, 0, stream>>>(
        v_buf.data_ptr<float>(),
        sparse_act_cnt.data_ptr<int32_t>(),
        sparse_tile_done.data_ptr<int32_t>(),
        sparse_meta.data_ptr<int32_t>(),
        sparse_num_blocks.data_ptr<int32_t>(),
        reinterpret_cast<const nv_bfloat16*>(post_norm_w.data_ptr()),
        topk_weights.data_ptr<float>(),
        reinterpret_cast<nv_bfloat16*>(slot_out.data_ptr()),
        num_topk,
        static_cast<float>(eps)
    );

    const nv_bfloat16* shared_ptr = shared_out.has_value()
        ? reinterpret_cast<const nv_bfloat16*>(shared_out->data_ptr())
        : nullptr;
    ergo_split::ergo_slot_reduce_kernel<<<dim3(num_tokens, 8), 256, 0, stream>>>(
        reinterpret_cast<const nv_bfloat16*>(slot_out.data_ptr()),
        topk_idx.data_ptr<int64_t>(),
        shared_ptr,
        reinterpret_cast<nv_bfloat16*>(y_out.data_ptr()),
        num_topk,
        sparse_ready_chunks.data_ptr<int32_t>(),
        sparse_ready_chunk_tail.data_ptr<int32_t>(),
        sparse_published_blocks.data_ptr<int32_t>(),
        sparse_task_cursor.data_ptr<int32_t>(),
        sparse_num_blocks.data_ptr<int32_t>()
    );
}

void run_prefill_down(
    torch::Tensor w_hbm,
    torch::Tensor w_host,
    torch::Tensor down_slot_map,
    torch::Tensor s_base,
    torch::Tensor s_delta,
    torch::Tensor dense_act_val,
    torch::Tensor sparse_meta,
    torch::Tensor sparse_num_blocks,
    torch::Tensor post_norm_w,
    torch::Tensor topk_idx,
    torch::Tensor topk_weights,
    torch::Tensor slot_out,
    torch::Tensor sum_sq_buf,
    c10::optional<torch::Tensor> shared_out,
    torch::Tensor y_out,
    int64_t block_m,
    double eps
) {
    auto stream = at::cuda::getCurrentCUDAStream(y_out.device().index()).stream();
    const int max_blocks = static_cast<int>(sparse_meta.size(0));
    const int num_tokens = static_cast<int>(y_out.size(0));
    const int num_topk = static_cast<int>(topk_weights.size(1));
    const int bm = static_cast<int>(block_m);
    const int m_tiles = (bm + 15) / 16;

    sum_sq_buf.zero_();
    const uint8_t* w_hbm_ptr = w_hbm.numel() > 0 ? w_hbm.data_ptr<uint8_t>() : nullptr;
    const uint8_t* w_host_ptr = w_host.numel() > 0 ? w_host.data_ptr<uint8_t>() : nullptr;

    ergo_split::ergo_prefill_down_kernel<4, 4><<<dim3(16, m_tiles, max_blocks), 128, 0, stream>>>(
        w_hbm_ptr, w_host_ptr, down_slot_map.data_ptr<int32_t>(),
        s_base.data_ptr<uint8_t>(), s_delta.data_ptr<uint8_t>(),
        reinterpret_cast<const nv_bfloat16*>(dense_act_val.data_ptr()),
        sparse_meta.data_ptr<int32_t>(), sparse_num_blocks.data_ptr<int32_t>(),
        reinterpret_cast<nv_bfloat16*>(slot_out.data_ptr()),
        sum_sq_buf.data_ptr<float>(), bm, num_topk
    );

    const nv_bfloat16* shared_ptr = shared_out.has_value()
        ? reinterpret_cast<const nv_bfloat16*>(shared_out->data_ptr())
        : nullptr;
    ergo_split::ergo_prefill_norm_reduce_kernel<<<dim3(num_tokens, 8), 256, 0, stream>>>(
        reinterpret_cast<const nv_bfloat16*>(slot_out.data_ptr()),
        sum_sq_buf.data_ptr<float>(),
        topk_idx.data_ptr<int64_t>(),
        topk_weights.data_ptr<float>(),
        reinterpret_cast<const nv_bfloat16*>(post_norm_w.data_ptr()),
        shared_ptr,
        reinterpret_cast<nv_bfloat16*>(y_out.data_ptr()),
        sparse_num_blocks.data_ptr<int32_t>(),
        num_topk,
        static_cast<float>(eps)
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pack_down_neuron_major", &pack_down_neuron_major, "Pack MXFP4 down_proj into neuron-major tile layout");
    m.def("pack_down_scales_4bit", &pack_down_scales_4bit, "Pack UE8M0 down_proj scales into branchless 4-bit delta layout");
    m.def("run_sparse_down_decode", &run_sparse_down_decode, "Sparse 1D-TMA down_proj + post-expert RMSNorm + combine (T <= 32)");
    m.def("run_sparse_down_decode_pdl", &run_sparse_down_decode_pdl, "Pipelined PDL persistent sparse 1D-TMA down_proj + post-expert RMSNorm + combine (T <= 32)");
    m.def("run_prefill_down", &run_prefill_down, "Zero-skipped 1D-TMA down_proj + post-expert RMSNorm + combine (T > 32)");
}
