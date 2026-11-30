// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

// SM103 Programmatic-Dependent-Launch (PDL) kernels for Inkling-2 dense seams:
// 1. 1-pass ResidualMix + optional Dual/Triple RMSNorm (8-CTA cluster DSMEM for M <= 64,
//    1-CTA zero-spill vectorized path for M > 64 or non-64-aligned hidden sizes).
// 2. CausalConvolution forward (with optional addend0/addend1), fused decode forward_and_commit,
//    single commit, and batched multi-layer commit (up to 192 convolutions in one PDL launch).

#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace cg = cooperative_groups;

namespace flare::sm103_inkling2_seams {
namespace {

constexpr int kMaxResidualSources = 9;
constexpr int kMaxResidualHidden = 4608;
constexpr int kMaxConvWidth = 8;
constexpr int kMaxBatchedPersistentCommits = 192;
constexpr int kMaxBatchedStatelessCommits = 96;

struct IdxPtr {
    const void* ptr;
    bool is_i64;

    __device__ __forceinline__ int64_t load(int64_t idx) const {
        return is_i64
            ? static_cast<const int64_t*>(ptr)[idx]
            : static_cast<int64_t>(static_cast<const int32_t*>(ptr)[idx]);
    }
};

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_sum_all_f32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_max_all_f32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ void unpack_u4_bf16_to_f32(uint4 u, float (&out)[8]) {
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f2 = __bfloat1622float2(b2[i]);
        out[2 * i + 0] = f2.x;
        out[2 * i + 1] = f2.y;
    }
}

__device__ __forceinline__ uint4 pack_f32_to_u4_bf16(const float (&in)[8]) {
    uint4 out;
    __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&out);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        b2[i] = __floats2bfloat162_rn(in[2 * i + 0], in[2 * i + 1]);
    }
    return out;
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// ---------------------------------------------------------------------------
// 1. 1-Pass ResidualMix + Optional Dual/Triple RMSNorm
// ---------------------------------------------------------------------------

struct ResidualSourcePtrs {
    const __nv_bfloat16* ptr[kMaxResidualSources];
    int64_t stride[kMaxResidualSources];
};

struct ResidualStreamPtrs {
    const float* queries;
    const __nv_bfloat16* norms[3];
    void* outputs[3];
};

// 8-CTA portable cluster DSMEM kernel for M <= 64 and H % 64 == 0 (H <= 4608).
// Each CTA processes H / 8 columns (576 cols = 72 uint4s for H = 4608) in 1 HBM pass.
template <int STREAMS, bool MIX_ONLY>
__global__ void __cluster_dims__(1, 8, 1) __launch_bounds__(96, 4)
sm103_residual_mix_cluster8_pdl_kernel(
    ResidualSourcePtrs srcs,
    ResidualStreamPtrs strms,
    const __nv_bfloat16* __restrict__ addend,
    int64_t add_stride,
    int num_sources,
    bool has_addend,
    int hidden,
    float eps
) {
    constexpr int kWarps = 3;
    constexpr int kMaxColsPerCta = kMaxResidualHidden / 8;  // 576
    const int m = static_cast<int>(blockIdx.x);
    const int cta_c = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int u4_per_cta = hidden >> 6;  // H / 64
    const int col = (cta_c * u4_per_cta + tid) * 8;
    const bool active = (tid < u4_per_cta);
    const float inv_h = 1.0f / static_cast<float>(hidden);

    __shared__ __align__(16) float s_vals[kMaxResidualSources * kMaxColsPerCta];
    __shared__ float s_warp[kMaxResidualSources][kWarps][1 + STREAMS];
    __shared__ float s_red_sq[kMaxResidualSources];
    __shared__ float s_red_dot[kMaxResidualSources][STREAMS];
    __shared__ float s_weights[kMaxResidualSources][STREAMS];
    __shared__ float s_mix_sq[STREAMS];
    __shared__ float s_out_rstd[STREAMS];

    pdl_wait();

    float q_reg[STREAMS][8];
    if (active) {
        #pragma unroll
        for (int k = 0; k < STREAMS; ++k) {
            const float* q_ptr = strms.queries + static_cast<int64_t>(k) * hidden + col;
            const float4 q0 = *reinterpret_cast<const float4*>(q_ptr);
            const float4 q1 = *reinterpret_cast<const float4*>(q_ptr + 4);
            q_reg[k][0] = q0.x; q_reg[k][1] = q0.y; q_reg[k][2] = q0.z; q_reg[k][3] = q0.w;
            q_reg[k][4] = q1.x; q_reg[k][5] = q1.y; q_reg[k][6] = q1.z; q_reg[k][7] = q1.w;
        }
    }

    for (int s = 0; s < num_sources; ++s) {
        float ssq = 0.0f;
        float d[STREAMS];
        #pragma unroll
        for (int k = 0; k < STREAMS; ++k) d[k] = 0.0f;

        if (active) {
            const uint4 x_u4 = *reinterpret_cast<const uint4*>(
                srcs.ptr[s] + static_cast<int64_t>(m) * srcs.stride[s] + col);
            float v[8];
            unpack_u4_bf16_to_f32(x_u4, v);
            if (has_addend && s == num_sources - 1) {
                const uint4 a_u4 = *reinterpret_cast<const uint4*>(
                    addend + static_cast<int64_t>(m) * add_stride + col);
                float a[8];
                unpack_u4_bf16_to_f32(a_u4, a);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[i] += a[i];
            }
            float* dst_s = s_vals + s * kMaxColsPerCta + tid * 8;
            *reinterpret_cast<float4*>(dst_s + 0) = make_float4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<float4*>(dst_s + 4) = make_float4(v[4], v[5], v[6], v[7]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                ssq += v[i] * v[i];
                #pragma unroll
                for (int k = 0; k < STREAMS; ++k) {
                    d[k] += v[i] * q_reg[k][i];
                }
            }
        }

        const float w_sq = warp_sum_f32(ssq);
        float w_d[STREAMS];
        #pragma unroll
        for (int k = 0; k < STREAMS; ++k) w_d[k] = warp_sum_f32(d[k]);
        if (lane == 0) {
            s_warp[s][warp][0] = w_sq;
            #pragma unroll
            for (int k = 0; k < STREAMS; ++k) s_warp[s][warp][1 + k] = w_d[k];
        }
    }
    __syncthreads();

    if (tid < num_sources) {
        float c_sq = 0.0f;
        float c_d[STREAMS];
        #pragma unroll
        for (int k = 0; k < STREAMS; ++k) c_d[k] = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            c_sq += s_warp[tid][w][0];
            #pragma unroll
            for (int k = 0; k < STREAMS; ++k) c_d[k] += s_warp[tid][w][1 + k];
        }
        s_red_sq[tid] = c_sq;
        #pragma unroll
        for (int k = 0; k < STREAMS; ++k) s_red_dot[tid][k] = c_d[k];
    }

    cg::cluster_group cluster = cg::this_cluster();
    cluster.sync();

    if (warp == 0) {
        const bool is_src = (lane < num_sources);
        float inv_s = 0.0f;
        if (is_src) {
            float total_sq = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                total_sq += cluster.map_shared_rank(s_red_sq, r)[lane];
            }
            inv_s = rsqrtf(total_sq * inv_h + eps);
        }
        #pragma unroll
        for (int k = 0; k < STREAMS; ++k) {
            float score = -INFINITY;
            if (is_src) {
                float total_dot = 0.0f;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float* peer_dot = cluster.map_shared_rank(&s_red_dot[0][0], r);
                    total_dot += peer_dot[lane * STREAMS + k];
                }
                score = total_dot * inv_s;
            }
            const float max_sc = warp_max_all_f32(score);
            const float p = is_src ? expf(score - max_sc) : 0.0f;
            const float sum_p = warp_sum_all_f32(p);
            if (is_src) {
                s_weights[lane][k] = (p / sum_p) * inv_s;
            }
        }
    }
    __syncthreads();

    float mix_reg[STREAMS][8];
    #pragma unroll
    for (int k = 0; k < STREAMS; ++k) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) mix_reg[k][i] = 0.0f;
    }

    if (active) {
        for (int s = 0; s < num_sources; ++s) {
            const float* src_s = s_vals + s * kMaxColsPerCta + tid * 8;
            const float4 v0 = *reinterpret_cast<const float4*>(src_s + 0);
            const float4 v1 = *reinterpret_cast<const float4*>(src_s + 4);
            #pragma unroll
            for (int k = 0; k < STREAMS; ++k) {
                const float w = s_weights[s][k];
                mix_reg[k][0] += w * v0.x; mix_reg[k][1] += w * v0.y;
                mix_reg[k][2] += w * v0.z; mix_reg[k][3] += w * v0.w;
                mix_reg[k][4] += w * v1.x; mix_reg[k][5] += w * v1.y;
                mix_reg[k][6] += w * v1.z; mix_reg[k][7] += w * v1.w;
            }
        }
    }

    if constexpr (MIX_ONLY) {
        if (active) {
            #pragma unroll
            for (int k = 0; k < STREAMS; ++k) {
                float* out_k = static_cast<float*>(strms.outputs[k]) + static_cast<int64_t>(m) * hidden + col;
                *reinterpret_cast<float4*>(out_k + 0) = make_float4(
                    mix_reg[k][0], mix_reg[k][1], mix_reg[k][2], mix_reg[k][3]);
                *reinterpret_cast<float4*>(out_k + 4) = make_float4(
                    mix_reg[k][4], mix_reg[k][5], mix_reg[k][6], mix_reg[k][7]);
            }
        }
        cluster.sync();
    } else {
        #pragma unroll
        for (int k = 0; k < STREAMS; ++k) {
            float msq = 0.0f;
            if (active) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) msq += mix_reg[k][i] * mix_reg[k][i];
            }
            const float w_msq = warp_sum_f32(msq);
            if (lane == 0) s_warp[0][warp][k] = w_msq;
        }
        __syncthreads();

        if (tid < STREAMS) {
            float c_msq = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWarps; ++w) c_msq += s_warp[0][w][tid];
            s_mix_sq[tid] = c_msq;
        }
        cluster.sync();

        if (tid < STREAMS) {
            float total_msq = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                total_msq += cluster.map_shared_rank(s_mix_sq, r)[tid];
            }
            s_out_rstd[tid] = rsqrtf(total_msq * inv_h + eps);
        }
        __syncthreads();

        if (active) {
            #pragma unroll
            for (int k = 0; k < STREAMS; ++k) {
                const float rstd = s_out_rstd[k];
                const uint4 g_u4 = *reinterpret_cast<const uint4*>(strms.norms[k] + col);
                float g[8];
                unpack_u4_bf16_to_f32(g_u4, g);
                float out_f[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    out_f[i] = mix_reg[k][i] * rstd * g[i];
                }
                __nv_bfloat16* out_k = static_cast<__nv_bfloat16*>(strms.outputs[k])
                                       + static_cast<int64_t>(m) * hidden + col;
                *reinterpret_cast<uint4*>(out_k) = pack_f32_to_u4_bf16(out_f);
            }
        }
        cluster.sync();
    }

    pdl_launch_dependents();
}

// 1-CTA per token online-softmax kernel for M > 64 or H % 64 != 0 (H % 8 == 0, H <= 4608).
// Each thread holds 1 uint4 (8 elements), yielding zero column loops and zero local spills.
template <int THREADS, int STREAMS, bool MIX_ONLY>
__global__ void __launch_bounds__(THREADS, 1)
sm103_residual_mix_1cta_pdl_kernel(
    ResidualSourcePtrs srcs,
    ResidualStreamPtrs strms,
    const __nv_bfloat16* __restrict__ addend,
    int64_t add_stride,
    int num_sources,
    bool has_addend,
    int hidden,
    float eps
) {
    constexpr int kWarps = THREADS / 32;
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col = tid * 8;
    const bool active = (col < hidden);
    const float inv_h = 1.0f / static_cast<float>(hidden);

    __shared__ float s_warp_sq[kWarps];
    __shared__ float s_warp_d[kWarps][STREAMS];
    __shared__ float s_max[STREAMS];
    __shared__ float s_den[STREAMS];
    __shared__ float s_rescale[STREAMS];
    __shared__ float s_weight[STREAMS];
    __shared__ float s_out_rstd[STREAMS];

    pdl_wait();

    float q_reg[STREAMS][8];
    float mix_reg[STREAMS][8];
    #pragma unroll
    for (int k = 0; k < STREAMS; ++k) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) mix_reg[k][i] = 0.0f;
    }

    if (active) {
        #pragma unroll
        for (int k = 0; k < STREAMS; ++k) {
            const float* q_ptr = strms.queries + static_cast<int64_t>(k) * hidden + col;
            const float4 q0 = *reinterpret_cast<const float4*>(q_ptr);
            const float4 q1 = *reinterpret_cast<const float4*>(q_ptr + 4);
            q_reg[k][0] = q0.x; q_reg[k][1] = q0.y; q_reg[k][2] = q0.z; q_reg[k][3] = q0.w;
            q_reg[k][4] = q1.x; q_reg[k][5] = q1.y; q_reg[k][6] = q1.z; q_reg[k][7] = q1.w;
        }
    }

    for (int s = 0; s < num_sources; ++s) {
        float v[8];
        float ssq = 0.0f;
        float d[STREAMS];
        #pragma unroll
        for (int k = 0; k < STREAMS; ++k) d[k] = 0.0f;

        if (active) {
            const uint4 x_u4 = *reinterpret_cast<const uint4*>(
                srcs.ptr[s] + static_cast<int64_t>(m) * srcs.stride[s] + col);
            unpack_u4_bf16_to_f32(x_u4, v);
            if (has_addend && s == num_sources - 1) {
                const uint4 a_u4 = *reinterpret_cast<const uint4*>(
                    addend + static_cast<int64_t>(m) * add_stride + col);
                float a[8];
                unpack_u4_bf16_to_f32(a_u4, a);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[i] += a[i];
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                ssq += v[i] * v[i];
                #pragma unroll
                for (int k = 0; k < STREAMS; ++k) d[k] += v[i] * q_reg[k][i];
            }
        }

        const float w_sq = warp_sum_f32(ssq);
        float w_d[STREAMS];
        #pragma unroll
        for (int k = 0; k < STREAMS; ++k) w_d[k] = warp_sum_f32(d[k]);
        if (lane == 0) {
            s_warp_sq[warp] = w_sq;
            #pragma unroll
            for (int k = 0; k < STREAMS; ++k) s_warp_d[warp][k] = w_d[k];
        }
        __syncthreads();

        if (tid == 0) {
            float total_sq = 0.0f;
            float total_d[STREAMS];
            #pragma unroll
            for (int k = 0; k < STREAMS; ++k) total_d[k] = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                total_sq += s_warp_sq[w];
                #pragma unroll
                for (int k = 0; k < STREAMS; ++k) total_d[k] += s_warp_d[w][k];
            }
            const float inv_s = rsqrtf(total_sq * inv_h + eps);
            #pragma unroll
            for (int k = 0; k < STREAMS; ++k) {
                const float score = total_d[k] * inv_s;
                if (s == 0) {
                    s_max[k] = score;
                    s_den[k] = 1.0f;
                    s_rescale[k] = 0.0f;
                    s_weight[k] = inv_s;
                } else {
                    const float prev_max = s_max[k];
                    const float peak = fmaxf(prev_max, score);
                    const float rescale = expf(prev_max - peak);
                    const float prob = expf(score - peak);
                    s_max[k] = peak;
                    s_den[k] = s_den[k] * rescale + prob;
                    s_rescale[k] = rescale;
                    s_weight[k] = prob * inv_s;
                }
            }
        }
        __syncthreads();

        if (active) {
            if (s == 0) {
                #pragma unroll
                for (int k = 0; k < STREAMS; ++k) {
                    const float w = s_weight[k];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) mix_reg[k][i] = v[i] * w;
                }
            } else {
                #pragma unroll
                for (int k = 0; k < STREAMS; ++k) {
                    const float r = s_rescale[k];
                    const float w = s_weight[k];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) mix_reg[k][i] = mix_reg[k][i] * r + v[i] * w;
                }
            }
        }
    }

    if constexpr (MIX_ONLY) {
        if (active) {
            #pragma unroll
            for (int k = 0; k < STREAMS; ++k) {
                const float inv_den = 1.0f / s_den[k];
                float* out_k = static_cast<float*>(strms.outputs[k]) + static_cast<int64_t>(m) * hidden + col;
                *reinterpret_cast<float4*>(out_k + 0) = make_float4(
                    mix_reg[k][0] * inv_den, mix_reg[k][1] * inv_den,
                    mix_reg[k][2] * inv_den, mix_reg[k][3] * inv_den);
                *reinterpret_cast<float4*>(out_k + 4) = make_float4(
                    mix_reg[k][4] * inv_den, mix_reg[k][5] * inv_den,
                    mix_reg[k][6] * inv_den, mix_reg[k][7] * inv_den);
            }
        }
    } else {
        #pragma unroll
        for (int k = 0; k < STREAMS; ++k) {
            const float inv_den = 1.0f / s_den[k];
            float msq = 0.0f;
            if (active) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    mix_reg[k][i] *= inv_den;
                    msq += mix_reg[k][i] * mix_reg[k][i];
                }
            }
            const float w_msq = warp_sum_f32(msq);
            if (lane == 0) s_warp_d[warp][k] = w_msq;
        }
        __syncthreads();

        if (tid < STREAMS) {
            float total_msq = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWarps; ++w) total_msq += s_warp_d[w][tid];
            s_out_rstd[tid] = rsqrtf(total_msq * inv_h + eps);
        }
        __syncthreads();

        if (active) {
            #pragma unroll
            for (int k = 0; k < STREAMS; ++k) {
                const float rstd = s_out_rstd[k];
                const uint4 g_u4 = *reinterpret_cast<const uint4*>(strms.norms[k] + col);
                float g[8];
                unpack_u4_bf16_to_f32(g_u4, g);
                float out_f[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) out_f[i] = mix_reg[k][i] * rstd * g[i];
                __nv_bfloat16* out_k = static_cast<__nv_bfloat16*>(strms.outputs[k])
                                       + static_cast<int64_t>(m) * hidden + col;
                *reinterpret_cast<uint4*>(out_k) = pack_f32_to_u4_bf16(out_f);
            }
        }
    }

    pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// 2. CausalConvolution PDL Kernels (Forward, Decode Forward+Commit, Commit, Batched Commit)
// ---------------------------------------------------------------------------

template <bool HAS_ADD0, bool HAS_ADD1>
__device__ __forceinline__ void write_conv_output_u4(
    __nv_bfloat16* __restrict__ Y,
    const __nv_bfloat16* __restrict__ Add0,
    const __nv_bfloat16* __restrict__ Add1,
    int64_t row_idx,
    int ch,
    int channels,
    const uint4& conv_u4
) {
    const int64_t off = row_idx * channels + ch;
    if constexpr (!HAS_ADD0) {
        *reinterpret_cast<uint4*>(Y + off) = conv_u4;
    } else {
        float c[8];
        float a0[8];
        unpack_u4_bf16_to_f32(conv_u4, c);
        unpack_u4_bf16_to_f32(*reinterpret_cast<const uint4*>(Add0 + off), a0);
        if constexpr (HAS_ADD1) {
            float a1[8];
            unpack_u4_bf16_to_f32(*reinterpret_cast<const uint4*>(Add1 + off), a1);
            float out_f[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                out_f[i] = __fadd_rn(__fadd_rn(a0[i], a1[i]), c[i]);
            }
            *reinterpret_cast<uint4*>(Y + off) = pack_f32_to_u4_bf16(out_f);
        } else {
            float out_f[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                out_f[i] = __fadd_rn(a0[i], c[i]);
            }
            *reinterpret_cast<uint4*>(Y + off) = pack_f32_to_u4_bf16(out_f);
        }
    }
}

template <bool DYNAMIC, bool WEIGHT_BF16, bool HAS_ADD0, bool HAS_ADD1>
__global__ void __launch_bounds__(128, 4)
sm103_causal_conv_forward_pdl_kernel(
    const __nv_bfloat16* __restrict__ X,
    const void* __restrict__ Weight,
    const __nv_bfloat16* __restrict__ Dynamic,
    const __nv_bfloat16* __restrict__ History,
    IdxPtr Requests,
    IdxPtr Positions,
    IdxPtr QueryStarts,
    IdxPtr Slots,
    __nv_bfloat16* __restrict__ Y,
    __nv_bfloat16* __restrict__ Previous,
    const __nv_bfloat16* __restrict__ Add0,
    const __nv_bfloat16* __restrict__ Add1,
    int tokens,
    int seqs,
    int channels,
    int width,
    int64_t xs,
    int64_t ws0,
    int64_t ws1,
    int64_t ds0,
    int64_t ds1,
    int64_t ds2,
    int64_t hs0,
    int64_t hs1,
    int group,
    float scale
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int ch = (static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) * 8;
    const bool col_live = (ch < channels);

    pdl_wait();

    if (col_live) {
        if (row < seqs) {
            const int64_t slot = Slots.load(row);
            for (int lag = 0; lag < width - 1; ++lag) {
                const uint4 val = (slot >= 0)
                    ? *reinterpret_cast<const uint4*>(History + slot * hs0 + static_cast<int64_t>(lag) * hs1 + ch)
                    : uint4{0u, 0u, 0u, 0u};
                *reinterpret_cast<uint4*>(
                    Previous + (row * (width - 1) + lag) * channels + ch) = val;
            }
        }

        if (row < tokens) {
            const int64_t request = Requests.load(row);
            const int64_t position = Positions.load(row);
            const bool live = (position >= 0) && (request >= 0) && (request < seqs);
            uint4 conv_u4 = {0u, 0u, 0u, 0u};
            if (live) {
                const int64_t begin = QueryStarts.load(request);
                const int64_t slot = Slots.load(request);
                float cur[8];
                unpack_u4_bf16_to_f32(*reinterpret_cast<const uint4*>(X + row * xs + ch), cur);
                float total[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) total[i] = 0.0f;

                const int head = DYNAMIC ? (ch / group) : 0;
                for (int tap = 0; tap < width; ++tap) {
                    const int lag = DYNAMIC ? tap : (width - 1 - tap);
                    const int64_t relative = row - begin - lag;
                    const bool from_batch = (relative >= 0);
                    const bool valid = (position - lag >= 0);
                    float val[8];
                    if (valid) {
                        const uint4 src_u4 = from_batch
                            ? *reinterpret_cast<const uint4*>(X + (row - lag) * xs + ch)
                            : ((slot >= 0)
                                ? *reinterpret_cast<const uint4*>(
                                      History + slot * hs0 + static_cast<int64_t>(width - 1 + relative) * hs1 + ch)
                                : uint4{0u, 0u, 0u, 0u});
                        unpack_u4_bf16_to_f32(src_u4, val);
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) val[i] = 0.0f;
                    }

                    const float delta = DYNAMIC
                        ? __bfloat162float(Dynamic[row * ds0 + static_cast<int64_t>(head) * ds1 + tap * ds2])
                        : 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int64_t w_off = DYNAMIC
                            ? (static_cast<int64_t>(tap) * ws0 + static_cast<int64_t>(ch + i) * ws1)
                            : (static_cast<int64_t>(ch + i) * ws0 + static_cast<int64_t>(tap) * ws1);
                        float w = WEIGHT_BF16
                            ? __bfloat162float(static_cast<const __nv_bfloat16*>(Weight)[w_off])
                            : static_cast<const float*>(Weight)[w_off];
                        if constexpr (DYNAMIC) {
                            w = __fadd_rn(w, delta);
                        }
                        const float prod = __fmul_rn(val[i], w);
                        total[i] = (tap == 0) ? prod : __fadd_rn(total[i], prod);
                    }
                }
                float res[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    res[i] = __fmul_rn(__fadd_rn(total[i], cur[i]), scale);
                }
                conv_u4 = pack_f32_to_u4_bf16(res);
            }
            write_conv_output_u4<HAS_ADD0, HAS_ADD1>(Y, Add0, Add1, row, ch, channels, conv_u4);
        }
    }

    pdl_launch_dependents();
}

template <bool DYNAMIC, bool WEIGHT_BF16, bool HAS_ADD0, bool HAS_ADD1, int FIXED_WIDTH>
__global__ void __launch_bounds__(128, 4)
sm103_causal_conv_forward_commit_decode_pdl_kernel(
    const __nv_bfloat16* __restrict__ X,
    const void* __restrict__ Weight,
    const __nv_bfloat16* __restrict__ Dynamic,
    __nv_bfloat16* __restrict__ History,
    IdxPtr Starts,
    IdxPtr QueryStarts,
    IdxPtr Slots,
    IdxPtr Lengths,
    __nv_bfloat16* __restrict__ Y,
    const __nv_bfloat16* __restrict__ Add0,
    const __nv_bfloat16* __restrict__ Add1,
    int tokens,
    int seqs,
    int channels,
    int width_arg,
    int64_t xs,
    int64_t ws0,
    int64_t ws1,
    int64_t ds0,
    int64_t ds1,
    int64_t ds2,
    int64_t hs0,
    int64_t hs1,
    int group,
    float scale
) {
    const int width = (FIXED_WIDTH > 0) ? FIXED_WIDTH : width_arg;
    const int64_t req = static_cast<int64_t>(blockIdx.x);
    const int ch = (static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) * 8;
    const bool col_live = (ch < channels);

    pdl_wait();

    if (col_live) {
        const uint4 zero_u4 = {0u, 0u, 0u, 0u};
        const int64_t total_live = QueryStarts.load(seqs);
        if (req >= total_live && req < tokens) {
            write_conv_output_u4<HAS_ADD0, HAS_ADD1>(Y, Add0, Add1, req, ch, channels, zero_u4);
        }

        const int64_t length = Lengths.load(req);
        const int64_t slot = Slots.load(req);
        const bool live = (length > 0) && (slot >= 0);
        if (live) {
            const int64_t start = Starts.load(req);
            const int64_t tok = QueryStarts.load(req);
            const uint4 cur_u4 = *reinterpret_cast<const uint4*>(X + tok * xs + ch);
            float cur[8];
            unpack_u4_bf16_to_f32(cur_u4, cur);

            __nv_bfloat16* h_base = History + slot * hs0 + ch;
            uint4 h0 = zero_u4, h1 = zero_u4, h2 = zero_u4, h3 = zero_u4, h4 = zero_u4, h5 = zero_u4, h6 = zero_u4;
            if constexpr (FIXED_WIDTH == 4) {
                h0 = *reinterpret_cast<const uint4*>(h_base + 0 * hs1);
                h1 = *reinterpret_cast<const uint4*>(h_base + 1 * hs1);
                h2 = *reinterpret_cast<const uint4*>(h_base + 2 * hs1);
            } else {
                if (width - 1 > 0) h0 = *reinterpret_cast<const uint4*>(h_base + 0 * hs1);
                if (width - 1 > 1) h1 = *reinterpret_cast<const uint4*>(h_base + 1 * hs1);
                if (width - 1 > 2) h2 = *reinterpret_cast<const uint4*>(h_base + 2 * hs1);
                if (width - 1 > 3) h3 = *reinterpret_cast<const uint4*>(h_base + 3 * hs1);
                if (width - 1 > 4) h4 = *reinterpret_cast<const uint4*>(h_base + 4 * hs1);
                if (width - 1 > 5) h5 = *reinterpret_cast<const uint4*>(h_base + 5 * hs1);
                if (width - 1 > 6) h6 = *reinterpret_cast<const uint4*>(h_base + 6 * hs1);
            }

            auto select_h = [&](int idx) -> uint4 {
                switch (idx) {
                    case 0: return h0;
                    case 1: return h1;
                    case 2: return h2;
                    case 3: return h3;
                    case 4: return h4;
                    case 5: return h5;
                    default: return h6;
                }
            };

            float total[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) total[i] = 0.0f;

            const int head = DYNAMIC ? (ch / group) : 0;
            const int tap_limit = (FIXED_WIDTH > 0) ? FIXED_WIDTH : width;
            for (int tap = 0; tap < tap_limit; ++tap) {
                const int lag = DYNAMIC ? tap : (width - 1 - tap);
                const bool valid = (start - lag) >= 0;
                float val[8];
                if (valid) {
                    if (lag == 0) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) val[i] = cur[i];
                    } else {
                        unpack_u4_bf16_to_f32(select_h(width - 1 - lag), val);
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) val[i] = 0.0f;
                }

                const float delta = DYNAMIC
                    ? __bfloat162float(Dynamic[tok * ds0 + static_cast<int64_t>(head) * ds1 + tap * ds2])
                    : 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int64_t w_off = DYNAMIC
                        ? (static_cast<int64_t>(tap) * ws0 + static_cast<int64_t>(ch + i) * ws1)
                        : (static_cast<int64_t>(ch + i) * ws0 + static_cast<int64_t>(tap) * ws1);
                    float w = WEIGHT_BF16
                        ? __bfloat162float(static_cast<const __nv_bfloat16*>(Weight)[w_off])
                        : static_cast<const float*>(Weight)[w_off];
                    if constexpr (DYNAMIC) {
                        w = __fadd_rn(w, delta);
                    }
                    const float prod = __fmul_rn(val[i], w);
                    total[i] = (tap == 0) ? prod : __fadd_rn(total[i], prod);
                }
            }
            float res[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                res[i] = __fmul_rn(__fadd_rn(total[i], cur[i]), scale);
            }
            const uint4 conv_u4 = pack_f32_to_u4_bf16(res);
            write_conv_output_u4<HAS_ADD0, HAS_ADD1>(Y, Add0, Add1, tok, ch, channels, conv_u4);

            if constexpr (FIXED_WIDTH == 4) {
                *reinterpret_cast<uint4*>(h_base + 0 * hs1) = (start - 2 >= 0) ? h1 : zero_u4;
                *reinterpret_cast<uint4*>(h_base + 1 * hs1) = (start - 1 >= 0) ? h2 : zero_u4;
                *reinterpret_cast<uint4*>(h_base + 2 * hs1) = (start >= 0) ? cur_u4 : zero_u4;
            } else {
                for (int lag = 0; lag < width - 2; ++lag) {
                    const uint4 out_h = (start - (width - 2 - lag) >= 0) ? select_h(lag + 1) : zero_u4;
                    *reinterpret_cast<uint4*>(h_base + static_cast<int64_t>(lag) * hs1) = out_h;
                }
                *reinterpret_cast<uint4*>(h_base + static_cast<int64_t>(width - 2) * hs1) =
                    (start >= 0) ? cur_u4 : zero_u4;
            }
        } else if (length > 0) {
            const int64_t tok = QueryStarts.load(req);
            if (tok < tokens) {
                write_conv_output_u4<HAS_ADD0, HAS_ADD1>(Y, Add0, Add1, tok, ch, channels, zero_u4);
            }
        }
    }

    pdl_launch_dependents();
}

__global__ void __launch_bounds__(128, 4)
sm103_causal_conv_commit_pdl_kernel(
    const __nv_bfloat16* __restrict__ Previous,
    const __nv_bfloat16* __restrict__ X,
    IdxPtr Starts,
    IdxPtr QueryStarts,
    IdxPtr Slots,
    IdxPtr Counts,
    __nv_bfloat16* __restrict__ History,
    int tokens,
    int channels,
    int length,
    int64_t xs,
    int64_t hs0,
    int64_t hs1
) {
    const int64_t req = static_cast<int64_t>(blockIdx.x);
    const int ch = (static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) * 8;

    pdl_wait();

    if (ch < channels) {
        const int64_t count = Counts.load(req);
        const int64_t slot = Slots.load(req);
        if (count > 0 && slot >= 0) {
            const int64_t start = Starts.load(req);
            const int64_t begin = QueryStarts.load(req);
            const uint4 zero_u4 = {0u, 0u, 0u, 0u};
            for (int lag = 0; lag < length; ++lag) {
                const int64_t relative = count - length + lag;
                const int64_t token = begin + relative;
                const bool from_batch = (relative >= 0);
                uint4 out_u4 = zero_u4;
                if (start + relative >= 0) {
                    if (from_batch) {
                        if (token < tokens) {
                            out_u4 = *reinterpret_cast<const uint4*>(X + token * xs + ch);
                        }
                    } else {
                        out_u4 = *reinterpret_cast<const uint4*>(
                            Previous + (req * length + length + relative) * channels + ch);
                    }
                }
                *reinterpret_cast<uint4*>(
                    History + slot * hs0 + static_cast<int64_t>(lag) * hs1 + ch) = out_u4;
            }
        }
    }

    pdl_launch_dependents();
}

struct BatchedCommitStaticDesc {
    uint64_t history_ptr;
    uint32_t channels;
    uint32_t hs0;
    uint32_t hs1;
    uint32_t _pad;
};

struct BatchedCommitDynamicArgs {
    uint64_t prev_ptrs[kMaxBatchedPersistentCommits];
    uint64_t x_ptrs[kMaxBatchedPersistentCommits];
    uint32_t x_strides[kMaxBatchedPersistentCommits];
};

static_assert(sizeof(BatchedCommitDynamicArgs) == 3840, "BatchedCommitDynamicArgs must fit 4KB param limit");

__global__ void __launch_bounds__(256, 4)
sm103_causal_conv_batched_commit_pdl_kernel(
    const BatchedCommitStaticDesc* __restrict__ static_descs,
    BatchedCommitDynamicArgs args,
    IdxPtr Starts,
    IdxPtr QueryStarts,
    IdxPtr Slots,
    IdxPtr Counts,
    int tokens,
    int length,
    int num_items
) {
    const int item_idx = static_cast<int>(blockIdx.x);
    const int64_t req = static_cast<int64_t>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ int64_t s_count, s_slot, s_start, s_begin;

    pdl_wait();

    if (item_idx < num_items) {
        if (tid == 0) {
            s_count = Counts.load(req);
            s_slot = Slots.load(req);
            if (s_count > 0 && s_slot >= 0) {
                s_start = Starts.load(req);
                s_begin = QueryStarts.load(req);
            }
        }
        __syncthreads();

        const int64_t count = s_count;
        const int64_t slot = s_slot;
        if (count > 0 && slot >= 0) {
            const int64_t start = s_start;
            const int64_t begin = s_begin;
            const BatchedCommitStaticDesc desc = static_descs[item_idx];
            const __nv_bfloat16* Previous = reinterpret_cast<const __nv_bfloat16*>(args.prev_ptrs[item_idx]);
            const __nv_bfloat16* X = reinterpret_cast<const __nv_bfloat16*>(args.x_ptrs[item_idx]);
            __nv_bfloat16* History = reinterpret_cast<__nv_bfloat16*>(desc.history_ptr);
            const int64_t channels = static_cast<int64_t>(desc.channels);
            const int64_t hs0 = static_cast<int64_t>(desc.hs0);
            const int64_t hs1 = static_cast<int64_t>(desc.hs1);
            const int64_t xs = static_cast<int64_t>(args.x_strides[item_idx]);
            const int u4_count = static_cast<int>(desc.channels >> 3);
            const uint4 zero_u4 = {0u, 0u, 0u, 0u};

            for (int lag = 0; lag < length; ++lag) {
                const int64_t relative = count - length + lag;
                const int64_t token = begin + relative;
                const bool valid_pos = (start + relative >= 0);
                const bool from_batch = (relative >= 0);
                const bool live_batch = valid_pos && from_batch && (token < tokens);
                const bool live_prev = valid_pos && !from_batch;
                const __nv_bfloat16* src_row = live_batch
                    ? (X + token * xs)
                    : (live_prev ? (Previous + (req * length + length + relative) * channels) : nullptr);
                __nv_bfloat16* dst_row = History + slot * hs0 + static_cast<int64_t>(lag) * hs1;

                for (int u4_idx = tid; u4_idx < u4_count; u4_idx += 256) {
                    const uint4 out_u4 = (src_row != nullptr)
                        ? reinterpret_cast<const uint4*>(src_row)[u4_idx]
                        : zero_u4;
                    reinterpret_cast<uint4*>(dst_row)[u4_idx] = out_u4;
                }
            }
        }
    }

    pdl_launch_dependents();
}

struct StatelessCommitEntry {
    uint64_t prev_ptr;
    uint64_t x_ptr;
    uint64_t history_ptr;
    uint32_t channels;
    uint32_t x_stride;
    uint32_t hs0;
    uint32_t hs1;
};

struct BatchedCommitStatelessArgs {
    StatelessCommitEntry entries[kMaxBatchedStatelessCommits];
};

static_assert(sizeof(BatchedCommitStatelessArgs) == 3840, "BatchedCommitStatelessArgs must fit 4KB param limit");

__global__ void __launch_bounds__(256, 4)
sm103_causal_conv_batched_commit_stateless_pdl_kernel(
    BatchedCommitStatelessArgs args,
    IdxPtr Starts,
    IdxPtr QueryStarts,
    IdxPtr Slots,
    IdxPtr Counts,
    int tokens,
    int length,
    int num_items
) {
    const int item_idx = static_cast<int>(blockIdx.x);
    const int64_t req = static_cast<int64_t>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ int64_t s_count, s_slot, s_start, s_begin;

    pdl_wait();

    if (item_idx < num_items) {
        if (tid == 0) {
            s_count = Counts.load(req);
            s_slot = Slots.load(req);
            if (s_count > 0 && s_slot >= 0) {
                s_start = Starts.load(req);
                s_begin = QueryStarts.load(req);
            }
        }
        __syncthreads();

        const int64_t count = s_count;
        const int64_t slot = s_slot;
        if (count > 0 && slot >= 0) {
            const int64_t start = s_start;
            const int64_t begin = s_begin;
            const StatelessCommitEntry e = args.entries[item_idx];
            const __nv_bfloat16* Previous = reinterpret_cast<const __nv_bfloat16*>(e.prev_ptr);
            const __nv_bfloat16* X = reinterpret_cast<const __nv_bfloat16*>(e.x_ptr);
            __nv_bfloat16* History = reinterpret_cast<__nv_bfloat16*>(e.history_ptr);
            const int64_t channels = static_cast<int64_t>(e.channels);
            const int64_t hs0 = static_cast<int64_t>(e.hs0);
            const int64_t hs1 = static_cast<int64_t>(e.hs1);
            const int64_t xs = static_cast<int64_t>(e.x_stride);
            const int u4_count = static_cast<int>(e.channels >> 3);
            const uint4 zero_u4 = {0u, 0u, 0u, 0u};

            for (int lag = 0; lag < length; ++lag) {
                const int64_t relative = count - length + lag;
                const int64_t token = begin + relative;
                const bool valid_pos = (start + relative >= 0);
                const bool from_batch = (relative >= 0);
                const bool live_batch = valid_pos && from_batch && (token < tokens);
                const bool live_prev = valid_pos && !from_batch;
                const __nv_bfloat16* src_row = live_batch
                    ? (X + token * xs)
                    : (live_prev ? (Previous + (req * length + length + relative) * channels) : nullptr);
                __nv_bfloat16* dst_row = History + slot * hs0 + static_cast<int64_t>(lag) * hs1;

                for (int u4_idx = tid; u4_idx < u4_count; u4_idx += 256) {
                    const uint4 out_u4 = (src_row != nullptr)
                        ? reinterpret_cast<const uint4*>(src_row)[u4_idx]
                        : zero_u4;
                    reinterpret_cast<uint4*>(dst_row)[u4_idx] = out_u4;
                }
            }
        }
    }

    pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Host Launch Helpers
// ---------------------------------------------------------------------------

inline IdxPtr make_idx_ptr(const torch::Tensor& t) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() &&
                (t.scalar_type() == torch::kInt32 || t.scalar_type() == torch::kInt64),
                "metadata index tensor must be contiguous CUDA int32 or int64");
    return IdxPtr{t.data_ptr(), t.scalar_type() == torch::kInt64};
}

template <int STREAMS, bool MIX_ONLY>
void dispatch_residual_cluster8(
    cudaStream_t stream,
    const ResidualSourcePtrs& srcs,
    const ResidualStreamPtrs& strms,
    const __nv_bfloat16* add_ptr,
    int64_t add_stride,
    int M,
    int num_sources,
    bool has_addend,
    int H,
    float eps
) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned int>(M), 8u, 1u);
    cfg.blockDim = dim3(96u, 1u, 1u);
    cfg.dynamicSmemBytes = 0u;
    cfg.stream = stream;
    cudaLaunchAttribute attr[2];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    attr[1].id = cudaLaunchAttributeClusterDimension;
    attr[1].val.clusterDim = {1u, 8u, 1u};
    cfg.attrs = attr;
    cfg.numAttrs = 2;

    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        sm103_residual_mix_cluster8_pdl_kernel<STREAMS, MIX_ONLY>,
        srcs, strms, add_ptr, add_stride, num_sources, has_addend, H, eps
    );
    TORCH_CHECK(err == cudaSuccess, "sm103_residual_mix_cluster8_pdl failed: ", cudaGetErrorString(err));
}

template <int THREADS, int STREAMS, bool MIX_ONLY>
void dispatch_residual_1cta(
    cudaStream_t stream,
    const ResidualSourcePtrs& srcs,
    const ResidualStreamPtrs& strms,
    const __nv_bfloat16* add_ptr,
    int64_t add_stride,
    int M,
    int num_sources,
    bool has_addend,
    int H,
    float eps
) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned int>(M), 1u, 1u);
    cfg.blockDim = dim3(static_cast<unsigned int>(THREADS), 1u, 1u);
    cfg.dynamicSmemBytes = 0u;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        sm103_residual_mix_1cta_pdl_kernel<THREADS, STREAMS, MIX_ONLY>,
        srcs, strms, add_ptr, add_stride, num_sources, has_addend, H, eps
    );
    TORCH_CHECK(err == cudaSuccess, "sm103_residual_mix_1cta_pdl failed: ", cudaGetErrorString(err));
}

template <int STREAMS, bool MIX_ONLY>
void launch_residual_by_shape(
    cudaStream_t stream,
    const ResidualSourcePtrs& srcs,
    const ResidualStreamPtrs& strms,
    const __nv_bfloat16* add_ptr,
    int64_t add_stride,
    int M,
    int num_sources,
    bool has_addend,
    int H,
    float eps
) {
    if (M <= 64 && (H % 64) == 0) {
        dispatch_residual_cluster8<STREAMS, MIX_ONLY>(
            stream, srcs, strms, add_ptr, add_stride, M, num_sources, has_addend, H, eps);
    } else if (H > 2304) {
        dispatch_residual_1cta<576, STREAMS, MIX_ONLY>(
            stream, srcs, strms, add_ptr, add_stride, M, num_sources, has_addend, H, eps);
    } else if (H > 1024) {
        dispatch_residual_1cta<288, STREAMS, MIX_ONLY>(
            stream, srcs, strms, add_ptr, add_stride, M, num_sources, has_addend, H, eps);
    } else {
        dispatch_residual_1cta<128, STREAMS, MIX_ONLY>(
            stream, srcs, strms, add_ptr, add_stride, M, num_sources, has_addend, H, eps);
    }
}

void launch_residual_mix_pdl(
    std::vector<torch::Tensor> sources,
    torch::Tensor queries,
    std::vector<torch::Tensor> norms,
    std::vector<torch::Tensor> outputs,
    c10::optional<torch::Tensor> addend,
    double eps,
    bool mix_only
) {
    const int num_sources = static_cast<int>(sources.size());
    const int num_streams = static_cast<int>(outputs.size());
    TORCH_CHECK(num_sources >= 1 && num_sources <= kMaxResidualSources,
                "residual mix requires 1..9 sources");
    TORCH_CHECK(num_streams >= 1 && num_streams <= 3,
                "residual mix requires 1..3 output streams");
    if (!mix_only) {
        TORCH_CHECK(static_cast<int>(norms.size()) == num_streams,
                    "norms length must match output streams");
    }

    const torch::Tensor& ref = sources[0];
    TORCH_CHECK(ref.is_cuda() && ref.dim() == 2 && ref.scalar_type() == torch::kBFloat16 && ref.stride(1) == 1,
                "sources must be 2D CUDA BF16 tensors with contiguous columns");
    const int M = static_cast<int>(ref.size(0));
    const int H = static_cast<int>(ref.size(1));
    TORCH_CHECK(H > 0 && H <= kMaxResidualHidden && (H % 8) == 0,
                "hidden size must be a positive multiple of 8 and <= 4608");
    if (M == 0) return;

    const c10::cuda::OptionalCUDAGuard device_guard(ref.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    ResidualSourcePtrs srcs = {};
    for (int s = 0; s < num_sources; ++s) {
        const torch::Tensor& t = sources[s];
        TORCH_CHECK(t.is_cuda() && t.device() == ref.device() && t.dim() == 2 &&
                    t.size(0) == M && t.size(1) == H && t.scalar_type() == torch::kBFloat16 &&
                    t.stride(1) == 1 && (t.stride(0) % 8) == 0 &&
                    (reinterpret_cast<uintptr_t>(t.data_ptr()) % 16) == 0,
                    "all residual sources must be 16B-aligned BF16 [M, H]");
        srcs.ptr[s] = reinterpret_cast<const __nv_bfloat16*>(t.data_ptr());
        srcs.stride[s] = t.stride(0);
    }

    TORCH_CHECK(queries.is_cuda() && queries.device() == ref.device() && queries.is_contiguous() &&
                queries.scalar_type() == torch::kFloat32 && queries.dim() == 2 &&
                queries.size(0) == num_streams && queries.size(1) == H &&
                (reinterpret_cast<uintptr_t>(queries.data_ptr()) % 16) == 0,
                "queries must be 16B-aligned contiguous FP32 [STREAMS, H]");

    ResidualStreamPtrs strms = {};
    strms.queries = queries.data_ptr<float>();
    for (int k = 0; k < num_streams; ++k) {
        const torch::Tensor& out = outputs[k];
        const auto expected_dtype = mix_only ? torch::kFloat32 : torch::kBFloat16;
        TORCH_CHECK(out.is_cuda() && out.device() == ref.device() && out.is_contiguous() &&
                    out.scalar_type() == expected_dtype && out.dim() == 2 &&
                    out.size(0) == M && out.size(1) == H &&
                    (reinterpret_cast<uintptr_t>(out.data_ptr()) % 16) == 0,
                    "output stream shape/dtype/alignment mismatch");
        strms.outputs[k] = out.data_ptr();
        if (!mix_only) {
            const torch::Tensor& n = norms[k];
            TORCH_CHECK(n.is_cuda() && n.device() == ref.device() && n.is_contiguous() &&
                        n.scalar_type() == torch::kBFloat16 && n.dim() == 1 && n.size(0) == H &&
                        (reinterpret_cast<uintptr_t>(n.data_ptr()) % 16) == 0,
                        "norm weight must be 16B-aligned contiguous BF16 [H]");
            strms.norms[k] = reinterpret_cast<const __nv_bfloat16*>(n.data_ptr());
        }
    }

    const __nv_bfloat16* add_ptr = nullptr;
    int64_t add_stride = 0;
    const bool has_addend = addend.has_value();
    if (has_addend) {
        const torch::Tensor& a = *addend;
        TORCH_CHECK(a.is_cuda() && a.device() == ref.device() && a.dim() == 2 &&
                    a.size(0) == M && a.size(1) == H && a.scalar_type() == torch::kBFloat16 &&
                    a.stride(1) == 1 && (a.stride(0) % 8) == 0 &&
                    (reinterpret_cast<uintptr_t>(a.data_ptr()) % 16) == 0,
                    "addend must be 16B-aligned BF16 [M, H]");
        add_ptr = reinterpret_cast<const __nv_bfloat16*>(a.data_ptr());
        add_stride = a.stride(0);
    }

    const float eps_f = static_cast<float>(eps);
    if (mix_only) {
        if (num_streams == 1) launch_residual_by_shape<1, true>(stream, srcs, strms, add_ptr, add_stride, M, num_sources, has_addend, H, eps_f);
        else if (num_streams == 2) launch_residual_by_shape<2, true>(stream, srcs, strms, add_ptr, add_stride, M, num_sources, has_addend, H, eps_f);
        else launch_residual_by_shape<3, true>(stream, srcs, strms, add_ptr, add_stride, M, num_sources, has_addend, H, eps_f);
    } else {
        if (num_streams == 1) launch_residual_by_shape<1, false>(stream, srcs, strms, add_ptr, add_stride, M, num_sources, has_addend, H, eps_f);
        else if (num_streams == 2) launch_residual_by_shape<2, false>(stream, srcs, strms, add_ptr, add_stride, M, num_sources, has_addend, H, eps_f);
        else launch_residual_by_shape<3, false>(stream, srcs, strms, add_ptr, add_stride, M, num_sources, has_addend, H, eps_f);
    }
}

template <bool DYNAMIC, bool WEIGHT_BF16, bool HAS_ADD0, bool HAS_ADD1>
void dispatch_conv_forward(
    cudaStream_t stream,
    dim3 grid,
    dim3 block,
    const __nv_bfloat16* x_ptr,
    const void* w_ptr,
    const __nv_bfloat16* dyn_ptr,
    const __nv_bfloat16* hist_ptr,
    IdxPtr reqs,
    IdxPtr pos,
    IdxPtr qstarts,
    IdxPtr slots,
    __nv_bfloat16* y_ptr,
    __nv_bfloat16* prev_ptr,
    const __nv_bfloat16* add0_ptr,
    const __nv_bfloat16* add1_ptr,
    int tokens, int seqs, int channels, int width,
    int64_t xs, int64_t ws0, int64_t ws1,
    int64_t ds0, int64_t ds1, int64_t ds2,
    int64_t hs0, int64_t hs1, int group, float scale
) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = 0u;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        sm103_causal_conv_forward_pdl_kernel<DYNAMIC, WEIGHT_BF16, HAS_ADD0, HAS_ADD1>,
        x_ptr, w_ptr, dyn_ptr, hist_ptr, reqs, pos, qstarts, slots, y_ptr, prev_ptr,
        add0_ptr, add1_ptr, tokens, seqs, channels, width,
        xs, ws0, ws1, ds0, ds1, ds2, hs0, hs1, group, scale
    );
    TORCH_CHECK(err == cudaSuccess, "sm103_causal_conv_forward_pdl failed: ", cudaGetErrorString(err));
}

template <bool DYNAMIC, bool WEIGHT_BF16, bool HAS_ADD0, bool HAS_ADD1>
void dispatch_conv_forward_decode(
    cudaStream_t stream,
    dim3 grid,
    dim3 block,
    const __nv_bfloat16* x_ptr,
    const void* w_ptr,
    const __nv_bfloat16* dyn_ptr,
    __nv_bfloat16* hist_ptr,
    IdxPtr starts,
    IdxPtr qstarts,
    IdxPtr slots,
    IdxPtr lengths,
    __nv_bfloat16* y_ptr,
    const __nv_bfloat16* add0_ptr,
    const __nv_bfloat16* add1_ptr,
    int tokens, int seqs, int channels, int width,
    int64_t xs, int64_t ws0, int64_t ws1,
    int64_t ds0, int64_t ds1, int64_t ds2,
    int64_t hs0, int64_t hs1, int group, float scale
) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = 0u;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    cudaError_t err;
    if (width == 4) {
        err = cudaLaunchKernelEx(
            &cfg,
            sm103_causal_conv_forward_commit_decode_pdl_kernel<DYNAMIC, WEIGHT_BF16, HAS_ADD0, HAS_ADD1, 4>,
            x_ptr, w_ptr, dyn_ptr, hist_ptr, starts, qstarts, slots, lengths, y_ptr,
            add0_ptr, add1_ptr, tokens, seqs, channels, width,
            xs, ws0, ws1, ds0, ds1, ds2, hs0, hs1, group, scale
        );
    } else {
        err = cudaLaunchKernelEx(
            &cfg,
            sm103_causal_conv_forward_commit_decode_pdl_kernel<DYNAMIC, WEIGHT_BF16, HAS_ADD0, HAS_ADD1, 0>,
            x_ptr, w_ptr, dyn_ptr, hist_ptr, starts, qstarts, slots, lengths, y_ptr,
            add0_ptr, add1_ptr, tokens, seqs, channels, width,
            xs, ws0, ws1, ds0, ds1, ds2, hs0, hs1, group, scale
        );
    }
    TORCH_CHECK(err == cudaSuccess, "sm103_causal_conv_forward_commit_decode_pdl failed: ", cudaGetErrorString(err));
}

void launch_causal_conv_forward_pdl(
    torch::Tensor x,
    torch::Tensor weight,
    c10::optional<torch::Tensor> dynamic,
    torch::Tensor history,
    torch::Tensor requests,
    torch::Tensor positions,
    torch::Tensor query_start_loc,
    torch::Tensor state_rows,
    torch::Tensor out,
    torch::Tensor previous,
    c10::optional<torch::Tensor> addend0,
    c10::optional<torch::Tensor> addend1,
    int group,
    double scale
) {
    const int tokens = static_cast<int>(x.size(0));
    const int seqs = static_cast<int>(state_rows.numel());
    const int channels = static_cast<int>(history.size(2));
    const int width = static_cast<int>(history.size(1)) + 1;
    const int max_rows = std::max(tokens, seqs);
    if (max_rows == 0 || channels == 0) return;

    const bool is_dynamic = dynamic.has_value();
    const bool weight_bf16 = (weight.scalar_type() == torch::kBFloat16);
    const bool has_add0 = addend0.has_value();
    const bool has_add1 = addend1.has_value();
    TORCH_CHECK(!has_add1 || has_add0, "addend1 requires addend0");
    TORCH_CHECK((channels % 8) == 0 && (!is_dynamic || (group % 8) == 0),
                "channels and dynamic group must be multiples of 8");

    const c10::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    const int block_threads = (max_rows <= 64) ? 32 : 128;
    const int block_ch = block_threads * 8;
    const dim3 grid(static_cast<unsigned int>(max_rows),
                    static_cast<unsigned int>((channels + block_ch - 1) / block_ch), 1u);
    const dim3 block(static_cast<unsigned int>(block_threads), 1u, 1u);

    const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const void* w_ptr = weight.data_ptr();
    const auto* dyn_ptr = is_dynamic ? reinterpret_cast<const __nv_bfloat16*>(dynamic->data_ptr()) : nullptr;
    const auto* hist_ptr = reinterpret_cast<const __nv_bfloat16*>(history.data_ptr());
    auto* y_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    auto* prev_ptr = reinterpret_cast<__nv_bfloat16*>(previous.data_ptr());
    const auto* add0_ptr = has_add0 ? reinterpret_cast<const __nv_bfloat16*>(addend0->data_ptr()) : nullptr;
    const auto* add1_ptr = has_add1 ? reinterpret_cast<const __nv_bfloat16*>(addend1->data_ptr()) : nullptr;

    const IdxPtr reqs = make_idx_ptr(requests);
    const IdxPtr pos = make_idx_ptr(positions);
    const IdxPtr qstarts = make_idx_ptr(query_start_loc);
    const IdxPtr slots = make_idx_ptr(state_rows);

    const int64_t ds0 = is_dynamic ? dynamic->stride(0) : 0;
    const int64_t ds1 = is_dynamic ? dynamic->stride(1) : 0;
    const int64_t ds2 = is_dynamic ? dynamic->stride(2) : 0;
    const float scale_f = static_cast<float>(scale);

    #define DISPATCH_FWD(DYN, WBF16, A0, A1) \
        dispatch_conv_forward<DYN, WBF16, A0, A1>( \
            stream, grid, block, x_ptr, w_ptr, dyn_ptr, hist_ptr, reqs, pos, qstarts, slots, \
            y_ptr, prev_ptr, add0_ptr, add1_ptr, tokens, seqs, channels, width, \
            x.stride(0), weight.stride(0), weight.stride(1), ds0, ds1, ds2, \
            history.stride(0), history.stride(1), group, scale_f)

    if (!is_dynamic && !weight_bf16) {
        if (!has_add0) DISPATCH_FWD(false, false, false, false);
        else if (!has_add1) DISPATCH_FWD(false, false, true, false);
        else DISPATCH_FWD(false, false, true, true);
    } else if (!is_dynamic && weight_bf16) {
        if (!has_add0) DISPATCH_FWD(false, true, false, false);
        else if (!has_add1) DISPATCH_FWD(false, true, true, false);
        else DISPATCH_FWD(false, true, true, true);
    } else if (is_dynamic && !weight_bf16) {
        if (!has_add0) DISPATCH_FWD(true, false, false, false);
        else if (!has_add1) DISPATCH_FWD(true, false, true, false);
        else DISPATCH_FWD(true, false, true, true);
    } else {
        if (!has_add0) DISPATCH_FWD(true, true, false, false);
        else if (!has_add1) DISPATCH_FWD(true, true, true, false);
        else DISPATCH_FWD(true, true, true, true);
    }
    #undef DISPATCH_FWD
}

void launch_causal_conv_forward_commit_decode_pdl(
    torch::Tensor x,
    torch::Tensor weight,
    c10::optional<torch::Tensor> dynamic,
    torch::Tensor history,
    torch::Tensor starts,
    torch::Tensor query_start_loc,
    torch::Tensor state_rows,
    torch::Tensor lengths,
    torch::Tensor out,
    c10::optional<torch::Tensor> addend0,
    c10::optional<torch::Tensor> addend1,
    int group,
    double scale
) {
    const int tokens = static_cast<int>(x.size(0));
    const int seqs = static_cast<int>(state_rows.numel());
    const int channels = static_cast<int>(history.size(2));
    const int width = static_cast<int>(history.size(1)) + 1;
    TORCH_CHECK(width >= 2 && width <= kMaxConvWidth, "decode conv requires 2 <= width <= 8");
    if (seqs == 0 || channels == 0) return;

    const bool is_dynamic = dynamic.has_value();
    const bool weight_bf16 = (weight.scalar_type() == torch::kBFloat16);
    const bool has_add0 = addend0.has_value();
    const bool has_add1 = addend1.has_value();
    TORCH_CHECK(!has_add1 || has_add0, "addend1 requires addend0");
    TORCH_CHECK((channels % 8) == 0 && (!is_dynamic || (group % 8) == 0),
                "channels and dynamic group must be multiples of 8");

    const c10::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    const int block_threads = (seqs <= 64) ? 32 : 128;
    const int block_ch = block_threads * 8;
    const dim3 grid(static_cast<unsigned int>(seqs),
                    static_cast<unsigned int>((channels + block_ch - 1) / block_ch), 1u);
    const dim3 block(static_cast<unsigned int>(block_threads), 1u, 1u);

    const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const void* w_ptr = weight.data_ptr();
    const auto* dyn_ptr = is_dynamic ? reinterpret_cast<const __nv_bfloat16*>(dynamic->data_ptr()) : nullptr;
    auto* hist_ptr = reinterpret_cast<__nv_bfloat16*>(history.data_ptr());
    auto* y_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    const auto* add0_ptr = has_add0 ? reinterpret_cast<const __nv_bfloat16*>(addend0->data_ptr()) : nullptr;
    const auto* add1_ptr = has_add1 ? reinterpret_cast<const __nv_bfloat16*>(addend1->data_ptr()) : nullptr;

    const IdxPtr s_idx = make_idx_ptr(starts);
    const IdxPtr qstarts = make_idx_ptr(query_start_loc);
    const IdxPtr slots = make_idx_ptr(state_rows);
    const IdxPtr lens = make_idx_ptr(lengths);

    const int64_t ds0 = is_dynamic ? dynamic->stride(0) : 0;
    const int64_t ds1 = is_dynamic ? dynamic->stride(1) : 0;
    const int64_t ds2 = is_dynamic ? dynamic->stride(2) : 0;
    const float scale_f = static_cast<float>(scale);

    #define DISPATCH_DEC(DYN, WBF16, A0, A1) \
        dispatch_conv_forward_decode<DYN, WBF16, A0, A1>( \
            stream, grid, block, x_ptr, w_ptr, dyn_ptr, hist_ptr, s_idx, qstarts, slots, lens, \
            y_ptr, add0_ptr, add1_ptr, tokens, seqs, channels, width, \
            x.stride(0), weight.stride(0), weight.stride(1), ds0, ds1, ds2, \
            history.stride(0), history.stride(1), group, scale_f)

    if (!is_dynamic && !weight_bf16) {
        if (!has_add0) DISPATCH_DEC(false, false, false, false);
        else if (!has_add1) DISPATCH_DEC(false, false, true, false);
        else DISPATCH_DEC(false, false, true, true);
    } else if (!is_dynamic && weight_bf16) {
        if (!has_add0) DISPATCH_DEC(false, true, false, false);
        else if (!has_add1) DISPATCH_DEC(false, true, true, false);
        else DISPATCH_DEC(false, true, true, true);
    } else if (is_dynamic && !weight_bf16) {
        if (!has_add0) DISPATCH_DEC(true, false, false, false);
        else if (!has_add1) DISPATCH_DEC(true, false, true, false);
        else DISPATCH_DEC(true, false, true, true);
    } else {
        if (!has_add0) DISPATCH_DEC(true, true, false, false);
        else if (!has_add1) DISPATCH_DEC(true, true, true, false);
        else DISPATCH_DEC(true, true, true, true);
    }
    #undef DISPATCH_DEC
}

void launch_causal_conv_commit_pdl(
    torch::Tensor previous,
    torch::Tensor x,
    torch::Tensor starts,
    torch::Tensor query_start_loc,
    torch::Tensor state_rows,
    torch::Tensor counts,
    torch::Tensor history
) {
    const int tokens = static_cast<int>(x.size(0));
    const int seqs = static_cast<int>(counts.numel());
    const int channels = static_cast<int>(history.size(2));
    const int length = static_cast<int>(history.size(1));
    if (seqs == 0 || channels == 0 || length == 0) return;

    TORCH_CHECK((channels % 8) == 0, "channels must be a multiple of 8");
    const c10::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    const int block_threads = (seqs <= 64) ? 32 : 128;
    const int block_ch = block_threads * 8;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned int>(seqs),
                       static_cast<unsigned int>((channels + block_ch - 1) / block_ch), 1u);
    cfg.blockDim = dim3(static_cast<unsigned int>(block_threads), 1u, 1u);
    cfg.dynamicSmemBytes = 0u;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        sm103_causal_conv_commit_pdl_kernel,
        reinterpret_cast<const __nv_bfloat16*>(previous.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        make_idx_ptr(starts),
        make_idx_ptr(query_start_loc),
        make_idx_ptr(state_rows),
        make_idx_ptr(counts),
        reinterpret_cast<__nv_bfloat16*>(history.data_ptr()),
        tokens, channels, length, x.stride(0), history.stride(0), history.stride(1)
    );
    TORCH_CHECK(err == cudaSuccess, "sm103_causal_conv_commit_pdl failed: ", cudaGetErrorString(err));
}

void launch_causal_conv_batched_commit_pdl(
    torch::Tensor static_descs,
    std::vector<torch::Tensor> previous_list,
    std::vector<torch::Tensor> x_list,
    torch::Tensor starts,
    torch::Tensor query_start_loc,
    torch::Tensor state_rows,
    torch::Tensor counts,
    int tokens,
    int length
) {
    const int total_items = static_cast<int>(previous_list.size());
    TORCH_CHECK(total_items > 0 && static_cast<int>(x_list.size()) == total_items,
                "batched commit requires matching non-empty previous and x lists");
    TORCH_CHECK(static_descs.is_cuda() && static_descs.is_contiguous() &&
                static_descs.scalar_type() == torch::kInt64 &&
                static_descs.dim() == 2 && static_descs.size(0) == total_items &&
                static_descs.size(1) == 3,
                "static_descs must be contiguous CUDA int64 [num_items, 3]");

    const int seqs = static_cast<int>(counts.numel());
    if (seqs == 0 || length == 0) return;

    const c10::cuda::OptionalCUDAGuard device_guard(starts.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    const IdxPtr s_idx = make_idx_ptr(starts);
    const IdxPtr qstarts = make_idx_ptr(query_start_loc);
    const IdxPtr slots = make_idx_ptr(state_rows);
    const IdxPtr cnts = make_idx_ptr(counts);
    const auto* base_descs = reinterpret_cast<const BatchedCommitStaticDesc*>(static_descs.data_ptr());

    for (int offset = 0; offset < total_items; offset += kMaxBatchedPersistentCommits) {
        const int chunk = std::min(kMaxBatchedPersistentCommits, total_items - offset);
        BatchedCommitDynamicArgs args = {};
        for (int i = 0; i < chunk; ++i) {
            const torch::Tensor& p = previous_list[offset + i];
            const torch::Tensor& x = x_list[offset + i];
            TORCH_CHECK(p.is_cuda() && p.is_contiguous() && p.scalar_type() == torch::kBFloat16 &&
                        (reinterpret_cast<uintptr_t>(p.data_ptr()) % 16) == 0,
                        "batched commit previous must be 16B-aligned contiguous BF16");
            TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 &&
                        x.stride(1) == 1 && (x.stride(0) % 8) == 0 &&
                        (reinterpret_cast<uintptr_t>(x.data_ptr()) % 16) == 0,
                        "batched commit x must be 16B-aligned BF16");
            args.prev_ptrs[i] = reinterpret_cast<uint64_t>(p.data_ptr());
            args.x_ptrs[i] = reinterpret_cast<uint64_t>(x.data_ptr());
            args.x_strides[i] = static_cast<uint32_t>(x.stride(0));
        }

        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(static_cast<unsigned int>(chunk), static_cast<unsigned int>(seqs), 1u);
        cfg.blockDim = dim3(256u, 1u, 1u);
        cfg.dynamicSmemBytes = 0u;
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;

        cudaError_t err = cudaLaunchKernelEx(
            &cfg,
            sm103_causal_conv_batched_commit_pdl_kernel,
            base_descs + offset,
            args,
            s_idx, qstarts, slots, cnts,
            tokens, length, chunk
        );
        TORCH_CHECK(err == cudaSuccess, "sm103_causal_conv_batched_commit_pdl failed: ", cudaGetErrorString(err));
    }
}

void launch_causal_conv_batched_commit_stateless_pdl(
    std::vector<torch::Tensor> previous_list,
    std::vector<torch::Tensor> x_list,
    std::vector<torch::Tensor> history_list,
    torch::Tensor starts,
    torch::Tensor query_start_loc,
    torch::Tensor state_rows,
    torch::Tensor counts,
    int tokens,
    int length
) {
    const int total_items = static_cast<int>(previous_list.size());
    TORCH_CHECK(total_items > 0 && static_cast<int>(x_list.size()) == total_items &&
                static_cast<int>(history_list.size()) == total_items,
                "stateless batched commit requires matching non-empty lists");
    const int seqs = static_cast<int>(counts.numel());
    if (seqs == 0 || length == 0) return;

    const c10::cuda::OptionalCUDAGuard device_guard(starts.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    const IdxPtr s_idx = make_idx_ptr(starts);
    const IdxPtr qstarts = make_idx_ptr(query_start_loc);
    const IdxPtr slots = make_idx_ptr(state_rows);
    const IdxPtr cnts = make_idx_ptr(counts);

    for (int offset = 0; offset < total_items; offset += kMaxBatchedStatelessCommits) {
        const int chunk = std::min(kMaxBatchedStatelessCommits, total_items - offset);
        BatchedCommitStatelessArgs args = {};
        for (int i = 0; i < chunk; ++i) {
            const torch::Tensor& p = previous_list[offset + i];
            const torch::Tensor& x = x_list[offset + i];
            const torch::Tensor& h = history_list[offset + i];
            const int channels = static_cast<int>(h.size(2));
            TORCH_CHECK((channels % 8) == 0 &&
                        p.is_cuda() && p.is_contiguous() && p.scalar_type() == torch::kBFloat16 &&
                        (reinterpret_cast<uintptr_t>(p.data_ptr()) % 16) == 0 &&
                        x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.stride(1) == 1 &&
                        (x.stride(0) % 8) == 0 && (reinterpret_cast<uintptr_t>(x.data_ptr()) % 16) == 0 &&
                        h.is_cuda() && h.scalar_type() == torch::kBFloat16 && h.stride(2) == 1 &&
                        (h.stride(0) % 8) == 0 && (h.stride(1) % 8) == 0 &&
                        (reinterpret_cast<uintptr_t>(h.data_ptr()) % 16) == 0,
                        "stateless batched commit tensors must be 16B-aligned BF16");
            args.entries[i] = StatelessCommitEntry{
                reinterpret_cast<uint64_t>(p.data_ptr()),
                reinterpret_cast<uint64_t>(x.data_ptr()),
                reinterpret_cast<uint64_t>(h.data_ptr()),
                static_cast<uint32_t>(channels),
                static_cast<uint32_t>(x.stride(0)),
                static_cast<uint32_t>(h.stride(0)),
                static_cast<uint32_t>(h.stride(1)),
            };
        }

        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(static_cast<unsigned int>(chunk), static_cast<unsigned int>(seqs), 1u);
        cfg.blockDim = dim3(256u, 1u, 1u);
        cfg.dynamicSmemBytes = 0u;
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;

        cudaError_t err = cudaLaunchKernelEx(
            &cfg,
            sm103_causal_conv_batched_commit_stateless_pdl_kernel,
            args,
            s_idx, qstarts, slots, cnts,
            tokens, length, chunk
        );
        TORCH_CHECK(err == cudaSuccess, "sm103_causal_conv_batched_commit_stateless_pdl failed: ", cudaGetErrorString(err));
    }
}

}  // namespace
}  // namespace flare::sm103_inkling2_seams

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_residual_mix_pdl", &flare::sm103_inkling2_seams::launch_residual_mix_pdl,
          py::arg("sources"), py::arg("queries"), py::arg("norms"), py::arg("outputs"),
          py::arg("addend") = c10::nullopt, py::arg("eps"), py::arg("mix_only"));
    m.def("launch_causal_conv_forward_pdl", &flare::sm103_inkling2_seams::launch_causal_conv_forward_pdl,
          py::arg("x"), py::arg("weight"), py::arg("dynamic") = c10::nullopt, py::arg("history"),
          py::arg("requests"), py::arg("positions"), py::arg("query_start_loc"), py::arg("state_rows"),
          py::arg("out"), py::arg("previous"), py::arg("addend0") = c10::nullopt,
          py::arg("addend1") = c10::nullopt, py::arg("group"), py::arg("scale"));
    m.def("launch_causal_conv_forward_commit_decode_pdl",
          &flare::sm103_inkling2_seams::launch_causal_conv_forward_commit_decode_pdl,
          py::arg("x"), py::arg("weight"), py::arg("dynamic") = c10::nullopt, py::arg("history"),
          py::arg("starts"), py::arg("query_start_loc"), py::arg("state_rows"), py::arg("lengths"),
          py::arg("out"), py::arg("addend0") = c10::nullopt, py::arg("addend1") = c10::nullopt,
          py::arg("group"), py::arg("scale"));
    m.def("launch_causal_conv_commit_pdl", &flare::sm103_inkling2_seams::launch_causal_conv_commit_pdl,
          py::arg("previous"), py::arg("x"), py::arg("starts"), py::arg("query_start_loc"),
          py::arg("state_rows"), py::arg("counts"), py::arg("history"));
    m.def("launch_causal_conv_batched_commit_pdl",
          &flare::sm103_inkling2_seams::launch_causal_conv_batched_commit_pdl,
          py::arg("static_descs"), py::arg("previous_list"), py::arg("x_list"),
          py::arg("starts"), py::arg("query_start_loc"), py::arg("state_rows"), py::arg("counts"),
          py::arg("tokens"), py::arg("length"));
    m.def("launch_causal_conv_batched_commit_stateless_pdl",
          &flare::sm103_inkling2_seams::launch_causal_conv_batched_commit_stateless_pdl,
          py::arg("previous_list"), py::arg("x_list"), py::arg("history_list"),
          py::arg("starts"), py::arg("query_start_loc"), py::arg("state_rows"), py::arg("counts"),
          py::arg("tokens"), py::arg("length"));
}
