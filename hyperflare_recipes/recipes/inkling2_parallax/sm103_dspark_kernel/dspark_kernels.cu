// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>

namespace flare::sm103_dspark {

namespace {

constexpr int kDefaultBlockThreads = 256;

__device__ __forceinline__ bool is_16b_aligned(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 0xfu) == 0u;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

template <typename Kernel, typename... Args>
inline void launch_pdl_kernel(
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    cudaStream_t stream,
    const char* name,
    Kernel kernel,
    Args... args) {
    cudaLaunchConfig_t config = {};
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = smem_bytes;
    config.stream = stream;

    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attr;
    config.numAttrs = 1;

    const cudaError_t err = cudaLaunchKernelEx(&config, kernel, args...);
    TORCH_CHECK(err == cudaSuccess, name, " launch failed: ", cudaGetErrorString(err));
}

}  // namespace

__global__ void dspark_pack_state_and_embed_kernel(
    const __nv_bfloat16* __restrict__ state,
    const int64_t* __restrict__ previous,
    const __nv_bfloat16* __restrict__ embed_w,
    __nv_bfloat16* __restrict__ dyn_in,
    int64_t state_stride,
    int64_t prev_stride,
    int64_t embed_stride,
    int64_t vocab,
    int64_t rank) {
    const int64_t row = static_cast<int64_t>(blockIdx.y);
    int64_t tok_id = previous[row * prev_stride];
    if (tok_id < 0) {
        tok_id = 0;
    } else if (tok_id >= vocab) {
        tok_id = vocab - 1;
    }

    const __nv_bfloat16* s_row = state + row * state_stride;
    const __nv_bfloat16* e_row = embed_w + tok_id * embed_stride;
    __nv_bfloat16* out_row = dyn_in + row * (2 * rank);

    const bool vec_ok =
        ((rank & 7) == 0) && is_16b_aligned(s_row) && is_16b_aligned(e_row) && is_16b_aligned(out_row);
    if (vec_ok) {
        const int64_t col8 = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
        if (col8 < rank) {
            const uint4 s_val = *reinterpret_cast<const uint4*>(s_row + col8);
            const uint4 e_val = *reinterpret_cast<const uint4*>(e_row + col8);
            *reinterpret_cast<uint4*>(out_row + col8) = s_val;
            *reinterpret_cast<uint4*>(out_row + rank + col8) = e_val;
        }
    } else {
        const int64_t col = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (col < rank) {
            out_row[col] = s_row[col];
            out_row[rank + col] = e_row[col];
        }
    }
    cudaTriggerProgrammaticLaunchCompletion();
}

__global__ void dspark_recurrent_gate_sum3_kernel(
    const float* __restrict__ dyn_proj,
    const float* __restrict__ hid_proj,
    const float* __restrict__ ctx_proj,
    const __nv_bfloat16* __restrict__ state,
    __nv_bfloat16* __restrict__ state_next,
    __nv_bfloat16* __restrict__ latent,
    int64_t dyn_stride,
    int64_t hid_stride,
    int64_t ctx_stride,
    int64_t state_stride,
    int64_t state_next_stride,
    int64_t latent_stride,
    int64_t rank) {
    const int64_t row = static_cast<int64_t>(blockIdx.y);
    const int64_t col = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col < rank) {
        const int64_t d0 = row * dyn_stride + col;
        const int64_t h0 = row * hid_stride + col;
        const int64_t c0 = row * ctx_stride + col;

        const float fg = hid_proj[h0] + ctx_proj[c0];
        const float fc = hid_proj[h0 + rank] + ctx_proj[c0 + rank];
        const float fo = hid_proj[h0 + 2 * rank] + ctx_proj[c0 + 2 * rank];

        const __nv_bfloat16 g_bf16 = __float2bfloat16(dyn_proj[d0] + fg);
        const __nv_bfloat16 c_bf16 = __float2bfloat16(dyn_proj[d0 + rank] + fc);
        const __nv_bfloat16 o_bf16 = __float2bfloat16(dyn_proj[d0 + 2 * rank] + fo);

        const __nv_bfloat16 gate = __float2bfloat16(fast_sigmoid(__bfloat162float(g_bf16)));
        const __nv_bfloat16 cand = __float2bfloat16(tanhf(__bfloat162float(c_bf16)));
        const float gate_f = __bfloat162float(gate);
        const float state_f = __bfloat162float(state[row * state_stride + col]);
        const __nv_bfloat16 keep = __float2bfloat16(gate_f * state_f);
        const __nv_bfloat16 complement = __float2bfloat16(1.0f - gate_f);
        const __nv_bfloat16 update = __float2bfloat16(__bfloat162float(complement) * __bfloat162float(cand));
        const __nv_bfloat16 state_out = __float2bfloat16(__bfloat162float(keep) + __bfloat162float(update));
        const __nv_bfloat16 lat_out = __float2bfloat16(tanhf(__bfloat162float(o_bf16)));

        state_next[row * state_next_stride + col] = state_out;
        latent[row * latent_stride + col] = lat_out;
    }
    cudaTriggerProgrammaticLaunchCompletion();
}

__global__ void dspark_fused_recurrent_step_r256_kernel(
    const __nv_bfloat16* __restrict__ state,
    const int64_t* __restrict__ previous,
    const __nv_bfloat16* __restrict__ embed_w,
    const __nv_bfloat16* __restrict__ state_w,
    const float* __restrict__ hid_proj,
    const float* __restrict__ ctx_proj,
    __nv_bfloat16* __restrict__ state_next,
    __nv_bfloat16* __restrict__ latent,
    int64_t state_stride,
    int64_t prev_stride,
    int64_t embed_stride,
    int64_t hid_stride,
    int64_t ctx_stride,
    int64_t state_next_stride,
    int64_t latent_stride,
    int64_t vocab) {
    // Specialized for rank == 256 (2*rank == 512, 3*rank == 768).
    // Grid: (32, B, 1), Block: (256, 1, 1) -> 8 warps/CTA, 1 warp per output col in [0..255].
    constexpr int kRank = 256;
    constexpr int kDynK = 512;

    __shared__ float s_dyn[kDynK];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.y);

    cudaGridDependencySynchronize();

    int64_t tok_id = previous[row * prev_stride];
    if (tok_id < 0) {
        tok_id = 0;
    } else if (tok_id >= vocab) {
        tok_id = vocab - 1;
    }

    s_dyn[tid] = __bfloat162float(state[row * state_stride + tid]);
    s_dyn[kRank + tid] = __bfloat162float(embed_w[tok_id * embed_stride + tid]);
    __syncthreads();

    const int col = static_cast<int>(blockIdx.x) * 8 + warp;
    const int k0 = lane * 8;
    const int k1 = kRank + k0;

    float x0[8];
    float x1[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        x0[i] = s_dyn[k0 + i];
        x1[i] = s_dyn[k1 + i];
    }

    auto dot512 = [&](const __nv_bfloat16* w_row) -> float {
        const uint4 u0 = *reinterpret_cast<const uint4*>(w_row + k0);
        const uint4 u1 = *reinterpret_cast<const uint4*>(w_row + k1);
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f0 = __bfloat1622float2(p0[i]);
            acc = fmaf(f0.x, x0[i * 2], acc);
            acc = fmaf(f0.y, x0[i * 2 + 1], acc);
            const float2 f1 = __bfloat1622float2(p1[i]);
            acc = fmaf(f1.x, x1[i * 2], acc);
            acc = fmaf(f1.y, x1[i * 2 + 1], acc);
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, mask);
        }
        return acc;
    };

    const float dg = dot512(state_w + static_cast<int64_t>(col) * kDynK);
    const float dc = dot512(state_w + static_cast<int64_t>(col + kRank) * kDynK);
    const float do_ = dot512(state_w + static_cast<int64_t>(col + 2 * kRank) * kDynK);

    if (lane == 0) {
        const int64_t h0 = row * hid_stride + col;
        const int64_t c0 = row * ctx_stride + col;

        const float fg = hid_proj[h0] + ctx_proj[c0];
        const float fc = hid_proj[h0 + kRank] + ctx_proj[c0 + kRank];
        const float fo = hid_proj[h0 + 2 * kRank] + ctx_proj[c0 + 2 * kRank];

        const __nv_bfloat16 g_bf16 = __float2bfloat16(dg + fg);
        const __nv_bfloat16 c_bf16 = __float2bfloat16(dc + fc);
        const __nv_bfloat16 o_bf16 = __float2bfloat16(do_ + fo);

        const __nv_bfloat16 gate = __float2bfloat16(fast_sigmoid(__bfloat162float(g_bf16)));
        const __nv_bfloat16 cand = __float2bfloat16(tanhf(__bfloat162float(c_bf16)));
        const float gate_f = __bfloat162float(gate);
        const float state_f = s_dyn[col];
        const __nv_bfloat16 keep = __float2bfloat16(gate_f * state_f);
        const __nv_bfloat16 complement = __float2bfloat16(1.0f - gate_f);
        const __nv_bfloat16 update = __float2bfloat16(__bfloat162float(complement) * __bfloat162float(cand));
        const __nv_bfloat16 state_out = __float2bfloat16(__bfloat162float(keep) + __bfloat162float(update));
        const __nv_bfloat16 lat_out = __float2bfloat16(tanhf(__bfloat162float(o_bf16)));

        state_next[row * state_next_stride + col] = state_out;
        latent[row * latent_stride + col] = lat_out;
    }
    cudaTriggerProgrammaticLaunchCompletion();
}

__global__ void dspark_block8_merge_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ lse,
    int64_t q_stride_t,
    int64_t q_stride_h,
    int64_t k_stride_t,
    int64_t k_stride_h,
    int64_t v_stride_t,
    int64_t v_stride_h,
    int64_t out_stride_t,
    int64_t out_stride_h,
    int64_t lse_stride_t,
    float softmax_scale,
    int32_t group_size) {
    // Expects W=8 (8 warps per block = 256 threads), D=128 (4 dims per lane).
    constexpr int kW = 8;
    constexpr int kD = 128;
    constexpr int kDimsPerLane = 4;

    __shared__ float smem_k[kW][kD];
    __shared__ float smem_v[kW][kD];

    const int64_t b = static_cast<int64_t>(blockIdx.x);
    const int64_t h = static_cast<int64_t>(blockIdx.y);
    const int64_t kv_h = h / static_cast<int64_t>(group_size);

    const int w = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d0 = lane * kDimsPerLane;
    const int64_t row = b * kW + w;

    const __nv_bfloat16* q_ptr = q + row * q_stride_t + h * q_stride_h + d0;
    const __nv_bfloat16* k_ptr = k + row * k_stride_t + kv_h * k_stride_h + d0;
    const __nv_bfloat16* v_ptr = v + row * v_stride_t + kv_h * v_stride_h + d0;

    float q_reg[kDimsPerLane];
#pragma unroll
    for (int i = 0; i < kDimsPerLane; ++i) {
        q_reg[i] = __bfloat162float(q_ptr[i]);
        smem_k[w][d0 + i] = __bfloat162float(k_ptr[i]);
        smem_v[w][d0 + i] = __bfloat162float(v_ptr[i]);
    }
    __syncthreads();

    float scores[kW];
    float row_max = -INFINITY;
#pragma unroll
    for (int j = 0; j < kW; ++j) {
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < kDimsPerLane; ++i) {
            dot += q_reg[i] * smem_k[j][d0 + i];
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, mask);
        }
        const float s = dot * softmax_scale;
        scores[j] = s;
        row_max = fmaxf(row_max, s);
    }

    const float safe_max = (row_max == -INFINITY) ? 0.0f : row_max;
    float exp_s[kW];
    float denom = 0.0f;
#pragma unroll
    for (int j = 0; j < kW; ++j) {
        const float e = expf(scores[j] - safe_max);
        exp_s[j] = e;
        denom += e;
    }
    const float lse_b = logf(denom) + safe_max;
    const float inv_denom = 1.0f / denom;

    float o_b[kDimsPerLane] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < kW; ++j) {
        const float p = exp_s[j] * inv_denom;
#pragma unroll
        for (int i = 0; i < kDimsPerLane; ++i) {
            o_b[i] += p * smem_v[j][d0 + i];
        }
    }

    // Wait for upstream sm103_gluon_decode_attention stores to Lse and Out before reading prefix state.
    cudaGridDependencySynchronize();

    const float lse_p = lse[row * lse_stride_t + h];
    __nv_bfloat16* out_ptr = out + row * out_stride_t + h * out_stride_h + d0;
    const bool empty_prefix = (lse_p == -INFINITY);
    const float w_p = empty_prefix ? 0.0f : fast_sigmoid(lse_p - lse_b);

#pragma unroll
    for (int i = 0; i < kDimsPerLane; ++i) {
        const float o_p = empty_prefix ? 0.0f : __bfloat162float(out_ptr[i]);
        const float merged = empty_prefix ? o_b[i] : (w_p * o_p + (1.0f - w_p) * o_b[i]);
        out_ptr[i] = __float2bfloat16(merged);
    }
    cudaTriggerProgrammaticLaunchCompletion();
}

__global__ void dspark_bias_corrected_logits_kernel(
    const __nv_bfloat16* __restrict__ corr,
    const __nv_bfloat16* __restrict__ head_bias,
    const __nv_bfloat16* __restrict__ base,
    __nv_bfloat16* __restrict__ out,
    int64_t corr_stride,
    int64_t base_stride,
    int64_t out_stride,
    float softcap,
    int64_t vocab) {
    const int64_t row = static_cast<int64_t>(blockIdx.y);
    const __nv_bfloat16* corr_row = corr + row * corr_stride;
    const __nv_bfloat16* base_row = base + row * base_stride;
    __nv_bfloat16* out_row = out + row * out_stride;

    const float inv_softcap = 1.0f / softcap;
    const bool vec_ok = ((vocab & 7) == 0) && is_16b_aligned(corr_row) && is_16b_aligned(head_bias)
                        && is_16b_aligned(base_row) && is_16b_aligned(out_row);
    if (vec_ok) {
        const int64_t col8 = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
        if (col8 < vocab) {
            const uint4 corr_u = *reinterpret_cast<const uint4*>(corr_row + col8);
            const uint4 bias_u = *reinterpret_cast<const uint4*>(head_bias + col8);
            const uint4 base_u = *reinterpret_cast<const uint4*>(base_row + col8);
            const __nv_bfloat16* corr_p = reinterpret_cast<const __nv_bfloat16*>(&corr_u);
            const __nv_bfloat16* bias_p = reinterpret_cast<const __nv_bfloat16*>(&bias_u);
            const __nv_bfloat16* base_p = reinterpret_cast<const __nv_bfloat16*>(&base_u);
            uint4 out_u;
            __nv_bfloat16* out_p = reinterpret_cast<__nv_bfloat16*>(&out_u);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const __nv_bfloat16 corr_bf16 =
                    __float2bfloat16(__bfloat162float(corr_p[i]) + __bfloat162float(bias_p[i]));
                const __nv_bfloat16 sum_bf16 =
                    __float2bfloat16(__bfloat162float(base_p[i]) + __bfloat162float(corr_bf16));
                out_p[i] = __float2bfloat16(softcap * tanhf(__bfloat162float(sum_bf16) * inv_softcap));
            }
            *reinterpret_cast<uint4*>(out_row + col8) = out_u;
        }
    } else {
        const int64_t col = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (col < vocab) {
            const __nv_bfloat16 corr_bf16 =
                __float2bfloat16(__bfloat162float(corr_row[col]) + __bfloat162float(head_bias[col]));
            const __nv_bfloat16 sum_bf16 =
                __float2bfloat16(__bfloat162float(base_row[col]) + __bfloat162float(corr_bf16));
            out_row[col] = __float2bfloat16(softcap * tanhf(__bfloat162float(sum_bf16) * inv_softcap));
        }
    }
    cudaTriggerProgrammaticLaunchCompletion();
}

void launch_pack_state_and_embed(
    torch::Tensor state,
    torch::Tensor previous,
    torch::Tensor embed_w,
    torch::Tensor dyn_in,
    int64_t vocab) {
    TORCH_CHECK(state.is_cuda() && previous.is_cuda() && embed_w.is_cuda() && dyn_in.is_cuda(),
                "launch_pack_state_and_embed requires CUDA tensors");
    TORCH_CHECK(state.dtype() == torch::kBFloat16 && embed_w.dtype() == torch::kBFloat16
                    && dyn_in.dtype() == torch::kBFloat16,
                "state, embed_w, and dyn_in must be BF16");
    TORCH_CHECK(previous.scalar_type() == torch::kLong || previous.scalar_type() == torch::kInt,
                "previous must be integer tensor");
    const int64_t rows = previous.numel();
    const int64_t rank = dyn_in.size(-1) / 2;
    if (rows == 0 || rank == 0) {
        return;
    }
    TORCH_CHECK(dyn_in.is_contiguous() && state.stride(-1) == 1 && embed_w.stride(-1) == 1,
                "last dimension of state, embed_w, dyn_in must be contiguous");

    c10::cuda::CUDAGuard guard(dyn_in.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor prev_i64 = (previous.scalar_type() == torch::kLong) ? previous : previous.to(torch::kLong);
    const int64_t prev_stride = prev_i64.dim() > 1 ? prev_i64.stride(0) : prev_i64.stride(0);
    const int64_t state_stride = state.dim() > 1 ? state.stride(0) : rank;
    const bool vec_ok = ((rank & 7) == 0);
    const int64_t units = vec_ok ? (rank / 8) : rank;
    const dim3 block(kDefaultBlockThreads, 1, 1);
    const dim3 grid(static_cast<uint32_t>((units + kDefaultBlockThreads - 1) / kDefaultBlockThreads),
                    static_cast<uint32_t>(rows), 1u);
    launch_pdl_kernel(
        grid,
        block,
        0,
        stream,
        "dspark_pack_state_and_embed_kernel",
        dspark_pack_state_and_embed_kernel,
        reinterpret_cast<const __nv_bfloat16*>(state.data_ptr()),
        prev_i64.data_ptr<int64_t>(),
        reinterpret_cast<const __nv_bfloat16*>(embed_w.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dyn_in.data_ptr()),
        state_stride,
        prev_stride,
        embed_w.stride(0),
        vocab,
        rank);
}

void launch_recurrent_gate_sum3(
    torch::Tensor dyn_proj,
    torch::Tensor hid_proj,
    torch::Tensor ctx_proj,
    torch::Tensor state,
    torch::Tensor state_next,
    torch::Tensor latent) {
    TORCH_CHECK(dyn_proj.is_cuda() && hid_proj.is_cuda() && ctx_proj.is_cuda() && state.is_cuda()
                    && state_next.is_cuda() && latent.is_cuda(),
                "launch_recurrent_gate_sum3 requires CUDA tensors");
    TORCH_CHECK(dyn_proj.dtype() == torch::kFloat32 && hid_proj.dtype() == torch::kFloat32
                    && ctx_proj.dtype() == torch::kFloat32,
                "launch_recurrent_gate_sum3 requires FP32 projections");
    TORCH_CHECK(state.dtype() == torch::kBFloat16 && state_next.dtype() == torch::kBFloat16
                    && latent.dtype() == torch::kBFloat16,
                "launch_recurrent_gate_sum3 requires BF16 state and outputs");
    const int64_t rows = state.size(0);
    const int64_t rank = state.size(1);
    if (rows == 0 || rank == 0) {
        return;
    }
    TORCH_CHECK(dyn_proj.stride(-1) == 1 && hid_proj.stride(-1) == 1 && ctx_proj.stride(-1) == 1
                    && state.stride(-1) == 1 && state_next.stride(-1) == 1 && latent.stride(-1) == 1,
                "launch_recurrent_gate_sum3 tensors must be contiguous in last dim");
    c10::cuda::CUDAGuard guard(latent.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const dim3 block(kDefaultBlockThreads, 1, 1);
    const dim3 grid(static_cast<uint32_t>((rank + kDefaultBlockThreads - 1) / kDefaultBlockThreads),
                    static_cast<uint32_t>(rows), 1u);
    launch_pdl_kernel(
        grid,
        block,
        0,
        stream,
        "dspark_recurrent_gate_sum3_kernel",
        dspark_recurrent_gate_sum3_kernel,
        dyn_proj.data_ptr<float>(),
        hid_proj.data_ptr<float>(),
        ctx_proj.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(state.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(state_next.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(latent.data_ptr()),
        dyn_proj.stride(0),
        hid_proj.stride(0),
        ctx_proj.stride(0),
        state.stride(0),
        state_next.stride(0),
        latent.stride(0),
        rank);
}

void launch_dspark_block8_merge(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor out,
    torch::Tensor lse,
    double softmax_scale) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda() && out.is_cuda() && lse.is_cuda(),
                "launch_dspark_block8_merge requires CUDA tensors");
    TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3 && out.dim() == 3 && lse.dim() == 2,
                "launch_dspark_block8_merge expects [B*8, H, 128] q/out, [B*8, HKV, 128] k/v, [B*8, H] lse");
    const int64_t total_rows = q.size(0);
    TORCH_CHECK(total_rows % 8 == 0 && q.size(2) == 128,
                "dspark_block8_merge requires W=8 and D=128");
    const int64_t b = total_rows / 8;
    const int64_t h = q.size(1);
    const int64_t hkv = k.size(1);
    TORCH_CHECK(h % hkv == 0, "heads must be divisible by kv_heads");
    if (b == 0 || h == 0) {
        return;
    }
    TORCH_CHECK(q.stride(2) == 1 && k.stride(2) == 1 && v.stride(2) == 1 && out.stride(2) == 1 && lse.stride(1) == 1,
                "dspark_block8_merge last dimension must be contiguous");

    c10::cuda::CUDAGuard guard(out.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const dim3 block(256u, 1u, 1u);
    const dim3 grid(static_cast<uint32_t>(b), static_cast<uint32_t>(h), 1u);
    launch_pdl_kernel(
        grid,
        block,
        0,
        stream,
        "dspark_block8_merge_kernel",
        dspark_block8_merge_kernel,
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        lse.data_ptr<float>(),
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        out.stride(0),
        out.stride(1),
        lse.stride(0),
        static_cast<float>(softmax_scale),
        static_cast<int32_t>(h / hkv));
}

void launch_bias_corrected_logits(
    torch::Tensor corr,
    torch::Tensor head_bias,
    torch::Tensor base,
    torch::Tensor out,
    double softcap) {
    TORCH_CHECK(corr.is_cuda() && head_bias.is_cuda() && base.is_cuda() && out.is_cuda(),
                "launch_bias_corrected_logits requires CUDA tensors");
    const int64_t rows = corr.size(0);
    const int64_t vocab = corr.size(1);
    if (rows == 0 || vocab == 0) {
        return;
    }
    TORCH_CHECK(corr.stride(1) == 1 && head_bias.is_contiguous() && base.stride(1) == 1 && out.stride(1) == 1,
                "launch_bias_corrected_logits requires contiguous vocabulary dimension");
    c10::cuda::CUDAGuard guard(out.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool vec_ok = ((vocab & 7) == 0) && ((corr.stride(0) & 7) == 0) && ((base.stride(0) & 7) == 0)
                        && ((out.stride(0) & 7) == 0)
                        && (reinterpret_cast<uintptr_t>(corr.data_ptr()) & 0xfu) == 0u
                        && (reinterpret_cast<uintptr_t>(head_bias.data_ptr()) & 0xfu) == 0u
                        && (reinterpret_cast<uintptr_t>(base.data_ptr()) & 0xfu) == 0u
                        && (reinterpret_cast<uintptr_t>(out.data_ptr()) & 0xfu) == 0u;
    const int64_t units = vec_ok ? (vocab / 8) : vocab;
    const dim3 block(kDefaultBlockThreads, 1, 1);
    const dim3 grid(static_cast<uint32_t>((units + kDefaultBlockThreads - 1) / kDefaultBlockThreads),
                    static_cast<uint32_t>(rows), 1u);
    launch_pdl_kernel(
        grid,
        block,
        0,
        stream,
        "dspark_bias_corrected_logits_kernel",
        dspark_bias_corrected_logits_kernel,
        reinterpret_cast<const __nv_bfloat16*>(corr.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(head_bias.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(base.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        corr.stride(0),
        base.stride(0),
        out.stride(0),
        static_cast<float>(softcap),
        vocab);
}

void launch_fused_recurrent_step(
    torch::Tensor state,
    torch::Tensor previous,
    torch::Tensor embed_w,
    torch::Tensor state_w,
    torch::Tensor hid_proj,
    torch::Tensor ctx_proj,
    torch::Tensor state_next,
    torch::Tensor latent,
    int64_t vocab) {
    TORCH_CHECK(state.is_cuda() && previous.is_cuda() && embed_w.is_cuda() && state_w.is_cuda()
                    && hid_proj.is_cuda() && ctx_proj.is_cuda() && state_next.is_cuda() && latent.is_cuda(),
                "launch_fused_recurrent_step requires CUDA tensors");
    const int64_t rows = state.size(0);
    const int64_t rank = state.size(1);
    if (rows == 0 || rank == 0) {
        return;
    }
    TORCH_CHECK(rank == 256, "launch_fused_recurrent_step requires rank == 256");
    TORCH_CHECK(state_w.is_contiguous() && state_w.size(0) == 768 && state_w.size(1) == 512,
                "launch_fused_recurrent_step requires contiguous [768, 512] state_w");
    TORCH_CHECK(state.stride(-1) == 1 && embed_w.stride(-1) == 1 && hid_proj.stride(-1) == 1
                    && ctx_proj.stride(-1) == 1 && state_next.stride(-1) == 1 && latent.stride(-1) == 1,
                "launch_fused_recurrent_step tensors must be contiguous in last dim");
    c10::cuda::CUDAGuard guard(latent.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor prev_i64 = (previous.scalar_type() == torch::kLong) ? previous : previous.to(torch::kLong);
    const dim3 block(256u, 1u, 1u);
    const dim3 grid(32u, static_cast<uint32_t>(rows), 1u);
    launch_pdl_kernel(
        grid,
        block,
        0,
        stream,
        "dspark_fused_recurrent_step_r256_kernel",
        dspark_fused_recurrent_step_r256_kernel,
        reinterpret_cast<const __nv_bfloat16*>(state.data_ptr()),
        prev_i64.data_ptr<int64_t>(),
        reinterpret_cast<const __nv_bfloat16*>(embed_w.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(state_w.data_ptr()),
        hid_proj.data_ptr<float>(),
        ctx_proj.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(state_next.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(latent.data_ptr()),
        state.stride(0),
        prev_i64.stride(0),
        embed_w.stride(0),
        hid_proj.stride(0),
        ctx_proj.stride(0),
        state_next.stride(0),
        latent.stride(0),
        vocab);
}

}  // namespace flare::sm103_dspark

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_pack_state_and_embed", &flare::sm103_dspark::launch_pack_state_and_embed);
    m.def("launch_recurrent_gate_sum3", &flare::sm103_dspark::launch_recurrent_gate_sum3);
    m.def("launch_fused_recurrent_step", &flare::sm103_dspark::launch_fused_recurrent_step);
    m.def("launch_dspark_block8_merge", &flare::sm103_dspark::launch_dspark_block8_merge);
    m.def("launch_bias_corrected_logits", &flare::sm103_dspark::launch_bias_corrected_logits);
}
