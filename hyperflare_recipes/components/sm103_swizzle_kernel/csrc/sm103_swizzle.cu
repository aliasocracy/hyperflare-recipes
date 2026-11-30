// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

// SM103 Programmatic-Dependent-Launch (PDL) F8_128x4 scale swizzle, BF16->MXFP8 quantizer,
// split-Engram FP8 packer, fused mHC+Engram gate+seam norm kernel, standalone PDL RMSNorm->F8_128x4,
// and PDL 1-pass shifted-mHC seam norm kernel.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {

__device__ __forceinline__ float redux_max_f32(float v) {
    uint32_t u = __float_as_uint(v);
    if (u == 0x80000000u) u = 0u;
    uint32_t ord = u ^ ((u & 0x80000000u) ? 0xffffffffu : 0x80000000u);
    uint32_t best_ord = __reduce_max_sync(0xffffffffu, ord);
    uint32_t best_u = best_ord ^ ((best_ord & 0x80000000u) ? 0x80000000u : 0xffffffffu);
    return __uint_as_float(best_u);
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__global__ void __launch_bounds__(256, 4)
sm103_swizzle_f8_128x4_pdl_kernel(
    const int32_t* __restrict__ src,
    int32_t* __restrict__ dst,
    int64_t src_stride_col,
    int M,
    int K_TILES
) {
    const int kt = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int mb = blockIdx.y;
    const int lane = threadIdx.x & 31;

    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (kt < K_TILES) {
        const int32_t* col_ptr = src + static_cast<int64_t>(kt) * src_stride_col;
        const int r_base = mb * 128 + lane;
        int4 out4;
        out4.x = (r_base + 0 < M) ? col_ptr[r_base + 0] : 0x7F7F7F7F;
        out4.y = (r_base + 32 < M) ? col_ptr[r_base + 32] : 0x7F7F7F7F;
        out4.z = (r_base + 64 < M) ? col_ptr[r_base + 64] : 0x7F7F7F7F;
        out4.w = (r_base + 96 < M) ? col_ptr[r_base + 96] : 0x7F7F7F7F;
        int32_t* tile_dst = dst + (static_cast<int64_t>(mb) * K_TILES + kt) * 128 + lane * 4;
        *reinterpret_cast<int4*>(tile_dst) = out4;
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__global__ void __launch_bounds__(128, 8)
sm103_quantize_bf16_f8_128x4_pdl_kernel(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ Y_fp8,
    int32_t* __restrict__ Y_sf,
    int64_t x_stride_m,
    int M,
    int H,
    int K_TILES
) {
    const int m = blockIdx.x;
    const int kt = blockIdx.y;
    const int warp = threadIdx.x >> 5;  // 0..3 (4 x 32-element groups = 128 cols)
    const int lane = threadIdx.x & 31;
    __shared__ uint32_t s_exp[4];

    asm volatile("griddepcontrol.wait;" ::: "memory");
    const int col = kt * 128 + warp * 32 + lane;
    const float vf = __bfloat162float(X[static_cast<int64_t>(m) * x_stride_m + col]);
    const float amax = redux_max_f32(fabsf(vf));
    const float raw_sf = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
    const uint32_t exp_u8 = ((__float_as_uint(raw_sf) + 0x7FFFFFu) >> 23) & 0xFFu;
    const float scale_f = __uint_as_float(exp_u8 << 23);
    const uint32_t q = static_cast<uint8_t>(
        __nv_cvt_float_to_fp8(vf / scale_f, __NV_SATFINITE, __NV_E4M3));

    uint32_t pack = q;
    pack |= __shfl_down_sync(0xffffffffu, q, 1) << 8;
    pack |= __shfl_down_sync(0xffffffffu, q, 2) << 16;
    pack |= __shfl_down_sync(0xffffffffu, q, 3) << 24;
    if ((lane & 3) == 0) {
        reinterpret_cast<uint32_t*>(Y_fp8 + static_cast<int64_t>(m) * H + kt * 128 + warp * 32)[lane >> 2] = pack;
    }
    if (lane == 0) {
        s_exp[warp] = exp_u8;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t packed_sf = s_exp[0] | (s_exp[1] << 8) | (s_exp[2] << 16) | (s_exp[3] << 24);
        const int64_t dst_off = (static_cast<int64_t>(m / 128) * K_TILES + kt) * 128
                                + (m & 31) * 4 + ((m & 127) >> 5);
        Y_sf[dst_off] = static_cast<int32_t>(packed_sf);
    }
    if ((M & 127) != 0 && m == 0) {
        const int in_tile = threadIdx.x;  // 0..127
        if (in_tile >= (M & 127)) {
            const int64_t tail_off = (static_cast<int64_t>(M / 128) * K_TILES + kt) * 128
                                     + (in_tile & 31) * 4 + (in_tile >> 5);
            Y_sf[tail_off] = 0x7F7F7F7F;
        }
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Fused BF16 RMSNorm -> E4M3 FP8 + F8_128x4 swizzled UE8M0 scales (+ optional BF16 output).
// Supports any H > 0 with H % 128 == 0; caches X in dynamic shared memory when H <= 16384.
__global__ void __launch_bounds__(256, 4)
sm103_rmsnorm_f8_128x4_pdl_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    uint8_t* __restrict__ Y_fp8,
    int32_t* __restrict__ Y_sf,
    __nv_bfloat16* __restrict__ Y_bf16,
    int64_t x_stride_m,
    float eps,
    float out_scale,
    int M,
    int H,
    int use_smem_cache
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int K_TILES = H >> 7;

    extern __shared__ __align__(16) __nv_bfloat16 s_x[];
    __shared__ float s_red[8];
    __shared__ float s_rstd;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif

    const __nv_bfloat16* xm = X + static_cast<int64_t>(m) * x_stride_m;
    const bool vec_aligned =
        ((reinterpret_cast<uintptr_t>(xm) & 15u) == 0u) && ((x_stride_m & 7) == 0);

    float sum_sq = 0.0f;
    if (vec_aligned) {
        for (int col = tid * 8; col < H; col += 256 * 8) {
            const uint4 x_u4 = *reinterpret_cast<const uint4*>(xm + col);
            if (use_smem_cache != 0) {
                *reinterpret_cast<uint4*>(s_x + col) = x_u4;
            }
            const __nv_bfloat16* x_b = reinterpret_cast<const __nv_bfloat16*>(&x_u4);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float xf = __bfloat162float(x_b[i]);
                sum_sq += xf * xf;
            }
        }
    } else {
        for (int col = tid; col < H; col += 256) {
            const __nv_bfloat16 xb = xm[col];
            if (use_smem_cache != 0) {
                s_x[col] = xb;
            }
            const float xf = __bfloat162float(xb);
            sum_sq += xf * xf;
        }
    }

    const float w_sum = warp_sum_f32(sum_sq);
    if (lane == 0) {
        s_red[warp] = w_sum;
    }
    __syncthreads();

    if (tid == 0) {
        float total_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            total_sq += s_red[w];
        }
        s_rstd = rsqrtf(total_sq * (1.0f / static_cast<float>(H)) + eps) * out_scale;
    }
    __syncthreads();

    const float rstd = s_rstd;
    const __nv_bfloat16* x_src = (use_smem_cache != 0) ? s_x : xm;
    __nv_bfloat16* y_bf16_m = (Y_bf16 != nullptr) ? (Y_bf16 + static_cast<int64_t>(m) * H) : nullptr;
    uint8_t* y_fp8_m = Y_fp8 + static_cast<int64_t>(m) * H;
    const int64_t m_tile_base = (static_cast<int64_t>(m / 128) * K_TILES) * 128
                                + (m & 31) * 4 + ((m & 127) >> 5);

    for (int kt = warp; kt < K_TILES; kt += 8) {
        uint32_t packed_sf = 0u;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int grp = kt * 4 + g;
            const int col = grp * 32 + lane;
            const float xf = __bfloat162float(x_src[col]);
            const float wf = __bfloat162float(W[col]);
            const __nv_bfloat16 yb = __float2bfloat16_rn(xf * rstd * wf);
            if (y_bf16_m != nullptr) {
                y_bf16_m[col] = yb;
            }

            const float yf = __bfloat162float(yb);
            const float amax = redux_max_f32(fabsf(yf));
            const float raw_sf = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
            const uint32_t exp_u8 = ((__float_as_uint(raw_sf) + 0x7FFFFFu) >> 23) & 0xFFu;
            const float scale_f = __uint_as_float(exp_u8 << 23);
            const uint32_t q = static_cast<uint8_t>(
                __nv_cvt_float_to_fp8(yf / scale_f, __NV_SATFINITE, __NV_E4M3));

            uint32_t pack = q;
            pack |= __shfl_down_sync(0xffffffffu, q, 1) << 8;
            pack |= __shfl_down_sync(0xffffffffu, q, 2) << 16;
            pack |= __shfl_down_sync(0xffffffffu, q, 3) << 24;
            if ((lane & 3) == 0) {
                reinterpret_cast<uint32_t*>(y_fp8_m + grp * 32)[lane >> 2] = pack;
            }
            packed_sf |= (exp_u8 << (g * 8));
        }
        if (lane == 0) {
            Y_sf[m_tile_base + static_cast<int64_t>(kt) * 128] = static_cast<int32_t>(packed_sf);
        }
    }

    if ((M & 127) != 0 && m == 0) {
        const int tail_start = M & 127;
        const int64_t tail_tile_base = static_cast<int64_t>(M / 128) * K_TILES * 128;
        for (int idx = tid; idx < 128 * K_TILES; idx += 256) {
            const int in_tile = idx & 127;
            const int kt = idx >> 7;
            if (in_tile >= tail_start) {
                const int64_t tail_off = tail_tile_base + static_cast<int64_t>(kt) * 128
                                         + (in_tile & 31) * 4 + (in_tile >> 5);
                Y_sf[tail_off] = 0x7F7F7F7F;
            }
        }
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Fused 1-pass shifted-mHC pre-mix + RMSNorm + E4M3 FP8 cast + scale layout writer.
// Specialised for hidden_size == 5120, hc_mult == 4.
// mode == 0: F8_128x4 swizzled Y_sf (with 0x7F7F7F7F tail padding when M % 128 != 0).
// mode == 1: MegaMoE routed Y_sf (strided [M, 40]) + optional Y_shared_sf (shared_block_m > 0).
__global__ void __launch_bounds__(256, 4)
sm103_mhc_seam_1pass_pdl_kernel(
    const __nv_bfloat16* __restrict__ X,         // [M, 5120]
    const __nv_bfloat16* __restrict__ Res,       // [M, 4, 5120]
    const float* __restrict__ PrevPre,           // [M, 4]
    const float* __restrict__ PostMix,           // [M, 4]
    const float* __restrict__ Comb,              // [M, 4, 4]
    const __nv_bfloat16* __restrict__ WNorm,     // [5120]
    __nv_bfloat16* __restrict__ YBf16,           // [M, 5120]
    uint8_t* __restrict__ YFp8,                  // [M, 5120]
    int32_t* __restrict__ YSf,                   // F8_128x4 or routed SF
    int32_t* __restrict__ YSharedSf,             // optional MegaMoE shared SF
    int64_t r_sf_stride_m,
    int64_t r_sf_stride_k,
    int64_t s_sf_stride_m,
    int64_t s_sf_stride_k,
    float norm_eps,
    float out_scale,
    int M,
    int mode,
    int shared_block_m
) {
    constexpr int H = 5120;
    constexpr int K_TILES = H / 128;  // 40
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) __nv_bfloat16 s_hin[H];
    __shared__ float s_red[8];
    __shared__ float s_rstd;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif

    const float p0 = PrevPre[m * 4 + 0];
    const float p1 = PrevPre[m * 4 + 1];
    const float p2 = PrevPre[m * 4 + 2];
    const float p3 = PrevPre[m * 4 + 3];

    const float po0 = PostMix[m * 4 + 0];
    const float po1 = PostMix[m * 4 + 1];
    const float po2 = PostMix[m * 4 + 2];
    const float po3 = PostMix[m * 4 + 3];

    const float* cm = Comb + m * 16;
    const float c00 = cm[0],  c01 = cm[1],  c02 = cm[2],  c03 = cm[3];
    const float c10 = cm[4],  c11 = cm[5],  c12 = cm[6],  c13 = cm[7];
    const float c20 = cm[8],  c21 = cm[9],  c22 = cm[10], c23 = cm[11];
    const float c30 = cm[12], c31 = cm[13], c32 = cm[14], c33 = cm[15];

    const __nv_bfloat16* xm = X + static_cast<int64_t>(m) * H;
    const __nv_bfloat16* rm = Res + static_cast<int64_t>(m) * (4 * H);

    float hin_sq = 0.0f;
    for (int col = tid * 8; col < H; col += 256 * 8) {
        const uint4 x_u4 = *reinterpret_cast<const uint4*>(xm + col);
        const uint4 r0_u4 = *reinterpret_cast<const uint4*>(rm + 0 * H + col);
        const uint4 r1_u4 = *reinterpret_cast<const uint4*>(rm + 1 * H + col);
        const uint4 r2_u4 = *reinterpret_cast<const uint4*>(rm + 2 * H + col);
        const uint4 r3_u4 = *reinterpret_cast<const uint4*>(rm + 3 * H + col);

        const __nv_bfloat16* x_b = reinterpret_cast<const __nv_bfloat16*>(&x_u4);
        const __nv_bfloat16* r0_b = reinterpret_cast<const __nv_bfloat16*>(&r0_u4);
        const __nv_bfloat16* r1_b = reinterpret_cast<const __nv_bfloat16*>(&r1_u4);
        const __nv_bfloat16* r2_b = reinterpret_cast<const __nv_bfloat16*>(&r2_u4);
        const __nv_bfloat16* r3_b = reinterpret_cast<const __nv_bfloat16*>(&r3_u4);

        uint4 hin_u4;
        __nv_bfloat16* hin_b = reinterpret_cast<__nv_bfloat16*>(&hin_u4);

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float xf = __bfloat162float(x_b[i]);
            const float rf0 = __bfloat162float(r0_b[i]);
            const float rf1 = __bfloat162float(r1_b[i]);
            const float rf2 = __bfloat162float(r2_b[i]);
            const float rf3 = __bfloat162float(r3_b[i]);
            const float nr0 = __bfloat162float(__float2bfloat16_rn(
                po0 * xf + c00 * rf0 + c10 * rf1 + c20 * rf2 + c30 * rf3));
            const float nr1 = __bfloat162float(__float2bfloat16_rn(
                po1 * xf + c01 * rf0 + c11 * rf1 + c21 * rf2 + c31 * rf3));
            const float nr2 = __bfloat162float(__float2bfloat16_rn(
                po2 * xf + c02 * rf0 + c12 * rf1 + c22 * rf2 + c32 * rf3));
            const float nr3 = __bfloat162float(__float2bfloat16_rn(
                po3 * xf + c03 * rf0 + c13 * rf1 + c23 * rf2 + c33 * rf3));
            const __nv_bfloat16 hb = __float2bfloat16_rn(
                p0 * nr0 + p1 * nr1 + p2 * nr2 + p3 * nr3);
            hin_b[i] = hb;
            const float hf = __bfloat162float(hb);
            hin_sq += hf * hf;
        }
        *reinterpret_cast<uint4*>(&s_hin[col]) = hin_u4;
    }

    const float whin = warp_sum_f32(hin_sq);
    if (lane == 0) {
        s_red[warp] = whin;
    }
    __syncthreads();

    if (tid == 0) {
        float total_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            total_sq += s_red[w];
        }
        s_rstd = rsqrtf(total_sq * (1.0f / static_cast<float>(H)) + norm_eps) * out_scale;
    }
    __syncthreads();

    const float rstd = s_rstd;
    __nv_bfloat16* y_bf16_m = YBf16 + static_cast<int64_t>(m) * H;
    uint8_t* y_fp8_m = YFp8 + static_cast<int64_t>(m) * H;
    const int64_t m_tile_base = (static_cast<int64_t>(m / 128) * K_TILES) * 128
                                + (m & 31) * 4 + ((m & 127) >> 5);
    int64_t shared_dst_row = 0;
    if (mode != 0 && shared_block_m > 0) {
        const int aligned_block_m = ((shared_block_m + 127) / 128) * 128;
        const int blk = m / shared_block_m;
        const int in_blk = m % shared_block_m;
        shared_dst_row = static_cast<int64_t>(blk) * aligned_block_m
                         + (in_blk / 128) * 128
                         + (in_blk & 31) * 4
                         + ((in_blk & 127) >> 5);
    }

    for (int kt = warp; kt < K_TILES; kt += 8) {
        uint32_t packed_sf = 0u;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int grp = kt * 4 + g;
            const int col = grp * 32 + lane;
            const float hf = __bfloat162float(s_hin[col]);
            const float wf = __bfloat162float(WNorm[col]);
            const __nv_bfloat16 yb = __float2bfloat16_rn(hf * rstd * wf);
            y_bf16_m[col] = yb;

            const float yf = __bfloat162float(yb);
            const float amax = redux_max_f32(fabsf(yf));
            const float raw_sf = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
            const uint32_t exp_u8 = ((__float_as_uint(raw_sf) + 0x7FFFFFu) >> 23) & 0xFFu;
            const float scale_f = __uint_as_float(exp_u8 << 23);
            const uint32_t q = static_cast<uint8_t>(
                __nv_cvt_float_to_fp8(yf / scale_f, __NV_SATFINITE, __NV_E4M3));

            uint32_t pack = q;
            pack |= __shfl_down_sync(0xffffffffu, q, 1) << 8;
            pack |= __shfl_down_sync(0xffffffffu, q, 2) << 16;
            pack |= __shfl_down_sync(0xffffffffu, q, 3) << 24;
            if ((lane & 3) == 0) {
                reinterpret_cast<uint32_t*>(y_fp8_m + grp * 32)[lane >> 2] = pack;
            }
            packed_sf |= (exp_u8 << (g * 8));
        }
        if (lane == 0) {
            if (mode == 0) {
                YSf[m_tile_base + static_cast<int64_t>(kt) * 128] = static_cast<int32_t>(packed_sf);
            } else {
                YSf[static_cast<int64_t>(m) * r_sf_stride_m + static_cast<int64_t>(kt) * r_sf_stride_k] =
                    static_cast<int32_t>(packed_sf);
                if (shared_block_m > 0 && YSharedSf != nullptr) {
                    YSharedSf[shared_dst_row * s_sf_stride_m + static_cast<int64_t>(kt) * s_sf_stride_k] =
                        static_cast<int32_t>(packed_sf);
                }
            }
        }
    }

    if (mode == 0 && (M & 127) != 0 && m == 0) {
        const int tail_start = M & 127;
        const int64_t tail_tile_base = static_cast<int64_t>(M / 128) * K_TILES * 128;
        for (int idx = tid; idx < 128 * K_TILES; idx += 256) {
            const int in_tile = idx & 127;
            const int kt = idx >> 7;
            if (in_tile >= tail_start) {
                const int64_t tail_off = tail_tile_base + static_cast<int64_t>(kt) * 128
                                         + (in_tile & 31) * 4 + (in_tile >> 5);
                YSf[tail_off] = 0x7F7F7F7F;
            }
        }
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__global__ void __launch_bounds__(256, 4)
sm103_pack_engram_f8_pdl_kernel(
    const uint8_t* __restrict__ v0,
    const uint8_t* __restrict__ v1,
    const int32_t* __restrict__ s0,
    const int32_t* __restrict__ s1,
    const bool* __restrict__ valid,
    uint8_t* __restrict__ v_out,
    int32_t* __restrict__ sf_out,
    int M,
    int k0,
    int k1,
    int aligned_m,
    int swizzle_128x4
) {
    const int total_k = k0 + k1;
    const int vec_per_row = total_k >> 4;  // 16 bytes per uint4
    const int kt0 = k0 >> 7;
    const int kt1 = k1 >> 7;
    const int total_kt = kt0 + kt1;
    const int64_t total_vecs = static_cast<int64_t>(M) * vec_per_row;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    asm volatile("griddepcontrol.wait;" ::: "memory");

    for (int64_t idx = tid; idx < total_vecs; idx += stride) {
        const int r = static_cast<int>(idx / vec_per_row);
        const int col = static_cast<int>((idx % vec_per_row) << 4);
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (valid[r]) {
            if (col < k0) {
                val = *reinterpret_cast<const uint4*>(v0 + static_cast<int64_t>(r) * k0 + col);
            } else {
                val = *reinterpret_cast<const uint4*>(v1 + static_cast<int64_t>(r) * k1 + (col - k0));
            }
        }
        *reinterpret_cast<uint4*>(v_out + static_cast<int64_t>(r) * total_k + col) = val;
    }

    if (swizzle_128x4 != 0) {
        const int m_blocks = (M + 127) >> 7;
        const int64_t total_sf = static_cast<int64_t>(m_blocks) * total_kt * 128;
        for (int64_t idx = tid; idx < total_sf; idx += stride) {
            const int rem = static_cast<int>(idx & 127);
            const int tile = static_cast<int>(idx >> 7);
            const int mb = tile / total_kt;
            const int kt = tile % total_kt;
            const int in_tile = ((rem & 3) << 5) | (rem >> 2);
            const int r = (mb << 7) + in_tile;
            int32_t out_sf = 0x7F7F7F7F;
            if (r < M) {
                if (!valid[r]) {
                    out_sf = 0;
                } else if (kt < kt0) {
                    out_sf = s0[static_cast<int64_t>(r) * kt0 + kt];
                } else {
                    out_sf = s1[static_cast<int64_t>(r) * kt1 + (kt - kt0)];
                }
            }
            sf_out[idx] = out_sf;
        }
    } else {
        const int64_t total_sf = static_cast<int64_t>(total_kt) * aligned_m;
        for (int64_t idx = tid; idx < total_sf; idx += stride) {
            const int kt = static_cast<int>(idx / aligned_m);
            const int r = static_cast<int>(idx % aligned_m);
            int32_t out_sf = 0;
            if (r < M && valid[r]) {
                if (kt < kt0) {
                    out_sf = s0[static_cast<int64_t>(r) * kt0 + kt];
                } else {
                    out_sf = s1[static_cast<int64_t>(r) * kt1 + (kt - kt0)];
                }
            }
            sf_out[idx] = out_sf;
        }
    }

    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Fused mhc_post + engram_gate (+ optional shifted-mHC pre-mix + RMSNorm + F8_128x4 cast).
// Specialised for hidden_size == 5120, hc_mult == 4.
__global__ void __launch_bounds__(256, 4)
sm103_engram_mhc_post_gate_seam_5120_pdl_kernel(
    const __nv_bfloat16* __restrict__ X,            // [M, 5120]
    const __nv_bfloat16* __restrict__ Res,          // [M, 4, 5120]
    const float* __restrict__ PrevPre,              // [M, 4] (may be nullptr when seam_mode == 0)
    const float* __restrict__ PostMix,              // [M, 4]
    const float* __restrict__ Comb,                 // [M, 4, 4]
    const __nv_bfloat16* __restrict__ KV,           // [M, 5, 5120]
    const float* __restrict__ WeightFused,          // [4, 5120]
    const bool* __restrict__ ImageMask,             // [M] or nullptr
    const __nv_bfloat16* __restrict__ WNorm,        // [5120] (may be nullptr when seam_mode == 0)
    __nv_bfloat16* __restrict__ GatedRes,           // [M, 4, 5120]
    __nv_bfloat16* __restrict__ YBf16,              // [M, 5120] (when seam_mode != 0)
    uint8_t* __restrict__ YFp8,                     // [M, 5120] (when seam_mode != 0)
    int32_t* __restrict__ YSf,                      // F8_128x4 (when seam_mode != 0)
    float eng_eps,
    float clamp_val,
    float norm_eps,
    float out_scale,
    int M,
    int seam_mode
) {
    constexpr int H = 5120;
    constexpr int K_TILES = H / 128;  // 40
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) __nv_bfloat16 s_u[4][H];
    __shared__ float s_red[8][12];
    __shared__ float s_gate[4];
    __shared__ float s_rstd_attn;
    __shared__ uint32_t s_exp[H / 32];  // 160

    asm volatile("griddepcontrol.wait;" ::: "memory");

    const float po0 = PostMix[m * 4 + 0];
    const float po1 = PostMix[m * 4 + 1];
    const float po2 = PostMix[m * 4 + 2];
    const float po3 = PostMix[m * 4 + 3];

    const float* cm = Comb + m * 16;
    const float c00 = cm[0],  c01 = cm[1],  c02 = cm[2],  c03 = cm[3];
    const float c10 = cm[4],  c11 = cm[5],  c12 = cm[6],  c13 = cm[7];
    const float c20 = cm[8],  c21 = cm[9],  c22 = cm[10], c23 = cm[11];
    const float c30 = cm[12], c31 = cm[13], c32 = cm[14], c33 = cm[15];

    const bool is_img = (ImageMask != nullptr) && ImageMask[m];

    float sx[4] = {0.f, 0.f, 0.f, 0.f};
    float sk[4] = {0.f, 0.f, 0.f, 0.f};
    float dt[4] = {0.f, 0.f, 0.f, 0.f};

    const __nv_bfloat16* xm = X + static_cast<int64_t>(m) * H;
    const __nv_bfloat16* rm = Res + static_cast<int64_t>(m) * (4 * H);
    const __nv_bfloat16* kvm = KV + static_cast<int64_t>(m) * (5 * H);

    for (int col = tid * 8; col < H; col += 256 * 8) {
        const uint4 x_u4 = *reinterpret_cast<const uint4*>(xm + col);
        const uint4 r0_u4 = *reinterpret_cast<const uint4*>(rm + 0 * H + col);
        const uint4 r1_u4 = *reinterpret_cast<const uint4*>(rm + 1 * H + col);
        const uint4 r2_u4 = *reinterpret_cast<const uint4*>(rm + 2 * H + col);
        const uint4 r3_u4 = *reinterpret_cast<const uint4*>(rm + 3 * H + col);

        const __nv_bfloat16* x_b = reinterpret_cast<const __nv_bfloat16*>(&x_u4);
        const __nv_bfloat16* r0_b = reinterpret_cast<const __nv_bfloat16*>(&r0_u4);
        const __nv_bfloat16* r1_b = reinterpret_cast<const __nv_bfloat16*>(&r1_u4);
        const __nv_bfloat16* r2_b = reinterpret_cast<const __nv_bfloat16*>(&r2_u4);
        const __nv_bfloat16* r3_b = reinterpret_cast<const __nv_bfloat16*>(&r3_u4);

        uint4 u_out[4];
        __nv_bfloat16* u0_b = reinterpret_cast<__nv_bfloat16*>(&u_out[0]);
        __nv_bfloat16* u1_b = reinterpret_cast<__nv_bfloat16*>(&u_out[1]);
        __nv_bfloat16* u2_b = reinterpret_cast<__nv_bfloat16*>(&u_out[2]);
        __nv_bfloat16* u3_b = reinterpret_cast<__nv_bfloat16*>(&u_out[3]);

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float xf = __bfloat162float(x_b[i]);
            const float rf0 = __bfloat162float(r0_b[i]);
            const float rf1 = __bfloat162float(r1_b[i]);
            const float rf2 = __bfloat162float(r2_b[i]);
            const float rf3 = __bfloat162float(r3_b[i]);
            u0_b[i] = __float2bfloat16_rn(po0 * xf + c00 * rf0 + c10 * rf1 + c20 * rf2 + c30 * rf3);
            u1_b[i] = __float2bfloat16_rn(po1 * xf + c01 * rf0 + c11 * rf1 + c21 * rf2 + c31 * rf3);
            u2_b[i] = __float2bfloat16_rn(po2 * xf + c02 * rf0 + c12 * rf1 + c22 * rf2 + c32 * rf3);
            u3_b[i] = __float2bfloat16_rn(po3 * xf + c03 * rf0 + c13 * rf1 + c23 * rf2 + c33 * rf3);
        }

        *reinterpret_cast<uint4*>(&s_u[0][col]) = u_out[0];
        *reinterpret_cast<uint4*>(&s_u[1][col]) = u_out[1];
        *reinterpret_cast<uint4*>(&s_u[2][col]) = u_out[2];
        *reinterpret_cast<uint4*>(&s_u[3][col]) = u_out[3];

        if (!is_img) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint4 k_u4 = *reinterpret_cast<const uint4*>(kvm + s * H + col);
                const float4 wf_lo = *reinterpret_cast<const float4*>(WeightFused + s * H + col);
                const float4 wf_hi = *reinterpret_cast<const float4*>(WeightFused + s * H + col + 4);
                const __nv_bfloat16* k_b = reinterpret_cast<const __nv_bfloat16*>(&k_u4);
                const __nv_bfloat16* us_b = reinterpret_cast<const __nv_bfloat16*>(&u_out[s]);
                const float wf_arr[8] = {
                    wf_lo.x, wf_lo.y, wf_lo.z, wf_lo.w,
                    wf_hi.x, wf_hi.y, wf_hi.z, wf_hi.w
                };
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float uf = __bfloat162float(us_b[i]);
                    const float kf = __bfloat162float(k_b[i]);
                    sx[s] += uf * uf;
                    sk[s] += kf * kf;
                    dt[s] += uf * wf_arr[i] * kf;
                }
            }
        }
    }

    if (!is_img) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float wsx = warp_sum_f32(sx[s]);
            const float wsk = warp_sum_f32(sk[s]);
            const float wdt = warp_sum_f32(dt[s]);
            if (lane == 0) {
                s_red[warp][s] = wsx;
                s_red[warp][4 + s] = wsk;
                s_red[warp][8 + s] = wdt;
            }
        }
    }
    __syncthreads();

    if (tid < 4) {
        if (is_img) {
            s_gate[tid] = 0.0f;
        } else {
            float tsx = 0.f, tsk = 0.f, tdt = 0.f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                tsx += s_red[w][tid];
                tsk += s_red[w][4 + tid];
                tdt += s_red[w][8 + tid];
            }
            const float rx = rsqrtf(tsx * (1.0f / H) + eng_eps);
            const float rk = rsqrtf(tsk * (1.0f / H) + eng_eps);
            const float z = tdt * rx * rk * rsqrtf(static_cast<float>(H));
            const float mag = fmaxf(fabsf(z), clamp_val);
            const float sr = copysignf(sqrtf(mag), z);
            s_gate[tid] = 1.0f / (1.0f + expf(-sr));
        }
    }
    __syncthreads();

    const float g0 = s_gate[0], g1 = s_gate[1], g2 = s_gate[2], g3 = s_gate[3];
    const float p0 = (seam_mode != 0) ? PrevPre[m * 4 + 0] : 0.f;
    const float p1 = (seam_mode != 0) ? PrevPre[m * 4 + 1] : 0.f;
    const float p2 = (seam_mode != 0) ? PrevPre[m * 4 + 2] : 0.f;
    const float p3 = (seam_mode != 0) ? PrevPre[m * 4 + 3] : 0.f;

    __nv_bfloat16* grm = GatedRes + static_cast<int64_t>(m) * (4 * H);
    float hin_sq = 0.f;

    for (int col = tid * 8; col < H; col += 256 * 8) {
        uint4 u0_u4 = *reinterpret_cast<const uint4*>(&s_u[0][col]);
        uint4 u1_u4 = *reinterpret_cast<const uint4*>(&s_u[1][col]);
        uint4 u2_u4 = *reinterpret_cast<const uint4*>(&s_u[2][col]);
        uint4 u3_u4 = *reinterpret_cast<const uint4*>(&s_u[3][col]);

        if (!is_img) {
            const uint4 v_u4 = *reinterpret_cast<const uint4*>(kvm + 4 * H + col);
            const __nv_bfloat16* v_b = reinterpret_cast<const __nv_bfloat16*>(&v_u4);
            __nv_bfloat16* u0_b = reinterpret_cast<__nv_bfloat16*>(&u0_u4);
            __nv_bfloat16* u1_b = reinterpret_cast<__nv_bfloat16*>(&u1_u4);
            __nv_bfloat16* u2_b = reinterpret_cast<__nv_bfloat16*>(&u2_u4);
            __nv_bfloat16* u3_b = reinterpret_cast<__nv_bfloat16*>(&u3_u4);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float vf = __bfloat162float(v_b[i]);
                u0_b[i] = __float2bfloat16_rn(__bfloat162float(u0_b[i]) + g0 * vf);
                u1_b[i] = __float2bfloat16_rn(__bfloat162float(u1_b[i]) + g1 * vf);
                u2_b[i] = __float2bfloat16_rn(__bfloat162float(u2_b[i]) + g2 * vf);
                u3_b[i] = __float2bfloat16_rn(__bfloat162float(u3_b[i]) + g3 * vf);
            }
        }

        *reinterpret_cast<uint4*>(grm + 0 * H + col) = u0_u4;
        *reinterpret_cast<uint4*>(grm + 1 * H + col) = u1_u4;
        *reinterpret_cast<uint4*>(grm + 2 * H + col) = u2_u4;
        *reinterpret_cast<uint4*>(grm + 3 * H + col) = u3_u4;

        if (seam_mode != 0) {
            const __nv_bfloat16* g0_b = reinterpret_cast<const __nv_bfloat16*>(&u0_u4);
            const __nv_bfloat16* g1_b = reinterpret_cast<const __nv_bfloat16*>(&u1_u4);
            const __nv_bfloat16* g2_b = reinterpret_cast<const __nv_bfloat16*>(&u2_u4);
            const __nv_bfloat16* g3_b = reinterpret_cast<const __nv_bfloat16*>(&u3_u4);
            uint4 hin_u4;
            __nv_bfloat16* hin_b = reinterpret_cast<__nv_bfloat16*>(&hin_u4);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const __nv_bfloat16 hb = __float2bfloat16_rn(
                    p0 * __bfloat162float(g0_b[i]) +
                    p1 * __bfloat162float(g1_b[i]) +
                    p2 * __bfloat162float(g2_b[i]) +
                    p3 * __bfloat162float(g3_b[i]));
                hin_b[i] = hb;
                const float hf = __bfloat162float(hb);
                hin_sq += hf * hf;
            }
            // Safe in-place reuse: every thread has already consumed its own s_u[0..3][col..col+7].
            *reinterpret_cast<uint4*>(&s_u[0][col]) = hin_u4;
        }
    }

    if (seam_mode != 0) {
        const float whin = warp_sum_f32(hin_sq);
        if (lane == 0) {
            s_red[warp][0] = whin;
        }
        __syncthreads();
        if (tid == 0) {
            float total_sq = 0.f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                total_sq += s_red[w][0];
            }
            s_rstd_attn = rsqrtf(total_sq * (1.0f / H) + norm_eps) * out_scale;
        }
        __syncthreads();

        const float rstd_attn = s_rstd_attn;
        __nv_bfloat16* y_bf16_m = YBf16 + static_cast<int64_t>(m) * H;
        uint8_t* y_fp8_m = YFp8 + static_cast<int64_t>(m) * H;

        for (int grp = warp; grp < (H / 32); grp += 8) {
            const int col = grp * 32 + lane;
            const float hf = __bfloat162float(s_u[0][col]);
            const float wf = __bfloat162float(WNorm[col]);
            const __nv_bfloat16 yb = __float2bfloat16_rn(hf * rstd_attn * wf);
            y_bf16_m[col] = yb;

            const float yf = __bfloat162float(yb);
            const float amax = redux_max_f32(fabsf(yf));
            const float raw_sf = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
            const uint32_t exp_u8 = ((__float_as_uint(raw_sf) + 0x7FFFFFu) >> 23) & 0xFFu;
            const float scale_f = __uint_as_float(exp_u8 << 23);
            const uint32_t q = static_cast<uint8_t>(
                __nv_cvt_float_to_fp8(yf / scale_f, __NV_SATFINITE, __NV_E4M3));

            uint32_t pack = q;
            pack |= __shfl_down_sync(0xffffffffu, q, 1) << 8;
            pack |= __shfl_down_sync(0xffffffffu, q, 2) << 16;
            pack |= __shfl_down_sync(0xffffffffu, q, 3) << 24;
            if ((lane & 3) == 0) {
                reinterpret_cast<uint32_t*>(y_fp8_m + grp * 32)[lane >> 2] = pack;
            }
            if (lane == 0) {
                s_exp[grp] = exp_u8;
            }
        }
        __syncthreads();

        if (tid < K_TILES) {
            const uint32_t packed_sf =
                s_exp[tid * 4 + 0] |
                (s_exp[tid * 4 + 1] << 8) |
                (s_exp[tid * 4 + 2] << 16) |
                (s_exp[tid * 4 + 3] << 24);
            const int64_t dst_off = (static_cast<int64_t>(m / 128) * K_TILES + tid) * 128
                                    + (m & 31) * 4 + ((m & 127) >> 5);
            YSf[dst_off] = static_cast<int32_t>(packed_sf);
        }
        if ((M & 127) != 0 && m == 0) {
            for (int idx = tid; idx < 128 * K_TILES; idx += 256) {
                const int in_tile = idx & 127;
                const int kt = idx >> 7;
                if (in_tile >= (M & 127)) {
                    const int64_t tail_off = (static_cast<int64_t>(M / 128) * K_TILES + kt) * 128
                                             + (in_tile & 31) * 4 + (in_tile >> 5);
                    YSf[tail_off] = 0x7F7F7F7F;
                }
            }
        }
    }

    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__global__ void __launch_bounds__(256, 4)
sm103_stage_engram_split4_kernel(
    const int32_t* __restrict__ hashes,
    int64_t* __restrict__ req0,
    int64_t* __restrict__ req1,
    int64_t* __restrict__ req2,
    int64_t* __restrict__ req3,
    int64_t* __restrict__ mb0,
    int64_t* __restrict__ mb1,
    int64_t* __restrict__ mb2,
    int64_t* __restrict__ mb3,
    bool* __restrict__ valid0,
    bool* __restrict__ valid1,
    int tokens,
    int64_t row_start_l0_p1,
    int64_t row_start_l1_p1
) {
    const int lane = threadIdx.x & 31;
    const int tok = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int layer_ord = blockIdx.y;  // 0 or 1
    if (tok >= tokens) return;

    const int32_t h = (lane < 24)
        ? hashes[(static_cast<int64_t>(layer_ord) * tokens + tok) * 24 + lane]
        : -1;
    const uint32_t any_valid = __ballot_sync(0xffffffffu, h >= 0);
    if (lane == 0) {
        (layer_ord == 0 ? valid0 : valid1)[tok] = (any_valid != 0u);
    }

    const int32_t h_p1 = __shfl_sync(0xffffffffu, h, lane < 12 ? (lane + 12) : 0);
    if (lane < 24) {
        int64_t* r_p0 = (layer_ord == 0) ? req0 : req2;
        int64_t* r_p1 = (layer_ord == 0) ? req1 : req3;
        int64_t* m_p0 = (layer_ord == 0) ? mb0 : mb2;
        int64_t* m_p1 = (layer_ord == 0) ? mb1 : mb3;
        const int64_t off_p1 = (layer_ord == 0) ? row_start_l0_p1 : row_start_l1_p1;

        if (lane < 12) {
            const int64_t v_p0 = (h >= 0) ? static_cast<int64_t>(h) : -1LL;
            const int64_t v_p1 = (h_p1 >= 0) ? (static_cast<int64_t>(h_p1) - off_p1) : -1LL;
            const int64_t idx = static_cast<int64_t>(tok) * 12 + lane;
            r_p0[idx] = v_p0;
            m_p0[idx] = v_p0;
            r_p1[idx] = v_p1;
            m_p1[idx] = v_p1;
        } else {
            const int64_t tail_idx = static_cast<int64_t>(tokens + tok) * 12 + (lane - 12);
            r_p0[tail_idx] = -1LL;
            m_p0[tail_idx] = -1LL;
            r_p1[tail_idx] = -1LL;
            m_p1[tail_idx] = -1LL;
        }
    }
}

__global__ void __launch_bounds__(32, 1)
sm103_publish_4_mailboxes_kernel(
    uint64_t* __restrict__ mb0,
    uint64_t* __restrict__ mb1,
    uint64_t* __restrict__ mb2,
    uint64_t* __restrict__ mb3,
    int64_t flag0,
    int64_t flag1,
    int64_t flag2,
    int64_t flag3,
    const int64_t* __restrict__ sequence
) {
    if (threadIdx.x < 4) {
        uint64_t* target = (threadIdx.x == 0) ? (mb0 + flag0)
                         : (threadIdx.x == 1) ? (mb1 + flag1)
                         : (threadIdx.x == 2) ? (mb2 + flag2)
                                              : (mb3 + flag3);
        const uint64_t seq = static_cast<uint64_t>(*sequence);
        uint64_t old_val = 0;
        asm volatile("atom.exch.release.sys.global.b64 %0, [%1], %2;"
                     : "=l"(old_val) : "l"(target), "l"(seq) : "memory");
    }
}

struct ColdPlaneArgs {
    const uint32_t* src[4];
    uint32_t* dst[4];
    int64_t words[4];
};

__global__ void __launch_bounds__(1024, 1)
sm103_snapshot_cold_compact_pdl_kernel(
    const int32_t* __restrict__ live_slot_map,
    int32_t* __restrict__ staged_mask,
    int32_t* __restrict__ compact_ids,
    int32_t* __restrict__ decision,
    int rows,
    int max_cold_rows
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
    __shared__ int warp_sums[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const bool is_cold = (tid < rows) && (live_slot_map[tid] < 0);
    const uint32_t ballot = __ballot_sync(0xffffffffu, is_cold);
    const int lane_prefix = __popc(ballot & ((1u << lane) - 1u));
    if (lane == 0) {
        warp_sums[warp] = __popc(ballot);
    }
    __syncthreads();
    if (warp == 0) {
        int w_cnt = warp_sums[lane];
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, w_cnt, offset);
            if (lane >= offset) w_cnt += n;
        }
        warp_sums[lane] = w_cnt;
    }
    __syncthreads();
    const int total_cold = warp_sums[31];
    const int warp_base = (warp == 0) ? 0 : warp_sums[warp - 1];
    const int idx0 = warp_base + lane_prefix;
    const bool fits = (total_cold <= max_cold_rows);
    if (tid < rows) {
        staged_mask[tid] = (is_cold && fits) ? (idx0 + 1) : 0;
    }
    if (is_cold && fits) {
        compact_ids[idx0] = tid;
    }
    if (tid == 0) {
        decision[0] = fits ? total_cold : 0;
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__global__ void __launch_bounds__(256, 2)
sm103_copy_cold_4planes_pdl_kernel(
    ColdPlaneArgs planes,
    const int32_t* __restrict__ compact_ids,
    const int32_t* __restrict__ decision,
    int min_cold
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
    const int count = decision[0];
    if (count >= min_cold) {
        const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
        for (int r = 0; r < count; ++r) {
            const int64_t expert = static_cast<int64_t>(compact_ids[r]);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int64_t w = planes.words[p];
                const uint32_t* sp = planes.src[p] + expert * w;
                uint32_t* dp = planes.dst[p] + static_cast<int64_t>(r) * w;
                if (((reinterpret_cast<uintptr_t>(sp) | reinterpret_cast<uintptr_t>(dp)) & 15u) == 0u) {
                    const int64_t vec_w = w >> 2;
                    const uint4* sp4 = reinterpret_cast<const uint4*>(sp);
                    uint4* dp4 = reinterpret_cast<uint4*>(dp);
                    for (int64_t i = tid; i < vec_w; i += stride) {
                        uint4 v;
                        asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                                     : "l"(sp4 + i));
                        asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                                     :: "l"(dp4 + i), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                                     : "memory");
                    }
                    const int64_t rem_base = vec_w << 2;
                    for (int64_t j = rem_base + tid; j < w; j += stride) {
                        uint32_t v;
                        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(sp + j));
                        asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(dp + j), "r"(v) : "memory");
                    }
                } else {
                    for (int64_t j = tid; j < w; j += stride) {
                        uint32_t v;
                        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(sp + j));
                        asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(dp + j), "r"(v) : "memory");
                    }
                }
            }
        }
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

}  // namespace

void launch_swizzle_f8_128x4_pdl(
    torch::Tensor src,
    torch::Tensor dst,
    int M,
    int K_TILES
) {
    const c10::cuda::OptionalCUDAGuard device_guard(src.device());
    const int m_blocks = (M + 127) / 128;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((K_TILES + 7) / 8, m_blocks, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.stream = c10::cuda::getCurrentCUDAStream().stream();
    cudaLaunchAttribute attr[2] = {};
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    attr[1].id = cudaLaunchAttributePriority;
    attr[1].val.priority = -1;
    cfg.attrs = attr;
    cfg.numAttrs = 2;
    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        sm103_swizzle_f8_128x4_pdl_kernel,
        src.data_ptr<int32_t>(),
        dst.data_ptr<int32_t>(),
        src.stride(1),
        M,
        K_TILES
    );
    TORCH_CHECK(err == cudaSuccess, "sm103_swizzle_f8_128x4_pdl failed: ", cudaGetErrorString(err));
}

void launch_quantize_bf16_f8_128x4_pdl(
    torch::Tensor x_bf16,
    torch::Tensor y_fp8,
    torch::Tensor y_sf,
    int M,
    int H
) {
    const c10::cuda::OptionalCUDAGuard device_guard(x_bf16.device());
    const int k_tiles = H / 128;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(M, k_tiles, 1);
    cfg.blockDim = dim3(128, 1, 1);
    cfg.stream = c10::cuda::getCurrentCUDAStream().stream();
    cudaLaunchAttribute attr[2] = {};
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    attr[1].id = cudaLaunchAttributePriority;
    attr[1].val.priority = -1;
    cfg.attrs = attr;
    cfg.numAttrs = 2;
    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        sm103_quantize_bf16_f8_128x4_pdl_kernel,
        reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr()),
        reinterpret_cast<uint8_t*>(y_fp8.data_ptr()),
        y_sf.data_ptr<int32_t>(),
        x_bf16.stride(0),
        M,
        H,
        k_tiles
    );
    TORCH_CHECK(err == cudaSuccess, "sm103_quantize_bf16_f8_128x4_pdl failed: ", cudaGetErrorString(err));
}

void launch_rmsnorm_f8_128x4_pdl(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor y_fp8,
    torch::Tensor y_sf,
    c10::optional<torch::Tensor> y_bf16,
    double eps,
    double out_scale,
    bool return_bf16
) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == torch::kBFloat16 && x.stride(1) == 1,
                "sm103_rmsnorm_f8_128x4_pdl requires contiguous-row BF16 2D x");
    const int M = static_cast<int>(x.size(0));
    const int H = static_cast<int>(x.size(1));
    TORCH_CHECK(H > 0 && (H % 128) == 0, "sm103_rmsnorm_f8_128x4_pdl requires H > 0 and H % 128 == 0");
    if (M <= 0) return;

    TORCH_CHECK(weight.is_cuda() && weight.is_contiguous() &&
                weight.scalar_type() == torch::kBFloat16 && weight.numel() == H,
                "sm103_rmsnorm_f8_128x4_pdl weight shape/dtype mismatch");
    TORCH_CHECK(y_fp8.is_cuda() && y_fp8.is_contiguous() &&
                y_fp8.numel() >= static_cast<int64_t>(M) * H,
                "sm103_rmsnorm_f8_128x4_pdl y_fp8 shape mismatch");
    const int64_t min_sf_elems = static_cast<int64_t>((M + 127) / 128) * 128 * (H / 128);
    TORCH_CHECK(y_sf.is_cuda() && y_sf.is_contiguous() &&
                y_sf.scalar_type() == torch::kInt32 && y_sf.numel() >= min_sf_elems,
                "sm103_rmsnorm_f8_128x4_pdl y_sf shape/dtype mismatch");
    if (return_bf16) {
        TORCH_CHECK(y_bf16.has_value() && y_bf16->is_cuda() && y_bf16->is_contiguous() &&
                    y_bf16->scalar_type() == torch::kBFloat16 &&
                    y_bf16->numel() >= static_cast<int64_t>(M) * H,
                    "sm103_rmsnorm_f8_128x4_pdl y_bf16 required when return_bf16=True");
    }

    const c10::cuda::OptionalCUDAGuard device_guard(x.device());
    const bool use_smem = (H <= 16384);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(M, 1, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.dynamicSmemBytes = use_smem ? static_cast<size_t>(H) * sizeof(__nv_bfloat16) : 0;
    cfg.stream = c10::cuda::getCurrentCUDAStream().stream();
    cudaLaunchAttribute attr[2] = {};
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    attr[1].id = cudaLaunchAttributePriority;
    attr[1].val.priority = -1;
    cfg.attrs = attr;
    cfg.numAttrs = 2;

    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        sm103_rmsnorm_f8_128x4_pdl_kernel,
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
        reinterpret_cast<uint8_t*>(y_fp8.data_ptr()),
        y_sf.data_ptr<int32_t>(),
        (return_bf16 && y_bf16.has_value())
            ? reinterpret_cast<__nv_bfloat16*>(y_bf16->data_ptr())
            : nullptr,
        x.stride(0),
        static_cast<float>(eps),
        static_cast<float>(out_scale),
        M,
        H,
        use_smem ? 1 : 0
    );
    TORCH_CHECK(err == cudaSuccess, "sm103_rmsnorm_f8_128x4_pdl failed: ", cudaGetErrorString(err));
}

void launch_mhc_seam_1pass_pdl(
    torch::Tensor x,
    torch::Tensor res,
    torch::Tensor prev_pre,
    torch::Tensor post_mix,
    torch::Tensor comb,
    torch::Tensor w_norm,
    torch::Tensor y_bf16,
    torch::Tensor y_fp8,
    torch::Tensor y_sf,
    c10::optional<torch::Tensor> y_shared_sf,
    double norm_eps,
    double out_scale,
    [[maybe_unused]] double hc_post_scale,  // already folded into post_mix by mega_mhc
    int mode,
    int shared_sf_block_m
) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous() && x.scalar_type() == torch::kBFloat16,
                "sm103_mhc_seam_1pass_pdl requires contiguous BF16 2D x");
    const int M = static_cast<int>(x.size(0));
    TORCH_CHECK(x.size(1) == 5120, "sm103_mhc_seam_1pass_pdl requires hidden_size == 5120");
    TORCH_CHECK(mode == 0 || mode == 1, "sm103_mhc_seam_1pass_pdl requires mode in (0, 1)");
    TORCH_CHECK(shared_sf_block_m >= 0, "sm103_mhc_seam_1pass_pdl requires shared_sf_block_m >= 0");
    if (M <= 0) return;

    TORCH_CHECK(res.is_cuda() && res.is_contiguous() && res.scalar_type() == torch::kBFloat16 &&
                res.numel() >= static_cast<int64_t>(M) * 4 * 5120,
                "sm103_mhc_seam_1pass_pdl res shape/dtype mismatch");
    TORCH_CHECK(prev_pre.is_cuda() && prev_pre.is_contiguous() && prev_pre.scalar_type() == torch::kFloat32 &&
                prev_pre.numel() >= static_cast<int64_t>(M) * 4,
                "sm103_mhc_seam_1pass_pdl prev_pre shape/dtype mismatch");
    TORCH_CHECK(post_mix.is_cuda() && post_mix.is_contiguous() && post_mix.scalar_type() == torch::kFloat32 &&
                post_mix.numel() >= static_cast<int64_t>(M) * 4,
                "sm103_mhc_seam_1pass_pdl post_mix shape/dtype mismatch");
    TORCH_CHECK(comb.is_cuda() && comb.is_contiguous() && comb.scalar_type() == torch::kFloat32 &&
                comb.numel() >= static_cast<int64_t>(M) * 16,
                "sm103_mhc_seam_1pass_pdl comb shape/dtype mismatch");
    TORCH_CHECK(w_norm.is_cuda() && w_norm.is_contiguous() && w_norm.scalar_type() == torch::kBFloat16 &&
                w_norm.numel() == 5120,
                "sm103_mhc_seam_1pass_pdl w_norm shape/dtype mismatch");
    TORCH_CHECK(y_bf16.is_cuda() && y_bf16.is_contiguous() && y_bf16.scalar_type() == torch::kBFloat16 &&
                y_bf16.numel() >= static_cast<int64_t>(M) * 5120,
                "sm103_mhc_seam_1pass_pdl y_bf16 shape/dtype mismatch");
    TORCH_CHECK(y_fp8.is_cuda() && y_fp8.is_contiguous() &&
                y_fp8.numel() >= static_cast<int64_t>(M) * 5120,
                "sm103_mhc_seam_1pass_pdl y_fp8 shape mismatch");
    TORCH_CHECK(y_sf.is_cuda() && y_sf.scalar_type() == torch::kInt32,
                "sm103_mhc_seam_1pass_pdl y_sf must be CUDA int32");

    int64_t r_sf_stride_m = 0;
    int64_t r_sf_stride_k = 0;
    int64_t s_sf_stride_m = 0;
    int64_t s_sf_stride_k = 0;
    int32_t* shared_ptr = nullptr;
    if (mode == 0) {
        const int64_t min_sf_elems = static_cast<int64_t>((M + 127) / 128) * 128 * 40;
        TORCH_CHECK(y_sf.is_contiguous() && y_sf.numel() >= min_sf_elems,
                    "sm103_mhc_seam_1pass_pdl mode 0 y_sf size mismatch");
    } else {
        TORCH_CHECK(y_sf.dim() == 2 && y_sf.size(0) >= M && y_sf.size(1) == 40,
                    "sm103_mhc_seam_1pass_pdl mode 1 y_sf must have shape [>=M, 40]");
        r_sf_stride_m = y_sf.stride(0);
        r_sf_stride_k = y_sf.stride(1);
        if (shared_sf_block_m > 0) {
            TORCH_CHECK(y_shared_sf.has_value() && y_shared_sf->is_cuda() &&
                        y_shared_sf->scalar_type() == torch::kInt32 &&
                        y_shared_sf->dim() == 2 && y_shared_sf->size(1) == 40,
                        "sm103_mhc_seam_1pass_pdl mode 1 y_shared_sf shape/dtype mismatch");
            s_sf_stride_m = y_shared_sf->stride(0);
            s_sf_stride_k = y_shared_sf->stride(1);
            shared_ptr = y_shared_sf->data_ptr<int32_t>();
        }
    }

    const c10::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(M, 1, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.stream = c10::cuda::getCurrentCUDAStream().stream();
    cudaLaunchAttribute attr[2] = {};
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    attr[1].id = cudaLaunchAttributePriority;
    attr[1].val.priority = -1;
    cfg.attrs = attr;
    cfg.numAttrs = 2;

    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        sm103_mhc_seam_1pass_pdl_kernel,
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(res.data_ptr()),
        prev_pre.data_ptr<float>(),
        post_mix.data_ptr<float>(),
        comb.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(w_norm.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(y_bf16.data_ptr()),
        reinterpret_cast<uint8_t*>(y_fp8.data_ptr()),
        y_sf.data_ptr<int32_t>(),
        shared_ptr,
        r_sf_stride_m,
        r_sf_stride_k,
        s_sf_stride_m,
        s_sf_stride_k,
        static_cast<float>(norm_eps),
        static_cast<float>(out_scale),
        M,
        mode,
        shared_sf_block_m
    );
    TORCH_CHECK(err == cudaSuccess, "sm103_mhc_seam_1pass_pdl failed: ", cudaGetErrorString(err));
}

void launch_pack_engram_f8_pdl(
    torch::Tensor v0,
    c10::optional<torch::Tensor> v1,
    torch::Tensor s0,
    c10::optional<torch::Tensor> s1,
    torch::Tensor valid,
    torch::Tensor v_out,
    torch::Tensor sf_out,
    int aligned_m,
    bool swizzle_128x4
) {
    const c10::cuda::OptionalCUDAGuard device_guard(v0.device());
    const int M = static_cast<int>(v0.size(0));
    const int k0 = static_cast<int>(v0.size(1));
    const int k1 = v1.has_value() ? static_cast<int>(v1->size(1)) : 0;
    const int total_vecs = M * ((k0 + k1) >> 4);
    const int blocks = std::min(144, std::max(4, (total_vecs + 255) / 256));

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(blocks, 1, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.stream = c10::cuda::getCurrentCUDAStream().stream();
    cudaLaunchAttribute attr[2] = {};
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    attr[1].id = cudaLaunchAttributePriority;
    attr[1].val.priority = -1;
    cfg.attrs = attr;
    cfg.numAttrs = 2;

    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        sm103_pack_engram_f8_pdl_kernel,
        reinterpret_cast<const uint8_t*>(v0.data_ptr()),
        v1.has_value() ? reinterpret_cast<const uint8_t*>(v1->data_ptr()) : nullptr,
        reinterpret_cast<const int32_t*>(s0.data_ptr()),
        s1.has_value() ? reinterpret_cast<const int32_t*>(s1->data_ptr()) : nullptr,
        valid.data_ptr<bool>(),
        reinterpret_cast<uint8_t*>(v_out.data_ptr()),
        sf_out.data_ptr<int32_t>(),
        M,
        k0,
        k1,
        aligned_m,
        swizzle_128x4 ? 1 : 0
    );
    TORCH_CHECK(err == cudaSuccess, "sm103_pack_engram_f8_pdl failed: ", cudaGetErrorString(err));
}

void launch_engram_mhc_post_gate_seam_pdl(
    torch::Tensor x,
    torch::Tensor res,
    c10::optional<torch::Tensor> prev_pre,
    torch::Tensor post_mix,
    torch::Tensor comb,
    torch::Tensor kv,
    torch::Tensor weight_fused,
    c10::optional<torch::Tensor> image_mask,
    c10::optional<torch::Tensor> w_norm,
    torch::Tensor gated_res,
    c10::optional<torch::Tensor> y_bf16,
    c10::optional<torch::Tensor> y_fp8,
    c10::optional<torch::Tensor> y_sf,
    double eng_eps,
    double clamp_val,
    double norm_eps,
    double out_scale,
    bool seam_mode
) {
    const c10::cuda::OptionalCUDAGuard device_guard(x.device());
    const int M = static_cast<int>(x.size(0));
    TORCH_CHECK(x.size(1) == 5120, "engram_mhc_post_gate_seam requires hidden_size == 5120");
    if (M <= 0) return;

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(M, 1, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.stream = c10::cuda::getCurrentCUDAStream().stream();
    cudaLaunchAttribute attr[2] = {};
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    attr[1].id = cudaLaunchAttributePriority;
    attr[1].val.priority = -1;
    cfg.attrs = attr;
    cfg.numAttrs = 2;

    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        sm103_engram_mhc_post_gate_seam_5120_pdl_kernel,
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(res.data_ptr()),
        prev_pre.has_value() ? prev_pre->data_ptr<float>() : nullptr,
        post_mix.data_ptr<float>(),
        comb.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(kv.data_ptr()),
        weight_fused.data_ptr<float>(),
        image_mask.has_value() ? image_mask->data_ptr<bool>() : nullptr,
        w_norm.has_value() ? reinterpret_cast<const __nv_bfloat16*>(w_norm->data_ptr()) : nullptr,
        reinterpret_cast<__nv_bfloat16*>(gated_res.data_ptr()),
        y_bf16.has_value() ? reinterpret_cast<__nv_bfloat16*>(y_bf16->data_ptr()) : nullptr,
        y_fp8.has_value() ? reinterpret_cast<uint8_t*>(y_fp8->data_ptr()) : nullptr,
        y_sf.has_value() ? y_sf->data_ptr<int32_t>() : nullptr,
        static_cast<float>(eng_eps),
        static_cast<float>(clamp_val),
        static_cast<float>(norm_eps),
        static_cast<float>(out_scale),
        M,
        seam_mode ? 1 : 0
    );
    TORCH_CHECK(err == cudaSuccess, "sm103_engram_mhc_post_gate_seam_pdl failed: ", cudaGetErrorString(err));
}

void launch_publish_engram_split4(
    torch::Tensor hashes,
    torch::Tensor req0,
    torch::Tensor req1,
    torch::Tensor req2,
    torch::Tensor req3,
    torch::Tensor mb0,
    torch::Tensor mb1,
    torch::Tensor mb2,
    torch::Tensor mb3,
    torch::Tensor valid0,
    torch::Tensor valid1,
    torch::Tensor sequence,
    int64_t row_start_l0_p1,
    int64_t row_start_l1_p1
) {
    const c10::cuda::OptionalCUDAGuard device_guard(hashes.device());
    const int tokens = static_cast<int>(hashes.size(1));
    if (tokens <= 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    sm103_stage_engram_split4_kernel<<<dim3((tokens + 7) / 8, 2, 1), dim3(256, 1, 1), 0, stream>>>(
        hashes.data_ptr<int32_t>(),
        req0.data_ptr<int64_t>(),
        req1.data_ptr<int64_t>(),
        req2.data_ptr<int64_t>(),
        req3.data_ptr<int64_t>(),
        mb0.data_ptr<int64_t>(),
        mb1.data_ptr<int64_t>(),
        mb2.data_ptr<int64_t>(),
        mb3.data_ptr<int64_t>(),
        valid0.data_ptr<bool>(),
        valid1.data_ptr<bool>(),
        tokens,
        row_start_l0_p1,
        row_start_l1_p1
    );
    sm103_publish_4_mailboxes_kernel<<<dim3(1, 1, 1), dim3(32, 1, 1), 0, stream>>>(
        reinterpret_cast<uint64_t*>(mb0.data_ptr<int64_t>()),
        reinterpret_cast<uint64_t*>(mb1.data_ptr<int64_t>()),
        reinterpret_cast<uint64_t*>(mb2.data_ptr<int64_t>()),
        reinterpret_cast<uint64_t*>(mb3.data_ptr<int64_t>()),
        mb0.numel() - 1,
        mb1.numel() - 1,
        mb2.numel() - 1,
        mb3.numel() - 1,
        sequence.data_ptr<int64_t>()
    );
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "sm103_publish_engram_split4 failed: ", cudaGetErrorString(err));
}

void launch_stage_cold_experts_compact_pdl(
    torch::Tensor src0,
    torch::Tensor src1,
    torch::Tensor src2,
    torch::Tensor src3,
    torch::Tensor dst0,
    torch::Tensor dst1,
    torch::Tensor dst2,
    torch::Tensor dst3,
    torch::Tensor live_slot_map,
    torch::Tensor staged_mask,
    torch::Tensor compact_ids,
    torch::Tensor decision,
    int rows,
    int max_cold_rows,
    int min_cold
) {
    TORCH_CHECK(rows > 0 && rows <= 1024, "sm103 compact cold staging requires 0 < rows <= 1024");
    const c10::cuda::OptionalCUDAGuard device_guard(live_slot_map.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    cudaLaunchAttribute attr[2] = {};
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    attr[1].id = cudaLaunchAttributePriority;
    attr[1].val.priority = -1;

    cudaLaunchConfig_t snap_cfg = {};
    snap_cfg.gridDim = dim3(1, 1, 1);
    snap_cfg.blockDim = dim3(1024, 1, 1);
    snap_cfg.stream = stream;
    snap_cfg.attrs = attr;
    snap_cfg.numAttrs = 2;
    cudaError_t err = cudaLaunchKernelEx(
        &snap_cfg,
        sm103_snapshot_cold_compact_pdl_kernel,
        live_slot_map.data_ptr<int32_t>(),
        staged_mask.data_ptr<int32_t>(),
        compact_ids.data_ptr<int32_t>(),
        decision.data_ptr<int32_t>(),
        rows,
        max_cold_rows
    );
    TORCH_CHECK(err == cudaSuccess, "sm103_snapshot_cold_compact_pdl failed: ", cudaGetErrorString(err));

    ColdPlaneArgs planes = {};
    const torch::Tensor srcs[4] = {src0, src1, src2, src3};
    const torch::Tensor dsts[4] = {dst0, dst1, dst2, dst3};
    for (int p = 0; p < 4; ++p) {
        planes.src[p] = reinterpret_cast<const uint32_t*>(srcs[p].data_ptr());
        planes.dst[p] = reinterpret_cast<uint32_t*>(dsts[p].data_ptr());
        planes.words[p] = srcs[p].nbytes() / (4 * static_cast<int64_t>(rows));
    }

    cudaLaunchConfig_t copy_cfg = {};
    copy_cfg.gridDim = dim3(144, 1, 1);
    copy_cfg.blockDim = dim3(256, 1, 1);
    copy_cfg.stream = stream;
    copy_cfg.attrs = attr;
    copy_cfg.numAttrs = 2;
    err = cudaLaunchKernelEx(
        &copy_cfg,
        sm103_copy_cold_4planes_pdl_kernel,
        planes,
        compact_ids.data_ptr<int32_t>(),
        decision.data_ptr<int32_t>(),
        min_cold
    );
    TORCH_CHECK(err == cudaSuccess, "sm103_copy_cold_4planes_pdl failed: ", cudaGetErrorString(err));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_swizzle_f8_128x4_pdl", &launch_swizzle_f8_128x4_pdl,
          py::arg("src"), py::arg("dst"), py::arg("M"), py::arg("K_TILES"));
    m.def("launch_quantize_bf16_f8_128x4_pdl", &launch_quantize_bf16_f8_128x4_pdl,
          py::arg("x_bf16"), py::arg("y_fp8"), py::arg("y_sf"), py::arg("M"), py::arg("H"));
    m.def("launch_rmsnorm_f8_128x4_pdl", &launch_rmsnorm_f8_128x4_pdl,
          py::arg("x"), py::arg("weight"), py::arg("y_fp8"), py::arg("y_sf"),
          py::arg("y_bf16") = c10::nullopt, py::arg("eps"), py::arg("out_scale"),
          py::arg("return_bf16") = false);
    m.def("launch_mhc_seam_1pass_pdl", &launch_mhc_seam_1pass_pdl,
          py::arg("x"), py::arg("res"), py::arg("prev_pre"), py::arg("post_mix"), py::arg("comb"),
          py::arg("w_norm"), py::arg("y_bf16"), py::arg("y_fp8"), py::arg("y_sf"),
          py::arg("y_shared_sf") = c10::nullopt, py::arg("norm_eps"), py::arg("out_scale"),
          py::arg("hc_post_scale") = 1.0, py::arg("mode") = 0, py::arg("shared_sf_block_m") = 0);
    m.def("launch_pack_engram_f8_pdl", &launch_pack_engram_f8_pdl,
          py::arg("v0"), py::arg("v1"), py::arg("s0"), py::arg("s1"), py::arg("valid"),
          py::arg("v_out"), py::arg("sf_out"), py::arg("aligned_m"), py::arg("swizzle_128x4"));
    m.def("launch_engram_mhc_post_gate_seam_pdl", &launch_engram_mhc_post_gate_seam_pdl,
          py::arg("x"), py::arg("res"), py::arg("prev_pre"), py::arg("post_mix"), py::arg("comb"),
          py::arg("kv"), py::arg("weight_fused"), py::arg("image_mask"), py::arg("w_norm"),
          py::arg("gated_res"), py::arg("y_bf16"), py::arg("y_fp8"), py::arg("y_sf"),
          py::arg("eng_eps"), py::arg("clamp_val"), py::arg("norm_eps"), py::arg("out_scale"),
          py::arg("seam_mode"));
    m.def("launch_publish_engram_split4", &launch_publish_engram_split4,
          py::arg("hashes"), py::arg("req0"), py::arg("req1"), py::arg("req2"), py::arg("req3"),
          py::arg("mb0"), py::arg("mb1"), py::arg("mb2"), py::arg("mb3"),
          py::arg("valid0"), py::arg("valid1"), py::arg("sequence"),
          py::arg("row_start_l0_p1"), py::arg("row_start_l1_p1"));
    m.def("launch_stage_cold_experts_compact_pdl", &launch_stage_cold_experts_compact_pdl,
          py::arg("src0"), py::arg("src1"), py::arg("src2"), py::arg("src3"),
          py::arg("dst0"), py::arg("dst1"), py::arg("dst2"), py::arg("dst3"),
          py::arg("live_slot_map"), py::arg("staged_mask"), py::arg("compact_ids"), py::arg("decision"),
          py::arg("rows"), py::arg("max_cold_rows"), py::arg("min_cold"));
}
