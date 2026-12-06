# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 3-kernel PDL decode chain for hyperconnection combine-norm-down-silu-gate.

For small decode capacities (1..32 tokens), executes three PDL-overlapped CuTe
DSL kernels with early HBM weight prefetching before ``griddepcontrol.wait``:

1. ``CombineNormMlpPdl``: residual injection (optionally fused with MoE
   ``routed + shared_proj * sigmoid(shared_gate)``) and grouped RMSNorm.
2. ``DownM1Pdl`` (for ``M == 1``) or ``DownDsmemPdl`` (for ``M in 2..32``):
   down projection fused with scaled SiLU into bottleneck and next-layer
   injection logits, prefetching the first two ``w_down`` vectors before PDL
   wait.
3. ``GateNoSyncPdl``: BF16 tensor-core up projection, sigmoid stream gating,
   and 4-stream mean into the next block input, prefetching the first two
   ``w_up`` vectors before PDL wait.
"""

from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.dsmem import ld_dsm_v4_f32
from b12x._lib.intrinsics.memory import (
    ld_global_nc_v4_u32,
    ld_global_v4_u32,
    shared_ptr_to_u32,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.intrinsics.packed import bfloat2_to_float2_scaled, pack_f32x2_to_bfloat2
from b12x._lib.intrinsics.reduction import warp_reduce
from b12x._lib.program_cache import register_program_cache
from b12x._lib.utils.device import current_cuda_stream, get_active_sm_count
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr
from b12x.gemm.blockscaled._mxfp8_tc_gemv import _ld_global_nc_evict_v8_u32

_LANES = 32
_MAX_DECODE_TOKENS = 32


@dsl_user_op
def _shfl_xor_f32(val: Float32, mask: int, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {int(mask)}, 0x1f, 0xffffffff;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pdl_wait(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None, [], "griddepcontrol.wait;", "",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@dsl_user_op
def _pdl_launch(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None, [], "griddepcontrol.launch_dependents;", "",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@cute.jit
def _sigmoid(x: Float32) -> Float32:
    return Float32(1.0) / (Float32(1.0) + cute.math.exp(-x, fastmath=True))


@cute.jit
def _add(a: Float32, b: Float32) -> Float32:
    return a + b


@cute.jit
def _flat(p: cute.Pointer):
    return cute.make_tensor(p, cute.make_layout((Int64(1) << Int64(50),)))


class CombineNormMlpPdl:
    def __init__(self, hidden_size: int = 2560, streams: int = 4, fuse_mlp: bool = False, use_pdl: bool = True):
        assert hidden_size % 8 == 0 and hidden_size // 8 <= 512
        self.hidden_size = int(hidden_size)
        self.packs = self.hidden_size // 8
        self.iters = (self.packs + 255) // 256
        self.streams = int(streams)
        self.fuse_mlp = bool(fuse_mlp)
        self.use_pdl = bool(use_pdl)

    def _smem_cls(self):
        class S:
            pass

        S.__annotations__ = {"red": cute.struct.Align[cute.struct.MemRange[Float32, 8], 16]}
        return cute.struct(S)

    @cute.jit
    def __call__(
        self,
        state: cute.Pointer,
        block_out: cute.Pointer,
        shared_proj: cute.Pointer,
        shared_gate: cute.Pointer,
        inj_logits: cute.Pointer,
        norm_gain: cute.Pointer,
        combined: cute.Pointer,
        normalized: cute.Pointer,
        eps: Float32,
        rows: Int32,
        inj_stride: Int64,
        sg_stride: Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(
            state, block_out, shared_proj, shared_gate, inj_logits, norm_gain,
            combined, normalized, eps, inj_stride, sg_stride,
        ).launch(
            grid=(rows, self.streams, 1),
            block=(256, 1, 1),
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        state: cute.Pointer,
        block_out: cute.Pointer,
        shared_proj: cute.Pointer,
        shared_gate: cute.Pointer,
        inj_logits: cute.Pointer,
        norm_gain: cute.Pointer,
        combined: cute.Pointer,
        normalized: cute.Pointer,
        eps: Float32,
        inj_stride: Int64,
        sg_stride: Int64,
    ):
        if cutlass.const_expr(self.use_pdl):
            _pdl_launch()

        tok_x, s_x, _ = cute.arch.block_idx()
        tid_x, _, _ = cute.arch.thread_idx()
        tok = Int32(tok_x)
        s = Int32(s_x)
        tid = Int32(tid_x)
        warp = tid // _LANES
        lane = tid % _LANES

        storage = cutlass.memory.SmemAllocator().allocate(self._smem_cls())
        smem_red = storage.red.get_tensor(cute.make_layout((8,)))

        inj_t = _flat(inj_logits)
        sg_t = _flat(shared_gate)
        scale = Float32(0.0)
        sg = Float32(0.0)
        if lane == Int32(0):
            scale = Float32(2.0) * _sigmoid(Float32(inj_t[Int64(tok) * inj_stride + Int64(s)]) * Float32(0.25))
            if cutlass.const_expr(self.fuse_mlp):
                sg = Float32(BFloat16(_sigmoid(Float32(sg_t[Int64(tok) * sg_stride]))))
        scale = Float32(cute.arch.shuffle_sync(scale, Int32(0)))
        if cutlass.const_expr(self.fuse_mlp):
            sg = Float32(cute.arch.shuffle_sync(sg, Int32(0)))

        row_off = (Int64(tok) * Int64(self.streams) + Int64(s)) * Int64(self.hidden_size * 2)
        blk_off = Int64(tok) * Int64(self.hidden_size * 2)
        wt_off = Int64(s) * Int64(self.hidden_size * 4)

        vals = cute.make_rmem_tensor((self.iters, 8), Float32)
        sq = Float32(0.0)
        for it in cutlass.range_constexpr(self.iters):
            pack = tid + Int32(it * 256)
            if pack < Int32(self.packs):
                boff = Int64(pack) * Int64(16)
                st_w = ld_global_v4_u32(Int64(state.toint()) + row_off + boff)
                bl_w = ld_global_v4_u32(Int64(block_out.toint()) + blk_off + boff)
                if cutlass.const_expr(self.fuse_mlp):
                    sh_w = ld_global_v4_u32(Int64(shared_proj.toint()) + blk_off + boff)
                comb_w = cute.make_rmem_tensor((4,), Uint32)
                for w in cutlass.range_constexpr(4):
                    s0, s1 = bfloat2_to_float2_scaled(st_w[w], Float32(1.0))
                    b0, b1 = bfloat2_to_float2_scaled(bl_w[w], Float32(1.0))
                    if cutlass.const_expr(self.fuse_mlp):
                        p0, p1 = bfloat2_to_float2_scaled(sh_w[w], Float32(1.0))
                        b0 = Float32(BFloat16(b0 + Float32(BFloat16(p0 * sg))))
                        b1 = Float32(BFloat16(b1 + Float32(BFloat16(p1 * sg))))
                    cw = pack_f32x2_to_bfloat2(s0 + scale * b0, s1 + scale * b1)
                    comb_w[w] = cw
                    c0, c1 = bfloat2_to_float2_scaled(cw, Float32(1.0))
                    vals[it, w * 2] = c0
                    vals[it, w * 2 + 1] = c1
                    sq += c0 * c0 + c1 * c1
                st_global_v4_u32(Int64(combined.toint()) + row_off + boff, comb_w[0], comb_w[1], comb_w[2], comb_w[3])

        wsq = warp_reduce(sq, _add)
        if lane == Int32(0):
            smem_red[warp] = wsq
        cute.arch.sync_threads()
        total = Float32(0.0)
        for ww in cutlass.range_constexpr(8):
            total += smem_red[ww]
        inv_rms = cute.math.rsqrt(total / Float32(self.hidden_size) + eps, fastmath=True)

        for it in cutlass.range_constexpr(self.iters):
            pack = tid + Int32(it * 256)
            if pack < Int32(self.packs):
                boff = Int64(pack) * Int64(16)
                g0 = ld_global_nc_v4_u32(Int64(norm_gain.toint()) + wt_off + boff * Int64(2))
                g1 = ld_global_nc_v4_u32(Int64(norm_gain.toint()) + wt_off + boff * Int64(2) + Int64(16))
                gs = (
                    u32_as_f32(g0[0]), u32_as_f32(g0[1]), u32_as_f32(g0[2]), u32_as_f32(g0[3]),
                    u32_as_f32(g1[0]), u32_as_f32(g1[1]), u32_as_f32(g1[2]), u32_as_f32(g1[3]),
                )
                nw = cute.make_rmem_tensor((4,), Uint32)
                for w in cutlass.range_constexpr(4):
                    nw[w] = pack_f32x2_to_bfloat2(
                        vals[it, w * 2] * inv_rms * gs[w * 2],
                        vals[it, w * 2 + 1] * inv_rms * gs[w * 2 + 1],
                    )
                st_global_v4_u32(Int64(normalized.toint()) + row_off + boff, nw[0], nw[1], nw[2], nw[3])


class DownM1Pdl:
    """M=1 down projection + fused ScaledSilu with 2-step w_down prefetch before PDL wait."""

    def __init__(self, k: int = 10240, lowrank: int = 320, has_next_inj: bool = True, use_pdl: bool = True):
        warps = 5 if (k // 512) % 5 == 0 else 4
        assert k % (warps * 512) == 0
        self.k = int(k)
        self.lowrank = int(lowrank)
        self.has_next_inj = bool(has_next_inj)
        self.n_down = self.lowrank + (4 if self.has_next_inj else 0)
        self.warps = int(warps)
        self.threads = self.warps * _LANES
        self.steps = (self.k // 512) // self.warps
        self.use_pdl = bool(use_pdl)

    def _smem_cls(self):
        class S:
            pass

        S.__annotations__ = {"red": cute.struct.Align[cute.struct.MemRange[Float32, 8], 16]}
        return cute.struct(S)

    @cute.jit
    def __call__(
        self,
        normalized: cute.Pointer,
        w_down: cute.Pointer,
        bottleneck: cute.Pointer,
        next_inj: cute.Pointer,
        w_down_stride: Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(normalized, w_down, bottleneck, next_inj, w_down_stride).launch(
            grid=(self.n_down, 1, 1),
            block=(self.threads, 1, 1),
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        normalized: cute.Pointer,
        w_down: cute.Pointer,
        bottleneck: cute.Pointer,
        next_inj: cute.Pointer,
        w_down_stride: Int64,
    ):
        feat_x, _, _ = cute.arch.block_idx()
        tid_x, _, _ = cute.arch.thread_idx()
        feat = Int32(feat_x)
        tid = Int32(tid_x)
        warp = tid // _LANES
        lane = tid % _LANES
        w_row_addr = Int64(w_down.toint()) + Int64(feat) * w_down_stride * Int64(2)
        norm_base = Int64(normalized.toint())

        b0 = Int64((warp * Int32(self.steps) + Int32(0)) * Int32(1024)) + Int64(lane) * Int64(32)
        b1 = Int64((warp * Int32(self.steps) + Int32(1)) * Int32(1024)) + Int64(lane) * Int64(32)
        wp0 = _ld_global_nc_evict_v8_u32(w_row_addr + b0)
        wp1 = _ld_global_nc_evict_v8_u32(w_row_addr + b1)
        if cutlass.const_expr(self.use_pdl):
            _pdl_wait()

        acc = Float32(0.0)
        for st in cutlass.range_constexpr(self.steps):
            boff = Int64((warp * Int32(self.steps) + Int32(st)) * Int32(1024)) + Int64(lane) * Int64(32)
            if cutlass.const_expr(st == 0):
                wv = wp0
            elif cutlass.const_expr(st == 1):
                wv = wp1
            else:
                wv = _ld_global_nc_evict_v8_u32(w_row_addr + boff)
            x0, x1, x2, x3 = ld_global_v4_u32(norm_base + boff)
            x4, x5, x6, x7 = ld_global_v4_u32(norm_base + boff + Int64(16))
            xs = (x0, x1, x2, x3, x4, x5, x6, x7)
            for u in cutlass.range_constexpr(8):
                a0, a1 = bfloat2_to_float2_scaled(wv[u], Float32(1.0))
                xf0, xf1 = bfloat2_to_float2_scaled(xs[u], Float32(1.0))
                acc = acc + a0 * xf0 + a1 * xf1

        if cutlass.const_expr(self.use_pdl):
            _pdl_launch()

        wsum = warp_reduce(acc, _add)
        storage = cutlass.memory.SmemAllocator().allocate(self._smem_cls())
        smem_red = storage.red.get_tensor(cute.make_layout((8,)))
        if lane == Int32(0):
            smem_red[warp] = wsum
        cute.arch.sync_threads()
        if tid == Int32(0):
            tot = Float32(0.0)
            for ww in cutlass.range_constexpr(self.warps):
                tot += smem_red[ww]
            rb = BFloat16(tot)
            if feat < Int32(self.lowrank):
                sc = Float32(BFloat16(Float32(rb) * Float32(0.25)))
                _flat(bottleneck)[Int64(feat)] = BFloat16(sc * _sigmoid(sc))
            elif cutlass.const_expr(self.has_next_inj):
                _flat(next_inj)[Int64(feat - Int32(self.lowrank))] = rb


class DownDsmemPdl:
    """M=2..32 split-K DSMEM down projection + fused ScaledSilu with early w_down prefetch."""

    def __init__(
        self,
        k: int = 10240,
        lowrank: int = 320,
        has_next_inj: bool = True,
        max_rows: int = 8,
        split_k: int = 4,
        warps: int = 8,
        use_pdl: bool = True,
    ):
        assert 1 <= max_rows <= _MAX_DECODE_TOKENS
        self.k = int(k)
        self.lowrank = int(lowrank)
        self.has_next_inj = bool(has_next_inj)
        self.n_down = self.lowrank + (4 if self.has_next_inj else 0)
        self.n_tiles = (self.n_down + 7) // 8
        self.max_rows = int(max_rows)
        self.max_m_tiles = (self.max_rows + 7) // 8
        self.split_k = int(split_k)
        self.warps = int(warps)
        self.threads = self.warps * _LANES
        assert self.max_m_tiles * 64 <= self.threads
        self.use_pdl = bool(use_pdl)

    def _smem_cls(self):
        class S:
            pass

        S.__annotations__ = {
            "red": cute.struct.Align[cute.struct.MemRange[Float32, self.warps * self.max_m_tiles * 64], 16],
            "part": cute.struct.Align[cute.struct.MemRange[Float32, self.max_m_tiles * 64], 16],
        }
        return cute.struct(S)

    @cute.jit
    def __call__(
        self,
        normalized: cute.Pointer,
        w_down: cute.Pointer,
        bottleneck: cute.Pointer,
        next_inj: cute.Pointer,
        rows: Int32,
        w_down_stride: Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(normalized, w_down, bottleneck, next_inj, rows, w_down_stride).launch(
            grid=(self.split_k, self.n_tiles, 1),
            block=(self.threads, 1, 1),
            cluster=(self.split_k, 1, 1),
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        normalized: cute.Pointer,
        w_down: cute.Pointer,
        bottleneck: cute.Pointer,
        next_inj: cute.Pointer,
        rows: Int32,
        w_down_stride: Int64,
    ):
        sk_x, n_tile_x, _ = cute.arch.block_idx()
        tid_x, _, _ = cute.arch.thread_idx()
        sk = Int32(sk_x)
        n_tile = Int32(n_tile_x)
        tid = Int32(tid_x)
        warp = tid // _LANES
        lane = tid % _LANES
        group = lane // 4
        quad = lane % 4

        storage = cutlass.memory.SmemAllocator().allocate(self._smem_cls())
        smem_red = storage.red.get_tensor(cute.make_layout((self.warps * self.max_m_tiles * 64,)))
        smem_part = storage.part.get_tensor(cute.make_layout((self.max_m_tiles * 64,)))

        w_row = cutlass.min(n_tile * Int32(8) + group, Int32(self.n_down - 1))
        w_row_addr = Int64(w_down.toint()) + Int64(w_row) * w_down_stride * Int64(2)
        norm_base = Int64(normalized.toint())
        k_chunk = self.k // self.split_k
        warp_k = k_chunk // self.warps
        k_steps = warp_k // 64
        k_base = sk * Int32(k_chunk) + warp * Int32(warp_k)

        acc = cute.make_rmem_tensor((self.max_m_tiles, 2), Float32)
        for mt in cutlass.range_constexpr(self.max_m_tiles):
            acc[mt, 0] = Float32(0.0)
            acc[mt, 1] = Float32(0.0)

        wp0 = _ld_global_nc_evict_v8_u32(w_row_addr + Int64(k_base + quad * Int32(16)) * Int64(2))
        wp1 = _ld_global_nc_evict_v8_u32(w_row_addr + Int64(k_base + Int32(64) + quad * Int32(16)) * Int64(2))
        if cutlass.const_expr(self.use_pdl):
            _pdl_wait()

        for step in cutlass.range_constexpr(k_steps):
            k_byte = Int64(k_base + Int32(step * 64) + quad * Int32(16)) * Int64(2)
            if cutlass.const_expr(step == 0):
                w = wp0
            elif cutlass.const_expr(step == 1):
                w = wp1
            else:
                w = _ld_global_nc_evict_v8_u32(w_row_addr + k_byte)
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                tok = cutlass.min(Int32(mt * 8) + group, rows - Int32(1))
                px = norm_base + Int64(tok) * Int64(self.k * 2) + k_byte
                x0, x1, x2, x3 = ld_global_v4_u32(px)
                x4, x5, x6, x7 = ld_global_v4_u32(px + Int64(16))
                xs = (x0, x1, x2, x3, x4, x5, x6, x7)
                a0, a1 = acc[mt, 0], acc[mt, 1]
                z0, z1 = Float32(0.0), Float32(0.0)
                for s in cutlass.range_constexpr(4):
                    a0, a1, z0, z1 = bf16_mma_m16n8k16_f32(
                        a0, a1, z0, z1, w[2 * s], Uint32(0), w[2 * s + 1], Uint32(0), xs[2 * s], xs[2 * s + 1]
                    )
                acc[mt, 0], acc[mt, 1] = a0, a1

        if cutlass.const_expr(self.use_pdl):
            _pdl_launch()

        for mt in cutlass.range_constexpr(self.max_m_tiles):
            bidx = (warp * Int32(self.max_m_tiles) + Int32(mt)) * Int32(64)
            smem_red[bidx + group * Int32(8) + quad * Int32(2)] = acc[mt, 0]
            smem_red[bidx + group * Int32(8) + quad * Int32(2) + Int32(1)] = acc[mt, 1]
        cute.arch.sync_threads()

        n_vals = self.max_m_tiles * 64
        if tid < Int32(n_vals):
            s_sum = Float32(0.0)
            for ww in cutlass.range_constexpr(self.warps):
                s_sum += smem_red[Int32(ww * n_vals) + tid]
            smem_part[tid] = s_sum

        part_addr = shared_ptr_to_u32(storage.part.data_ptr())
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if sk == Int32(0) and tid < Int32(n_vals):
            mt = tid // Int32(64)
            rem = tid % Int32(64)
            n_loc = rem // Int32(8)
            m_loc = rem % Int32(8)
            m_idx = mt * Int32(8) + m_loc
            feat = n_tile * Int32(8) + n_loc
            if m_idx < rows and feat < Int32(self.n_down):
                aligned_tid = tid & Int32(-4)
                sub = tid & Int32(3)
                dsm_off = part_addr + aligned_tid * Int32(4)
                tot = Float32(0.0)
                for peer in cutlass.range_constexpr(self.split_k):
                    v0, v1, v2, v3 = ld_dsm_v4_f32(dsm_off, Int32(peer))
                    tot += v0 if sub == Int32(0) else (v1 if sub == Int32(1) else (v2 if sub == Int32(2) else v3))
                rb = BFloat16(tot)
                if feat < Int32(self.lowrank):
                    sc = Float32(BFloat16(Float32(rb) * Float32(0.25)))
                    _flat(bottleneck)[Int64(m_idx) * Int64(self.lowrank) + Int64(feat)] = BFloat16(sc * _sigmoid(sc))
                elif cutlass.const_expr(self.has_next_inj):
                    _flat(next_inj)[Int64(m_idx) * Int64(4) + Int64(feat - Int32(self.lowrank))] = rb
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()


class GateNoSyncPdl:
    """BF16 tensor-core hyperconnection gate and 4-stream mean with early w_up prefetch."""

    def __init__(
        self,
        hidden_size: int = 2560,
        streams: int = 4,
        lowrank: int = 320,
        max_rows: int = 8,
        warps: int = 4,
        use_pdl: bool = True,
    ):
        assert lowrank % 64 == 0 and lowrank >= 128 and streams == 4
        assert 1 <= max_rows <= _MAX_DECODE_TOKENS
        self.hidden_size = int(hidden_size)
        self.streams = int(streams)
        self.residual_width = self.streams * self.hidden_size
        self.lowrank = int(lowrank)
        self.k_steps = self.lowrank // 64
        self.max_rows = int(max_rows)
        self.max_m_tiles = (self.max_rows + 7) // 8
        self.warps = int(warps)
        self.threads = self.warps * _LANES
        self.grid_x = (self.hidden_size // 4) // self.warps
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        bottleneck: cute.Pointer,
        w_up: cute.Pointer,
        normalized: cute.Pointer,
        out_block_in: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(bottleneck, w_up, normalized, out_block_in, rows).launch(
            grid=(self.grid_x, 1, 1),
            block=(self.threads, 1, 1),
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        bottleneck: cute.Pointer,
        w_up: cute.Pointer,
        normalized: cute.Pointer,
        out_block_in: cute.Pointer,
        rows: Int32,
    ):
        cta_x, _, _ = cute.arch.block_idx()
        tid_x, _, _ = cute.arch.thread_idx()
        tid = Int32(tid_x)
        warp = tid // _LANES
        lane = tid % _LANES
        group = lane // 4
        quad = lane % 4
        s_a = group // 4
        s_b = s_a + Int32(2)
        dh = group % 4
        col = (Int32(cta_x) * Int32(self.warps) + warp) * Int32(4) + dh
        w_up_base = Int64(w_up.toint())
        bn_base = Int64(bottleneck.toint())
        norm_t = _flat(normalized)
        out_t = _flat(out_block_in)
        row_a_base = w_up_base + (Int64(s_a) * Int64(self.hidden_size) + Int64(col)) * Int64(self.lowrank * 2)
        row_b_base = w_up_base + (Int64(s_b) * Int64(self.hidden_size) + Int64(col)) * Int64(self.lowrank * 2)

        gacc = cute.make_rmem_tensor((self.max_m_tiles, 4), Float32)
        for mt in cutlass.range_constexpr(self.max_m_tiles):
            for e in cutlass.range_constexpr(4):
                gacc[mt, e] = Float32(0.0)

        wa0 = _ld_global_nc_evict_v8_u32(row_a_base + Int64(quad * 32))
        wb0 = _ld_global_nc_evict_v8_u32(row_b_base + Int64(quad * 32))
        wa1 = _ld_global_nc_evict_v8_u32(row_a_base + Int64(128 + quad * 32))
        wb1 = _ld_global_nc_evict_v8_u32(row_b_base + Int64(128 + quad * 32))
        if cutlass.const_expr(self.use_pdl):
            _pdl_wait()

        for kstep in cutlass.range_constexpr(self.k_steps):
            k_off = Int64(kstep * 128 + quad * 32)
            if cutlass.const_expr(kstep == 0):
                wa, wb = wa0, wb0
            elif cutlass.const_expr(kstep == 1):
                wa, wb = wa1, wb1
            else:
                wa = _ld_global_nc_evict_v8_u32(row_a_base + k_off)
                wb = _ld_global_nc_evict_v8_u32(row_b_base + k_off)
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                tok = cutlass.min(Int32(mt * 8) + group, rows - Int32(1))
                px = bn_base + Int64(tok) * Int64(self.lowrank * 2) + k_off
                x0, x1, x2, x3 = ld_global_v4_u32(px)
                x4, x5, x6, x7 = ld_global_v4_u32(px + Int64(16))
                xs = (x0, x1, x2, x3, x4, x5, x6, x7)
                a0, a1, a2, a3 = gacc[mt, 0], gacc[mt, 1], gacc[mt, 2], gacc[mt, 3]
                for s in cutlass.range_constexpr(4):
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        a0, a1, a2, a3, wa[2 * s], wb[2 * s], wa[2 * s + 1], wb[2 * s + 1], xs[2 * s], xs[2 * s + 1]
                    )
                gacc[mt, 0], gacc[mt, 1], gacc[mt, 2], gacc[mt, 3] = a0, a1, a2, a3

        for mt in cutlass.range_constexpr(self.max_m_tiles):
            r0 = Int32(mt * 8) + quad * Int32(2)
            r1 = r0 + Int32(1)
            r0c = cutlass.min(r0, rows - Int32(1))
            r1c = cutlass.min(r1, rows - Int32(1))
            ga0 = Float32(BFloat16(_sigmoid(Float32(BFloat16(gacc[mt, 0])))))
            ga1 = Float32(BFloat16(_sigmoid(Float32(BFloat16(gacc[mt, 1])))))
            gb0 = Float32(BFloat16(_sigmoid(Float32(BFloat16(gacc[mt, 2])))))
            gb1 = Float32(BFloat16(_sigmoid(Float32(BFloat16(gacc[mt, 3])))))
            na0 = Float32(norm_t[Int64(r0c) * Int64(self.residual_width) + Int64(s_a) * Int64(self.hidden_size) + Int64(col)])
            na1 = Float32(norm_t[Int64(r1c) * Int64(self.residual_width) + Int64(s_a) * Int64(self.hidden_size) + Int64(col)])
            nb0 = Float32(norm_t[Int64(r0c) * Int64(self.residual_width) + Int64(s_b) * Int64(self.hidden_size) + Int64(col)])
            nb1 = Float32(norm_t[Int64(r1c) * Int64(self.residual_width) + Int64(s_b) * Int64(self.hidden_size) + Int64(col)])
            p0 = Float32(BFloat16(ga0 * na0)) + Float32(BFloat16(gb0 * nb0))
            p1 = Float32(BFloat16(ga1 * na1)) + Float32(BFloat16(gb1 * nb1))
            s0 = p0 + _shfl_xor_f32(p0, 16)
            s1 = p1 + _shfl_xor_f32(p1, 16)
            if s_a == Int32(0):
                if r0 < rows:
                    out_t[Int64(r0) * Int64(self.hidden_size) + Int64(col)] = BFloat16(s0 * Float32(0.25))
                if r1 < rows:
                    out_t[Int64(r1) * Int64(self.hidden_size) + Int64(col)] = BFloat16(s1 * Float32(0.25))


@dataclass(frozen=True)
class DecodeCombineMixPdlSpec:
    tokens: int
    hidden_size: int
    lowrank: int
    has_next_injection: bool
    fuse_mlp: bool
    eps: float
    use_m1: bool
    use_pdl: bool


_CACHE: dict[tuple[object, ...], object] = {}
register_program_cache(_CACHE)


def supports_decode_combine_mix_pdl(
    tokens: int,
    following_tokens: int,
    hidden_size: int,
    lowrank: int,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    device: torch.device,
    *,
    has_next_injection: bool = True,
) -> bool:
    if device.type != "cuda":
        return False
    major, _ = torch.cuda.get_device_capability(device)
    if major < 12:
        return False
    if tokens != following_tokens or not 1 <= tokens <= _MAX_DECODE_TOKENS:
        return False
    if hidden_size not in (2048, 2560) or lowrank not in (256, 320):
        return False
    required_down_rows = lowrank + (4 if has_next_injection else 0)
    if w_down.dtype != torch.bfloat16 or w_up.dtype != torch.bfloat16:
        return False
    if (
        w_down.ndim != 2
        or w_down.shape[0] < required_down_rows
        or w_down.shape[1] != 4 * hidden_size
        or not w_down.is_contiguous()
    ):
        return False
    if w_up.ndim != 2 or tuple(w_up.shape) != (4 * hidden_size, lowrank) or not w_up.is_contiguous():
        return False
    if tokens > 1 and get_active_sm_count(device) < 4:
        return False
    return True


def _get_compiled(
    *,
    device: torch.device,
    tokens: int,
    hidden_size: int,
    lowrank: int,
    has_next_injection: bool,
    fuse_mlp: bool,
    eps: float,
    use_m1: bool,
    use_pdl: bool,
):
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    k = 4 * hidden_size
    max_rows = 1 if use_m1 else ((tokens + 7) // 8) * 8
    G = cute.AddressSpace.gmem
    p_bf = make_ptr(BFloat16, 16, G, assumed_align=16)
    p_f32 = make_ptr(Float32, 16, G, assumed_align=16)

    key_cn = ("cn", dev_idx, hidden_size, fuse_mlp, use_pdl)
    k_cn = _CACHE.get(key_cn)
    if k_cn is None:
        with torch.cuda.device(dev_idx):
            k_cn = b12x_compile(
                CombineNormMlpPdl(hidden_size, 4, fuse_mlp, use_pdl),
                p_bf, p_bf, p_bf, p_bf, p_bf, p_f32, p_bf, p_bf,
                Float32(eps), Int32(tokens), Int64(4), Int64(1), current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key("recipes.mhc_pdl.combine_norm", 2, key_cn),
            )
        _CACHE[key_cn] = k_cn

    key_dn = ("dn", dev_idx, k, lowrank, has_next_injection, use_m1, max_rows, use_pdl)
    k_dn = _CACHE.get(key_dn)
    if k_dn is None:
        with torch.cuda.device(dev_idx):
            if use_m1:
                k_dn = b12x_compile(
                    DownM1Pdl(k, lowrank, has_next_injection, use_pdl),
                    p_bf, p_bf, p_bf, p_bf, Int64(k), current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key("recipes.mhc_pdl.down_m1", 2, key_dn),
                )
            else:
                k_dn = b12x_compile(
                    DownDsmemPdl(
                        k, lowrank, has_next_injection,
                        max_rows=max_rows, split_k=4, warps=8, use_pdl=use_pdl,
                    ),
                    p_bf, p_bf, p_bf, p_bf, Int32(tokens), Int64(k), current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key("recipes.mhc_pdl.down_dsmem", 2, key_dn),
                )
        _CACHE[key_dn] = k_dn

    key_gt = ("gt", dev_idx, hidden_size, lowrank, max_rows, use_pdl)
    k_gt = _CACHE.get(key_gt)
    if k_gt is None:
        with torch.cuda.device(dev_idx):
            k_gt = b12x_compile(
                GateNoSyncPdl(hidden_size, 4, lowrank, max_rows=max_rows, warps=4, use_pdl=use_pdl),
                p_bf, p_bf, p_bf, p_bf, Int32(tokens), current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key("recipes.mhc_pdl.gate", 2, key_gt),
            )
        _CACHE[key_gt] = k_gt

    return k_cn, k_dn, k_gt


@torch.library.custom_op(
    "flare::mhc_decode_combine_mix_pdl",
    mutates_args=("combined", "normalized", "bottleneck", "next_injection", "block_input"),
)
def _mhc_decode_combine_mix_pdl(
    residual: torch.Tensor,
    block_out: torch.Tensor,
    shared_projected: torch.Tensor,
    shared_gate: torch.Tensor,
    injection: torch.Tensor,
    norm_gain: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    combined: torch.Tensor,
    normalized: torch.Tensor,
    bottleneck: torch.Tensor,
    next_injection: torch.Tensor,
    block_input: torch.Tensor,
    hidden_size: int,
    lowrank: int,
    has_next_injection: bool,
    fuse_mlp: bool,
    eps: float,
    use_m1: bool,
    use_pdl: bool,
) -> None:
    rows = int(residual.shape[0])
    k_cn, k_dn, k_gt = _get_compiled(
        device=residual.device,
        tokens=rows,
        hidden_size=hidden_size,
        lowrank=lowrank,
        has_next_injection=has_next_injection,
        fuse_mlp=fuse_mlp,
        eps=eps,
        use_m1=use_m1,
        use_pdl=use_pdl,
    )
    G = cute.AddressSpace.gmem
    st = current_cuda_stream()
    run_compiled(
        k_cn,
        (
            make_ptr(BFloat16, residual.data_ptr(), G, assumed_align=16),
            make_ptr(BFloat16, block_out.data_ptr(), G, assumed_align=16),
            make_ptr(BFloat16, shared_projected.data_ptr(), G, assumed_align=16),
            make_ptr(BFloat16, shared_gate.data_ptr(), G, assumed_align=2),
            make_ptr(BFloat16, injection.data_ptr(), G, assumed_align=2),
            make_ptr(Float32, norm_gain.data_ptr(), G, assumed_align=16),
            make_ptr(BFloat16, combined.data_ptr(), G, assumed_align=16),
            make_ptr(BFloat16, normalized.data_ptr(), G, assumed_align=16),
            Float32(eps),
            Int32(rows),
            Int64(injection.stride(0)),
            Int64(shared_gate.stride(0)),
            st,
        ),
    )
    if use_m1:
        run_compiled(
            k_dn,
            (
                make_ptr(BFloat16, normalized.data_ptr(), G, assumed_align=16),
                make_ptr(BFloat16, w_down.data_ptr(), G, assumed_align=16),
                make_ptr(BFloat16, bottleneck.data_ptr(), G, assumed_align=16),
                make_ptr(BFloat16, next_injection.data_ptr(), G, assumed_align=2),
                Int64(w_down.stride(0)),
                st,
            ),
        )
    else:
        run_compiled(
            k_dn,
            (
                make_ptr(BFloat16, normalized.data_ptr(), G, assumed_align=16),
                make_ptr(BFloat16, w_down.data_ptr(), G, assumed_align=16),
                make_ptr(BFloat16, bottleneck.data_ptr(), G, assumed_align=16),
                make_ptr(BFloat16, next_injection.data_ptr(), G, assumed_align=2),
                Int32(rows),
                Int64(w_down.stride(0)),
                st,
            ),
        )
    run_compiled(
        k_gt,
        (
            make_ptr(BFloat16, bottleneck.data_ptr(), G, assumed_align=16),
            make_ptr(BFloat16, w_up.data_ptr(), G, assumed_align=16),
            make_ptr(BFloat16, normalized.data_ptr(), G, assumed_align=16),
            make_ptr(BFloat16, block_input.data_ptr(), G, assumed_align=16),
            Int32(rows),
            st,
        ),
    )


@_mhc_decode_combine_mix_pdl.register_fake
def _fake_mhc_decode_combine_mix_pdl(
    residual,
    block_out,
    shared_projected,
    shared_gate,
    injection,
    norm_gain,
    w_down,
    w_up,
    combined,
    normalized,
    bottleneck,
    next_injection,
    block_input,
    hidden_size,
    lowrank,
    has_next_injection,
    fuse_mlp,
    eps,
    use_m1,
    use_pdl,
) -> None:
    pass


def warmup_decode_combine_mix_pdl(
    *,
    tokens: int,
    hidden_size: int,
    lowrank: int,
    has_next_injection: bool,
    fuse_mlp: bool,
    eps: float,
    device: torch.device,
) -> DecodeCombineMixPdlSpec:
    spec = DecodeCombineMixPdlSpec(
        tokens=int(tokens),
        hidden_size=int(hidden_size),
        lowrank=int(lowrank),
        has_next_injection=bool(has_next_injection),
        fuse_mlp=bool(fuse_mlp),
        eps=float(eps),
        use_m1=(int(tokens) == 1),
        use_pdl=sm120_consumer_pdl_enabled(device, default=True),
    )
    _get_compiled(
        device=device,
        tokens=spec.tokens,
        hidden_size=spec.hidden_size,
        lowrank=spec.lowrank,
        has_next_injection=spec.has_next_injection,
        fuse_mlp=spec.fuse_mlp,
        eps=spec.eps,
        use_m1=spec.use_m1,
        use_pdl=spec.use_pdl,
    )
    return spec


def launch_decode_combine_mix_pdl(
    residual: torch.Tensor,
    block_out: torch.Tensor,
    injection: torch.Tensor,
    norm_gain: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    *,
    spec: DecodeCombineMixPdlSpec,
    shared_projected: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    rows = int(residual.shape[0])
    residual_width = 4 * spec.hidden_size
    if residual.shape != (spec.tokens, residual_width) or residual.dtype != torch.bfloat16 or not residual.is_contiguous():
        raise ValueError(
            f"decode PDL combine_mix requires contiguous BF16 [{spec.tokens}, {residual_width}] residual, "
            f"got {tuple(residual.shape)} {residual.dtype}"
        )
    if block_out.shape != (spec.tokens, spec.hidden_size) or block_out.dtype != torch.bfloat16 or not block_out.is_contiguous():
        raise ValueError(
            f"decode PDL combine_mix requires contiguous BF16 [{spec.tokens}, {spec.hidden_size}] block_out, "
            f"got {tuple(block_out.shape)} {block_out.dtype}"
        )
    if injection.ndim != 2 or injection.shape != (spec.tokens, 4) or injection.dtype != torch.bfloat16 or injection.stride(1) != 1:
        raise ValueError(
            f"decode PDL combine_mix requires row-contiguous BF16 [{spec.tokens}, 4] injection, "
            f"got {tuple(injection.shape)} {injection.dtype}"
        )
    if norm_gain.shape != (residual_width,) or norm_gain.dtype != torch.float32 or not norm_gain.is_contiguous():
        raise ValueError(
            f"decode PDL combine_mix requires contiguous FP32 [{residual_width}] norm_gain, "
            f"got {tuple(norm_gain.shape)} {norm_gain.dtype}"
        )
    if spec.fuse_mlp:
        if shared_projected is None or shared_gate is None:
            raise ValueError("fused MLP decode PDL combine_mix requires shared_projected and shared_gate")
        if shared_projected.shape != block_out.shape or shared_projected.dtype != torch.bfloat16 or not shared_projected.is_contiguous():
            raise ValueError("fused MLP decode PDL combine_mix requires contiguous BF16 shared_projected")
        if shared_gate.ndim != 2 or shared_gate.shape != (rows, 1) or shared_gate.dtype != torch.bfloat16:
            raise ValueError("fused MLP decode PDL combine_mix requires BF16 [tokens, 1] shared_gate")

    device = residual.device
    combined = torch.empty_like(residual)
    normalized = torch.empty_like(residual)
    bottleneck = torch.empty((rows, spec.lowrank), dtype=torch.bfloat16, device=device)
    next_inj = (
        torch.empty((rows, 4), dtype=torch.bfloat16, device=device)
        if spec.has_next_injection
        else torch.empty((1,), dtype=torch.bfloat16, device=device)
    )
    block_input = torch.empty((rows, spec.hidden_size), dtype=torch.bfloat16, device=device)
    sp = block_out if shared_projected is None else shared_projected
    sg = injection if shared_gate is None else shared_gate
    _mhc_decode_combine_mix_pdl(
        residual,
        block_out,
        sp,
        sg,
        injection,
        norm_gain,
        w_down,
        w_up,
        combined,
        normalized,
        bottleneck,
        next_inj,
        block_input,
        spec.hidden_size,
        spec.lowrank,
        spec.has_next_injection,
        spec.fuse_mlp,
        spec.eps,
        spec.use_m1,
        spec.use_pdl,
    )
    return combined, block_input, (next_inj if spec.has_next_injection else None)
