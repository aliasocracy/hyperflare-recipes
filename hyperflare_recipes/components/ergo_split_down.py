# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 split-tier ReLU2 sparse down_proj + branchless 4-bit scale decode + fused post-expert RMSNorm/combine."""

from __future__ import annotations

from functools import cache
import hashlib
from pathlib import Path

import torch

_LOADED_MODULE = None


@cache
def _prepare_cached(kernel_cache: str):
    from torch.utils.cpp_extension import load

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("ergo_split_down CUDA kernels must be compiled before graph capture")
    source = Path(__file__).parent / "csrc" / "ergo_split_down.cu"
    digest = hashlib.sha256()
    digest.update(source.read_bytes())
    digest.update((torch.__version__ + str(torch.version.cuda)).encode())
    key = digest.hexdigest()
    build = Path(kernel_cache) / "ergo-split-down" / key
    build.mkdir(parents=True, exist_ok=True)
    return load(
        name="flare_ergo_split_down_" + key[:16],
        sources=[str(source)],
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "-gencode=arch=compute_103a,code=sm_103a",
            "--expt-relaxed-constexpr",
        ],
        build_directory=str(build),
        verbose=False,
    )


def prepare(kernel_cache: Path | str | None = None):
    """Compile and cache the SM103 split-tier down_proj CUDA extension."""
    global _LOADED_MODULE
    if kernel_cache is None:
        kernel_cache = Path("/tmp/flare-ergo-split-down-cache")
    mod = _prepare_cached(str(Path(kernel_cache).resolve()))
    _LOADED_MODULE = mod
    return mod


def _require_module():
    if _LOADED_MODULE is None:
        return prepare()
    return _LOADED_MODULE


def pack_down_neuron_major(down_u8: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """Pack checkpoint MXFP4 down_proj [E, 8192, 2048] uint8 into neuron-major tile [E, 4096, 4096] uint8."""
    if down_u8.ndim != 3 or down_u8.shape[1:] != (8192, 2048) or down_u8.dtype != torch.uint8:
        raise ValueError(f"pack_down_neuron_major expects [E, 8192, 2048] uint8, got {tuple(down_u8.shape)} {down_u8.dtype}")
    if out is None:
        out = torch.empty((down_u8.shape[0], 4096, 4096), dtype=torch.uint8, device=down_u8.device)
    _require_module().pack_down_neuron_major(down_u8.contiguous(), out)
    return out


def pack_down_scales_4bit(
    scales_u8: torch.Tensor,
    *,
    s_base: torch.Tensor | None = None,
    s_delta: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack checkpoint down_proj_scale [E, 8192, 128] uint8 into branchless 4-bit delta tables."""
    if scales_u8.ndim != 3 or scales_u8.shape[1:] != (8192, 128) or scales_u8.dtype != torch.uint8:
        raise ValueError(f"pack_down_scales_4bit expects [E, 8192, 128] uint8, got {tuple(scales_u8.shape)} {scales_u8.dtype}")
    e = scales_u8.shape[0]
    if s_base is None:
        s_base = torch.empty((e, 128), dtype=torch.uint8, device=scales_u8.device)
    if s_delta is None:
        s_delta = torch.empty((e, 128, 4096), dtype=torch.uint8, device=scales_u8.device)
    _require_module().pack_down_scales_4bit(scales_u8.contiguous(), s_base, s_delta)
    return s_base, s_delta


@torch.library.custom_op(
    "flare::ergo_sparse_down_decode",
    mutates_args=("sparse_act_cnt", "v_buf", "slot_out", "y_out"),
)
def _ergo_sparse_down_decode_op(
    w_hbm: torch.Tensor,
    w_host: torch.Tensor,
    down_slot_map: torch.Tensor,
    s_base: torch.Tensor,
    s_delta: torch.Tensor,
    sparse_act_idx: torch.Tensor,
    sparse_act_cnt: torch.Tensor,
    sparse_act_val: torch.Tensor,
    sparse_meta: torch.Tensor,
    sparse_num_blocks: torch.Tensor,
    post_norm_w: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    v_buf: torch.Tensor,
    slot_out: torch.Tensor,
    shared_out: torch.Tensor | None,
    y_out: torch.Tensor,
    split_k: int,
    eps: float,
) -> None:
    _require_module().run_sparse_down_decode(
        w_hbm,
        w_host,
        down_slot_map,
        s_base,
        s_delta,
        sparse_act_idx,
        sparse_act_cnt,
        sparse_act_val,
        sparse_meta,
        sparse_num_blocks,
        post_norm_w,
        topk_idx,
        topk_weights,
        v_buf,
        slot_out,
        shared_out,
        y_out,
        split_k,
        eps,
    )


@_ergo_sparse_down_decode_op.register_fake
def _ergo_sparse_down_decode_op_fake(*args, **kwargs):
    return None


@torch.library.custom_op(
    "flare::ergo_sparse_down_decode_pdl",
    mutates_args=(
        "sparse_act_cnt",
        "sparse_tile_done",
        "sparse_ready_chunks",
        "sparse_ready_chunk_tail",
        "sparse_published_blocks",
        "sparse_task_cursor",
        "sparse_num_blocks",
        "v_buf",
        "slot_out",
        "y_out",
    ),
)
def _ergo_sparse_down_decode_pdl_op(
    w_hbm: torch.Tensor,
    w_host: torch.Tensor,
    down_slot_map: torch.Tensor,
    s_base: torch.Tensor,
    s_delta: torch.Tensor,
    sparse_act_idx: torch.Tensor,
    sparse_act_cnt: torch.Tensor,
    sparse_act_val: torch.Tensor,
    sparse_meta: torch.Tensor,
    sparse_num_blocks: torch.Tensor,
    sparse_tile_done: torch.Tensor,
    sparse_ready_chunks: torch.Tensor,
    sparse_ready_chunk_tail: torch.Tensor,
    sparse_published_blocks: torch.Tensor,
    sparse_task_cursor: torch.Tensor,
    post_norm_w: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    v_buf: torch.Tensor,
    slot_out: torch.Tensor,
    shared_out: torch.Tensor | None,
    y_out: torch.Tensor,
    persistent_ctas: int,
    eps: float,
) -> None:
    _require_module().run_sparse_down_decode_pdl(
        w_hbm,
        w_host,
        down_slot_map,
        s_base,
        s_delta,
        sparse_act_idx,
        sparse_act_cnt,
        sparse_act_val,
        sparse_meta,
        sparse_num_blocks,
        sparse_tile_done,
        sparse_ready_chunks,
        sparse_ready_chunk_tail,
        sparse_published_blocks,
        sparse_task_cursor,
        post_norm_w,
        topk_idx,
        topk_weights,
        v_buf,
        slot_out,
        shared_out,
        y_out,
        persistent_ctas,
        eps,
    )


@_ergo_sparse_down_decode_pdl_op.register_fake
def _ergo_sparse_down_decode_pdl_op_fake(*args, **kwargs):
    return None


@torch.library.custom_op(
    "flare::ergo_prefill_down",
    mutates_args=("slot_out", "sum_sq_buf", "y_out"),
)
def _ergo_prefill_down_op(
    w_hbm: torch.Tensor,
    w_host: torch.Tensor,
    down_slot_map: torch.Tensor,
    s_base: torch.Tensor,
    s_delta: torch.Tensor,
    dense_act_val: torch.Tensor,
    sparse_meta: torch.Tensor,
    sparse_num_blocks: torch.Tensor,
    post_norm_w: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    slot_out: torch.Tensor,
    sum_sq_buf: torch.Tensor,
    shared_out: torch.Tensor | None,
    y_out: torch.Tensor,
    block_m: int,
    eps: float,
    v_buf: torch.Tensor | None = None,
) -> None:
    _require_module().run_prefill_down(
        w_hbm,
        w_host,
        down_slot_map,
        s_base,
        s_delta,
        dense_act_val,
        sparse_meta,
        sparse_num_blocks,
        post_norm_w,
        topk_idx,
        topk_weights,
        slot_out,
        sum_sq_buf,
        shared_out,
        y_out,
        block_m,
        eps,
        v_buf,
    )


@_ergo_prefill_down_op.register_fake
def _ergo_prefill_down_op_fake(*args, **kwargs):
    return None


def run_sparse_down_decode(
    *,
    w_hbm: torch.Tensor,
    w_host: torch.Tensor,
    down_slot_map: torch.Tensor,
    s_base: torch.Tensor,
    s_delta: torch.Tensor,
    sparse_act_idx: torch.Tensor,
    sparse_act_cnt: torch.Tensor,
    sparse_act_val: torch.Tensor,
    sparse_meta: torch.Tensor,
    sparse_num_blocks: torch.Tensor,
    post_norm_w: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    v_buf: torch.Tensor,
    slot_out: torch.Tensor,
    shared_out: torch.Tensor | None,
    y_out: torch.Tensor,
    split_k: int = 4,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Execute sparse 1D-TMA down_proj + post-expert RMSNorm + weighted combine for T <= 32."""
    _ergo_sparse_down_decode_op(
        w_hbm,
        w_host,
        down_slot_map,
        s_base,
        s_delta,
        sparse_act_idx,
        sparse_act_cnt,
        sparse_act_val,
        sparse_meta,
        sparse_num_blocks,
        post_norm_w,
        topk_idx,
        topk_weights,
        v_buf,
        slot_out,
        shared_out,
        y_out,
        int(split_k),
        float(eps),
    )
    return y_out


def run_prefill_down(
    *,
    w_hbm: torch.Tensor,
    w_host: torch.Tensor,
    down_slot_map: torch.Tensor,
    s_base: torch.Tensor,
    s_delta: torch.Tensor,
    dense_act_val: torch.Tensor,
    sparse_meta: torch.Tensor,
    sparse_num_blocks: torch.Tensor,
    post_norm_w: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    slot_out: torch.Tensor,
    sum_sq_buf: torch.Tensor,
    shared_out: torch.Tensor | None,
    y_out: torch.Tensor,
    block_m: int,
    eps: float = 1e-12,
    v_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute Tensor Core down_proj + post-expert RMSNorm + weighted combine for prefill (T > 32)."""
    _ergo_prefill_down_op(
        w_hbm,
        w_host,
        down_slot_map,
        s_base,
        s_delta,
        dense_act_val,
        sparse_meta,
        sparse_num_blocks,
        post_norm_w,
        topk_idx,
        topk_weights,
        slot_out,
        sum_sq_buf,
        shared_out,
        y_out,
        int(block_m),
        float(eps),
        v_buf,
    )
    return y_out
