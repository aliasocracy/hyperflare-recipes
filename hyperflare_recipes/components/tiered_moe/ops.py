# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Dynamo and AOTInductor-safe custom operators for 3-tier MoE weight offloading."""

from __future__ import annotations

from contextlib import contextmanager
import itertools
from pathlib import Path

import torch

from hyperflare_recipes.components.tiered_moe_kernel import initialize as init_tiered_kernel
from ignition.preparation.persistent import _ACTIVE_STORAGE

_PRED_PARAMS: dict[int, tuple[float, float, float, float, float, float, float, int]] = {}
_PRED_PARAM_HANDLES = itertools.count(1)


def register_pred_params(
    inv_h_scale: float,
    gamma_dma: float,
    gamma_nvme: float,
    cal_alpha_dma: float,
    cal_beta_dma: float,
    cal_alpha_nvme: float,
    cal_beta_nvme: float,
    use_calibrated: int,
) -> int:
    """Register per-layer learned predictor calibration scalars behind an unbacked integer handle."""
    handle = next(_PRED_PARAM_HANDLES)
    _PRED_PARAMS[handle] = (
        float(inv_h_scale),
        float(gamma_dma),
        float(gamma_nvme),
        float(cal_alpha_dma),
        float(cal_beta_dma),
        float(cal_alpha_nvme),
        float(cal_beta_nvme),
        int(use_calibrated),
    )
    return handle


@contextmanager
def temporary_expert_loading():
    """Temporarily detach active CoreStorage so streamed expert weights stay out of persistent arenas."""
    token = _ACTIVE_STORAGE.set(None)
    try:
        yield
    finally:
        _ACTIVE_STORAGE.reset(token)


def _kernel_mod(cache_dir: str):
    return init_tiered_kernel(Path(cache_dir))


# State list layout (22 tensors, all persistent on CUDA):
#   [0] control, [1] dev_comp, [2] dir_meta,
#   [3] vram_slot, [4] ram_slot,
#   [5] inflight_slot, [6] inflight_is_bypass, [7] inflight_comp, [8] inflight_cookie,
#   [9] ram_inflight_slot, [10] ram_inflight_comp, [11] ram_inflight_cookie,
#   [12] admit_score,
#   [13] vram_owner, [14] vram_last_use, [15] vram_pin_step, [16] vram_slot_comp, [17] vram_slot_cookie,
#   [18] ram_owner, [19] ram_last_use, [20] ram_slot_comp, [21] ram_slot_cookie
#
# state_reads removes index [2] (dir_meta), yielding 21 tensors indexed [0..20].
#
# Active scratch list layout (5 tensors):
#   [0] active_count, [1] active_expert_ids, [2] gather_src_slots, [3] wait_comp_slots, [4] wait_cookies
#
# Staging list layout (8 tensors):
#   [0] stg_w1, [1] stg_w2, [2] stg_w1s, [3] stg_w2s, [4] stg_a1g, [5] stg_w1a, [6] stg_a2g, [7] stg_w2a


@torch.library.custom_op(
    "flare::tiered_moe_demand_and_remap",
    mutates_args=("dir_meta", "active_count", "out_local_ids", "out_weights"),
)
def _op_demand_and_remap(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    active_count: torch.Tensor,
    active_reads: list[torch.Tensor],
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    num_valid_tokens: torch.Tensor | None,
    out_local_ids: torch.Tensor,
    out_weights: torch.Tensor,
    layer: int,
    num_experts: int,
    s_active: int,
    tile_start: int,
    tile_end: int,
    cache_dir: str,
) -> None:
    _kernel_mod(cache_dir).tiered_moe_demand_and_remap(
        state_reads[0], state_reads[1], dir_meta,
        state_reads[2], state_reads[3],
        state_reads[4], state_reads[5], state_reads[6], state_reads[7],
        state_reads[8], state_reads[9], state_reads[10],
        state_reads[11],
        state_reads[12], state_reads[13], state_reads[14], state_reads[15], state_reads[16],
        state_reads[17], state_reads[18], state_reads[19], state_reads[20],
        route_ids, route_weights, num_valid_tokens,
        out_local_ids, out_weights,
        active_count, active_reads[0], active_reads[1], active_reads[2], active_reads[3],
        layer, num_experts, s_active, tile_start, tile_end,
    )


@_op_demand_and_remap.register_fake
def _fake_demand_and_remap(
    dir_meta, state_reads, active_count, active_reads, route_ids, route_weights, num_valid_tokens,
    out_local_ids, out_weights, layer, num_experts, s_active, tile_start, tile_end, cache_dir,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_demand_and_wait",
    mutates_args=("dir_meta", "active_count", "out_local_ids", "out_weights"),
)
def _op_demand_and_wait(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    active_count: torch.Tensor,
    active_reads: list[torch.Tensor],
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    num_valid_tokens: torch.Tensor | None,
    out_local_ids: torch.Tensor,
    out_weights: torch.Tensor,
    layer: int,
    num_experts: int,
    s_active: int,
    tile_start: int,
    tile_end: int,
    cache_dir: str,
) -> None:
    _kernel_mod(cache_dir).tiered_moe_demand_and_wait(
        state_reads[0], state_reads[1], dir_meta,
        state_reads[2], state_reads[3],
        state_reads[4], state_reads[5], state_reads[6], state_reads[7],
        state_reads[8], state_reads[9], state_reads[10],
        state_reads[11],
        state_reads[12], state_reads[13], state_reads[14], state_reads[15], state_reads[16],
        state_reads[17], state_reads[18], state_reads[19], state_reads[20],
        route_ids, route_weights, num_valid_tokens,
        out_local_ids, out_weights,
        active_count, active_reads[0], active_reads[1], active_reads[2], active_reads[3],
        layer, num_experts, s_active, tile_start, tile_end,
    )


@_op_demand_and_wait.register_fake
def _fake_demand_and_wait(
    dir_meta, state_reads, active_count, active_reads, route_ids, route_weights, num_valid_tokens,
    out_local_ids, out_weights, layer, num_experts, s_active, tile_start, tile_end, cache_dir,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_tile_prepare",
    mutates_args=("dir_meta", "active_count", "staging", "out_local_ids", "out_weights"),
)
def _op_tile_prepare(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    device_pool: torch.Tensor,
    active_count: torch.Tensor,
    active_reads: list[torch.Tensor],
    staging: list[torch.Tensor],
    layer_scales: list[torch.Tensor],
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    num_valid_tokens: torch.Tensor | None,
    out_local_ids: torch.Tensor,
    out_weights: torch.Tensor,
    layer: int,
    num_experts: int,
    s_active: int,
    tile_start: int,
    tile_end: int,
    slab_bytes: int,
    b_w1: int,
    b_w2: int,
    b_w1s: int,
    b_w2s: int,
    cache_dir: str,
) -> None:
    mod = _kernel_mod(cache_dir)
    mod.tiered_moe_demand_and_remap(
        state_reads[0], state_reads[1], dir_meta,
        state_reads[2], state_reads[3],
        state_reads[4], state_reads[5], state_reads[6], state_reads[7],
        state_reads[8], state_reads[9], state_reads[10],
        state_reads[11],
        state_reads[12], state_reads[13], state_reads[14], state_reads[15], state_reads[16],
        state_reads[17], state_reads[18], state_reads[19], state_reads[20],
        route_ids, route_weights, num_valid_tokens,
        out_local_ids, out_weights,
        active_count, active_reads[0], active_reads[1], active_reads[2], active_reads[3],
        layer, num_experts, s_active, tile_start, tile_end,
    )
    mod.tiered_moe_wait_and_gather(
        state_reads[0], state_reads[1], dir_meta, device_pool,
        state_reads[2], state_reads[3], state_reads[4], state_reads[5],
        state_reads[8], state_reads[9],
        state_reads[12], state_reads[15], state_reads[17], state_reads[19],
        active_count, active_reads[0], active_reads[1], active_reads[2], active_reads[3],
        staging[0], staging[1], staging[2], staging[3],
        staging[4], staging[5], staging[6], staging[7],
        layer_scales[0], layer_scales[1], layer_scales[2], layer_scales[3],
        layer, num_experts, slab_bytes, b_w1, b_w2, b_w1s, b_w2s,
    )


@_op_tile_prepare.register_fake
def _fake_tile_prepare(
    dir_meta, state_reads, device_pool, active_count, active_reads, staging, layer_scales,
    route_ids, route_weights, num_valid_tokens, out_local_ids, out_weights,
    layer, num_experts, s_active, tile_start, tile_end,
    slab_bytes, b_w1, b_w2, b_w1s, b_w2s, cache_dir,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_fork_direct_prefetch",
    mutates_args=("dir_meta", "pred_tok"),
)
def _op_fork_direct_prefetch(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    pred_tok: torch.Tensor,
    pred_reads: list[torch.Tensor],
    source: torch.Tensor,
    num_valid_tokens: torch.Tensor | None,
    order_dep: torch.Tensor,
    w_router_dma: torch.Tensor,
    bias_dma: torch.Tensor | None,
    w_router_nvme: torch.Tensor | None,
    bias_nvme: torch.Tensor | None,
    tl_dma: int,
    m_dma: int,
    tl_nvme: int,
    m_nvme: int,
    spec_width: int,
    is_sigmoid: int,
    max_bg_inflight: int,
    auxiliary_stream: int,
    cache_dir: str,
) -> None:
    del pred_tok, order_dep
    main = torch.cuda.current_stream(source.device)
    pred_nv: torch.Tensor | None = None
    if num_valid_tokens is not None:
        # Copy transient num_valid_tokens into a persistent 4-byte slot on the main stream before
        # forking so main-stream transient arena reuse cannot clobber it while auxiliary kernels run.
        pred_nv = pred_reads[3]
        pred_nv.copy_(num_valid_tokens.reshape(1), non_blocking=True)
    auxiliary = torch.cuda.ExternalStream(auxiliary_stream, device=source.device)
    auxiliary.wait_stream(main)
    with torch.cuda.stream(auxiliary):
        _kernel_mod(cache_dir).tiered_moe_direct_prefetch(
            state_reads[0], state_reads[1], dir_meta,
            state_reads[2], state_reads[3],
            state_reads[4], state_reads[5], state_reads[6], state_reads[7],
            state_reads[8], state_reads[9], state_reads[10],
            state_reads[11],
            state_reads[12], state_reads[13], state_reads[14], state_reads[15], state_reads[16],
            state_reads[17], state_reads[18], state_reads[19], state_reads[20],
            source, pred_nv, pred_reads[0],
            w_router_dma, bias_dma,
            tl_dma, m_dma,
            w_router_nvme, bias_nvme,
            tl_nvme if w_router_nvme is not None else -1, m_nvme,
            spec_width, is_sigmoid, max_bg_inflight,
        )


@_op_fork_direct_prefetch.register_fake
def _fake_fork_direct_prefetch(
    dir_meta, state_reads, pred_tok, pred_reads, source, num_valid_tokens, order_dep,
    w_router_dma, bias_dma, w_router_nvme, bias_nvme,
    tl_dma, m_dma, tl_nvme, m_nvme, spec_width, is_sigmoid, max_bg_inflight,
    auxiliary_stream, cache_dir,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_fork_predict_shadow_recur",
    mutates_args=("dir_meta", "pred_tok"),
)
def _op_fork_predict_shadow_recur(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    pred_tok: torch.Tensor,
    pred_reads: list[torch.Tensor],
    source: torch.Tensor,
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    num_valid_tokens: torch.Tensor | None,
    order_dep: torch.Tensor,
    shared_weights: list[torch.Tensor],
    layer_weights: list[torch.Tensor | None],
    w_router_dma: torch.Tensor,
    bias_dma: torch.Tensor | None,
    w_router_nvme: torch.Tensor | None,
    bias_nvme: torch.Tensor | None,
    layer: int,
    tl_dma: int,
    m_dma: int,
    tl_nvme: int,
    m_nvme: int,
    spec_width: int,
    is_sigmoid: int,
    max_bg_inflight: int,
    inv_h_scale: float,
    gamma_dma: float,
    gamma_nvme: float,
    cal_alpha_dma: float,
    cal_beta_dma: float,
    cal_alpha_nvme: float,
    cal_beta_nvme: float,
    use_calibrated: int,
    top_k_margin: int,
    auxiliary_stream: int,
    cache_dir: str,
) -> None:
    del order_dep
    main = torch.cuda.current_stream(source.device)
    pred_nv: torch.Tensor | None = None
    if num_valid_tokens is not None:
        # Copy transient num_valid_tokens into a persistent 4-byte slot on the main stream before
        # forking so main-stream transient arena reuse cannot clobber it while auxiliary kernels run.
        pred_nv = pred_reads[3]
        pred_nv.copy_(num_valid_tokens.reshape(1), non_blocking=True)
    auxiliary = torch.cuda.ExternalStream(auxiliary_stream, device=source.device)
    auxiliary.wait_stream(main)
    with torch.cuda.stream(auxiliary):
        _kernel_mod(cache_dir).tiered_moe_predict_shadow_recur_and_issue(
            state_reads[0], state_reads[1], dir_meta,
            state_reads[2], state_reads[3],
            state_reads[4], state_reads[5], state_reads[6], state_reads[7],
            state_reads[8], state_reads[9], state_reads[10],
            state_reads[11],
            state_reads[12], state_reads[13], state_reads[14], state_reads[15], state_reads[16],
            state_reads[17], state_reads[18], state_reads[19], state_reads[20],
            source, route_ids, route_weights, pred_nv,
            pred_tok, pred_reads[0], pred_reads[1], pred_reads[2],
            shared_weights,
            layer_weights[0], layer_weights[1], layer_weights[2], layer_weights[3],
            layer_weights[4], layer_weights[5],
            w_router_dma, bias_dma,
            layer_weights[6], layer_weights[7],
            layer, tl_dma, m_dma,
            layer_weights[8], layer_weights[9],
            w_router_nvme, bias_nvme,
            layer_weights[10], layer_weights[11],
            tl_nvme if w_router_nvme is not None else -1, m_nvme,
            spec_width, is_sigmoid, max_bg_inflight,
            inv_h_scale, gamma_dma, gamma_nvme,
            cal_alpha_dma, cal_beta_dma,
            cal_alpha_nvme, cal_beta_nvme,
            use_calibrated, top_k_margin,
        )


@_op_fork_predict_shadow_recur.register_fake
def _fake_fork_predict_shadow_recur(
    dir_meta, state_reads, pred_tok, pred_reads, source, route_ids, route_weights, num_valid_tokens,
    order_dep, shared_weights, layer_weights, w_router_dma, bias_dma, w_router_nvme, bias_nvme,
    layer, tl_dma, m_dma, tl_nvme, m_nvme, spec_width, is_sigmoid, max_bg_inflight,
    inv_h_scale, gamma_dma, gamma_nvme, cal_alpha_dma, cal_beta_dma, cal_alpha_nvme, cal_beta_nvme,
    use_calibrated, top_k_margin, auxiliary_stream, cache_dir,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_fork_predict_shadow_recur_handle",
    mutates_args=("dir_meta", "pred_tok"),
)
def _op_fork_predict_shadow_recur_handle(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    pred_tok: torch.Tensor,
    pred_reads: list[torch.Tensor],
    source: torch.Tensor,
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    num_valid_tokens: torch.Tensor | None,
    order_dep: torch.Tensor,
    shared_weights: list[torch.Tensor],
    layer_weights: list[torch.Tensor | None],
    w_router_dma: torch.Tensor,
    bias_dma: torch.Tensor | None,
    w_router_nvme: torch.Tensor | None,
    bias_nvme: torch.Tensor | None,
    layer: int,
    tl_dma: int,
    m_dma: int,
    tl_nvme: int,
    m_nvme: int,
    spec_width: int,
    is_sigmoid: int,
    max_bg_inflight: int,
    pred_params_handle: int,
    top_k_margin: int,
    auxiliary_stream: int,
    cache_dir: str,
) -> None:
    (
        inv_h_scale,
        gamma_dma,
        gamma_nvme,
        cal_alpha_dma,
        cal_beta_dma,
        cal_alpha_nvme,
        cal_beta_nvme,
        use_calibrated,
    ) = _PRED_PARAMS[int(pred_params_handle)]
    del order_dep
    main = torch.cuda.current_stream(source.device)
    pred_nv: torch.Tensor | None = None
    if num_valid_tokens is not None:
        pred_nv = pred_reads[3]
        pred_nv.copy_(num_valid_tokens.reshape(1), non_blocking=True)
    auxiliary = torch.cuda.ExternalStream(auxiliary_stream, device=source.device)
    auxiliary.wait_stream(main)
    with torch.cuda.stream(auxiliary):
        _kernel_mod(cache_dir).tiered_moe_predict_shadow_recur_and_issue(
            state_reads[0], state_reads[1], dir_meta,
            state_reads[2], state_reads[3],
            state_reads[4], state_reads[5], state_reads[6], state_reads[7],
            state_reads[8], state_reads[9], state_reads[10],
            state_reads[11],
            state_reads[12], state_reads[13], state_reads[14], state_reads[15], state_reads[16],
            state_reads[17], state_reads[18], state_reads[19], state_reads[20],
            source, route_ids, route_weights, pred_nv,
            pred_tok, pred_reads[0], pred_reads[1], pred_reads[2],
            shared_weights,
            layer_weights[0], layer_weights[1], layer_weights[2], layer_weights[3],
            layer_weights[4], layer_weights[5],
            w_router_dma, bias_dma,
            layer_weights[6], layer_weights[7],
            layer, tl_dma, m_dma,
            layer_weights[8], layer_weights[9],
            w_router_nvme, bias_nvme,
            layer_weights[10], layer_weights[11],
            tl_nvme if w_router_nvme is not None else -1, m_nvme,
            spec_width, is_sigmoid, max_bg_inflight,
            inv_h_scale, gamma_dma, gamma_nvme,
            cal_alpha_dma, cal_beta_dma,
            cal_alpha_nvme, cal_beta_nvme,
            use_calibrated, top_k_margin,
        )


@_op_fork_predict_shadow_recur_handle.register_fake
def _fake_fork_predict_shadow_recur_handle(
    dir_meta, state_reads, pred_tok, pred_reads, source, route_ids, route_weights, num_valid_tokens,
    order_dep, shared_weights, layer_weights, w_router_dma, bias_dma, w_router_nvme, bias_nvme,
    layer, tl_dma, m_dma, tl_nvme, m_nvme, spec_width, is_sigmoid, max_bg_inflight,
    pred_params_handle, top_k_margin, auxiliary_stream, cache_dir,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_join_predict",
    mutates_args=("dir_meta", "pred_tok"),
)
def _op_join_predict(
    dir_meta: torch.Tensor,
    pred_tok: torch.Tensor,
    source: torch.Tensor,
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    num_valid_tokens: torch.Tensor | None,
    routed_out: torch.Tensor,
    auxiliary_stream: int,
) -> None:
    del dir_meta, pred_tok, source, route_ids, route_weights, num_valid_tokens
    main = torch.cuda.current_stream(routed_out.device)
    auxiliary = torch.cuda.ExternalStream(auxiliary_stream, device=routed_out.device)
    main.wait_stream(auxiliary)


@_op_join_predict.register_fake
def _fake_join_predict(
    dir_meta, pred_tok, source, route_ids, route_weights, num_valid_tokens,
    routed_out, auxiliary_stream,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_wait_and_gather",
    mutates_args=("dir_meta", "staging", "local_ids_dep"),
)
def _op_wait_and_gather(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    device_pool: torch.Tensor,
    active_count: torch.Tensor,
    active_reads: list[torch.Tensor],
    staging: list[torch.Tensor],
    layer_scales: list[torch.Tensor],
    local_ids_dep: torch.Tensor,
    pred_order_dep: torch.Tensor,
    layer: int,
    num_experts: int,
    slab_bytes: int,
    b_w1: int,
    b_w2: int,
    b_w1s: int,
    b_w2s: int,
    cache_dir: str,
) -> None:
    del local_ids_dep, pred_order_dep
    _kernel_mod(cache_dir).tiered_moe_wait_and_gather(
        state_reads[0], state_reads[1], dir_meta, device_pool,
        state_reads[2], state_reads[3], state_reads[4], state_reads[5],
        state_reads[8], state_reads[9],
        state_reads[12], state_reads[15], state_reads[17], state_reads[19],
        active_count, active_reads[0], active_reads[1], active_reads[2], active_reads[3],
        staging[0], staging[1], staging[2], staging[3],
        staging[4], staging[5], staging[6], staging[7],
        layer_scales[0], layer_scales[1], layer_scales[2], layer_scales[3],
        layer, num_experts, slab_bytes, b_w1, b_w2, b_w1s, b_w2s,
    )


@_op_wait_and_gather.register_fake
def _fake_wait_and_gather(
    dir_meta, state_reads, device_pool, active_count, active_reads, staging, layer_scales, local_ids_dep, pred_order_dep,
    layer, num_experts, slab_bytes, b_w1, b_w2, b_w1s, b_w2s, cache_dir,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_wait_only",
    mutates_args=("dir_meta", "local_ids_dep"),
)
def _op_wait_only(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    active_count: torch.Tensor,
    active_reads: list[torch.Tensor],
    local_ids_dep: torch.Tensor,
    pred_order_dep: torch.Tensor,
    layer: int,
    num_experts: int,
    cache_dir: str,
) -> None:
    del local_ids_dep, pred_order_dep
    _kernel_mod(cache_dir).tiered_moe_wait_only(
        state_reads[0], state_reads[1], dir_meta,
        state_reads[2], state_reads[3], state_reads[4], state_reads[5],
        state_reads[8], state_reads[9],
        state_reads[12], state_reads[15], state_reads[17], state_reads[19],
        active_count, active_reads[0], active_reads[2], active_reads[3],
        layer, num_experts,
    )


@_op_wait_only.register_fake
def _fake_wait_only(
    dir_meta, state_reads, active_count, active_reads, local_ids_dep, pred_order_dep,
    layer, num_experts, cache_dir,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_prefill_plan",
    mutates_args=("dir_meta", "slot_map", "active_flag", "cold_count"),
)
def _op_prefill_plan(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    expert_tile_base: torch.Tensor,
    order_dep: torch.Tensor,
    slot_map: torch.Tensor,
    active_flag: torch.Tensor,
    cold_experts: torch.Tensor,
    cold_count: torch.Tensor,
    wave_slots: torch.Tensor,
    wave_comp: torch.Tensor,
    wave_cookies: torch.Tensor,
    wave_rslots: torch.Tensor,
    layer: int,
    num_experts: int,
    wave_cap: int,
    cache_dir: str,
) -> None:
    del order_dep
    _kernel_mod(cache_dir).tiered_moe_prefill_plan(
        state_reads[0], state_reads[1], dir_meta,
        state_reads[2], state_reads[3],
        state_reads[4], state_reads[5], state_reads[6], state_reads[7],
        state_reads[8], state_reads[9], state_reads[10],
        state_reads[12], state_reads[13], state_reads[14], state_reads[15], state_reads[16],
        state_reads[17], state_reads[18], state_reads[19], state_reads[20],
        expert_tile_base,
        slot_map, active_flag,
        cold_experts, cold_count,
        wave_slots, wave_comp, wave_cookies, wave_rslots,
        layer, num_experts, wave_cap,
    )


@_op_prefill_plan.register_fake
def _fake_prefill_plan(
    dir_meta, state_reads, expert_tile_base, order_dep,
    slot_map, active_flag, cold_experts, cold_count,
    wave_slots, wave_comp, wave_cookies, wave_rslots,
    layer, num_experts, wave_cap, cache_dir,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_prefill_wave_prepare",
    mutates_args=("dir_meta", "slot_map", "active_flag"),
)
def _op_prefill_wave_prepare(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    order_dep: torch.Tensor,
    slot_map: torch.Tensor,
    active_flag: torch.Tensor,
    cold_experts: torch.Tensor,
    cold_count: torch.Tensor,
    wave_slots: torch.Tensor,
    wave_comp: torch.Tensor,
    wave_cookies: torch.Tensor,
    wave_rslots: torch.Tensor,
    layer: int,
    num_experts: int,
    wave_idx: int,
    wave_cap: int,
    cache_dir: str,
) -> None:
    del order_dep
    _kernel_mod(cache_dir).tiered_moe_prefill_wave_prepare(
        state_reads[0], state_reads[1], dir_meta,
        state_reads[3],
        state_reads[4], state_reads[5],
        state_reads[12], state_reads[13], state_reads[14], state_reads[15], state_reads[16],
        state_reads[18], state_reads[19], state_reads[20],
        slot_map, active_flag,
        cold_experts, cold_count,
        wave_slots, wave_comp, wave_cookies, wave_rslots,
        layer, num_experts, wave_idx, wave_cap,
    )


@_op_prefill_wave_prepare.register_fake
def _fake_prefill_wave_prepare(
    dir_meta, state_reads, order_dep,
    slot_map, active_flag, cold_experts, cold_count,
    wave_slots, wave_comp, wave_cookies, wave_rslots,
    layer, num_experts, wave_idx, wave_cap, cache_dir,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_prefill_prefetch_tile",
    mutates_args=("dir_meta", "local_ids_dep"),
)
def _op_prefill_prefetch_tile(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    staging_dep: torch.Tensor,
    local_ids_dep: torch.Tensor,
    route_ids: torch.Tensor,
    num_valid_tokens: torch.Tensor | None,
    layer: int,
    num_experts: int,
    next_tile_start: int,
    next_tile_end: int,
    cache_dir: str,
) -> None:
    del staging_dep, local_ids_dep
    _kernel_mod(cache_dir).tiered_moe_prefill_prefetch_tile(
        state_reads[0], state_reads[1], dir_meta,
        state_reads[2], state_reads[3],
        state_reads[4], state_reads[5], state_reads[6], state_reads[7],
        state_reads[8], state_reads[9], state_reads[10],
        state_reads[12], state_reads[13], state_reads[14], state_reads[15], state_reads[16],
        state_reads[17], state_reads[18], state_reads[19], state_reads[20],
        route_ids, num_valid_tokens,
        layer, num_experts, next_tile_start, next_tile_end,
    )


@_op_prefill_prefetch_tile.register_fake
def _fake_prefill_prefetch_tile(
    dir_meta, state_reads, staging_dep, local_ids_dep, route_ids, num_valid_tokens,
    layer, num_experts, next_tile_start, next_tile_end, cache_dir,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_embed_prefetch",
    mutates_args=("dir_meta", "pred_tok"),
)
def _op_embed_prefetch(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    pred_tok: torch.Tensor,
    pred_reads: list[torch.Tensor],
    embedding: torch.Tensor,
    num_valid_tokens: torch.Tensor | None,
    fc1_w: torch.Tensor,
    fc1_b: torch.Tensor,
    fc2_w: torch.Tensor,
    fc2_b: torch.Tensor,
    w_router_tgt: torch.Tensor,
    bias_tgt: torch.Tensor | None,
    target_layer: int,
    m_dma: int,
    m_nvme: int,
    spec_width: int,
    is_sigmoid: int,
    max_bg_inflight: int,
    gamma_e: float,
    cal_alpha: float,
    cal_beta: float,
    use_calibrated: int,
    top_k_margin: int,
    cache_dir: str,
) -> None:
    _kernel_mod(cache_dir).tiered_moe_embed_prefetch(
        state_reads[0], state_reads[1], dir_meta,
        state_reads[2], state_reads[3],
        state_reads[4], state_reads[5], state_reads[6], state_reads[7],
        state_reads[8], state_reads[9], state_reads[10],
        state_reads[11],
        state_reads[12], state_reads[13], state_reads[14], state_reads[15], state_reads[16],
        state_reads[17], state_reads[18], state_reads[19], state_reads[20],
        embedding, num_valid_tokens, pred_tok, pred_reads[0],
        fc1_w, fc1_b, fc2_w, fc2_b,
        w_router_tgt, bias_tgt,
        target_layer, m_dma, m_nvme, spec_width, is_sigmoid, max_bg_inflight,
        gamma_e, cal_alpha, cal_beta, use_calibrated, top_k_margin,
    )


@_op_embed_prefetch.register_fake
def _fake_embed_prefetch(
    dir_meta, state_reads, pred_tok, pred_reads, embedding, num_valid_tokens,
    fc1_w, fc1_b, fc2_w, fc2_b, w_router_tgt, bias_tgt,
    target_layer, m_dma, m_nvme, spec_width, is_sigmoid, max_bg_inflight,
    gamma_e, cal_alpha, cal_beta, use_calibrated, top_k_margin, cache_dir,
) -> None:
    pass
