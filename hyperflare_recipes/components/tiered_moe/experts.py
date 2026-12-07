# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""PreparedTieredRoutedExperts dispatch over SM120 direct-pool NVFP4 or staged b12x."""

from __future__ import annotations

from typing import Any, ClassVar

import torch

from b12x._lib.compile_plan import retain_compiled_programs
from b12x.moe._shared.kernels.nvfp4_decode_tc import (
    compile_nvfp4_decode_tc,
    nvfp4_decode_tc_scratch_layout,
    nvfp4_decode_tc_supported,
)
from b12x.moe._shared.kernels.nvfp4_prefill_direct_pool import (
    compile_nvfp4_prefill_direct_pool_prepare,
    compile_nvfp4_prefill_direct_pool_wave,
    nvfp4_prefill_direct_pool_scratch_nbytes,
    nvfp4_prefill_direct_pool_supported,
)
from b12x.preparation import PreparationSession
from hyperflare_recipes.components.moe import PreparedRoutedExperts
from hyperflare_recipes.components.tiered_moe.ops import (
    _op_demand_and_remap,
    _op_demand_and_wait,
    _op_fork_direct_prefetch,
    _op_fork_predict_shadow_recur_handle,
    _op_prefill_plan,
    _op_prefill_prefetch_tile,
    _op_prefill_wave_prepare,
    _op_tile_prepare,
    _op_wait_and_gather,
    _op_wait_only,
    register_pred_params,
)
from hyperflare_recipes.components.tiered_moe.packer import OffloadedLayerScales
from hyperflare_recipes.components.tiered_moe.runtime import TieredMoeRuntime


class _DirectPoolMemoryRequirements:
    """Zero-arena requirement reported by direct-pool operators that allocate transient scratch."""

    scratch_nbytes: int = 0
    scratch: Any = None


class _DirectPoolPlan:
    """Lightweight plan stand-in for ScratchArena and ConcurrentSharedExpert when staging is omitted."""

    _prepared: Any = None

    def memory_requirements(self) -> _DirectPoolMemoryRequirements:
        return _DirectPoolMemoryRequirements()


class PreparedTieredRoutedExperts:
    """Drop-in replacement for PreparedRoutedExperts backed by TieredMoeRuntime."""

    _is_tiered_routed_experts: ClassVar[bool] = True

    @classmethod
    def from_offloaded_scales(
        cls,
        source: torch.Tensor,
        experts: OffloadedLayerScales,
        ids: torch.Tensor,
        weights: torch.Tensor,
        output: torch.Tensor,
        *,
        session: PreparationSession,
        name: str,
        workspace: Any = None,
        router_plan: Any = None,
        a4_prefill: bool = False,
        a4_prefill_terms: int | None = None,
        routing: Any = None,
        router: Any = None,
        route_output: Any = None,
        activation_mode: Any = None,
        a_scales: Any = None,
        reserve_sms: int = 0,
        spec_width: int | None = None,
    ) -> PreparedTieredRoutedExperts:
        """Construct from ``OffloadedLayerScales`` via ``PreparedRoutedExperts.__new__``."""
        runtime = experts.runtime
        if runtime is None or experts.layer < 0:
            raise RuntimeError(
                "OffloadedLayerScales must be bound to a TieredMoeRuntime before preparing routed experts"
            )
        if router is not None or route_output is not None or a_scales is not None:
            raise ValueError(
                "tiered MoE offloading does not support integrated routing, route_output, or prequantized a_scales"
            )
        if routing is not None or activation_mode is not None:
            raise ValueError(
                "tiered MoE offloading does not support custom routing specs or activation_mode overrides"
            )
        effective_width = min(int(source.shape[0]), 8) if spec_width is None else spec_width
        return cls(
            source,
            runtime,
            experts.layer,
            ids,
            weights,
            output,
            session=session,
            name=name,
            workspace=workspace,
            router_plan=router_plan,
            a4_prefill=a4_prefill,
            a4_prefill_terms=a4_prefill_terms,
            reserve_sms=reserve_sms,
            spec_width=effective_width,
        )

    def __init__(
        self,
        source: torch.Tensor,
        runtime: TieredMoeRuntime,
        layer: int,
        ids: torch.Tensor,
        weights: torch.Tensor,
        output: torch.Tensor,
        *,
        session: PreparationSession,
        name: str,
        workspace: Any = None,
        router_plan: Any = None,
        a4_prefill: bool = False,
        a4_prefill_terms: int | None = None,
        reserve_sms: int = 0,
        spec_width: int = 1,
    ) -> None:
        from hyperflare_recipes.components.moe import validate_a4_prefill_terms

        validate_a4_prefill_terms(a4_prefill_terms, a4_prefill=bool(a4_prefill))
        self.runtime = runtime
        self.stream_handle = runtime.stream_handle
        self.layer = layer
        self._layer_handle = int(layer)
        self._slab_bytes = runtime.layout.slab_bytes
        self._b_w1 = runtime.layout.b_w1
        self._b_w2 = runtime.layout.b_w2
        self._b_w1s = runtime.layout.b_w1s
        self._b_w2s = runtime.layout.b_w2s
        self.spec_width = spec_width
        self.tokens = int(source.shape[0])
        self.top_k = int(ids.shape[1])
        max_dec_toks = getattr(runtime.config, "max_decode_tokens", 8)
        self.is_tiled_prefill = (self.tokens * self.top_k > runtime.config.s_active_decode) or (self.tokens > max_dec_toks)
        self.s_active = runtime.config.s_active_prefill if self.is_tiled_prefill else runtime.config.s_active_decode
        self.reduces_into_shared = False
        self._supports_defer_join = True

        # Snapshot immutable tensor lists for clean AOT compilation.
        lay = runtime.layer_scales[layer]
        self._layer_scales_list: list[torch.Tensor] = [
            lay.a1_gscale, lay.w1_alphas, lay.a2_gscale, lay.w2_alphas,
        ]
        self._tl_dma, self._tl_nvme = runtime.horizons_for_layer(layer)
        # Dynamo unbacked SymInt guards assert 0 <= handle; map disabled (-1) horizons to 0 and
        # let ops.py restore -1 when w_router_nvme is None.
        self._tl_dma_handle = max(0, int(self._tl_dma))
        self._tl_nvme_handle = max(0, int(self._tl_nvme))
        pred_routers = getattr(runtime, "pred_router_weights", runtime.router_weights)
        self._w_router_dma = (
            pred_routers[self._tl_dma]
            if 0 <= self._tl_dma < len(pred_routers)
            else None
        )
        self._bias_dma = (
            runtime.router_biases[self._tl_dma]
            if 0 <= self._tl_dma < len(runtime.router_biases)
            else None
        )
        self._w_router_nvme = (
            pred_routers[self._tl_nvme]
            if 0 <= self._tl_nvme < len(pred_routers)
            else None
        )
        self._bias_nvme = (
            runtime.router_biases[self._tl_nvme]
            if 0 <= self._tl_nvme < len(runtime.router_biases)
            else None
        )
        self._has_tl_dma = bool(self._tl_dma >= 0 and self._w_router_dma is not None)
        if runtime.config.predictor_mode == "learned" and layer in runtime.layer_pred_weights:
            self._pred_weights_list: list[torch.Tensor | None] = runtime.layer_pred_weights[layer]
            self._pred_meta = runtime.layer_pred_meta.get(layer, (1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0))
            self._shadow_shared_weights: list[torch.Tensor] = runtime.shadow_shared_weights
            self._inv_h_scale = runtime.layer_inv_h_scale.get(layer, 1.0)
            self._pred_params_handle = register_pred_params(self._inv_h_scale, *self._pred_meta)
        else:
            self._pred_weights_list = []
            self._pred_meta = (1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0)
            self._shadow_shared_weights = []
            self._inv_h_scale = 1.0
            self._pred_params_handle = 0
        w_eff = min(max(self.spec_width, self.tokens), 8)
        self._w_eff = w_eff
        dma_hi = 40 if runtime.config.num_experts >= 512 else 16
        nvme_hi = 36 if runtime.config.num_experts >= 512 else 18
        self._m_dma = max(8, min(dma_hi, int(round(self.top_k * (0.90 + 0.35 * (w_eff - 1))))))
        self._m_nvme = max(10, min(nvme_hi, int(round(self.top_k * (1.05 + 0.35 * (w_eff - 1))))))

        # Evaluate zero-copy SM120 NVFP4 direct-pool eligibility before allocating any staging buffer.
        hidden = int(source.shape[1])
        inter = int(runtime.config.intermediate_size)
        impl_plan = getattr(runtime.layout, "template_impl_plan", None)
        quant_modes = getattr(impl_plan, "quant_modes", ())
        activation = str(getattr(impl_plan, "activation", "silu"))
        w13_layout = str(getattr(impl_plan, "w13_layout", "w13"))
        swiglu_limit = getattr(impl_plan, "swiglu_limit", None)
        swiglu_clamp_after_silu = bool(getattr(impl_plan, "swiglu_clamp_after_silu", False))
        off_w1 = 0
        off_w2 = self._b_w1
        off_w1s = self._b_w1 + self._b_w2
        off_w2s = self._b_w1 + self._b_w2 + self._b_w1s
        self._direct_pool_inter = inter
        self._direct_pool_hidden = hidden
        self._direct_pool_w13_layout = w13_layout
        self._direct_pool_swiglu_limit = 1.0e30 if swiglu_limit is None else float(swiglu_limit)
        self._direct_pool_swiglu_clamp_after_silu = swiglu_clamp_after_silu
        self._direct_pool_scratch_bytes = 0
        self._direct_pool_prefill_tile_m = 64
        self._direct_pool_prefill_scratch_bytes = 0
        self._direct_pool_prefill_share_a1 = False
        self._direct_pool_prefill_wave_cap = 0
        self._direct_pool_prefill_k_max = 0

        base_direct_pool_ok = (
            not a4_prefill
            and source.device.type == "cuda"
            and torch.cuda.get_device_capability(source.device)[0] >= 12
            and source.dtype == torch.bfloat16
            and ids.dtype in (torch.int32, torch.int64)
            and getattr(runtime.layout, "template_rep_spec", None) is None
            and "nvfp4" in quant_modes
            and getattr(runtime.layout, "w1_dtype", None) == torch.uint8
            and getattr(runtime.layout, "w2_dtype", None) == torch.uint8
            and self._b_w1 == 2 * inter * (hidden // 2)
            and self._b_w2 == hidden * (inter // 2)
            and self._b_w1s == 2 * inter * (hidden // 16)
            and self._b_w2s == hidden * (inter // 16)
            and self._slab_bytes % 256 == 0
            and all(off % 16 == 0 for off in (off_w1, off_w2, off_w1s, off_w2s))
        )

        self._use_direct_pool_decode = (
            not self.is_tiled_prefill
            and base_direct_pool_ok
            and weights.dtype in (torch.float32, torch.bfloat16)
            and nvfp4_decode_tc_supported(
                k=hidden,
                inter=inter,
                m=self.tokens,
                top_k=self.top_k,
                activation=activation,
                w13_layout=w13_layout,
            )
        )
        self._use_direct_pool_prefill = (
            self.is_tiled_prefill
            and base_direct_pool_ok
            and weights.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and hasattr(runtime, "prefill_expert_tile_base")
            and nvfp4_prefill_direct_pool_supported(
                k=hidden,
                inter=inter,
                m=self.tokens,
                top_k=self.top_k,
                activation=activation,
                w13_layout=w13_layout,
                source_tile_m=self._direct_pool_prefill_tile_m,
            )
        )

        self._retained_programs: Any = None
        if self._use_direct_pool_decode:
            self.staged = None
            self.plan = _DirectPoolPlan()
            self._example_local_ids = None
            self._example_local_weights = None
            _, req_bytes = nvfp4_decode_tc_scratch_layout(self.tokens, hidden, inter, self.top_k)
            self._direct_pool_scratch_bytes = int(req_bytes)
            with retain_compiled_programs() as retained:
                bundle = compile_nvfp4_decode_tc(
                    m=self.tokens,
                    k=hidden,
                    inter=inter,
                    top_k=self.top_k,
                    num_experts=runtime.config.num_experts,
                    ids_dtype=ids.dtype,
                    weights_dtype=weights.dtype,
                    w13_layout=w13_layout,
                    per_expert_a1=int(lay.a1_gscale.numel()) > 1,
                    per_expert_a2=int(lay.a2_gscale.numel()) > 1,
                    swiglu_limit=swiglu_limit,
                    swiglu_clamp_after_silu=swiglu_clamp_after_silu,
                    fast_math=True,
                    use_slot_map=True,
                    device_ordinal=source.device.index,
                )
                retained.owners[id(bundle)] = bundle
            self._retained_programs = retained
        elif self._use_direct_pool_prefill:
            self.staged = None
            self.plan = _DirectPoolPlan()
            self._example_local_ids = None
            self._example_local_weights = None
            E = runtime.config.num_experts
            self._direct_pool_prefill_share_a1 = bool(
                lay.a1_gscale.numel() == 1
                or torch.all(lay.a1_gscale == lay.a1_gscale[0]).item()
            )
            self._direct_pool_prefill_scratch_bytes = int(
                nvfp4_prefill_direct_pool_scratch_nbytes(
                    self.tokens,
                    hidden,
                    inter,
                    self.top_k,
                    E,
                    self._direct_pool_prefill_tile_m,
                )
            )
            self._direct_pool_prefill_wave_cap = int(runtime.prefill_wave_cap)
            max_active = min(E, self.tokens * self.top_k)
            self._direct_pool_prefill_k_max = (
                max_active + self._direct_pool_prefill_wave_cap - 1
            ) // self._direct_pool_prefill_wave_cap

            with retain_compiled_programs() as retained:
                for has_valid in (False, True):
                    prep_bundle = compile_nvfp4_prefill_direct_pool_prepare(
                        m=self.tokens,
                        k=hidden,
                        inter=inter,
                        top_k=self.top_k,
                        num_experts=E,
                        ids_dtype=ids.dtype,
                        weights_dtype=weights.dtype,
                        source_tile_m=self._direct_pool_prefill_tile_m,
                        share_a1_gscale=self._direct_pool_prefill_share_a1,
                        fast_math=True,
                        has_valid_tokens=has_valid,
                        device_ordinal=source.device.index,
                    )
                    retained.owners[id(prep_bundle)] = prep_bundle
                wave_bundle = compile_nvfp4_prefill_direct_pool_wave(
                    m=self.tokens,
                    k=hidden,
                    inter=inter,
                    top_k=self.top_k,
                    num_experts=E,
                    w13_layout=w13_layout,
                    source_tile_m=self._direct_pool_prefill_tile_m,
                    per_expert_a2=int(lay.a2_gscale.numel()) > 1,
                    swiglu_limit=swiglu_limit,
                    swiglu_clamp_after_silu=swiglu_clamp_after_silu,
                    fast_math=True,
                    device_ordinal=source.device.index,
                )
                retained.owners[id(wave_bundle)] = wave_bundle
            self._retained_programs = retained
        else:
            self._example_local_ids = torch.zeros((self.tokens, self.top_k), dtype=torch.int32, device=source.device)
            self._example_local_weights = torch.full(
                (self.tokens, self.top_k), 1.0 / self.top_k, dtype=torch.float32, device=source.device,
            )
            staged_weights = (
                runtime.ensure_staging()
                if hasattr(runtime, "ensure_staging")
                else runtime.staged_experts_weights
            )
            self.staged = PreparedRoutedExperts(
                source,
                staged_weights,
                self._example_local_ids,
                self._example_local_weights,
                output,
                session=session,
                name=name,
                workspace=workspace,
                router_plan=None,  # ids/weights are rewritten by tiered_moe_demand_and_remap before b12x runs.
                a4_prefill=a4_prefill,
                a4_prefill_terms=a4_prefill_terms,
                reserve_sms=reserve_sms,
            )
            self.plan = self.staged.plan

    @property
    def binding(self):
        return getattr(self.staged, "binding", None)

    @property
    def accepts_prequant_mxfp8(self) -> bool:
        return bool(getattr(self.staged, "accepts_prequant_mxfp8", False))

    def functional(self, *, session: PreparationSession):
        if self.staged is not None:
            self.staged.functional(session=session)
        self._example_local_ids = None
        self._example_local_weights = None
        return self

    def __getstate__(self) -> dict[str, Any]:
        """Omit non-picklable retained CuTe program handles when serializing forwards for AOT workers."""
        state = self.__dict__.copy()
        state["_retained_programs"] = None
        return state

    def __call__(
        self,
        source: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        *,
        router_logits: torch.Tensor | None = None,
        selected_logits: torch.Tensor | None = None,
        image_mask: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        prequant_a_values: torch.Tensor | None = None,
        prequant_a_scales: torch.Tensor | None = None,
        a_scales: torch.Tensor | None = None,
        predictor_hidden: torch.Tensor | None = None,
        defer_join: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[Any, ...] | None]:
        del router_logits, selected_logits, image_mask
        if a_scales is not None:
            raise ValueError("tiered MoE offloading does not support prequantized a_scales inputs")
        rt = self.runtime
        E = rt.config.num_experts
        pred_source = source if predictor_hidden is None else predictor_hidden

        if not self.is_tiled_prefill:
            local_ids = torch.empty_like(ids)
            local_weights = torch.empty_like(weights)
            use_direct_pool = (
                self._use_direct_pool_decode
                and prequant_a_values is None
                and prequant_a_scales is None
            )
            if not use_direct_pool and self.staged is None:
                raise RuntimeError("direct-pool NVFP4 decode does not accept prequantized MXFP8 activations")

            def _run_direct_pool() -> torch.Tensor:
                scratch = torch.empty(
                    (self._direct_pool_scratch_bytes,), dtype=torch.uint8, device=source.device
                )
                out_dp = torch.empty(
                    (self.tokens, self._direct_pool_hidden), dtype=source.dtype, device=source.device
                )
                torch.ops.b12x.nvfp4_decode_tc_direct_pool(
                    source,
                    local_ids,
                    local_weights,
                    rt.device_pool,
                    rt.active_count,
                    rt._active_reads[0],
                    rt._active_reads[1],
                    self._layer_scales_list[0],
                    self._layer_scales_list[1],
                    self._layer_scales_list[2],
                    self._layer_scales_list[3],
                    scratch,
                    out_dp,
                    E,
                    self._direct_pool_inter,
                    self._slab_bytes,
                    0,
                    self._b_w1,
                    self._b_w1 + self._b_w2,
                    self._b_w1 + self._b_w2 + self._b_w1s,
                    self._direct_pool_w13_layout,
                    self._direct_pool_swiglu_limit,
                    self._direct_pool_swiglu_clamp_after_silu,
                    True,
                )
                return out_dp

            # Single-token small-slab (< 8 MiB) direct-pool decode runs faster through the fused
            # demand_and_wait kernel than launching the 16-kernel lookahead predictor and fork/join
            # synchronization per layer for one token; multi-token (B >= 2, MTP w >= 2) and
            # large-slab decode amortize the predictor cleanly across tokens or long transfers.
            skip_single_tok_pred = (
                use_direct_pool
                and self.tokens == 1
                and self._slab_bytes < (8 << 20)
            )
            do_pred = (
                rt.config.predictor_mode != "none"
                and not skip_single_tok_pred
                and self._has_tl_dma
            )
            if not do_pred:
                if use_direct_pool:
                    _op_demand_and_wait(
                        rt.dir_meta, rt._state_reads, rt.active_count, rt._active_reads,
                        ids, weights, num_valid_tokens,
                        local_ids, local_weights,
                        self._layer_handle, E, self.s_active, -1, -1, rt.cache_dir,
                    )
                    out = _run_direct_pool()
                else:
                    assert self.staged is not None
                    _op_tile_prepare(
                        rt.dir_meta, rt._state_reads, rt.device_pool,
                        rt.active_count, rt._active_reads,
                        rt.staging_tensors, self._layer_scales_list,
                        ids, weights, num_valid_tokens,
                        local_ids, local_weights,
                        self._layer_handle, E, self.s_active, -1, -1,
                        self._slab_bytes, self._b_w1, self._b_w2, self._b_w1s, self._b_w2s, rt.cache_dir,
                    )
                    out = self.staged(
                        source,
                        local_ids,
                        local_weights,
                        prequant_a_values=prequant_a_values,
                        prequant_a_scales=prequant_a_scales,
                    )
                return (out, None) if defer_join else out

            # 1. Push DEMAND transfers for any Layer l misses immediately.
            _op_demand_and_remap(
                rt.dir_meta, rt._state_reads, rt.active_count, rt._active_reads,
                ids, weights, num_valid_tokens,
                local_ids, local_weights,
                self._layer_handle, E, self.s_active, -1, -1, rt.cache_dir,
            )

            # 2. Fork concurrent CUDA-Graph branch so the lookahead predictor (l -> l+k_dma, l+k_nvme)
            #    overlaps with Layer l's wait + Routed Experts compute (and optional
            #    post-MoE projections/collectives when defer_join is enabled).
            if rt.config.predictor_mode == "learned":
                _op_fork_predict_shadow_recur_handle(
                    rt.dir_meta, rt._state_reads, rt.feat_scratch, rt._pred_reads,
                    pred_source, ids, weights, num_valid_tokens,
                    local_ids, self._shadow_shared_weights, self._pred_weights_list,
                    self._w_router_dma, self._bias_dma,
                    self._w_router_nvme, self._bias_nvme,
                    self._layer_handle, self._tl_dma_handle, self._m_dma, self._tl_nvme_handle, self._m_nvme,
                    self._w_eff, rt.config.router_score_code,
                    rt.config.max_bg_inflight,
                    self._pred_params_handle, self.top_k,
                    self.stream_handle, rt.cache_dir,
                )
            else:
                _op_fork_direct_prefetch(
                    rt.dir_meta, rt._state_reads, rt.feat_scratch, rt._pred_reads,
                    pred_source, num_valid_tokens, local_ids,
                    self._w_router_dma, self._bias_dma,
                    self._w_router_nvme, self._bias_nvme,
                    self._tl_dma_handle, self._m_dma, self._tl_nvme_handle, self._m_nvme,
                    self._w_eff, rt.config.router_score_code,
                    rt.config.max_bg_inflight, self.stream_handle, rt.cache_dir,
                )

            if use_direct_pool:
                # 3. Wait for any Layer l misses without copying slabs into staging.
                _op_wait_only(
                    rt.dir_meta, rt._state_reads, rt.active_count, rt._active_reads,
                    local_ids, rt.feat_scratch,
                    self._layer_handle, E, rt.cache_dir,
                )
                # 4. Run zero-copy NVFP4 Tensor-Core decode MoE directly over device_pool.
                out = _run_direct_pool()
            else:
                assert self.staged is not None
                # 3. Wait for any Layer l misses and gather active experts into shared S_active staging.
                _op_wait_and_gather(
                    rt.dir_meta, rt._state_reads, rt.device_pool, rt.active_count, rt._active_reads,
                    rt.staging_tensors, self._layer_scales_list,
                    local_ids, rt.feat_scratch,
                    self._layer_handle, E, self._slab_bytes, self._b_w1, self._b_w2, self._b_w1s, self._b_w2s, rt.cache_dir,
                )
                # 4. Run unmodified b12x Routed Experts over the contiguous S_active staging buffer.
                out = self.staged(
                    source,
                    local_ids,
                    local_weights,
                    prequant_a_values=prequant_a_values,
                    prequant_a_scales=prequant_a_scales,
                )

            pending = (pred_source, ids, weights, None)
            if defer_join:
                return out, pending

            # 5. Join concurrent predictor stream before Layer l+1 begins.
            #    Pass pred_source, ids, and weights so Inductor keeps their transient buffers
            #    alive across the asynchronous auxiliary-stream window (pred_num_valid is persistent).
            rt.join_pending_predict(pending, out)
            return out

        if self._use_direct_pool_prefill:
            if prequant_a_values is not None or prequant_a_scales is not None:
                raise RuntimeError("direct-pool NVFP4 prefill does not accept prequantized MXFP8 activations")
            scratch = torch.empty(
                (self._direct_pool_prefill_scratch_bytes,), dtype=torch.uint8, device=source.device
            )
            out = torch.empty(
                (self.tokens, self._direct_pool_hidden), dtype=source.dtype, device=source.device
            )
            torch.ops.b12x.nvfp4_prefill_direct_pool_prepare(
                source,
                ids,
                weights,
                self._layer_scales_list[0],
                scratch,
                rt.prefill_expert_tile_base,
                out,
                E,
                self._direct_pool_inter,
                self._direct_pool_prefill_tile_m,
                self._direct_pool_prefill_share_a1,
                True,
                num_valid_tokens,
            )
            _op_prefill_plan(
                rt.dir_meta,
                rt._state_reads,
                rt.prefill_expert_tile_base,
                out,
                rt.prefill_slot_map,
                rt.prefill_active_flag,
                rt.prefill_cold_experts,
                rt.prefill_cold_count,
                rt.prefill_wave_slots,
                rt.prefill_wave_comp,
                rt.prefill_wave_cookies,
                rt.prefill_wave_rslots,
                self._layer_handle,
                E,
                self._direct_pool_prefill_wave_cap,
                rt.cache_dir,
            )
            # Pass 0: compute all VRAM-resident experts directly from DEVICE_POOL while Cold Wave 0 transfers overlap.
            torch.ops.b12x.nvfp4_prefill_direct_pool_wave(
                rt.device_pool,
                rt.prefill_expert_tile_base,
                rt.prefill_slot_map,
                rt.prefill_active_flag,
                self._layer_scales_list[1],
                self._layer_scales_list[2],
                self._layer_scales_list[3],
                scratch,
                out,
                self.tokens,
                self._direct_pool_hidden,
                self._direct_pool_inter,
                self.top_k,
                E,
                self._slab_bytes,
                0,
                self._b_w1,
                self._b_w1 + self._b_w2,
                self._b_w1 + self._b_w2 + self._b_w1s,
                self._direct_pool_w13_layout,
                self._direct_pool_prefill_tile_m,
                self._direct_pool_swiglu_limit,
                self._direct_pool_swiglu_clamp_after_silu,
                True,
            )
            # Waves 0..K_max-1: enqueue wave w+1 into alternate bypass buffer, wait for wave w, and accumulate into out.
            for wave_idx in range(self._direct_pool_prefill_k_max):
                _op_prefill_wave_prepare(
                    rt.dir_meta,
                    rt._state_reads,
                    out,
                    rt.prefill_slot_map,
                    rt.prefill_active_flag,
                    rt.prefill_cold_experts,
                    rt.prefill_cold_count,
                    rt.prefill_wave_slots,
                    rt.prefill_wave_comp,
                    rt.prefill_wave_cookies,
                    rt.prefill_wave_rslots,
                    self._layer_handle,
                    E,
                    wave_idx,
                    self._direct_pool_prefill_wave_cap,
                    rt.cache_dir,
                )
                torch.ops.b12x.nvfp4_prefill_direct_pool_wave(
                    rt.device_pool,
                    rt.prefill_expert_tile_base,
                    rt.prefill_slot_map,
                    rt.prefill_active_flag,
                    self._layer_scales_list[1],
                    self._layer_scales_list[2],
                    self._layer_scales_list[3],
                    scratch,
                    out,
                    self.tokens,
                    self._direct_pool_hidden,
                    self._direct_pool_inter,
                    self.top_k,
                    E,
                    self._slab_bytes,
                    0,
                    self._b_w1,
                    self._b_w1 + self._b_w2,
                    self._b_w1 + self._b_w2 + self._b_w1s,
                    self._direct_pool_w13_layout,
                    self._direct_pool_prefill_tile_m,
                    self._direct_pool_swiglu_limit,
                    self._direct_pool_swiglu_clamp_after_silu,
                    True,
                )
            return (out, None) if defer_join else out

        # Staged prefill chunk-tiled path (non-direct-pool formats such as MXFP4 or a4_prefill).
        assert self.staged is not None
        local_ids = torch.empty_like(ids)
        local_weights = torch.empty_like(weights)
        acc: torch.Tensor | None = None
        for tile_start in range(0, E, self.s_active):
            tile_end = min(E, tile_start + self.s_active)
            _op_tile_prepare(
                rt.dir_meta, rt._state_reads, rt.device_pool,
                rt.active_count, rt._active_reads,
                rt.staging_tensors, self._layer_scales_list,
                ids, weights, num_valid_tokens,
                local_ids, local_weights,
                self._layer_handle, E, self.s_active, tile_start, tile_end,
                self._slab_bytes, self._b_w1, self._b_w2, self._b_w1s, self._b_w2s, rt.cache_dir,
            )
            if tile_end < E:
                _op_prefill_prefetch_tile(
                    rt.dir_meta, rt._state_reads,
                    rt.staging_tensors[0], local_ids,
                    ids, num_valid_tokens,
                    self._layer_handle, E, tile_end, min(E, tile_end + self.s_active),
                    rt.cache_dir,
                )
            part = self.staged(
                source,
                local_ids,
                local_weights,
                prequant_a_values=prequant_a_values,
                prequant_a_scales=prequant_a_scales,
            )
            if acc is None:
                acc = part.float()
            else:
                acc.add_(part.float())
        assert acc is not None
        out = acc.to(source.dtype)
        return (out, None) if defer_join else out
