# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure 1-GPU GB300 (SM103) + Grace Parallax decoder for Inkling-2-Small (FP8 KV + DSpark)."""

from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace

import torch
import triton
from flashinfer.gemm import mm_bf16
from flashinfer.gemm.gemm_base import DEFAULT_WORKSPACE_SIZE
from flashinfer.norm import rmsnorm as fi_rmsnorm

from hyperflare_recipes.components.causal_convolution import (
    PreparedBatchedCausalConvCommit,
    PreparedCausalConvolution,
)
from hyperflare_recipes.components.inkling2_sm103_attention import rotated_ring_table
from ignition.preparation.persistent import persistent_copy, persistent_zeros
from hyperflare_recipes.components.sm103_nvfp4_csf_moe import (
    Nvfp4CsfPrefillStager,
    Nvfp4CsfSharedScaleScratch,
    PreparedSm103Nvfp4CsfMoE,
)
from hyperflare_recipes.recipes.inkling2.decoder import ResidualState
from hyperflare_recipes.recipes.inkling2.residual import PreparedResidualMix
from hyperflare_recipes.recipes.inkling2.vocabulary import embedding_rows

from .pool import ContinuationPool, PAGE_TOKENS
from .sm103_blocks import (
    PreparedSm103Attention,
    PreparedSm103Draft,
    PreparedSm103DraftContext,
    Sm103LayerCache,
    Sm103SpeculativePreparation,
    SplitPrefillAuxiliary,
    _softcap_mask_logits_cast_kernel,
    _softcap_mask_logits_inplace_kernel,
    _softcap_slice_logits_kernel,
    accumulate_split_prefill_tap,
    allocate_sm103_decoder_scratch,
)
from .weights import ParallaxLayerWeights, ParallaxModelWeights

VALID_PREFILL_STAGE_MODES = ("selective", "pingpong", "off")


def _probe_deep_gemm():
    """Return the ``deep_gemm`` module when installed and exposing SM100 BF16 GEMM, else ``None``."""
    try:
        import deep_gemm
    except ImportError:
        return None
    if hasattr(deep_gemm, "bf16_gemm_nt") and hasattr(deep_gemm, "use_deterministic_algorithms"):
        return deep_gemm
    return None


_DEEP_GEMM = _probe_deep_gemm()


class PreparedParallaxLayer(torch.nn.Module):
    def __init__(
        self,
        layer: int,
        weights: ParallaxLayerWeights,
        text,
        pool: ContinuationPool,
        metadata,
        *,
        mode: str,
        tokens: int,
        moe_runner: PreparedSm103Nvfp4CsfMoE,
        mm_workspace: torch.Tensor,
        cold_mm_workspace: torch.Tensor,
        shared_attn_scratch: dict[str, torch.Tensor],
        session,
        name: str,
        examples: dict,
        compute_sms: int | None = None,
        retain_slot: int | None = None,
        aux_tap_slot: int | None = None,
    ):
        super().__init__()
        self.layer = layer
        self.weights = weights
        self.text = text
        self.mode = mode
        self.tokens = tokens
        self.moe_runner = moe_runner
        self.mm_ws = mm_workspace
        self.cold_mm_ws = cold_mm_workspace
        self._moe_supports_selective = any(
            param.kind == inspect.Parameter.VAR_KEYWORD or param.name == "selective_stage"
            for param in inspect.signature(moe_runner.forward_layer).parameters.values()
        )
        self._moe_supports_pre_attn_pred = (
            hasattr(moe_runner, "prefetch_prefill_selective")
            and any(
                param.kind == inspect.Parameter.VAR_KEYWORD or param.name == "pre_attn_predicted"
                for param in inspect.signature(moe_runner.forward_layer).parameters.values()
            )
        )

        self.attention = PreparedSm103Attention(
            layer, weights.attention, text, Sm103LayerCache.of(pool, layer), metadata,
            mode=mode, tokens=tokens, mm_workspace=mm_workspace, shared_attn_scratch=shared_attn_scratch,
            compute_sms=compute_sms,
        )
        self.attention_convolution = PreparedCausalConvolution(
            weights.attention_convolution, pool.history(layer, "attention_convolution")
        )
        self.mlp_convolution = PreparedCausalConvolution(
            weights.mlp_convolution, pool.history(layer, "mlp_convolution")
        )
        source_ex = shared_attn_scratch["res_source_ex"][:tokens]
        blocks = (layer + text.residual_block - 1) // text.residual_block
        self.input_mix = (
            None
            if weights.attention_query is None
            else PreparedResidualMix(
                source_ex, weights.attention_query, weights.input_norms,
                sources=blocks + 1, eps=text.eps, session=session, name=name + ".attention_input",
                examples=examples,
            )
        )
        self.mlp_mix = PreparedResidualMix(
            source_ex, weights.mlp_query, (weights.mlp_norm,),
            sources=blocks + (2 if layer % text.residual_block == 0 else 1),
            eps=text.eps, session=session, name=name + ".mlp_input",
            addend=layer % text.residual_block != 0, examples=examples,
        )
        self.mlp_out_buf = shared_attn_scratch["mlp_out"][:tokens]
        self.urgent_x_buf = (
            shared_attn_scratch["urgent_x_buf"][:tokens]
            if ("urgent_x_buf" in shared_attn_scratch and tokens <= shared_attn_scratch["urgent_x_buf"].shape[0])
            else self.mlp_out_buf
        )
        self.router_logits_buf = shared_attn_scratch["router_logits"][:tokens]
        self.attn_conv_out_buf = (
            shared_attn_scratch["attn_conv_out"][:tokens]
            if (mode == "prefill" and "attn_conv_out" in shared_attn_scratch)
            else None
        )
        if mode == "prefill":
            if (
                aux_tap_slot is not None
                and "auxiliary_backing" in shared_attn_scratch
                and aux_tap_slot < shared_attn_scratch["auxiliary_backing"].shape[0]
            ):
                self.next_partial_buf = shared_attn_scratch["auxiliary_backing"][aux_tap_slot, :tokens]
            elif (
                retain_slot is not None
                and "prefill_retained_partials" in shared_attn_scratch
                and retain_slot < shared_attn_scratch["prefill_retained_partials"].shape[0]
            ):
                self.next_partial_buf = shared_attn_scratch["prefill_retained_partials"][retain_slot, :tokens]
            elif retain_slot is None and "prefill_partial_pingpong" in shared_attn_scratch:
                self.next_partial_buf = shared_attn_scratch["prefill_partial_pingpong"][layer & 1, :tokens]
            else:
                self.next_partial_buf = None
            self.pred_x_buf = shared_attn_scratch.get("pred_x_buf")
            self.pred_x_norm_buf = shared_attn_scratch.get("pred_x_norm_buf")
            self.pred_router_logits_buf = shared_attn_scratch.get("pred_router_logits")
        else:
            self.next_partial_buf = None
            self.pred_x_buf = self.pred_x_norm_buf = self.pred_router_logits_buf = None
        if weights.router.dtype == torch.float32:
            self.router_in_f32 = (
                shared_attn_scratch["router_in_f32"][:tokens]
                if "router_in_f32" in shared_attn_scratch
                else torch.empty((tokens, text.hidden), dtype=torch.float32, device=weights.router.device)
            )
            self.pref_in_f32 = (
                shared_attn_scratch["pref_in_f32"][:tokens]
                if "pref_in_f32" in shared_attn_scratch and tokens <= shared_attn_scratch["pref_in_f32"].shape[0]
                else (torch.empty((tokens, text.hidden), dtype=torch.float32, device=weights.router.device) if tokens <= 16 else None)
            )
        else:
            self.router_in_f32 = self.pref_in_f32 = None

    def forward(
        self,
        state: ResidualState,
        m,
        *,
        global_lengths: torch.Tensor,
        local_decode_ring: tuple[torch.Tensor, torch.Tensor] | None = None,
        num_layers: int,
        use_dekker: bool,
        prefill_stager: Nvfp4CsfPrefillStager | None,
        prefill_stage_min_cold: int,
        selective_stage: bool = False,
        use_urgent_prefetch: bool,
    ):
        t = self.text
        is_full_hbm = bool(getattr(self.weights.experts, "is_full_hbm", False))
        stage_layer = (not is_full_hbm) and prefill_stager is not None and self.moe_runner.queue_header is not None
        is_selective = stage_layer and bool(selective_stage)
        cur_stage_buf = 0 if is_selective else ((self.layer & 1) if stage_layer else 0)
        run_urgent = (not is_full_hbm) and use_urgent_prefetch
        run_pre_attn_pred = (
            self.mode == "prefill"
            and is_selective
            and not is_full_hbm
            and self.tokens >= 1024
            and self._moe_supports_pre_attn_pred
            and self.pred_x_buf is not None
            and self.pred_x_norm_buf is not None
            and self.pred_router_logits_buf is not None
        )

        # Pre-attention predictive selective prefill staging (M >= 1024, up to 2048 sampled rows):
        # run the subsampled router and enqueue TMA for routed cold experts BEFORE input_mix/attention.
        if run_pre_attn_pred:
            s_pred = min(self.tokens, int(self.pred_x_buf.shape[0]))
            row_stride = max(1, self.tokens // s_pred)
            pred_x = self.pred_x_buf[:s_pred]
            pred_x_norm = self.pred_x_norm_buf[:s_pred]
            pred_logits = self.pred_router_logits_buf[:s_pred]
            pred_x.copy_(state.partial[::row_stride][:s_pred])
            fi_rmsnorm(pred_x, self.weights.mlp_norm, eps=t.eps, out=pred_x_norm)
            if self.weights.router.dtype == torch.bfloat16:
                mm_bf16(
                    pred_x_norm,
                    self.weights.router.T,
                    out=pred_logits,
                    out_dtype=torch.float32,
                    backend="cublaslt",
                    workspace_buffer=self.mm_ws,
                )
            else:
                torch.mm(pred_x_norm.float(), self.weights.router.T, out=pred_logits)
            self.moe_runner.prefetch_prefill_selective(
                pred_logits,
                self.weights.correction,
                self.weights.experts,
                prefill_stager,
                stage_buf_idx=cur_stage_buf,
                positions=m.positions,
                row_stride=row_stride,
            )

        # Pre-attention urgent cold-expert prefetch (decode/verify M <= 8) overlapped with attention.
        # Dedicated cold_mm_ws keeps cold_stream GEMM workspace disjoint from main_stream mm_ws.
        if run_urgent:
            main_stream = torch.cuda.current_stream(self.urgent_x_buf.device)
            self.moe_runner.cold_stream.wait_stream(main_stream)
            with torch.cuda.stream(self.moe_runner.cold_stream):
                fi_rmsnorm(state.partial, self.weights.mlp_norm, eps=t.eps, out=self.urgent_x_buf)
                if self.weights.router.dtype == torch.bfloat16:
                    mm_bf16(
                        self.urgent_x_buf,
                        self.weights.router.T,
                        out=self.router_logits_buf,
                        out_dtype=torch.float32,
                        backend="cublaslt",
                        workspace_buffer=self.cold_mm_ws,
                    )
                else:
                    self.pref_in_f32.copy_(self.urgent_x_buf)
                    torch.mm(self.pref_in_f32, self.weights.router.T, out=self.router_logits_buf)
                self.moe_runner.prefetch_pre_attn(
                    self.router_logits_buf, self.weights.correction, self.weights.experts,
                    positions=m.positions, max_prefetch=1,
                )

        if self.input_mix is None:
            streams = tuple(fi_rmsnorm(state.partial, norm, eps=t.eps) for norm in self.weights.input_norms)
        else:
            fused_streams = None
            projs = getattr(self.weights.attention, "projections", ())
            if (
                self.mode in ("decode", "verify")
                and self.tokens <= 64
                and len(projs) > 0
                and not isinstance(projs[0], torch.Tensor)
                and getattr(self.attention, "mxfp8_aq", None) is not None
                and getattr(self.attention, "mxfp8_asf", None) is not None
            ):
                k_in = t.hidden
                aq_elems = self.tokens * k_in
                sf_size = triton.cdiv(self.tokens, 128) * triton.cdiv(k_in // 32, 4) * 512
                if self.attention.mxfp8_aq.numel() >= aq_elems and self.attention.mxfp8_asf.numel() >= sf_size:
                    aq0 = self.attention.mxfp8_aq[:aq_elems].view(torch.float8_e4m3fn).view(self.tokens, k_in)
                    asf0 = self.attention.mxfp8_asf[:sf_size]
                    fused_streams = self.input_mix.call_mxfp8_stream0((*state.blocks, state.partial), aq0, asf0)
            streams = fused_streams if fused_streams is not None else self.input_mix((*state.blocks, state.partial))

        attention_raw, attention_values = self.attention.attend(
            streams, m, global_lengths=global_lengths, local_decode_ring=local_decode_ring
        )

        if run_urgent:
            torch.cuda.current_stream(self.mlp_out_buf.device).wait_stream(self.moe_runner.cold_stream)

        if self.mode == "decode":
            attention = self.attention_convolution.forward_and_commit(attention_raw, m)
            attention_previous = None
        else:
            attention, attention_previous = self.attention_convolution(
                attention_raw, m, out=self.attn_conv_out_buf
            )
            if self.mode == "prefill":
                self.attention_convolution.commit(attention_previous, attention_raw, m)

        if self.layer % t.residual_block == 0:
            mlp_input = self.mlp_mix((*state.blocks, state.partial, attention))[0]
        else:
            mlp_input = self.mlp_mix((*state.blocks, state.partial), addend=attention)[0]

        # Ping-pong depth-2 prefill staging launches layer L+1 TMA before waiting on layer L;
        # selective staging skips main_stream start/wait and stages routed cold experts on cold_stream.
        if stage_layer and not is_selective:
            next_layer = self.layer + 1
            if next_layer < num_layers:
                prefill_stager.start(
                    self.moe_runner.queue_header,
                    next_layer,
                    buf_idx=cur_stage_buf ^ 1,
                    min_cold=prefill_stage_min_cold,
                )
            prefill_stager.wait(self.moe_runner.queue_header, buf_idx=cur_stage_buf)

        use_fused_router = (
            hasattr(self.moe_runner, "supports_fused_bf16_router")
            and self.moe_runner.supports_fused_bf16_router(self.weights.router)
        )
        if not use_fused_router:
            # Router GEMM (exact FP32 logits into preallocated buffer)
            if self.weights.router.dtype == torch.bfloat16:
                mm_bf16(
                    mlp_input,
                    self.weights.router.T,
                    out=self.router_logits_buf,
                    out_dtype=torch.float32,
                    backend="cublaslt",
                    workspace_buffer=self.mm_ws,
                )
            else:
                self.router_in_f32.copy_(mlp_input)
                torch.mm(self.router_in_f32, self.weights.router.T, out=self.router_logits_buf)

        # Verify commit() reads each layer's mlp_raw after all 48 layers finish -> disjoint buffer.
        mlp_out_dst = torch.empty_like(self.mlp_out_buf) if self.mode == "verify" else self.mlp_out_buf
        selective_kw = (
            {"selective_stage": True, **({"pre_attn_predicted": True} if run_pre_attn_pred else {})}
            if is_selective
            else ({"selective_stage": False} if self._moe_supports_selective else {})
        )
        router_kw = {"router_weight": self.weights.router} if use_fused_router else {}
        mlp_raw = self.moe_runner.forward_layer(
            mlp_input,
            None if use_fused_router else self.router_logits_buf,
            self.weights.correction,
            self.weights.experts,
            None,
            mlp_out_dst,
            use_dekker=use_dekker,
            prefill_stager=prefill_stager if stage_layer else None,
            stage_buf_idx=cur_stage_buf,
            wait_stage=False,
            positions=m.positions,
            **selective_kw,
            **router_kw,
        )

        # Prefill reuses ping-pong/retained shared scratch slots; decode/verify allocate disjoint outputs.
        next_partial = (
            self.next_partial_buf if self.next_partial_buf is not None else torch.empty_like(attention)
        )
        reset_block = self.layer % t.residual_block == 0
        addend0 = attention if reset_block else state.partial
        addend1 = None if reset_block else attention
        if self.mode == "decode":
            self.mlp_convolution.forward_and_commit(
                mlp_raw, m, addend0=addend0, addend1=addend1, out=next_partial
            )
            mlp_previous = None
        else:
            _, mlp_previous = self.mlp_convolution(
                mlp_raw, m, addend0=addend0, addend1=addend1, out=next_partial
            )
            if self.mode == "prefill":
                self.mlp_convolution.commit(mlp_previous, mlp_raw, m)

        records = (attention_values, attention_previous, attention_raw, mlp_previous, mlp_raw)
        state = ResidualState((*state.blocks, state.partial) if reset_block else state.blocks, next_partial)
        return state, records

    def commit(self, records, counts, m):
        values, attention_previous, attention_raw, mlp_previous, mlp_raw = records
        self.attention.commit(values, counts, m)
        self.attention_convolution.commit(attention_previous, attention_raw, m, counts=counts)
        self.mlp_convolution.commit(mlp_previous, mlp_raw, m, counts=counts)


class PreparedParallaxDecoder(torch.nn.Module):
    """Full 48-layer single-GPU GB300 Parallax Inkling-2-Small decoder."""

    def __init__(
        self,
        weights: ParallaxModelWeights,
        _ignored_runtime,
        scratch,
        metadata,
        pool: ContinuationPool,
        *,
        mode: str,
        session,
        workspace,
        name: str,
        scale_scratch: Nvfp4CsfSharedScaleScratch,
        kernel_cache: Path,
        queue_header: torch.Tensor | None = None,
        prefill_stager: Nvfp4CsfPrefillStager | None = None,
        prefill_stage_mode: str = "selective",
        prefill_stage_min_cold: int = 8,
        prefill_stage_min_tokens: int = 128,
        selective_stage_min_tokens: int = 128,
        hbm_tactics: dict[int, tuple[int, int]] | None = None,
        full_hbm_tactics: dict[int, tuple[int, int]] | None = None,
        cold_host_tactics: dict[int, tuple[int, int]] | None = None,
        cold_staged_tactics: dict[int, tuple[int, int]] | None = None,
        shared_scratch: dict[str, torch.Tensor] | None = None,
        moe_cold_stream: torch.cuda.Stream | None = None,
        examples: dict | None = None,
        vision_state=None,
        vocabulary_parallel: bool = False,
        compute_sms: int | None = None,
        skip_head: bool = False,
        **ignored,
    ):
        super().__init__()
        del workspace, ignored
        if prefill_stage_mode not in VALID_PREFILL_STAGE_MODES:
            raise ValueError(
                f"unsupported prefill_stage_mode={prefill_stage_mode!r}; expected one of {VALID_PREFILL_STAGE_MODES}"
            )
        self.weights = weights
        self.pool = pool
        self.mode = mode
        self.scratch = scratch
        self.vision_state = vision_state
        self.vocabulary_parallel = vocabulary_parallel
        self.skip_head = bool(skip_head)
        self.compute_sms = compute_sms
        tokens = int(metadata.positions.numel())
        self.tokens = tokens
        self.compact_head = bool(metadata.sample_indices.numel() > tokens)
        self.queue_header = queue_header
        self.prefill_stage_mode = prefill_stage_mode
        self.prefill_stage_min_cold = int(prefill_stage_min_cold)
        if prefill_stage_mode == "off":
            self.prefill_stager = None
            self.selective_stage = False
        elif prefill_stage_mode == "selective":
            min_stage_tok = int(prefill_stage_min_tokens) if mode == "prefill" else int(selective_stage_min_tokens)
            self.prefill_stager = (
                prefill_stager
                if (tokens >= min_stage_tok and prefill_stager is not None)
                else None
            )
            self.selective_stage = self.prefill_stager is not None and queue_header is not None
        else:
            self.prefill_stager = (
                prefill_stager
                if (
                    mode == "prefill"
                    and tokens >= int(prefill_stage_min_tokens)
                    and self.prefill_stage_min_cold > 0
                    and prefill_stager is not None
                )
                else None
            )
            self.selective_stage = False
        self.use_dekker = queue_header is not None
        self.use_urgent_prefetch = False
        text = weights.config.text
        device = weights.embedding.device
        self.first_token = persistent_zeros((1,), torch.int64, device)
        self.head = SimpleNamespace(gather=SimpleNamespace(runtime=None))
        self.local_logits = scratch.local_logits if scratch is not None else None
        assert shared_scratch is not None
        self.mm_ws = shared_scratch["mm_workspace"]
        self.cold_mm_ws = (
            shared_scratch["cold_mm_workspace"]
            if "cold_mm_workspace" in shared_scratch
            else torch.empty((DEFAULT_WORKSPACE_SIZE,), dtype=torch.uint8, device=device)
        )

        use_staged = self.prefill_stager is not None and queue_header is not None
        cold_local = self.prefill_stager.max_staged_rows if use_staged else text.experts
        hbm_tactic = (hbm_tactics or {}).get(tokens)
        full_hbm_tactic = (full_hbm_tactics or {}).get(tokens)
        cold_tactic = ((cold_staged_tactics if use_staged else cold_host_tactics) or {}).get(tokens)

        runner_cache = shared_scratch.setdefault("_moe_runner_cache", {})

        def _get_runner(layer_w: ParallaxLayerWeights) -> PreparedSm103Nvfp4CsfMoE:
            exp = layer_w.experts
            is_full = bool(getattr(exp, "is_full_hbm", False))
            exp_hbm_slots = int(getattr(exp, "hbm_slots", weights.parallax.hbm_slots))
            r_staged = False if is_full else bool(use_staged)
            r_cold_local = 0 if is_full else int(cold_local)
            r_key = (tokens, exp_hbm_slots, r_staged, r_cold_local)
            if r_key not in runner_cache:
                runner_cache[r_key] = PreparedSm103Nvfp4CsfMoE(
                    num_tokens=tokens,
                    num_experts=text.experts,
                    hbm_slots=exp_hbm_slots,
                    hidden_size=text.hidden,
                    intermediate_size=text.intermediate,
                    top_k=text.experts_per_token,
                    scaling_factor=text.route_scale,
                    scale_scratch=scale_scratch,
                    kernel_cache=kernel_cache,
                    device=device,
                    hbm_tactic=full_hbm_tactic if is_full else hbm_tactic,
                    cold_tactic=None if is_full else cold_tactic,
                    queue_header=None if is_full else queue_header,
                    rank0_experts=text.experts,
                    num_host_experts=text.experts,
                    cold_local_experts=text.experts if is_full else r_cold_local,
                    sample_layer=exp,
                    shared_scratch=shared_scratch,
                    cold_stream=moe_cold_stream,
                    activation="situ",
                )
            return runner_cache[r_key]

        ex = {} if examples is None else examples
        n_layers = len(weights.layers)
        draft_tap_order = (
            tuple(int(t_idx) for t_idx in weights.config.draft.taps)
            if weights.draft is not None
            else ()
        )
        aux_backing_full = shared_scratch.get("auxiliary_backing")
        aux_backing_cap = int(aux_backing_full.shape[1]) if aux_backing_full is not None else 0
        use_aux_split = (
            mode == "prefill"
            and weights.draft is not None
            and "auxiliary_global_mix" in shared_scratch
            and aux_backing_full is not None
            and tokens > aux_backing_cap
            and aux_backing_full.shape[0] >= len(draft_tap_order)
        )
        has_aux_backing = (
            mode == "prefill"
            and weights.draft is not None
            and aux_backing_full is not None
            and tokens <= aux_backing_cap
            and aux_backing_full.shape[0] >= len(draft_tap_order)
        )
        # In prefill mode, write draft taps directly into auxiliary_backing[tap_slot, :tokens]
        # (for tokens <= draft.window) or fold them on the fly into auxiliary_global_mix +
        # window-sized auxiliary_backing tail (for tokens > draft.window), so
        # prefill_retained_partials only holds residual block boundaries (7 slots).
        aux_tap_map = (
            {tap_idx - 1: slot for slot, tap_idx in enumerate(draft_tap_order) if 1 <= tap_idx < n_layers}
            if has_aux_backing
            else {}
        )
        self._aux_split_tap_slot = (
            {tap_idx: slot for slot, tap_idx in enumerate(draft_tap_order) if 0 <= tap_idx < n_layers}
            if use_aux_split
            else {}
        )
        self._aux_split_final_slot = len(draft_tap_order) - 1 if use_aux_split else -1
        draft_taps_set = set(draft_tap_order)
        retained_indices = [
            idx
            for idx in range(n_layers)
            if (
                (idx + 1) < n_layers
                and (
                    (idx + 1) % text.residual_block == 0
                    or ((not has_aux_backing) and (not use_aux_split) and (idx + 1) in draft_taps_set)
                )
            )
        ]
        retain_map = {idx: slot for slot, idx in enumerate(retained_indices)}
        self.layers = torch.nn.ModuleList([
            PreparedParallaxLayer(
                idx, layer_w, text, pool, metadata,
                mode=mode, tokens=tokens, moe_runner=_get_runner(layer_w),
                mm_workspace=self.mm_ws, cold_mm_workspace=self.cold_mm_ws,
                shared_attn_scratch=shared_scratch,
                session=session, name=f"{name}.layer{idx}", examples=ex,
                compute_sms=compute_sms,
                retain_slot=retain_map.get(idx),
                aux_tap_slot=aux_tap_map.get(idx),
            )
            for idx, layer_w in enumerate(weights.layers)
        ])
        self.moe_runner = getattr(self.layers[0], "moe_runner", None) if self.layers else None
        self.has_local = any(layer.attention.local for layer in self.layers)
        self.batched_conv_commit = None
        if mode == "verify" and self.layers:
            convs = [
                conv
                for layer in self.layers
                for conv in (
                    getattr(getattr(layer, "attention", None), "key_convolution", None),
                    getattr(getattr(layer, "attention", None), "value_convolution", None),
                    getattr(layer, "attention_convolution", None),
                    getattr(layer, "mlp_convolution", None),
                )
            ]
            if (
                all(isinstance(c, PreparedCausalConvolution) for c in convs)
                and len({(c.history.device, c.width) for c in convs}) == 1
            ):
                self.batched_conv_commit = PreparedBatchedCausalConvCommit(convs, kernel_cache=kernel_cache)
        requests = metadata.lengths.numel()
        if mode in ("decode", "verify") and self.has_local:
            ring_cols = (text.window + 2 * PAGE_TOKENS) // PAGE_TOKENS
            self.ring_decode_pages = (
                shared_scratch["ring_decode_pages"][:requests]
                if "ring_decode_pages" in shared_scratch
                else torch.empty((requests, ring_cols), dtype=torch.int32, device=device)
            )
            self.ring_decode_lengths = (
                shared_scratch["ring_decode_lengths"][:requests]
                if "ring_decode_lengths" in shared_scratch
                else torch.empty((requests,), dtype=torch.int32, device=device)
            )
        else:
            self.ring_decode_pages = self.ring_decode_lengths = None
        self._aux_split = bool(use_aux_split)
        if self._aux_split:
            d_cfg = weights.config.draft
            global_stages = tuple(i for i in range(int(d_cfg.layers)) if i not in d_cfg.local_layers)
            alpha_cache = shared_scratch.setdefault("_split_aux_alpha_global", {})
            alpha_key = (weights.draft.alpha.data_ptr(), global_stages)
            if alpha_key not in alpha_cache:
                alpha_cache[alpha_key] = persistent_copy(weights.draft.alpha[list(global_stages)].contiguous())
            self._alpha_global = alpha_cache[alpha_key]
            self._aux_global_mix = shared_scratch["auxiliary_global_mix"][:, :tokens]
            self._aux_tail_window = int(d_cfg.window)
            self._aux_tail_backing = shared_scratch["auxiliary_backing"][:, : self._aux_tail_window]
            self.auxiliary_backing = None
            self._aux_direct = False
            self.auxiliary = SplitPrefillAuxiliary(
                global_mix=self._aux_global_mix,
                local_tail=self._aux_tail_backing.transpose(0, 1),
                tokens=tokens,
                num_taps=len(draft_tap_order),
                window=self._aux_tail_window,
                tail_slots=shared_scratch["auxiliary_tail_slots"],
                tail_pos=shared_scratch["auxiliary_tail_pos"],
                tail_qstart=shared_scratch["auxiliary_tail_qstart"],
                tail_counts=shared_scratch["auxiliary_tail_counts"],
            )
        else:
            self._alpha_global = self._aux_global_mix = self._aux_tail_backing = None
            self._aux_tail_window = 0
            self.auxiliary_backing = (
                shared_scratch["auxiliary_backing"][:, :tokens]
                if (weights.draft is not None and "auxiliary_backing" in shared_scratch and tokens <= aux_backing_cap)
                else None
            )
            self._aux_direct = bool(
                has_aux_backing
                and self.auxiliary_backing is not None
                and len(draft_tap_order) > 0
                and all((1 <= t_idx < n_layers) for t_idx in draft_tap_order[:-1])
                and draft_tap_order[-1] == n_layers
            )
            self.auxiliary = (
                (shared_scratch["auxiliary"][:tokens]
                 if ("auxiliary" in shared_scratch and tokens <= aux_backing_cap)
                 else torch.empty((tokens, len(weights.config.draft.taps), text.hidden), dtype=torch.bfloat16, device=device))
                if weights.draft is not None
                else None
            )
        self.output_mix = (
            None
            if (self.skip_head and weights.draft is None)
            else PreparedResidualMix(
                shared_scratch["res_source_ex"][:tokens],
                weights.output_query,
                (weights.final_norm,),
                sources=(len(weights.layers) + text.residual_block - 1) // text.residual_block + 1,
                eps=text.eps,
                session=session,
                name=name + ".output_mix",
                examples=ex,
            )
        )

    def release_outputs(self):
        self.scratch = self.local_logits = None

    def __call__(self, metadata):
        w, t, m = self.weights, self.weights.config.text, metadata
        # Ping-pong mode kicks off Layer 0 TMA cold-expert staging at prefill entry;
        # selective mode stages per-layer routed cold experts on cold_stream after routing.
        if (
            self.prefill_stager is not None
            and self.queue_header is not None
            and not self.selective_stage
        ):
            self.prefill_stager.start(
                self.queue_header, 0, buf_idx=0, min_cold=self.prefill_stage_min_cold
            )
        embedded = embedding_rows(w.embedding, m.token_ids, self.first_token)
        hidden = fi_rmsnorm(embedded, w.embedding_norm, eps=t.eps)
        if self.vision_state is not None and self.mode == "prefill":
            self.vision_state.inject(m, hidden)
        hidden = torch.where((m.positions >= 0)[:, None], hidden, 0)
        state, records, taps = ResidualState((), hidden), [], []
        global_lengths = torch.where(m.lengths > 0, m.starts + m.lengths, 0).int()
        local_decode_ring = None
        if self.mode in ("decode", "verify") and self.has_local:
            local_decode_ring = rotated_ring_table(
                m.starts, m.lengths, m.state_rows,
                self.ring_decode_pages, self.ring_decode_lengths,
                ring_len=t.window + 2 * PAGE_TOKENS,
                window=t.window,
                row_pages=self.pool.ring_row_pages,
                page_tokens=PAGE_TOKENS,
            )
        num_layers = len(self.layers)
        for idx, layer in enumerate(self.layers):
            if w.draft is not None and idx in w.config.draft.taps:
                if self._aux_split:
                    accumulate_split_prefill_tap(
                        state.partial,
                        self._aux_global_mix,
                        self._alpha_global,
                        self._aux_tail_backing,
                        m.query_start_loc,
                        tap_idx=self._aux_split_tap_slot[idx],
                        window=self._aux_tail_window,
                        copy_tail=not self.skip_head,
                    )
                else:
                    taps.append(state.partial)
            state, record = layer(
                state, m,
                global_lengths=global_lengths,
                local_decode_ring=local_decode_ring,
                num_layers=num_layers,
                use_dekker=self.use_dekker,
                prefill_stager=self.prefill_stager,
                prefill_stage_min_cold=self.prefill_stage_min_cold,
                selective_stage=self.selective_stage,
                use_urgent_prefetch=self.use_urgent_prefetch,
            )
            if self.mode == "verify":
                records.append(record)
            del record
        if self.skip_head:
            if w.draft is not None:
                normalized = self.output_mix((*state.blocks, state.partial))[0]
                if self._aux_split:
                    accumulate_split_prefill_tap(
                        normalized,
                        self._aux_global_mix,
                        self._alpha_global,
                        self._aux_tail_backing,
                        m.query_start_loc,
                        tap_idx=self._aux_split_final_slot,
                        window=self._aux_tail_window,
                        copy_tail=False,
                    )
                    auxiliary = self.auxiliary
                elif self._aux_direct and self.auxiliary_backing is not None and self.auxiliary is not None:
                    self.auxiliary_backing[-1].copy_(normalized)
                    auxiliary = self.auxiliary
                else:
                    taps.append(normalized)
                    auxiliary = (
                        torch.stack(taps, dim=1, out=self.auxiliary)
                        if (self.auxiliary is not None and len(taps) == self.auxiliary.shape[1])
                        else torch.stack(taps, dim=1)
                    )
            else:
                auxiliary = None
            return None, None, auxiliary, tuple(records)
        normalized = self.output_mix((*state.blocks, state.partial))[0]
        if w.draft is not None:
            if self._aux_split:
                accumulate_split_prefill_tap(
                    normalized,
                    self._aux_global_mix,
                    self._alpha_global,
                    self._aux_tail_backing,
                    m.query_start_loc,
                    tap_idx=self._aux_split_final_slot,
                    window=self._aux_tail_window,
                    copy_tail=True,
                )
            else:
                taps.append(normalized)
        head_hidden = normalized if self.compact_head else normalized[m.sample_indices]
        rows = head_hidden.shape[0]
        is_mxfp8_head = not isinstance(w.head, torch.Tensor)
        total_vocab = int(w.head.out_features) if is_mxfp8_head else int(w.head.shape[0])
        if head_hidden.is_cuda:
            block_v = 1024
            if is_mxfp8_head:
                from .sm103_blocks import _mxfp8_linear

                raw_bf16 = _mxfp8_linear(head_hidden, w.head, self.mm_ws)
                if self.vocabulary_parallel:
                    logits = torch.empty((rows, total_vocab), dtype=torch.float32, device=head_hidden.device)
                    _softcap_mask_logits_cast_kernel[(rows, triton.cdiv(total_vocab, block_v))](
                        raw_bf16,
                        raw_bf16.stride(0),
                        logits,
                        logits.stride(0),
                        float(t.softcap),
                        int(t.valid_vocabulary),
                        TOTAL_V=total_vocab,
                        BLOCK=block_v,
                        num_warps=4,
                        enable_fp_fusion=False,
                    )
                    if self.compact_head:
                        logits = logits[m.sample_indices]
                else:
                    logits = torch.empty((rows, t.valid_vocabulary), dtype=torch.float32, device=head_hidden.device)
                    _softcap_slice_logits_kernel[(rows, triton.cdiv(t.valid_vocabulary, block_v))](
                        raw_bf16,
                        raw_bf16.stride(0),
                        logits,
                        logits.stride(0),
                        float(t.softcap),
                        VALID_V=int(t.valid_vocabulary),
                        BLOCK=block_v,
                        num_warps=4,
                        enable_fp_fusion=False,
                    )
                    if self.compact_head:
                        logits = logits[m.sample_indices]
            else:
                raw_logits = torch.empty((rows, total_vocab), dtype=torch.float32, device=head_hidden.device)
                # Keep w.head at its 64-aligned padded shape (201024 x 4608) so SM100 tcgen05 BF16 GEMM
                # runs instead of Ampere SM80 align2 fallback triggered by slicing [:200058].
                if _DEEP_GEMM is not None and total_vocab % 64 == 0 and head_hidden.shape[1] % 64 == 0:
                    prev_sms = _DEEP_GEMM.get_num_sms()
                    prev_pdl = _DEEP_GEMM.get_pdl()
                    try:
                        if self.compute_sms is not None:
                            _DEEP_GEMM.set_num_sms(int(self.compute_sms))
                        _DEEP_GEMM.set_pdl(True)
                        _DEEP_GEMM.use_deterministic_algorithms(True)
                        _DEEP_GEMM.bf16_gemm_nt(head_hidden, w.head, raw_logits)
                    finally:
                        _DEEP_GEMM.set_pdl(prev_pdl)
                        _DEEP_GEMM.set_num_sms(prev_sms)
                else:
                    lm_backend = "cutlass" if (total_vocab % 4 == 0 and head_hidden.shape[1] % 8 == 0) else "cublaslt"
                    mm_bf16(
                        head_hidden,
                        w.head.T,
                        out=raw_logits,
                        out_dtype=torch.float32,
                        backend=lm_backend,
                        workspace_buffer=self.mm_ws,
                    )
                if self.vocabulary_parallel:
                    _softcap_mask_logits_inplace_kernel[(rows, triton.cdiv(total_vocab, block_v))](
                        raw_logits,
                        raw_logits.stride(0),
                        float(t.softcap),
                        int(t.valid_vocabulary),
                        TOTAL_V=total_vocab,
                        BLOCK=block_v,
                        num_warps=4,
                        enable_fp_fusion=False,
                    )
                    logits = raw_logits[m.sample_indices] if self.compact_head else raw_logits
                else:
                    logits = torch.empty((rows, t.valid_vocabulary), dtype=torch.float32, device=head_hidden.device)
                    _softcap_slice_logits_kernel[(rows, triton.cdiv(t.valid_vocabulary, block_v))](
                        raw_logits,
                        raw_logits.stride(0),
                        logits,
                        logits.stride(0),
                        float(t.softcap),
                        VALID_V=int(t.valid_vocabulary),
                        BLOCK=block_v,
                        num_warps=4,
                        enable_fp_fusion=False,
                    )
                    if self.compact_head:
                        logits = logits[m.sample_indices]
        else:
            raw_logits = torch.empty(
                (rows, t.valid_vocabulary), dtype=torch.float32, device=head_hidden.device
            )
            mm_bf16(
                head_hidden,
                w.head[: t.valid_vocabulary].T,
                out=raw_logits,
                out_dtype=torch.float32,
                backend="cublaslt",
                workspace_buffer=self.mm_ws,
            )
            logits = t.softcap * torch.tanh(raw_logits / t.softcap)
            if self.vocabulary_parallel:
                full = torch.empty((rows, total_vocab), dtype=torch.float32, device=logits.device)
                full[:, : t.valid_vocabulary].copy_(logits)
                full[:, t.valid_vocabulary :].fill_(float("-inf"))
                logits = full
            if self.compact_head:
                logits = logits[m.sample_indices]
        sampled_hidden = normalized[m.sample_indices] if self.compact_head else head_hidden
        if self._aux_split:
            auxiliary = self.auxiliary
        elif self._aux_direct and self.auxiliary_backing is not None and self.auxiliary is not None:
            self.auxiliary_backing[-1].copy_(normalized)
            auxiliary = self.auxiliary
        elif taps:
            auxiliary = (
                torch.stack(taps, dim=1, out=self.auxiliary)
                if (self.auxiliary is not None and len(taps) == self.auxiliary.shape[1])
                else torch.stack(taps, dim=1)
            )
        else:
            auxiliary = None
        return sampled_hidden, logits, auxiliary, tuple(records)

    def commit(self, counts, records, metadata):
        if self.batched_conv_commit is not None and records:
            items = []
            for values, attention_previous, attention_raw, mlp_previous, mlp_raw in records:
                items.extend((
                    (values["key_previous"], values["key_raw"]),
                    (values["value_previous"], values["value_raw"]),
                    (attention_previous, attention_raw),
                    (mlp_previous, mlp_raw),
                ))
            self.batched_conv_commit(items, metadata, counts=counts)
            return
        for layer, record in zip(self.layers, records, strict=True):
            layer.commit(record, counts, metadata)


def allocate_parallax_scratch(
    *,
    max_tokens: int,
    max_requests: int,
    max_query_tokens: int,
    text,
    parallax,
    device: torch.device,
    draft=None,
    decode_tokens: int | None = None,
    decode_width: int = 8,
    compute_sms: int | None = None,
    router_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Allocate shared attention + Parallax MoE scratch buffers reused across all layers and graphs."""
    bufs = allocate_sm103_decoder_scratch(
        max_tokens=max_tokens,
        max_requests=max_requests,
        max_query_tokens=max_query_tokens,
        text=text,
        device=device,
        draft=draft,
        decode_tokens=decode_tokens,
        decode_width=decode_width,
        compute_sms=compute_sms,
    )
    M, H, E, K = int(max_tokens), int(text.hidden), int(text.experts), int(text.experts_per_token)
    max_hbm_slots = max(int(parallax.hbm_slots), E if getattr(parallax, "full_hbm_layers", ()) else 0)
    sf_rows = (M + 15) // 16 * 16
    pred_rows = min(M, 2048)
    num_retained = sum(
        1
        for idx in range(int(text.layers))
        if ((idx + 1) < int(text.layers) and ((idx + 1) % int(text.residual_block) == 0))
    )
    attn_proj = bufs["attn_proj_buf"]
    mh = M * H
    bufs.update({
        "router_logits": torch.empty((M, E), dtype=torch.float32, device=device),
        "cold_mm_workspace": torch.empty((DEFAULT_WORKSPACE_SIZE,), dtype=torch.uint8, device=device),
        "attn_conv_out": torch.empty((M, H), dtype=torch.bfloat16, device=device),
        "prefill_partial_pingpong": torch.empty((2, M, H), dtype=torch.bfloat16, device=device),
        "pred_x_buf": attn_proj[: pred_rows * H].view(pred_rows, H),
        "pred_x_norm_buf": attn_proj[pred_rows * H : 2 * pred_rows * H].view(pred_rows, H),
        "pred_router_logits": torch.empty((pred_rows, E), dtype=torch.float32, device=device),
        "moe_x_fp4": torch.empty((M, H // 2), dtype=torch.uint8, device=device),
        "moe_x_sf_raw": torch.empty((sf_rows, H // 16), dtype=torch.uint8, device=device),
        "moe_route_scratch": torch.zeros((1060,), dtype=torch.int32, device=device),
        "moe_hbm_ids": torch.empty((M, K), dtype=torch.int32, device=device),
        "moe_hbm_weights": torch.empty((M, K), dtype=torch.float32, device=device),
        "moe_cold_ids": torch.empty((M, K), dtype=torch.int32, device=device),
        "moe_cold_weights": torch.empty((M, K), dtype=torch.float32, device=device),
        "moe_hbm_active_count": torch.zeros((1,), dtype=torch.int32, device=device),
        "moe_hbm_src_experts": torch.empty((min(M * K, max_hbm_slots),), dtype=torch.int32, device=device),
        "moe_hbm_dst_slots": torch.empty((min(M * K, max_hbm_slots),), dtype=torch.int32, device=device),
        "moe_cold_active_count": torch.zeros((1,), dtype=torch.int32, device=device),
        "moe_cold_src_experts": torch.empty((min(M * K, E),), dtype=torch.int32, device=device),
        "moe_cold_dst_slots": torch.empty((min(M * K, E),), dtype=torch.int32, device=device),
        "moe_pred_count": torch.zeros((1,), dtype=torch.int32, device=device),
        "moe_pred_src_experts": torch.empty((E,), dtype=torch.int32, device=device),
        "moe_pred_slot_map": torch.full((E,), -1, dtype=torch.int32, device=device),
        "moe_pred_scratch": torch.zeros((32,), dtype=torch.int32, device=device),
        "moe_delta_count": torch.zeros((1,), dtype=torch.int32, device=device),
        "moe_delta_src_experts": torch.empty((E,), dtype=torch.int32, device=device),
        "moe_cold_out": attn_proj[mh : 2 * mh].view(M, H),
        "moe_hbm_o1": torch.empty((max_hbm_slots,), dtype=torch.float32, device=device),
        "moe_hbm_o1g": torch.empty((max_hbm_slots,), dtype=torch.float32, device=device),
        "moe_hbm_o2": torch.empty((max_hbm_slots,), dtype=torch.float32, device=device),
        "moe_cold_o1": torch.empty((E,), dtype=torch.float32, device=device),
        "moe_cold_o1g": torch.empty((E,), dtype=torch.float32, device=device),
        "moe_cold_o2": torch.empty((E,), dtype=torch.float32, device=device),
        "moe_hbm_body_arena": torch.empty((128 << 20,), dtype=torch.uint8, device=device),
        "moe_cold_body_arena": torch.empty((64 << 20,), dtype=torch.uint8, device=device),
        "moe_router_part_buf": torch.empty((9 * min(M, 32) * E,), dtype=torch.float32, device=device),
        "moe_grace_cold_mid": torch.empty((1024, int(text.intermediate)), dtype=torch.bfloat16, device=device),
        "moe_grace_cold_rt_idx": torch.empty((1024,), dtype=torch.int32, device=device),
        "moe_grace_cold_rt_wt": torch.empty((1024,), dtype=torch.float32, device=device),
        "moe_grace_cold_rt_off": torch.zeros((E + 1,), dtype=torch.int32, device=device),
        "urgent_x_buf": torch.empty((min(M, 16), H), dtype=torch.bfloat16, device=device),
    })
    if num_retained > 0:
        bufs["prefill_retained_partials"] = torch.empty((num_retained, M, H), dtype=torch.bfloat16, device=device)
    if router_dtype == torch.float32:
        bufs["router_in_f32"] = torch.empty((M, H), dtype=torch.float32, device=device)
        bufs["pref_in_f32"] = torch.empty((min(M, 16), H), dtype=torch.float32, device=device)
    return bufs
