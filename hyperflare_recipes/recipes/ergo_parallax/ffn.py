# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ergo non-gated ReLU2 dense FFN, shared expert with optional stream overlap, and SM103 tiered MXFP4 MoE."""

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

MOE_MAX_CHUNK_TOKENS = 4096

from b12x.preparation.types import plan_from_handle, require_prepared

from hyperflare_recipes.components.expert_overlap import ConcurrentSharedExpert
from hyperflare_recipes.components.linear import UnquantizedProjection, prepare_projection
from hyperflare_recipes.components.megamoe import (
    PreparedMegaMoe,
    _layer_enter_snapshot_op,
    _predict_only_op,
)
from hyperflare_recipes.components.mlp import PreparedUngatedMLP
try:
    from hyperflare_recipes.components.sm103_expert_mover import publish_urgent_prefetch
except ImportError:
    publish_urgent_prefetch = None
from hyperflare_recipes.components.sm103_router import (
    SM103_ROUTER_COMPONENT,
    SM103_ROUTER_MAX_ROWS,
    run_sm103_router,
)
from ignition.preparation.scratch import ScratchArena


@torch.library.custom_op("flare::ergo_async_lookahead", mutates_args=("part_buf", "la_ids", "la_probs", "queue_header"))
def _ergo_async_lookahead_op(
    source: torch.Tensor,
    gate_weight: torch.Tensor,
    router_bias: torch.Tensor,
    valid: torch.Tensor,
    placement_2d: torch.Tensor,
    part_buf: torch.Tensor,
    la_ids: torch.Tensor,
    la_probs: torch.Tensor,
    next_live_slot_map: torch.Tensor,
    queue_header: torch.Tensor,
    scaling: float,
    router_handle: int,
    target_layer: int,
    host_limit: int,
    max_urgent: int,
    megamoe_handle: int,
    aux_stream: int,
) -> None:
    router = require_prepared(plan_from_handle(router_handle), SM103_ROUTER_COMPONENT, source.device)
    moe_plan = plan_from_handle(megamoe_handle)
    moe_state = require_prepared(moe_plan, moe_plan.component_id, source.device)
    main = torch.cuda.current_stream(source.device)
    auxiliary = torch.cuda.ExternalStream(aux_stream, device=source.device)
    auxiliary.wait_stream(main)
    with torch.cuda.stream(auxiliary):
        router.run(
            source,
            gate_weight,
            router_bias,
            None,
            None,
            valid,
            placement_2d,
            part_buf,
            la_ids,
            la_probs,
            None,
            scaling,
        )
        if moe_state.mover_binding is not None:
            moe_state.mover_binding.launch_publish_urgent_prefetch(
                la_ids,
                la_probs,
                next_live_slot_map,
                queue_header,
                target_layer,
                host_limit,
                max_urgent,
            )


@_ergo_async_lookahead_op.register_fake
def _ergo_async_lookahead_op_fake(
    source,
    gate_weight,
    router_bias,
    valid,
    placement_2d,
    part_buf,
    la_ids,
    la_probs,
    next_live_slot_map,
    queue_header,
    scaling,
    router_handle,
    target_layer,
    host_limit,
    max_urgent,
    megamoe_handle,
    aux_stream,
):
    pass


@torch.library.custom_op("flare::ergo_join_aux_stream", mutates_args=("anchor",))
def _ergo_join_aux_stream_op(anchor: torch.Tensor, aux_stream: int) -> None:
    torch.cuda.current_stream(anchor.device).wait_stream(
        torch.cuda.ExternalStream(aux_stream, device=anchor.device)
    )


@_ergo_join_aux_stream_op.register_fake
def _ergo_join_aux_stream_op_fake(anchor, aux_stream):
    pass


torch.library._register_effectful_op(
    torch.ops.flare.ergo_async_lookahead.default, torch.library.EffectType.ORDERED
)
torch.library._register_effectful_op(
    torch.ops.flare.ergo_join_aux_stream.default, torch.library.EffectType.ORDERED
)


def _relu2(x: torch.Tensor) -> torch.Tensor:
    return F.relu(x.float()).square().to(x.dtype)


@dataclass(frozen=True)
class FFNScratch:
    """Example and sizing tensors for Ergo dense and MoE FFN preparation."""

    dense_intermediate: torch.Tensor
    shared_projected: torch.Tensor
    shared_intermediate: torch.Tensor
    shared_output: torch.Tensor
    output: torch.Tensor
    router_logits: torch.Tensor

    @classmethod
    def allocate(cls, config, tokens: int, device: torch.device, *, buffers=None):
        def zeros(*shape, dtype=torch.bfloat16):
            return (
                torch.zeros(shape, dtype=dtype, device=device)
                if buffers is None
                else buffers.zeros(shape, dtype)
            )

        return cls(
            dense_intermediate=zeros(tokens, config.first_dense_intermediate_size),
            shared_projected=zeros(tokens, config.shared_intermediate_size),
            shared_intermediate=zeros(tokens, config.shared_intermediate_size),
            shared_output=zeros(tokens, config.hidden_size),
            output=zeros(tokens, config.hidden_size),
            router_logits=zeros(tokens, config.num_experts, dtype=torch.float32),
        )

    def rows(self, tokens: int) -> "FFNScratch":
        return type(self)(*(getattr(self, f)[:tokens] for f in self.__dataclass_fields__))


class PreparedErgoDenseFFN:
    """Layer-0 BF16 or MXFP8 non-gated ReLU2 dense feed-forward network."""

    def __init__(self, weights, source: torch.Tensor, scratch: FFNScratch, *, session, name: str, workspace=None):
        self.up = prepare_projection(
            source,
            weights.dense_up,
            scratch.dense_intermediate,
            session=session,
            name=f"{name}.up",
            workspace=workspace,
            activation_mode="auto",
        ).functional(session=session)
        self.down = prepare_projection(
            scratch.dense_intermediate,
            weights.dense_down,
            scratch.output,
            session=session,
            name=f"{name}.down",
            workspace=workspace,
            activation_mode="auto",
        ).functional(session=session)

    def __call__(self, hidden_states: torch.Tensor, padding: torch.Tensor) -> tuple[torch.Tensor, None]:
        del padding
        act = _relu2(self.up(hidden_states))
        return self.down(act), None


class PreparedErgoMoE:
    """Layers 1..63 routed MXFP4 non-gated ReLU2 MegaMoE plus BF16/MXFP8 shared ReLU2 expert."""

    def __init__(
        self,
        weights,
        config,
        source: torch.Tensor,
        scratch: FFNScratch,
        *,
        session,
        name: str,
        workspace=None,
        router_workspace=None,
        router_handle: int | None = None,
        compute_sm_count: int = 0,
        next_lookahead: tuple | None = None,
        lookahead_targets: tuple = (),
        lookahead_router_workspace=None,
        aux_stream_handle: int = 0,
    ):
        self.weights = weights
        self.config = config
        self.router_workspace = router_workspace
        self.lookahead_router_workspace = lookahead_router_workspace or router_workspace
        self.router_handle = router_handle
        self.lookahead_targets = (
            tuple(lookahead_targets)
            if lookahead_targets
            else ((next_lookahead,) if next_lookahead is not None else ())
        )
        self.aux_stream_handle = int(aux_stream_handle)
        rows = source.shape[0]
        device = source.device

        experts_w = weights.experts
        csf_handle = experts_w.csf_handle
        self.fused_shared = experts_w.shared is not None
        self.moe_chunk = (
            math.gcd(rows, MOE_MAX_CHUNK_TOKENS)
            if rows > MOE_MAX_CHUNK_TOKENS and experts_w.split_down is not None
            else rows
        )

        # External shared expert fallback only when MegaMoE does not fuse shared weights.
        self.shared = None
        if not self.fused_shared:
            self.shared = PreparedUngatedMLP(
                source,
                weights.shared_up,
                weights.shared_down,
                scratch.shared_projected,
                scratch.shared_intermediate,
                scratch.shared_output,
                activation="relu2",
                session=session,
                name=f"{name}.shared",
                workspace=workspace,
            )

        # Prefill fallback gate projection when T > SM103_ROUTER_MAX_ROWS or router_handle is None.
        self.gate_proj = None
        if router_handle is None or rows > SM103_ROUTER_MAX_ROWS:
            self.gate_proj = UnquantizedProjection(
                source[: self.moe_chunk],
                weights.gate_weight,
                scratch.router_logits[: self.moe_chunk],
                session=session,
                name=f"{name}.gate",
            )

        ids_ex = torch.arange(config.top_k, dtype=torch.int32, device=device).expand(self.moe_chunk, -1).contiguous()
        probs_ex = torch.full((self.moe_chunk, config.top_k), 1.0 / config.top_k, dtype=torch.float32, device=device)
        pad_ex = torch.zeros((self.moe_chunk,), dtype=torch.bool, device=device)

        self.mega_moe = PreparedMegaMoe(
            source[: self.moe_chunk],
            ids_ex,
            probs_ex,
            pad_ex,
            experts_w.routed,
            experts_w.shared,
            workspace=experts_w.workspace,
            clamp=float("inf"),
            session=session,
            name=f"{name}.experts",
            host_tier=experts_w.host_tier,
            compute_sm_count=compute_sm_count,
            csf_scales=experts_w.csf_scales,
            csf_desc=None if csf_handle is None else csf_handle.desc,
            csf_control=None if csf_handle is None else csf_handle.control,
            post_expert_norm_weight=None if experts_w.split_down is not None else weights.post_expert_norm,
            post_norm_eps=config.rms_norm_eps,
            split_down=experts_w.split_down,
        )
        self.placement_2d = experts_w.expert_map.view(-1, 1)
        self.expert_map = experts_w.expert_map

        self.concurrent_shared = None
        if not self.fused_shared:
            if rows <= SM103_ROUTER_MAX_ROWS and isinstance(workspace, ScratchArena) and workspace.overlap:
                parallel_plans = (
                    (self.gate_proj.plan, self.mega_moe.plan)
                    if self.gate_proj is not None
                    else (self.mega_moe.plan,)
                )
                self.concurrent_shared = ConcurrentSharedExpert(
                    self.shared,
                    parallel_plans=parallel_plans,
                    session=session,
                    workspace=workspace,
                    defer_launch=True,
                ).functional(session=session)
            else:
                self.shared.functional(session=session)

        if self.gate_proj is not None:
            self.gate_proj = self.gate_proj.functional(session=session)

    def supports_encoded(self, rows: int) -> bool:
        """Return True when this MoE layer can consume fused MXFP8 activations directly."""
        return (
            (self.fused_shared or self.mega_moe.split_down is not None)
            and self.router_handle is not None
            and self.router_workspace is not None
            and rows <= SM103_ROUTER_MAX_ROWS
        )

    def __call__(
        self,
        hidden_states: torch.Tensor,
        padding: torch.Tensor,
        *,
        valid: torch.Tensor | None = None,
        encoded_inputs: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        rows = hidden_states.shape[0]
        if encoded_inputs is not None and self.supports_encoded(rows):
            if valid is None:
                valid = ~padding
            pending = self.concurrent_shared.start(hidden_states) if self.concurrent_shared is not None else None
            op = self.mega_moe
            _, _, ids_ws, probs_ws, _, _ = op.encoded_inputs()
            decouple = (
                op.host_tier is not None
                and op.plan.query.indirection
                and self.aux_stream_handle != 0
            )
            if decouple:
                _layer_enter_snapshot_op(
                    hidden_states, op.control, op.live_slot_map, op.layer_epoch, op.plan.handle
                )
            run_sm103_router(
                hidden_states,
                self.weights.gate_weight,
                self.weights.router_bias,
                None,
                valid,
                None,
                self.placement_2d,
                self.router_workspace.part_buf,
                ids_ws,
                probs_ws,
                self.config.routed_scaling_factor,
                self.router_handle,
            )
            used_aux = False
            if decouple:
                pb = getattr(op.host_tier, "predictor_binding", None)
                if pb is not None:
                    _predict_only_op(
                        ids_ws, op.live_slot_map, pb.queue_header, op.plan.handle, self.aux_stream_handle
                    )
                    used_aux = True
            for target in self.lookahead_targets:
                (
                    next_gate_w,
                    next_router_b,
                    next_placement_2d,
                    next_live_slot_map,
                    queue_header,
                    target_layer,
                    host_limit,
                    max_urgent,
                ) = target
                la_ids_i64 = torch.empty((rows, self.config.top_k), dtype=torch.int64, device=hidden_states.device)
                la_probs = torch.empty((rows, self.config.top_k), dtype=torch.float32, device=hidden_states.device)
                if self.aux_stream_handle != 0 and self.lookahead_router_workspace is not None:
                    _ergo_async_lookahead_op(
                        hidden_states,
                        next_gate_w,
                        next_router_b,
                        valid,
                        next_placement_2d,
                        self.lookahead_router_workspace.part_buf,
                        la_ids_i64,
                        la_probs,
                        next_live_slot_map,
                        queue_header,
                        self.config.routed_scaling_factor,
                        self.router_handle,
                        target_layer,
                        host_limit,
                        max_urgent,
                        op.plan.handle,
                        self.aux_stream_handle,
                    )
                    used_aux = True
                else:
                    run_sm103_router(
                        hidden_states,
                        next_gate_w,
                        next_router_b,
                        None,
                        valid,
                        None,
                        next_placement_2d,
                        self.router_workspace.part_buf,
                        la_ids_i64,
                        la_probs,
                        self.config.routed_scaling_factor,
                        self.router_handle,
                    )
                    publish_urgent_prefetch(
                        la_ids_i64,
                        la_probs,
                        next_live_slot_map,
                        queue_header,
                        target_layer,
                        host_limit,
                        max_urgent,
                        op.plan.handle,
                    )
            routed_out = op.encoded(hidden_states, encoded_inputs, layer_entered=decouple)
            if used_aux:
                _ergo_join_aux_stream_op(routed_out, self.aux_stream_handle)
            if self.fused_shared:
                return routed_out, None
            if self.concurrent_shared is not None:
                shared_out = self.concurrent_shared.finish(pending, routed_out)
            else:
                shared_out = self.shared(hidden_states)
            return routed_out, shared_out

        if self.moe_chunk < rows:
            routed_parts = []
            for start in range(0, rows, self.moe_chunk):
                stop = start + self.moe_chunk
                h_slice = hidden_states[start:stop]
                p_slice = padding[start:stop]
                logits = self.gate_proj(h_slice)
                u = torch.sigmoid(logits)
                scores = u + self.weights.router_bias
                topk = torch.topk(scores, self.config.top_k, dim=-1).indices
                w = torch.gather(u, 1, topk)
                probs = w / (w.sum(dim=-1, keepdim=True) + 1e-20) * self.config.routed_scaling_factor
                ids_i32 = self.expert_map[topk].to(torch.int32)
                routed_parts.append(self.mega_moe(h_slice, ids_i32, probs, p_slice))
            routed_out = torch.cat(routed_parts, dim=0)
            shared_out = None if self.fused_shared else self.shared(hidden_states)
            return routed_out, shared_out

        pending = self.concurrent_shared.start(hidden_states) if self.concurrent_shared is not None else None
        if self.router_handle is not None and self.router_workspace is not None and rows <= SM103_ROUTER_MAX_ROWS:
            if valid is None:
                valid = ~padding
            ids_i64 = torch.empty((rows, self.config.top_k), dtype=torch.int64, device=hidden_states.device)
            probs = torch.empty((rows, self.config.top_k), dtype=torch.float32, device=hidden_states.device)
            run_sm103_router(
                hidden_states,
                self.weights.gate_weight,
                self.weights.router_bias,
                None,
                valid,
                None,
                self.placement_2d,
                self.router_workspace.part_buf,
                ids_i64,
                probs,
                self.config.routed_scaling_factor,
                self.router_handle,
            )
            ids_i32 = ids_i64.to(torch.int32)
            for target in self.lookahead_targets:
                (
                    next_gate_w,
                    next_router_b,
                    next_placement_2d,
                    next_live_slot_map,
                    queue_header,
                    target_layer,
                    host_limit,
                    max_urgent,
                ) = target
                la_ids_i64 = torch.empty((rows, self.config.top_k), dtype=torch.int64, device=hidden_states.device)
                la_probs = torch.empty((rows, self.config.top_k), dtype=torch.float32, device=hidden_states.device)
                run_sm103_router(
                    hidden_states,
                    next_gate_w,
                    next_router_b,
                    None,
                    valid,
                    None,
                    next_placement_2d,
                    self.router_workspace.part_buf,
                    la_ids_i64,
                    la_probs,
                    self.config.routed_scaling_factor,
                    self.router_handle,
                )
                publish_urgent_prefetch(
                    la_ids_i64,
                    la_probs,
                    next_live_slot_map,
                    queue_header,
                    target_layer,
                    host_limit,
                    max_urgent,
                    self.mega_moe.plan.handle,
                )
        else:
            logits = self.gate_proj(hidden_states)
            u = torch.sigmoid(logits)
            scores = u + self.weights.router_bias
            topk = torch.topk(scores, self.config.top_k, dim=-1).indices
            w = torch.gather(u, 1, topk)
            probs = w / (w.sum(dim=-1, keepdim=True) + 1e-20) * self.config.routed_scaling_factor
            ids_i32 = self.expert_map[topk].to(torch.int32)

        routed_out = self.mega_moe(hidden_states, ids_i32, probs, padding)
        if self.fused_shared:
            return routed_out, None
        if self.concurrent_shared is not None:
            shared_out = self.concurrent_shared.finish(pending, routed_out)
        else:
            shared_out = self.shared(hidden_states)
        return routed_out, shared_out
