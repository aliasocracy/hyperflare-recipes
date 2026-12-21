# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Capture shared-expert MLPs beside routing and routed-expert execution."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import hashlib
import json
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from weakref import WeakKeyDictionary

import torch
from b12x.preparation import PreparedCall, is_composite_plan

from hyperflare_recipes.components.collectives import order_barrier
from hyperflare_recipes.components.dense_epilogues import (
    PreparedFusedSwiGLUDown,
    _align_streamk_nbytes,
    allocate_mxfp8_activation_bases,
    is_fused_swiglu_down_plan,
    mxfp8_bases_from_byte_buffer,
    run_fused_swiglu_down,
    supports_swiglu_quant_mtail_127,
)
from hyperflare_recipes.components.linear import (
    QuantizedProjection,
    ensure_persistent_flags,
    pack_persistent_flags,
)
from hyperflare_recipes.components.pdl_compile import pdl_compile_options
from ignition.preparation.capture import capture_forwards, reset_captured_graphs
from ignition.preparation.composition_tuning import (
    PreparedComposition,
    composition_race_session,
    race_compositions,
)
from ignition.preparation.execution import GraphSignature
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import register_finalizer


def _fused_swiglu_down_scratch_layout(projection) -> tuple[int, int]:
    """Return ``(bases_nbytes, streamk_nbytes)`` for a prepared fused SwiGLU-down projection."""
    return PreparedFusedSwiGLUDown.scratch_layout_of(projection)


def _carve_streamk_workspace(
    workspace: torch.Tensor, offset: int, nbytes: int
) -> torch.Tensor | None:
    """Slice disjoint float32 Stream-K scratch at ``[offset, offset + aligned_nbytes)``."""
    aligned_nbytes = _align_streamk_nbytes(nbytes)
    if aligned_nbytes <= 0:
        return None
    if offset < 0 or offset % 4 != 0:
        raise ValueError(f"Stream-K workspace offset must be a non-negative multiple of 4, got {offset}")
    if workspace.nbytes < offset + aligned_nbytes:
        raise ValueError(
            f"shared-expert workspace ({workspace.nbytes} B) is smaller than "
            f"bases ({offset} B) + Stream-K scratch ({aligned_nbytes} B)"
        )
    return workspace.narrow(0, offset, aligned_nbytes).view(torch.float32)


def _run_shared_expert(
    source,
    weights,
    scales,
    gains,
    activation_scales,
    scale_kinds,
    outputs,
    workspace,
    plans,
    activation,
    limit,
    round_silu,
    auxiliary,
    encoded,
    encoding_offsets,
    quantizers,
    external_encoded=(),
    streamk_offset: int = 0,
    streamk_nbytes: int = 0,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
    flags=(),
    flag_indices=None,
    phase: int = 0,
):
    from hyperflare_recipes.components.sm103_projection import bf16_out, packed_out_workspace

    def project(value, index, output):
        bases = encoded[encoding_offsets[index] : encoding_offsets[index + 1]]
        step_flags = None if not flag_indices or flag_indices[index] < 0 else flags[flag_indices[index]]
        if index == 0 and external_encoded and not quantizers[0]:
            from b12x import gemm
            from b12x.preparation.types import plan_from_handle

            if len(external_encoded) < 3:
                raise ValueError(
                    "shared-expert external_encoded must provide (values, scale_rows, scale_mma) "
                    f"tensors, got {len(external_encoded)}"
                )
            a_values = external_encoded[0]
            if not a_values.is_contiguous() and not getattr(gemm, "MXFP8_MM_BASES_SUPPORTS_STRIDED_A", False):
                if not bases:
                    raise ValueError(
                        "strided external MXFP8 activation requires a contiguous staging buffer in encoded"
                    )
                bases[0].view(torch.uint8).copy_(a_values.view(torch.uint8))
                a_values = bases[0]
            gemm.mxfp8_mm_bases(
                a_values,
                external_encoded[2],
                weights[index],
                scales[index],
                output,
                workspace,
                plan=plan_from_handle(plans[index]),
            )
            return
        if quantizers[index]:
            from b12x import gemm
            from b12x.preparation.types import plan_from_handle
            from b12x.quantization import mxfp8

            mxfp8.quantize_dense_rows(value, *bases, plan=plan_from_handle(quantizers[index]))
            gemm.mxfp8_mm_bases(
                bases[0],
                bases[2],
                weights[index],
                scales[index],
                output,
                workspace,
                plan=plan_from_handle(plans[index]),
            )
            return
        if scales[index] is None:
            from b12x.preparation.types import plan_from_handle
            from flashinfer.gemm.gemm_base import DEFAULT_WORKSPACE_SIZE
            from hyperflare_recipes.components.sm103_projection import DENSE_COMPONENT, _dense_out_workspace

            if (
                plan_from_handle(plans[index]).component_id == DENSE_COMPONENT
                and workspace.numel() >= DEFAULT_WORKSPACE_SIZE
            ):
                _dense_out_workspace(value, weights[index], output, workspace, plans[index])
            else:
                bf16_extra = {} if step_flags is None else {"flags": step_flags, "workspace": workspace}
                bf16_out(value, weights[index], output, plans[index], **bf16_extra)
        elif scale_kinds[index] == 3 and bases:
            from hyperflare_recipes.components.block_fp8 import _project_out, _quantize_out

            _quantize_out(value, bases[0], bases[1])
            activation_scales_local = bases[1]
            weight_scales = scales[index]
            if len(bases) == 4:
                bases[2].copy_(activation_scales_local.T)
                bases[3].copy_(weight_scales.T)
                activation_scales_local = bases[2]
                weight_scales = bases[3]
            _project_out(
                bases[0], activation_scales_local, weights[index], weight_scales, output, workspace, plans[index]
            )
        elif scale_kinds[index] == 3:
            from b12x.preparation.types import plan_from_handle
            from hyperflare_recipes.components.block_fp8 import _project

            output.copy_(_project(value, weights[index], scales[index], plan_from_handle(plans[index])))
        else:
            packed_extra = {} if step_flags is None else {"flags": step_flags}
            packed_out_workspace(
                value,
                weights[index],
                scales[index],
                gains[index],
                activation_scales[index],
                output,
                workspace,
                ("none", "multiplier", "reciprocal")[scale_kinds[index]],
                None,
                plans[index],
                "any",
                **packed_extra,
            )

    gate_up, intermediate, projected = outputs[:3]
    fused_down = is_fused_swiglu_down_plan(plans[1])
    fused_act_down = scale_kinds[1] in (4, 5)
    if not fused_down and not fused_act_down and plans[-1] == 0:
        raise ValueError("missing shared-expert activation plan")
    with torch.cuda.stream(auxiliary):
        if phase in (0, 1):
            project(source, 0, gate_up)
            if not fused_down and not fused_act_down:
                if activation == "relu2":
                    torch.ops.b12x.hyperconnection_relu2(gate_up, intermediate, plans[-1])
                else:
                    torch.ops.b12x.hyperconnection_swiglu(gate_up, intermediate, limit, round_silu, plans[-1])
            if len(weights) == 3:
                project(source, 2, outputs[3])
        if phase in (0, 2):
            if fused_down:
                bases = encoded[encoding_offsets[1] : encoding_offsets[2]]
                sk_ws = _carve_streamk_workspace(workspace, streamk_offset, streamk_nbytes)
                run_fused_swiglu_down(
                    gate_up,
                    bases[0],
                    bases[1],
                    bases[2],
                    weights[1],
                    scales[1],
                    projected,
                    plans[1],
                    stream=auxiliary,
                    streamk_workspace=sk_ws,
                )
            elif fused_act_down:
                from b12x import gemm
                from b12x.preparation.types import plan_from_handle

                bases = encoded[encoding_offsets[1] : encoding_offsets[2]]
                oai_kwargs = (
                    {
                        "swiglu_limit": limit,
                        "swiglu_alpha": swiglu_alpha,
                        "swiglu_beta": swiglu_beta,
                    }
                    if (activation != "relu2" and limit != float("inf"))
                    else {}
                )
                if scale_kinds[1] == 4:
                    from b12x.quantization import nvfp4

                    nvfp4.run_fused_act(
                        plan=plan_from_handle(quantizers[1]),
                        x=gate_up,
                        fp4_out=bases[0],
                        scale_out=bases[1],
                        global_scale=activation_scales[1],
                        **oai_kwargs,
                    )
                    gemm.nvfp4_mm_bases(
                        bases[0],
                        bases[1],
                        weights[1],
                        scales[1],
                        gains[1],
                        projected,
                        workspace,
                        plan=plan_from_handle(plans[1]),
                    )
                else:
                    from b12x.quantization import mxfp8

                    mxfp8.run_fused_act(
                        plan=plan_from_handle(quantizers[1]),
                        x=gate_up,
                        q_out=bases[0],
                        scale_out=bases[1],
                        **oai_kwargs,
                    )
                    gemm.mxfp8_mm_bases(
                        bases[0],
                        bases[1],
                        weights[1],
                        scales[1],
                        projected,
                        workspace,
                        plan=plan_from_handle(plans[1]),
                    )
            else:
                project(intermediate, 1, projected)


@torch.library.custom_op("flare::start_shared_expert", mutates_args=("outputs", "workspace", "encoded"))
def _start_shared_expert(
    source: torch.Tensor,
    weights: list[torch.Tensor],
    scales: list[torch.Tensor | None],
    gains: list[torch.Tensor | None],
    activation_scales: list[torch.Tensor | None],
    scale_kinds: list[int],
    outputs: list[torch.Tensor],
    workspace: torch.Tensor,
    plans: list[int],
    activation: str,
    limit: float,
    round_silu: bool,
    auxiliary_stream: int,
    launch_order: int,
    encoded: list[torch.Tensor],
    encoding_offsets: list[int],
    quantizers: list[int],
    dependencies: list[torch.Tensor],
    streamk_offset: int = 0,
    streamk_nbytes: int = 0,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
) -> None:
    del dependencies
    main = torch.cuda.current_stream(source.device)
    auxiliary = torch.cuda.ExternalStream(auxiliary_stream, device=source.device)
    auxiliary.wait_stream(main)
    if launch_order in (0, 2):
        _run_shared_expert(
            source,
            weights,
            scales,
            gains,
            activation_scales,
            scale_kinds,
            outputs,
            workspace,
            plans,
            activation,
            limit,
            round_silu,
            auxiliary,
            encoded,
            encoding_offsets,
            quantizers,
            streamk_offset=streamk_offset,
            streamk_nbytes=streamk_nbytes,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            phase=1 if launch_order == 2 else 0,
        )


@_start_shared_expert.register_fake
def _fake_start_shared_expert(
    source,
    weights,
    scales,
    gains,
    activation_scales,
    scale_kinds,
    outputs,
    workspace,
    plans,
    activation,
    limit,
    round_silu,
    auxiliary_stream,
    launch_order,
    encoded,
    encoding_offsets,
    quantizers,
    dependencies,
    streamk_offset=0,
    streamk_nbytes=0,
    swiglu_alpha=1.0,
    swiglu_beta=0.0,
):
    pass


@torch.library.custom_op("flare::join_shared_expert", mutates_args=("outputs", "workspace", "encoded"))
def _join_shared_expert(
    source: torch.Tensor,
    routed: torch.Tensor,
    weights: list[torch.Tensor],
    scales: list[torch.Tensor | None],
    gains: list[torch.Tensor | None],
    activation_scales: list[torch.Tensor | None],
    scale_kinds: list[int],
    outputs: list[torch.Tensor],
    workspace: torch.Tensor,
    plans: list[int],
    activation: str,
    limit: float,
    round_silu: bool,
    auxiliary_stream: int,
    launch_order: int,
    encoded: list[torch.Tensor],
    encoding_offsets: list[int],
    quantizers: list[int],
    streamk_offset: int = 0,
    streamk_nbytes: int = 0,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
) -> None:
    main = torch.cuda.current_stream(source.device)
    auxiliary = torch.cuda.ExternalStream(auxiliary_stream, device=source.device)
    if launch_order in (1, 2):
        _run_shared_expert(
            source,
            weights,
            scales,
            gains,
            activation_scales,
            scale_kinds,
            outputs,
            workspace,
            plans,
            activation,
            limit,
            round_silu,
            auxiliary,
            encoded,
            encoding_offsets,
            quantizers,
            streamk_offset=streamk_offset,
            streamk_nbytes=streamk_nbytes,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            phase=2 if launch_order == 2 else 0,
        )
    main.wait_stream(auxiliary)


@_join_shared_expert.register_fake
def _fake_join_shared_expert(
    source,
    routed,
    weights,
    scales,
    gains,
    activation_scales,
    scale_kinds,
    outputs,
    workspace,
    plans,
    activation,
    limit,
    round_silu,
    auxiliary_stream,
    launch_order,
    encoded,
    encoding_offsets,
    quantizers,
    streamk_offset=0,
    streamk_nbytes=0,
    swiglu_alpha=1.0,
    swiglu_beta=0.0,
):
    pass


@torch.library.custom_op(
    "flare::start_shared_expert_preencoded",
    mutates_args=("outputs", "workspace", "encoded", "flags"),
)
def _start_shared_expert_preencoded(
    source: torch.Tensor,
    external_encoded: list[torch.Tensor],
    weights: list[torch.Tensor],
    scales: list[torch.Tensor | None],
    gains: list[torch.Tensor | None],
    activation_scales: list[torch.Tensor | None],
    scale_kinds: list[int],
    outputs: list[torch.Tensor],
    workspace: torch.Tensor,
    flags: list[torch.Tensor],
    flag_indices: list[int],
    plans: list[int],
    activation: str,
    limit: float,
    round_silu: bool,
    auxiliary_stream: int,
    launch_order: int,
    encoded: list[torch.Tensor],
    encoding_offsets: list[int],
    quantizers: list[int],
    dependencies: list[torch.Tensor],
    streamk_offset: int = 0,
    streamk_nbytes: int = 0,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
) -> None:
    del dependencies
    main = torch.cuda.current_stream(source.device)
    auxiliary = torch.cuda.ExternalStream(auxiliary_stream, device=source.device)
    auxiliary.wait_stream(main)
    if launch_order in (0, 2):
        _run_shared_expert(
            source,
            weights,
            scales,
            gains,
            activation_scales,
            scale_kinds,
            outputs,
            workspace,
            plans,
            activation,
            limit,
            round_silu,
            auxiliary,
            encoded,
            encoding_offsets,
            quantizers,
            external_encoded=external_encoded,
            streamk_offset=streamk_offset,
            streamk_nbytes=streamk_nbytes,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            flags=flags,
            flag_indices=flag_indices,
            phase=1 if launch_order == 2 else 0,
        )


@_start_shared_expert_preencoded.register_fake
def _fake_start_shared_expert_preencoded(
    source,
    external_encoded,
    weights,
    scales,
    gains,
    activation_scales,
    scale_kinds,
    outputs,
    workspace,
    flags,
    flag_indices,
    plans,
    activation,
    limit,
    round_silu,
    auxiliary_stream,
    launch_order,
    encoded,
    encoding_offsets,
    quantizers,
    dependencies,
    streamk_offset=0,
    streamk_nbytes=0,
    swiglu_alpha=1.0,
    swiglu_beta=0.0,
):
    pass


@torch.library.custom_op(
    "flare::join_shared_expert_preencoded",
    mutates_args=("outputs", "workspace", "encoded", "flags"),
)
def _join_shared_expert_preencoded(
    source: torch.Tensor,
    external_encoded: list[torch.Tensor],
    routed: torch.Tensor,
    weights: list[torch.Tensor],
    scales: list[torch.Tensor | None],
    gains: list[torch.Tensor | None],
    activation_scales: list[torch.Tensor | None],
    scale_kinds: list[int],
    outputs: list[torch.Tensor],
    workspace: torch.Tensor,
    flags: list[torch.Tensor],
    flag_indices: list[int],
    plans: list[int],
    activation: str,
    limit: float,
    round_silu: bool,
    auxiliary_stream: int,
    launch_order: int,
    encoded: list[torch.Tensor],
    encoding_offsets: list[int],
    quantizers: list[int],
    streamk_offset: int = 0,
    streamk_nbytes: int = 0,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
) -> None:
    main = torch.cuda.current_stream(source.device)
    auxiliary = torch.cuda.ExternalStream(auxiliary_stream, device=source.device)
    if launch_order in (1, 2):
        _run_shared_expert(
            source,
            weights,
            scales,
            gains,
            activation_scales,
            scale_kinds,
            outputs,
            workspace,
            plans,
            activation,
            limit,
            round_silu,
            auxiliary,
            encoded,
            encoding_offsets,
            quantizers,
            external_encoded=external_encoded,
            streamk_offset=streamk_offset,
            streamk_nbytes=streamk_nbytes,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            flags=flags,
            flag_indices=flag_indices,
            phase=2 if launch_order == 2 else 0,
        )
    main.wait_stream(auxiliary)


@_join_shared_expert_preencoded.register_fake
def _fake_join_shared_expert_preencoded(
    source,
    external_encoded,
    routed,
    weights,
    scales,
    gains,
    activation_scales,
    scale_kinds,
    outputs,
    workspace,
    flags,
    flag_indices,
    plans,
    activation,
    limit,
    round_silu,
    auxiliary_stream,
    launch_order,
    encoded,
    encoding_offsets,
    quantizers,
    streamk_offset=0,
    streamk_nbytes=0,
    swiglu_alpha=1.0,
    swiglu_beta=0.0,
):
    pass


@torch.library.custom_op(
    "flare::release_shared_expert_preinit",
    mutates_args=("routed", "scratch_outputs", "workspace", "encoded"),
)
def _release_shared_expert_preinit(
    source: torch.Tensor,
    external_encoded: list[torch.Tensor],
    routed: torch.Tensor,
    scratch_outputs: list[torch.Tensor],
    workspace: torch.Tensor,
    encoded: list[torch.Tensor],
) -> None:
    return


@_release_shared_expert_preinit.register_fake
def _fake_release_shared_expert_preinit(
    source, external_encoded, routed, scratch_outputs, workspace, encoded
):
    pass


@torch.library.custom_op("flare::start_shared_expert_flags", mutates_args=("outputs", "workspace", "encoded", "flags"))
def _start_shared_expert_flags(
    source: torch.Tensor, weights: list[torch.Tensor],
    scales: list[torch.Tensor | None], gains: list[torch.Tensor | None],
    activation_scales: list[torch.Tensor | None],
    scale_kinds: list[int], outputs: list[torch.Tensor], workspace: torch.Tensor,
    flags: list[torch.Tensor], flag_indices: list[int],
    plans: list[int], activation: str, limit: float, round_silu: bool, auxiliary_stream: int,
    launch_order: int,
    encoded: list[torch.Tensor], encoding_offsets: list[int], quantizers: list[int],
    dependencies: list[torch.Tensor],
    streamk_offset: int = 0,
    streamk_nbytes: int = 0,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
) -> None:
    del dependencies
    main = torch.cuda.current_stream(source.device)
    auxiliary = torch.cuda.ExternalStream(auxiliary_stream, device=source.device)
    auxiliary.wait_stream(main)
    if launch_order in (0, 2):
        _run_shared_expert(source, weights, scales, gains, activation_scales, scale_kinds, outputs,
                           workspace, plans, activation, limit, round_silu, auxiliary,
                           encoded, encoding_offsets, quantizers,
                           streamk_offset=streamk_offset, streamk_nbytes=streamk_nbytes,
                           swiglu_alpha=swiglu_alpha, swiglu_beta=swiglu_beta,
                           flags=flags, flag_indices=flag_indices,
                           phase=1 if launch_order == 2 else 0)


@_start_shared_expert_flags.register_fake
def _fake_start_shared_expert_flags(
    source, weights, scales, gains, activation_scales, scale_kinds, outputs,
    workspace, flags, flag_indices, plans, activation, limit, round_silu, auxiliary_stream, launch_order,
    encoded, encoding_offsets, quantizers, dependencies,
    streamk_offset=0, streamk_nbytes=0, swiglu_alpha=1.0, swiglu_beta=0.0,
):
    pass


@torch.library.custom_op("flare::join_shared_expert_flags", mutates_args=("outputs", "workspace", "encoded", "flags"))
def _join_shared_expert_flags(
    source: torch.Tensor, routed: torch.Tensor, weights: list[torch.Tensor],
    scales: list[torch.Tensor | None], gains: list[torch.Tensor | None],
    activation_scales: list[torch.Tensor | None],
    scale_kinds: list[int], outputs: list[torch.Tensor], workspace: torch.Tensor,
    flags: list[torch.Tensor], flag_indices: list[int],
    plans: list[int], activation: str, limit: float, round_silu: bool, auxiliary_stream: int,
    launch_order: int,
    encoded: list[torch.Tensor], encoding_offsets: list[int], quantizers: list[int],
    streamk_offset: int = 0,
    streamk_nbytes: int = 0,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
) -> None:
    main = torch.cuda.current_stream(source.device)
    auxiliary = torch.cuda.ExternalStream(auxiliary_stream, device=source.device)
    if launch_order in (1, 2):
        _run_shared_expert(source, weights, scales, gains, activation_scales, scale_kinds, outputs,
                           workspace, plans, activation, limit, round_silu, auxiliary,
                           encoded, encoding_offsets, quantizers,
                           streamk_offset=streamk_offset, streamk_nbytes=streamk_nbytes,
                           swiglu_alpha=swiglu_alpha, swiglu_beta=swiglu_beta,
                           flags=flags, flag_indices=flag_indices,
                           phase=2 if launch_order == 2 else 0)
    main.wait_stream(auxiliary)


@_join_shared_expert_flags.register_fake
def _fake_join_shared_expert_flags(
    source, routed, weights, scales, gains, activation_scales, scale_kinds, outputs,
    workspace, flags, flag_indices, plans, activation, limit, round_silu, auxiliary_stream, launch_order,
    encoded, encoding_offsets, quantizers,
    streamk_offset=0, streamk_nbytes=0, swiglu_alpha=1.0, swiglu_beta=0.0,
):
    pass


@dataclass(frozen=True)
class PendingSharedExpert:
    source: torch.Tensor
    outputs: list[torch.Tensor]
    workspace: torch.Tensor
    encoded: list[torch.Tensor]
    external_encoded: list[torch.Tensor] = ()

    @property
    def gate(self):
        return self.outputs[3] if len(self.outputs) > 3 else None


class ConcurrentSharedExpert:
    """Fork a prepared SwiGLU or ReLU-squared MLP and join before consumption."""

    streamk_offset: int = 0
    streamk_nbytes: int = 0
    swiglu_alpha: float = 1.0
    swiglu_beta: float = 0.0

    def __init__(
        self,
        mlp,
        *,
        parallel_plans,
        session,
        workspace: ScratchArena,
        gate_projection=None,
        defer_launch=False,
        split_down: bool = False,
        stream=None,
        accept_external_encoded: bool = False,
        stage_strided_external_a: bool = False,
    ):
        from b12x.gemm.blockscaled import weight_parts as _weight_parts
        from hyperflare_recipes.components.block_fp8 import BlockFP8Projection

        if not isinstance(workspace, ScratchArena) or not parallel_plans:
            raise ValueError("shared-expert overlap requires an arena and concurrent main-stream plans")
        self.activation = getattr(mlp, "activation", "swiglu")
        if self.activation not in ("swiglu", "relu2"):
            raise ValueError("shared-expert overlap requires SwiGLU or ReLU-squared activation")
        self.limit = getattr(mlp, "swiglu_limit", float("inf"))
        self.round_silu = getattr(mlp, "round_silu", True)
        self.swiglu_alpha = 1.0
        self.swiglu_beta = 0.0
        self.mlp, self.parallel_plans, self.arena = mlp, tuple(parallel_plans), workspace
        self.defer_launch = bool(defer_launch)
        if split_down:
            if defer_launch:
                raise ValueError("ConcurrentSharedExpert split_down and defer_launch are mutually exclusive")
            self.launch_order = 2
        self.accept_external_encoded = bool(accept_external_encoded)
        self.stage_strided_external_a = bool(stage_strided_external_a and accept_external_encoded)
        self.projections = (mlp.up_projection, mlp.down_projection)
        self.outputs = [mlp.up_projection.output, mlp.intermediate, mlp.down_projection.output]
        if gate_projection is not None:
            self.projections += (gate_projection,)
            self.outputs.append(gate_projection.output)
        self.weights, self.scales, self.gains, self.activation_scales, self.scale_kinds = [], [], [], [], []
        self.bound_encoded = []
        self.encoding_offsets = [0]
        self.quantizers = [0] * len(self.projections)
        for index, projection in enumerate(self.projections):
            if projection.bias is not None:
                raise ValueError("shared-expert overlap requires unbiased projections")
            if getattr(projection, "is_fused_swiglu_down", False):
                values, scales = projection.parts[:2]
                gain, activation_scale, kind = None, None, "none"
                self.bound_encoded.extend(projection.encoded_bases)
            elif getattr(projection, "is_fused_act_down", False):
                if projection.activation == "swigluoai":
                    if not self.round_silu:
                        raise ValueError(
                            "shared-expert overlap fused swigluoai requires round_silu=True"
                        )
                    self.swiglu_alpha = (
                        1.702
                        if projection.swiglu_alpha is None
                        else float(projection.swiglu_alpha)
                    )
                    self.swiglu_beta = (
                        1.0
                        if projection.swiglu_beta is None
                        else float(projection.swiglu_beta)
                    )
                    if projection.swiglu_limit is not None:
                        self.limit = float(projection.swiglu_limit)
                values, scales = projection.parts[:2]
                gain = projection.alpha
                activation_scale = projection.activation_scale
                kind = "fused_act_nvfp4" if projection.recipe == "nvfp4" else "fused_act_mxfp8"
                self.bound_encoded.extend(projection.encoded_bases)
                self.quantizers[index] = projection.act_plan.handle
            elif isinstance(projection, QuantizedProjection):
                values, scales, gain, fp4 = _weight_parts(projection.weight)
                if scales.dtype == torch.float8_e8m0fnu:
                    scales = scales.view(torch.uint8)
                kind = projection.weight.global_scale_kind if fp4 else (
                    getattr(projection.weight, "global_scale_kind", "multiplier")
                    if gain is not None else "none"
                )
                activation_scale = projection.activation_scale
            elif isinstance(projection, BlockFP8Projection):
                values, scales = projection.weight.values, projection.weight.scales
                gain, activation_scale, kind = None, None, "block_fp8"
            else:
                values, scales, gain, activation_scale, kind = projection.weight, None, None, None, "none"
            self.weights.append(values)
            self.scales.append(scales)
            self.gains.append(gain)
            self.activation_scales.append(activation_scale)
            self.scale_kinds.append(
                ("none", "multiplier", "reciprocal", "block_fp8", "fused_act_nvfp4", "fused_act_mxfp8").index(kind)
            )
            self.encoding_offsets.append(len(self.bound_encoded))
            for main_plan in self.parallel_plans:
                workspace.register_parallel(main_plan, projection.plan)
        activation_handle = 0 if mlp.activation_plan is None else mlp.activation_plan.handle
        self.plans = [projection.plan.handle for projection in self.projections] + [activation_handle]
        self.stream = workspace.auxiliary_stream if stream is None else stream
        self.stream_handle = self.stream.cuda_stream
        self.fused_down_layout = None
        self.streamk_offset = 0
        self.streamk_nbytes = 0
        self.flag_tensors: list[torch.Tensor] = []
        self.flag_indices: list[int] = []
        register_finalizer(session, partial(self.refresh, self.parallel_plans, workspace), workspace=workspace)

    def functional(self, *, session):
        """Carry the private branch's local storage explicitly through its join."""
        if self.outputs is not None:
            self.output_layouts = tuple((tuple(t.shape), t.stride(), t.dtype) for t in self.outputs)
            self.outputs = None
            self.bound_encoded = []
            self.mlp.functional(session=session)
            for projection in self.projections:
                projection.functional(session=session)
            register_finalizer(session, self._finalize_functional, workspace=self.arena)
        return self

    def _finalize_functional(self):
        from hyperflare_recipes.components.block_fp8 import BlockFP8Projection, _workspace_bytes

        self.encoded_layouts = []
        self.encoding_offsets = [0]
        self.streamk_offset = 0
        self.streamk_nbytes = 0
        sizes = []
        for index, projection in enumerate(self.projections):
            if isinstance(projection, BlockFP8Projection):
                shape = self.output_layouts[1 if index == 1 else 0][0]
                rows = shape[0]
                columns = projection.weight.in_features
                self.encoded_layouts.extend(
                    (((rows, columns), torch.float8_e4m3fn), ((rows, columns // 128), torch.float32))
                )
                if projection.sm103 and rows <= 32:
                    self.encoded_layouts.append(((columns // 128, rows), torch.float32))
                    self.encoded_layouts.append((tuple(projection.weight.scales.T.shape), torch.float32))
                sizes.append(_workspace_bytes(projection.plan))
            elif getattr(projection, "is_fused_swiglu_down", False):
                self.fused_down_layout = (len(self.encoded_layouts), projection.encoded_layout)
                self.encoded_layouts.extend(projection.encoded_layout)
                self.weights[index], self.scales[index] = projection.parts[:2]
                _, sk_nbytes = _fused_swiglu_down_scratch_layout(projection)
                self.streamk_offset = 0
                self.streamk_nbytes = sk_nbytes
                sizes.append(sk_nbytes)
            elif getattr(projection, "is_fused_act_down", False):
                self.encoded_layouts.extend(projection.encoded_layout)
                self.quantizers[index] = projection.act_plan.handle
                self.weights[index], self.scales[index] = projection.parts[:2]
                self.gains[index] = projection.alpha
                self.activation_scales[index] = projection.activation_scale
                sizes.append(projection.plan.memory_requirements().scratch_nbytes)
            else:
                layout = getattr(projection, "encoded_layout", None)
                if layout is not None:
                    if projection.quantizer_plan is None:
                        if index == 0 and getattr(self, "accept_external_encoded", False):
                            self.quantizers[index] = 0
                            self.weights[index], self.scales[index] = projection.parts[:2]
                            if getattr(self, "stage_strided_external_a", False):
                                self.encoded_layouts.append(layout[0])
                        else:
                            raise ValueError("shared expert overlap requires projection-owned activation encoding")
                    else:
                        self.encoded_layouts.extend(layout)
                        self.quantizers[index] = projection.quantizer_plan.handle
                        self.weights[index], self.scales[index] = projection.parts[:2]
                if getattr(projection, "dense", False):
                    from flashinfer.gemm.gemm_base import DEFAULT_WORKSPACE_SIZE

                    sizes.append(DEFAULT_WORKSPACE_SIZE)
                else:
                    sizes.append(projection.plan.memory_requirements().scratch_nbytes)
            self.encoding_offsets.append(len(self.encoded_layouts))
        self.workspace_nbytes = max(sizes, default=0)
        self.flag_tensors, self.flag_indices = pack_persistent_flags(
            [ensure_persistent_flags(projection) for projection in self.projections]
        )
        self.bound_encoded = []
        self.workspace = self.arena = self.mlp = self.parallel_plans = None

    @property
    def defer_launch(self):
        return bool(getattr(self, "_defer_launch", self.launch_order == 1))

    @defer_launch.setter
    def defer_launch(self, value):
        self._defer_launch = bool(value)
        self.launch_order = int(self._defer_launch)

    @property
    def schedule(self) -> str:
        order = int(getattr(self, "launch_order", 0))
        if order == 0:
            return SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE
        if order == 1:
            return SHARED_EXPERT_SCHEDULE_OVERLAP_DEFERRED
        if order == 2:
            return SHARED_EXPERT_SCHEDULE_SPLIT_DOWN_PRE_ROUTE
        raise ValueError(f"unsupported ConcurrentSharedExpert launch_order: {order!r}")

    def set_schedule(self, schedule: str) -> None:
        """Bind an overlap launch schedule before forward compilation and capture."""
        order = schedule_launch_order(schedule)
        if order is None:
            raise ValueError(
                f"ConcurrentSharedExpert requires an overlap schedule, got {schedule!r}"
            )
        self._defer_launch = order == 1
        self.launch_order = order

    def refresh(self, parallel_plans, arena):
        main_bytes = max(plan.memory_requirements().scratch_nbytes for plan in parallel_plans)
        shared_bytes = max(projection.plan.memory_requirements().scratch_nbytes for projection in self.projections)
        bases_nbytes = 0
        sk_nbytes = 0
        for projection in self.projections:
            if getattr(projection, "is_fused_swiglu_down", False):
                proj_bases, proj_sk = _fused_swiglu_down_scratch_layout(projection)
                bases_nbytes = proj_bases
                sk_nbytes = proj_sk
                shared_bytes = max(shared_bytes, proj_bases + proj_sk)
        _, self.workspace = arena.views(((main_bytes,), torch.uint8), ((shared_bytes,), torch.uint8))
        if self.outputs is not None:
            self.flag_tensors, self.flag_indices = pack_persistent_flags(
                [ensure_persistent_flags(projection) for projection in self.projections]
            )
            self.streamk_offset = bases_nbytes if sk_nbytes > 0 else 0
            self.streamk_nbytes = sk_nbytes
            if sk_nbytes > 0 and self.workspace.nbytes < bases_nbytes + sk_nbytes:
                raise ValueError(
                    f"shared-expert workspace ({self.workspace.nbytes} B) is smaller than "
                    f"bases ({bases_nbytes} B) + Stream-K scratch ({sk_nbytes} B)"
                )
            refreshed = []
            for projection in self.projections:
                if getattr(projection, "is_fused_swiglu_down", False):
                    refreshed.extend(
                        mxfp8_bases_from_byte_buffer(
                            self.workspace,
                            projection.encoded_layout,
                            projection.rows,
                            fill_mtail=not supports_swiglu_quant_mtail_127(),
                        )
                    )
                elif getattr(projection, "is_fused_act_down", False):
                    refreshed.extend(projection.encoded_bases)
            if refreshed:
                self.bound_encoded = refreshed

    def start(
        self,
        source,
        *,
        encoded_bases=None,
        anchors=(),
        out_projected=None,
        launch_order: int | None = None,
    ):
        active_launch_order = int(getattr(self, "launch_order", 0)) if launch_order is None else int(launch_order)
        seen: set[int] = set()
        dep_list = [
            tensor for tensor in anchors
            if id(tensor) not in seen and not seen.add(id(tensor))
        ]
        if self.outputs is None:
            if encoded_bases is not None:
                ext_enc = list(encoded_bases)
                if len(ext_enc) < 3:
                    raise ValueError(
                        "shared-expert encoded_bases must provide (values, scale_rows, scale_mma) "
                        f"tensors, got {len(ext_enc)}"
                    )
            else:
                ext_enc = []
            outputs = [
                out_projected
                if (idx == 2 and out_projected is not None)
                else torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
                for idx, (shape, stride, dtype) in enumerate(self.output_layouts)
            ]
            workspace = torch.empty(self.workspace_nbytes, dtype=torch.uint8, device=source.device)
            fused_down_layout = getattr(self, "fused_down_layout", None)
            if fused_down_layout is not None and not supports_swiglu_quant_mtail_127():
                offset, layout = fused_down_layout
                prefix = [torch.empty(shape, dtype=dtype, device=source.device)
                          for shape, dtype in self.encoded_layouts[:offset]]
                middle = list(
                    allocate_mxfp8_activation_bases(
                        layout,
                        int(source.shape[0]),
                        source.device,
                        fill_mtail=True,
                    )
                )
                suffix = [torch.empty(shape, dtype=dtype, device=source.device)
                          for shape, dtype in self.encoded_layouts[offset + 3:]]
                encoded = prefix + middle + suffix
            else:
                encoded = [torch.empty(shape, dtype=dtype, device=source.device) for shape, dtype in self.encoded_layouts]
            pending = PendingSharedExpert(source, outputs, workspace, encoded, ext_enc)
            sk_offset = int(getattr(self, "streamk_offset", 0))
            sk_nbytes = int(getattr(self, "streamk_nbytes", 0))
            swiglu_alpha = float(getattr(self, "swiglu_alpha", 1.0))
            swiglu_beta = float(getattr(self, "swiglu_beta", 0.0))
            flag_tensors = getattr(self, "flag_tensors", None)
            if ext_enc:
                _start_shared_expert_preencoded(
                    source,
                    ext_enc,
                    self.weights,
                    self.scales,
                    self.gains,
                    self.activation_scales,
                    self.scale_kinds,
                    outputs,
                    workspace,
                    list(flag_tensors or ()),
                    list(getattr(self, "flag_indices", ())) if flag_tensors else [],
                    self.plans,
                    self.activation,
                    self.limit,
                    self.round_silu,
                    self.stream_handle,
                    active_launch_order,
                    encoded,
                    self.encoding_offsets,
                    self.quantizers,
                    dep_list,
                    sk_offset,
                    sk_nbytes,
                    swiglu_alpha,
                    swiglu_beta,
                )
            elif flag_tensors:
                _start_shared_expert_flags(
                    source,
                    self.weights,
                    self.scales,
                    self.gains,
                    self.activation_scales,
                    self.scale_kinds,
                    outputs,
                    workspace,
                    flag_tensors,
                    self.flag_indices,
                    self.plans,
                    self.activation,
                    self.limit,
                    self.round_silu,
                    self.stream_handle,
                    active_launch_order,
                    encoded,
                    self.encoding_offsets,
                    self.quantizers,
                    dep_list,
                    sk_offset,
                    sk_nbytes,
                    swiglu_alpha,
                    swiglu_beta,
                )
            else:
                _start_shared_expert(
                    source,
                    self.weights,
                    self.scales,
                    self.gains,
                    self.activation_scales,
                    self.scale_kinds,
                    outputs,
                    workspace,
                    self.plans,
                    self.activation,
                    self.limit,
                    self.round_silu,
                    self.stream_handle,
                    active_launch_order,
                    encoded,
                    self.encoding_offsets,
                    self.quantizers,
                    dep_list,
                    sk_offset,
                    sk_nbytes,
                    swiglu_alpha,
                    swiglu_beta,
                )
            order_barrier(source, [outputs[2]])
            for anchor in anchors:
                order_barrier(anchor, [outputs[2]])
            return pending
        if encoded_bases is not None:
            raise ValueError("shared-expert encoded_bases is only supported in functional mode")
        sk_offset = int(getattr(self, "streamk_offset", 0))
        sk_nbytes = int(getattr(self, "streamk_nbytes", 0))
        swiglu_alpha = float(getattr(self, "swiglu_alpha", 1.0))
        swiglu_beta = float(getattr(self, "swiglu_beta", 0.0))
        flag_tensors = getattr(self, "flag_tensors", None)
        if flag_tensors:
            _start_shared_expert_flags(
                source,
                self.weights,
                self.scales,
                self.gains,
                self.activation_scales,
                self.scale_kinds,
                self.outputs,
                self.workspace,
                flag_tensors,
                self.flag_indices,
                self.plans,
                self.activation,
                self.limit,
                self.round_silu,
                self.stream_handle,
                active_launch_order,
                self.bound_encoded,
                self.encoding_offsets,
                self.quantizers,
                dep_list,
                sk_offset,
                sk_nbytes,
                swiglu_alpha,
                swiglu_beta,
            )
        else:
            _start_shared_expert(
                source,
                self.weights,
                self.scales,
                self.gains,
                self.activation_scales,
                self.scale_kinds,
                self.outputs,
                self.workspace,
                self.plans,
                self.activation,
                self.limit,
                self.round_silu,
                self.stream_handle,
                active_launch_order,
                self.bound_encoded,
                self.encoding_offsets,
                self.quantizers,
                dep_list,
                sk_offset,
                sk_nbytes,
                swiglu_alpha,
                swiglu_beta,
            )
        order_barrier(source, [self.outputs[2]])
        for anchor in anchors:
            order_barrier(anchor, [self.outputs[2]])

    def finish(self, source, routed, *, launch_order: int | None = None):
        from hyperflare_recipes.components.collectives import WeightedGroupSource

        active_launch_order = int(getattr(self, "launch_order", 0)) if launch_order is None else int(launch_order)

        if isinstance(routed, WeightedGroupSource):
            routed = routed.values
        sk_offset = int(getattr(self, "streamk_offset", 0))
        sk_nbytes = int(getattr(self, "streamk_nbytes", 0))
        swiglu_alpha = float(getattr(self, "swiglu_alpha", 1.0))
        swiglu_beta = float(getattr(self, "swiglu_beta", 0.0))
        flag_tensors = getattr(self, "flag_tensors", None)
        if self.outputs is None:
            pending = source
            if pending.external_encoded:
                _join_shared_expert_preencoded(
                    pending.source,
                    pending.external_encoded,
                    routed,
                    self.weights,
                    self.scales,
                    self.gains,
                    self.activation_scales,
                    self.scale_kinds,
                    pending.outputs,
                    pending.workspace,
                    list(flag_tensors or ()),
                    list(getattr(self, "flag_indices", ())) if flag_tensors else [],
                    self.plans,
                    self.activation,
                    self.limit,
                    self.round_silu,
                    self.stream_handle,
                    active_launch_order,
                    pending.encoded,
                    self.encoding_offsets,
                    self.quantizers,
                    sk_offset,
                    sk_nbytes,
                    swiglu_alpha,
                    swiglu_beta,
                )
            elif flag_tensors:
                _join_shared_expert_flags(
                    pending.source,
                    routed,
                    self.weights,
                    self.scales,
                    self.gains,
                    self.activation_scales,
                    self.scale_kinds,
                    pending.outputs,
                    pending.workspace,
                    flag_tensors,
                    self.flag_indices,
                    self.plans,
                    self.activation,
                    self.limit,
                    self.round_silu,
                    self.stream_handle,
                    active_launch_order,
                    pending.encoded,
                    self.encoding_offsets,
                    self.quantizers,
                    sk_offset,
                    sk_nbytes,
                    swiglu_alpha,
                    swiglu_beta,
                )
            else:
                _join_shared_expert(
                    pending.source,
                    routed,
                    self.weights,
                    self.scales,
                    self.gains,
                    self.activation_scales,
                    self.scale_kinds,
                    pending.outputs,
                    pending.workspace,
                    self.plans,
                    self.activation,
                    self.limit,
                    self.round_silu,
                    self.stream_handle,
                    active_launch_order,
                    pending.encoded,
                    self.encoding_offsets,
                    self.quantizers,
                    sk_offset,
                    sk_nbytes,
                    swiglu_alpha,
                    swiglu_beta,
                )
            return pending.outputs[2]
        if flag_tensors:
            _join_shared_expert_flags(
                source,
                routed,
                self.weights,
                self.scales,
                self.gains,
                self.activation_scales,
                self.scale_kinds,
                self.outputs,
                self.workspace,
                flag_tensors,
                self.flag_indices,
                self.plans,
                self.activation,
                self.limit,
                self.round_silu,
                self.stream_handle,
                active_launch_order,
                self.bound_encoded,
                self.encoding_offsets,
                self.quantizers,
                sk_offset,
                sk_nbytes,
                swiglu_alpha,
                swiglu_beta,
            )
        else:
            _join_shared_expert(
                source,
                routed,
                self.weights,
                self.scales,
                self.gains,
                self.activation_scales,
                self.scale_kinds,
                self.outputs,
                self.workspace,
                self.plans,
                self.activation,
                self.limit,
                self.round_silu,
                self.stream_handle,
                active_launch_order,
                self.bound_encoded,
                self.encoding_offsets,
                self.quantizers,
                sk_offset,
                sk_nbytes,
                swiglu_alpha,
                swiglu_beta,
            )
        return self.mlp.down_projection.output

    def release_preinit(self, pending: PendingSharedExpert, routed: torch.Tensor) -> torch.Tensor:
        """Pin shared-expert scratch lifetimes after MoE pre-initialized scatter completes."""
        if self.outputs is not None:
            raise ValueError("release_preinit requires functional ConcurrentSharedExpert")
        if getattr(self, "launch_order", 0) != 0:
            raise ValueError(
                "release_preinit cannot be used with defer_launch=True or split_down=True"
            )
        if routed is not pending.outputs[2]:
            raise ValueError("release_preinit expects routed to be the pre-initialized shared output tensor")
        scratch_outputs = [tensor for idx, tensor in enumerate(pending.outputs) if idx != 2]
        _release_shared_expert_preinit(
            pending.source,
            list(pending.external_encoded),
            routed,
            scratch_outputs,
            pending.workspace,
            pending.encoded,
        )
        return routed



SHARED_EXPERT_SCHEDULE_SERIAL = "serial"
SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE = "overlap_immediate"
SHARED_EXPERT_SCHEDULE_OVERLAP_DEFERRED = "overlap_deferred"
SHARED_EXPERT_SCHEDULE_SPLIT_DOWN_PRE_ROUTE = "split_down_pre_route"
SHARED_EXPERT_SCHEDULE_SPLIT_DOWN_POST_ROUTE = "split_down_post_route"

BASE_SHARED_EXPERT_SCHEDULES: tuple[str, ...] = (
    SHARED_EXPERT_SCHEDULE_SERIAL,
    SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE,
    SHARED_EXPERT_SCHEDULE_OVERLAP_DEFERRED,
)
SPLIT_DOWN_SHARED_EXPERT_SCHEDULES: tuple[str, ...] = (
    SHARED_EXPERT_SCHEDULE_SPLIT_DOWN_PRE_ROUTE,
    SHARED_EXPERT_SCHEDULE_SPLIT_DOWN_POST_ROUTE,
)
ALL_SHARED_EXPERT_SCHEDULES: tuple[str, ...] = (
    *BASE_SHARED_EXPERT_SCHEDULES,
    *SPLIT_DOWN_SHARED_EXPERT_SCHEDULES,
)

_SCHEDULE_LAUNCH_ORDERS: dict[str, int | None] = {
    SHARED_EXPERT_SCHEDULE_SERIAL: None,
    SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE: 0,
    SHARED_EXPERT_SCHEDULE_OVERLAP_DEFERRED: 1,
    SHARED_EXPERT_SCHEDULE_SPLIT_DOWN_PRE_ROUTE: 2,
    SHARED_EXPERT_SCHEDULE_SPLIT_DOWN_POST_ROUTE: 2,
}

_SHARED_EXPERT_SCHEDULE_OPERATION = "shared-expert-overlap-schedule"
_SHARED_EXPERT_WORKLOAD_VERSION = 1
_FALLBACK_SESSION_CACHES: WeakKeyDictionary[object, dict[SharedExpertScheduleKey, dict[str, object]]] = (
    WeakKeyDictionary()
)
_FALLBACK_SESSION_REGISTRIES: WeakKeyDictionary[object, SharedExpertScheduleTuning] = (
    WeakKeyDictionary()
)


def candidate_shared_expert_schedules(*, split_down: bool = False) -> tuple[str, ...]:
    """Return the candidate overlap schedules for a shared-expert composition race."""
    if split_down:
        return ALL_SHARED_EXPERT_SCHEDULES
    return BASE_SHARED_EXPERT_SCHEDULES


def schedule_launch_order(schedule: str) -> int | None:
    """Return the ``ConcurrentSharedExpert.launch_order`` for ``schedule``, or ``None`` for serial."""
    if schedule not in _SCHEDULE_LAUNCH_ORDERS:
        raise ValueError(
            f"unknown shared-expert schedule {schedule!r}; expected one of {ALL_SHARED_EXPERT_SCHEDULES!r}"
        )
    return _SCHEDULE_LAUNCH_ORDERS[schedule]


def default_shared_expert_schedule(
    *,
    overlap: bool,
    defer_launch: bool = False,
    split_down: bool = False,
    split_after_route: bool = False,
) -> str:
    """Translate conservative recipe overlap flags into a canonical schedule name."""
    if not overlap:
        return SHARED_EXPERT_SCHEDULE_SERIAL
    if split_down:
        if defer_launch:
            raise ValueError("ConcurrentSharedExpert split_down and defer_launch are mutually exclusive")
        return (
            SHARED_EXPERT_SCHEDULE_SPLIT_DOWN_POST_ROUTE
            if split_after_route
            else SHARED_EXPERT_SCHEDULE_SPLIT_DOWN_PRE_ROUTE
        )
    if defer_launch:
        return SHARED_EXPERT_SCHEDULE_OVERLAP_DEFERRED
    return SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE


def active_sm_count_for_device(device) -> int:
    """Return active SM count for ``device``, honoring CUDA Green Contexts without hardcoding SM counts."""
    if device is None:
        return 1
    dev = torch.device(device)
    if dev.type != "cuda":
        return 1
    from b12x._lib.utils.device import get_active_sm_count

    return int(get_active_sm_count(dev))


def session_autotune_enabled(session) -> bool:
    """Return whether ``session`` has preparation-time autotuning enabled."""
    if session is None:
        return False
    effort = getattr(session, "autotune_effort", None)
    if effort is not None and str(effort).lower() == "off":
        return False
    return bool(getattr(session, "autotune", False))


def _canonical_signature_value(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return tuple(
            (str(k), _canonical_signature_value(v))
            for k, v in sorted(value.items(), key=lambda item: str(item[0]))
        )
    if isinstance(value, (tuple, list)):
        return tuple(_canonical_signature_value(v) for v in value)
    if isinstance(value, (set, frozenset)):
        return tuple(sorted((_canonical_signature_value(v) for v in value), key=repr))
    raise TypeError(f"unsupported routed_signature value type: {type(value).__name__}")


def _geometry_value(value):
    if isinstance(value, tuple) and value and all(
        isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str)
        for item in value
    ):
        return {k: _geometry_value(v) for k, v in value}
    if isinstance(value, tuple):
        return tuple(_geometry_value(v) for v in value)
    return value


def _normalize_routed_signature(routed_signature) -> tuple[tuple[str, object], ...]:
    if isinstance(routed_signature, str):
        if not routed_signature:
            raise ValueError("routed_signature must be non-empty")
        return (("signature", routed_signature),)
    if isinstance(routed_signature, Mapping):
        if not routed_signature:
            raise ValueError("routed_signature mapping must be non-empty")
        return tuple(
            (str(k), _canonical_signature_value(v))
            for k, v in sorted(routed_signature.items(), key=lambda item: str(item[0]))
        )
    raise TypeError(
        f"routed_signature must be a non-empty mapping or str, got {type(routed_signature).__name__}"
    )


def _require_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


@dataclass(frozen=True)
class SharedExpertScheduleKey:
    """Session-cache and race-geometry key for shared-expert overlap scheduling."""

    hidden: int
    sh_intermediate: int
    routed_signature: tuple[tuple[str, object], ...]
    rows: int
    active_sms: int
    split_down: bool = False

    def __post_init__(self):
        _require_positive_int("hidden", self.hidden)
        _require_positive_int("sh_intermediate", self.sh_intermediate)
        _require_positive_int("rows", self.rows)
        _require_positive_int("active_sms", self.active_sms)
        if not isinstance(self.split_down, bool):
            raise TypeError("split_down must be a bool")
        if not self.routed_signature:
            raise ValueError("routed_signature must be non-empty")

    def to_geometry(self) -> dict[str, object]:
        return {
            "hidden": self.hidden,
            "sh_intermediate": self.sh_intermediate,
            "routed_signature": _geometry_value(self.routed_signature),
            "rows": self.rows,
            "active_sms": self.active_sms,
            "split_down": self.split_down,
        }


def make_shared_expert_schedule_key(
    *,
    hidden: int,
    sh_intermediate: int,
    routed_signature: Mapping[str, object] | str,
    rows: int,
    device=None,
    active_sms: int | None = None,
    split_down: bool = False,
) -> SharedExpertScheduleKey:
    """Build a normalized ``SharedExpertScheduleKey`` from MoE geometry and active SM budget."""
    sms = active_sm_count_for_device(device) if active_sms is None else active_sms
    return SharedExpertScheduleKey(
        hidden=_require_positive_int("hidden", hidden),
        sh_intermediate=_require_positive_int("sh_intermediate", sh_intermediate),
        routed_signature=_normalize_routed_signature(routed_signature),
        rows=_require_positive_int("rows", rows),
        active_sms=_require_positive_int("active_sms", sms),
        split_down=bool(split_down),
    )


@dataclass(frozen=True)
class SharedExpertScheduleTrial:
    """Representative trial fixture for racing shared-expert overlap schedules."""

    build_candidate_forward: Callable[[str], Callable[[], None]]
    plans: tuple[tuple[str, object], ...]
    output_tensor: torch.Tensor
    produce_inputs: tuple[Callable[[], None], ...]
    holdout_producers: tuple[Callable[[], None], ...] = ()
    validate_output: Callable[[], None] | None = None
    reset_output: Callable[[], None] | None = None
    resident_bytes: int = 0
    signature_kind: str = "decode"
    numerics: str = "bf16-shared-routed-overlap-v1"
    workload: Mapping[str, object] | None = None
    benchmark_repetitions: int = 8
    owners: tuple[object, ...] = ()
    rtol: float = 2e-2
    atol: float = 2e-2


class _SingleRankCoordinator:
    """In-process single-rank coordinator for local ``race_compositions`` calls."""

    ranks = (0,)

    def barrier(self, key, ranks) -> None:
        del key, ranks

    def same_on_every_rank(self, value) -> bool:
        del value
        return True

    def __call__(self, progress):
        if progress.ready_collective_tuning is not None:
            return (progress.ready_collective_tuning,)
        if progress.ready_collectives:
            return progress.ready_collectives[0].key
        return None


def _session_schedule_cache(session) -> dict[SharedExpertScheduleKey, dict[str, object]]:
    cache = getattr(session, "_shared_expert_schedule_cache", None)
    if cache is not None:
        return cache
    cache = {}
    try:
        session._shared_expert_schedule_cache = cache
    except (AttributeError, TypeError):
        cache = _FALLBACK_SESSION_CACHES.setdefault(session, {})
    return cache


def _identifiable_plans(plans: Sequence[tuple[str, object]]) -> tuple[tuple[str, object], ...]:
    kept = []
    for role, plan in plans:
        if plan is None:
            continue
        if is_composite_plan(plan) or (
            getattr(plan, "selection", None) is not None
            and getattr(plan, "prepared", None) is not None
        ):
            kept.append((str(role), plan))
    return tuple(kept)


def _trial_stream(device: torch.device):
    return torch.cuda.Stream(device=device) if device.type == "cuda" else None


def _trial_pool(device: torch.device):
    return torch.cuda.graph_pool_handle() if device.type == "cuda" else None


def _sync_trial_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _trial_compile_options(device: torch.device):
    return pdl_compile_options(device) if device.type == "cuda" else None


def _validate_schedule_candidates(
    key: SharedExpertScheduleKey,
    default_schedule: str,
    candidates: Sequence[str] | None,
) -> tuple[str, ...]:
    resolved = (
        candidate_shared_expert_schedules(split_down=key.split_down)
        if candidates is None
        else tuple(candidates)
    )
    if not resolved or len(set(resolved)) != len(resolved):
        raise ValueError(f"schedule candidates must be non-empty and unique, got {resolved!r}")
    for schedule in resolved:
        schedule_launch_order(schedule)
        if not key.split_down and schedule in SPLIT_DOWN_SHARED_EXPERT_SCHEDULES:
            raise ValueError(
                f"schedule {schedule!r} requires SharedExpertScheduleKey(split_down=True)"
            )
    if default_schedule not in resolved:
        raise ValueError(
            f"default_schedule {default_schedule!r} must be present in candidates {resolved!r}"
        )
    return resolved


def select_shared_expert_schedule(
    *,
    key: SharedExpertScheduleKey,
    default_schedule: str,
    session,
    build_candidate_forward: Callable[[str], Callable[[], None]] | None = None,
    plans: Sequence[tuple[str, object]] = (),
    output_tensor: torch.Tensor | None = None,
    produce_inputs: Sequence[Callable[[], None]] = (),
    holdout_producers: Sequence[Callable[[], None]] = (),
    validate_output: Callable[[], None] | None = None,
    reset_output: Callable[[], None] | None = None,
    coordinator=None,
    cache_policy: str = "cold",
    cache_root=None,
    resident_bytes: int = 0,
    race_session=None,
    signature_kind: str = "decode",
    numerics: str = "bf16-shared-routed-overlap-v1",
    workload: Mapping[str, object] | None = None,
    benchmark_repetitions: int = 8,
    owners: tuple[object, ...] = (),
    candidates: Sequence[str] | None = None,
    rtol: float = 2e-2,
    atol: float = 2e-2,
) -> dict[str, object]:
    """Select a ``ConcurrentSharedExpert`` overlap schedule via ``race_compositions``.

    When ``session`` autotuning is disabled (including ``--autotune-effort off``),
    returns ``default_schedule`` without compiling, capturing, or benchmarking any
    candidate forwards. When autotuning is enabled, races the candidate set once per
    unique ``SharedExpertScheduleKey`` and caches the winning record in the session.
    """
    schedule_candidates = _validate_schedule_candidates(key, default_schedule, candidates)
    if not session_autotune_enabled(session):
        return {
            "implementation": default_schedule,
            "source": "default",
            "cache_hits": 0,
            "benchmarked_candidates": 0,
            "rejected_candidates": 0,
            "coverage": {},
            "session_cache_hit": False,
        }

    session_cache = _session_schedule_cache(session)
    cached = session_cache.get(key)
    if cached is not None:
        return {**cached, "session_cache_hit": True}

    if build_candidate_forward is None or output_tensor is None:
        raise ValueError(
            "enabled shared-expert schedule selection requires build_candidate_forward and output_tensor"
        )
    producers = tuple(produce_inputs)
    if not producers:
        raise ValueError("shared-expert schedule selection requires at least one input producer")
    holdouts = tuple(holdout_producers)
    device = output_tensor.device
    child_plans = _identifiable_plans(plans)
    race_coordinator = _SingleRankCoordinator() if coordinator is None else coordinator
    capture_coordinator = coordinator

    reset_fn = (
        partial(output_tensor.fill_, float("nan"))
        if reset_output is None
        else reset_output
    )
    signature = (
        GraphSignature("prefill", 1, key.rows)
        if signature_kind == "prefill"
        else GraphSignature(signature_kind, key.rows, 1)
    )
    key_digest = hashlib.sha256(
        json.dumps(key.to_geometry(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:12]
    forward_names = {
        schedule: f"shared-expert-{schedule}-{key.rows}-{key_digest}"
        for schedule in schedule_candidates
    }
    forwards = {
        forward_names[schedule]: build_candidate_forward(schedule)
        for schedule in schedule_candidates
    }
    signatures = {forward_names[schedule]: signature for schedule in schedule_candidates}

    graphs: dict[str, object] = {}
    compiled: dict[str, object] = {}
    expected_outputs: list[torch.Tensor] = []
    active_step = [0]

    def _run_producer(index: int, fn: Callable[[], None]) -> None:
        active_step[0] = index
        fn()

    wrapped_producers = tuple(
        partial(_run_producer, idx, fn) for idx, fn in enumerate(producers)
    )
    wrapped_holdouts = tuple(
        partial(_run_producer, len(producers) + idx, fn) for idx, fn in enumerate(holdouts)
    )

    try:
        wrapped_producers[0]()
        reset_fn()
        _sync_trial_device(device)
        if capture_coordinator is not None:
            capture_coordinator.barrier("shared-expert schedule trial inputs", capture_coordinator.ranks)
        graphs, compiled = capture_forwards(
            forwards,
            signatures,
            session=session,
            device=device,
            stream=_trial_stream(device),
            pool=_trial_pool(device),
            coordinator=capture_coordinator,
            report_catalog=False,
            cache_root=cache_root,
            retain_forwards=True,
            compile_options=_trial_compile_options(device),
        )

        if validate_output is None:
            reference_schedule = (
                SHARED_EXPERT_SCHEDULE_SERIAL
                if SHARED_EXPERT_SCHEDULE_SERIAL in schedule_candidates
                else default_schedule
            )
            reference_forward = compiled[forward_names[reference_schedule]]
            for idx, prod in enumerate((*wrapped_producers, *wrapped_holdouts)):
                prod()
                reset_fn()
                _sync_trial_device(device)
                if capture_coordinator is not None:
                    capture_coordinator.barrier(
                        f"shared-expert schedule reference {idx}",
                        capture_coordinator.ranks,
                    )
                reference_forward()
                _sync_trial_device(device)
                if not torch.isfinite(output_tensor).all():
                    raise AssertionError(
                        f"reference schedule {reference_schedule!r} produced non-finite output"
                    )
                expected_outputs.append(output_tensor.clone())

            def validate_fn() -> None:
                if not torch.isfinite(output_tensor).all():
                    raise AssertionError("shared-expert overlap schedule produced non-finite output")
                torch.testing.assert_close(
                    output_tensor,
                    expected_outputs[active_step[0]],
                    rtol=rtol,
                    atol=atol,
                )
        else:
            validate_fn = validate_output

        prepared_candidates = {}
        for schedule in schedule_candidates:
            forward = compiled[forward_names[schedule]]
            call = PreparedCall(
                run=forward,
                output=output_tensor,
                produce=wrapped_producers[0],
                benchmark_producers=wrapped_producers,
                reset=reset_fn,
                validate=validate_fn,
                owners=owners,
                capture_safe=True,
                benchmark_repetitions=benchmark_repetitions,
            )
            prepared_candidates[schedule] = PreparedComposition(forward, child_plans, call)

        race_workload = (
            dict(workload)
            if workload is not None
            else {
                "version": _SHARED_EXPERT_WORKLOAD_VERSION,
                "rows": key.rows,
                "patterns": len(producers),
            }
        )
        clocks = (
            getattr(session, "_tuning_clocks", nullcontext)
            if race_session is None
            else nullcontext
        )
        scope = (
            composition_race_session(session, coordinator=race_coordinator, cache_policy=cache_policy)
            if race_session is None
            else nullcontext(race_session)
        )
        with clocks(), scope as active_race_session:
            chosen = race_compositions(
                prepared_candidates,
                operation=_SHARED_EXPERT_SCHEDULE_OPERATION,
                geometry=key.to_geometry(),
                numerics=numerics,
                workload=race_workload,
                default=default_schedule,
                session=session,
                coordinator=race_coordinator,
                cache_policy=cache_policy,
                resident_bytes=resident_bytes,
                race_session=active_race_session,
            )
        if coordinator is not None and hasattr(coordinator, "same_on_every_rank"):
            if not coordinator.same_on_every_rank(chosen["implementation"]):
                raise RuntimeError("ranks selected different shared-expert overlap schedules")
        winner_forward = compiled[forward_names[chosen["implementation"]]]
        for idx, holdout_prod in enumerate(wrapped_holdouts):
            holdout_prod()
            reset_fn()
            _sync_trial_device(device)
            if capture_coordinator is not None:
                capture_coordinator.barrier(
                    f"shared-expert schedule holdout {idx}",
                    capture_coordinator.ranks,
                )
            winner_forward()
            _sync_trial_device(device)
            validate_fn()
    finally:
        if graphs:
            reset_captured_graphs(graphs, drain_device=device)
        for forward in compiled.values():
            forward.retire_after_capture()
        graphs.clear()
        compiled.clear()
        forwards.clear()
        expected_outputs.clear()

    record = dict(chosen)
    session_cache[key] = record
    return {**record, "session_cache_hit": False}


@dataclass
class _ScheduleTargetGroup:
    key: SharedExpertScheduleKey
    default_schedule: str
    make_trial: Callable[[], SharedExpertScheduleTrial]
    appliers: list[Callable[[str], None]]


class SharedExpertScheduleTuning:
    """Collect MoE blocks by geometry key, race once per key, and bind the winner."""

    def __init__(self) -> None:
        self._groups: dict[SharedExpertScheduleKey, _ScheduleTargetGroup] = {}

    def __bool__(self) -> bool:
        return bool(self._groups)

    def register(
        self,
        *,
        key: SharedExpertScheduleKey,
        default_schedule: str,
        make_trial: Callable[[], SharedExpertScheduleTrial],
        apply_schedule: Callable[[str], None],
    ) -> None:
        _validate_schedule_candidates(key, default_schedule, None)
        group = self._groups.get(key)
        if group is None:
            self._groups[key] = _ScheduleTargetGroup(
                key=key,
                default_schedule=default_schedule,
                make_trial=make_trial,
                appliers=[apply_schedule],
            )
            return
        if group.default_schedule != default_schedule:
            raise ValueError(
                f"conflicting default shared-expert schedules for {key}: "
                f"{group.default_schedule!r} vs {default_schedule!r}"
            )
        group.appliers.append(apply_schedule)

    def tune(
        self,
        session,
        *,
        coordinator=None,
        cache_policy: str = "cold",
        cache_root=None,
    ) -> list[dict[str, object]]:
        if not self._groups:
            return []
        groups = tuple(self._groups.values())
        self._groups.clear()
        if not session_autotune_enabled(session):
            report = []
            for group in groups:
                for apply_schedule in group.appliers:
                    apply_schedule(group.default_schedule)
                report.append(
                    {
                        "geometry": group.key.to_geometry(),
                        "targets": len(group.appliers),
                        "implementation": group.default_schedule,
                        "source": "default",
                        "cache_hits": 0,
                        "benchmarked_candidates": 0,
                        "rejected_candidates": 0,
                        "coverage": {},
                        "session_cache_hit": False,
                    }
                )
            return report

        race_coordinator = _SingleRankCoordinator() if coordinator is None else coordinator
        clocks = getattr(session, "_tuning_clocks", nullcontext)
        report: list[dict[str, object]] = []
        with (
            clocks(),
            composition_race_session(
                session, coordinator=race_coordinator, cache_policy=cache_policy
            ) as race_session,
        ):
            for group in groups:
                trial = group.make_trial()
                chosen = select_shared_expert_schedule(
                    key=group.key,
                    default_schedule=group.default_schedule,
                    session=session,
                    build_candidate_forward=trial.build_candidate_forward,
                    plans=trial.plans,
                    output_tensor=trial.output_tensor,
                    produce_inputs=trial.produce_inputs,
                    holdout_producers=trial.holdout_producers,
                    validate_output=trial.validate_output,
                    reset_output=trial.reset_output,
                    coordinator=coordinator,
                    cache_policy=cache_policy,
                    cache_root=cache_root,
                    resident_bytes=trial.resident_bytes,
                    race_session=race_session,
                    signature_kind=trial.signature_kind,
                    numerics=trial.numerics,
                    workload=trial.workload,
                    benchmark_repetitions=trial.benchmark_repetitions,
                    owners=trial.owners,
                    rtol=trial.rtol,
                    atol=trial.atol,
                )
                for apply_schedule in group.appliers:
                    apply_schedule(str(chosen["implementation"]))
                report.append(
                    {
                        "geometry": group.key.to_geometry(),
                        "targets": len(group.appliers),
                        **chosen,
                    }
                )
        return report


def _session_schedule_registry(session, *, create: bool) -> SharedExpertScheduleTuning | None:
    if session is None:
        return None
    registry = getattr(session, "_shared_expert_schedule_tuning", None)
    if registry is not None:
        return registry
    if session in _FALLBACK_SESSION_REGISTRIES:
        return _FALLBACK_SESSION_REGISTRIES[session]
    if not create:
        return None
    registry = SharedExpertScheduleTuning()
    try:
        session._shared_expert_schedule_tuning = registry
    except (AttributeError, TypeError):
        _FALLBACK_SESSION_REGISTRIES[session] = registry
    return registry


def register_shared_expert_schedule_target(
    session,
    *,
    key: SharedExpertScheduleKey,
    default_schedule: str,
    make_trial: Callable[[], SharedExpertScheduleTrial],
    apply_schedule: Callable[[str], None],
) -> bool:
    """Register an MoE block for preparation-time overlap schedule racing when autotuning is enabled."""
    _validate_schedule_candidates(key, default_schedule, None)
    if not session_autotune_enabled(session):
        return False
    registry = _session_schedule_registry(session, create=True)
    registry.register(
        key=key,
        default_schedule=default_schedule,
        make_trial=make_trial,
        apply_schedule=apply_schedule,
    )
    return True


def has_shared_expert_schedule_targets(session) -> bool:
    """Return whether ``session`` has queued shared-expert overlap schedule races."""
    if not session_autotune_enabled(session):
        return False
    registry = _session_schedule_registry(session, create=False)
    return bool(registry)


def tune_shared_expert_schedules(
    session,
    *,
    coordinator=None,
    cache_policy: str = "cold",
    cache_root=None,
) -> list[dict[str, object]]:
    """Race and bind all registered shared-expert overlap schedules on ``session``."""
    registry = _session_schedule_registry(session, create=False)
    if registry is None or not registry:
        return []
    return registry.tune(
        session,
        coordinator=coordinator,
        cache_policy=cache_policy,
        cache_root=cache_root,
    )


def make_bf16_schedule_trial_buffers(
    rows: int,
    hidden: int,
    device: torch.device,
    *,
    seeds: tuple[int, ...] = (701, 702, 703),
    holdout_seeds: tuple[int, ...] = (704,),
    scale: float = 0.1,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    tuple[Callable[[], None], ...],
    tuple[Callable[[], None], ...],
    tuple[torch.Tensor, ...],
    int,
]:
    """Allocate deterministic BF16 trial input/output buffers and pattern producers."""
    source_buf = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    output_buf = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)

    def _pattern(seed: int) -> torch.Tensor:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        return (torch.randn((rows, hidden), generator=gen, dtype=torch.bfloat16) * scale).to(device)

    bench_patterns = tuple(_pattern(seed) for seed in seeds)
    holdout_patterns = tuple(_pattern(seed) for seed in holdout_seeds)
    bench_producers = tuple(partial(source_buf.copy_, pattern) for pattern in bench_patterns)
    holdout_producers = tuple(partial(source_buf.copy_, pattern) for pattern in holdout_patterns)
    owners = (source_buf, output_buf, *bench_patterns, *holdout_patterns)
    resident_bytes = sum(tensor.nbytes for tensor in owners)
    return source_buf, output_buf, bench_producers, holdout_producers, owners, resident_bytes
