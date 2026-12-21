# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Heterogeneous latent ReLU-squared experts with full-width shared experts."""

import torch
from b12x.moe import fused_moe

from hyperflare_recipes.components.expert_overlap import (
    SHARED_EXPERT_SCHEDULE_SERIAL,
    ConcurrentSharedExpert,
    SharedExpertScheduleTrial,
    bind_shared_expert_schedule,
    child_plans_digest,
    default_shared_expert_schedule,
    make_bf16_schedule_trial_buffers,
    make_shared_expert_schedule_key,
    register_shared_expert_schedule_target,
    schedule_launch_order,
    session_autotune_enabled,
    weight_format_signature,
)
from hyperflare_recipes.components.linear import UnquantizedProjection, prepare_projection
from hyperflare_recipes.components.mlp import PreparedUngatedMLP
from hyperflare_recipes.components.moe import PreparedRouter, PreparedRoutedExperts, RouterScratch
from hyperflare_recipes.components.collectives import PreparedAllReduce
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.examples import declaration_tensor


_FUSED_UP_ADD_MIN_TOKENS = 128


@torch.library.custom_op("flare::bf16_addmm_inplace", mutates_args=("accumulator",))
def _bf16_addmm_inplace(accumulator: torch.Tensor, source: torch.Tensor, weight_t: torch.Tensor) -> None:
    torch.addmm(accumulator, source, weight_t, out=accumulator)


@_bf16_addmm_inplace.register_fake
def _fake_bf16_addmm_inplace(accumulator, source, weight_t):
    pass


def _is_dense_nrv2_g128(weight) -> bool:
    return getattr(weight, "codec", None) == "nrv2" and getattr(weight, "group_size", 128) == 128


class PreparedLatentMoE:
    def __init__(self, weights, source, config, index, *, session, name, workspace,
                 shard=None, runtime=None, coordinator=None, num_valid_tokens=None, examples=None,
                 return_pair=False):
        c, tokens = config.text, source.shape[0]
        self.return_pair = bool(return_pair)
        block = config.block_config(index)

        def empty(role, width, dtype=torch.bfloat16):
            return declaration_tensor(examples, "nemotron.target.moe." + role, (tokens, width), dtype, source.device)

        logits = empty("logits", block["n_routed_experts"], torch.float32)
        routes = RouterScratch.allocate(tokens, source.device, experts=block["n_routed_experts"],
            top_k=block["num_experts_per_tok"])
        self.router_projection = UnquantizedProjection(source, weights["router"], logits,
            session=session, name=name + ".router_logits")
        self.router = PreparedRouter(logits, routes, score_func="sigmoid", correction_bias=weights["correction"],
            renormalize=True, routed_scaling_factor=c["routed_scaling_factor"],
            num_valid_tokens=num_valid_tokens, session=session, name=name + ".route")
        latent, expert_output, output = (empty("latent", c["moe_latent_size"]),
            empty("expert_output", c["moe_latent_size"]), empty("routed_output", config.hidden))
        self.down = prepare_projection(source, weights["latent_down"], latent,
            session=session, name=name + ".latent_down", activation_mode="auto", workspace=workspace)
        experts_plan = weights["experts"].plan
        cutoff = experts_plan.activation.a16_max_tokens
        expert_activation_mode = ("a16" if tokens <= cutoff else "a4") if cutoff > 0 else None
        effective_mode = expert_activation_mode or experts_plan.activation.mode.value
        expert_routing = (
            fused_moe.RoutingSpec(deterministic_output=True)
            if (getattr(experts_plan.source, "format", None) is not None
                and experts_plan.source.format.value == "nrv2"
                and effective_mode == "a4"
                and tokens >= 8)
            else None
        )
        self.experts = PreparedRoutedExperts(latent, weights["experts"], routes.ids, routes.weights, expert_output,
            session=session, name=name + ".experts", workspace=workspace,
            routing=expert_routing, activation_mode=expert_activation_mode)
        self.reduce = None if runtime is None else PreparedAllReduce(
            output, empty("reduced", config.hidden), runtime=runtime, coordinator=coordinator,
            session=session, name=name + ".reduce", has_addend=True)
        shared_width = config.local_shared_intermediate(shard)
        shared_nrv2 = _is_dense_nrv2_g128(weights["shared_up"]) and _is_dense_nrv2_g128(weights["shared_down"])
        shared_up_scale = weights.get("shared_up_activation_scale")
        shared_down_scale = weights.get("shared_down_activation_scale")
        # Dense NRV2 G128 uses A4 (NVFP4 activations) for prefill chunks only when calibrated
        # activation scales (or synthetic mock scales) are present; uncalibrated dense NRV2
        # projections stay on A16 ("auto") for decode and prefill.
        shared_quantized = (
            shared_nrv2
            and tokens >= 128
            and shared_up_scale is not None
            and shared_down_scale is not None
        )
        shared_mode = "quantized" if shared_quantized else "auto"
        self.shared = PreparedUngatedMLP(source, weights["shared_up"], weights["shared_down"],
            empty("shared_projected", shared_width), empty("shared_intermediate", shared_width),
            empty("shared_output", config.hidden), activation="relu2",
            session=session, name=name + ".shared", workspace=workspace,
            activation_mode=shared_mode,
            up_activation_scale=shared_up_scale if shared_quantized else None,
            down_activation_scale=shared_down_scale if shared_quantized else None)
        self._tokens = int(tokens)
        self._hidden = int(config.hidden)
        self._device = source.device
        self._has_num_valid_tokens = num_valid_tokens is not None
        self._overlap_owner = None
        self.concurrent_shared = None
        self.shared_expert_schedule = SHARED_EXPERT_SCHEDULE_SERIAL
        self.fuse_up_add = (
            tokens >= _FUSED_UP_ADD_MIN_TOKENS
            and isinstance(weights["latent_up"], torch.Tensor)
            and weights["latent_up"].dtype == torch.bfloat16
            and (self.reduce is None or not self.reduce.fused_addend)
        )
        if self.fuse_up_add:
            self.up = None
            self.up_weight = weights["latent_up"]
            record_numeric_tensor(self.up_weight)
        else:
            self.up = prepare_projection(expert_output, weights["latent_up"], output,
                session=session, name=name + ".latent_up", activation_mode="auto", workspace=workspace)
            self.up_weight = None
            is_sm121 = (
                source.device.type == "cuda"
                and torch.cuda.get_device_capability(source.device) == (12, 1)
            )
            overlap_max_tokens = 16 if is_sm121 else 64
            autotune_overlap = session_autotune_enabled(session)
            overlap_eligible = (
                isinstance(workspace, ScratchArena)
                and workspace.overlap
                and (tokens <= 64 if autotune_overlap else tokens <= overlap_max_tokens)
            )
            if overlap_eligible:
                default_schedule = default_shared_expert_schedule(
                    overlap=tokens <= overlap_max_tokens,
                    defer_launch=1 < tokens <= 8,
                )
                self._overlap_owner = ConcurrentSharedExpert(self.shared,
                    parallel_plans=(self.router_projection.plan, self.router.plan, self.down.plan,
                                    self.experts.plan, self.up.plan),
                    session=session, workspace=workspace, defer_launch=1 < tokens <= 8)
                bind_shared_expert_schedule(
                    self, default_schedule, release_unused_owner=not autotune_overlap
                )
                if autotune_overlap:
                    schedule_key = make_shared_expert_schedule_key(
                        hidden=self._hidden,
                        sh_intermediate=int(shared_width),
                        routed_signature={
                            "recipe": "nemotron_h",
                            "cls": "PreparedLatentMoE",
                            "num_experts": int(block["n_routed_experts"]),
                            "top_k": int(block["num_experts_per_tok"]),
                            "moe_intermediate_size": int(block.get("moe_intermediate_size", 0)),
                            "latent_size": int(c["moe_latent_size"]),
                            "expert_activation_mode": str(effective_mode),
                            "expert_deterministic_output": expert_routing is not None,
                            "shared_activation_mode": str(shared_mode),
                            "world_size": 1 if shard is None else int(shard.world_size),
                            "has_num_valid_tokens": num_valid_tokens is not None,
                            "return_pair": self.return_pair,
                            "has_reduce": self.reduce is not None,
                            "reduce_fused_addend": bool(getattr(self.reduce, "fused_addend", False)),
                            "shared_supports_residual": bool(getattr(self.shared, "supports_residual", False)),
                            "experts_format": weight_format_signature(weights["experts"]),
                            "latent_down_format": weight_format_signature(weights["latent_down"]),
                            "latent_up_format": weight_format_signature(weights["latent_up"]),
                            "shared_up_format": weight_format_signature(weights["shared_up"]),
                            "shared_down_format": weight_format_signature(weights["shared_down"]),
                            "router_dtype": str(weights["router"].dtype),
                        },
                        rows=self._tokens,
                        device=source.device,
                    )
                    register_shared_expert_schedule_target(
                        session,
                        key=schedule_key,
                        default_schedule=default_schedule,
                        make_trial=self._build_schedule_trial,
                        apply_schedule=self.apply_shared_expert_schedule,
                        plan_signature=lambda: child_plans_digest(self._schedule_plans()),
                    )

    def functional(self, *, session):
        self.router_projection = self.router_projection.functional(session=session)
        self.router.functional(session=session)
        self.down.functional(session=session)
        self.experts.functional(session=session)
        if self.up is not None:
            self.up.functional(session=session)
        self.shared.functional(session=session)
        if self._overlap_owner is not None:
            self._overlap_owner.functional(session=session)
        elif self.concurrent_shared is not None:
            self.concurrent_shared.functional(session=session)
        if self.reduce is not None:
            self.reduce.functional(session=session)
        return self

    def __call__(self, source, metadata, *, live_tokens=None):
        pending = self.concurrent_shared.start(source) if self.concurrent_shared is not None else None
        logits = self.router_projection(source)
        routes = self.router(logits, num_valid_tokens=metadata.live_counts[:1] if live_tokens is None else live_tokens)
        latent = self.down(source)
        expert_output = self.experts(latent, routes.ids, routes.weights)
        if self.fuse_up_add:
            shared = self.shared(source)
            _bf16_addmm_inplace(shared, expert_output, self.up_weight.t())
            return shared if self.reduce is None else self.reduce(shared)
        routed = self.up(expert_output)
        shared = (self.shared(source) if self.concurrent_shared is None
                  else self.concurrent_shared.finish(pending, routed))
        if self.reduce is None:
            return (routed, shared) if self.return_pair else (routed + shared)
        return self.reduce(routed, addend=shared)

    def apply_shared_expert_schedule(self, schedule: str) -> None:
        """Bind the selected shared-expert schedule before forward compilation."""
        bind_shared_expert_schedule(self, schedule)

    def _run_schedule(self, source, *, schedule: str, live_tokens: torch.Tensor | None = None):
        overlap = None if schedule == SHARED_EXPERT_SCHEDULE_SERIAL else self._overlap_owner
        launch_order = None if overlap is None else schedule_launch_order(schedule)
        pending = None if overlap is None else overlap.start(source, launch_order=launch_order)
        logits = self.router_projection(source)
        routes = (
            self.router(logits, num_valid_tokens=live_tokens)
            if self._has_num_valid_tokens
            else self.router(logits)
        )
        latent = self.down(source)
        expert_output = self.experts(latent, routes.ids, routes.weights)
        routed = self.up(expert_output)
        shared = (
            self.shared(source)
            if pending is None
            else overlap.finish(pending, routed, launch_order=launch_order)
        )
        return routed + shared

    def _schedule_plans(self) -> tuple[tuple[str, object], ...]:
        plans = [
            ("router_projection", self.router_projection.plan),
            ("router", self.router.plan),
            ("down", self.down.plan),
            ("experts", self.experts.plan),
            ("up", self.up.plan),
            ("shared_up", self.shared.up_projection.plan),
            ("shared_down", self.shared.down_projection.plan),
        ]
        act_plan = getattr(self.shared, "activation_plan", None)
        if act_plan is not None:
            plans.append(("shared_act", act_plan))
        act_quant = getattr(self.shared.down_projection, "act_plan", None)
        if act_quant is not None:
            plans.append(("shared_act_quant", act_quant))
        return tuple(plans)

    def _build_schedule_trial(self) -> SharedExpertScheduleTrial:
        source_buf, output_buf, bench_producers, holdout_producers, owners, resident_bytes = (
            make_bf16_schedule_trial_buffers(self._tokens, self._hidden, self._device)
        )
        live_counts = (
            torch.tensor([self._tokens], dtype=torch.int32, device=self._device)
            if self._has_num_valid_tokens
            else None
        )
        trial_owners = (*owners, live_counts) if live_counts is not None else owners
        plans = self._schedule_plans()

        def build_candidate_forward(schedule: str):
            return _LatentMoEScheduleForward(self, source_buf, output_buf, live_counts, schedule)

        return SharedExpertScheduleTrial(
            build_candidate_forward=build_candidate_forward,
            plans=plans,
            output_tensor=output_buf,
            produce_inputs=bench_producers,
            holdout_producers=holdout_producers,
            resident_bytes=resident_bytes + (0 if live_counts is None else live_counts.nbytes),
            owners=trial_owners,
        )


class _LatentMoEScheduleForward:
    """Picklable local MoE trial forward for ``PreparedLatentMoE`` composition-race compilation.

    Benchmarks the local routed + shared MoE block under the shard geometry without
    cross-rank ``self.reduce`` collectives; both ``serial`` and overlapped schedules run the
    same ``routed + shared`` epilogue so selection has no residual-fusion bias.
    """

    def __init__(self, moe: PreparedLatentMoE, source_buf: torch.Tensor, output_buf: torch.Tensor,
                 live_counts: torch.Tensor | None, schedule: str) -> None:
        self.moe = moe
        self.source_buf = source_buf
        self.output_buf = output_buf
        self.live_counts = live_counts
        self.schedule = schedule

    def __call__(self) -> None:
        self.output_buf.copy_(
            self.moe._run_schedule(
                self.source_buf,
                schedule=self.schedule,
                live_tokens=self.live_counts,
            )
        )
