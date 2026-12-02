# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-TP Ergo feed-forward layers: dense ReLU² MLP and routed + shared ReLU² MoE."""

from __future__ import annotations

import torch

from hyperflare_recipes.components.collectives import PreparedChunkedAllReduce
from hyperflare_recipes.components.expert_overlap import ConcurrentSharedExpert
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.mlp import PreparedUngatedMLP
from hyperflare_recipes.components.moe import PreparedRoutedExperts, PreparedRouter, RouterScratch
from hyperflare_recipes.components.route_finalizer import PreparedPerExpertRouteFinalizer
from ignition.preparation.examples import declaration_tensor


class PreparedDenseMLP(torch.nn.Module):
    """Layer-0 TP-sharded ungated ReLU² dense MLP."""

    def __init__(
        self,
        weights,
        config,
        shard,
        source: torch.Tensor,
        *,
        runtime,
        coordinator,
        session,
        name: str,
        workspace,
        examples,
    ):
        super().__init__()
        tokens, device = source.shape[0], source.device
        first, last = shard.partition(config.first_dense_intermediate_size, alignment=64)
        local_inter = last - first

        def example(role, shape, dtype=torch.bfloat16):
            return declaration_tensor(examples, "ergo.dense." + role, shape, dtype, device)

        projected_ex = example("projected", (tokens, local_inter))
        intermediate_ex = example("intermediate", (tokens, local_inter))
        partial_ex = example("partial", (tokens, config.hidden))
        reduced_ex = example("reduced", (tokens, config.hidden))

        self.mlp = PreparedUngatedMLP(
            source,
            weights.up,
            weights.down,
            projected_ex,
            intermediate_ex,
            partial_ex,
            activation="relu2",
            session=session,
            name=name + ".mlp",
            workspace=workspace,
        ).functional(session=session)
        self.reduce = PreparedChunkedAllReduce(
            partial_ex,
            reduced_ex,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".reduce",
        ).functional(session=session)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.reduce(self.mlp(hidden))


class PreparedMoE(torch.nn.Module):
    """Pure-TP Ergo MoE: sigmoid router, raw-route experts, route AllReduce, per-expert RMSNorm, and shared expert."""

    def __init__(
        self,
        weights,
        config,
        shard,
        source: torch.Tensor,
        metadata,
        *,
        runtime,
        route_runtime,
        coordinator,
        session,
        name: str,
        workspace,
        examples,
        overlap: bool = True,
    ):
        super().__init__()
        tokens, device = source.shape[0], source.device
        hidden = config.hidden
        top_k = config.top_k
        num_experts = config.num_experts
        shared_first, shared_last = shard.partition(config.shared_intermediate_size, alignment=64)
        local_shared = shared_last - shared_first

        def example(role, shape, dtype=torch.bfloat16):
            return declaration_tensor(examples, "ergo.moe." + role, shape, dtype, device)

        router_logits_ex = example("router_logits", (tokens, num_experts), torch.float32)
        routes_scratch = RouterScratch.allocate(tokens, device, experts=num_experts, top_k=top_k)
        raw_routes_ex = example("raw_routes", (tokens, top_k, hidden))
        reduced_routes_ex = example("reduced_routes", (tokens, top_k, hidden))
        routed_out_ex = example("routed_out", (tokens, hidden))

        self.router_proj = UnquantizedProjection(
            source,
            weights.router,
            router_logits_ex,
            session=session,
            name=name + ".router",
        ).functional(session=session)
        self.router = PreparedRouter(
            router_logits_ex,
            routes_scratch,
            session=session,
            name=name + ".routing",
            score_func="sigmoid",
            renormalize=True,
            routed_scaling_factor=config.routed_scaling_factor,
            correction_bias=weights.router_bias,
            num_valid_tokens=metadata.live_counts[:1],
        ).functional(session=session)
        self.experts = PreparedRoutedExperts(
            source,
            weights.experts,
            routes_scratch.ids,
            routes_scratch.weights,
            raw_routes_ex,
            session=session,
            name=name + ".experts",
            workspace=workspace,
            router_plan=self.router.plan,
        ).functional(session=session)

        route_width = top_k * hidden
        self.route_reduce = PreparedChunkedAllReduce(
            raw_routes_ex.view(tokens, route_width),
            reduced_routes_ex.view(tokens, route_width),
            runtime=route_runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".route_reduce",
        ).functional(session=session)
        self.finalize = PreparedPerExpertRouteFinalizer(
            reduced_routes_ex,
            weights.expert_output_norm,
            routes_scratch.weights,
            routes_scratch.ids,
            metadata.live_counts[:1],
            routed_out_ex,
            eps=config.eps,
            num_experts=num_experts,
        ).functional()

        shared_up_ex = example("shared_up", (tokens, local_shared))
        shared_act_ex = example("shared_act", (tokens, local_shared))
        shared_partial_ex = example("shared_partial", (tokens, hidden))
        shared_reduced_ex = example("shared_reduced", (tokens, hidden))
        shared_mlp = PreparedUngatedMLP(
            source,
            weights.shared_up,
            weights.shared_down,
            shared_up_ex,
            shared_act_ex,
            shared_partial_ex,
            activation="relu2",
            session=session,
            name=name + ".shared",
            workspace=workspace,
        )
        if overlap:
            self.shared_overlap = ConcurrentSharedExpert(
                shared_mlp,
                parallel_plans=(self.router_proj.plan, self.experts.plan),
                session=session,
                workspace=workspace,
            ).functional(session=session)
            self.shared_mlp = None
        else:
            self.shared_overlap = None
            self.shared_mlp = shared_mlp.functional(session=session)

        self.shared_reduce = PreparedChunkedAllReduce(
            shared_partial_ex,
            shared_reduced_ex,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".shared_reduce",
        ).functional(session=session)

        self.tokens = tokens
        self.top_k = top_k
        self.hidden = hidden

    def forward(self, hidden: torch.Tensor, metadata) -> tuple[torch.Tensor, torch.Tensor]:
        pending_shared = self.shared_overlap.start(hidden) if self.shared_overlap is not None else None
        router_logits = self.router_proj(hidden)
        routes = self.router(router_logits, num_valid_tokens=metadata.live_counts[:1])
        partial_routes = self.experts(hidden, routes.ids, routes.weights)
        if pending_shared is not None:
            shared_partial = self.shared_overlap.finish(pending_shared, partial_routes)
        else:
            shared_partial = self.shared_mlp(hidden)
        reduced_routes = self.route_reduce(partial_routes.view(self.tokens, self.top_k * self.hidden)).view(
            self.tokens, self.top_k, self.hidden
        )
        routed = self.finalize.run(reduced_routes, routes.weights, routes.ids, metadata.live_counts[:1])
        shared = self.shared_reduce(shared_partial)
        return routed, shared
