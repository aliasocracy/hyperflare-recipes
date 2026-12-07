# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tensor-parallel target execution with complete accepted-state commits.

Ranks on one host reduce FP32 partial sums. Ranks on separate hosts reduce through RoCEnante,
which carries BF16: each rank rounds its partial sum to BF16 before the reduction.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import torch

from hyperflare_recipes.components.causal_convolution import PreparedCausalConvolution
from hyperflare_recipes.components.collectives import PreparedAllGather, PreparedChunkedAllReduce, _roce
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.rms_norm import PreparedTorchRMSNorm
from hyperflare_recipes.components.moe import PreparedRouter, PreparedRoutedExperts, RouterScratch
from hyperflare_recipes.components.row_shards import (
    PreparedRouteGather,
    RowShardCollectives,
    RowShards,
    row_sharding_fits,
)
from ignition.preparation.examples import declaration_tensor

from .attention import LayerCache, PreparedAttention
from .residual import PreparedResidualMix
from .vocabulary import PreparedLogits, embedding_rows, head_rows

SHARDED_PREFILL_ROWS = 2048


@dataclass(frozen=True)
class Scratch:
    logits: torch.Tensor
    local_logits: torch.Tensor
    tokens: int

    @classmethod
    def allocate(cls, config, shard, tokens, samples, device):
        first, last = shard.padded_partition(config.text.vocabulary, alignment=64)
        return cls(torch.zeros((samples, config.text.valid_vocabulary), dtype=torch.float32, device=device),
                   torch.zeros((samples, last - first), dtype=torch.float32, device=device), tokens)

    def rows(self, tokens, samples):
        return type(self)(self.logits[:samples], self.local_logits[:samples], tokens)


def reduction_dtype(runtime):
    """Element type of cross-rank hidden reductions: BF16 over RoCEnante, FP32 on one host."""
    return torch.bfloat16 if _roce(runtime) else torch.float32


@dataclass(frozen=True)
class ResidualState:
    blocks: tuple[torch.Tensor, ...]
    partial: torch.Tensor


class PreparedLayer(torch.nn.Module):
    def __init__(self, layer, weights, text, pool, metadata, reduction, reduction_dtype, *, mode, tokens,
                 session, workspace, name, examples=None, cache_layer=None, rows=None, route_gather=None):
        super().__init__()
        self.layer, self.weights, self.text, self.mode = layer, weights, text, mode
        self.reduction, self.reduction_dtype = reduction, reduction_dtype
        self.rows, self.route_gather = rows, route_gather
        cache_layer = layer if cache_layer is None else cache_layer
        attn_out_dtype = torch.bfloat16 if reduction is None else reduction_dtype
        self.attention = PreparedAttention(layer, weights.attention, text, LayerCache.of(pool, cache_layer), metadata,
            mode=mode, tokens=tokens, session=session, workspace=workspace, name=name + ".attention", examples=examples,
            output_dtype=attn_out_dtype,
            tuning_page_count=((int(pool.memory_capacity[0].item()) - 1) * pool.ring_row_pages + pool.geometry.ring // 128
                               if text.local(layer) else int(pool.memory_capacity[1].item())))
        device = weights.router.device
        def example(role, shape, dtype=torch.bfloat16):
            return declaration_tensor(examples, "inkling.mlp." + role, shape, dtype, device)
        local_tokens = tokens if rows is None else rows.shards.rows
        full_source = example("source", (tokens, text.hidden))
        local_source = full_source if rows is None else example("local_source", (local_tokens, text.hidden))
        logits = example("router_logits", (local_tokens, text.experts), torch.float32)
        self.router_dtype = weights.router.dtype
        self.router_projection = UnquantizedProjection(example("router_source", local_source.shape, self.router_dtype),
            weights.router, logits, session=session, name=name + ".router").functional(session=session)
        local_routes = RouterScratch.allocate(local_tokens, device, experts=text.experts, top_k=text.experts_per_token)
        full_routes = (local_routes if rows is None
                       else RouterScratch.allocate(tokens, device, experts=text.experts, top_k=text.experts_per_token))
        self.router = PreparedRouter(logits, local_routes, session=session, name=name + ".routing", score_func="sigmoid",
            renormalize=True, routed_scaling_factor=text.route_scale, correction_bias=weights.correction,
            num_valid_tokens=metadata.live_counts[:1]).functional(session=session)
        self.experts = self._build_experts(full_source, weights, full_routes, tokens=tokens, mode=mode,
            session=session, workspace=workspace, name=name, example=example)
        self.attention_convolution = PreparedCausalConvolution(weights.attention_convolution,
            pool.history(cache_layer, "attention_convolution"))
        self.mlp_convolution = PreparedCausalConvolution(weights.mlp_convolution, pool.history(cache_layer, "mlp_convolution"))
        blocks = (layer + text.residual_block - 1) // text.residual_block
        self.input_mix = (None if weights.attention_query is None else PreparedResidualMix(local_source,
            weights.attention_query, weights.input_norms, sources=blocks + 1, eps=text.eps,
            session=session, name=name + ".attention_input", examples=examples))
        self.input_norms = (() if self.input_mix is not None else tuple(PreparedTorchRMSNorm(local_source, norm,
            example(f"input_norm{index}", local_source.shape), eps=text.eps, session=session, name=f"{name}.input_norm{index}").functional(session=session)
            for index, norm in enumerate(weights.input_norms)))
        self.mlp_mix = PreparedResidualMix(local_source, weights.mlp_query, (weights.mlp_norm,),
            sources=blocks + (2 if layer % text.residual_block == 0 else 1), eps=text.eps,
            session=session, name=name + ".mlp_input", addend=layer % text.residual_block != 0, examples=examples)

    def _build_experts(self, source, weights, routes, *, tokens, mode, session, workspace, name, example):
        del tokens
        return PreparedRoutedExperts(source, weights.experts, routes.ids, routes.weights,
            example("partial", source.shape), session=session, name=name + ".experts",
            workspace=workspace, activation_mode="a4" if mode == "prefill" else "a16").functional(session=session)

    def _reduce_hidden(self, partial):
        if self.reduction is None:
            return partial if partial.dtype == torch.bfloat16 else partial.to(torch.bfloat16)
        reduced = self.reduction(partial if partial.dtype == self.reduction_dtype else partial.to(self.reduction_dtype))
        return reduced if reduced.dtype == torch.bfloat16 else reduced.to(torch.bfloat16)

    def forward(self, state, metadata, shard=None):
        t, m = self.text, metadata
        streams = (tuple(norm(state.partial) for norm in self.input_norms) if self.input_mix is None
                   else self.input_mix((*state.blocks, state.partial)))
        if self.rows is not None:
            streams = tuple(self.rows.gather(stream) for stream in streams)
            _, attention_partial, _ = self.attention.attend(streams, m)
            attention_ext, attention_tail = self.rows.reduce(
                attention_partial if attention_partial.dtype == self.reduction_dtype else attention_partial.to(self.reduction_dtype),
                shard,
            )
            attention_conv, attention_previous = self.attention_convolution(attention_ext, shard.convolution)
            attention = attention_conv[self.rows.shards.halo:]
            if self.layer % t.residual_block == 0:
                mlp_input = self.mlp_mix((*state.blocks, state.partial, attention))[0]
            else:
                mlp_input = self.mlp_mix((*state.blocks, state.partial), addend=attention)[0]
            routes = self.router(self.router_projection(mlp_input.to(self.router_dtype)),
                                 num_valid_tokens=shard.live_count)
            route_ids, route_weights = self.route_gather(routes.ids, routes.weights)
            expert_partial = self.experts(self.rows.gather(mlp_input), route_ids, route_weights)
            mlp_ext, mlp_tail = self.rows.reduce(
                expert_partial if expert_partial.dtype == self.reduction_dtype else expert_partial.to(self.reduction_dtype),
                shard,
            )
            mlp_conv, mlp_previous = self.mlp_convolution(mlp_ext, shard.convolution)
            mlp = mlp_conv[self.rows.shards.halo:]
            self.attention_convolution.commit(attention_previous, attention_tail, shard.tail)
            self.mlp_convolution.commit(mlp_previous, mlp_tail, shard.tail)
            if self.layer % t.residual_block == 0:
                state = ResidualState((*state.blocks, state.partial), (attention.float() + mlp.float()).to(torch.bfloat16))
            else:
                state = ResidualState(state.blocks, (state.partial.float() + attention.float() + mlp.float()).to(torch.bfloat16))
            return state, None

        _, attention_partial, attention_values = self.attention.attend(streams, m)
        attention_raw = self._reduce_hidden(attention_partial)
        fused_decode = self.mode == "decode" and attention_raw.shape[0] == m.state_rows.numel()
        if fused_decode:
            attention = self.attention_convolution.forward_and_commit(attention_raw, m)
            attention_previous = None
        else:
            attention, attention_previous = self.attention_convolution(attention_raw, m)
        if self.layer % t.residual_block == 0:
            mlp_input = self.mlp_mix((*state.blocks, state.partial, attention))[0]
        else:
            mlp_input = self.mlp_mix((*state.blocks, state.partial), addend=attention)[0]
        routes = self.router(self.router_projection(mlp_input.to(self.router_dtype)), num_valid_tokens=m.live_counts[:1])
        expert_partial = self.experts(mlp_input, routes.ids, routes.weights)
        mlp_raw = self._reduce_hidden(expert_partial)
        if self.layer % t.residual_block == 0:
            if fused_decode:
                next_partial = self.mlp_convolution.forward_and_commit(mlp_raw, m, addend0=attention)
                mlp_previous = None
            else:
                next_partial, mlp_previous = self.mlp_convolution(mlp_raw, m, addend0=attention)
            state = ResidualState((*state.blocks, state.partial), next_partial)
        else:
            if fused_decode:
                next_partial = self.mlp_convolution.forward_and_commit(mlp_raw, m, addend0=state.partial, addend1=attention)
                mlp_previous = None
            else:
                next_partial, mlp_previous = self.mlp_convolution(mlp_raw, m, addend0=state.partial, addend1=attention)
            state = ResidualState(state.blocks, next_partial)
        if not fused_decode and self.mode != "verify":
            self.attention_convolution.commit(attention_previous, attention_raw, m)
            self.mlp_convolution.commit(mlp_previous, mlp_raw, m)
        records = (attention_values, attention_previous, attention_raw, mlp_previous, mlp_raw)
        return state, records

    def commit(self, records, counts, metadata):
        values, attention_previous, attention_raw, mlp_previous, mlp_raw = records
        self.attention.commit(values, counts, metadata)
        self.attention_convolution.commit(attention_previous, attention_raw, metadata, counts=counts)
        self.mlp_convolution.commit(mlp_previous, mlp_raw, metadata, counts=counts)


class PreparedDecoder:
    def __init__(self, weights, tables, scratch, metadata, pool, *, mode, session, name, workspace,
                 runtime, vocabulary_runtime, coordinator, examples=None, vision_state=None,
                 vocabulary_parallel=False, compact_logits=False, sample=True, row_shard_prefill=False, **kwargs):
        del tables, kwargs
        if compact_logits and not vocabulary_parallel:
            raise ValueError("Inkling 2 compact_logits requires vocabulary_parallel=True")
        if not sample and mode != "prefill":
            raise ValueError("non-sampling decoders require prefill")
        self.weights, self.pool, self.mode, self.scratch = weights, pool, mode, scratch
        self.vision_state, self.vocabulary_parallel = vision_state, vocabulary_parallel
        self.compact_logits = bool(compact_logits)
        self.sample = bool(sample)
        self.need_output = self.sample or weights.draft is not None
        text, tokens, samples = weights.config.text, scratch.tokens, scratch.logits.shape[0]
        device = weights.embedding.device
        examples = {} if examples is None else examples
        def example(role, shape, dtype=torch.bfloat16):
            return declaration_tensor(examples, "inkling.decoder." + role, shape, dtype, device)
        # Traced forwards read this attribute, never the runtime, which compile workers see as a placeholder.
        self.reduction_dtype = reduction_dtype(runtime)
        partial = example("partial", (tokens, text.hidden), self.reduction_dtype)
        self.reduce = (None if runtime is None else PreparedChunkedAllReduce(partial,
            example("reduced", partial.shape, self.reduction_dtype),
            runtime=runtime, coordinator=coordinator, session=session, name=name + ".reduction").functional(session=session))
        rows = route_gather = None
        halo = text.convolution_width - 1
        if (mode == "prefill" and row_shard_prefill
                and row_sharding_fits(runtime, partial, halo=halo, minimum_rows=SHARDED_PREFILL_ROWS,
                                      requests=metadata.lengths.numel(), top_k=text.experts_per_token)):
            shards = RowShards.of(weights.rank, weights.world, tokens, device, halo=halo)
            collectives = dict(runtime=runtime, session=session, coordinator=coordinator, examples=examples)
            rows = RowShardCollectives(shards, text.hidden, requests=metadata.lengths.numel(),
                                       name=name + ".rows", **collectives)
            route_gather = PreparedRouteGather(shards, text.experts_per_token, name=name + ".route_gather", **collectives)
        self.rows = rows
        self.layers = [PreparedLayer(index, layer, text, pool, metadata, self.reduce, self.reduction_dtype, mode=mode, tokens=tokens,
            session=session, workspace=workspace, name=f"{name}.layer{index}", examples=examples,
            rows=rows, route_gather=route_gather)
            for index, layer in enumerate(weights.layers)]
        head_cols = head_rows(weights.head)
        if self.sample:
            logit_tokens = tokens if self.compact_logits else samples
            self.logits = PreparedLogits(weights.head, text, weights.rank, tokens=logit_tokens,
                                         session=session, name=name + ".logits", workspace=workspace, examples=examples)
            local = example("local_logits", (logit_tokens, head_cols), torch.float32)
            gathered = example("gathered_logits", (logit_tokens, head_cols * weights.world), torch.float32)
            self.gather = (None if vocabulary_runtime is None else PreparedAllGather(local.view(torch.bfloat16),
                gathered.view(torch.bfloat16), runtime=vocabulary_runtime, coordinator=coordinator, session=session,
                name=name + ".logit_gather").functional(session=session))
            self.head = SimpleNamespace(gather=SimpleNamespace(runtime=vocabulary_runtime))
        else:
            self.logits = self.gather = self.head = None
        self.first_token = torch.full((1,), weights.rank * weights.embedding.shape[0], dtype=torch.int64, device=device)
        self.auxiliary = (example("auxiliary", (tokens, len(weights.config.draft.taps), text.hidden))
                          if weights.draft is not None else None)
        self.local_logits = scratch.local_logits[:tokens] if self.compact_logits else scratch.local_logits
        embedded = example("embedded", (tokens, text.hidden))
        self.embedding_norm = PreparedTorchRMSNorm(embedded, weights.embedding_norm, example("normalized_embedding", embedded.shape),
            eps=text.eps, session=session, name=name + ".embedding_norm").functional(session=session)
        output_source = embedded if rows is None else example("output_source", (rows.shards.rows, text.hidden))
        self.output_mix = (
            PreparedResidualMix(output_source, weights.output_query, (weights.final_norm,),
                sources=(len(weights.layers) + text.residual_block - 1) // text.residual_block + 1,
                eps=text.eps, session=session, name=name + ".output_mix", examples=examples)
            if self.need_output else None
        )

    def release_outputs(self):
        self.scratch = self.local_logits = self.auxiliary = None

    def __call__(self, metadata):
        w, t, m = self.weights, self.weights.config.text, metadata
        embedded = embedding_rows(w.embedding, m.token_ids, self.first_token)
        if self.reduce is None:
            hidden = embedded
        else:
            hidden = self.reduce(embedded if embedded.dtype == self.reduction_dtype else embedded.to(self.reduction_dtype))
            if hidden.dtype != torch.bfloat16:
                hidden = hidden.to(torch.bfloat16)
        hidden = self.embedding_norm(hidden)
        if self.vision_state is not None and self.mode == "prefill":
            self.vision_state.inject(m, hidden)
        hidden = torch.where((m.positions >= 0)[:, None], hidden, 0)
        shard = None
        if self.rows is not None:
            shard = self.rows.shards.metadata(m)
            state = ResidualState((), hidden.index_select(0, self.rows.shards.own_rows))
        else:
            state = ResidualState((), hidden)
        records, taps = [], []
        for index, layer in enumerate(self.layers):
            if w.draft is not None and index in w.config.draft.taps:
                taps.append(state.partial if self.rows is None else self.rows.gather(state.partial))
            state, record = layer(state, m, shard)
            if self.mode == "verify":
                records.append(record)
            del record
        if not self.need_output:
            return None, None, None, tuple(records)
        normalized = self.output_mix((*state.blocks, state.partial))[0]
        if self.rows is not None:
            normalized = self.rows.gather(normalized)
        if w.draft is not None:
            taps.append(normalized)
        auxiliary = torch.stack(taps, dim=1) if taps else None
        if not self.sample:
            return None, None, auxiliary, tuple(records)
        if self.compact_logits:
            local = self.logits(normalized)
            return normalized, local, auxiliary, tuple(records)
        sampled_hidden = normalized[m.sample_indices]
        local = self.logits(sampled_hidden)
        if self.vocabulary_parallel:
            logits = local
        elif self.gather is None:
            logits = local[:, :t.valid_vocabulary].contiguous()
        else:
            logits = self.gather(local.view(torch.bfloat16)).view(torch.float32)[:, :t.valid_vocabulary].contiguous()
        return sampled_hidden, logits, auxiliary, tuple(records)

    def commit(self, counts, records, metadata):
        for layer, record in zip(self.layers, records, strict=True):
            layer.commit(record, counts, metadata)
