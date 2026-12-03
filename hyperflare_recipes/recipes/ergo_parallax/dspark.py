# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Captured Ergo-dspark context projections, 5-layer Qwen3 block drafts, Markov, and confidence heads."""

from dataclasses import dataclass
from functools import partial

import torch

from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.ergo_qk_norm_rope import (
    dspark_context_kv_norm_rope_write_5l,
    dspark_qk_norm_neox_rope,
    dspark_rms_norm,
)
from hyperflare_recipes.components.ergo_window_stage import stage_paged_tail_kv
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor
from hyperflare_recipes.components.linear import UnquantizedProjection, prepare_projection
from hyperflare_recipes.components.markov_sampling import (
    PreparedRowScaledFP8MarkovProjection,
    RowScaledFP8MarkovWeight,
)
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.paged_attention import PreparedPagedAttention, PreparedPagedKVWriter
from hyperflare_recipes.components.speculation import SpeculativeRngState
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection

from .config import PAGE_TOKENS
from .decoder import PreparedErgoDecoder


def _stage_paged_tail(history: torch.Tensor, values: torch.Tensor, metadata, pages: int) -> torch.Tensor:
    """Copy the committed trailing partial page and draft block rows into private FP8 tail pages."""
    m = metadata
    rows, page_tokens = m.starts.numel(), history.shape[1]
    offsets = torch.arange(pages * page_tokens, device=values.device)[None]
    prefix = m.starts.remainder(page_tokens)[:, None]
    columns = (m.starts // page_tokens).clamp(max=m.page_table.shape[1] - 1)
    requests = torch.arange(rows, device=values.device)
    source_pages = m.page_table[requests, columns].long().clamp_min(0)
    previous = history[source_pages[:, None], offsets.remainder(page_tokens)].to(values.dtype)
    indices = (m.query_start_loc[:-1, None] + offsets - prefix).clamp(0, values.shape[0] - 1)
    current = values[indices]
    valid = (m.lengths[:, None] > 0) & (offsets < prefix + m.lengths[:, None])
    staged = torch.where(
        valid[:, :, None, None],
        torch.where((offsets < prefix)[:, :, None, None], previous, current),
        0,
    )
    if history.dtype == torch.float8_e4m3fn:
        staged = staged.clamp(-448, 448)
    return staged.to(history.dtype).view(rows * pages, page_tokens, *values.shape[1:])


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    f32 = x.float()
    return (f32 * torch.rsqrt(f32.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float()).to(x.dtype)


def _neox_rotary(values: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """Apply Qwen3/NeoX half-split RoPE in FP32 and cast back to BF16."""
    angles = positions.clamp_min(0).float()[:, None] * inv_freq[None, :]
    cos = torch.cos(angles)[:, None, :]
    sin = torch.sin(angles)[:, None, :]
    f32 = values.float()
    left, right = f32.chunk(2, dim=-1)
    r0 = left * cos - right * sin
    r1 = right * cos + left * sin
    return torch.cat((r0, r1), dim=-1).to(values.dtype)


def _inverse_frequencies(head_dim: int, theta: float, device: torch.device) -> torch.Tensor:
    return 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))


class PreparedErgoContext:
    """Project accepted target auxiliary features once into all 5 Ergo-dspark draft layers' KV windows."""

    def __init__(self, weights, auxiliary: torch.Tensor, metadata, pool, *, session, name: str, workspace):
        self.weights = weights
        self.config = weights.config.draft
        a = self.config.attention
        self.window = a.window
        self.eps = self.config.rms_norm_eps
        tokens, device = auxiliary.shape[0], auxiliary.device
        _, kv_heads = a.local(weights.shard)
        self.kv_heads = kv_heads
        self.head_dim = a.head_dim
        self.inv_freq = _inverse_frequencies(a.head_dim, a.theta, device)

        context_kv_rows = (
            weights.draft.context_kv.shape[0]
            if isinstance(weights.draft.context_kv, torch.Tensor)
            else weights.draft.context_kv.out_features
        )
        kv_ex = torch.zeros((tokens, context_kv_rows), dtype=torch.bfloat16, device=device)
        key_ex = torch.zeros((tokens, kv_heads, a.head_dim), dtype=torch.bfloat16, device=device)
        val_ex = torch.zeros((tokens, kv_heads, a.head_dim), dtype=torch.bfloat16, device=device)
        slots_ex = torch.full((tokens,), -1, dtype=torch.int64, device=device)

        self.project_kv = prepare_projection(
            auxiliary,
            weights.draft.context_kv,
            kv_ex,
            session=session,
            name=f"{name}.kv",
            workspace=workspace,
            activation_mode="auto",
        ).functional(session=session)
        self.fused_5l = self.config.layers == 5
        if self.fused_5l:
            self.key_norms = persistent_copy(
                torch.stack([lw.key_norm for lw in weights.draft.layers], dim=0).contiguous()
            )
            record_numeric_tensor(self.key_norms)
            self.k_caches = tuple(pool.draft_cache(idx, "key") for idx in range(self.config.layers))
            self.v_caches = tuple(pool.draft_cache(idx, "value") for idx in range(self.config.layers))
            self.writers = ()
        else:
            self.key_norms = None
            self.k_caches = ()
            self.v_caches = ()
            self.writers = tuple(
                PreparedPagedKVWriter(
                    key_ex,
                    val_ex,
                    pool.draft_cache(idx, "key"),
                    pool.draft_cache(idx, "value"),
                    slots_ex,
                    session=session,
                    name=f"{name}.{idx}.write",
                ).functional()
                for idx in range(self.config.layers)
            )

    def functional(self):
        return self

    def __call__(self, auxiliary: torch.Tensor, counts: torch.Tensor, metadata) -> None:
        offset = metadata.positions - metadata.starts[metadata.requests]
        count = counts[metadata.requests]
        columns = metadata.positions.clamp_min(0) // PAGE_TOKENS
        rows = torch.arange(metadata.positions.numel(), device=metadata.positions.device)
        pages = metadata.token_page_table[rows, columns.clamp(max=metadata.token_page_table.shape[1] - 1)]
        live = (
            (metadata.positions >= 0)
            & (offset >= 0)
            & (offset < count)
            & (pages >= 0)
            & (columns < metadata.token_page_table.shape[1])
        )
        slots = torch.where(live, pages.long() * PAGE_TOKENS + metadata.positions.remainder(PAGE_TOKENS), -1)
        projected = dspark_rms_norm(auxiliary, self.weights.draft.hidden_norm, self.eps)
        kv = self.project_kv(projected)
        if self.fused_5l:
            dspark_context_kv_norm_rope_write_5l(
                kv,
                key_norms=self.key_norms,
                inv_freq=self.inv_freq,
                positions=metadata.positions,
                slots=slots,
                k_caches=self.k_caches,
                v_caches=self.v_caches,
                num_kv_heads=self.kv_heads,
                head_dim=self.head_dim,
                eps=self.eps,
            )
            return
        width = self.kv_heads * self.head_dim
        chunks = kv.view(kv.shape[0], len(self.writers), 2 * width)
        for idx, (layer_w, writer) in enumerate(zip(self.weights.draft.layers, self.writers, strict=True)):
            raw_k = chunks[:, idx, :width].view(-1, self.kv_heads, self.head_dim)
            raw_v = chunks[:, idx, width:].view(-1, self.kv_heads, self.head_dim).contiguous()
            norm_k = _rms_norm(raw_k, layer_w.key_norm, self.eps)
            rot_k = _neox_rotary(norm_k, metadata.positions, self.inv_freq)
            writer(rot_k, raw_v, slots)


@dataclass(frozen=True)
class DraftScratch:
    """Example and sizing tensors for the 5-layer Ergo-dspark draft decoder."""

    embedding_f32: torch.Tensor
    embedding: torch.Tensor
    qkv: torch.Tensor
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    attended: torch.Tensor
    output: torch.Tensor
    mlp: MLPScratch
    hidden: torch.Tensor
    local_logits: torch.Tensor
    logits: torch.Tensor

    @classmethod
    def allocate(cls, config, shard, tokens: int, device: torch.device):
        a = config.attention
        heads, kv_heads = a.local(shard)

        def zeros(*shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device=device)

        hidden = config.hidden_size
        local_logits = zeros(tokens, config.vocab_size // shard.world_size)
        logits = local_logits if shard.world_size == 1 else zeros(tokens, config.vocab_size)
        return cls(
            embedding_f32=zeros(tokens, hidden, dtype=torch.float32),
            embedding=zeros(tokens, hidden),
            qkv=zeros(tokens, (heads + 2 * kv_heads) * a.head_dim),
            query=zeros(tokens, heads, a.head_dim),
            key=zeros(tokens, kv_heads, a.head_dim),
            value=zeros(tokens, kv_heads, a.head_dim),
            attended=zeros(tokens, heads, a.head_dim),
            output=zeros(tokens, hidden),
            mlp=MLPScratch.allocate(tokens, hidden, config.intermediate_size // shard.world_size, device),
            hidden=zeros(tokens, hidden),
            local_logits=local_logits,
            logits=logits,
        )

    def rows(self, tokens: int, samples: int) -> "DraftScratch":
        if samples != tokens:
            raise ValueError("Ergo-dspark projects every block position")
        return type(self)(
            *(
                self.mlp.rows(tokens) if field == "mlp" else getattr(self, field)[:tokens]
                for field in self.__dataclass_fields__
            )
        )


class _DraftAttention:
    def __init__(self, index: int, weights, config, shard, scratch: DraftScratch, metadata, pool, *, session, name: str, workspace):
        a = config.attention
        self.weights = weights
        self.eps = config.rms_norm_eps
        self.heads, self.kv_heads = a.local(shard)
        self.head_dim = a.head_dim
        self.window = a.window
        self.inv_freq = _inverse_frequencies(a.head_dim, a.theta, scratch.embedding.device)
        self.key_cache = pool.draft_cache(index, "key")
        self.value_cache = pool.draft_cache(index, "value")

        rows = metadata.lengths.numel()
        self.tail_pages = (PAGE_TOKENS - 1 + config.block_size + PAGE_TOKENS - 1) // PAGE_TOKENS
        tail_shape = (rows * self.tail_pages, PAGE_TOKENS, self.kv_heads, a.head_dim)
        tail_key_ex = torch.empty(tail_shape, dtype=self.key_cache.dtype, device=self.key_cache.device)
        tail_val_ex = torch.empty(tail_shape, dtype=self.value_cache.dtype, device=self.value_cache.device)
        lengths_ex = torch.zeros_like(metadata.lengths)

        self.qkv = prepare_projection(
            scratch.embedding,
            weights.qkv,
            scratch.qkv,
            session=session,
            name=f"{name}.qkv",
            workspace=workspace,
            activation_mode="auto",
        ).functional(session=session)
        self.attention = PreparedPagedAttention(
            scratch.query,
            self.key_cache,
            self.value_cache,
            metadata.page_table,
            lengths_ex,
            metadata.query_start_loc,
            scratch.attended,
            mode="verify",
            width=config.block_size,
            window=a.window - 1,
            causal=True,
            tuning_page_count=int(pool.memory_capacity[1].item()),
            session=session,
            workspace=workspace,
            name=f"{name}.attention",
            caller_owned_placeholders=True,
            tail_key=tail_key_ex,
            tail_value=tail_val_ex,
        ).functional(
            session=session,
            k_cache=self.key_cache,
            v_cache=self.value_cache,
            page_table=None,
            cache_seqlens=None,
            cu_seqlens_q=None,
            tail_key=None,
            tail_value=None,
        )
        self.output = prepare_projection(
            scratch.attended.flatten(1),
            weights.output,
            scratch.output,
            session=session,
            name=f"{name}.output",
            workspace=workspace,
            activation_mode="auto",
        ).functional(session=session)

    def __call__(self, hidden_states: torch.Tensor, metadata) -> torch.Tensor:
        qkv = self.qkv(hidden_states)
        q, k, v = dspark_qk_norm_neox_rope(
            qkv,
            q_weight=self.weights.query_norm,
            k_weight=self.weights.key_norm,
            inv_freq=self.inv_freq,
            positions=metadata.positions,
            num_q_heads=self.heads,
            num_kv_heads=self.kv_heads,
            eps=self.eps,
        )

        tail_k, tail_v = stage_paged_tail_kv(self.key_cache, self.value_cache, k, v, metadata, self.tail_pages)
        lengths = torch.where(metadata.lengths > 0, metadata.starts.int() + metadata.lengths, 0)
        attended = self.attention(
            q,
            page_table=metadata.page_table,
            cache_seqlens=lengths,
            cu_seqlens_q=metadata.query_start_loc,
            tail_key=tail_k,
            tail_value=tail_v,
        )
        return self.output(attended.flatten(1))


class PreparedErgoDraft:
    """5-layer Qwen3-style block draft sharing Ergo's embeddings and vocabulary head."""

    def __init__(
        self,
        weights,
        scratch: DraftScratch,
        metadata,
        pool,
        *,
        runtime=None,
        vocabulary_runtime=None,
        coordinator=None,
        session,
        name: str,
        workspace,
    ):
        del runtime
        self.weights = weights
        self.config = weights.config.draft
        self.eps = self.config.rms_norm_eps
        self.head_hidden_shape = tuple(scratch.hidden.shape)
        self.logit_shape, self.logit_dtype = tuple(scratch.logits.shape), scratch.logits.dtype
        self.local_logit_shape, self.local_logit_dtype = tuple(scratch.local_logits.shape), scratch.local_logits.dtype

        self.embedding = PreparedEmbedding(
            weights.embedding,
            metadata.token_ids,
            scratch.embedding,
            num_rows=metadata.live_counts[:1],
            session=session,
            name=f"{name}.embedding",
        ).functional(session=session, dynamic_inputs=True)

        self.layers = []
        for idx, lw in enumerate(weights.draft.layers):
            attn = _DraftAttention(
                idx, lw, self.config, weights.shard, scratch, metadata, pool,
                session=session, name=f"{name}.layer{idx}.attention", workspace=workspace,
            )
            mlp = PreparedMLP(
                scratch.embedding, lw.mlp, scratch.mlp.gate_up, scratch.mlp.intermediate, scratch.mlp.output,
                session=session, workspace=workspace, name=f"{name}.layer{idx}.mlp",
            ).functional(session=session)
            self.layers.append((lw, attn, mlp))

        self.head = PreparedVocabularyProjection(
            scratch.hidden,
            weights.head,
            scratch.local_logits,
            scratch.logits,
            runtime=vocabulary_runtime,
            coordinator=coordinator,
            session=session,
            name=f"{name}.head",
            workspace=workspace,
        ).functional(session=session)

    def release_outputs(self) -> None:
        """No-op: functional Ergo draft holds no retained example scratch buffers."""

    def __call__(self, metadata):
        hidden = self.embedding(token_ids=metadata.token_ids, num_rows=metadata.live_counts[:1])
        for lw, attn, mlp in self.layers:
            hidden = hidden + attn(dspark_rms_norm(hidden, lw.input_norm, self.eps), metadata)
            hidden = hidden + mlp(dspark_rms_norm(hidden, lw.post_attention_norm, self.eps))
        head_hidden = dspark_rms_norm(hidden[metadata.sample_indices], self.weights.draft.norm, self.eps)
        logits = self.head(head_hidden)
        batch = metadata.starts.numel()
        features = {"head_hidden": head_hidden.view(batch, -1, head_hidden.shape[-1])}
        return logits, None, features


class PreparedErgoMarkov:
    """Rank-256 Markov transition head for Ergo-dspark (vocab_size=262144, TP1)."""

    def __init__(self, weights, tokens: torch.Tensor, *, runtime=None, coordinator=None, session, name: str):
        del runtime, coordinator
        rows, device = tokens.numel(), tokens.device
        rank = weights.config.draft.markov_rank
        vocab = weights.config.vocab_size
        emb_ex = torch.zeros((rows, rank), dtype=torch.bfloat16, device=device)
        logits_ex = torch.zeros((rows, vocab), dtype=torch.float32, device=device)
        self.embed = PreparedEmbedding(
            weights.draft.markov_embedding, tokens, emb_ex, session=session, name=f"{name}.embed"
        ).functional(session=session, dynamic_inputs=True)
        if isinstance(weights.draft.markov_head, RowScaledFP8MarkovWeight):
            self.projection = PreparedRowScaledFP8MarkovProjection(
                emb_ex, weights.draft.markov_head, logits_ex, session=session, name=f"{name}.head"
            ).functional(session=session)
        else:
            self.projection = UnquantizedProjection(
                emb_ex, weights.draft.markov_head, logits_ex, session=session, name=f"{name}.head"
            ).functional(session=session)

    def __call__(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.projection(self.embed(token_ids=tokens)).float()


@dataclass(frozen=True)
class DraftForwards:
    decoder: object
    context: object
    draft: object = PreparedErgoDraft
    markov: object = PreparedErgoMarkov


class SpeculativePreparation:
    """Owner of Ergo-dspark draft state, RNG, and forward factories for PreparedParallelDraftRound."""

    def __init__(
        self,
        weights,
        pool,
        requests,
        inputs,
        scratch,
        *,
        completion,
        frame,
        sequence,
        session,
        workspace,
        cos_sin_cache: torch.Tensor,
        router_workspace=None,
        router_handles: dict[int, int] | None = None,
        lookahead_router_workspace=None,
        aux_stream_handle: int = 0,
        compute_sm_count: int = 0,
        urgent_lookahead: bool = False,
    ):
        self.page_tokens = PAGE_TOKENS
        self.weights = weights
        self.tables = None
        self.pool = pool
        self.requests = requests
        self.inputs = inputs
        self.scratch = scratch
        self.completion = completion
        self.frame = frame
        self.sequence = sequence
        self.session = session
        self.workspace = workspace
        self.collectives = {"runtime": None, "vocabulary_runtime": None, "coordinator": None}
        self.markov_runtime = None
        self.block_proposal_broadcast = True
        self.forwards = DraftForwards(
            decoder=partial(
                PreparedErgoDecoder,
                cos_sin_cache=cos_sin_cache,
                router_workspace=router_workspace,
                lookahead_router_workspace=lookahead_router_workspace,
                router_handles=router_handles,
                aux_stream_handle=aux_stream_handle,
                compute_sm_count=compute_sm_count,
                urgent_lookahead=urgent_lookahead,
            ),
            context=PreparedErgoContext,
            draft=PreparedErgoDraft,
            markov=PreparedErgoMarkov if weights.draft.markov_head is not None else None,
        )
        device = pool.backing.device
        self.rng = SpeculativeRngState.allocate(device, capacity=requests.capacity)
        self.generation = torch.zeros_like(requests.generation)
        self.offset = torch.zeros_like(requests.generation)
        self.block_size = weights.config.draft.block_size
        # Ergo-dspark uses sample_from_anchor=True (position 0 predicts draft 0).
        self.logit_offset = 0
        self.draft_scratch = DraftScratch.allocate(
            weights.config.draft, weights.shard, requests.capacity * self.block_size, device
        )
