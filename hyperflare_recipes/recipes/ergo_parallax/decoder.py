# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared Ergo decoder with FP32 residual stream, sandwich norms, and DSpark state capture."""

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.ergo_residual_norm import PreparedErgoResidualNorm
from hyperflare_recipes.components.ergo_window_stage import commit_local_kv_batched
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection

from .attention import AttentionScratch, PreparedErgoAttention
from .config import PAGE_TOKENS
from .ffn import FFNScratch, PreparedErgoDenseFFN, PreparedErgoMoE


def _input_rms_norm_bf16(residual_f32: torch.Tensor, weight_f32: torch.Tensor, eps: float) -> torch.Tensor:
    rstd = torch.rsqrt(residual_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (residual_f32 * rstd * weight_f32).to(torch.bfloat16)


@dataclass(frozen=True)
class Scratch:
    """Example and sizing tensors for Ergo target decoder preparation."""

    residual: torch.Tensor
    normalized: torch.Tensor
    attention: AttentionScratch
    ffn: FFNScratch
    hidden: torch.Tensor
    local_logits: torch.Tensor
    logits: torch.Tensor

    @classmethod
    def allocate(cls, config, shard, tokens: int, samples: int, device: torch.device, *, buffers=None):
        from ignition.preparation.scratch import GraphBufferPool

        if buffers is None:
            buffers = GraphBufferPool(device, chunk_bytes=2 << 20).cursor()

        def zeros(rows, columns, dtype=torch.bfloat16, *, cursor=buffers):
            return cursor.zeros((rows, columns), dtype)

        residual = zeros(tokens, config.hidden_size, dtype=torch.float32)
        normalized = zeros(tokens, config.hidden_size, dtype=torch.bfloat16)
        attn_cur, ffn_cur = buffers.fork(), buffers.fork()
        attention = AttentionScratch.allocate(config, shard, tokens, device, requests=samples, buffers=attn_cur)
        ffn = FFNScratch.allocate(config, tokens, device, buffers=ffn_cur)
        buffers.join(attn_cur, ffn_cur)
        hidden = zeros(samples, config.hidden_size, dtype=torch.bfloat16)
        local_logits = zeros(samples, config.vocab_size // shard.world_size, dtype=torch.bfloat16)
        logits = local_logits if shard.world_size == 1 else zeros(samples, config.vocab_size, dtype=torch.bfloat16)
        return cls(residual, normalized, attention, ffn, hidden, local_logits, logits)

    def rows(self, tokens: int, samples: int) -> "Scratch":
        return type(self)(
            self.residual[:tokens],
            self.normalized[:tokens],
            self.attention.rows(tokens),
            self.ffn.rows(tokens),
            self.hidden[:samples],
            self.local_logits[:samples],
            self.logits[:samples],
        )


class PreparedErgoDecoder:
    """Functional Ergo decoder returning ``(hidden, logits, auxiliary, records)``."""

    def __init__(
        self,
        weights,
        tables,
        scratch: Scratch,
        metadata,
        pool,
        *,
        mode: str,
        runtime=None,
        vocabulary_runtime=None,
        coordinator=None,
        session,
        name: str,
        workspace,
        cos_sin_cache: torch.Tensor,
        router_workspace=None,
        router_handles: dict[int, int] | None = None,
        lookahead_router_workspace=None,
        aux_stream_handle: int = 0,
        compute_sm_count: int = 0,
        scoring=None,
        urgent_lookahead: bool = False,
    ):
        del tables
        self.weights = weights
        self.scratch = scratch
        self.metadata = metadata
        self.pool = pool
        self.mode = mode
        c = weights.config
        rows = scratch.residual.shape[0]
        router_handle = None if router_handles is None else router_handles.get(rows)

        self.embedding = PreparedEmbedding(
            weights.embedding,
            metadata.token_ids,
            scratch.normalized,
            num_rows=metadata.live_counts[:1],
            session=session,
            name=f"{name}.embedding",
        ).functional(session=session, dynamic_inputs=True)

        self.layers = []
        num_layers = len(weights.layers)
        self._batched_local_commit = None
        self._local_pos_by_layer = {}
        if mode == "verify":
            local_indices = [idx for idx in range(num_layers) if c.attention(idx).window > 0]
            if local_indices:
                k0 = pool.layout.region(f"layer{local_indices[0]}.key")
                v0 = pool.layout.region(f"layer{local_indices[0]}.value")
                val_off = v0.offset - k0.offset
                layer_stride = (
                    pool.layout.region(f"layer{local_indices[1]}.key").offset - k0.offset
                    if len(local_indices) > 1
                    else 2 * val_off
                )
                contiguous_layout = all(
                    pool.layout.region(f"layer{li}.key").offset == k0.offset + pos * layer_stride
                    and pool.layout.region(f"layer{li}.value").offset == k0.offset + pos * layer_stride + val_off
                    for pos, li in enumerate(local_indices)
                )
                if contiguous_layout:
                    g0 = c.attention(local_indices[0])
                    _, kv_heads = g0.local(weights.shard)
                    self._batched_local_commit = (
                        len(local_indices),
                        kv_heads,
                        g0.head_dim,
                        k0.offset,
                        pool.layout.row_bytes,
                        layer_stride,
                        val_off,
                        g0.window,
                    )
                    self._local_pos_by_layer = {li: pos for pos, li in enumerate(local_indices)}
        mover_layer_index = (
            {id(tier): m_idx for m_idx, (tier, _) in enumerate(weights.mover.layers)}
            if weights.mover is not None
            else {}
        )
        for idx, lw in enumerate(weights.layers):
            attn = PreparedErgoAttention(
                idx,
                lw,
                c,
                weights.shard,
                scratch.normalized,
                scratch.attention,
                metadata,
                pool,
                cos_sin_cache=cos_sin_cache,
                mode=mode,
                session=session,
                name=f"{name}.layer{idx}.attention",
                workspace=workspace,
                batched_commit=self._batched_local_commit is not None,
            )
            attn_boundary = PreparedErgoResidualNorm(
                post_weight=lw.post_attention_norm,
                branch_coef=lw.post_attention_bc,
                residual_coef=lw.post_attention_rc,
                next_weight=lw.ffn_norm,
                eps=c.rms_norm_eps,
            )
            if lw.experts is None:
                ffn = PreparedErgoDenseFFN(
                    lw,
                    scratch.normalized,
                    scratch.ffn,
                    session=session,
                    name=f"{name}.layer{idx}.ffn",
                    workspace=workspace,
                )
            else:
                lookahead_targets = []
                if urgent_lookahead:
                    for offset, max_u in ((1, 1), (2, 1)):
                        if idx + offset >= num_layers:
                            continue
                        next_lw = weights.layers[idx + offset]
                        next_exp = next_lw.experts
                        next_tier = None if next_exp is None else next_exp.host_tier
                        pb = None if next_tier is None else getattr(next_tier, "predictor_binding", None)
                        target_layer = mover_layer_index.get(id(next_tier)) if next_tier is not None else None
                        if (
                            next_tier is not None
                            and pb is not None
                            and target_layer is not None
                            and getattr(next_tier, "indirection", False)
                        ):
                            lookahead_targets.append(
                                (
                                    next_lw.gate_weight,
                                    next_lw.router_bias,
                                    next_exp.expert_map.view(-1, 1),
                                    next_tier.live_slot_map,
                                    pb.queue_header,
                                    target_layer,
                                    next_tier.rows,
                                    max_u,
                                )
                            )
                ffn = PreparedErgoMoE(
                    lw,
                    c,
                    scratch.normalized,
                    scratch.ffn,
                    session=session,
                    name=f"{name}.layer{idx}.ffn",
                    workspace=workspace,
                    router_workspace=router_workspace,
                    lookahead_router_workspace=lookahead_router_workspace,
                    router_handle=router_handle,
                    compute_sm_count=compute_sm_count,
                    lookahead_targets=tuple(lookahead_targets),
                    aux_stream_handle=aux_stream_handle,
                )
            next_weight = weights.layers[idx + 1].attention_norm if idx + 1 < num_layers else weights.norm
            fused_shared = lw.experts is not None and lw.experts.shared is not None
            ffn_boundary = PreparedErgoResidualNorm(
                post_weight=lw.post_ffn_norm,
                branch_coef=lw.post_ffn_bc,
                residual_coef=lw.post_ffn_rc,
                next_weight=next_weight,
                eps=c.rms_norm_eps,
                shared_scale=None if fused_shared else lw.shared_scale,
            )
            self.layers.append((attn, attn_boundary, ffn, ffn_boundary))

        self.target_layers = () if weights.draft is None or c.draft is None else c.draft.target_layers
        self.auxiliary_projections = ()
        self._aux_slots_by_layer: dict[int, tuple[int, ...]] = {}
        self._aux_fallback_slots: tuple[int, ...] = ()
        if self.target_layers:
            aux_out_ex = torch.zeros((rows, c.draft.hidden_size), dtype=torch.bfloat16, device=scratch.residual.device)
            self.auxiliary_projections = tuple(
                prepare_projection(
                    scratch.normalized,
                    weights.draft.projection[slot],
                    aux_out_ex,
                    session=session,
                    name=f"{name}.aux_fc{slot}",
                    workspace=workspace,
                    activation_mode="auto",
                ).functional(session=session)
                for slot in range(len(self.target_layers))
            )
            by_layer: dict[int, list[int]] = {}
            fallback_slots: list[int] = []
            for slot, layer_idx in enumerate(self.target_layers):
                if layer_idx < num_layers:
                    by_layer.setdefault(layer_idx, []).append(slot)
                else:
                    fallback_slots.append(slot)
            self._aux_slots_by_layer = {k: tuple(v) for k, v in by_layer.items()}
            self._aux_fallback_slots = tuple(fallback_slots)
            self.auxiliary = aux_out_ex
        else:
            self.auxiliary = None
        self.scoring = (
            None
            if scoring is None
            else scoring.prepare(
                scratch.normalized,
                weights.head,
                vocabulary=c.vocab_size,
                session=session,
                coordinator=coordinator,
                name=f"{name}.prompt",
            )
        )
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
        """Drop declaration-time example tensor references once plans are captured."""
        self.scratch = None
        self.metadata = None
        self.auxiliary = None

    def __call__(self, metadata):
        c = self.weights.config
        residual = self.embedding(token_ids=metadata.token_ids, num_rows=metadata.live_counts[:1]).float()
        hidden_bf16 = _input_rms_norm_bf16(residual, self.weights.layers[0].attention_norm, c.rms_norm_eps)
        padding = metadata.positions < 0
        valid = ~padding
        positions_clamped = metadata.positions.clamp_min(0)

        # Precompute shared attention indexing once across all 16 global and 48 local layers.
        device = residual.device
        cols = (positions_clamped // PAGE_TOKENS).clamp(max=metadata.token_page_table.shape[1] - 1)
        tok_rows = torch.arange(metadata.positions.numel(), device=device)
        tok_pages = metadata.token_page_table[tok_rows, cols]
        global_slots = torch.where(
            (metadata.positions >= 0) & (tok_pages >= 0),
            tok_pages.long() * PAGE_TOKENS + metadata.positions.remainder(PAGE_TOKENS),
            -1,
        )
        global_lengths = torch.where(metadata.lengths > 0, (metadata.starts + metadata.lengths).int(), 0)

        window = c.local_attention_window
        local_pages = local_slots = None
        if self.mode == "decode":
            first_local = self.layers[0][0]
            offsets = torch.arange(first_local.local_window_pages, dtype=torch.int32, device=device)
            local_pages = (
                metadata.state_rows.to(torch.int32)[:, None] * first_local.local_row_page_stride + offsets[None, :]
            ).contiguous()
            local_lengths = torch.where(metadata.lengths > 0, (metadata.starts + metadata.lengths).clamp(max=window).int(), 0)
            local_slots = torch.where(
                metadata.positions >= 0,
                metadata.state_rows[metadata.requests] * window + metadata.positions.remainder(window),
                -1,
            )
        else:
            local_lengths = metadata.starts.clamp(max=window).int() + metadata.lengths

        auxiliary_accum = None
        verify_k = verify_v = None
        if self._batched_local_commit is not None:
            num_local, kv_heads, head_dim, *_ = self._batched_local_commit
            verify_k = torch.empty((num_local, residual.shape[0], kv_heads, head_dim), dtype=torch.bfloat16, device=device)
            verify_v = torch.empty((num_local, residual.shape[0], kv_heads, head_dim), dtype=torch.bfloat16, device=device)
            records = None
        else:
            records = [] if self.mode == "verify" else None
        for idx, (attn, attn_boundary, ffn, ffn_boundary) in enumerate(self.layers):
            local_pos = self._local_pos_by_layer.get(idx)
            attn_out, rec = attn(
                hidden_bf16,
                metadata,
                positions_clamped=positions_clamped,
                global_slots=global_slots,
                global_lengths=global_lengths,
                local_pages=local_pages,
                local_lengths=local_lengths,
                local_slots=local_slots,
                k_out=None if local_pos is None else verify_k[local_pos],
                v_out=None if local_pos is None else verify_v[local_pos],
            )
            if records is not None:
                records.append(rec)
            if isinstance(ffn, PreparedErgoMoE) and ffn.supports_encoded(residual.shape[0]):
                x_fp8, x_sf, _, _, shared_sf, shared_block_m = ffn.mega_moe.encoded_inputs()
                residual, ffn_in = attn_boundary(
                    attn_out,
                    residual,
                    residual_out=residual,
                    x_fp8=x_fp8,
                    x_sf=x_sf,
                    shared_sf=shared_sf,
                    shared_block_m=shared_block_m,
                )
                ffn_out, shared_out = ffn(ffn_in, padding, valid=valid, encoded_inputs=(x_fp8, x_sf))
            else:
                residual, ffn_in = attn_boundary(attn_out, residual, residual_out=residual)
                ffn_out, shared_out = (
                    ffn(ffn_in, padding, valid=valid) if isinstance(ffn, PreparedErgoMoE) else ffn(ffn_in, padding)
                )
            residual, hidden_bf16 = ffn_boundary(ffn_out, residual, shared=shared_out, residual_out=residual)
            # DSpark target_layer_ids = (1, 16, 31, 46, 61) tap the FP32 residual leaving layer idx.
            tap_slots = self._aux_slots_by_layer.get(idx)
            if tap_slots is not None:
                tap_bf16 = residual.to(torch.bfloat16)
                for slot in tap_slots:
                    part = self.auxiliary_projections[slot](tap_bf16).float()
                    auxiliary_accum = part if auxiliary_accum is None else auxiliary_accum + part

        if self._aux_fallback_slots:
            fallback = residual.to(torch.bfloat16)
            for slot in self._aux_fallback_slots:
                part = self.auxiliary_projections[slot](fallback).float()
                auxiliary_accum = part if auxiliary_accum is None else auxiliary_accum + part
        auxiliary = None if auxiliary_accum is None else auxiliary_accum.to(torch.bfloat16)
        if self.scoring is not None:
            self.scoring(hidden_bf16)
        sampled_hidden = hidden_bf16[metadata.sample_indices].contiguous()
        logits = self.head(sampled_hidden)
        if verify_k is not None:
            return sampled_hidden, logits, auxiliary, (verify_k, verify_v)
        return sampled_hidden, logits, auxiliary, tuple(records) if records is not None else None

    def commit(self, counts: torch.Tensor, records, metadata) -> None:
        if records is None:
            return
        window = self.weights.config.local_attention_window
        offset = metadata.positions - metadata.starts[metadata.requests]
        commit_slots = torch.where(
            (metadata.positions >= 0) & (offset < counts[metadata.requests]),
            metadata.state_rows[metadata.requests] * window + metadata.positions.remainder(window),
            -1,
        )
        if self._batched_local_commit is not None:
            _, _, _, first_offset, row_bytes, layer_stride, value_offset, win = self._batched_local_commit
            verify_k, verify_v = records
            commit_local_kv_batched(
                verify_k,
                verify_v,
                self.pool.reserved_backing,
                commit_slots,
                first_offset=first_offset,
                row_bytes=row_bytes,
                layer_stride=layer_stride,
                value_offset=value_offset,
                window=win,
            )
            return
        for (attn, _, _, _), rec in zip(self.layers, records, strict=True):
            attn.commit(counts, rec, metadata, slots=commit_slots)
