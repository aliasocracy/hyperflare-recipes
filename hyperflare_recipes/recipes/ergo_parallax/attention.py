# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ergo hybrid 3:1 circular sliding-window RoPE and paged global NoPE attention."""

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.ergo_qk_norm_rope import ergo_qk_norm_rope
from hyperflare_recipes.components.ergo_window_stage import stage_local_kv_verify
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.paged_attention import PreparedPagedAttention, PreparedPagedKVWriter
from hyperflare_recipes.components.window_attention import commit_window

from .config import PAGE_TOKENS


@dataclass(frozen=True)
class AttentionScratch:
    """Example and sizing tensors for Ergo attention preparation."""

    qkv: torch.Tensor
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    attended: torch.Tensor
    output: torch.Tensor
    window_key: torch.Tensor
    window_value: torch.Tensor

    @classmethod
    def allocate(cls, config, shard, tokens: int, device: torch.device, *, requests: int = 1, buffers=None):
        geometry = config.attention(0)
        heads, kv_heads = geometry.local(shard)
        dim = geometry.head_dim
        qkv_cols = (heads + 2 * kv_heads) * dim
        window = config.local_attention_window

        def zeros(*shape, dtype=torch.bfloat16):
            return (
                torch.zeros(shape, dtype=dtype, device=device)
                if buffers is None
                else buffers.zeros(shape, dtype)
            )

        pages = max(
            (tokens + window + PAGE_TOKENS - 1) // PAGE_TOKENS,
            requests * ((window + 8 + PAGE_TOKENS - 1) // PAGE_TOKENS),
        )
        return cls(
            qkv=zeros(tokens, qkv_cols),
            query=zeros(tokens, heads, dim),
            key=zeros(tokens, kv_heads, dim),
            value=zeros(tokens, kv_heads, dim),
            attended=zeros(tokens, heads, dim),
            output=zeros(tokens, config.hidden_size),
            window_key=zeros(pages, PAGE_TOKENS, kv_heads, dim, dtype=torch.float8_e4m3fn),
            window_value=zeros(pages, PAGE_TOKENS, kv_heads, dim, dtype=torch.float8_e4m3fn),
        )

    def rows(self, tokens: int) -> "AttentionScratch":
        return type(self)(
            *(
                getattr(self, name) if name.startswith("window_") else getattr(self, name)[:tokens]
                for name in self.__dataclass_fields__
            )
        )


def _stage_window(history: torch.Tensor, values: torch.Tensor, output: torch.Tensor, row, start, length) -> None:
    """Linearize a circular prefix and append a single request's prefill chunk."""
    window = history.shape[1]
    indices = torch.arange(output.shape[0] * output.shape[1], device=values.device)
    prefix = start.clamp(max=window)
    previous = history[row.expand_as(indices), (start - prefix + indices).remainder(window)].to(values.dtype)
    current = values[(indices - prefix).clamp(0, values.shape[0] - 1)]
    valid = indices < prefix + length
    staged = torch.where(
        valid[:, None, None],
        torch.where((indices < prefix)[:, None, None], previous, current),
        0,
    )
    if output.dtype == torch.float8_e4m3fn:
        staged = staged.clamp(-448, 448)
    output.view(-1, *values.shape[1:]).copy_(staged)


class PreparedErgoAttention:
    """Functional Ergo attention layer supporting local W=512 interleaved-RoPE and global NoPE."""

    def __init__(
        self,
        layer: int,
        weights,
        config,
        shard,
        source: torch.Tensor,
        scratch: AttentionScratch,
        metadata,
        pool,
        *,
        cos_sin_cache: torch.Tensor | None,
        mode: str,
        session,
        name: str,
        workspace,
        batched_commit: bool = False,
    ):
        if mode not in ("prefill", "decode", "verify"):
            raise ValueError(f"unsupported Ergo attention mode: {mode}")
        self.layer = layer
        self.weights = weights
        self.config = config
        self.geometry = config.attention(layer)
        self.heads, self.kv_heads = self.geometry.local(shard)
        self.mode = mode
        self.cos_sin_cache = cos_sin_cache if self.geometry.apply_rope else None
        self.key_cache = pool.cache(layer, "key")
        self.value_cache = pool.cache(layer, "value")
        self.staged_shape = None
        self.staged_pages = None
        self.window_pages_per_row = 0
        self.local_row_page_stride = 0
        self.local_window_pages = 0

        self.qkv_proj = prepare_projection(
            source,
            weights.wqkv,
            scratch.qkv,
            session=session,
            name=f"{name}.wqkv",
            workspace=workspace,
            activation_mode="auto",
        ).functional(session=session)
        self.o_proj = prepare_projection(
            scratch.attended.flatten(1),
            weights.wo,
            scratch.output,
            session=session,
            name=f"{name}.wo",
            workspace=workspace,
            activation_mode="auto",
        ).functional(session=session)

        lengths_ex = torch.zeros_like(metadata.lengths)
        slots_ex = torch.full_like(metadata.positions, -1)
        self.commit_writer = None
        window = -1

        if self.geometry.window > 0:
            if mode in ("prefill", "verify"):
                rows = metadata.lengths.numel()
                if mode == "verify":
                    width = metadata.max_query_tokens
                    pages_per_row = (self.geometry.window + width + PAGE_TOKENS - 1) // PAGE_TOKENS
                    self.window_pages_per_row = pages_per_row
                    key = scratch.window_key[: rows * pages_per_row]
                    value = scratch.window_value[: rows * pages_per_row]
                    if not batched_commit:
                        self.commit_writer = PreparedPagedKVWriter(
                            scratch.key,
                            scratch.value,
                            self.key_cache,
                            self.value_cache,
                            slots_ex,
                            session=session,
                            name=f"{name}.commit",
                        ).functional()
                else:
                    key, value = scratch.window_key, scratch.window_value
                self.staged_shape = tuple(key.shape)
                self.staged_pages = torch.arange(key.shape[0], dtype=torch.int32, device=source.device).view(rows, -1)
                pages_ex = self.staged_pages
                window = self.geometry.window - 1
            else:
                key, row_stride, win_pages = pool.local_decode_pages(layer, "key")
                value, _, _ = pool.local_decode_pages(layer, "value")
                self.local_row_page_stride = row_stride
                self.local_window_pages = win_pages
                pages_ex = torch.zeros(
                    (metadata.lengths.numel(), win_pages), dtype=torch.int32, device=source.device
                )
        else:
            key, value, pages_ex = self.key_cache, self.value_cache, metadata.page_table

        if self.geometry.window > 0:
            tuning_page_count = (
                key.shape[0]
                if mode in ("prefill", "verify")
                else min(key.shape[0], value.shape[0], int(pool.memory_capacity[0].item()) * self.local_row_page_stride)
            )
        else:
            tuning_page_count = int(pool.memory_capacity[1].item())

        self.attention = PreparedPagedAttention(
            scratch.query,
            key,
            value,
            pages_ex,
            lengths_ex,
            metadata.query_start_loc,
            scratch.attended,
            mode=mode,
            window=window,
            tuning_page_count=tuning_page_count,
            width=1 if mode == "prefill" else metadata.max_query_tokens,
            session=session,
            workspace=workspace,
            name=f"{name}.attention",
        ).functional(
            session=session,
            k_cache=None if (self.geometry.window > 0 and mode in ("prefill", "verify")) else key,
            v_cache=None if (self.geometry.window > 0 and mode in ("prefill", "verify")) else value,
            page_table=None,
            cache_seqlens=None,
            cu_seqlens_q=None,
        )

    def __call__(
        self,
        hidden_states: torch.Tensor,
        metadata,
        *,
        positions_clamped: torch.Tensor | None = None,
        global_slots: torch.Tensor | None = None,
        global_lengths: torch.Tensor | None = None,
        local_pages: torch.Tensor | None = None,
        local_lengths: torch.Tensor | None = None,
        local_slots: torch.Tensor | None = None,
        k_out: torch.Tensor | None = None,
        v_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple | None]:
        m, g = metadata, self.geometry
        qkv = self.qkv_proj(hidden_states)
        pos_c = m.positions.clamp_min(0) if positions_clamped is None else positions_clamped
        record = None

        if g.window < 0:
            if global_slots is None or global_lengths is None:
                columns = (pos_c // PAGE_TOKENS).clamp(max=m.token_page_table.shape[1] - 1)
                rows = torch.arange(m.positions.numel(), device=m.positions.device)
                pages = m.token_page_table[rows, columns]
                global_slots = torch.where(
                    (m.positions >= 0) & (pages >= 0),
                    pages.long() * PAGE_TOKENS + m.positions.remainder(PAGE_TOKENS),
                    -1,
                )
                global_lengths = torch.where(m.lengths > 0, (m.starts + m.lengths).int(), 0)
            query, _, _ = ergo_qk_norm_rope(
                qkv,
                q_weight=self.weights.q_norm,
                k_weight=self.weights.k_norm,
                num_q_heads=self.heads,
                num_kv_heads=self.kv_heads,
                eps=self.config.rms_norm_eps,
                positions=pos_c if g.apply_rope else None,
                cos_sin_cache=self.cos_sin_cache,
                k_out=k_out,
                v_out=v_out,
                k_cache=self.key_cache,
                v_cache=self.value_cache,
                cache_slots=global_slots,
            )
            attended = self.attention(
                query, page_table=m.page_table, cache_seqlens=global_lengths, cu_seqlens_q=m.query_start_loc
            )
        elif self.mode == "decode":
            if local_pages is None or local_lengths is None or local_slots is None:
                offsets = torch.arange(self.local_window_pages, dtype=torch.int32, device=qkv.device)
                local_pages = (
                    m.state_rows.to(torch.int32)[:, None] * self.local_row_page_stride + offsets[None, :]
                ).contiguous()
                local_lengths = torch.where(m.lengths > 0, (m.starts + m.lengths).clamp(max=g.window).int(), 0)
                local_slots = torch.where(
                    m.positions >= 0,
                    m.state_rows[m.requests] * g.window + m.positions.remainder(g.window),
                    -1,
                )
            query, _, _ = ergo_qk_norm_rope(
                qkv,
                q_weight=self.weights.q_norm,
                k_weight=self.weights.k_norm,
                num_q_heads=self.heads,
                num_kv_heads=self.kv_heads,
                eps=self.config.rms_norm_eps,
                positions=pos_c if g.apply_rope else None,
                cos_sin_cache=self.cos_sin_cache,
                k_out=k_out,
                v_out=v_out,
                k_cache=self.key_cache,
                v_cache=self.value_cache,
                cache_slots=local_slots,
            )
            attended = self.attention(
                query, page_table=local_pages, cache_seqlens=local_lengths, cu_seqlens_q=m.query_start_loc
            )
        else:
            query, key, value = ergo_qk_norm_rope(
                qkv,
                q_weight=self.weights.q_norm,
                k_weight=self.weights.k_norm,
                num_q_heads=self.heads,
                num_kv_heads=self.kv_heads,
                eps=self.config.rms_norm_eps,
                positions=pos_c if g.apply_rope else None,
                cos_sin_cache=self.cos_sin_cache,
                k_out=k_out,
                v_out=v_out,
            )
            if self.mode == "prefill":
                staged_key = torch.empty(self.staged_shape, dtype=torch.float8_e4m3fn, device=query.device)
                staged_value = torch.empty(self.staged_shape, dtype=torch.float8_e4m3fn, device=query.device)
                _stage_window(self.key_cache, key, staged_key, m.state_rows[0], m.starts[0], m.lengths[0])
                _stage_window(self.value_cache, value, staged_value, m.state_rows[0], m.starts[0], m.lengths[0])
                lengths = m.starts.clamp(max=g.window).int() + m.lengths if local_lengths is None else local_lengths
                attended = self.attention(
                    query,
                    k_cache=staged_key,
                    v_cache=staged_value,
                    page_table=self.staged_pages,
                    cache_seqlens=lengths,
                    cu_seqlens_q=m.query_start_loc,
                )
                commit_window(self.key_cache, key, m.state_rows[0], m.starts[0], m.lengths[0])
                commit_window(self.value_cache, value, m.state_rows[0], m.starts[0], m.lengths[0])
            else:
                staged_key, staged_value = stage_local_kv_verify(
                    self.key_cache, self.value_cache, key, value, m, self.staged_shape
                )
                lengths = m.starts.clamp(max=g.window).int() + m.lengths if local_lengths is None else local_lengths
                attended = self.attention(
                    query,
                    k_cache=staged_key,
                    v_cache=staged_value,
                    page_table=self.staged_pages,
                    cache_seqlens=lengths,
                    cu_seqlens_q=m.query_start_loc,
                )
                record = (key, value)

        return self.o_proj(attended.flatten(1)), record

    def commit(self, counts: torch.Tensor, record: tuple | None, metadata, *, slots: torch.Tensor | None = None) -> None:
        if self.commit_writer is not None and record is not None:
            key, value = record
            if slots is None:
                window = self.geometry.window
                offset = metadata.positions - metadata.starts[metadata.requests]
                slots = torch.where(
                    (metadata.positions >= 0) & (offset < counts[metadata.requests]),
                    metadata.state_rows[metadata.requests] * window + metadata.positions.remainder(window),
                    -1,
                )
            self.commit_writer(key, value, slots)
