# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 single-GPU Parallax continuation pool for Inkling-2-Small.

Uses unified FP8 E4M3FN interleaved ``(K|V)`` 64-token pages ``[pages, 64, 8, 2, 128]``
shared directly by ``tml-fa4`` prefill (``page_size=64``, plain-FP8 sheared path)
and Blackwell Gluon ``tcgen05`` TMA FP8 decode, verify, and DSpark block attention.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from hyperflare_recipes.components.paged_state import PagedStateStorage
from ignition.components.state import StateLayout

PAGE_TOKENS = 64
KV_DTYPE = torch.float8_e4m3fn


@dataclass(frozen=True)
class RankGeometry:
    """Whole-head geometry on GB300 SM103 (TP=1)."""

    heads: int
    kv_heads: int
    head_dim: int
    hidden: int
    window: int
    convolution_width: int

    @classmethod
    def of(cls, text):
        return cls(
            text.heads,
            text.kv_heads,
            text.head_dim,
            text.hidden,
            text.window,
            text.convolution_width,
        )

    @property
    def ring(self) -> int:
        # 18 pages (1,152 tokens for window=1,024) provide 128 tokens of headroom
        # beyond the 1,023-token causal window so W<=8 verification writes directly
        # to the ring without overwriting committed history before rollback.
        return self.window + 2 * PAGE_TOKENS

    @property
    def kv_page_bytes(self) -> int:
        # Interleaved (K|V): [PAGE_TOKENS, kv_heads, 2, head_dim] FP8 E4M3FN
        return PAGE_TOKENS * self.kv_heads * 2 * self.head_dim * KV_DTYPE.itemsize


def page_specs(text, geometry: RankGeometry, draft=None):
    for layer in text.global_layers:
        yield f"layer{layer}.kv", (geometry.kv_page_bytes,)
    if draft is not None:
        for layer in range(draft.layers):
            if layer not in draft.local_layers:
                yield f"draft{layer}.kv", (geometry.kv_page_bytes,)


def continuation_layout(text, geometry: RankGeometry, draft=None) -> StateLayout:
    if geometry.ring % PAGE_TOKENS:
        raise ValueError("sliding-window rings must hold whole 64-token pages")
    regions = []
    for layer in range(text.layers):
        if text.local(layer):
            regions.append((
                f"layer{layer}.kv",
                (geometry.ring, geometry.kv_heads, 2, geometry.head_dim),
                KV_DTYPE,
            ))
    history = geometry.convolution_width - 1
    for layer in range(text.layers):
        for kind, channels in (
            ("key_convolution", geometry.kv_heads * geometry.head_dim),
            ("value_convolution", geometry.kv_heads * geometry.head_dim),
            ("attention_convolution", geometry.hidden),
            ("mlp_convolution", geometry.hidden),
        ):
            regions.append((f"layer{layer}.{kind}", (history, channels), torch.bfloat16))
    # Partial pages of global layers for Helios snapshot/restore
    regions.extend((name, shape, torch.uint8) for name, shape in page_specs(text, geometry, draft))
    if draft is not None:
        for layer in sorted(draft.local_layers):
            regions.append((
                f"draft{layer}.kv",
                (draft.window, geometry.kv_heads, 2, geometry.head_dim),
                KV_DTYPE,
            ))
        regions.append(("draft.rnn_context", (geometry.hidden,), torch.bfloat16))
    regions.extend((("last_hidden", (geometry.hidden,), torch.bfloat16), ("consumed_tokens", (1,), torch.int64)))
    layout = StateLayout.from_specs(regions)
    # Align continuation row stride to a multiple of kv_page_bytes so adjacent ring rows share page stride
    alignment = math.lcm(256, geometry.kv_page_bytes)
    return StateLayout(layout.regions, (layout.row_bytes + alignment - 1) // alignment * alignment)


@dataclass(frozen=True)
class ContinuationPool(PagedStateStorage):
    text: object
    geometry: RankGeometry
    draft: object | None = None

    @classmethod
    def allocate(
        cls,
        text,
        geometry: RankGeometry,
        slots: int,
        pages: int,
        device: torch.device,
        *,
        storage=None,
        maximum_pages: int | None = None,
        maximum_rows: int | None = None,
        backed_slots: int | None = None,
        draft=None,
    ) -> ContinuationPool:
        layout = continuation_layout(text, geometry, draft)
        backing = PagedStateStorage.allocate(
            layout,
            page_specs(text, geometry, draft),
            slots,
            pages,
            device,
            storage=storage,
            maximum_pages=maximum_pages,
            maximum_rows=maximum_rows,
            backed_slots=backed_slots,
        )
        return cls(
            backing.backing,
            backing.layout,
            backing.memory_capacity,
            backing.pages,
            backing.reserved_backing,
            text,
            geometry,
            draft,
        )

    def kv_cache(self, layer: int, *, draft: bool = False) -> torch.Tensor:
        """Paged interleaved FP8 KV ``[pages, 64, kv_heads, 2, head_dim]``."""
        g = self.geometry
        if draft:
            if layer in self.draft.local_layers:
                return self.reserved_region(f"draft{layer}.kv")
            return self.pages[f"draft{layer}.kv"].view(KV_DTYPE).view(-1, PAGE_TOKENS, g.kv_heads, 2, g.head_dim)
        if self.text.local(layer):
            raise ValueError(f"local layer {layer} stores K/V in continuation rings")
        return self.pages[f"layer{layer}.kv"].view(KV_DTYPE).view(-1, PAGE_TOKENS, g.kv_heads, 2, g.head_dim)

    def history(self, layer: int, kind: str) -> torch.Tensor:
        return self.reserved_region(f"layer{layer}.{kind}")

    @property
    def ring_row_pages(self) -> int:
        if self.layout.row_bytes % self.geometry.kv_page_bytes:
            raise ValueError("continuation rows must hold whole KV pages")
        return self.layout.row_bytes // self.geometry.kv_page_bytes

    def ring_rows(self, layer: int) -> torch.Tensor:
        if not self.text.local(layer):
            raise ValueError(f"global layer {layer} stores K/V in paged regions")
        region = self.layout.region(f"layer{layer}.kv")
        return self.reserved_backing[:, region.offset : region.offset + region.nbytes]

    def ring_pages(self, layer: int) -> torch.Tensor:
        """All continuation rows' local KV rings viewed as 64-token interleaved pages."""
        if not self.text.local(layer):
            raise ValueError(f"global layer {layer} stores K/V in paged regions")
        g = self.geometry
        region = self.layout.region(f"layer{layer}.kv")
        pages = (self.reserved_backing.shape[0] - 1) * self.ring_row_pages + g.ring // PAGE_TOKENS
        elem_per_page = PAGE_TOKENS * g.kv_heads * 2 * g.head_dim
        return self.reserved_backing.view(KV_DTYPE).as_strided(
            (pages, PAGE_TOKENS, g.kv_heads, 2, g.head_dim),
            (elem_per_page, g.kv_heads * 2 * g.head_dim, 2 * g.head_dim, g.head_dim, 1),
            storage_offset=region.offset // KV_DTYPE.itemsize,
        )
