# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Paged global FP8 KV storage and bounded circular sliding-window continuation rows for Ergo."""

from dataclasses import dataclass
import math

import torch

from hyperflare_recipes.components.paged_state import PagedStateStorage
from hyperflare_recipes.components.parallel import TensorParallelShard
from ignition.components.state import StateLayout

from .config import PAGE_TOKENS


def page_specs(config, shard: TensorParallelShard = TensorParallelShard(0, 1), *, dspark: bool = False):
    """Yield paged FP8 KV regions for Ergo's global NoPE layers and optional DSpark draft layers."""
    for layer in range(config.layers):
        geometry = config.attention(layer)
        if geometry.window < 0:
            _, kv_heads = geometry.local(shard)
            for kind in ("key", "value"):
                yield f"layer{layer}.{kind}", (PAGE_TOKENS * kv_heads * geometry.head_dim,)
    if dspark and config.draft is not None:
        a = config.draft.attention
        _, kv_heads = a.local(shard)
        # Ergo-dspark context V projections reach >1e5 magnitude; store draft KV in BF16.
        for layer in range(config.draft.layers):
            for kind in ("key", "value"):
                yield f"draft{layer}.{kind}", (PAGE_TOKENS * kv_heads * a.head_dim * torch.bfloat16.itemsize,)


def page_bytes(config, shard: TensorParallelShard = TensorParallelShard(0, 1), *, dspark: bool = False) -> int:
    """Return bytes per 128-token KV page across all global and optional DSpark attention layers."""
    return sum(shape[0] for _, shape in page_specs(config, shard, dspark=dspark))


def continuation_layout(
    config,
    shard: TensorParallelShard = TensorParallelShard(0, 1),
    *,
    dspark: bool = True,
) -> StateLayout:
    """Build per-slot continuation row layout holding local W=512 windows and partial paged KV tails."""
    regions = []
    for layer in range(config.layers):
        geometry = config.attention(layer)
        if geometry.window > 0:
            _, kv_heads = geometry.local(shard)
            for kind in ("key", "value"):
                regions.append((f"layer{layer}.{kind}", (geometry.window, kv_heads, geometry.head_dim), torch.float8_e4m3fn))
    regions.extend((name, shape, torch.uint8) for name, shape in page_specs(config, shard, dspark=dspark))
    regions.extend((
        ("last_hidden", (config.hidden_size,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ))
    layout = StateLayout.from_specs(regions)
    # TMA stages and local decode page views require circular-window stride divisibility across adjacent rows.
    alignment = math.lcm(
        256,
        *(
            math.prod(shape) * dtype.itemsize
            for name, shape, dtype in regions
            if name.startswith("layer") and dtype == torch.float8_e4m3fn
        ),
    )
    return StateLayout(layout.regions, (layout.row_bytes + alignment - 1) // alignment * alignment)


@dataclass(frozen=True)
class ContinuationPool(PagedStateStorage):
    """Device-resident continuation slots (circular local W=512 windows) and paged global + DSpark KV."""

    config: object
    shard: object

    @classmethod
    def allocate(
        cls,
        config,
        shard: TensorParallelShard,
        slots: int,
        pages: int,
        device,
        *,
        storage=None,
        maximum_pages: int | None = None,
        maximum_rows: int | None = None,
        backed_slots: int | None = None,
        dspark: bool = True,
    ) -> "ContinuationPool":
        layout = continuation_layout(config, shard, dspark=dspark)
        backing = PagedStateStorage.allocate(
            layout,
            page_specs(config, shard, dspark=dspark),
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
            config,
            shard,
        )

    def cache(self, layer: int, kind: str) -> torch.Tensor:
        """Return circular `[slots, W, Hkv, D]` FP8 tensor for local layers or paged `[P, 128, Hkv, D]` for global layers."""
        geometry = self.config.attention(layer)
        name = f"layer{layer}.{kind}"
        if geometry.window > 0:
            return self.reserved_region(name)
        _, kv_heads = geometry.local(self.shard)
        return self.pages[name].view(torch.float8_e4m3fn).view(-1, PAGE_TOKENS, kv_heads, geometry.head_dim)

    def draft_cache(self, layer: int, kind: str) -> torch.Tensor:
        """Return paged `[P, 128, Hkv, D]` BF16 KV tensor for an Ergo-dspark draft layer."""
        a = self.config.draft.attention
        _, kv_heads = a.local(self.shard)
        return self.pages[f"draft{layer}.{kind}"].view(torch.bfloat16).view(-1, PAGE_TOKENS, kv_heads, a.head_dim)

    def local_decode_pages(self, layer: int, kind: str) -> tuple[torch.Tensor, int, int]:
        """Return a zero-copy ``[P, 128, Hkv, D]`` FP8 view over a local layer's circular window.

        Returns ``(paged_view, pages_per_row, window_pages)`` where continuation slot ``s``
        occupies pages ``s * pages_per_row + [0 .. window_pages - 1]``.
        """
        geometry = self.config.attention(layer)
        if geometry.window <= 0 or geometry.window % PAGE_TOKENS != 0:
            raise ValueError(f"layer {layer} does not use a 128-aligned local sliding window")
        _, kv_heads = geometry.local(self.shard)
        page_nbytes = PAGE_TOKENS * kv_heads * geometry.head_dim
        region = self.layout.region(f"layer{layer}.{kind}")
        row_bytes = self.layout.row_bytes
        if region.offset % page_nbytes != 0 or row_bytes % page_nbytes != 0:
            raise ValueError("local sliding-window region must align to 128-token KV pages")
        pages_per_row = row_bytes // page_nbytes
        window_pages = geometry.window // PAGE_TOKENS
        slots = self.backing.shape[0]
        n_pages = (slots - 1) * pages_per_row + window_pages
        flat = self.backing.reshape(-1)[region.offset : region.offset + n_pages * page_nbytes]
        view = flat.view(torch.float8_e4m3fn).view(n_pages, PAGE_TOKENS, kv_heads, geometry.head_dim)
        return view, pages_per_row, window_pages
