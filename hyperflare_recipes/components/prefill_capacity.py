# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Row-shard-aligned prefill capacity catalogs shared by multi-rank recipes."""

from ignition.components.capacity import prefill_capacities


def row_shard_prefill_alignment(
    *,
    row_shard_prefill: bool,
    world_size: int,
    stream_overlap: bool,
    supported_world_sizes: tuple[int, ...] | None = None,
) -> int | None:
    """Return the token alignment quantum needed for row-sharded prefill graphs.

    Overlapped two-half row-sharded prefill requires `2 * world_size * 128`
    tokens so each half splits into 128-row tiles across every rank; single-pass
    row-sharded prefill (without stream overlap) requires `world_size * 128`.
    Returns `None` when row-sharded prefill is disabled, single-rank, or
    outside `supported_world_sizes`.
    """
    if type(row_shard_prefill) is not bool:
        raise TypeError("row_shard_prefill must be a boolean")
    if type(stream_overlap) is not bool:
        raise TypeError("stream_overlap must be a boolean")
    if type(world_size) is not int or world_size < 1:
        raise ValueError("world_size must be a positive integer")
    if not row_shard_prefill or world_size <= 1:
        return None
    if supported_world_sizes is not None and world_size not in supported_world_sizes:
        return None
    return (2 if stream_overlap else 1) * world_size * 128


def aligned_prefill_capacities(
    chunk_size: int,
    *,
    alignment: int | None = None,
) -> tuple[int, ...]:
    """Compute prefill token capacities with an optional row-shard step alignment.

    When `alignment` is `None`, returns Ignition `prefill_capacities(chunk_size)`
    unchanged. Otherwise requires a positive multiple-of-64 `alignment`; when
    `alignment` divides 512 (so every intermediate default capacity at or above
    `alignment` is already divisible by `alignment`), delegates directly to
    Ignition `prefill_capacities(chunk_size)`. Otherwise requires a positive
    multiple-of-64 `chunk_size`, rounds Ignition's default linear step up to a
    multiple of `alignment`, doubles from 256 below `alignment` and from
    `alignment` below `step`, then steps by `step` up to `chunk_size`.
    """
    if alignment is None:
        return prefill_capacities(chunk_size)
    if type(alignment) is not int or alignment < 64 or alignment % 64:
        raise ValueError("prefill capacity alignment must be a positive multiple of 64")
    if 512 % alignment == 0:
        return prefill_capacities(chunk_size)
    if type(chunk_size) is not int or chunk_size < 64 or chunk_size % 64:
        raise ValueError("aligned prefill chunk size must be a positive multiple of 64")
    default = prefill_capacities(chunk_size)
    default_step = max(512, max((b - a for a, b in zip(default, default[1:])), default=512))
    step = ((default_step + alignment - 1) // alignment) * alignment
    capacities: list[int] = []
    current = 256
    while current < min(chunk_size, alignment):
        capacities.append(current)
        current *= 2
    current = alignment
    while current < min(chunk_size, step):
        capacities.append(current)
        current *= 2
    current = step
    while current < chunk_size:
        capacities.append(current)
        current += step
    return (*capacities, chunk_size)
