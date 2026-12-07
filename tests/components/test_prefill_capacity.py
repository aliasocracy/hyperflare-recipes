# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Row-shard-aligned prefill capacity scheduling for DeepSeek V4.1 and GLM-5.3."""

from dataclasses import replace

import pytest

from hyperflare_recipes.components.prefill_capacity import (
    aligned_prefill_capacities,
    row_shard_prefill_alignment,
)
from hyperflare_recipes.recipes.deepseek41.bootstrap import (
    PreparationConfig as DeepSeek41Config,
    _prefill_dma_tokens,
)
from hyperflare_recipes.recipes.glm53.bootstrap import PreparationConfig as Glm53Config
from ignition.components.capacity import prefill_capacities as ignition_prefill_capacities


@pytest.mark.parametrize(
    ("row_shard_prefill", "world_size", "stream_overlap", "supported", "expected"),
    [
        (False, 4, True, None, None),
        (False, 3, False, None, None),
        (True, 1, True, None, None),
        (True, 1, False, None, None),
        (True, 2, True, (2, 4), 512),
        (True, 2, False, (2, 4), 256),
        (True, 3, True, (2, 4), None),
        (True, 6, True, (2, 4), None),
        (True, 4, True, (), None),
        (True, 3, True, None, 768),
        (True, 3, False, None, 384),
        (True, 4, True, None, 1024),
        (True, 4, False, None, 512),
        (True, 6, True, None, 1536),
        (True, 6, False, None, 768),
        (True, 8, True, None, 2048),
        (True, 8, False, None, 1024),
    ],
)
def test_row_shard_prefill_alignment_matrix(
    row_shard_prefill, world_size, stream_overlap, supported, expected,
):
    assert (
        row_shard_prefill_alignment(
            row_shard_prefill=row_shard_prefill,
            world_size=world_size,
            stream_overlap=stream_overlap,
            supported_world_sizes=supported,
        )
        == expected
    )


def test_row_shard_prefill_alignment_validates_inputs():
    with pytest.raises(TypeError, match="row_shard_prefill"):
        row_shard_prefill_alignment(row_shard_prefill=1, world_size=4, stream_overlap=True)
    with pytest.raises(TypeError, match="stream_overlap"):
        row_shard_prefill_alignment(row_shard_prefill=True, world_size=4, stream_overlap=1)
    for bad_world in (0, -1, True, 4.0):
        with pytest.raises(ValueError, match="world_size"):
            row_shard_prefill_alignment(row_shard_prefill=True, world_size=bad_world, stream_overlap=True)


@pytest.mark.parametrize("alignment", [64, 128, 256, 512])
@pytest.mark.parametrize("chunk", [64, 512, 4096, 6144, 8192, 10240, 12288, 16384])
def test_alignments_dividing_512_preserve_default_schedule(chunk, alignment):
    default = ignition_prefill_capacities(chunk)
    assert aligned_prefill_capacities(chunk, alignment=alignment) == default
    assert all(cap % alignment == 0 for cap in default[:-1] if cap >= alignment)


@pytest.mark.parametrize(
    ("chunk", "alignment", "expected"),
    [
        # Generic TP3-quantum schedules (alignment 768 / 384).
        (6144, 768, (256, 512, 768, 1536, 3072, 4608, 6144)),
        (9216, 768, (256, 512, 768, 1536, 2304, 4608, 6912, 9216)),
        (6144, 384, (256, 384, 768, 1536, 3072, 4608, 6144)),
        # TP4 chunk=4096 (2 * 4 * 128 = 1024): matches Ignition's 6-bucket schedule.
        (4096, 1024, (256, 512, 1024, 2048, 3072, 4096)),
        # TP4 chunk=8192 and 16384 remain byte-identical to default schedule.
        (8192, 1024, (256, 512, 1024, 2048, 4096, 6144, 8192)),
        (16384, 1024, (256, 512, 1024, 2048, 4096, 8192, 12288, 16384)),
        # TP4 chunk=12288 (default step 3072 -> aligned step 3072): 8 capacities.
        (12288, 1024, (256, 512, 1024, 2048, 3072, 6144, 9216, 12288)),
        # Non-step-divisible chunks (short tail in Ignition default) still derive exact linear step.
        (4160, 1024, (256, 512, 1024, 2048, 3072, 4096, 4160)),
        (9728, 768, (256, 512, 768, 1536, 2304, 4608, 6912, 9216, 9728)),
        # Generic TP6/TP8-quantum schedules (alignment 1536 / 2048).
        (6144, 1536, (256, 512, 1024, 1536, 3072, 4608, 6144)),
        (12288, 1536, (256, 512, 1024, 1536, 3072, 6144, 9216, 12288)),
        (16384, 2048, (256, 512, 1024, 2048, 4096, 8192, 12288, 16384)),
        # Small and non-divisible chunk boundaries still terminate cleanly at chunk_size.
        (64, 768, (64,)),
        (256, 768, (256,)),
        (768, 768, (256, 512, 768)),
        (4096, 768, (256, 512, 768, 1536, 3072, 4096)),
    ],
)
def test_aligned_prefill_capacities_schedules(chunk, alignment, expected):
    caps = aligned_prefill_capacities(chunk, alignment=alignment)
    assert caps == expected
    assert caps[-1] == chunk
    assert list(caps) == sorted(set(caps))
    assert all(cap > 0 and cap % 64 == 0 for cap in caps)
    # Every intermediate capacity >= alignment is strictly divisible by alignment.
    assert all(cap % alignment == 0 for cap in caps[:-1] if cap >= alignment)
    # Rounding step up never exceeds the default catalog size when chunk is divisible by alignment.
    if chunk % alignment == 0:
        assert len(caps) <= len(ignition_prefill_capacities(chunk))


def test_aligned_prefill_capacities_validates_inputs():
    # When alignment is None or divides 512, delegate straight to Ignition unchanged.
    assert aligned_prefill_capacities(100, alignment=None) == ignition_prefill_capacities(100)
    assert aligned_prefill_capacities(100, alignment=512) == ignition_prefill_capacities(100)
    for bad_chunk in (0, -64, 63, 100, 1000, True, 4096.0):
        with pytest.raises(ValueError, match="chunk size"):
            aligned_prefill_capacities(bad_chunk, alignment=768)
    for bad_align in (0, -64, 32, 100, True, 768.0):
        with pytest.raises(ValueError, match="alignment"):
            aligned_prefill_capacities(4096, alignment=bad_align)


def _ds41_cfg(
    *,
    world: int,
    chunk: int,
    row_shard: bool,
    stream_overlap: bool = True,
    prompt_logprobs: bool = False,
    hosts: tuple[str, ...] | None = None,
    supported_worlds: tuple[int, ...] | None = None,
) -> DeepSeek41Config:
    base = DeepSeek41Config().parameters
    updates: dict[str, object] = {
        "prefill_chunk": chunk,
        "row_shard_prefill": row_shard,
        "stream_overlap": replace(base.stream_overlap, enabled=stream_overlap),
        "prompt_logprobs": replace(base.prompt_logprobs, enabled=prompt_logprobs),
    }
    if supported_worlds is not None:
        updates["row_shard_prefill_world_sizes"] = supported_worlds
    params = replace(base, **updates)
    devices = (0,) * world if hosts is not None else tuple(range(world))
    return DeepSeek41Config(devices=devices, hosts=hosts, parameters=params)


@pytest.mark.parametrize("chunk", [4096, 8192, 12288, 16384])
def test_deepseek41_tp4_row_shard_prefill_capacities_satisfy_dma_and_roce_divisibility(chunk):
    cfg = _ds41_cfg(world=4, chunk=chunk, row_shard=True, stream_overlap=True)
    dma_quantum = 2 * 4 * 128
    roce_quantum = 4 * 128
    caps = cfg.prefill_capacities
    assert caps[-1] == chunk
    assert list(caps) == sorted(set(caps))
    assert all(cap % 64 == 0 for cap in caps)
    assert len(caps) <= len(ignition_prefill_capacities(chunk))
    for cap in caps:
        if cap >= dma_quantum:
            assert cap % dma_quantum == 0, f"TP4 chunk={chunk}: {cap} misses row_shard_dma ({dma_quantum})"
            assert cap % roce_quantum == 0, f"TP4 chunk={chunk}: {cap} misses row_shard_roce ({roce_quantum})"

    # Disabled row_shard_prefill and non-overlapped TP4 (512-token quantum) keep Ignition defaults.
    plain = _ds41_cfg(world=4, chunk=chunk, row_shard=False)
    assert plain.prefill_capacities == ignition_prefill_capacities(chunk)
    no_overlap = _ds41_cfg(world=4, chunk=chunk, row_shard=True, stream_overlap=False)
    assert no_overlap.prefill_capacities == ignition_prefill_capacities(chunk)


def test_deepseek41_supported_world_sizes_dma_tokens_and_prompt_logprobs():
    assert DeepSeek41Config().parameters.row_shard_prefill_world_sizes == (4,)

    # TP4 chunk=4096: aligned schedule matches Ignition's 256..4096 buckets with half-chunk DMA sizing.
    tp4_4k = _ds41_cfg(world=4, chunk=4096, row_shard=True)
    assert tp4_4k.prefill_capacities == (256, 512, 1024, 2048, 3072, 4096)
    assert _prefill_dma_tokens(tp4_4k) == 2048

    # TP4 chunk=12288 aligns step 3072 to 1024-token quantum (8 capacities).
    tp4_12k = _ds41_cfg(world=4, chunk=12288, row_shard=True)
    assert tp4_12k.prefill_capacities == (256, 512, 1024, 2048, 3072, 6144, 9216, 12288)

    # With prompt_logprobs enabled, unscored prefill graphs stay aligned while DMA retains full sizing.
    tp4_4k_scored = _ds41_cfg(world=4, chunk=4096, row_shard=True, prompt_logprobs=True)
    assert tp4_4k_scored.prefill_capacities == tp4_4k.prefill_capacities
    assert _prefill_dma_tokens(tp4_4k_scored) == 4928

    # World sizes outside row_shard_prefill_world_sizes (e.g. TP6, cross-host TP3, and SM103 empty ())
    # preserve Ignition default capacities unchanged.
    tp6 = _ds41_cfg(world=6, chunk=6144, row_shard=True)
    assert tp6.prefill_capacities == ignition_prefill_capacities(6144)
    tp3_roce = _ds41_cfg(world=3, chunk=6144, row_shard=True, hosts=("h0", "h1", "h2"))
    assert tp3_roce.prefill_capacities == ignition_prefill_capacities(6144)
    sm103_like = _ds41_cfg(world=4, chunk=4096, row_shard=True, supported_worlds=())
    assert sm103_like.prefill_capacities == ignition_prefill_capacities(4096)


def _glm53_cfg(
    *,
    world: int,
    chunk: int,
    row_shard: bool,
    stream_overlap: bool = True,
    hosts: tuple[str, ...] | None = None,
) -> Glm53Config:
    base = Glm53Config().parameters
    params = replace(
        base,
        prefill_chunk=chunk,
        row_shard_prefill=row_shard,
        stream_overlap=replace(base.stream_overlap, enabled=stream_overlap),
    )
    devices = (0,) * world if hosts is not None else tuple(range(world))
    return Glm53Config(devices=devices, hosts=hosts, parameters=params)


def test_glm53_row_shard_prefill_capacities_align_pipelined_and_shard_rows():
    # Default (row_shard_prefill=False) retains Ignition's 4096 schedule.
    default_tp4 = _glm53_cfg(world=4, chunk=4096, row_shard=False)
    assert default_tp4.prefill_capacities == (256, 512, 1024, 2048, 3072, 4096)

    # TP4 with row_shard_prefill=True aligns >= 1024 to 2 * 4 * 128 = 1024 (_prefill_pipelined).
    sharded_tp4 = _glm53_cfg(world=4, chunk=4096, row_shard=True)
    assert sharded_tp4.prefill_capacities == (256, 512, 1024, 2048, 3072, 4096)
    assert all(cap % (2 * 4 * 128) == 0 for cap in sharded_tp4.prefill_capacities if cap >= 1024)
    assert all(cap % (4 * 128) == 0 for cap in sharded_tp4.prefill_capacities if cap >= 1024)

    # TP4 chunk=12288 aligns step 3072 to 1024-token quantum (8 capacities).
    sharded_tp4_12k = _glm53_cfg(world=4, chunk=12288, row_shard=True)
    assert sharded_tp4_12k.prefill_capacities == (256, 512, 1024, 2048, 3072, 6144, 9216, 12288)

    # TP4 without stream_overlap (quantum 512) and TP2 with/without overlap (quantum 512/256)
    # divide 512 and remain byte-identical to default catalogs across chunks including 6144.
    assert _glm53_cfg(world=4, chunk=4096, row_shard=True, stream_overlap=False).prefill_capacities == ignition_prefill_capacities(4096)
    assert _glm53_cfg(world=2, chunk=4096, row_shard=True, stream_overlap=True).prefill_capacities == ignition_prefill_capacities(4096)
    assert _glm53_cfg(world=2, chunk=6144, row_shard=True, stream_overlap=False).prefill_capacities == ignition_prefill_capacities(6144)

    # Multi-host RoCE TP4 cannot take _prefill_pipelined (DmaAllReduce only), so it uses the
    # 512-token _prefill_shard_rows quantum and retains default 1536/2560/3584 buckets.
    roce_tp4 = _glm53_cfg(
        world=4,
        chunk=4096,
        row_shard=True,
        stream_overlap=True,
        hosts=("h0", "h1", "h2", "h3"),
    )
    assert roce_tp4.prefill_capacities == ignition_prefill_capacities(4096)

    # GLM-5.3 row_shard_prefill_world_sizes only enables alignment on TP2/TP4.
    glm_worlds = Glm53Config().parameters.row_shard_prefill_world_sizes
    assert glm_worlds == (2, 4)
    assert row_shard_prefill_alignment(
        row_shard_prefill=True,
        world_size=3,
        stream_overlap=True,
        supported_world_sizes=glm_worlds,
    ) is None
