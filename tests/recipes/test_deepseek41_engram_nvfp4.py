# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Contract, quantization, tracing, and SM121 CUDA tests for DeepSeek V4.1 NVFP4 Engram."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from hyperflare_recipes.components.embedding_partition import EmbeddingHeadPartition
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.deepseek41.engram import Tables
from hyperflare_recipes.recipes.deepseek41.engram_nvfp4 import (
    ENGRAM_NVFP4_ENCODING,
    ENGRAM_NVFP4_GLOBAL_SCALE,
    ENGRAM_NVFP4_ROW_BYTES,
    ENGRAM_NVFP4_SCALE_BLOCK,
    ENGRAM_NVFP4_SCALE_BYTES,
    ENGRAM_NVFP4_WEIGHT_BYTES,
    PreparedNvfp4EngramLookup,
    _lookup_a2a_chunk_nvfp4_cpu,
    _lookup_nvfp4,
    _lookup_nvfp4_cpu,
    dequantize_fp8_e8m0_rows,
    dequantize_nvfp4_rows_cpu,
    engram_lookup_a2a_chunk_nvfp4,
    quantize_fp8_engram_chunk_to_nvfp4,
    quantize_fp8_engram_spans_to_nvfp4,
    run_lookup_a2a_chunk_nvfp4,
)
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters
from ignition.components.engram import EngramInputs
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope
from ignition.preparation.runtime_core import FileSource


def _cuda_enabled() -> bool:
    return (
        os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 12
    )


def _make_synthetic_fp8_engram(rows: int, *, seed: int = 7) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate realistic isotropic Gaussian Engram rows and pack them as FP8_E4M3_E8M0."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn((rows, 256), dtype=torch.float32, generator=gen) * 0.85
    blocks = x.reshape(rows, 8, 32)
    bmax = blocks.abs().amax(dim=-1).clamp(min=1e-6)
    exp = torch.ceil(torch.log2(bmax / 448.0)).clamp(-126, 127).to(torch.int32) + 127
    scale = torch.pow(2.0, (exp - 127).to(torch.float32))
    q = (blocks / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    w_u8 = q.view(torch.uint8).reshape(rows, 256).contiguous()
    s_u8 = exp.to(torch.uint8).contiguous()
    return w_u8, s_u8, dequantize_fp8_e8m0_rows(w_u8, s_u8)


def test_nvfp4_mse_optimal_quantizer_beats_naive_absmax_and_is_deterministic():
    w_u8, s_u8, ref = _make_synthetic_fp8_engram(512, seed=19)
    q_mse_w, q_mse_s = quantize_fp8_engram_chunk_to_nvfp4(w_u8, s_u8)
    q_mse_w2, q_mse_s2 = quantize_fp8_engram_chunk_to_nvfp4(w_u8, s_u8)
    assert torch.equal(q_mse_w, q_mse_w2)
    assert torch.equal(q_mse_s, q_mse_s2)
    assert q_mse_w.shape == (512, ENGRAM_NVFP4_WEIGHT_BYTES)
    assert q_mse_s.shape == (512, ENGRAM_NVFP4_SCALE_BYTES)

    q_naive_w, q_naive_s = quantize_fp8_engram_chunk_to_nvfp4(w_u8, s_u8, scale_factors=(1.0,))
    recon_mse = dequantize_nvfp4_rows_cpu(q_mse_w, q_mse_s)
    recon_naive = dequantize_nvfp4_rows_cpu(q_naive_w, q_naive_s)

    mse_opt = float(((ref - recon_mse) ** 2).mean().item())
    mse_naive = float(((ref - recon_naive) ** 2).mean().item())
    snr_opt_db = 10.0 * torch.log10((ref**2).mean() / ((ref - recon_mse) ** 2).mean()).item()
    snr_naive_db = 10.0 * torch.log10((ref**2).mean() / ((ref - recon_naive) ** 2).mean()).item()
    assert mse_opt < mse_naive * 0.90, f"expected >=10% MSE reduction, got {mse_opt:.6f} vs {mse_naive:.6f}"
    assert snr_opt_db > snr_naive_db + 0.5, f"expected >0.5 dB SNR gain, got {snr_opt_db:.2f} vs {snr_naive_db:.2f}"
    assert snr_opt_db > 19.0


def test_nvfp4_streaming_span_quantizer_matches_direct_quantization(tmp_path: Path):
    w_u8, s_u8, _ = _make_synthetic_fp8_engram(97, seed=42)
    src_w = tmp_path / "src_w.bin"
    src_s = tmp_path / "src_s.bin"
    src_w.write_bytes(b"\xaa" * 17 + w_u8.numpy().tobytes())
    src_s.write_bytes(b"\xbb" * 11 + s_u8.numpy().tobytes())

    spans = ((5, 29), (40, 91))
    out_w = tmp_path / "out_w.bin"
    out_s = tmp_path / "out_s.bin"
    fs_w, fs_s, packed_spans = quantize_fp8_engram_spans_to_nvfp4(
        FileSource(src_w, 17, w_u8.numel()),
        FileSource(src_s, 11, s_u8.numel()),
        spans=spans,
        out_weight_path=out_w,
        out_scale_path=out_s,
        device="cpu",
        chunk_rows=13,
    )
    assert packed_spans == ((0, 24), (24, 75))
    assert fs_w.nbytes == 75 * ENGRAM_NVFP4_WEIGHT_BYTES
    assert fs_s.nbytes == 75 * ENGRAM_NVFP4_SCALE_BYTES

    expected_w_parts, expected_s_parts = [], []
    for a, b in spans:
        qw, qs = quantize_fp8_engram_chunk_to_nvfp4(w_u8[a:b], s_u8[a:b])
        expected_w_parts.append(qw)
        expected_s_parts.append(qs)
    expected_w = torch.cat(expected_w_parts, dim=0)
    expected_s = torch.cat(expected_s_parts, dim=0)

    got_w = torch.frombuffer(bytearray(out_w.read_bytes()), dtype=torch.uint8).reshape(75, ENGRAM_NVFP4_WEIGHT_BYTES)
    got_s = torch.frombuffer(bytearray(out_s.read_bytes()), dtype=torch.uint8).reshape(75, ENGRAM_NVFP4_SCALE_BYTES)
    assert torch.equal(got_w, expected_w)
    assert torch.equal(got_s, expected_s)


def test_deepseek41_parameters_engram_quantization_flag_and_sm103_rejection():
    default_params = DeepSeek41Parameters()
    assert default_params.engram_quantization == "fp8"
    assert DeepSeek41Parameters(engram_quantization="nvfp4").engram_quantization == "nvfp4"

    field = DeepSeek41Parameters.__dataclass_fields__["engram_quantization"]
    spec = next(iter(field.metadata.values()))
    assert spec.flag == "--engram-quantization"
    assert spec.scope is ParameterScope.COMBINE

    with pytest.raises(ValueError, match="engram_quantization"):
        DeepSeek41Parameters(engram_quantization="int2")

    sm103_ctx = ParameterContext(gpus=(SimpleNamespace(capability=(10, 3)),))
    with pytest.raises(UsageError, match="SM103"):
        DeepSeek41Parameters(engram_quantization="nvfp4").validate(sm103_ctx)

    sm121_ctx = ParameterContext(gpus=(SimpleNamespace(capability=(12, 1)),))
    DeepSeek41Parameters(engram_quantization="nvfp4").validate(sm121_ctx)


@pytest.mark.parametrize("world_size,lcm_shards", [(1, None), (2, 2), (2, 4), (3, None)])
def test_tables_export_metadata_and_resident_catalog_nvfp4_and_cleanup(
    tmp_path: Path, world_size: int, lcm_shards: int | None
):
    # Build tiny synthetic geometry with 24 heads per layer (2 layers: 1 and 14).
    layer_ids = (1, 14)
    primes_per_layer = tuple(tuple(3 + (i % 5) for i in range(24)) for _ in layer_ids)
    offsets_per_layer = []
    num_embeddings = []
    for primes in primes_per_layer:
        cur = 0
        offs = []
        for p in primes:
            offs.append(cur)
            cur += p
        offsets_per_layer.append(tuple(offs))
        num_embeddings.append(cur)
    geometry = SimpleNamespace(
        layer_ids=layer_ids,
        num_embeddings=tuple(num_embeddings),
        offsets=tuple(offsets_per_layer),
        primes=primes_per_layer,
        multipliers=tuple(tuple(11 + i for i in range(24)) for _ in layer_ids),
        compressed_vocab_size=4,
    )

    tempdir_path = tmp_path / f"td_{world_size}_{lcm_shards}"
    tempdir_path.mkdir()

    class _FakeTempDir:
        def __init__(self, path: Path):
            self.name = str(path)
            self.cleaned = False

        def cleanup(self):
            self.cleaned = True

    td = _FakeTempDir(tempdir_path)
    sources = {}
    inputs = {}
    mailboxes = {}
    row_mapping = {}
    staged_heads = 24 // world_size if world_size > 1 else 24
    timings = SimpleNamespace(buffers=lambda: {})
    for ordinal, layer in enumerate(layer_ids):
        rows = num_embeddings[ordinal]
        w_path = tempdir_path / f"l{layer}.w"
        s_path = tempdir_path / f"l{layer}.s"
        w_path.write_bytes(bytes(rows * ENGRAM_NVFP4_WEIGHT_BYTES))
        s_path.write_bytes(bytes(rows * ENGRAM_NVFP4_SCALE_BYTES))
        sources[layer] = (
            FileSource(w_path, 0, rows * ENGRAM_NVFP4_WEIGHT_BYTES),
            FileSource(s_path, 0, rows * ENGRAM_NVFP4_SCALE_BYTES),
        )
        part = EmbeddingHeadPartition.for_rank(offsets_per_layer[ordinal], rows, 0, world_size, lcm_shards=lcm_shards)
        row_mapping[layer] = torch.tensor(part.row_mapping, dtype=torch.int64)
        inputs[layer] = EngramInputs(
            torch.zeros((4 * staged_heads, ENGRAM_NVFP4_WEIGHT_BYTES), dtype=torch.uint8),
            torch.zeros((4 * staged_heads, ENGRAM_NVFP4_SCALE_BYTES), dtype=torch.uint8),
            torch.full((4, staged_heads), -1, dtype=torch.int64),
            SimpleNamespace(cuda_event=1),
            timings,
            ordinal,
        )
        mailboxes[layer] = SimpleNamespace(device_view=torch.zeros(4 * staged_heads + 1, dtype=torch.int64))

    tables = Tables(
        geometry=geometry,
        token_map=(0, 1, 2, 3),
        sources=sources,
        inputs=inputs,
        mailboxes=mailboxes,
        sequence=torch.zeros(1, dtype=torch.int64),
        shard=TensorParallelShard(0, world_size),
        row_mapping=row_mapping,
        columns=torch.arange(staged_heads * 256, dtype=torch.int64),
        lcm_shards=lcm_shards,
        encoding=ENGRAM_NVFP4_ENCODING,
        global_scale=ENGRAM_NVFP4_GLOBAL_SCALE,
        _tempdir=td,
    )
    assert tables.is_nvfp4
    assert tables.row_bytes == ENGRAM_NVFP4_ROW_BYTES == 144

    meta = tables.export_metadata()
    assert len(meta["tables"]) == 2
    for ordinal, tbl in enumerate(meta["tables"]):
        assert tbl["encoding"] == ENGRAM_NVFP4_ENCODING
        assert tbl["scale_block"] == ENGRAM_NVFP4_SCALE_BLOCK == 16
        assert tbl["embedding_width"] == 256
        assert tbl["global_scale"] == pytest.approx(ENGRAM_NVFP4_GLOBAL_SCALE)
        if world_size == 1 and lcm_shards is None:
            assert sum(seg["nbytes"] for seg in tbl["weights"]) == num_embeddings[ordinal] * 128
            assert sum(seg["nbytes"] for seg in tbl["scales"]) == num_embeddings[ordinal] * 16
        else:
            shards = tbl["shards"]
            assert sum(s["rows"] for s in shards) == num_embeddings[ordinal]
            assert sum(seg["nbytes"] for s in shards for seg in s["weights"]) == num_embeddings[ordinal] * 128
            assert sum(seg["nbytes"] for s in shards for seg in s["scales"]) == num_embeddings[ordinal] * 16

    cat = tables.resident_catalog()
    for tbl in cat["tables"]:
        assert [plane["row_bytes"] for plane in tbl["planes"]] == [128, 16]

    tables.close()
    assert td.cleaned
    # Repeated close is idempotent.
    tables.close()


def test_nvfp4_engram_custom_ops_trace_under_fake_tensor_mode():
    graphs = []

    def backend(module, examples):
        graphs.append(module)
        return module.forward

    with FakeTensorMode():
        src = torch.empty((4, 16), dtype=torch.bfloat16)
        w = torch.empty((4 * 12, 128), dtype=torch.uint8)
        s = torch.empty((4 * 12, 16), dtype=torch.uint8)
        h = torch.empty((4, 12), dtype=torch.int64)
        cnt = torch.empty((1,), dtype=torch.int32)
        out = torch.empty((4, 12 * 256), dtype=torch.bfloat16)
        ts = torch.empty((2, 2), dtype=torch.int64)
        frame = torch.empty((1,), dtype=torch.int32)
        bi = torch.empty((1,), dtype=torch.int32)
        bo = torch.empty((1,), dtype=torch.int32)
        out_a2a = torch.empty((2, 2, 12 * 256), dtype=torch.bfloat16)

        def fn(src_t, w_t, s_t, h_t, cnt_t, out_t, ts_t, fr_t, bi_t, bo_t, a2a_t):
            _lookup_nvfp4(src_t, w_t, s_t, h_t, cnt_t, out_t, ts_t, fr_t, bi_t, bo_t, 0, -1, 1000, 0, 0.03125)
            engram_lookup_a2a_chunk_nvfp4(
                src_t, w_t, s_t, h_t, cnt_t, cnt_t, a2a_t,
                0, 2, 2, 4, 2, 12, 12, 1000, False, 0.03125,
            )
            return out_t, a2a_t

        compiled = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
        o1, o2 = compiled(src, w, s, h, cnt, out, ts, frame, bi, bo, out_a2a)
        assert o1.shape == (4, 12 * 256)
        assert o2.shape == (2, 2, 12 * 256)
    assert len(graphs) == 1
    targets = {node.target for node in graphs[0].graph.nodes}
    assert torch.ops.flare.staged_engram_nvfp4.default in targets
    assert torch.ops.flare.engram_lookup_a2a_chunk_nvfp4.default in targets


@pytest.mark.skipif(
    not _cuda_enabled(),
    reason="Requires SM120/SM121 CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
@pytest.mark.parametrize("heads", [12, 24])
def test_nvfp4_compact_lookup_triton_and_cuda_graph_parity_cuda(heads: int):
    dev = torch.device("cuda:0")
    tokens = 16
    table_rows = 1000
    w_fp8, s_fp8, _ = _make_synthetic_fp8_engram(tokens * heads, seed=100 + heads)
    qw_cpu, qs_cpu = quantize_fp8_engram_chunk_to_nvfp4(w_fp8, s_fp8)

    hashes_cpu = torch.randint(0, table_rows, (tokens, heads), dtype=torch.int64)
    # Include negative and out-of-range hash rows to verify inactive masking.
    hashes_cpu[0, 0] = -1
    hashes_cpu[2, heads - 1] = table_rows + 5
    count_cpu = torch.tensor([11], dtype=torch.int32)

    ref = torch.full((tokens, heads * 256), float("nan"), dtype=torch.bfloat16)
    _lookup_nvfp4_cpu(qw_cpu, qs_cpu, hashes_cpu, count_cpu, ref, table_rows, ENGRAM_NVFP4_GLOBAL_SCALE)

    qw = qw_cpu.to(dev)
    qs = qs_cpu.to(dev)
    hashes = hashes_cpu.to(dev)
    count = count_cpu.to(dev)
    out = torch.full((tokens, heads * 256), float("nan"), dtype=torch.bfloat16, device=dev)
    src = torch.zeros(1, dtype=torch.bfloat16, device=dev)
    ts = torch.zeros((2, 2), dtype=torch.int64, device=dev)
    frame = torch.zeros(1, dtype=torch.int32, device=dev)
    bi = torch.zeros(1, dtype=torch.int32, device=dev)
    bo = torch.zeros(1, dtype=torch.int32, device=dev)

    ready_ev = torch.cuda.Event(external=True)
    ready_ev.record(torch.cuda.current_stream(dev))
    ev_handle = int(ready_ev.cuda_event)
    _lookup_nvfp4(src, qw, qs, hashes, count, out, ts, frame, bi, bo, 0, -1, table_rows, ev_handle, ENGRAM_NVFP4_GLOBAL_SCALE)
    torch.cuda.synchronize()
    assert torch.equal(out.cpu(), ref)

    # CUDAGraph capture & replay parity
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _lookup_nvfp4(
            src, qw, qs, hashes, count, out, ts, frame, bi, bo, 0, -1, table_rows, ev_handle, ENGRAM_NVFP4_GLOBAL_SCALE
        )
    out.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out.cpu(), ref)


@pytest.mark.skipif(
    not _cuda_enabled(),
    reason="Requires SM120/SM121 CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
@pytest.mark.parametrize(
    "world,local_heads,staged_heads,chunk_rows,shard_rows,half_tokens,r_splits",
    [
        (2, 12, 12, 3, 4, 8, (0, 0, 0)),
        (3, 8, 8, 3, 4, 10, (4, 3, 3)),
    ],
)
def test_nvfp4_a2a_chunk_triton_and_cuda_graph_parity_cuda(
    world: int,
    local_heads: int,
    staged_heads: int,
    chunk_rows: int,
    shard_rows: int,
    half_tokens: int,
    r_splits: tuple[int, int, int],
):
    dev = torch.device("cuda:0")
    tokens = half_tokens * 2
    table_rows = 500
    w_fp8, s_fp8, _ = _make_synthetic_fp8_engram(tokens * staged_heads, seed=300 + world)
    qw_cpu, qs_cpu = quantize_fp8_engram_chunk_to_nvfp4(w_fp8, s_fp8)
    hashes_cpu = torch.randint(0, table_rows, (tokens, staged_heads), dtype=torch.int64)
    hashes_cpu[1, 0] = -1
    hashes_cpu[3, staged_heads - 1] = table_rows + 1
    count_cpu = torch.tensor([tokens - 2], dtype=torch.int32)
    rank_cpu = torch.tensor([0], dtype=torch.int32)

    ref = torch.full((world, chunk_rows, local_heads * 256), float("nan"), dtype=torch.bfloat16)
    _lookup_a2a_chunk_nvfp4_cpu(
        qw_cpu, qs_cpu, hashes_cpu, count_cpu, rank_cpu, ref,
        begin=1, chunk_rows=chunk_rows, shard_rows=shard_rows, half_tokens=half_tokens,
        world=world, local_heads=local_heads, staged_heads=staged_heads, table_rows=table_rows,
        strided_rank=False, global_scale=ENGRAM_NVFP4_GLOBAL_SCALE,
        rank_splits=r_splits if r_splits[0] > 0 else None,
    )

    qw, qs, hashes, count, rank_t = (
        qw_cpu.to(dev), qs_cpu.to(dev), hashes_cpu.to(dev), count_cpu.to(dev), rank_cpu.to(dev)
    )
    out = torch.full((world, chunk_rows, local_heads * 256), float("nan"), dtype=torch.bfloat16, device=dev)
    run_lookup_a2a_chunk_nvfp4(
        qw, qs, hashes, count, rank_t, out,
        1, chunk_rows, shard_rows, half_tokens, world, local_heads, staged_heads, table_rows,
        False, ENGRAM_NVFP4_GLOBAL_SCALE, r_splits[0], r_splits[1], r_splits[2],
    )
    torch.cuda.synchronize()
    assert torch.equal(out.cpu(), ref)

    # CUDAGraph capture & replay parity
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run_lookup_a2a_chunk_nvfp4(
            qw, qs, hashes, count, rank_t, out,
            1, chunk_rows, shard_rows, half_tokens, world, local_heads, staged_heads, table_rows,
            False, ENGRAM_NVFP4_GLOBAL_SCALE, r_splits[0], r_splits[1], r_splits[2],
        )
    out.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out.cpu(), ref)


def test_tables_nvfp4_peer_rank_rejects_full_export_metadata_and_staged_sig_differs(tmp_path: Path):
    from hyperflare_recipes.recipes.deepseek41.staged import _engram_obj_sig

    layer_ids = (1,)
    primes = (tuple(3 + (i % 5) for i in range(24)),)
    cur = 0
    offs = []
    for pr in primes[0]:
        offs.append(cur)
        cur += pr
    geometry = SimpleNamespace(
        layer_ids=layer_ids,
        num_embeddings=(cur,),
        offsets=(tuple(offs),),
        primes=primes,
        multipliers=(tuple(11 + i for i in range(24)),),
        compressed_vocab_size=4,
    )
    w_path = tmp_path / "l1_r1.w"
    s_path = tmp_path / "l1_r1.s"
    w_path.write_bytes(bytes(10 * ENGRAM_NVFP4_WEIGHT_BYTES))
    s_path.write_bytes(bytes(10 * ENGRAM_NVFP4_SCALE_BYTES))
    part = EmbeddingHeadPartition.for_rank(tuple(offs), cur, 1, 2)
    timings = SimpleNamespace(
        buffers=lambda: {},
        timestamps=torch.zeros((2, 3), dtype=torch.int64),
        frame=torch.zeros(1, dtype=torch.int32),
    )
    inp = EngramInputs(
        torch.zeros((4 * 12, ENGRAM_NVFP4_WEIGHT_BYTES), dtype=torch.uint8),
        torch.zeros((4 * 12, ENGRAM_NVFP4_SCALE_BYTES), dtype=torch.uint8),
        torch.full((4, 12), -1, dtype=torch.int64),
        SimpleNamespace(cuda_event=1),
        timings,
        0,
    )
    tables_r1 = Tables(
        geometry=geometry,
        token_map=(0, 1, 2, 3),
        sources={1: (FileSource(w_path, 0, 10 * 128), FileSource(s_path, 0, 10 * 16))},
        inputs={1: inp},
        mailboxes={1: SimpleNamespace(device_view=torch.zeros(49, dtype=torch.int64))},
        sequence=torch.zeros(1, dtype=torch.int64),
        shard=TensorParallelShard(1, 2),
        row_mapping={1: torch.tensor(part.row_mapping, dtype=torch.int64)},
        columns=torch.arange(12 * 256, dtype=torch.int64),
        encoding=ENGRAM_NVFP4_ENCODING,
        global_scale=ENGRAM_NVFP4_GLOBAL_SCALE,
    )
    with pytest.raises(RuntimeError, match="rank 0"):
        tables_r1.export_metadata()

    lookup = PreparedNvfp4EngramLookup(
        inp,
        torch.zeros((4, 12 * 256), dtype=torch.bfloat16),
        torch.tensor([2], dtype=torch.int32),
        layer=1,
        geometry=geometry,
    )
    sess = SimpleNamespace()
    lookup.functional(session=sess)
    lookup.functional(session=sess)
    with pytest.raises(ValueError, match="explicit count"):
        lookup(torch.zeros((4, 16), dtype=torch.bfloat16))

    eng_nvfp4 = SimpleNamespace(lookup=lookup)
    eng_fp8 = SimpleNamespace(lookup=SimpleNamespace())
    assert _engram_obj_sig(eng_nvfp4) != _engram_obj_sig(eng_fp8)
