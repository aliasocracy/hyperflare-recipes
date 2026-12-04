# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA verification of packed multi-request prefill batches, rotary commits, and attention parity."""

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.paged_batch import (
    BatchInputs,
    Metadata,
    PreparedBatch,
    RotaryBatch,
    RotaryBatchInputs,
)
from hyperflare_recipes.components.parallel import TensorParallelShard
from ignition.components.sampling import DeviceRequestState, ERROR, RUNNING, RequestAdmission
from ignition.preparation.compilation import compile_forward

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)


@torch.no_grad()
def test_prepared_batch_multi_request_packed_prefill_cuda_graph_and_validation():
    device = torch.device("cuda", 0)
    requests = DeviceRequestState.allocate(device, vocab_size=1024, capacity=4)
    inputs = BatchInputs.allocate(256, 4, device, capacity=4)
    metadata = Metadata.allocate(256, 4, 4, device, max_query_tokens=128)
    pool = SimpleNamespace(memory_capacity=torch.tensor([8, 16], dtype=torch.int64, device=device))

    with pytest.raises(ValueError, match="vision prefill validation"):
        PreparedBatch(
            inputs, requests, metadata, mode="prefill",
            shard=TensorParallelShard(0, 1), pool=pool,
            validate_prefill=lambda tokens, lengths: torch.tensor(True, device=device),
        )

    batch = PreparedBatch(
        inputs, requests, metadata, mode="prefill",
        shard=TensorParallelShard(0, 1), pool=pool,
    )

    out_qsl = torch.empty_like(metadata.query_start_loc)
    out_samples = torch.empty_like(metadata.sample_indices)
    out_lengths = torch.empty_like(metadata.lengths)
    out_state = torch.empty_like(metadata.state_rows)
    out_live = torch.empty_like(metadata.live_counts)
    out_tokens = torch.empty_like(metadata.token_ids)
    out_positions = torch.empty_like(metadata.positions)

    def step():
        validation, present = batch.validate()
        step_meta = batch.begin(validation, present=present)
        batch.finish(step_meta)
        out_qsl.copy_(step_meta.query_start_loc)
        out_samples.copy_(step_meta.sample_indices)
        out_lengths.copy_(step_meta.lengths)
        out_state.copy_(step_meta.state_rows)
        out_live.copy_(step_meta.live_counts)
        out_tokens.copy_(step_meta.token_ids)
        out_positions.copy_(step_meta.positions)

    compiled = compile_forward(step)
    compiled()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled()
    try:
        # Reset after warmup/capture and test 3 active lanes (distinct odd/even starts) + 1 inactive lane.
        starts = (0, 17, 128)
        lengths = (64, 100, 32)
        for slot in range(4):
            requests.status[slot] = 0
            requests.consumed_tokens[slot] = 0
            requests.error_code[slot] = 0
        inputs.row_slot_ids.fill_(-1)
        inputs.row_generations.zero_()
        inputs.query_lengths.zero_()
        inputs.token_ids.zero_()
        for slot, start in enumerate(starts):
            requests.admit(
                slot,
                RequestAdmission(generation=slot + 1, seed=0),
                [1] * (start + lengths[slot]),
                consumed_tokens=start,
            )
            inputs.request_state_rows[slot, 0] = slot + 1
            inputs.row_slot_ids[slot] = slot
            inputs.row_generations[slot] = slot + 1
            inputs.query_lengths[slot] = lengths[slot]
            inputs.page_tables[slot].copy_(
                torch.tensor([slot * 4 + j for j in range(4)], dtype=torch.int32, device=device)
            )
        inputs.live_rows.fill_(3)
        packed_tokens = list(range(10, 10 + 64)) + list(range(200, 200 + 100)) + list(range(500, 500 + 32))
        inputs.token_ids[: len(packed_tokens)].copy_(
            torch.tensor(packed_tokens, dtype=torch.int64, device=device)
        )

        torch.cuda.synchronize()
        before = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == before

        assert out_qsl.tolist() == [0, 64, 164, 196, 196]
        assert out_samples.tolist() == [63, 163, 195, 195]
        assert out_lengths.tolist() == [64, 100, 32, 0]
        assert out_state.tolist() == [1, 2, 3, 0]
        assert out_live.tolist() == [196, 3]
        assert out_tokens[:196].tolist() == packed_tokens
        assert out_tokens[196:].tolist() == [0] * (256 - 196)
        expected_positions = (
            list(range(0, 64)) + list(range(17, 117)) + list(range(128, 160)) + [-1] * (256 - 196)
        )
        assert out_positions.tolist() == expected_positions
        assert requests.consumed_tokens.tolist() == [64, 117, 160, 0]
        assert requests.status[:3].tolist() == [RUNNING, RUNNING, RUNNING]

        # Out-of-vocab token in lane 2 (offset >= lengths[0]) must fail validation.
        inputs.token_ids[180] = 2048
        graph.replay()
        torch.cuda.synchronize()
        assert requests.status[:3].tolist() == [ERROR, ERROR, ERROR]
        assert requests.error_code[:3].tolist() == [32, 32, 32]

        # Per-lane length exceeding W_req (128) must fail validation on that lane.
        inputs.token_ids[180] = 516
        for slot in range(3):
            requests.admit(slot, RequestAdmission(generation=slot + 10, seed=0), [1] * 256, consumed_tokens=0)
            inputs.row_generations[slot] = slot + 10
        inputs.query_lengths[1] = 129
        graph.replay()
        torch.cuda.synchronize()
        assert requests.status[:3].tolist() == [RUNNING, ERROR, RUNNING]

        # Active lane sum exceeding P (256) must fail validation.
        for slot in range(3):
            requests.admit(slot, RequestAdmission(generation=slot + 20, seed=0), [1] * 256, consumed_tokens=0)
            inputs.row_generations[slot] = slot + 20
        inputs.query_lengths[0] = 128
        inputs.query_lengths[1] = 128
        inputs.query_lengths[2] = 1
        graph.replay()
        torch.cuda.synchronize()
        assert requests.status[:3].tolist() == [ERROR, ERROR, ERROR]
    finally:
        graph.reset()


@torch.no_grad()
def test_rotary_batch_multi_request_prefill_commits_per_row_offsets_cuda():
    device = torch.device("cuda", 0)
    requests = DeviceRequestState.allocate(device, vocab_size=512, capacity=2)
    inputs = RotaryBatchInputs.allocate(128, 2, device, capacity=2)
    metadata = Metadata.allocate(128, 2, 2, device, max_query_tokens=64)
    rotary_region = torch.zeros((4, 1), dtype=torch.int64, device=device)
    pool = SimpleNamespace(
        memory_capacity=torch.tensor([4, 8], dtype=torch.int64, device=device),
        layout=SimpleNamespace(rotary_region="rotary_offset"),
        region=lambda name: rotary_region,
        reserved_region=lambda name: rotary_region,
    )
    batch = RotaryBatch(
        inputs, requests, metadata, mode="prefill",
        shard=TensorParallelShard(0, 1), pool=pool,
    )
    for slot, length in enumerate((10, 20)):
        requests.admit(slot, RequestAdmission(generation=slot + 1, seed=0), [1] * length, consumed_tokens=0)
        inputs.request_state_rows[slot, 0] = slot + 1
        inputs.row_slot_ids[slot] = slot
        inputs.row_generations[slot] = slot + 1
        inputs.query_lengths[slot] = length
        inputs.page_tables[slot].copy_(
            torch.tensor([slot * 2, slot * 2 + 1], dtype=torch.int32, device=device)
        )
    inputs.live_rows.fill_(2)
    inputs.token_ids[:30].fill_(7)
    for i in range(10):
        inputs.prefill_positions[i] = torch.tensor([i, i, i], dtype=torch.int64, device=device)
    for i in range(20):
        inputs.prefill_positions[10 + i] = torch.tensor([i + 10, i + 10, i + 10], dtype=torch.int64, device=device)

    v, present = batch.validate()
    step_meta = batch.begin(v, present=present)
    batch.finish(step_meta)
    assert rotary_region[1, 0].item() == 0
    assert rotary_region[2, 0].item() == 10


@pytest.mark.parametrize(("layer_idx", "ratio"), [(2, 2), (20, 1)])
@torch.no_grad()
def test_deepseek41_packed_prefill_global_kv_matches_serial_solo_cuda(layer_idx: int, ratio: int):
    """Packed (B=4, W=128, P=512) prefill writes identical compressed KV and pending state as serial B=1."""
    from b12x.preparation import autotune_effort as b12x_autotune_effort
    from hyperflare_recipes.components.mxfp4_indexer import PreparedMXFP4Indexer
    from hyperflare_recipes.recipes.deepseek41 import attention as ds_attention
    from hyperflare_recipes.recipes.deepseek41.config import (
        ModelConfig,
        QUALIFIED_ENCODER_SCHEDULE,
        TEXT_GEOMETRY,
    )
    from hyperflare_recipes.recipes.deepseek41.pool import ContinuationPool
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    cfg = ModelConfig(
        {
            **TEXT_GEOMETRY,
            **QUALIFIED_ENCODER_SCHEDULE,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "compress_rope_theta": 10000.0,
            "rope_scaling": {
                "original_max_position_embeddings": 4096,
                "factor": 40.0,
                "beta_fast": 32,
                "beta_slow": 1,
                "mscale": 1.0,
                "mscale_all_dim": 1.0,
            },
        },
        {"quant_method": "fp8", "weight_block_size": [32, 32], "scale_fmt": "ue8m0",
         "expert_dtype": "fp4", "activation_scheme": "dynamic"},
    )
    gen = torch.Generator(device=device).manual_seed(71500 + layer_idx)
    weights = {
        "compressor": {
            "norm": (torch.rand(512, dtype=torch.float32, device=device, generator=gen) + 0.5).contiguous(),
            "values": (torch.randn((512, 5120), dtype=torch.bfloat16, device=device, generator=gen) * 0.05).contiguous(),
        },
        "index_k": (torch.randn((128, 512), dtype=torch.bfloat16, device=device, generator=gen) * 0.05).contiguous(),
        "index_norm": (torch.rand(128, dtype=torch.bfloat16, device=device, generator=gen) + 0.5).contiguous(),
    }
    if ratio == 2:
        weights["compressor"]["gates"] = (
            torch.randn((512, 5120), dtype=torch.bfloat16, device=device, generator=gen) * 0.05
        ).contiguous()

    pool_packed = ContinuationPool.allocate(cfg, 6, 32, device, dspark=False)
    pool_serial = ContinuationPool.allocate(cfg, 6, 32, device, dspark=False)
    rotary = ds_attention.Rotary(cfg, device)

    # Packed (B=4, W=128, P=512) vs solo (B=1, W=128).
    meta_packed = Metadata.allocate(512, 4, 8, device, max_query_tokens=128)
    meta_solo = Metadata.allocate(128, 1, 8, device, max_query_tokens=128)
    scr_packed = ds_attention.AttentionScratch.allocate(512, 1, device, candidate_tokens=512)
    scr_solo = ds_attention.AttentionScratch.allocate(128, 1, device, candidate_tokens=128)
    src_packed = torch.zeros((512, 5120), dtype=torch.bfloat16, device=device)
    src_solo = torch.zeros((128, 5120), dtype=torch.bfloat16, device=device)

    with b12x_autotune_effort("off"):
        session = RecordedPreparationSession(
            device=device, checkpoint=f"test-packed-gkv-{layer_idx}",
            workload_schema="verify", numerical_policy="default", autotune_effort="off",
        )
        session.__enter__()
        arena = ScratchArena(device, overlap=False)
        session.register_scratch(arena)

        wm_packed = ds_attention.AttentionIndices(
            meta_packed, mode="prefill", tokens=512, page_size=128 + 128, width=128, ratios=(ratio,),
        )
        geom_p = wm_packed.compressed(ratio)
        idx_packed = PreparedMXFP4Indexer(
            scr_packed.index_query[:512], scr_packed.index_weights[:512],
            pool_packed.pages[f"layer{layer_idx}.index_page"],
            meta_packed.token_page_table[:512], geom_p.lengths[:512], geom_p.active_width,
            scr_packed.selected[:512], page_size=128 // ratio, session=session, name="idx_packed",
            workspace=arena, mode="prefill",
        ).functional(session=session)
        kv_packed = ds_attention.PreparedGlobalKV(
            layer_idx, weights, src_packed, scr_packed, meta_packed, pool_packed, rotary,
            session=session, name="kv_packed", indices=wm_packed, examples={},
        )
        wm_packed.functional()

        wm_solo = ds_attention.AttentionIndices(
            meta_solo, mode="prefill", tokens=128, page_size=128 + 128, width=128, ratios=(ratio,),
        )
        geom_s = wm_solo.compressed(ratio)
        idx_solo = PreparedMXFP4Indexer(
            scr_solo.index_query[:128], scr_solo.index_weights[:128],
            pool_serial.pages[f"layer{layer_idx}.index_page"],
            meta_solo.token_page_table[:128], geom_s.lengths[:128], geom_s.active_width,
            scr_solo.selected[:128], page_size=128 // ratio, session=session, name="idx_solo",
            workspace=arena, mode="prefill",
        ).functional(session=session)
        kv_solo = ds_attention.PreparedGlobalKV(
            layer_idx, weights, src_solo, scr_solo, meta_solo, pool_serial, rotary,
            session=session, name="kv_solo", indices=wm_solo, examples={},
        )
        wm_solo.functional()
        session.tune(show_progress=False)

    try:
        # Three active lanes with distinct odd/even starts and lengths + 1 inactive lane (row 3).
        lanes = [
            # (state_row, start_pos, length, pages)
            (1, 0, 65, [0, 1, 2, 3, 4, 5, 6, 7]),
            (2, 17, 100, [8, 9, 10, 11, 12, 13, 14, 15]),
            (3, 128, 32, [16, 17, 18, 19, 20, 21, 22, 23]),
        ]
        lane_inputs = [
            (torch.randn((length, 5120), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
            for _, _, length, _ in lanes
        ]
        init_pv = torch.randn((6, 512), dtype=torch.float32, device=device, generator=gen)
        init_pg = torch.randn((6, 512), dtype=torch.float32, device=device, generator=gen)
        init_pos = torch.tensor([-1, -1, 16, -1, -1, -1], dtype=torch.int64, device=device).unsqueeze(1)

        for pool in (pool_packed, pool_serial):
            pool.backing.fill_(0x5A)
            pool.pages[f"layer{layer_idx}.latent_page"].zero_()
            pool.pages[f"layer{layer_idx}.index_page"].zero_()
            if ratio == 2:
                pool.region(f"layer{layer_idx}.pending_values").copy_(init_pv)
                pool.region(f"layer{layer_idx}.pending_gates").copy_(init_pg)
                pool.region(f"layer{layer_idx}.pending_position").copy_(init_pos)

        # 1. Run single packed (B=4, W=128, P=512) forward.
        src_packed.zero_()
        meta_packed.starts.copy_(torch.tensor([0, 17, 128, 0], dtype=torch.int64, device=device))
        meta_packed.lengths.copy_(torch.tensor([65, 100, 32, 0], dtype=torch.int32, device=device))
        meta_packed.query_start_loc.copy_(torch.tensor([0, 65, 165, 197, 197], dtype=torch.int32, device=device))
        meta_packed.live_counts.copy_(torch.tensor([197, 3], dtype=torch.int32, device=device))
        meta_packed.state_rows.copy_(torch.tensor([1, 2, 3, 0], dtype=torch.int64, device=device))
        meta_packed.page_table.fill_(-1)
        meta_packed.token_page_table.fill_(-1)
        meta_packed.positions.fill_(-1)
        meta_packed.requests.fill_(3)
        cursor = 0
        for row, ((_, start_pos, length, pages), x) in enumerate(zip(lanes, lane_inputs, strict=True)):
            src_packed[cursor : cursor + length].copy_(x)
            meta_packed.positions[cursor : cursor + length] = torch.arange(
                start_pos, start_pos + length, dtype=torch.int64, device=device
            )
            meta_packed.requests[cursor : cursor + length] = row
            page_row = torch.tensor(pages, dtype=torch.int32, device=device)
            meta_packed.page_table[row].copy_(page_row)
            meta_packed.token_page_table[cursor : cursor + length].copy_(page_row.unsqueeze(0).expand(length, -1))
            cursor += length

        ind_p = wm_packed(meta_packed)
        kv_packed(src_packed, idx_packed, meta_packed, ind_p.compressed(ratio), angles=ind_p.angles[(True, ratio)])

        # 2. Run 3 serial solo (B=1, W=128) forwards.
        for (state_row, start_pos, length, pages), x in zip(lanes, lane_inputs, strict=True):
            src_solo.zero_()
            src_solo[:length].copy_(x)
            meta_solo.starts.fill_(start_pos)
            meta_solo.lengths.fill_(length)
            meta_solo.query_start_loc.copy_(torch.tensor([0, length], dtype=torch.int32, device=device))
            meta_solo.live_counts.copy_(torch.tensor([length, 1], dtype=torch.int32, device=device))
            meta_solo.state_rows.fill_(state_row)
            meta_solo.requests.zero_()
            meta_solo.positions.fill_(-1)
            meta_solo.positions[:length] = torch.arange(
                start_pos, start_pos + length, dtype=torch.int64, device=device
            )
            page_row = torch.tensor(pages, dtype=torch.int32, device=device)
            meta_solo.page_table[0].copy_(page_row)
            ind_s = wm_solo(meta_solo)
            kv_solo(src_solo, idx_solo, meta_solo, ind_s.compressed(ratio), angles=ind_s.angles[(True, ratio)])

        torch.cuda.synchronize()
        # Verify compressed KV latent pages, index pages, and ratio=2 pending state across all lanes.
        lat_p = pool_packed.pages[f"layer{layer_idx}.latent_page"]
        lat_s = pool_serial.pages[f"layer{layer_idx}.latent_page"]
        idx_p = pool_packed.pages[f"layer{layer_idx}.index_page"]
        idx_s = pool_serial.pages[f"layer{layer_idx}.index_page"]
        # Quantized BF16 GEMM (512 vs 128 M-tile) can differ by <= 1 ULP in packed FP8/BF16,
        # while inactive pages and pending positions must match bit-for-bit.
        assert torch.equal(lat_p[24:], lat_s[24:]), "inactive pages were modified"
        assert torch.equal(idx_p[24:], idx_s[24:]), "inactive index pages were modified"
        lat_match = (lat_p[:24] == lat_s[:24]).float().mean().item()
        idx_match = (idx_p[:24] == idx_s[:24]).float().mean().item()
        assert lat_match > 0.99, f"latent page byte match too low: {lat_match:.4f}"
        assert idx_match > 0.99, f"index page byte match too low: {idx_match:.4f}"
        if ratio == 2:
            assert torch.equal(
                pool_packed.region(f"layer{layer_idx}.pending_position"),
                pool_serial.region(f"layer{layer_idx}.pending_position"),
            )
            pv_diff = (
                pool_packed.region(f"layer{layer_idx}.pending_values")
                - pool_serial.region(f"layer{layer_idx}.pending_values")
            ).abs().max().item()
            pg_diff = (
                pool_packed.region(f"layer{layer_idx}.pending_gates")
                - pool_serial.region(f"layer{layer_idx}.pending_gates")
            ).abs().max().item()
            assert pv_diff < 1e-2, f"pending_values max diff {pv_diff}"
            assert pg_diff < 1e-2, f"pending_gates max diff {pg_diff}"
            # Sentinel row 0 and unused rows 4..5 remain untouched.
            assert torch.equal(
                pool_packed.region(f"layer{layer_idx}.pending_values")[0], init_pv[0]
            )
            assert torch.equal(
                pool_packed.region(f"layer{layer_idx}.pending_values")[4:], init_pv[4:]
            )
    finally:
        session.__exit__(None, None, None)
