# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Device metadata and exact consumed endpoints through native replay."""

import os

import pytest
import torch

from ignition.preparation.graphs import PreparedGraphBundle
from hyperflare_recipes.recipes.qwen38.decoder_state import DecoderInputs, PreparedDecoderState
from hyperflare_recipes.recipes.qwen38.sampling import DeviceRequestState, RequestAdmission
from hyperflare_recipes.recipes.qwen38.state import HybridStatePool


def test_input_contract():
    inputs = DecoderInputs.allocate("cpu", context=256)
    assert inputs.page_tables.shape == (4, 4)
    assert inputs.prefill_positions.shape == (512, 3)
    assert (inputs.row_slot_ids == -1).all()
    assert inputs.live_rows.item() == 0
    with pytest.raises(ValueError):
        DecoderInputs.allocate("cpu", context=65)


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="explicit CUDA assignment required")
@pytest.mark.parametrize("compile_forward", [False, True])
@torch.no_grad()
def test_native_metadata_exact_endpoints_and_terminal_guards(compile_forward):
    assert os.environ.get("CUDA_VISIBLE_DEVICES")
    device = torch.device("cuda", 0)
    pool = HybridStatePool.allocate(5, device)
    requests = DeviceRequestState.allocate(device,
        consumed_tokens=pool.consumed_tokens[1:5, 0], ple_history=pool.ple_history[1:5])
    inputs = DecoderInputs.allocate(device, context=256)
    inputs.request_state_rows[:, 0] = torch.arange(1, 5, device=device)
    metadata = PreparedDecoderState(inputs, requests, pool, tokens=128, rows=1, mode="prefill")
    decode = PreparedDecoderState(inputs, requests, pool, tokens=4, rows=4, mode="decode")
    source = torch.arange(128, device=device, dtype=torch.float32).bfloat16()[:, None].expand(128, 10240).contiguous()
    hidden = source[:, :2560].contiguous()
    sample = torch.zeros((4, 2560), dtype=torch.bfloat16, device=device)
    metadata.prepare_hidden(hidden, sample[:1])
    decode.prepare_hidden(hidden[:4], sample)

    prefill_gdn, prefill_qsa = metadata.gdn, metadata.qsa
    decode_gdn, decode_qsa = decode.gdn, decode.qsa
    metadata.functional()
    decode.functional()

    def prefill():
        runtime = metadata.begin_runtime()
        sample[:1].copy_(metadata.finish_runtime(runtime, hidden, source))
        for name in ("checkpoint_offsets", "initial_state_indices", "final_state_indices"):
            getattr(prefill_gdn, name).copy_(getattr(runtime.gdn, name))
        prefill_qsa.slot_mapping.copy_(runtime.qsa.slot_mapping)
        prefill_qsa.request_ids.copy_(runtime.qsa.request_ids)

    def step():
        runtime = decode.begin_runtime()
        sample.copy_(decode.finish_runtime(runtime, hidden[:4], source[:4]))
        decode_qsa.rope_positions.copy_(runtime.qsa.rope_positions)
        decode_gdn.num_tokens.copy_(runtime.gdn.num_tokens)

    graphs = {}
    compiled_calls = []
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream())
    for name, function in (("prefill", prefill), ("decode", step)):
        if compile_forward:
            from ignition.preparation.compilation import compile_forward as compile_model

            function = compile_model(function)
            compiled_calls.append(function)
        with torch.cuda.stream(stream):
            function()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            function()
        graphs[name] = graph
    worker = PreparedGraphBundle(device=0, graphs=graphs, buffers={"sample": sample},
        resources=(pool, requests, inputs, metadata, decode, source, hidden, compiled_calls)).start_worker()

    def replay(index):
        torch.cuda.synchronize()
        before = torch.cuda.memory_stats()["allocation.all.allocated"]
        ticket = worker.submit(index)
        completion = worker.poll(30000)
        assert completion.ticket == ticket
        assert completion.error is None
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == before

    try:
        tokens = list(range(65))
        requests.admit(2, RequestAdmission(11, 9), tokens)
        inputs.row_slot_ids[0] = 2
        inputs.row_generations[0] = 11
        inputs.live_rows.fill_(1)
        inputs.query_lengths[0] = 65
        inputs.token_ids[:65].copy_(torch.tensor(tokens, device=device))
        inputs.prefill_positions[:65].copy_((torch.arange(65, device=device) + 17)[:, None].expand(65, 3))
        inputs.page_tables[2].copy_(torch.tensor([5, 3, 1, 7], dtype=torch.int32, device=device))
        pool.rope_delta[3] = 17
        replay(0)
        assert prefill_gdn.checkpoint_offsets.tolist() == [0]
        assert prefill_gdn.initial_state_indices.tolist() == [0]
        assert prefill_gdn.final_state_indices.tolist() == [3]
        assert pool.consumed_tokens[3].item() == 65
        assert pool.ple_history[3].tolist() == [63, 64]
        assert pool.last_hidden[3, 0].item() == 64
        assert prefill_qsa.slot_mapping[:65].tolist() == list(range(320, 384)) + [192]
        assert (prefill_qsa.request_ids[65:] == -1).all()

        # Consume the pending token at its exact position.
        requests.consumed_tokens[2] = 63
        requests.pending_token[2] = 901
        pool.gdn[0].recurrent[3].fill_(.25)
        replay(1)
        assert inputs.token_ids[0].item() == 901
        assert decode_qsa.rope_positions[0].tolist() == [80, 80, 80]
        assert requests.consumed_tokens[2].item() == 64

        # Replaying decode without a new sample rejects before any model write.
        before_state = pool.backing.clone()
        replay(1)
        assert requests.status[2].item() == 3
        assert requests.error_code[2].item() == 32
        assert decode_gdn.num_tokens.item() == 0
        assert torch.equal(before_state, pool.backing)

        requests.admit(2, RequestAdmission(12, 9), list(range(65)), consumed_tokens=65)
        inputs.row_generations[0] = 12
        inputs.prefill_positions[:65].copy_((torch.arange(65, 130, device=device) + 17)[:, None].expand(65, 3))
        before_state.copy_(pool.backing)
        replay(0)
        assert requests.error_code[2].item() == 0
        assert requests.consumed_tokens[2].item() == 130
        assert prefill_gdn.initial_state_indices.tolist() == [3]
        assert prefill_gdn.checkpoint_offsets.tolist() == [0]
    finally:
        worker.close()
        for graph in graphs.values():
            graph.reset()


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="explicit CUDA assignment required")
@torch.no_grad()
def test_metadata_bounds_guard_out_of_range_and_negative_positions_cuda():
    from hyperflare_recipes.recipes.qwen38.decoder_state import _metadata

    device = torch.device("cuda", 0)
    rows, tokens, pages, slots_cap = 1, 16, 2, 4
    slots = torch.tensor([0], dtype=torch.int32, device=device)
    live = torch.tensor([1], dtype=torch.int32, device=device)
    lengths = torch.tensor([4], dtype=torch.int32, device=device)
    pending = torch.zeros((rows,), dtype=torch.int64, device=device)
    positions = torch.tensor([126], dtype=torch.int64, device=device)
    active = torch.tensor([1], dtype=torch.int32, device=device)
    delta = torch.tensor([17, 19, 23, 29, 31], dtype=torch.int64, device=device)
    token_ids = torch.zeros((tokens,), dtype=torch.int64, device=device)
    input_rope = torch.zeros((tokens, 3), dtype=torch.int64, device=device)
    cu = torch.zeros((rows + 1,), dtype=torch.int32, device=device)
    conv_slots = torch.full((rows,), -1, dtype=torch.int64, device=device)
    fresh = torch.zeros((rows,), dtype=torch.bool, device=device)
    state_indices = torch.zeros((rows,), dtype=torch.int64, device=device)
    initial = torch.zeros((rows,), dtype=torch.int64, device=device)
    final = torch.zeros((rows,), dtype=torch.int64, device=device)
    checkpoint = torch.zeros((rows,), dtype=torch.int64, device=device)
    offset = torch.zeros((rows,), dtype=torch.int32, device=device)
    num_seqs = torch.zeros((1,), dtype=torch.int32, device=device)
    num_tokens = torch.zeros((1,), dtype=torch.int32, device=device)
    request_ids = torch.full((tokens,), -1, dtype=torch.int64, device=device)
    query_positions = torch.full((tokens,), -1, dtype=torch.int64, device=device)
    rope = torch.full((tokens, 3), -1, dtype=torch.int64, device=device)
    seq_lens = torch.zeros((rows,), dtype=torch.int32, device=device)
    slot_mapping = torch.full((tokens,), -999, dtype=torch.int64, device=device)
    # Slot 1 holds sentinel pages [99, 98]; an unguarded logical//64 >= PAGES read from slot 0 leaks 99.
    physical_pages = torch.tensor([[10, 11], [99, 98], [77, 76], [55, 54]], dtype=torch.int32, device=device)
    packed_pages = torch.full((rows, pages), -1, dtype=torch.int32, device=device)
    is_prefilling = torch.zeros((rows,), dtype=torch.bool, device=device)
    state_rows = torch.zeros((slots_cap, 8), dtype=torch.int64, device=device)
    state_rows[0, 0] = 2
    raw_slots = torch.full((rows,), -1, dtype=torch.int64, device=device)

    def run(*, prefill: bool = True, has_input_rope: bool = False):
        slot_mapping.fill_(-999)
        rope.fill_(-1)
        _metadata[(rows,)](
            slots, live, lengths, pending, positions, active, delta, token_ids, input_rope,
            cu, conv_slots, fresh, state_indices, initial, final, checkpoint, offset,
            num_seqs, num_tokens, request_ids, query_positions, rope, seq_lens,
            slot_mapping, physical_pages, packed_pages, is_prefilling, state_rows, raw_slots,
            ROWS=rows, TOKENS=tokens, PAGES=pages, DELTA_STRIDE=1,
            PREFILL=prefill, BLOCK=128, SLOTS=slots_cap, HAS_INPUT_ROPE=has_input_rope,
            num_warps=4,
        )
        torch.cuda.synchronize()

    # 1) Upper page-table boundary: logical [126, 127, 128, 129] with PAGES=2 must not read slot 1's page 99.
    run()
    assert slot_mapping[:4].tolist() == [11 * 64 + 62, 11 * 64 + 63, -1, -1]
    assert rope[:4, 0].tolist() == [126 + 23, 127 + 23, 128 + 23, 129 + 23]

    # 2) Negative logical positions and negative model_slot sentinel (-1) must not OOB PhysicalPages or Delta.
    positions.fill_(-2)
    state_rows[0, 0] = -1
    run()
    assert slot_mapping[:4].tolist() == [-1, -1, 10 * 64 + 0, 10 * 64 + 1]
    assert rope[:4, 0].tolist() == [-2, -1, 0, 1]

    # 3) Unmapped -1 page entry inside valid range maps to exact -1 sentinel (not -64 + offset).
    physical_pages[0, 1] = -1
    positions.fill_(63)
    lengths.fill_(2)
    state_rows[0, 0] = 1
    run()
    assert slot_mapping[:2].tolist() == [10 * 64 + 63, -1]
