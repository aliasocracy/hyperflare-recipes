# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generation logprob shard reduction preserves raw scores and completion lifetimes."""

import os

import pytest
import torch

from ignition.components.completion import CompletionOutputs
from hyperflare_recipes.components.vocabulary_logprobs import PreparedVocabularyParallelLogprobs
from tests.components.test_generation_logprobs_cuda import _assert_entry

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="CUDA opt-in")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("width", [1, 3, 8])
@pytest.mark.parametrize("requested_ids", [False, True])
@pytest.mark.parametrize("functional", [False, True])
def test_raw_scores_frames_ties_and_mutated_replay(dtype, width, requested_ids, functional):
    vocabulary = 4097
    outputs = CompletionOutputs.allocate((2, 4, 32), device="cuda")
    logits = torch.randn((2, width, vocabulary), dtype=dtype, device="cuda")
    logits[0, :, :40] = 20
    slots = torch.tensor([2, 0], dtype=torch.int32, device="cuda")
    epochs = torch.tensor([9, 10], dtype=torch.int64, device="cuda")
    live = torch.tensor([2], dtype=torch.int32, device="cuda")
    frame = torch.tensor([0], dtype=torch.int32, device="cuda")
    outputs.requested[2] = 1
    record = outputs.records[0, 2]
    record[0], record[8] = 9, width
    selected = [vocabulary - 1 - index for index in range(width)]
    record[16:16 + width] = torch.tensor(selected, device="cuda")
    ids = list(reversed(range(128))) if requested_ids else None
    if ids:
        outputs.token_id_counts[2] = len(ids)
        outputs.token_ids[2, :len(ids)] = torch.tensor(ids, device="cuda", dtype=torch.int32)
    operator = PreparedVocabularyParallelLogprobs(logits, outputs, slots, epochs, live, frame,
        vocabulary=vocabulary, offset=0, runtime=None, session=None, coordinator=None, name="logprobs")
    operator.prepare()
    stats, keys = operator.stats, operator.keys
    if functional:
        operator.functional(session=None)
        def call():
            return operator.run(logits)
    else:
        call = operator
    call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    for _ in range(3):
        logits[0, :, 40:] += .5
        stats.fill_(float("nan"))
        keys.fill_(-1)
        outputs.logprobs.fill_(-777)
        graph.replay()
        result = outputs.logprobs.cpu()
        assert torch.all(result[1] == -777)
        assert torch.all(result[0, :2] == -777)
        assert torch.all(result[0, 3] == -777)
        assert torch.all(result[0, 2, width:] == -777)
        for column, token in enumerate(selected):
            _assert_entry(result[0, 2, column], logits[0, column], token, ids=ids)
    outputs.requested.zero_()
    outputs.logprobs.fill_(-777)
    graph.replay()
    assert torch.all(outputs.logprobs == -777)
    outputs.requested[2] = 1
    epochs[0] = 8
    graph.replay()
    assert torch.all(outputs.logprobs == -777)
    epochs[0] = 9
    frame.fill_(1)
    graph.replay()
    assert torch.all(outputs.logprobs == -777)


def _parallel_logprob_rank(rank, rendezvous):
    from datetime import timedelta
    import torch.distributed as dist
    from ignition.preparation.collectives import CollectivePreparation
    from hyperflare_recipes.components.collectives import create_all_gather_runtime
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.tuning import RecordedPreparationSession

    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(minutes=3))
    device = torch.device("cuda", rank)
    torch.manual_seed(61523)
    full = torch.randn(2, 8, 4097, dtype=torch.float32)
    full[0, :, 2090:2130] = 20  # Cutoff ties cross the vocabulary partition.
    local = torch.full((2, 8, 2112), 1e9, device=device)
    offset = rank * local.shape[-1]
    size = min(local.shape[-1], full.shape[-1] - offset)
    local[:, :, :size].copy_(full[:, :, offset:offset + size])
    outputs = CompletionOutputs.allocate((2, 4, 32), device=device)
    slots = torch.tensor([2, 0], dtype=torch.int32, device=device)
    epochs = torch.tensor([9, 10], dtype=torch.int64, device=device)
    live = torch.tensor([2], dtype=torch.int32, device=device)
    frame = torch.tensor([0], dtype=torch.int32, device=device)
    outputs.requested[slots.long()] = 1
    selected = [[4096, 0, 2112, 2111, 3333, 44, 1000, 3000], [0, 2112, 4096, 90, 3500, 100, 120, 130]]
    queried = [(index * 43) % full.shape[-1] for index in range(128)]
    outputs.token_id_counts[0] = len(queried)
    outputs.token_ids[0, :len(queried)] = torch.tensor(queried, dtype=torch.int32, device=device)
    for row, slot in enumerate([2, 0]):
        outputs.records[0, slot, 0] = 9 + row
        outputs.records[0, slot, 8] = 8
        outputs.records[0, slot, 16:24] = torch.tensor(selected[row], device=device)
    group = dist.group.WORLD
    coordinator = CollectivePreparation(group)
    runtime = create_all_gather_runtime(group, device, max_rows=16, columns=1024)
    graph = call = None
    try:
        with RecordedPreparationSession(device=device, checkpoint="raw-logprob-shards",
                workload_schema="generation-shards-v1", numerical_policy="default",
                coordinator=coordinator, autotune_effort="off", compile_workers=4) as session:
            operator = PreparedVocabularyParallelLogprobs(local, outputs, slots, epochs, live, frame,
                vocabulary=4097, offset=offset, runtime=runtime, session=session,
                coordinator=coordinator, name="logprobs")
            session.tune()
            operator.prepare()
            call = compile_forward(operator)
            call()
            torch.cuda.synchronize()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            graph = torch.cuda.CUDAGraph()
            with session.capture(), torch.cuda.graph(graph, stream=stream):
                call()
            torch.cuda.synchronize()
            allocated = torch.cuda.memory_allocated()
            for iteration in range(4):
                full[:, :, 40:80] += .5
                local[:, :, :size].copy_(full[:, :, offset:offset + size])
                operator.stats.fill_(float("nan"))
                operator.keys.fill_(-1)
                outputs.logprobs.fill_(-777)
                live.fill_(2 if iteration != 2 else 1)
                torch.cuda.synchronize()
                dist.barrier()
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_allocated() == allocated
                result = outputs.logprobs.cpu()
                for row, slot in enumerate([2, 0]):
                    if iteration == 2 and row == 1:
                        assert torch.all(result[0, slot] == -777)
                        continue
                    for column, token in enumerate(selected[row]):
                        _assert_entry(result[0, slot, column], full[row, column], token,
                                      ids=queried if row else None)
                assert torch.all(result[1] == -777)
            dist.barrier()
    finally:
        torch.cuda.synchronize()
        del graph, call
        runtime.close()
        dist.destroy_process_group()


def test_two_rank_compiled_logprobs_preserve_cross_shard_ties_and_requested_ids(tmp_path):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two explicitly assigned CUDA devices")
    import torch.multiprocessing as mp
    mp.spawn(_parallel_logprob_rank, args=("file://" + str(tmp_path / "logprob-ranks"),),
             nprocs=2, join=True)


@pytest.mark.parametrize("vocabulary", [16, 480, 481, 4097, 248320])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@torch.no_grad()
def test_chunked_logprobs_edge_vocabs_late_ties_and_out_of_range_ids(vocabulary, dtype):
    batch, width = 4, 8
    outputs = CompletionOutputs.allocate((2, 8, 32), device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(404 + vocabulary)
    logits = torch.randn((batch, width, vocabulary), dtype=dtype, device="cuda", generator=gen)
    tie_count = min(40, vocabulary)
    logits[0, :, vocabulary - tie_count:] = 20.0
    slots = torch.tensor([3, 1, 99, 2], dtype=torch.int32, device="cuda")
    epochs = torch.tensor([9, 10, 11, 12], dtype=torch.int64, device="cuda")
    live = torch.tensor([3], dtype=torch.int32, device="cuda")
    frame = torch.tensor([0], dtype=torch.int32, device="cuda")
    outputs.requested[3] = 1
    outputs.requested[1] = 1
    outputs.requested[2] = 1  # Inactive because row 3 >= live (3).
    selected = [min(vocabulary - 1, index * 3) for index in range(width)]
    for slot, epoch in ((3, 9), (1, 10), (2, 12)):
        outputs.records[0, slot, 0] = epoch
        outputs.records[0, slot, 8] = width
        outputs.records[0, slot, 16:16 + width] = torch.tensor(selected, device="cuda")
    queried = [0, vocabulary - 1, -1, vocabulary, vocabulary + 5]
    outputs.token_id_counts[1] = len(queried)
    outputs.token_ids[1, :len(queried)] = torch.tensor(queried, dtype=torch.int32, device="cuda")

    operator = PreparedVocabularyParallelLogprobs(
        logits, outputs, slots, epochs, live, frame,
        vocabulary=vocabulary, offset=0, runtime=None, session=None, coordinator=None, name="edge",
    )
    operator.prepare()
    outputs.logprobs.fill_(-777)
    operator()
    torch.cuda.synchronize()

    result = outputs.logprobs.cpu()
    assert torch.all(result[1] == -777)
    assert torch.all(result[0, 2] == -777)  # Inactive row 3 untouched.
    assert torch.all(result[0, 0] == -777)
    for col, token in enumerate(selected):
        if vocabulary >= 20:
            _assert_entry(result[0, 3, col], logits[0, col], token)
        else:
            raw = logits[0, col].float()
            expected = raw - torch.logsumexp(raw, 0)
            entry = result[0, 3, col]
            assert entry[0].item() == token
            torch.testing.assert_close(entry[1:2].view(torch.float32), expected[token:token + 1].cpu(), atol=2e-5, rtol=1e-5)
            top_ids = torch.argsort(expected, descending=True, stable=True)
            torch.testing.assert_close(entry[2:2 + 2 * vocabulary:2].long(), top_ids.cpu())
            torch.testing.assert_close(
                entry[3:2 + 2 * vocabulary:2].contiguous().view(torch.float32),
                expected[top_ids].cpu(), atol=2e-5, rtol=1e-5,
            )

        # Row 1 exercises requested token IDs including out-of-range entries (must report NaN).
        raw1 = logits[1, col].float()
        expected1 = raw1 - torch.logsumexp(raw1, 0)
        entry1 = result[0, 1, col]
        assert entry1[0].item() == token
        torch.testing.assert_close(entry1[1:2].view(torch.float32), expected1[token:token + 1].cpu(), atol=2e-5, rtol=1e-5)
        for q_idx, tok_id in enumerate(queried):
            assert entry1[2 + 2 * q_idx].item() == tok_id
            val = entry1[3 + 2 * q_idx:4 + 2 * q_idx].view(torch.float32).item()
            if 0 <= tok_id < vocabulary:
                torch.testing.assert_close(torch.tensor(val), expected1[tok_id].cpu(), atol=2e-5, rtol=1e-5)
            else:
                assert val != val  # NaN for out-of-range requested token IDs.

    # When no rows request logprobs, all entries remain untouched.
    outputs.requested.zero_()
    outputs.logprobs.fill_(-777)
    operator()
    torch.cuda.synchronize()
    assert torch.all(outputs.logprobs == -777)


@torch.no_grad()
def test_simulated_two_rank_sharded_logprobs_matches_reference(monkeypatch):
    from types import SimpleNamespace
    from hyperflare_recipes.components import vocabulary_logprobs as vl

    vocabulary = 248320
    local = vocabulary // 2
    batch, width = 2, 8
    gen = torch.Generator(device="cuda").manual_seed(919)
    full = torch.randn((batch, width, vocabulary), dtype=torch.bfloat16, device="cuda", generator=gen)
    # 40-way tie straddling the shard boundary at `local`.
    full[0, :, local - 20:local + 20] = 20.0
    shards = [full[:, :, :local].contiguous(), full[:, :, local:].contiguous()]

    outputs = CompletionOutputs.allocate((2, 4, 32), device="cuda")
    slots = torch.tensor([2, 0], dtype=torch.int32, device="cuda")
    epochs = torch.tensor([9, 10], dtype=torch.int64, device="cuda")
    live = torch.tensor([2], dtype=torch.int32, device="cuda")
    frame = torch.tensor([0], dtype=torch.int32, device="cuda")
    outputs.requested[slots.long()] = 1
    selected = [
        [0, local - 1, local, vocabulary - 1, 17, local + 5, 1000, vocabulary - 10],
        [local + 1, 5, vocabulary - 2, local - 3, 42, local + 99, 777, 1],
    ]
    queried = [0, local - 1, local, vocabulary - 1, -1, vocabulary]
    outputs.token_id_counts[0] = len(queried)
    outputs.token_ids[0, :len(queried)] = torch.tensor(queried, dtype=torch.int32, device="cuda")
    for row, slot in enumerate((2, 0)):
        outputs.records[0, slot, 0] = 9 + row
        outputs.records[0, slot, 8] = width
        outputs.records[0, slot, 16:16 + width] = torch.tensor(selected[row], device="cuda")

    class _NoOpGather:
        def __init__(self, source, output, **kw):
            self.output = output

        def functional(self, **kw):
            return self

        def __call__(self, source, output=None, *, gate=None):
            return self.output if output is None else output

    monkeypatch.setattr(vl, "PreparedAllGather", _NoOpGather)
    fake_rt = SimpleNamespace(world_size=2)
    ops = [
        PreparedVocabularyParallelLogprobs(
            shards[rank], outputs, slots, epochs, live, frame,
            vocabulary=vocabulary, offset=rank * local, runtime=fake_rt,
            session=None, coordinator=None, name=f"sim.r{rank}",
        )
        for rank in range(2)
    ]
    for op in ops:
        op.prepare()
        assert not op.single
        assert len(op.operations) == 7

    def run_two_ranks():
        for op in ops:
            check, stats, local_norm, *_ = op.operations
            check()
            stats()
            local_norm()
        gathered0 = torch.cat((ops[0].summary, ops[1].summary), dim=1)
        for op in ops:
            op.gathered.copy_(gathered0)
            _, _, _, global_lse, candidates, pack, _ = op.operations
            global_lse()
            candidates()
            pack()
        gathered1 = torch.cat((ops[0].summary, ops[1].summary), dim=1)
        ops[0].gathered.copy_(gathered1)
        ops[0].operations[6]()

    outputs.logprobs.fill_(-777)
    run_two_ranks()
    torch.cuda.synchronize()
    result = outputs.logprobs.cpu()
    for col, token in enumerate(selected[0]):
        _assert_entry(result[0, 2, col], full[0, col], token)
    for col, token in enumerate(selected[1]):
        raw = full[1, col].float()
        expected = raw - torch.logsumexp(raw, 0)
        entry = result[0, 0, col]
        assert entry[0].item() == token
        torch.testing.assert_close(entry[1:2].view(torch.float32), expected[token:token + 1].cpu(), atol=2e-5, rtol=1e-5)
        for q_idx, tok_id in enumerate(queried):
            val = entry[3 + 2 * q_idx:4 + 2 * q_idx].view(torch.float32).item()
            if 0 <= tok_id < vocabulary:
                torch.testing.assert_close(torch.tensor(val), expected[tok_id].cpu(), atol=2e-5, rtol=1e-5)
            else:
                assert val != val

    outputs.requested.zero_()
    outputs.logprobs.fill_(-777)
    run_two_ranks()
    torch.cuda.synchronize()
    assert torch.all(outputs.logprobs == -777)


class _LogprobsForward:
    def __init__(self, op, logits, sidx, outputs):
        self.op = op
        self.logits = logits
        self.sidx = sidx
        self.outputs = outputs

    def __call__(self):
        if self.sidx is None:
            self.op.run(self.logits)
        else:
            self.op.run(self.logits, sample_indices=self.sidx)
        return self.outputs.logprobs[0, 0, 0, :2].clone()


@torch.no_grad()
def test_compiled_logprobs_zero_spills_mutations_aot_guards_and_graph_replay():
    from ignition.preparation.aot import aot_forward
    from ignition.preparation.compilation import compile_forward
    from tests.components._triton_test_support import (
        assert_cuda_graph_zero_alloc_replay,
        traced_mutated_tensors,
    )

    def build_holder(seed, *, batch=4, width=8, vocabulary=248320, has_idx=False):
        cap = max(8, batch)
        outputs = CompletionOutputs.allocate((2, cap, 32), device="cuda")
        gen = torch.Generator(device="cuda").manual_seed(seed)
        if has_idx:
            logits = torch.randn((batch * width, vocabulary), dtype=torch.bfloat16, device="cuda", generator=gen)
            sidx = torch.arange(batch * width, dtype=torch.int64, device="cuda")
            extra = dict(sample_indices=sidx, batch=batch, width=width)
        else:
            logits = torch.randn((batch, width, vocabulary), dtype=torch.bfloat16, device="cuda", generator=gen)
            sidx = None
            extra = {}
        slots = torch.arange(batch, dtype=torch.int32, device="cuda")
        epochs = torch.full((batch,), 7, dtype=torch.int64, device="cuda")
        live = torch.tensor([batch], dtype=torch.int32, device="cuda")
        frame = torch.zeros(1, dtype=torch.int32, device="cuda")
        outputs.requested[:min(2, batch)] = 1
        outputs.records[0, :batch, 0] = 7
        outputs.records[0, :batch, 8] = width
        outputs.records[0, :batch, 16:16 + width] = torch.arange(width, device="cuda") % vocabulary
        op = PreparedVocabularyParallelLogprobs(
            logits, outputs, slots, epochs, live, frame,
            vocabulary=vocabulary, offset=0, runtime=None, session=None, coordinator=None, name="aot",
            **extra,
        )
        op.prepare()
        for operation in op.operations:
            operation.compiled._init_handles()
            assert operation.compiled.n_spills == 0, f"{operation.kernel.__name__} spilled"
        op.functional(session=None)
        return _LogprobsForward(op, logits, sidx, outputs)

    # Zero spills across small-vocab, 1x8, 8x8, and 64x8 (CHUNKS=1) specializations.
    for batch, width, vocab in ((1, 1, 71), (1, 8, 248320), (8, 8, 248320), (64, 8, 248320)):
        build_holder(10 + batch, batch=batch, width=width, vocabulary=vocab)

    # make_fx + get_mutated_tensors visibility on single-rank 4-kernel pipeline.
    h0 = build_holder(101, has_idx=False)
    mutated = traced_mutated_tensors(lambda: h0.op.run(h0.logits))
    assert len(mutated) == 4
    assert mutated[0] == {"Stats"}
    assert mutated[1] == {"Output"}
    assert mutated[2] == {"Keys"}
    assert "Output" in mutated[3]

    # compile_forward + CUDAGraph 0-alloc replay with exactly 4 kernel invocations (zero ungated copies).
    cf = compile_forward(lambda: h0.op.run(h0.logits))
    assert len(cf.invocations) == 4
    assert_cuda_graph_zero_alloc_replay(cf)

    # Production aot_forward (StorageBackend + _GuardPickler) guard sharing across distinct rank holders.
    for has_idx in (False, True):
        r0 = build_holder(201, has_idx=has_idx)
        r1 = build_holder(202, has_idx=has_idx)
        compiled = aot_forward(r0)
        assert compiled.guard_check(r0) and compiled.guard_check(r1)
        out0 = compiled(r0)
        out1 = compiled(r1)
        torch.cuda.synchronize()
        assert out0[0].item() == 0 and out1[0].item() == 0


class _SimulatedGather:
    """Two-rank in-memory gather for single-GPU functional/AOT verification of world > 1 logprobs."""

    def __init__(self, source, output, *, peer_summaries):
        self.output_layout = (tuple(output.shape), output.stride(), output.dtype)
        self.peer_summaries = peer_summaries
        self.call_index = 0

    def functional(self, *, session=None):
        return self

    def __call__(self, source, output=None, *, gate=None):
        peer = self.peer_summaries[self.call_index % len(self.peer_summaries)]
        self.call_index += 1
        return torch.cat((source, peer), dim=1)


@torch.no_grad()
def test_world_gt1_functional_run_indexed_mutations_and_aot_forward(monkeypatch):
    from types import SimpleNamespace
    from ignition.preparation.aot import aot_forward
    from hyperflare_recipes.components import vocabulary_logprobs as vl
    from tests.components._triton_test_support import traced_mutated_tensors

    vocabulary = 248320
    local = vocabulary // 2
    batch, width = 2, 8
    gen = torch.Generator(device="cuda").manual_seed(1414)
    full = torch.randn((batch, width, vocabulary), dtype=torch.bfloat16, device="cuda", generator=gen)
    full[0, :, local - 18:local + 22] = 20.0  # 40-way tie crossing the shard boundary.
    shard0 = full[:, :, :local].contiguous()
    shard1 = full[:, :, local:].contiguous()
    sidx = torch.arange(batch * width - 1, -1, -1, dtype=torch.int64, device="cuda")
    compact0 = torch.empty((batch * width, local), dtype=torch.bfloat16, device="cuda")
    compact1 = torch.empty((batch * width, local), dtype=torch.bfloat16, device="cuda")
    compact0[sidx] = shard0.view(batch * width, local)
    compact1[sidx] = shard1.view(batch * width, local)

    def make_outputs():
        out = CompletionOutputs.allocate((2, 4, 32), device="cuda")
        out.requested[torch.tensor([2, 0], device="cuda")] = 1
        selected = [
            [0, local - 1, local, vocabulary - 1, 17, local + 5, 1000, vocabulary - 10],
            [local + 1, 5, vocabulary - 2, local - 3, 42, local + 99, 777, 1],
        ]
        queried = [0, local - 1, local, vocabulary - 1, -1, vocabulary]
        out.token_id_counts[0] = len(queried)
        out.token_ids[0, :len(queried)] = torch.tensor(queried, dtype=torch.int32, device="cuda")
        for row, slot in enumerate((2, 0)):
            out.records[0, slot, 0] = 9 + row
            out.records[0, slot, 8] = width
            out.records[0, slot, 16:16 + width] = torch.tensor(selected[row], device="cuda")
        return out, selected, queried

    slots = torch.tensor([2, 0], dtype=torch.int32, device="cuda")
    epochs = torch.tensor([9, 10], dtype=torch.int64, device="cuda")
    live = torch.tensor([2], dtype=torch.int32, device="cuda")
    frame = torch.tensor([0], dtype=torch.int32, device="cuda")
    fake_rt = SimpleNamespace(world_size=2)

    # First produce rank 1's two summary payloads (stats summary + packed candidates/queried values)
    # using a real rank-1 operator so rank 0's functional run() sees exact peer exchanges.
    class _PassthroughGather:
        def __init__(self, source, output, **kw):
            self.output = output

        def functional(self, **kw):
            return self

        def __call__(self, source, output=None, *, gate=None):
            return self.output if output is None else output

    monkeypatch.setattr(vl, "PreparedAllGather", _PassthroughGather)
    out_peer, selected, queried = make_outputs()
    op0_ref = PreparedVocabularyParallelLogprobs(
        compact0, out_peer, slots, epochs, live, frame,
        vocabulary=vocabulary, offset=0, runtime=fake_rt, session=None, coordinator=None,
        name="r0.ref", sample_indices=sidx, batch=batch, width=width,
    )
    op1_ref = PreparedVocabularyParallelLogprobs(
        compact1, out_peer, slots, epochs, live, frame,
        vocabulary=vocabulary, offset=local, runtime=fake_rt, session=None, coordinator=None,
        name="r1.ref", sample_indices=sidx, batch=batch, width=width,
    )
    op0_ref.prepare()
    op1_ref.prepare()
    for op in (op0_ref, op1_ref):
        op.operations[0]()
        op.operations[1]()
        op.operations[2]()
    peer_summary0 = op1_ref.summary.view(torch.bfloat16).clone()
    gathered0 = torch.cat((op0_ref.summary, op1_ref.summary), dim=1)
    for op in (op0_ref, op1_ref):
        op.gathered.copy_(gathered0)
        op.operations[3]()
        op.operations[4]()
        op.operations[5]()
    peer_summary1 = op1_ref.summary.view(torch.bfloat16).clone()

    # Now exercise world=2 functional() + run() (with HAS_INDICES=True), traced_mutated_tensors, and aot_forward.
    monkeypatch.setattr(
        vl,
        "PreparedAllGather",
        lambda source, output, **kw: _SimulatedGather(source, output, peer_summaries=(peer_summary0, peer_summary1)),
    )

    def build_world2_holder(name_prefix):
        out, _, _ = make_outputs()
        op = PreparedVocabularyParallelLogprobs(
            compact0, out, slots, epochs, live, frame,
            vocabulary=vocabulary, offset=0, runtime=fake_rt, session=None, coordinator=None,
            name=name_prefix, sample_indices=sidx, batch=batch, width=width,
        )
        op.prepare()
        op.functional(session=None)
        return _LogprobsForward(op, compact0, sidx, out)

    h0 = build_world2_holder("w2.r0")
    h1 = build_world2_holder("w2.r1")

    # 1. Multi-rank 7-kernel mutation visibility under make_fx tracing.
    mutated = traced_mutated_tensors(lambda: h0.op.run(h0.logits, sample_indices=h0.sidx))
    assert len(mutated) == 7
    assert mutated[0] == {"Gate"}
    assert mutated[1] == {"Stats"}
    assert mutated[2] == {"Output"}
    assert mutated[3] == {"Lse"}
    assert mutated[4] == {"Keys"}
    assert mutated[5] == {"Summary"}
    assert "Output" in mutated[6]

    # 2. Direct functional run() verifies exact parity for cross-shard ties, requested IDs, and Gate == 0.
    h0.outputs.logprobs.fill_(-777)
    h0.op.exchange.call_index = 0
    h0.op.run(h0.logits, sample_indices=h0.sidx)
    torch.cuda.synchronize()
    result = h0.outputs.logprobs.cpu()
    for col, token in enumerate(selected[0]):
        _assert_entry(result[0, 2, col], full[0, col], token)
    for col, token in enumerate(selected[1]):
        raw = full[1, col].float()
        expected = raw - torch.logsumexp(raw, 0)
        entry = result[0, 0, col]
        assert entry[0].item() == token
        torch.testing.assert_close(entry[1:2].view(torch.float32), expected[token:token + 1].cpu(), atol=2e-5, rtol=1e-5)
        for q_idx, tok_id in enumerate(queried):
            val = entry[3 + 2 * q_idx:4 + 2 * q_idx].view(torch.float32).item()
            if 0 <= tok_id < vocabulary:
                torch.testing.assert_close(torch.tensor(val), expected[tok_id].cpu(), atol=2e-5, rtol=1e-5)
            else:
                assert val != val

    h0.outputs.requested.zero_()
    h0.outputs.logprobs.fill_(-777)
    h0.op.exchange.call_index = 0
    h0.op.run(h0.logits, sample_indices=h0.sidx)
    torch.cuda.synchronize()
    assert torch.all(h0.outputs.logprobs == -777)
    h0.outputs.requested[slots.long()] = 1

    # 3. Production aot_forward guard sharing on world=2 across distinct rank holders.
    h0.op.exchange.call_index = 0
    h1.op.exchange.call_index = 0
    compiled = aot_forward(h0)
    assert compiled.guard_check(h0) and compiled.guard_check(h1)
    h0.op.exchange.call_index = 0
    h1.op.exchange.call_index = 0
    compiled(h0)
    compiled(h1)
    torch.cuda.synchronize()
    for holder in (h0, h1):
        res = holder.outputs.logprobs.cpu()
        for col, token in enumerate(selected[0]):
            _assert_entry(res[0, 2, col], full[0, col], token)
