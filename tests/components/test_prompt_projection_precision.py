# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prompt-scoring vocabulary tiles honor the caller's output precision."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import prompt_logprobs


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_prompt_projection_and_reduction_share_requested_dtype(monkeypatch, dtype):
    observed = []

    class Projection:
        def __init__(self, source, weight, output, **kwargs):
            assert weight.dtype == torch.bfloat16
            observed.append(("projection", output.dtype))
            self.shape, self.dtype = tuple(output.shape), output.dtype

        def functional(self, *, session):
            return self

        def __call__(self, source):
            assert source.dtype == torch.bfloat16
            return torch.zeros(self.shape, dtype=self.dtype)

    class Reduction:
        def __init__(self, logits, *args, **kwargs):
            observed.append(("reduction", logits.dtype))
            self.dtype = logits.dtype

        def functional(self, *, session):
            return self

        def __call__(self, logits):
            assert logits.dtype == self.dtype

    monkeypatch.setattr(prompt_logprobs, "UnquantizedProjection", Projection)
    monkeypatch.setattr(prompt_logprobs, "PreparedPromptReduction", Reduction)
    owner = SimpleNamespace(
        outputs=SimpleNamespace(
            targets=torch.zeros(9, dtype=torch.int32),
            values=torch.zeros(9, 4),
        ),
        frame=torch.zeros(1, dtype=torch.int32),
        rank=0,
        runtime=None,
    )
    source = torch.zeros(9, 128, dtype=torch.bfloat16)
    weight = torch.zeros(64, 128, dtype=torch.bfloat16)
    operation = prompt_logprobs.PromptScoring.prepare(
        owner,
        source,
        weight,
        vocabulary=64,
        session=None,
        coordinator=None,
        name="prompt-head",
        logits_dtype=dtype,
    )
    operation(source)
    assert observed == [("projection", dtype), ("reduction", dtype)]


def test_prompt_scoring_forwards_workspace_to_quantized_projection(monkeypatch):
    seen = {}

    class FakeQuantizedWeight:
        out_features = 64

    class FakeQuantizedProjection:
        def __init__(self, source, weight, output, **kwargs):
            seen["workspace"] = kwargs.get("workspace")
            seen["activation_mode"] = kwargs.get("activation_mode")
            self.shape, self.dtype = tuple(output.shape), output.dtype

        def functional(self, *, session):
            return self

        def __call__(self, source):
            return torch.zeros(self.shape, dtype=self.dtype)

    class FakeReduction:
        def __init__(self, logits, *args, **kwargs):
            pass

        def functional(self, *, session):
            return self

        def __call__(self, logits):
            pass

    monkeypatch.setattr(prompt_logprobs, "QuantizedProjection", FakeQuantizedProjection)
    monkeypatch.setattr(prompt_logprobs, "PreparedPromptReduction", FakeReduction)
    owner = SimpleNamespace(
        outputs=SimpleNamespace(
            targets=torch.zeros(9, dtype=torch.int32),
            values=torch.zeros(9, 4),
        ),
        frame=torch.zeros(1, dtype=torch.int32),
        rank=0,
        runtime=None,
    )
    arena = object()
    source = torch.zeros(9, 128, dtype=torch.bfloat16)
    operation = prompt_logprobs.PromptScoring.prepare(
        owner,
        source,
        FakeQuantizedWeight(),
        vocabulary=64,
        session=None,
        coordinator=None,
        name="prompt-head",
        workspace=arena,
    )
    operation(source)
    assert seen == {"workspace": arena, "activation_mode": "auto"}


def test_quantized_prompt_scoring_uses_scratch_arena_without_pinning_transient_storage():
    import os

    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1")
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from b12x.quantization import mxfp8
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda:0")
    rows, hidden, vocab = 128, 2048, 8192
    val_shape, row_shape, mma_shape = mxfp8.dense_rows_storage_shapes(vocab, hidden)
    bases = (
        torch.ones(val_shape, dtype=torch.float8_e4m3fn, device=device),
        torch.full(row_shape, 127, dtype=torch.uint8, device=device),
        torch.full(mma_shape, 127, dtype=torch.uint8, device=device),
    )
    packed = mxfp8.dense_rows_from_bases(*bases)
    weight = MXFP8LinearWeight(
        weight=packed,
        out_features=vocab,
        in_features=hidden,
        padded_in_features=hidden,
    )
    source = torch.randn(rows, hidden, device=device, dtype=torch.bfloat16) * 0.1
    frame = torch.zeros(1, device=device, dtype=torch.int32)
    scoring = prompt_logprobs.PromptScoring(rows, device, frame=frame)
    scoring.outputs.targets.fill_(1)

    with CoreStorage(device=0) as storage:
        # Without workspace=arena, QuantizedProjection.prepare_call allocates an unpooled workspace
        # inside CoreStorage.transient() and prime_owners(None, storage) pins it in Plan._prepared.owners.
        with RecordedPreparationSession(
            device=device,
            checkpoint="prompt-logprobs-workspace-leak",
            workload_schema="prompt-logprobs-workspace-v1",
            numerical_policy="default",
            autotune_effort="off",
            compile_workers=1,
            benchmark_storage=storage,
        ) as session:
            scoring.prepare(
                source,
                weight,
                vocabulary=vocab,
                session=session,
                coordinator=None,
                name="prompt-head-unpooled",
            )
            with pytest.raises(RuntimeError, match="pinned allocation"):
                with storage.transient():
                    session.tune(show_progress=False)

        # Passing workspace=arena routes the workspace onto the shared ScratchArena, leaving zero
        # pinned allocations when CoreStorage.transient() exits.
        arena = ScratchArena(device)
        try:
            with RecordedPreparationSession(
                device=device,
                checkpoint="prompt-logprobs-workspace-fixed",
                workload_schema="prompt-logprobs-workspace-v1",
                numerical_policy="default",
                autotune_effort="off",
                compile_workers=1,
                benchmark_storage=storage,
            ) as session:
                op = scoring.prepare(
                    source,
                    weight,
                    vocabulary=vocab,
                    session=session,
                    coordinator=None,
                    name="prompt-head-pooled",
                    workspace=arena,
                )
                session.register_scratch(arena)
                with storage.transient():
                    session.tune(show_progress=False)
                assert arena.nbytes > 0
                op(source)
                torch.cuda.synchronize(device)
                assert scoring.outputs.values[0, 0, 0].item() == 1
        finally:
            if arena.frozen:
                arena.release_preparation()
