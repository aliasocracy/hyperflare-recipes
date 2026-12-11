# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""One-shot all-reduce channel sizing separates >=1024-row DMA prefills cleanly."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from hyperflare_recipes.components.collectives import one_shot_all_reduce_tokens
from hyperflare_recipes.recipes.deepseek4 import bootstrap as ds4_bootstrap
from hyperflare_recipes.recipes.deepseek4 import recipe as ds4_recipe
from hyperflare_recipes.recipes.mimo_v2 import bootstrap as mimo_bootstrap
from hyperflare_recipes.recipes.mimo_v2 import recipe as mimo_recipe
from hyperflare_recipes.recipes.nemotron_h import bootstrap as nem_bootstrap
from hyperflare_recipes.recipes.nemotron_h import recipe as nem_recipe
from ignition.components.capacity import prefill_capacities
from ignition.parameters import PromptLogprobsParameters
from ignition.preparation.selection import BenchmarkSelection


def test_one_shot_all_reduce_tokens_excludes_dma_prefills_and_keeps_small_callers():
    caps_4k = prefill_capacities(4096)
    assert one_shot_all_reduce_tokens(decode_tokens=64, prefill_capacities=caps_4k) == 512
    assert (
        one_shot_all_reduce_tokens(
            decode_tokens=64, prefill_capacities=caps_4k, prompt_logprobs=True
        )
        == 512
    )
    # With a later DMA cutover, scoring adds a 2048-row one-shot caller.
    sparse = dict(decode_tokens=64, prefill_capacities=(256, 4096), dma_threshold=4096)
    assert one_shot_all_reduce_tokens(**sparse) == 256
    assert one_shot_all_reduce_tokens(**sparse, prompt_logprobs=True) == 2048
    # Non-power-of-two chunk below 1024 still rides the one-shot channel.
    assert (
        one_shot_all_reduce_tokens(
            decode_tokens=32, prefill_capacities=prefill_capacities(768)
        )
        == 768
    )
    # Large decode or draft caller overrides small prefill capacities.
    assert (
        one_shot_all_reduce_tokens(
            decode_tokens=1536, prefill_capacities=caps_4k, draft_tokens=256
        )
        == 1536
    )
    assert (
        one_shot_all_reduce_tokens(
            decode_tokens=64, prefill_capacities=caps_4k, draft_tokens=1280
        )
        == 1280
    )


def test_one_shot_all_reduce_tokens_rejects_invalid_bounds():
    with pytest.raises(ValueError, match="decode_tokens"):
        one_shot_all_reduce_tokens(decode_tokens=0, prefill_capacities=(64,))
    with pytest.raises(ValueError, match="dma_threshold"):
        one_shot_all_reduce_tokens(
            decode_tokens=16, prefill_capacities=(64,), dma_threshold=0
        )
    with pytest.raises(ValueError, match="nonnegative"):
        one_shot_all_reduce_tokens(
            decode_tokens=16, prefill_capacities=(64,), draft_tokens=-1
        )
    with pytest.raises(ValueError, match="prefill_capacities"):
        one_shot_all_reduce_tokens(decode_tokens=16, prefill_capacities=())


@pytest.mark.parametrize("prefill_chunk", [512, 768, 1024, 4096, 16384])
@pytest.mark.parametrize("prompt_logprobs", [False, True])
def test_deepseek4_local_channels_size_oneshot_from_actual_callers(
    monkeypatch, prefill_chunk, prompt_logprobs
):
    params = replace(
        ds4_recipe.RECIPE.parameters,
        max_concurrency=32,
        prefill_chunk=prefill_chunk,
        prompt_logprobs=PromptLogprobsParameters(enabled=prompt_logprobs),
    )
    config = ds4_bootstrap.PreparationConfig(devices=(0, 1, 2, 3), parameters=params)
    reductions, dma_calls, gathers = [], [], []
    monkeypatch.setattr(
        ds4_bootstrap,
        "create_all_reduce_runtime",
        lambda group, device, **kwargs: reductions.append(kwargs) or object(),
    )
    monkeypatch.setattr(
        ds4_bootstrap,
        "create_dma_all_reduce_runtime",
        lambda group, device, **kwargs: dma_calls.append(kwargs) or object(),
    )
    monkeypatch.setattr(
        ds4_bootstrap,
        "create_all_gather_runtime",
        lambda group, device, **kwargs: gathers.append(kwargs) or object(),
    )
    ipc = object()
    collective, prefill, vocabulary, markov = ds4_bootstrap._collective_runtimes(
        config,
        None,
        None,
        coordinator=SimpleNamespace(spans_hosts=False),
        core_storage=SimpleNamespace(peer_storage=ipc),
    )
    assert collective is not None
    assert vocabulary is not None
    assert markov is not None
    expected_oneshot = min(prefill_chunk, 768) if prefill_chunk < 1024 else 512
    assert config.all_reduce_tokens == expected_oneshot
    assert reductions == [{"max_tokens": expected_oneshot, "hidden_size": 4096, "ipc": ipc}]
    if prefill_chunk >= 1024:
        assert prefill is not None
        assert dma_calls == [{"max_tokens": prefill_chunk, "hidden_size": 4096, "ipc": ipc}]
    else:
        assert prefill is collective
        assert dma_calls == []


@pytest.mark.parametrize("prefill_chunk", [512, 768, 1024, 4096, 16384])
@pytest.mark.parametrize("dflash", [False, True])
def test_mimo_v2_local_channels_separate_oneshot_and_preserve_context_gather(
    monkeypatch, prefill_chunk, dflash
):
    params = replace(
        mimo_recipe.RECIPE.parameters,
        max_concurrency=32,
        prefill_chunk=prefill_chunk,
        speculation=mimo_recipe.RECIPE.speculation if dflash else None,
    )
    config = mimo_bootstrap.PreparationConfig(devices=(0, 1, 2, 3), parameters=params)
    hidden = 4096
    draft_block_size = 8 if dflash else 0
    reductions, dma_calls, gathers = [], [], []
    monkeypatch.setattr(
        mimo_bootstrap,
        "create_all_reduce_runtime",
        lambda group, device, **kwargs: reductions.append(kwargs) or object(),
    )
    monkeypatch.setattr(
        mimo_bootstrap,
        "create_dma_all_reduce_runtime",
        lambda group, device, **kwargs: dma_calls.append(kwargs) or object(),
    )
    monkeypatch.setattr(
        mimo_bootstrap,
        "create_all_gather_runtime",
        lambda group, device, **kwargs: gathers.append(kwargs) or object(),
    )
    ipc = object()
    collective, prefill, vocab, context, vision = mimo_bootstrap._collective_runtimes(
        config,
        None,
        None,
        coordinator=SimpleNamespace(spans_hosts=False),
        core_storage=SimpleNamespace(peer_storage=ipc),
        hidden=hidden,
        draft_block_size=draft_block_size,
    )
    assert collective is not None and vocab is not None and vision is not None
    expected_oneshot = min(prefill_chunk, 768) if prefill_chunk < 1024 else 512
    assert reductions == [{"max_tokens": expected_oneshot, "hidden_size": hidden, "ipc": ipc}]
    if prefill_chunk >= 1024:
        assert prefill is not None
        assert dma_calls[0] == {"max_tokens": prefill_chunk, "hidden_size": hidden, "ipc": ipc}
    else:
        assert prefill is collective
        assert len(dma_calls) == 1  # vision DMA only
    if dflash:
        assert context is not None
        # MiMo full-prefill context-gather capacity must stay at full prefill_chunk_size!
        assert gathers[1] == {"max_rows": prefill_chunk, "columns": hidden, "ipc": ipc}
    else:
        assert context is None
        assert len(gathers) == 1


@pytest.mark.parametrize("dflash", [False, True])
def test_mimo_v2_remote_roce_separates_oneshot_and_keeps_full_context_gather(
    monkeypatch, dflash
):
    params = replace(
        mimo_recipe.RECIPE.parameters,
        max_concurrency=16,
        prefill_chunk=16384,
        speculation=mimo_recipe.RECIPE.speculation if dflash else None,
    )
    config = mimo_bootstrap.PreparationConfig(
        devices=(0, 0, 0, 0), hosts=("a", "b", "c", "d"), parameters=params
    )
    hidden = 4096
    roce_calls = []
    runtime = object()
    monkeypatch.setattr(
        mimo_bootstrap,
        "create_roce_runtime",
        lambda group, device, **kwargs: roce_calls.append(kwargs) or runtime,
    )
    channels = mimo_bootstrap._collective_runtimes(
        config,
        None,
        None,
        coordinator=SimpleNamespace(spans_hosts=True),
        core_storage=object(),
        hidden=hidden,
        draft_block_size=8 if dflash else 0,
    )
    assert channels == (runtime, runtime, runtime, runtime if dflash else None, runtime)
    (call,) = roce_calls
    assert call["max_tokens"] == 512
    assert call["pipe_tokens"] >= 16384
    # At chunk=16384, context gather (32 MiB) strictly exceeds vocab gather (~9.3 MiB).
    assert call["gather_bytes"] == 16384 * (hidden // 4) * 2


@pytest.mark.parametrize(("prefill_chunk", "contexts", "expected"), [
    (512, None, 512), (4096, None, 512), (16384, None, 512),
    (4096, (0, 4864), 768),  # The prefix needs a 768-row remainder graph.
    (4096, (0, 4096), 128),  # All prefills use DMA; the draft block sets the bound.
])
@pytest.mark.parametrize("spans_hosts", [False, True])
def test_nemotron_h_channels_size_oneshot_from_actual_callers(
    monkeypatch, prefill_chunk, contexts, expected, spans_hosts
):
    spec = nem_recipe.RECIPE.parameters.speculation
    params = replace(
        nem_recipe.RECIPE.parameters,
        max_concurrency=32,
        prefill_chunk=prefill_chunk,
        speculation=replace(spec, mtp_only=False) if spec is not None else None,
    )
    config = nem_bootstrap.PreparationConfig(
        devices=(0, 0) if spans_hosts else (0, 1),
        hosts=("a", "b") if spans_hosts else None,
        parameters=params,
        benchmark_selection=(BenchmarkSelection(batches=(1,), contexts=contexts, prefill_chunk=prefill_chunk)
                             if contexts is not None else None),
    )
    reductions, dma_calls, roce_calls = [], [], []
    monkeypatch.setattr(
        nem_bootstrap,
        "create_all_reduce_runtime",
        lambda group, device, **kwargs: reductions.append(kwargs) or object(),
    )
    monkeypatch.setattr(
        nem_bootstrap,
        "create_dma_all_reduce_runtime",
        lambda group, device, **kwargs: dma_calls.append(kwargs) or object(),
    )
    monkeypatch.setattr(
        nem_bootstrap,
        "create_all_gather_runtime",
        lambda group, device, **kwargs: object(),
    )
    monkeypatch.setattr(
        nem_bootstrap,
        "create_result_broadcast_runtime",
        lambda group, device, **kwargs: object(),
    )
    monkeypatch.setattr(
        nem_bootstrap,
        "create_roce_runtime",
        lambda group, device, **kwargs: roce_calls.append(kwargs) or object(),
    )
    ipc = object()
    collective, prefill, vocab, result = nem_bootstrap._collective_runtimes(
        config,
        object(),
        None,
        coordinator=SimpleNamespace(spans_hosts=spans_hosts),
        core_storage=SimpleNamespace(peer_storage=ipc),
        hidden=4096,
        vocabulary=131072,
        draft_block_size=4,
        drafting=True,
        prefill_sizes=config.prefill_capacities,
    )
    assert collective is not None and vocab is not None and result is not None
    if spans_hosts:
        assert roce_calls[0]["max_tokens"] == expected
        assert roce_calls[0]["pipe_tokens"] == prefill_chunk
        assert roce_calls[0]["gather_bytes"] == 128 * (131072 // 2) * 2
    else:
        assert reductions == [{"max_tokens": expected, "hidden_size": 4096, "ipc": ipc}]
        if prefill_chunk >= 1024:
            assert prefill is not None
            assert dma_calls == [{"max_tokens": prefill_chunk, "hidden_size": 4096, "ipc": ipc}]
        else:
            assert prefill is collective
            assert dma_calls == []


@pytest.mark.parametrize(("scoring", "expected"), [(False, 256), (True, 512)])
def test_nemotron_h_scored_prefill_channel_with_sparse_catalog(monkeypatch, scoring, expected):
    config = nem_bootstrap.PreparationConfig(
        devices=(0, 0), hosts=("a", "b"),
        parameters=replace(nem_recipe.RECIPE.parameters, prefill_chunk=4096, speculation=None,
                           prompt_logprobs=PromptLogprobsParameters(enabled=scoring)),
    )
    monkeypatch.setattr(nem_bootstrap, "create_roce_runtime", lambda group, device, **kwargs: kwargs)
    reduction, *_ = nem_bootstrap._collective_runtimes(
        config, object(), None, coordinator=SimpleNamespace(spans_hosts=True), core_storage=object(),
        hidden=4096, vocabulary=131072, draft_block_size=0, drafting=False, prefill_sizes=(256, 4096),
    )
    assert reduction["max_tokens"] == expected
    assert reduction["pipe_tokens"] == 4096
