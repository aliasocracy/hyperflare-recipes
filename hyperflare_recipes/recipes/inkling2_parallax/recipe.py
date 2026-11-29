# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Inkling-2-Small single-GPU GB300 SM103 + Grace Parallax recipe."""

from __future__ import annotations

from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.recipes.inkling2.frontend import SAMPLING_DEFAULTS

from .pool import PAGE_TOKENS

try:
    from ignition.parameters import SpeculationParameters
    from hyperflare_recipes.parameters import DraftQuantizationParameters
    from hyperflare_recipes.recipes.inkling2.recipe import Inkling2Parameters

    _HAS_RECIPE_PARAMETERS = True
except ImportError:
    from ignition.declaration import Speculation

    _HAS_RECIPE_PARAMETERS = False

# 8 global target layers + 1 global draft layer x 64 tok x 8 kv_heads x 2 (K|V) x 128 x 1B (FP8 E4M3FN) = 1,179,648 B
_PAGE_BYTES_DRAFT = 9 * PAGE_TOKENS * 8 * 2 * 128
_PAGE_BYTES_PLAIN = 8 * PAGE_TOKENS * 8 * 2 * 128
_STATE_ROW_DRAFT = (40 * 1088 + 4 * 256) * 8 * 2 * 128 + 48 * 3 * (2 * 1024 + 2 * 4608) * 2 + _PAGE_BYTES_DRAFT + 4608 * 4 + 8
_STATE_ROW_PLAIN = 40 * 1088 * 8 * 2 * 128 + 48 * 3 * (2 * 1024 + 2 * 4608) * 2 + _PAGE_BYTES_PLAIN + 4608 * 2 + 8
_GRAPH_BYTES = 5 << 30


def prepare(
    snapshot,
    plan,
    *,
    compile_forwards: bool = False,
    kernel_cache,
    progress,
    retain_graphs: bool = False,
    core_storage=None,
    ranks=None,
):
    from .bootstrap import ParallaxPreparationConfig, prepare_single_gpu

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Inkling-2 SM103 Parallax requires single-GPU (world_size=1) preparation")
    plan_gpus = getattr(plan, "gpus", None)
    devices = (int(plan_gpus[0].index),) if plan_gpus else (0,)
    drafting = getattr(plan, "speculation", None) is not None
    config = ParallaxPreparationConfig(
        **common_preparation_kwargs(
            plan,
            compile_forwards=False,
            kernel_cache=kernel_cache,
            retain_graphs=retain_graphs,
        ),
        devices=devices,
        drafting=drafting,
        hbm_active_slots=getattr(plan, "hbm_active_slots", 265),
        spare_slots=getattr(plan, "spare_slots", 1),
        prefill_stage_mode=getattr(plan, "prefill_stage_mode", "selective"),
        decoder_layers=getattr(plan, "decoder_layers", None),
        benchmark_selection=getattr(plan, "benchmark_selection", None),
    )
    return prepare_single_gpu(
        snapshot,
        config,
        progress=progress,
        core_storage=core_storage,
    )


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


_SHARED = dict(
    name="inkling2_parallax",
    served_model_name="Inkling-2-Small-NVFP4-CSF",
    prepare=prepare,
    usage=usage,
    sampling_defaults=SAMPLING_DEFAULTS,
    checkpoints=(
        Checkpoint(
            alias="inkling-2-small-parallax",
            repository="/data/checkpoints/Inkling-2-Small-NVFP4-CSF",
            revision="local",
            architecture="Inkling2ForConditionalGeneration",
            stored_bytes=525_000_000_000,
            device_bytes=229_200_000_000,
            expansion_bytes=0,
            draft_bytes=2_684_203_392,
        ),
    ),
    context=1048576,
    page_tokens=PAGE_TOKENS,
    verification_rows=0,
    ranks=MappingProxyType({1: RankCosts(_STATE_ROW_DRAFT, _PAGE_BYTES_DRAFT, _GRAPH_BYTES)}),
    plain_ranks=MappingProxyType({1: RankCosts(_STATE_ROW_PLAIN, _PAGE_BYTES_PLAIN, _GRAPH_BYTES)}),
)

if _HAS_RECIPE_PARAMETERS:
    RECIPE = Recipe(
        **_SHARED,
        parameters=Inkling2Parameters(
            max_concurrency=16,
            max_concurrency_limit=32,
            prefill_chunk=8192,
            autotune_effort="off",
            compiled_forwards=False,
            speculation=SpeculationParameters(
                draft_tokens=7,
                max_draft_tokens=7,
                token_capacity=64,
                packed_verification=True,
                graph_budget=16,
            ),
            vision=None,
            draft_quantization=DraftQuantizationParameters(
                draft_head_quantization="nvfp4",
                markov_head_quantization="nvfp4",
                draft_head_choices=("nvfp4", "mxfp8"),
                markov_head_choices=("nvfp4",),
            ),
        ),
    )
else:
    RECIPE = Recipe(
        **_SHARED,
        concurrency=16,
        max_concurrency=32,
        max_draft_tokens=7,
        prefill_chunk=8192,
        speculation=Speculation(draft_tokens=7, token_capacity=64),
    )
