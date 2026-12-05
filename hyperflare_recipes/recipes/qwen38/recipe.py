# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qualified checkpoint, parameters, serving range, and memory costs of the Qwen 3.8 recipe."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
import json
from pathlib import Path
from types import MappingProxyType

from ignition.declaration import (
    Checkpoint,
    RankCosts,
    RankUsage,
    Recipe,
    SamplingDefaults,
    SamplingRange,
    SpeculativeMethod,
)
from ignition.errors import UsageError
from ignition.parameters import (
    MixedPrefillParameters,
    ParameterContext,
    ParameterScope,
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
    VisionParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    DraftQuantizationParameters,
    NativeDenseActivationsParameters,
    OnlineMXFP8Parameters,
    StreamOverlapParameters,
    TieredMoeOffloadParameters,
)
from .checkpoint_schema import ARCHITECTURE, MODEL_ID, REVISION, TEXT_GEOMETRY
from .draft_config import WEIGHT_BYTES
from .geometry import QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY, geometry_for_config

# Twelve target sparse-attention layers each store one page; learned drafts add the draft layer's.
_TARGET_PAGE_LAYERS = 12
# Rough estimates of what a rank holds beyond stored weights, state rows, and
# pages: prepared weight layouts, replicated tensors, operator scratch, graphs, and
# the CUDA context. They serve every speculation setting.
_GRAPH_BYTES = {1: 7168 << 20, 2: 8000 << 20, 4: 8576 << 20}
_GRAPH_BYTES_QWEN4_35B = {1: 5120 << 20, 2: 5632 << 20, 4: 6144 << 20}
_MOE_DECODE_A16_INTERMEDIATE_WIDTH = 640


def _costs(state_row_bytes, page_layer_bytes, graph_bytes, *, speculating, target_layers=_TARGET_PAGE_LAYERS):
    layers = target_layers + int(speculating)
    return RankCosts(state_row_bytes, layers * page_layer_bytes, graph_bytes)


def _geometry_for_context(context: ParameterContext):
    if ((context.checkpoint is not None and context.checkpoint.architecture == QWEN4_35B_GEOMETRY.architecture)
            or (context.recipe is not None and context.recipe.name == QWEN4_35B_GEOMETRY.name)):
        return QWEN4_35B_GEOMETRY
    return QWEN38_GEOMETRY


@dataclass(frozen=True)
class Qwen38Checkpoint(Checkpoint):
    """Qwen3.8 checkpoint carrying the checkpoint configuration's validated rotary parameters."""

    rope_parameters: Mapping[str, object] | None = None


@dataclass(frozen=True)
class Qwen38Parameters(RecipeParameters):
    """Preparation parameters for Qwen3.8 Flash Next."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    stream_overlap: StreamOverlapParameters = StreamOverlapParameters()
    online_mxfp8: OnlineMXFP8Parameters = OnlineMXFP8Parameters()
    draft_quantization: DraftQuantizationParameters = DraftQuantizationParameters(
        draft_head_choices=("mxfp8", "nvfp4"),
    )
    tiered_moe_offload: TieredMoeOffloadParameters = TieredMoeOffloadParameters(
        offloaded_expert_bytes=67_947_724_800,
        default_predictor_model="qwen38",
    )
    force_moe_decode_a16: bool = param(
        False,
        flag="--force-moe-decode-a16",
        group="advanced options",
        boolean_optional=True,
        scope=ParameterScope.DEPLOYMENT,
        help="use W4A16 target routed experts for decode and verification, with calibrated A4 prefill;"
             " requires SM120/121 and separate prefill graphs",
        status_label=lambda v: "MoE decode A16 / prefill A4" if v else None,
    )
    shard_hyperconnections: bool = param(
        False,
        flag="--shard-hyperconnections",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="replicated",
        help="shard hyperconnection bottlenecks across TP ranks with BF16 gate-logit reduction",
        status_label=lambda v: "BF16 sharded hyperconnections" if v else None,
    )

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        geometry = _geometry_for_context(context)
        if (context.checkpoint is not None and context.checkpoint.context is not None
                and context.checkpoint.context > geometry.max_position_embeddings
                and any(gpu.capability == (10, 3) for gpu in context.gpus)):
            raise UsageError("a rope-scaled context is not measured on SM103")
        if self.force_moe_decode_a16:
            if any(gpu.capability not in ((12, 0), (12, 1)) for gpu in context.gpus):
                raise UsageError("--force-moe-decode-a16 requires SM120/121 packed NVFP4 experts")
            if context.world_size is not None and (geometry.moe_intermediate_size // context.world_size) % 64:
                raise UsageError(
                    "--force-moe-decode-a16 requires rank-local expert intermediate width divisible by 64"
                )
            if self.mixed_prefill is not None and self.mixed_prefill.enabled:
                raise UsageError(
                    "--force-moe-decode-a16 cannot accompany --mixed-prefill: combined rows share one expert precision"
                )
        if self.shard_hyperconnections and context.world_size is not None and context.world_size < 2:
            raise UsageError("--shard-hyperconnections requires tensor parallelism")
        if (
            self.online_mxfp8.enabled
            or self.draft_quantization.draft_head_quantization is not None
        ) and (self.speculation is None or self.speculation.method != "dflash2"):
            raise UsageError("Flash Next online MXFP8 and draft head conversion require --speculative-method dflash2")

    def to_dict(self, context: ParameterContext | None = None) -> dict:
        result = super().to_dict(context)
        checkpoint = None if context is None else context.checkpoint
        if isinstance(checkpoint, Qwen38Checkpoint) and checkpoint.rope_parameters is not None:
            result["rope_parameters"] = dict(checkpoint.rope_parameters)
        return result


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False, core_storage=None,
            ranks=None):
    """Prepare the plan's catalog and speculation settings on process-local GPUs 0 through N-1.

    With `ranks`, rank zero's multi-host rendezvous, each rank uses its own host's GPU 0.
    Preparation backs a bounded KV working set; Helios sizes the serving cache.
    """
    from .bootstrap import PreparationConfig, prepare_model, prepare_rank

    speculation = plan.speculation
    draft_snapshot = None
    if speculation is not None and speculation.method == "dflash2":
        from huggingface_hub import snapshot_download
        from .draft_config import REPOSITORY, REVISION

        draft_snapshot = Path(snapshot_download(
            REPOSITORY, revision=REVISION, cache_dir=plan.hub_cache,
            allow_patterns=("config.json", "model.safetensors"),
        ))
    geometry = (
        QWEN4_35B_GEOMETRY
        if plan.checkpoint.architecture == QWEN4_35B_GEOMETRY.architecture
        else QWEN38_GEOMETRY
    )
    prep_kwargs = common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs,
    )
    if plan.parameters.tiered_moe_offload.enabled:
        from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment

        resolved_offload = TieredMoeAttachment.resolve_parameters(
            plan.parameters.tiered_moe_offload, model_tag=geometry.name, hub_cache=plan.hub_cache,
        )
        prep_kwargs["parameters"] = replace(prep_kwargs["parameters"], tiered_moe_offload=resolved_offload)
    config = PreparationConfig(
        **prep_kwargs,
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
        draft_snapshot=draft_snapshot,
        geometry=geometry,
    )
    if plan.world_size == 1:
        storage = {} if core_storage is None else {"core_storage": core_storage}
        return prepare_model(snapshot, config, progress=progress, compile_decoder=compile_forwards,
                             **storage)
    from ignition.preparation.rank_group import prepare_group

    return prepare_group(snapshot, config, prepare_rank, progress=progress, core_storage=core_storage,
                         ranks=ranks, checkpoint=plan.checkpoint)


def inspect_replacement(metadata, replacement):
    """Serve the context the checkpoint directory's own rotary configuration declares."""
    from .checkpoint import CheckpointError, serving_context

    raw = json.loads((metadata / "config.json").read_text())
    text = raw.get("text_config")
    if not isinstance(text, dict) or "rope_parameters" not in text:
        return None  # Preparation validates the whole configuration.
    geometry = geometry_for_config(raw) if "architectures" in raw or "model_type" in raw else QWEN38_GEOMETRY
    try:
        context = serving_context(text, geometry=geometry)
    except CheckpointError as error:
        raise UsageError(str(error)) from error
    if context == geometry.max_position_embeddings:
        return None
    values = {item.name: getattr(replacement, item.name) for item in fields(Checkpoint)}
    values["context"] = context
    return Qwen38Checkpoint(**values, rope_parameters=MappingProxyType(dict(text["rope_parameters"])))


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


RECIPE = Recipe(
    name="qwen38",
    served_model_name="Qwen3.8-Flash-Next",
    prepare=prepare,
    usage=usage,
    inspect_replacement=inspect_replacement,
    # Thinking defaults; bounds span thinking/instruct presets: https://huggingface.co/Qwen/Qwen3.8-Flash-Next#best-practices.
    sampling_defaults=SamplingDefaults(
        temperature=1., top_p=.95, top_k=20,
        ranges={"temperature": SamplingRange(.7, 1.), "top_p": SamplingRange(.8, .95),
                "presence_penalty": SamplingRange(0., 2.)},
    ),
    checkpoints=(
        Checkpoint(
            alias="qwen3.8-flash", repository=MODEL_ID, revision=REVISION, architecture=ARCHITECTURE,
            stored_bytes=102_329_644_144,
            # Decoder, vision, and draft tensors; PLE rows are delivered through compact inputs.
            device_bytes=73_529_505_900,
            # The MTP module's tensors.
            draft_bytes=1_596_720_640,
            # Routed-expert block scales expand at load from 4,156,604,564 CSF bytes to
            # 48 layers x 512 experts x 307,200 bytes.
            expansion_bytes=3_393_142_636,
        ),
    ),
    context=262144,
    page_tokens=64,
    parameters=Qwen38Parameters(
        max_concurrency=32,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=5,
            max_draft_tokens=7,
            token_capacity=128,
            method="mtp",
            supported_methods=("mtp", "dflash2"),
        ),
        vision=VisionParameters(),
        prompt_logprobs=PromptLogprobsParameters(),
        mixed_prefill=MixedPrefillParameters(),
    ),
    verification_rows=0,
    ranks=MappingProxyType({
        1: _costs(122_014_720, 69_632, _GRAPH_BYTES[1], speculating=True),
        2: _costs(61_246_464, 36_864, _GRAPH_BYTES[2], speculating=True),
        4: _costs(31_091_712, 36_864, _GRAPH_BYTES[4], speculating=True),
    }),
    plain_ranks=MappingProxyType({
        1: _costs(116_505_344, 69_632, _GRAPH_BYTES[1], speculating=False),
        2: _costs(58_383_104, 36_864, _GRAPH_BYTES[2], speculating=False),
        4: _costs(29_518_592, 36_864, _GRAPH_BYTES[4], speculating=False),
    }),
    speculative_methods=MappingProxyType({
        "dflash2": SpeculativeMethod(MappingProxyType({
            1: _costs(142_821_120, 69_632, _GRAPH_BYTES[1] + (1 << 30), speculating=False),
            2: _costs(71_632_640, 36_864, _GRAPH_BYTES[2] + (1 << 30), speculating=False),
            4: _costs(36_235_008, 36_864, _GRAPH_BYTES[4] + (1 << 30), speculating=False),
        }), draft_bytes=WEIGHT_BYTES, label="DFlash2", mixed_prefill=False),
    }),
    max_images=4,
    image_bytes=32 << 20,
)

QWEN4_35B_RECIPE = Recipe(
    name="qwen4_35b",
    served_model_name="Qwen4-35B-A3B",
    prepare=prepare,
    usage=usage,
    inspect_replacement=inspect_replacement,
    # Thinking mode: https://huggingface.co/Qwen/Qwen4-35B-A3B#api-usage
    # (temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0;
    # non-thinking mode recommends temperature=0.7, top_p=0.80, presence_penalty=1.5).
    sampling_defaults=SamplingDefaults(
        temperature=1., top_p=.95, top_k=20,
        ranges={"temperature": SamplingRange(.7, 1.), "top_p": SamplingRange(.8, .95),
                "presence_penalty": SamplingRange(0., 1.5)},
    ),
    checkpoints=(
        Checkpoint(
            alias="qwen4-35b-a3b",
            repository="local-inference-lab/Qwen4-35B-A3B-NVFP4",
            revision="42496ec4a707b56858943534cf3cd5b5aab93f15",
            architecture=QWEN4_35B_GEOMETRY.architecture,
            stored_bytes=45_621_909_066,
            device_bytes=25_141_450_314,
            draft_bytes=1_717_249_536,
            expansion_bytes=0,
        ),
        Checkpoint(
            alias="qwen4-35b-a3b-mxfp8",
            repository="eidonix/Qwen4-35B-A3B-MXFP8",
            revision="f1feaf4809b74ff9cb0e1db87f6946a115f4b3d5",
            architecture=QWEN4_35B_GEOMETRY.architecture,
            stored_bytes=60_740_793_778,
            device_bytes=40_260_335_026,
            draft_bytes=1_717_249_536,
            expansion_bytes=0,
        ),
        Checkpoint(
            alias="qwen4-35b-a3b-hybrid",
            repository="eidonix/Qwen4-35B-A3B-NVFP4-MXFP8-Hybrid",
            revision="4590c68c1b492faeb5385458e517aa9746225192",
            architecture=QWEN4_35B_GEOMETRY.architecture,
            stored_bytes=41_216_665_708,
            device_bytes=29_696_407_660,
            draft_bytes=1_717_249_536,
            expansion_bytes=0,
        ),
    ),
    context=QWEN4_35B_GEOMETRY.max_position_embeddings,
    page_tokens=64,
    parameters=Qwen38Parameters(
        max_concurrency=32,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=5,
            max_draft_tokens=7,
            token_capacity=128,
            method="mtp",
            supported_methods=("mtp",),
        ),
        vision=VisionParameters(),
        prompt_logprobs=PromptLogprobsParameters(),
        mixed_prefill=MixedPrefillParameters(),
        tiered_moe_offload=TieredMoeOffloadParameters(
            offloaded_expert_bytes=18_119_393_280,
        ),
    ),
    verification_rows=0,
    ranks=MappingProxyType({
        1: _costs(69_005_312, 69_632, _GRAPH_BYTES_QWEN4_35B[1], speculating=True, target_layers=10),
        2: _costs(34_697_216, 36_864, _GRAPH_BYTES_QWEN4_35B[2], speculating=True, target_layers=10),
        4: _costs(17_739_776, 36_864, _GRAPH_BYTES_QWEN4_35B[4], speculating=True, target_layers=10),
    }),
    plain_ranks=MappingProxyType({
        1: _costs(65_255_680, 69_632, _GRAPH_BYTES_QWEN4_35B[1], speculating=False, target_layers=10),
        2: _costs(32_733_440, 36_864, _GRAPH_BYTES_QWEN4_35B[2], speculating=False, target_layers=10),
        4: _costs(16_636_160, 36_864, _GRAPH_BYTES_QWEN4_35B[4], speculating=False, target_layers=10),
    }),
    max_images=4,
    image_bytes=32 << 20,
)
