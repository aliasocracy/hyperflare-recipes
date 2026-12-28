# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DFlash2 context projection and block proposal for the Glimmer 1.5 text decoder."""

from functools import partial

import torch

from hyperflare_recipes.components.dflash2_preparation import DFlash2Preparation
from hyperflare_recipes.components.vocabulary_topk import bounded_vocabulary_top_k

from .attention import projection_activation_mode
from .config import PAGE_TOKENS
from .recipe import RECIPE


def _target_decoder(weights, tables, scratch, metadata, pool, *, compact_logits: bool = False, **kwargs):
    from .decoder import PreparedDecoder

    return PreparedDecoder(weights, scratch, metadata, pool, compact_logits=compact_logits, **kwargs)


def _conv_is_sharded(weights) -> bool:
    draft = getattr(weights, "draft", None)
    layers = None if draft is None else getattr(draft, "layers", None)
    if not layers:
        return True
    proj = layers[0].attention_conv["projection"]
    out_rows = proj.shape[0] if isinstance(proj, torch.Tensor) else proj.out_features
    draft_cfg = weights.config.draft
    d = draft_cfg.text["dflash_config"]
    full_channels = 2 * d["conv_kernel_size"] * (draft_cfg.text["hidden_size"] // d["conv_group_size"])
    return out_rows < full_channels


class SpeculativePreparation(DFlash2Preparation):
    def __init__(self, weights, pool, requests, inputs, scratch, *, embedding_runtime, **kwargs):
        top_k = bounded_vocabulary_top_k(RECIPE.sampling_defaults, capacity=64)
        super().__init__(
            weights, pool, requests, inputs, scratch,
            decoder=partial(_target_decoder, embedding_runtime=embedding_runtime),
            embedding=weights.embedding,
            head=weights.head,
            page_tokens=PAGE_TOKENS,
            gather_runtime=embedding_runtime,
            shortlist_runtime=embedding_runtime,
            target_topk_runtime=embedding_runtime,
            logprob_runtime=embedding_runtime,
            result_runtime=embedding_runtime,
            block_proposal_broadcast=top_k is not None,
            shortlist_only=True,
            vocabulary_top_k=top_k,
            valid_vocabulary=weights.config.vocabulary,
            head_activation_mode=projection_activation_mode(weights.head),
            convolution_runtime=embedding_runtime if _conv_is_sharded(weights) else None,
            **kwargs,
        )
