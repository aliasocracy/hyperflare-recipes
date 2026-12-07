# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Vocabulary-parallel Inkling 2 embedding rows and softcapped logits of one rank.

Each rank holds `width` consecutive rows of the padded 201024-row embedding and
unembedding tables, starting at `rank * width`; rows past the table are zero.
The embedding contributes a token's row on the rank that holds it and zero
elsewhere, so the cross-rank sum is the row exactly. Logits project the final
normalized hidden state in FP32, apply `softcap * tanh(x / softcap)` and are
`-inf` at IDs from the valid vocabulary size on.
"""

from __future__ import annotations

import torch

from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.vocabulary import WidenedQuantizedProjection


def head_rows(weight):
    """Number of vocabulary rows held by a BF16 or quantized head shard."""
    return weight.shape[0] if isinstance(weight, torch.Tensor) else weight.out_features


def embedding_rows(table, ids, first):
    """This rank's embedding rows of `ids`, zero for IDs another rank holds and for padded rows (`ids < 0`).

    `first` is the token ID of the rank's first table row, `rank * width`; compiled
    forwards pass it as a device tensor so that every rank binds the same code.
    """
    width = table.shape[0]
    local = ids - first
    inside = (local >= 0) & (local < width)
    return torch.where(inside[:, None], table[local.clamp(0, width - 1)], 0)


class PreparedLogits:
    """FP32 logits of this rank's vocabulary columns with the softcap and the valid-vocabulary mask."""

    def __init__(self, weight, text, rank, *, tokens, session, name, workspace=None, examples=None):
        from ignition.preparation.examples import declaration_tensor

        examples = {} if examples is None else examples
        columns = head_rows(weight)
        device = (weight.device if isinstance(weight, torch.Tensor)
                  else weight.weight.values.device if hasattr(weight, "weight") else weight.values.device)
        source = declaration_tensor(examples, "inkling.logits.source", (tokens, text.hidden), torch.bfloat16, device)
        output = declaration_tensor(examples, "inkling.logits.local", (tokens, columns), torch.float32, device)
        if isinstance(weight, torch.Tensor):
            projection = UnquantizedProjection(source, weight, output, session=session, name=f"{name}.projection")
        else:
            rounded = declaration_tensor(examples, "inkling.logits.local_bf16", (tokens, columns), torch.bfloat16, device)
            projection = WidenedQuantizedProjection(source, weight, output, session=session, name=f"{name}.projection",
                                                    activation_mode="a16", workspace=workspace, rounded=rounded)
        self.projection = projection.functional(session=session)
        self.softcap = text.softcap
        # Rank-dependent values are device data, so every rank binds the same compiled code.
        self.valid_columns = rank * columns + torch.arange(columns, device=device) < text.valid_vocabulary

    def __call__(self, hidden):
        logits = self.projection(hidden)
        capped = self.softcap * torch.tanh(logits / self.softcap)
        return torch.where(self.valid_columns, capped, float("-inf"))
