# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Sample a restored reference-model prefix through shared request handling."""

import torch

from hyperflare_recipes.components.resume import PreparedResumeState
from hyperflare_recipes.recipes.deepseek41.reference_model import prepare_target_head_projection
from ignition.components.sampling import PreparedSampling


class ReferenceResume:
    def __init__(self, model, requests, pool, inputs, completion, frame, sequence, *, rows, session,
                 speculation_enabled=True, workspace=None, name=None):
        if requests.vocab_size != model.cfg.vocab_size:
            raise ValueError("reference resume vocabulary differs from request storage")
        if type(speculation_enabled) is not bool:
            raise TypeError("speculation_enabled must be a boolean")
        self.model = model
        self.state = PreparedResumeState(requests, pool.reserved_region("last_hidden"), inputs.row_slot_ids[:rows],
            inputs.row_generations[:rows], inputs.live_rows, world_size=1,
            state_rows=inputs.request_state_rows).functional()
        device = requests.generation.device
        proj_name = f"reference.target_head.{name}" if name else f"reference.target_head.resume.{rows}"
        self.target_head_proj, logit_dtype = prepare_target_head_projection(
            model, rows, device=device, session=session, workspace=workspace, name=proj_name)
        example = torch.empty((rows, model.cfg.vocab_size), dtype=logit_dtype, device=device)
        self.sampling = PreparedSampling(example, requests, inputs.row_slot_ids[:rows],
            inputs.row_generations[:rows], inputs.live_rows, completion, frame, sequence)
        self.sampling.prepare()
        self.sampling.functional(session=session)

    def __call__(self):
        from deepinfer.model_executor.layers.sampler_utils import get_logits

        validation, present = self.state.validate()
        hidden = self.state.gather(validation, present=present)
        if self.target_head_proj is not None:
            logits = self.target_head_proj(hidden.contiguous())
        else:
            logits = get_logits(hidden, self.model.lm_head.weight, self.model.cfg.vocab_size)
        self.sampling.run(logits)
