# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared recurrent corrections for sequential draws from parallel draft logits."""

import weakref

import torch
from torch.fx.experimental.proxy_tensor import get_proxy_mode
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from triton.runtime.jit import MockTensor

from ignition.preparation.persistent import persistent_copy, persistent_empty
from ignition.preparation.triton import launch_triton, prepare_triton
from .embedding import PreparedEmbedding
from .linear import prepare_projection
from .markov_sampling import PreparedRowScaledFP8MarkovProjection, RowScaledFP8MarkovWeight


def recurrent_gate(raw, state):
    """Round each gate, product, and state update to checkpoint BF16 precision."""
    gate, candidate, output = raw.bfloat16().chunk(3, -1)
    gate = gate.float().sigmoid().bfloat16()
    candidate = candidate.float().tanh().bfloat16()
    keep = (gate.float() * state.float()).bfloat16()
    update = ((1. - gate.float()).bfloat16().float() * candidate.float()).bfloat16()
    state = (keep.float() + update.float()).bfloat16()
    return state, output.float().tanh().bfloat16()


def corrected_logits(base, correction, softcap):
    """Add BF16 logits before applying the FP32 softcap and BF16 output rounding."""
    summed = (base.float() + correction.float()).bfloat16().float()
    return (softcap * (summed / softcap).tanh()).bfloat16()


@triton.jit
def _corrected_logits_kernel(
    Base,
    Correction,
    HeadBias,
    Out,
    base_stride,
    corr_stride,
    out_stride,
    softcap,
    N: tl.constexpr,
    B: tl.constexpr,
    HAS_BASE: tl.constexpr,
    HAS_HEAD_BIAS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * B + tl.arange(0, B)
    mask = cols < N
    corr = tl.load(Correction + row * corr_stride + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_HEAD_BIAS:
        corr = corr + tl.load(HeadBias + cols, mask=mask, other=0.0).to(tl.float32)
    corr = corr.to(tl.bfloat16).to(tl.float32)
    if HAS_BASE:
        base = tl.load(Base + row * base_stride + cols, mask=mask, other=0.0).to(tl.float32)
        summed = (base + corr).to(tl.bfloat16).to(tl.float32)
    else:
        summed = corr
    capped = (softcap * libdevice.tanh(tl.div_rn(summed, softcap))).to(tl.bfloat16)
    tl.store(Out + row * out_stride + cols, capped, mask=mask)


def _split_context_weight(context_weight, session):
    """Split a [3*rank, 2*hidden] context matrix into hidden and target-context halves."""
    if isinstance(context_weight, tuple) and len(context_weight) == 2:
        w_hidden, w_context = context_weight
        hidden = w_hidden.shape[1] if isinstance(w_hidden, torch.Tensor) else w_hidden.in_features
        return w_hidden, w_context, hidden

    cache = None
    if session is not None:
        cache = getattr(session, "_recurrent_context_splits", None)
        if cache is None:
            cache = {}
            session._recurrent_context_splits = cache

    if isinstance(context_weight, torch.Tensor):
        hidden = context_weight.shape[1] // 2
        key = (id(context_weight), context_weight.data_ptr(), tuple(context_weight.shape))
        if cache is not None and key in cache:
            ref, w_hidden, w_context = cache[key]
            if ref() is context_weight:
                return w_hidden, w_context, hidden
        w_hidden = persistent_copy(context_weight[:, :hidden].contiguous())
        w_context = persistent_copy(context_weight[:, hidden:].contiguous())
        if cache is not None:
            cache[key] = (weakref.ref(context_weight), w_hidden, w_context)
        return w_hidden, w_context, hidden

    from b12x.gemm.blockscaled._linear import MXFP8LinearWeight

    hidden = context_weight.in_features // 2
    if isinstance(context_weight, MXFP8LinearWeight) and context_weight.in_features % 2 == 0 and hidden % 32 == 0:
        key = (id(context_weight), context_weight.weight.values.data_ptr(), context_weight.in_features)
        if cache is not None and key in cache:
            ref, w_hidden, w_context = cache[key]
            if ref() is context_weight:
                return w_hidden, w_context, hidden
        from b12x.gemm._shared.wo_mxfp8 import materialize_mxfp8_scale_rows
        from b12x.gemm.blockscaled import pack_weight

        values = context_weight.weight.values.squeeze(-1)
        scales = materialize_mxfp8_scale_rows(context_weight.weight).view(torch.uint8).squeeze(0)
        w_hidden = pack_weight(
            values[:, :hidden].contiguous(),
            scales[:, :hidden // 32].contiguous(),
            recipe="mxfp8",
            allocate=persistent_empty,
        )
        w_context = pack_weight(
            values[:, hidden:2 * hidden].contiguous(),
            scales[:, hidden // 32:2 * hidden // 32].contiguous(),
            recipe="mxfp8",
            allocate=persistent_empty,
        )
        if cache is not None:
            cache[key] = (weakref.ref(context_weight), w_hidden, w_context)
        return w_hidden, w_context, hidden

    return None, None, hidden


class PreparedRecurrentProposalHead:
    """Keep recurrence state inside one block while retaining its actual sampled q."""

    def __init__(self, weights, tokens, *, session, name, workspace=None, max_steps=7):
        rows, device = tokens.numel(), tokens.device
        rank = weights.embedding.shape[1]
        w_hidden, w_context, hidden = _split_context_weight(weights.context_weight, session)
        self.rows, self.rank, self.hidden = rows, rank, hidden
        self.max_steps = max_steps
        self.softcap = float(weights.softcap)
        self.context_bias = weights.bias
        self.hidden_weight = w_hidden
        self.context_weight = w_context
        self._split_context = w_hidden is not None
        self._hidden_quantized = w_hidden is not None and not isinstance(w_hidden, torch.Tensor)
        self._context_quantized = (
            (not isinstance(w_context, torch.Tensor))
            if w_context is not None
            else (not isinstance(weights.context_weight, torch.Tensor))
        )
        self._dynamic_quantized = not isinstance(weights.state_weight, torch.Tensor)

        embedding = torch.empty((rows, rank), dtype=torch.bfloat16, device=device)
        dynamic = torch.empty((rows, 2 * rank), dtype=torch.bfloat16, device=device)
        raw_fp32 = torch.empty((rows, 3 * rank), dtype=torch.float32, device=device)
        raw_bf16 = torch.empty((rows, 3 * rank), dtype=torch.bfloat16, device=device)

        head_rows = weights.head.shape[0] if isinstance(weights.head, torch.Tensor) else weights.head.out_features
        self.head_rows = head_rows
        self._row_scaled_head = isinstance(weights.head, RowScaledFP8MarkovWeight)
        self.head_bias = weights.head_bias if self._row_scaled_head else None

        self.embed = PreparedEmbedding(weights.embedding, tokens, embedding,
            session=session, name=name + ".embedding").functional(session=session, dynamic_inputs=True)

        if self._split_context:
            single_hidden = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
            batch_hidden = torch.empty((rows * max_steps, hidden), dtype=torch.bfloat16, device=device)
            ctx_out = raw_bf16 if self._context_quantized else raw_fp32
            hid_out = raw_bf16 if self._hidden_quantized else raw_fp32
            batch_out = torch.empty(
                (rows * max_steps, 3 * rank),
                dtype=torch.bfloat16 if self._hidden_quantized else torch.float32,
                device=device,
            )
            self.context_proj = prepare_projection(
                single_hidden, w_context, ctx_out,
                session=session, name=name + ".context", workspace=workspace,
            ).functional(session=session)
            self.hidden_step = prepare_projection(
                single_hidden, w_hidden, hid_out,
                session=session, name=name + ".hidden", workspace=workspace,
            ).functional(session=session)
            self.hidden_batch = prepare_projection(
                batch_hidden, w_hidden, batch_out,
                session=session, name=name + ".hidden_batch", workspace=workspace,
            ).functional(session=session)
            self.context = None
            self._ctx_buf = persistent_empty((rows, 3 * rank), dtype=torch.float32, device=device)
        else:
            context = torch.empty((rows, 2 * hidden), dtype=torch.bfloat16, device=device)
            ctx_out = raw_bf16 if self._context_quantized else raw_fp32
            self.context = prepare_projection(
                context, weights.context_weight, ctx_out,
                session=session, name=name + ".context", workspace=workspace,
            ).functional(session=session)
            self.context_proj = self.hidden_step = self.hidden_batch = self._ctx_buf = None
        self._ctx_cache_meta = None

        dyn_out = raw_bf16 if self._dynamic_quantized else raw_fp32
        self.dynamic = prepare_projection(
            dynamic, weights.state_weight, dyn_out,
            session=session, name=name + ".dynamic", workspace=workspace,
        ).functional(session=session)

        if self._row_scaled_head:
            correction = torch.empty((rows, head_rows), dtype=torch.float32, device=device)
            self.output = PreparedRowScaledFP8MarkovProjection(
                embedding, weights.head, correction, session=session, name=name + ".output",
            ).functional(session=session)
        else:
            correction = torch.empty((rows, head_rows), dtype=torch.bfloat16, device=device)
            self.output = prepare_projection(
                embedding, weights.head, correction,
                bias=weights.head_bias, session=session, name=name + ".output", workspace=workspace,
            ).functional(session=session)

        self._logits_programs = {}
        if device.type == "cuda" and self.softcap > 0:
            self._declare_logits_kernels()

    def _compile_logits_kernel(self, has_base: bool, aligned: bool):
        corr_dtype = torch.float32 if self._row_scaled_head else torch.bfloat16
        has_head_bias = self.head_bias is not None
        block = 1024
        stride = max(self.head_rows, 16) if aligned else 17
        grid = (self.rows, triton.cdiv(self.head_rows, block), 1)
        args = (
            MockTensor(torch.bfloat16 if has_base else corr_dtype, (1,)),
            MockTensor(corr_dtype, (1,)),
            MockTensor(torch.bfloat16 if has_head_bias else corr_dtype, (1,)),
            MockTensor(torch.bfloat16, (1,)),
            stride, stride, stride, self.softcap,
        )
        return prepare_triton(
            _corrected_logits_kernel,
            args,
            grid,
            N=self.head_rows,
            B=block,
            HAS_BASE=has_base,
            HAS_HEAD_BIAS=has_head_bias,
            num_warps=4,
            enable_fp_fusion=False,
        ).compiled

    def _declare_logits_kernels(self):
        aligned = (self.head_rows % 16) == 0
        for has_base in (True, False):
            self._logits_programs[(has_base, aligned)] = self._compile_logits_kernel(has_base, aligned)

    def _project_context(self, context: torch.Tensor) -> torch.Tensor:
        ctx_in = context if context.is_contiguous() else context.contiguous()
        projected = self.context_proj(ctx_in)
        if projected.dtype != torch.float32:
            projected = projected.float()
        return projected + self.context_bias

    def _project_hidden_batch(self, flat_in: torch.Tensor) -> torch.Tensor:
        flat_rows = flat_in.shape[0]
        batch_cap = self.rows * self.max_steps
        if flat_rows == batch_cap:
            return self.hidden_batch(flat_in)
        if flat_rows == self.rows:
            return self.hidden_step(flat_in)
        if flat_rows < batch_cap:
            if not self._hidden_quantized and not self.hidden_batch.dense:
                from b12x.gemm import bf16_gemv

                out = torch.empty((flat_rows, 3 * self.rank), dtype=torch.float32, device=flat_in.device)
                return bf16_gemv.mm(flat_in, self.hidden_weight, out=out, plan=self.hidden_batch.plan)
            if self._hidden_quantized and not self.hidden_batch.sm103:
                from b12x.gemm import blockscaled

                out = torch.empty((flat_rows, 3 * self.rank), dtype=torch.bfloat16, device=flat_in.device)
                ws = torch.empty(self.hidden_batch.workspace_nbytes, dtype=torch.uint8, device=flat_in.device)
                return blockscaled.mm(flat_in, self.hidden_weight, out=out, plan=self.hidden_batch.plan, workspace=ws)
            padded = torch.zeros((batch_cap, self.hidden), dtype=flat_in.dtype, device=flat_in.device)
            padded[:flat_rows].copy_(flat_in)
            return self.hidden_batch(padded)[:flat_rows]
        chunks = [self._project_hidden_batch(flat_in[start:start + batch_cap])
                  for start in range(0, flat_rows, batch_cap)]
        return torch.cat(chunks, dim=0)

    def precompute_hidden(self, hidden_steps: torch.Tensor) -> torch.Tensor | None:
        """Project all draft hidden steps ``[steps, b, hidden]`` or ``[steps * b, hidden]`` in one call."""
        if not self._split_context:
            return None
        if hidden_steps.ndim == 3:
            steps, batch, hidden = hidden_steps.shape
            prefix = (steps, batch)
        elif hidden_steps.ndim == 2:
            batch, hidden = hidden_steps.shape
            prefix = (batch,)
        else:
            raise ValueError("precompute_hidden requires a [steps, batch, hidden] or [rows, hidden] tensor")
        flat_rows = hidden_steps.numel() // hidden
        if flat_rows == 0:
            return torch.empty((*prefix, 3 * self.rank), dtype=torch.float32, device=hidden_steps.device)
        flat_in = hidden_steps.reshape(flat_rows, hidden)
        if not flat_in.is_contiguous():
            flat_in = flat_in.contiguous()
        projected = self._project_hidden_batch(flat_in)
        if projected.dtype != torch.float32:
            projected = projected.float()
        return projected.view(*prefix, 3 * self.rank)

    def _get_ctx_proj(self, context: torch.Tensor) -> torch.Tensor:
        if torch.compiler.is_compiling() or get_proxy_mode() is not None:
            return self._ctx_buf
        capturing = context.is_cuda and torch.cuda.is_current_stream_capturing()
        stream = torch.cuda.current_stream(context.device).cuda_stream if context.is_cuda else 0
        meta = self._ctx_cache_meta
        if meta is not None:
            ref, ptr, version, was_capturing, cached_stream = meta
            if (ref() is context and ptr == context.data_ptr() and version == context._version
                    and was_capturing == capturing and cached_stream == stream):
                return self._ctx_buf
        self._ctx_buf.copy_(self._project_context(context))
        self._ctx_cache_meta = (weakref.ref(context), context.data_ptr(), context._version, capturing, stream)
        return self._ctx_buf

    def _apply_corrected_logits(self, base, correction, out):
        has_base = base is not None
        has_head_bias = self.head_bias is not None
        if out is None:
            out = torch.empty((correction.shape[0], self.head_rows), dtype=torch.bfloat16, device=correction.device)
        if (out.is_cuda and correction.is_cuda and out.stride(-1) == 1 and correction.stride(-1) == 1
                and (not has_base or (base.is_cuda and base.stride(-1) == 1))
                and self.softcap > 0):
            base_tensor = base if has_base else correction
            bias_tensor = self.head_bias if has_head_bias else correction
            base_stride = base.stride(0) if has_base else correction.stride(0)
            corr_stride = correction.stride(0)
            out_stride = out.stride(0)
            block = 1024
            grid = (correction.shape[0], triton.cdiv(self.head_rows, block), 1)
            args = (
                base_tensor, correction, bias_tensor, out,
                base_stride, corr_stride, out_stride, self.softcap,
            )
            options = dict(
                N=self.head_rows, B=block, HAS_BASE=has_base, HAS_HEAD_BIAS=has_head_bias,
                num_warps=4, enable_fp_fusion=False,
            )
            if torch.compiler.is_compiling() or get_proxy_mode() is not None:
                launch_triton(_corrected_logits_kernel, None, args, grid, **options)
            else:
                aligned = (base_stride % 16 == 0) and (corr_stride % 16 == 0) and (out_stride % 16 == 0)
                key = (has_base, aligned)
                compiled = self._logits_programs.get(key)
                if compiled is None:
                    compiled = self._compile_logits_kernel(has_base, aligned)
                    self._logits_programs[key] = compiled
                launch_triton(_corrected_logits_kernel, compiled, args, grid, **options)
            return out
        if has_head_bias:
            correction = (correction.float() + self.head_bias.float()).bfloat16()
        elif correction.dtype != torch.bfloat16:
            correction = correction.bfloat16()
        if has_base:
            result = corrected_logits(base, correction, self.softcap)
        else:
            result = (self.softcap * (correction.float() / self.softcap).tanh()).bfloat16()
        out.copy_(result)
        return out

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_logits_programs"] = {}
        state["_ctx_cache_meta"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)

    def begin(self, hidden):
        if self._split_context and hidden.ndim == 2 and hidden.shape == (self.rows, self.hidden):
            self._ctx_buf.copy_(self._project_context(hidden))
            if not (torch.compiler.is_compiling() or get_proxy_mode() is not None):
                capturing = hidden.is_cuda and torch.cuda.is_current_stream_capturing()
                stream = torch.cuda.current_stream(hidden.device).cuda_stream if hidden.is_cuda else 0
                self._ctx_cache_meta = (weakref.ref(hidden), hidden.data_ptr(), hidden._version, capturing, stream)
        elif not (torch.compiler.is_compiling() or get_proxy_mode() is not None):
            self._ctx_cache_meta = None
        return torch.zeros((hidden.shape[0], self.rank), dtype=torch.bfloat16, device=hidden.device)

    def step(self, state, previous, hidden, context, base, *, hid_proj=None, out=None):
        if self._split_context:
            ctx_proj = self._get_ctx_proj(context)
            if hid_proj is None:
                hid_in = hidden if hidden.is_contiguous() else hidden.contiguous()
                hid_proj = self.hidden_step(hid_in)
                if hid_proj.dtype != torch.float32:
                    hid_proj = hid_proj.float()
            fixed = hid_proj + ctx_proj
        else:
            fixed = self.context(torch.cat((hidden, context), -1))
            if fixed.dtype != torch.float32:
                fixed = fixed.float()
            fixed = fixed + self.context_bias
        dynamic = self.dynamic(torch.cat((state, self.embed(token_ids=previous)), -1))
        if dynamic.dtype != torch.float32:
            dynamic = dynamic.float()
        state, latent = recurrent_gate(dynamic + fixed, state)
        correction = self.output(latent)
        return state, self._apply_corrected_logits(base, correction, out)
