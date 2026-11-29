# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared FP32 attention-residual mixtures with fused downstream RMSNorm."""

import torch
import triton
import triton.language as tl

from ignition.preparation.examples import declaration_tensor
from ignition.preparation.triton import launch_triton, prepare_triton


@triton.jit
def _accum_stream(value, inverse, query, maximum, denominator, mixture):
    score = tl.sum(value * query, 0) * inverse
    peak = tl.maximum(maximum, score)
    rescale = tl.exp(maximum - peak)
    probability = tl.exp(score - peak)
    denominator = denominator * rescale + probability
    mixture = mixture * rescale + value * (inverse * probability)
    return peak, denominator, mixture


@triton.jit
def _store_rms_stream(
    mixture,
    denominator,
    Norm,
    Output,
    row,
    columns,
    valid,
    HIDDEN: tl.constexpr,
    EPS: tl.constexpr,
):
    mixed = mixture / denominator
    out_inv = tl.rsqrt(tl.sum(mixed * mixed, 0) / HIDDEN + EPS)
    gamma = tl.load(Norm + columns, valid, other=0.).to(tl.float32)
    tl.store(Output + row * HIDDEN + columns, (mixed * out_inv * gamma).to(tl.bfloat16), valid)


@triton.jit
def _mixture(
    Source0, Source1, Source2, Source3, Source4, Source5, Source6, Source7, Source8,
    Queries, Output0, Output1, Output2, Addend,
    STRIDES: tl.constexpr, HIDDEN: tl.constexpr, SOURCES: tl.constexpr, STREAMS: tl.constexpr,
    ADD: tl.constexpr, ADD_STRIDE: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr,
):
    Sources = (Source0, Source1, Source2, Source3, Source4, Source5, Source6, Source7, Source8)
    Outputs = (Output0, Output1, Output2)
    row = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, BLOCK)
    valid = columns < HIDDEN
    for stream in tl.static_range(STREAMS):
        query = tl.load(Queries + stream * HIDDEN + columns, valid, other=0.)
        maximum = tl.full((), -float("inf"), tl.float32)
        denominator = tl.full((), 0., tl.float32)
        mixture = tl.full((BLOCK,), 0., tl.float32)
        for source in tl.static_range(SOURCES):
            value = tl.load(Sources[source] + row * STRIDES[source] + columns, valid, other=0.).to(tl.float32)
            if ADD and source == SOURCES - 1:
                value += tl.load(Addend + row * ADD_STRIDE + columns, valid, other=0.).to(tl.float32)
            inverse = tl.rsqrt(tl.sum(value * value, 0) / HIDDEN + EPS)
            maximum, denominator, mixture = _accum_stream(value, inverse, query, maximum, denominator, mixture)
        tl.store(Outputs[stream] + row * HIDDEN + columns, mixture / denominator, valid)


@triton.jit
def _mixture_norm(
    Source0, Source1, Source2, Source3, Source4, Source5, Source6, Source7, Source8,
    Queries, Norm0, Norm1, Norm2, Output0, Output1, Output2, Addend,
    STRIDES: tl.constexpr, HIDDEN: tl.constexpr, SOURCES: tl.constexpr, STREAMS: tl.constexpr,
    ADD: tl.constexpr, ADD_STRIDE: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr,
):
    Sources = (Source0, Source1, Source2, Source3, Source4, Source5, Source6, Source7, Source8)
    row = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, BLOCK)
    valid = columns < HIDDEN
    q0 = tl.load(Queries + columns, valid, other=0.)
    max0 = tl.full((), -float("inf"), tl.float32)
    den0 = tl.full((), 0., tl.float32)
    mix0 = tl.full((BLOCK,), 0., tl.float32)
    if STREAMS >= 2:
        q1 = tl.load(Queries + HIDDEN + columns, valid, other=0.)
        max1 = tl.full((), -float("inf"), tl.float32)
        den1 = tl.full((), 0., tl.float32)
        mix1 = tl.full((BLOCK,), 0., tl.float32)
    if STREAMS >= 3:
        q2 = tl.load(Queries + 2 * HIDDEN + columns, valid, other=0.)
        max2 = tl.full((), -float("inf"), tl.float32)
        den2 = tl.full((), 0., tl.float32)
        mix2 = tl.full((BLOCK,), 0., tl.float32)
    for source in tl.static_range(SOURCES):
        value = tl.load(Sources[source] + row * STRIDES[source] + columns, valid, other=0.).to(tl.float32)
        if ADD and source == SOURCES - 1:
            value += tl.load(Addend + row * ADD_STRIDE + columns, valid, other=0.).to(tl.float32)
        inverse = tl.rsqrt(tl.sum(value * value, 0) / HIDDEN + EPS)
        max0, den0, mix0 = _accum_stream(value, inverse, q0, max0, den0, mix0)
        if STREAMS >= 2:
            max1, den1, mix1 = _accum_stream(value, inverse, q1, max1, den1, mix1)
        if STREAMS >= 3:
            max2, den2, mix2 = _accum_stream(value, inverse, q2, max2, den2, mix2)
    _store_rms_stream(mix0, den0, Norm0, Output0, row, columns, valid, HIDDEN, EPS)
    if STREAMS >= 2:
        _store_rms_stream(mix1, den1, Norm1, Output1, row, columns, valid, HIDDEN, EPS)
    if STREAMS >= 3:
        _store_rms_stream(mix2, den2, Norm2, Output2, row, columns, valid, HIDDEN, EPS)


@triton.jit
def _mixture_norm_split(
    Source0, Source1, Source2, Source3, Source4, Source5, Source6, Source7, Source8,
    Queries, Norm0, Norm1, Norm2, Output0, Output1, Output2, Addend,
    STRIDES: tl.constexpr, HIDDEN: tl.constexpr, SOURCES: tl.constexpr, STREAMS: tl.constexpr,
    ADD: tl.constexpr, ADD_STRIDE: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr,
):
    Sources = (Source0, Source1, Source2, Source3, Source4, Source5, Source6, Source7, Source8)
    row = tl.program_id(0).to(tl.int64)
    stream_idx = tl.program_id(1).to(tl.int64)
    columns = tl.arange(0, BLOCK)
    valid = columns < HIDDEN
    query = tl.load(Queries + stream_idx * HIDDEN + columns, valid, other=0.)
    maximum = tl.full((), -float("inf"), tl.float32)
    denominator = tl.full((), 0., tl.float32)
    mixture = tl.full((BLOCK,), 0., tl.float32)
    for source in tl.static_range(SOURCES):
        value = tl.load(Sources[source] + row * STRIDES[source] + columns, valid, other=0.).to(tl.float32)
        if ADD and source == SOURCES - 1:
            value += tl.load(Addend + row * ADD_STRIDE + columns, valid, other=0.).to(tl.float32)
        inverse = tl.rsqrt(tl.sum(value * value, 0) / HIDDEN + EPS)
        maximum, denominator, mixture = _accum_stream(value, inverse, query, maximum, denominator, mixture)
    if stream_idx == 0:
        _store_rms_stream(mixture, denominator, Norm0, Output0, row, columns, valid, HIDDEN, EPS)
    elif stream_idx == 1:
        _store_rms_stream(mixture, denominator, Norm1, Output1, row, columns, valid, HIDDEN, EPS)
    elif STREAMS >= 3:
        _store_rms_stream(mixture, denominator, Norm2, Output2, row, columns, valid, HIDDEN, EPS)


class PreparedResidualMix:
    def __init__(self, source, queries, norms, *, sources, eps, session, name, addend=False, examples=None):
        del session, name
        if not 1 <= sources <= 9 or not 1 <= len(norms) <= 3:
            raise ValueError("attention-residual mixtures require one to nine sources and one to three output streams")
        if queries.dtype != torch.float32 or queries.shape != (len(norms), source.shape[1]):
            raise ValueError("attention-residual queries must contain one FP32 row per output stream")
        self.queries, self.norms, self.sources = queries, tuple(norms), sources
        self.eps, self.streams, self.addend = eps, len(norms), addend
        self.tokens, self.hidden = source.shape
        self.options = dict(
            HIDDEN=self.hidden,
            SOURCES=sources,
            STREAMS=self.streams,
            ADD=addend,
            ADD_STRIDE=source.stride(0),
            EPS=eps,
            BLOCK=triton.next_power_of_2(self.hidden),
            STRIDES=(source.stride(0),) * sources,
            num_warps=8,
            enable_fp_fusion=False,
        )
        declarations = {} if examples is None else examples
        mixtures = tuple(
            declaration_tensor(
                declarations, f"inkling.residual.mixture{index}", tuple(source.shape), torch.float32, source.device
            )
            for index in range(self.streams)
        )
        outputs = tuple(
            declaration_tensor(
                declarations, f"inkling.residual.output{index}", tuple(source.shape), torch.bfloat16, source.device
            )
            for index in range(self.streams)
        )
        arguments = (source,) * 9 + (queries,) + mixtures + (mixtures[0],) * (3 - self.streams) + (source,)
        self.compiled = prepare_triton(_mixture, arguments, (self.tokens, 1, 1), **self.options).compiled
        norm_args = self.norms + (self.norms[0],) * (3 - self.streams)
        out_args = outputs + (outputs[0],) * (3 - self.streams)
        fused_args = (source,) * 9 + (queries,) + norm_args + out_args + (source,)
        self.split_streams = self.tokens <= 64 and self.streams > 1
        fused_kernel = _mixture_norm_split if self.split_streams else _mixture_norm
        fused_grid = (self.tokens, self.streams, 1) if self.split_streams else (self.tokens, 1, 1)
        self.fused_compiled = prepare_triton(fused_kernel, fused_args, fused_grid, **self.options).compiled

    def mix(self, sources, *, addend=None):
        if len(sources) != self.sources:
            raise ValueError("attention-residual source count differs from the prepared layer")
        if (addend is not None) != self.addend:
            raise ValueError("attention-residual addend differs from the prepared layer")
        output = tuple(
            torch.empty((self.tokens, self.hidden), dtype=torch.float32, device=sources[0].device)
            for _ in range(self.streams)
        )
        arguments = (
            sources
            + (sources[0],) * (9 - self.sources)
            + (self.queries,)
            + output
            + (output[0],) * (3 - self.streams)
            + (sources[0] if addend is None else addend,)
        )
        launch_triton(_mixture, self.compiled, arguments, (self.tokens, 1, 1), **self.options)
        return output

    def __call__(self, sources, *, addend=None):
        if len(sources) != self.sources:
            raise ValueError("attention-residual source count differs from the prepared layer")
        if (addend is not None) != self.addend:
            raise ValueError("attention-residual addend differs from the prepared layer")
        outputs = tuple(
            torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=sources[0].device)
            for _ in range(self.streams)
        )
        norm_args = self.norms + (self.norms[0],) * (3 - self.streams)
        out_args = outputs + (outputs[0],) * (3 - self.streams)
        arguments = (
            sources
            + (sources[0],) * (9 - self.sources)
            + (self.queries,)
            + norm_args
            + out_args
            + (sources[0] if addend is None else addend,)
        )
        fused_kernel = _mixture_norm_split if self.split_streams else _mixture_norm
        fused_grid = (self.tokens, self.streams, 1) if self.split_streams else (self.tokens, 1, 1)
        launch_triton(fused_kernel, self.fused_compiled, arguments, fused_grid, **self.options)
        return outputs
