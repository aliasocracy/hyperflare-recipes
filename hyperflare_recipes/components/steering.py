# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared submission-row scalar steering bindings and subspace projection helpers."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import hashlib
from pathlib import Path
import re
from types import MappingProxyType
from typing import TypeVar

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p
from safetensors.torch import load as load_safetensors
import torch
import triton
import triton.language as tl

T = TypeVar("T")

STEERING_PARAMETER = "steering_scale"
STEERING_BUFFER = "steering_scales"

TEXT_FORWARD_GRAPH_KINDS: frozenset[str] = frozenset((
    "prefill",
    "terminal_prefill",
    "scored_prefill",
    "decode",
    "speculative",
    "mixed",
    "resume",
))


def bind_steering_contract(
    inputs: dict[str, dict[str, dict]],
    *,
    enabled: bool,
) -> tuple[dict, ...]:
    """Attach submission-row core-parameter bindings to text-forward graph input maps."""
    if not enabled:
        return ()
    steering_binding = c.binding(
        STEERING_BUFFER,
        p.CORE_PARAMETER,
        p.SUBMISSION_ROW,
        parameter=STEERING_PARAMETER,
    )
    for kind, kind_inputs in inputs.items():
        if kind in TEXT_FORWARD_GRAPH_KINDS:
            kind_inputs[STEERING_BUFFER] = steering_binding
    return (c.core_parameter(STEERING_PARAMETER, 0.0, minimum=0.0, maximum=1.0),)


def gather_token_steering_scale(
    steering_scales: torch.Tensor,
    request_rows: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather one submission-row FP32 steering scale per packed token row (0.0 on inactive rows)."""
    if steering_scales.ndim != 1 or steering_scales.dtype != torch.float32:
        raise ValueError("steering_scales must be a 1D FP32 submission-row tensor")
    if request_rows.ndim != 1:
        raise ValueError("request_rows must be a 1D token-row tensor")
    if steering_scales.numel() == 0:
        return torch.zeros((request_rows.numel(), 1), dtype=torch.float32, device=request_rows.device)
    in_bounds = (request_rows >= 0) & (request_rows < steering_scales.numel())
    active = in_bounds if valid_mask is None else (in_bounds & valid_mask)
    safe_rows = request_rows.long().clamp(0, max(0, steering_scales.numel() - 1))
    token_scales = torch.where(active, steering_scales[safe_rows], 0.0)
    return token_scales.unsqueeze(1)


def load_sidecar_layers(
    path: str | Path,
    key_re: re.Pattern[str],
    required_names: tuple[str, ...],
    validate_layer: Callable[[int, dict[str, torch.Tensor]], T],
    *,
    label: str,
    layer_count: int | None = None,
) -> tuple[Mapping[int, T], bytes]:
    """Load, hash, structurally validate, and parse per-layer steering sidecar tensors."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"steering sidecar is not a file: {resolved}")
    raw_bytes = resolved.read_bytes()
    digest = hashlib.sha256(raw_bytes).digest()
    tensors = load_safetensors(raw_bytes)
    layer_indices: set[int] = set()
    for key in tensors:
        match = key_re.match(key)
        if match is None:
            raise ValueError(f"unexpected {label} steering sidecar tensor key: {key!r}")
        layer_indices.add(int(match.group(1)))
    if not layer_indices:
        raise ValueError(f"{label} steering sidecar contains no layer entries")
    if layer_count is not None and max(layer_indices) >= layer_count:
        raise ValueError(f"steering sidecar names a layer outside the {label} decoder")
    expected = {
        f"layers.{layer}.{name}"
        for layer in layer_indices
        for name in required_names
    }
    if set(tensors) != expected:
        missing = sorted(expected - set(tensors))
        raise ValueError(f"{label} steering sidecar is missing required tensors: {missing}")
    layers = {layer: validate_layer(layer, tensors) for layer in sorted(layer_indices)}
    return MappingProxyType(layers), digest


@triton.jit
def _project_subspace_steering_kernel(
    InPtr,
    OutPtr,
    BasisPtr,
    GainPtr,
    ScalePtr,
    strength,
    in_row_stride,
    out_row_stride,
    basis_row_stride,
    scale_row_stride,
    HIDDEN: tl.constexpr,
    RANK: tl.constexpr,
    HAS_STRENGTH: tl.constexpr,
    HAS_GAIN: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    s = tl.load(ScalePtr + row * scale_row_stride).to(tl.float32)
    in_base = InPtr + row * in_row_stride
    out_base = OutPtr + row * out_row_stride

    if s == 0.0:
        # Bit-exact BF16 copy (preserves -0.0 and NaN payloads) without reading Basis or GainPtr.
        in_bits = in_base.to(tl.pointer_type(tl.uint16))
        out_bits = out_base.to(tl.pointer_type(tl.uint16))
        for start in tl.static_range(0, HIDDEN, BLOCK_D):
            cols = start + tl.arange(0, BLOCK_D)
            mask = cols < HIDDEN
            raw = tl.load(in_bits + cols, mask=mask, other=0)
            tl.store(out_bits + cols, raw, mask=mask)
    else:
        c0 = tl.full((), 0.0, tl.float32)
        c1 = tl.full((), 0.0, tl.float32)
        if HAS_STRENGTH:
            for start in tl.static_range(0, HIDDEN, BLOCK_D):
                cols = start + tl.arange(0, BLOCK_D)
                mask = cols < HIDDEN
                x = tl.load(in_base + cols, mask=mask, other=0.0).to(tl.float32)
                b0 = tl.load(BasisPtr + cols, mask=mask, other=0.0).to(tl.float32)
                c0 += tl.sum(x * b0, axis=0)
                if RANK == 2:
                    b1 = tl.load(BasisPtr + basis_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
                    c1 += tl.sum(x * b1, axis=0)

        # Keep arithmetic strictly FP32 under whole-forward compilation (which may pass Python floats as FP64).
        s_strength = s * tl.cast(strength, tl.float32)
        coeff0 = s_strength * c0
        coeff1 = s_strength * c1

        for start in tl.static_range(0, HIDDEN, BLOCK_D):
            cols = start + tl.arange(0, BLOCK_D)
            mask = cols < HIDDEN
            x = tl.load(in_base + cols, mask=mask, other=0.0).to(tl.float32)
            if HAS_STRENGTH:
                b0 = tl.load(BasisPtr + cols, mask=mask, other=0.0).to(tl.float32)
                x = x - coeff0 * b0
                if RANK == 2:
                    b1 = tl.load(BasisPtr + basis_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
                    x = x - coeff1 * b1
            if HAS_GAIN:
                gd = tl.load(GainPtr + cols, mask=mask, other=0.0).to(tl.float32)
                x = x * (1.0 + s * gd)
            tl.store(out_base + cols, x.to(tl.bfloat16), mask=mask)


def _project_subspace_steering_torch(
    output: torch.Tensor,
    basis_2d: torch.Tensor,
    strength: float,
    token_scale: torch.Tensor,
    *,
    gain_delta: torch.Tensor | None = None,
) -> torch.Tensor:
    projected = output.float()
    if strength != 0.0:
        coords = projected @ basis_2d.t()
        delta = coords @ basis_2d
        projected = projected - (token_scale * strength) * delta
    if gain_delta is not None:
        projected = projected * (1.0 + token_scale * gain_delta.unsqueeze(0))
    steered = projected.to(output.dtype)
    return torch.where(token_scale == 0.0, output, steered)


def project_subspace_steering(
    output: torch.Tensor,
    basis: torch.Tensor,
    strength: float,
    token_scale: torch.Tensor,
    *,
    gain_delta: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply scaled orthonormal-subspace removal and optional row-gain rescaling.

    Uses a single-launch fused Triton kernel on CUDA BF16 2D activations for rank 1 or 2
    bases (eliminating temporary FP32 activation allocations and skipping basis/gain loads
    when ``token_scale == 0.0``), falling back to a pure PyTorch FP32 implementation on CPU
    or non-BF16 / higher-rank inputs. When the CUDA Triton kernel launches, returns a newly allocated contiguous
    tensor and never mutates or aliases ``output`` in place (the early
    ``strength == 0.0 and gain_delta is None`` no-op returns ``output``). Rows
    whose ``token_scale`` equals ``0.0`` (including ``-0.0``) retain exact input bits.
    """
    if strength == 0.0 and gain_delta is None:
        return output
    basis_2d = basis.unsqueeze(0) if basis.ndim == 1 else basis
    if basis_2d.device != output.device or token_scale.device != output.device or (
        gain_delta is not None and gain_delta.device != output.device
    ):
        raise ValueError("subspace steering operands must reside on the same device as output")
    if (
        output.is_cuda
        and output.dtype == torch.bfloat16
        and output.ndim == 2
        and output.stride(-1) == 1
        and basis_2d.dtype == torch.float32
        and basis_2d.ndim == 2
        and basis_2d.stride(-1) == 1
        and basis_2d.shape[0] in (1, 2)
        and basis_2d.shape[1] == output.shape[1]
        and token_scale.dtype == torch.float32
        and token_scale.ndim == 2
        and token_scale.shape == (output.shape[0], 1)
        and (
            gain_delta is None
            or (
                gain_delta.dtype == torch.float32
                and gain_delta.ndim == 1
                and gain_delta.shape[0] == output.shape[1]
                and gain_delta.is_contiguous()
            )
        )
    ):
        tokens, hidden = output.shape
        if tokens == 0 or hidden == 0:
            return output
        out = torch.empty_like(output, memory_format=torch.contiguous_format)
        block_d = min(1024, triton.next_power_of_2(hidden))
        num_warps = 8 if block_d >= 1024 else 4
        gain_ptr = basis_2d if gain_delta is None else gain_delta
        torch.library.wrap_triton(_project_subspace_steering_kernel)[(tokens,)](
            output,
            out,
            basis_2d,
            gain_ptr,
            token_scale,
            float(strength),
            output.stride(0),
            out.stride(0),
            basis_2d.stride(0),
            token_scale.stride(0),
            HIDDEN=hidden,
            RANK=basis_2d.shape[0],
            HAS_STRENGTH=strength != 0.0,
            HAS_GAIN=gain_delta is not None,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        return out
    return _project_subspace_steering_torch(
        output, basis_2d, strength, token_scale, gain_delta=gain_delta
    )
