# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared host-side CUDA device-scoping and single-ordinal operand validation helpers."""

from __future__ import annotations

from contextlib import nullcontext

import torch
from torch._subclasses.fake_tensor import FakeTensor


def cuda_device_context(device, *, tensor: object | None = None):
    """Return ``torch.cuda.device(device)`` when ``device`` is a concrete in-range CUDA device.

    Returns ``nullcontext()`` when CUDA is unavailable, ``tensor`` is a ``FakeTensor``,
    ``device`` is not a CUDA device, or an explicit CUDA ordinal lies outside
    ``[0, torch.cuda.device_count())``.
    """
    if device is None or isinstance(device, bool) or isinstance(tensor, FakeTensor):
        return nullcontext()
    if not torch.cuda.is_available():
        return nullcontext()
    if isinstance(device, int):
        if 0 <= device < torch.cuda.device_count():
            return torch.cuda.device(device)
        return nullcontext()
    if not isinstance(device, (torch.device, str)):
        return nullcontext()
    dev = torch.device(device)
    if dev.type != "cuda":
        return nullcontext()
    if dev.index is not None and not (0 <= dev.index < torch.cuda.device_count()):
        return nullcontext()
    return torch.cuda.device(dev)


def same_operand_device(
    *operands: object | None,
    op_name: str,
) -> tuple[torch.device | None, object | None]:
    """Validate that all tensor-like operands share one device and return ``(device, first_tensor)``."""
    target: torch.device | None = None
    first_tensor: object | None = None
    for operand in operands:
        if operand is None or not hasattr(operand, "device"):
            continue
        dev = torch.device(operand.device)
        if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
            dev = torch.device("cuda", int(torch.cuda.current_device()))
        if target is None:
            target = dev
            first_tensor = operand
        elif dev != target:
            raise ValueError(f"{op_name} requires all operands on {target}, got {dev}")
    return target, first_tensor


def resolve_cuda_target(
    device,
    *operands: object | None,
    op_name: str,
) -> tuple[int, torch.device]:
    """Validate that ``device`` and every non-``None`` operand share one CUDA ordinal."""
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError(f"{op_name} requires a CUDA device, got {dev!r}")
    ordinal = int(torch.cuda.current_device() if dev.index is None else dev.index)
    target = torch.device("cuda", ordinal)
    for operand in operands:
        if operand is not None:
            op_dev = torch.device(operand.device)
            if op_dev.type != "cuda":
                raise ValueError(f"{op_name} requires CUDA operands on {target}, got {op_dev!r}")
            op_ord = int(torch.cuda.current_device() if op_dev.index is None else op_dev.index)
            if op_ord != ordinal:
                raise ValueError(f"{op_name} requires all operands on {target}, got cuda:{op_ord}")
    return ordinal, target


def guard_sm103_extension_load(
    device,
    *,
    capability_error: str,
    capture_error: str,
) -> torch.device | None:
    """Validate SM103 CUDA capability on ``device`` and reject cold loads during capture."""
    target = None if device is None else torch.device(device)
    if target is not None and target.type != "cuda":
        raise ValueError(capability_error)
    with cuda_device_context(target):
        cap = (
            torch.cuda.get_device_capability()
            if target is None
            else torch.cuda.get_device_capability(target)
        )
        if cap != (10, 3):
            raise ValueError(capability_error)
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(capture_error)
    return target
