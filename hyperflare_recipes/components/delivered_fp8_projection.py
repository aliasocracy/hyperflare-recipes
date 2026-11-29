# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepGEMM projection of native-delivered FP8 rows after their readiness event."""

from typing import NamedTuple

import torch
from torch import nn

from ignition.components.readiness import wait_for_readiness
from ignition.preparation.tensor_metadata import record_numeric_tensor


class DeliveredFP8Rows(NamedTuple):
    values: torch.Tensor
    scale_bytes: torch.Tensor
    valid: torch.Tensor
    hashes: torch.Tensor
    mailbox: torch.Tensor


class DeliveredFP8SplitRows(NamedTuple):
    values_parts: tuple[torch.Tensor, ...]
    scale_parts: tuple[torch.Tensor, ...]
    valid: torch.Tensor
    hashes_parts: tuple[torch.Tensor, ...]
    mailbox_parts: tuple[torch.Tensor, ...]


@torch.library.custom_op("flare::delivered_fp8_projection", mutates_args=("output", "timestamps"))
def _project(values: torch.Tensor, scale_bytes: torch.Tensor, valid: torch.Tensor,
             hashes: torch.Tensor, mailbox: torch.Tensor, weight: torch.Tensor,
             weight_scales: torch.Tensor, output: torch.Tensor, timestamps: torch.Tensor,
             frame: torch.Tensor, interval: int, event: int) -> None:
    import deep_gemm

    # Hashes and the published mailbox are explicit reads: native delivery must
    # observe those requests before the captured consumer waits for their data.
    wait_for_readiness(values, event, timestamps, frame, interval, frame, frame, 0)
    rows = values.shape[0]
    packed = scale_bytes.view(torch.int32)
    storage = torch.empty((packed.shape[1], (rows + 3) // 4 * 4), dtype=torch.int32, device=values.device)
    scales = storage[:, :rows].mT
    scales.copy_(packed)
    deep_gemm.fp8_fp4_gemm_nt((values, scales), (weight, weight_scales), output, recipe=(1, 1, 32))
    # Native delivery may upload fewer rows than the graph's physical capacity.
    # Those trailing bytes can belong to an earlier invocation.
    output.masked_fill_(~valid[:, None], 0)


@_project.register_fake
def _project_fake(values, scale_bytes, valid, hashes, mailbox, weight, weight_scales,
                  output, timestamps, frame, interval, event):
    pass


@torch.library.custom_op("flare::delivered_fp8_projection_split", mutates_args=("output", "timestamps"))
def _project_split(
    values_parts: list[torch.Tensor],
    scale_parts: list[torch.Tensor],
    valid: torch.Tensor,
    hashes_parts: list[torch.Tensor],
    mailbox_parts: list[torch.Tensor],
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    output: torch.Tensor,
    timestamps: torch.Tensor,
    frame: torch.Tensor,
    intervals: list[int],
    events: list[int],
) -> None:
    import deep_gemm

    for values_part, interval, event in zip(values_parts, intervals, events, strict=True):
        wait_for_readiness(values_part, event, timestamps, frame, interval, frame, frame, 0)
    values = torch.cat(values_parts, dim=1)
    rows = values.shape[0]
    packed_parts = [part.view(torch.int32) for part in scale_parts]
    total_scale_cols = sum(part.shape[1] for part in packed_parts)
    storage = torch.empty((total_scale_cols, (rows + 3) // 4 * 4), dtype=torch.int32, device=values.device)
    scales = storage[:, :rows].mT
    col = 0
    for part in packed_parts:
        next_col = col + part.shape[1]
        scales[:, col:next_col].copy_(part)
        col = next_col
    deep_gemm.fp8_fp4_gemm_nt((values, scales), (weight, weight_scales), output, recipe=(1, 1, 32))
    output.masked_fill_(~valid[:, None], 0)


@_project_split.register_fake
def _project_split_fake(values_parts, scale_parts, valid, hashes_parts, mailbox_parts,
                        weight, weight_scales, output, timestamps, frame, intervals, events):
    pass


class DeliveredFP8Projection(nn.Module):
    """Consume FP8/E8M0 row planes without a BF16 gather or activation recast.

    The native table owner retains row buffers and the external readiness event
    until graph drain. Scale packing is lossless and uses graph-local storage.
    ``weight`` is the reference projection's packed FP8 weight/scale pair.
    This component targets single-device preparation; it performs no collective.
    """

    def __init__(self, weight, *, ready=None, timings, interval=None, ready_parts=None, intervals=None):
        super().__init__()
        values, scales = weight
        if (values.ndim != 2 or values.dtype != torch.float8_e4m3fn or not values.is_cuda
                or not values.is_contiguous() or values.shape[1] % 128
                or scales.dtype != torch.int32 or scales.device != values.device
                or scales.shape != (values.shape[0], values.shape[1] // 128)):
            raise ValueError("delivered projection requires reference-packed FP8 weights and int32 scales")
        max_intervals = timings.timestamps.shape[1] // 3
        if ready_parts is not None or intervals is not None:
            if ready is not None or interval is not None or ready_parts is None or intervals is None:
                raise ValueError("split delivered projection requires ready_parts and intervals without scalar ready/interval")
            ready_tuple = tuple(ready_parts)
            interval_tuple = tuple(intervals)
            if (len(ready_tuple) < 2 or len(ready_tuple) != len(interval_tuple)
                    or len(set(interval_tuple)) != len(interval_tuple)
                    or any(type(idx) is not int or not 0 <= idx < max_intervals for idx in interval_tuple)):
                raise ValueError("split delivered projection requires distinct intervals within readiness storage")
            self.ready = ready_tuple[0]
            self.ready_parts = ready_tuple
            self.intervals = interval_tuple
            self.interval = interval_tuple[0]
            self.events = tuple(ev.cuda_event for ev in ready_tuple)
            self.event = self.events[0]
        else:
            if ready is None or type(interval) is not int or not 0 <= interval < max_intervals:
                raise ValueError("delivered projection interval is outside readiness storage")
            self.ready = ready
            self.ready_parts = (ready,)
            self.intervals = (interval,)
            self.interval = interval
            self.event = ready.cuda_event
            self.events = (self.event,)
        self.register_buffer("weight", values)
        self.register_buffer("weight_scales", scales)
        self.timings = timings
        record_numeric_tensor(values)
        record_numeric_tensor(scales)

    def forward(self, inputs: DeliveredFP8Rows | DeliveredFP8SplitRows):
        if isinstance(inputs, DeliveredFP8SplitRows):
            values_parts, scale_parts, valid, hashes_parts, mailbox_parts = inputs
            part_count = len(self.events)
            if (part_count < 2 or len(values_parts) != part_count or len(scale_parts) != part_count
                    or len(hashes_parts) != part_count or len(mailbox_parts) != part_count):
                raise ValueError("split delivered projection inputs must match the prepared partition count")
            rows = valid.shape[0] if valid.ndim == 1 else -1
            if rows <= 0 or valid.dtype != torch.bool or valid.device != self.weight.device:
                raise ValueError("split delivered projection requires one boolean validity flag per row")
            total_width = 0
            for values_p, scales_p, hashes_p, mailbox_p in zip(
                values_parts, scale_parts, hashes_parts, mailbox_parts, strict=True
            ):
                if (values_p.ndim != 2 or values_p.shape[0] != rows or values_p.dtype != torch.float8_e4m3fn
                        or not values_p.is_contiguous() or values_p.shape[1] <= 0 or values_p.shape[1] % 128
                        or scales_p.shape != (rows, values_p.shape[1] // 32)
                        or scales_p.dtype != torch.uint8 or not scales_p.is_contiguous()
                        or hashes_p.ndim != 2 or hashes_p.shape[0] != rows or hashes_p.dtype != torch.int64
                        or mailbox_p.ndim != 1 or mailbox_p.numel() < hashes_p.numel() + 1
                        or mailbox_p.dtype != torch.int64
                        or any(t.device != self.weight.device for t in (values_p, scales_p, hashes_p, mailbox_p))):
                    raise ValueError("split delivered projection part geometry or device mismatch")
                total_width += values_p.shape[1]
            if total_width != self.weight.shape[1]:
                raise ValueError("split delivered projection part widths must sum to the projection input width")
            output = torch.empty((rows, self.weight.shape[0]), dtype=torch.bfloat16, device=self.weight.device)
            _project_split(
                list(values_parts), list(scale_parts), valid, list(hashes_parts), list(mailbox_parts),
                self.weight, self.weight_scales, output, self.timings.timestamps, self.timings.frame,
                list(self.intervals), list(self.events),
            )
            return output
        if len(self.events) != 1:
            raise ValueError("multi-part delivered projection requires DeliveredFP8SplitRows inputs")
        values, scales, valid, hashes, mailbox = inputs
        rows, width = values.shape
        if (values.dtype != torch.float8_e4m3fn or width != self.weight.shape[1]
                or not values.is_contiguous() or scales.shape != (rows, width // 32)
                or scales.dtype != torch.uint8 or not scales.is_contiguous()
                or valid.shape != (rows,) or valid.dtype != torch.bool
                or hashes.ndim != 2 or hashes.shape[0] != rows or hashes.dtype != torch.int64
                or mailbox.ndim != 1 or mailbox.numel() < hashes.numel() + 1
                or mailbox.dtype != torch.int64
                or any(t.device != self.weight.device for t in (values, scales, valid, hashes, mailbox))):
            raise ValueError("delivered projection inputs must match FP8 rows, scales and request geometry")
        output = torch.empty((rows, self.weight.shape[0]), dtype=torch.bfloat16, device=values.device)
        _project(values, scales, valid, hashes, mailbox, self.weight, self.weight_scales, output,
                 self.timings.timestamps, self.timings.frame, self.interval, self.event)
        return output
