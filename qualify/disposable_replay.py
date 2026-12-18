# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Verify captured graphs replay identically after zeroing export-disposable ranges.

Native runtime-core export zeroes every declared disposable range
(``PreparedModel.export_zero_ranges``), every live CUDA segment belonging to
``CoreStorage`` preparation scratch pools (``graph_pool``,
``_cublas_workspace_pool``, ``_warmup_pool``), and every inactive allocator tail
returned by ``CoreStorage.unused_ranges()`` before publishing a core. A captured
graph that relies on non-zero residue left in any of those ranges during warmup
or a prior graph replay will misbehave when loaded by Helios.

Use :func:`check_disposable_zeroing_replay` directly on any ``PreparedModel`` or
run ``python -m qualify.disposable_replay MODEL`` to prepare a registered
checkpoint and verify every serving graph in its catalog.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
import sys
from typing import Any

import torch

# Reserved execution input buffers uploaded by Helios before each graph launch.
# Output buffers such as ``completion_records``, ``completion_logprobs``, and
# ``prompt_logprobs`` are intentionally excluded so they remain zeroed until
# written by graph replay.
_RESERVED_STEP_INPUT_BUFFERS = frozenset(
    {
        "frame_index",
        "submission_sequence",
        "logprob_requested",
        "logprob_token_ids",
        "logprob_token_id_counts",
        "prompt_target_tokens",
    }
)

_DEFAULT_OUTPUT_BUFFERS = (
    "completion_records",
    "completion_logprobs",
    "completion_speculative_survival",
    "prompt_logprobs",
    "logits",
)


class DisposableReplayError(RuntimeError):
    """Raised when a captured graph fails or diverges after disposable zeroing."""


@dataclass(frozen=True)
class ZeroingSummary:
    """Counts recorded by one export-disposable zeroing pass."""

    input_ranges: int
    cleared_ranges: int
    cleared_bytes: int
    fill_byte: int = 0


@dataclass(frozen=True)
class GraphReplayResult:
    """Outcome for one captured graph checked under export-disposable zeroing."""

    name: str
    kind: str | None
    cleared_ranges: int
    cleared_bytes: int
    checked_outputs: tuple[str, ...]
    baseline_compared: bool


@dataclass(frozen=True)
class DisposableReplayReport:
    """Summary returned by :func:`check_disposable_zeroing_replay`."""

    graphs: tuple[GraphReplayResult, ...]
    disposable_ranges: int
    cleared_ranges_per_graph: int
    cleared_bytes_per_graph: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "disposable_ranges": self.disposable_ranges,
            "cleared_ranges_per_graph": self.cleared_ranges_per_graph,
            "cleared_bytes_per_graph": self.cleared_bytes_per_graph,
            "graphs": [asdict(item) for item in self.graphs],
        }


def _validate_range(item: Any) -> tuple[int, int]:
    if not isinstance(item, (tuple, list)) or len(item) != 2:
        raise TypeError(
            f"disposable range must be a (address, size) pair; got {item!r}"
        )
    address, size = item
    if type(address) is not int or type(size) is not int:
        raise TypeError(
            "disposable range address and size must be integers; "
            f"got ({type(address).__name__}, {type(size).__name__})"
        )
    if size < 0:
        raise ValueError(f"disposable range size must be nonnegative; got {size}")
    if size > 0 and address <= 0:
        raise ValueError(
            f"nonempty disposable range requires a positive address; got {address:#x}"
        )
    return address, size


def collect_disposable_ranges(
    prepared: Any,
    *,
    storage: Any | None = None,
    include_pools: bool = True,
    include_unused: bool = True,
    snapshot: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[tuple[int, int], ...]:
    """Return every export-disposable ``(address, size)`` span for ``prepared``.

    Matches the ``zero_ranges`` assembly in ``ignition.preparation.runtime_core.export_model``:
    declared ``prepared.export_zero_ranges`` outside dynamic regions, live
    ``CoreStorage`` scratch-pool segments (``graph_pool``,
    ``_cublas_workspace_pool``, ``_warmup_pool``), and ``storage.unused_ranges()``.
    """
    dynamic = () if storage is None else tuple(getattr(storage, "dynamic_regions", ()))
    raw_ranges: list[tuple[int, int]] = []
    for entry in getattr(prepared, "export_zero_ranges", ()):
        address, size = _validate_range(entry)
        if size == 0:
            continue
        if any(
            region.address <= address < region.address + region.extent
            for region in dynamic
        ):
            continue
        raw_ranges.append((address, size))

    if storage is not None and (include_pools or include_unused):
        mem_snapshot = (
            torch.cuda.memory_snapshot(include_traces=False)
            if snapshot is None
            else snapshot
        )
        if include_pools:
            zero_pool_ids = {tuple(storage.graph_pool.id)}
            for attr in ("_cublas_workspace_pool", "_warmup_pool"):
                pool = getattr(storage, attr, None)
                if pool is not None:
                    zero_pool_ids.add(tuple(pool.id))
            storage_device = storage.device
            for segment in mem_snapshot:
                if (
                    segment.get("device") == storage_device
                    and tuple(segment.get("segment_pool_id", ())) in zero_pool_ids
                ):
                    address, size = _validate_range(
                        (int(segment["address"]), int(segment["total_size"]))
                    )
                    if size > 0:
                        raw_ranges.append((address, size))
        if include_unused:
            for start, end in storage.unused_ranges(snapshot=mem_snapshot):
                address, size = _validate_range((int(start), int(end) - int(start)))
                if size > 0:
                    raw_ranges.append((address, size))

    return tuple(sorted(set(raw_ranges)))


def _cuda_query_allocation(address: int) -> tuple[int, int]:
    from cuda.bindings import driver as cuda

    status, base, size = cuda.cuMemGetAddressRange(address)
    if status != cuda.CUresult.CUDA_SUCCESS:
        raise ValueError(
            f"cuMemGetAddressRange({address:#x}) failed with {status}; "
            "disposable range must target a live CUDA allocation"
        )
    return int(base), int(size)


def split_ranges_at_allocation_boundaries(
    ranges: Iterable[tuple[int, int]],
    *,
    query_allocation: Callable[[int], tuple[int, int]] | None = None,
) -> tuple[tuple[int, int], ...]:
    """Split disposable spans at CUDA allocation boundaries and coalesce within each allocation.

    ``cuMemsetD8`` rejects a single call that crosses two distinct CUDA allocations even
    when their virtual addresses are contiguous. Grouping and coalescing strictly inside
    each enclosing allocation preserves boundary safety while eliminating redundant clears.
    """
    query = _cuda_query_allocation if query_allocation is None else query_allocation
    by_allocation: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for entry in ranges:
        address, size = _validate_range(entry)
        if size == 0:
            continue
        cursor = address
        remaining = size
        while remaining > 0:
            alloc_base, alloc_size = query(cursor)
            if alloc_size <= 0 or not (alloc_base <= cursor < alloc_base + alloc_size):
                raise ValueError(
                    f"allocation query for {cursor:#x} returned invalid range "
                    f"[{alloc_base:#x}, {alloc_base + alloc_size:#x})"
                )
            chunk = min(remaining, alloc_base + alloc_size - cursor)
            by_allocation.setdefault((alloc_base, alloc_size), []).append(
                (cursor, cursor + chunk)
            )
            cursor += chunk
            remaining -= chunk

    coalesced: list[tuple[int, int]] = []
    for spans in by_allocation.values():
        spans.sort()
        cur_start, cur_end = spans[0]
        for start, end in spans[1:]:
            if start <= cur_end:
                if end > cur_end:
                    cur_end = end
            else:
                coalesced.append((cur_start, cur_end - cur_start))
                cur_start, cur_end = start, end
        coalesced.append((cur_start, cur_end - cur_start))

    coalesced.sort()
    return tuple(coalesced)


def _cuda_memset(address: int, fill_byte: int, size: int) -> None:
    from cuda.bindings import driver as cuda

    (status,) = cuda.cuMemsetD8(address, fill_byte, size)
    if status != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(
            f"cuMemsetD8({address:#x}, {fill_byte:#x}, {size}) failed with {status}"
        )


def zero_disposable_ranges(
    ranges: Sequence[tuple[int, int]],
    *,
    device: torch.device | int | None = None,
    fill_byte: int = 0,
    query_allocation: Callable[[int], tuple[int, int]] | None = None,
    memset_fn: Callable[[int, int, int], None] | None = None,
) -> ZeroingSummary:
    """Clear every export-disposable range on device without crossing allocation boundaries."""
    if type(fill_byte) is not int or not 0 <= fill_byte <= 255:
        raise ValueError(f"fill_byte must be an integer in [0, 255]; got {fill_byte!r}")
    validated = [item for item in (_validate_range(r) for r in ranges) if item[1] > 0]
    if not validated:
        return ZeroingSummary(
            input_ranges=0, cleared_ranges=0, cleared_bytes=0, fill_byte=fill_byte
        )

    use_cuda = memset_fn is None
    if use_cuda:
        if device is not None:
            torch.cuda.set_device(device)
        torch.cuda.synchronize(device)
    split = split_ranges_at_allocation_boundaries(
        validated, query_allocation=query_allocation
    )
    clear = _cuda_memset if memset_fn is None else memset_fn
    cleared_bytes = 0
    for address, size in split:
        clear(address, fill_byte, size)
        cleared_bytes += size
    if use_cuda:
        torch.cuda.synchronize(device)
    return ZeroingSummary(
        input_ranges=len(validated),
        cleared_ranges=len(split),
        cleared_bytes=cleared_bytes,
        fill_byte=fill_byte,
    )


def _byte_view(tensor: torch.Tensor) -> torch.Tensor:
    cpu = tensor.detach().cpu() if tensor.device.type != "cpu" else tensor.detach()
    flat = cpu.contiguous().reshape(-1)
    if flat.numel() == 0:
        return torch.empty(0, dtype=torch.uint8)
    return flat.view(torch.uint8)


def _tensor_overlaps_ranges(
    tensor: torch.Tensor, ranges: Sequence[tuple[int, int]]
) -> bool:
    nbytes = tensor.numel() * tensor.element_size()
    if nbytes == 0:
        return False
    start = tensor.data_ptr()
    end = start + nbytes
    return any(start < addr + size and addr < end for addr, size in ranges)


def _live_buffer_view(
    name: str,
    tensor: torch.Tensor,
    buffers: Mapping[str, Any],
    dynamic_regions: Sequence[Any],
) -> torch.Tensor | None:
    """Restrict elastic VMM buffers to their physically mapped prefix before CPU readback."""
    if tensor.numel() == 0:
        return None
    view = tensor
    if name == "state_pool":
        cap = buffers.get("memory_capacity")
        if isinstance(cap, torch.Tensor) and cap.numel() > 0:
            rows = int(cap.reshape(-1)[0].item())
            if rows <= 0:
                return None
            if view.ndim >= 1 and rows < view.shape[0]:
                view = view[:rows]
    ptr = view.data_ptr()
    mapped_end: int | None = None
    for region in dynamic_regions:
        if region.address <= ptr < region.address + region.extent:
            mapped = getattr(region, "nbytes", getattr(region, "mapped", None))
            if mapped is not None:
                mapped_end = int(region.address) + int(mapped)
            break
    if mapped_end is None and view.is_cuda:
        try:
            alloc_base, alloc_size = _cuda_query_allocation(ptr)
            mapped_end = alloc_base + alloc_size
        except ValueError:
            pass
    if mapped_end is not None:
        avail_bytes = mapped_end - ptr
        if avail_bytes <= 0:
            return None
        total_bytes = view.numel() * view.element_size()
        if avail_bytes < total_bytes:
            if view.ndim >= 1:
                row_bytes = (view.numel() // view.shape[0]) * view.element_size()
                if row_bytes > 0:
                    max_rows = avail_bytes // row_bytes
                    if max_rows <= 0:
                        return None
                    if max_rows < view.shape[0]:
                        view = view[:max_rows]
            else:
                return None
    return view


def _catalog_graphs(prepared: Any) -> Mapping[str, Any]:
    serving = getattr(prepared, "serving_graphs", None)
    if serving is not None:
        return serving
    graphs = getattr(prepared, "graphs", None)
    if graphs is None:
        raise TypeError("prepared model must expose serving_graphs or graphs")
    return graphs


def _step_input_names(prepared: Any, graph_name: str) -> set[str]:
    names = set(_RESERVED_STEP_INPUT_BUFFERS)
    signatures = getattr(prepared, "signatures", None) or {}
    signature = signatures.get(graph_name)
    if signature is not None:
        names.update(getattr(signature, "inputs", ()))
    return names


def _default_output_reader(
    graph_name: str,
    prepared: Any,
    *,
    disposable_ranges: Sequence[tuple[int, int]] = (),
    dynamic_regions: Sequence[Any] = (),
) -> dict[str, torch.Tensor]:
    buffers = getattr(prepared, "buffers", None) or {}
    step_inputs = _step_input_names(prepared, graph_name)
    outputs: dict[str, torch.Tensor] = {}
    for name in _DEFAULT_OUTPUT_BUFFERS:
        tensor = buffers.get(name)
        if isinstance(tensor, torch.Tensor) and tensor.numel() > 0:
            view = _live_buffer_view(name, tensor, buffers, dynamic_regions)
            if view is not None:
                outputs[name] = view.detach().cpu().clone()
    for name, tensor in buffers.items():
        if (
            name in outputs
            or name in step_inputs
            or not isinstance(tensor, torch.Tensor)
        ):
            continue
        if tensor.numel() == 0 or _tensor_overlaps_ranges(tensor, disposable_ranges):
            continue
        view = _live_buffer_view(name, tensor, buffers, dynamic_regions)
        if view is not None:
            outputs[name] = view.detach().cpu().clone()
    return outputs


def _compare_outputs(
    graph_name: str,
    baseline: Any,
    actual: Any,
) -> tuple[str, ...]:
    if isinstance(baseline, torch.Tensor) and isinstance(actual, torch.Tensor):
        if baseline.shape != actual.shape or baseline.dtype != actual.dtype:
            raise DisposableReplayError(
                f"graph {graph_name!r}: output metadata changed after disposable zeroing "
                f"({baseline.dtype}{tuple(baseline.shape)} vs {actual.dtype}{tuple(actual.shape)})"
            )
        if not torch.equal(_byte_view(baseline), _byte_view(actual)):
            max_diff = (
                (baseline.float() - actual.float()).abs().max().item()
                if baseline.numel()
                else 0.0
            )
            raise DisposableReplayError(
                f"graph {graph_name!r}: output diverged after zeroing export-disposable ranges "
                f"(max_abs_diff={max_diff:.6g})"
            )
        return ("output",)

    if isinstance(baseline, Mapping) and isinstance(actual, Mapping):
        if set(baseline) != set(actual):
            raise DisposableReplayError(
                f"graph {graph_name!r}: output keys changed after disposable zeroing "
                f"({sorted(baseline)} vs {sorted(actual)})"
            )
        checked: list[str] = []
        for key in sorted(baseline):
            left, right = baseline[key], actual[key]
            if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
                if left.shape != right.shape or left.dtype != right.dtype:
                    raise DisposableReplayError(
                        f"graph {graph_name!r} output {key!r}: metadata changed "
                        f"({left.dtype}{tuple(left.shape)} vs {right.dtype}{tuple(right.shape)})"
                    )
                if not torch.equal(_byte_view(left), _byte_view(right)):
                    max_diff = (
                        (left.float() - right.float()).abs().max().item()
                        if left.numel()
                        else 0.0
                    )
                    raise DisposableReplayError(
                        f"graph {graph_name!r} output {key!r}: diverged after zeroing "
                        f"export-disposable ranges (max_abs_diff={max_diff:.6g})"
                    )
            elif left != right:
                raise DisposableReplayError(
                    f"graph {graph_name!r} output {key!r}: diverged after zeroing "
                    f"export-disposable ranges ({left!r} vs {right!r})"
                )
            checked.append(str(key))
        return tuple(checked)

    if baseline != actual:
        raise DisposableReplayError(
            f"graph {graph_name!r}: output diverged after zeroing export-disposable ranges"
        )
    return ("output",)


def _snapshot_restore_buffers(
    prepared: Any,
    graph_name: str,
    disposable_ranges: Sequence[tuple[int, int]],
    dynamic_regions: Sequence[Any],
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Snapshot step-input buffers and non-disposable persistent buffers onto CPU."""
    buffers = getattr(prepared, "buffers", None) or {}
    step_inputs = _step_input_names(prepared, graph_name)
    saved: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for name, tensor in buffers.items():
        if not isinstance(tensor, torch.Tensor) or tensor.numel() == 0:
            continue
        if name in step_inputs or not _tensor_overlaps_ranges(
            tensor, disposable_ranges
        ):
            view = _live_buffer_view(name, tensor, buffers, dynamic_regions)
            if view is not None:
                saved[name] = (view, view.detach().cpu().clone())
    return saved


def _restore_buffers(saved: Mapping[str, tuple[torch.Tensor, torch.Tensor]]) -> None:
    with torch.no_grad():
        for target_view, cpu_value in saved.values():
            target_view.copy_(cpu_value, non_blocking=False)


def _sync_device(device: torch.device | int | None, *, use_cuda: bool) -> None:
    if use_cuda:
        torch.cuda.synchronize(device)


def check_disposable_zeroing_replay(
    prepared: Any,
    *,
    graph_names: Sequence[str] | None = None,
    storage: Any | None = None,
    prepare_inputs: Callable[[str, Any], None] | None = None,
    read_outputs: Callable[[str, Any], Any] | None = None,
    compare_outputs: Callable[[str, Any, Any], Sequence[str] | None] | None = None,
    include_pools: bool = True,
    include_unused: bool = True,
    replay_baseline: bool = True,
    fill_byte: int = 0,
    snapshot_state_buffers: bool = True,
    device: torch.device | int | None = None,
    snapshot: Sequence[Mapping[str, Any]] | None = None,
    query_allocation: Callable[[int], tuple[int, int]] | None = None,
    memset_fn: Callable[[int, int, int], None] | None = None,
) -> DisposableReplayReport:
    """Zero every export-disposable range before replaying each captured graph.

    For every graph in ``graph_names`` (defaulting to the full serving graph
    catalog of ``prepared``):

    1. When ``replay_baseline`` is true, replays the graph once with live
       post-warmup disposable memory intact and reads baseline outputs.
    2. Zeroes every export-disposable range (splitting at CUDA allocation
       boundaries so ``cuMemsetD8`` never crosses distinct allocations).
    3. Re-applies step inputs and non-disposable persistent state (via
       ``prepare_inputs`` or an automatic snapshot of declared step-input and
       non-disposable buffers), leaving all non-input disposable scratch and
       output buffers zeroed.
    4. Replays the captured graph, synchronizes, and verifies output equality
       against the baseline.
    """
    catalog = _catalog_graphs(prepared)
    if not catalog:
        raise ValueError("prepared model graph catalog is empty")
    if graph_names is None:
        selected = tuple(catalog.keys())
    else:
        selected = tuple(graph_names)
        if not selected:
            raise ValueError("graph_names must be nonempty when specified")
        unknown = [name for name in selected if name not in catalog]
        if unknown:
            raise KeyError(f"unknown graph names not in catalog: {unknown}")

    effective_device = getattr(prepared, "device", None) if device is None else device
    use_cuda = memset_fn is None
    if use_cuda and effective_device is not None:
        torch.cuda.set_device(effective_device)

    ranges = collect_disposable_ranges(
        prepared,
        storage=storage,
        include_pools=include_pools,
        include_unused=include_unused,
        snapshot=snapshot,
    )
    dynamic_regions = (
        () if storage is None else tuple(getattr(storage, "dynamic_regions", ()))
    )
    reader = (
        (
            lambda gname, model: _default_output_reader(
                gname, model, disposable_ranges=ranges, dynamic_regions=dynamic_regions
            )
        )
        if read_outputs is None
        else read_outputs
    )
    signatures = getattr(prepared, "signatures", None) or {}

    results: list[GraphReplayResult] = []
    last_summary = ZeroingSummary(
        input_ranges=len(ranges), cleared_ranges=0, cleared_bytes=0, fill_byte=fill_byte
    )

    for name in selected:
        graph = catalog[name]
        saved = (
            _snapshot_restore_buffers(prepared, name, ranges, dynamic_regions)
            if (prepare_inputs is None and snapshot_state_buffers)
            else None
        )

        baseline = None
        if replay_baseline:
            if prepare_inputs is not None:
                prepare_inputs(name, prepared)
            elif saved is not None:
                _restore_buffers(saved)
            _sync_device(effective_device, use_cuda=use_cuda)
            graph.replay()
            _sync_device(effective_device, use_cuda=use_cuda)
            baseline = reader(name, prepared)

        last_summary = zero_disposable_ranges(
            ranges,
            device=effective_device,
            fill_byte=fill_byte,
            query_allocation=query_allocation,
            memset_fn=memset_fn,
        )

        if prepare_inputs is not None:
            prepare_inputs(name, prepared)
        elif saved is not None:
            _restore_buffers(saved)
        _sync_device(effective_device, use_cuda=use_cuda)
        graph.replay()
        _sync_device(effective_device, use_cuda=use_cuda)

        actual = reader(name, prepared)
        checked_outputs: tuple[str, ...] = ()
        if replay_baseline:
            if compare_outputs is not None:
                custom = compare_outputs(name, baseline, actual)
                checked_outputs = () if custom is None else tuple(custom)
            else:
                checked_outputs = _compare_outputs(name, baseline, actual)
        elif isinstance(actual, Mapping):
            checked_outputs = tuple(sorted(str(k) for k in actual))
        elif actual is not None:
            checked_outputs = ("output",)

        sig = signatures.get(name)
        results.append(
            GraphReplayResult(
                name=name,
                kind=None if sig is None else getattr(sig, "kind", None),
                cleared_ranges=last_summary.cleared_ranges,
                cleared_bytes=last_summary.cleared_bytes,
                checked_outputs=checked_outputs,
                baseline_compared=replay_baseline,
            )
        )

    return DisposableReplayReport(
        graphs=tuple(results),
        disposable_ranges=len(ranges),
        cleared_ranges_per_graph=last_summary.cleared_ranges,
        cleared_bytes_per_graph=last_summary.cleared_bytes,
    )


def _prepare_and_check_cli(
    args: argparse.Namespace, extra_args: Sequence[str]
) -> DisposableReplayReport:
    from hyperflare_recipes.recipes import recipes as official_recipes
    from ignition.cli.config import Configuration
    from ignition.cli.preparation import (
        Host,
        derive,
        fetch,
        resolve_model,
        resolve_parameters,
    )
    from ignition.parameters import ParameterContext
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.tuning_replicas import prepare_recipe
    from ignition.runtime_patches import apply as apply_runtime_patches

    apply_runtime_patches()
    configuration = Configuration.load()
    model = resolve_model(configuration, args.model, recipes=official_recipes())
    host = Host.discover()
    recipe_parser = argparse.ArgumentParser(
        prog="qualify.disposable_replay", add_help=False
    )
    param_context = ParameterContext(
        recipe=model.recipe,
        checkpoint=model.checkpoint,
        root=model.recipe.parameters,
        defaults=model.recipe.parameters,
        command="export",
    )
    model.recipe.parameters.add_arguments(recipe_parser, param_context)
    param_ns = recipe_parser.parse_args(list(extra_args))
    param_ns.command = "export"
    parameters = resolve_parameters(model, param_ns, configuration)
    plan = derive(configuration, model, host, gpus=args.gpus, parameters=parameters)
    snapshot = (
        str(model.directory)
        if model.directory is not None
        else fetch(model, configuration.directory("hub_cache"))
    )

    torch.cuda.set_device(0)
    storage = CoreStorage(world=plan.world_size)
    try:
        with storage:
            prepared = prepare_recipe(
                model.recipe.prepare,
                snapshot,
                plan,
                compile_forwards=not args.no_compile,
                kernel_cache=configuration.directory("kernel_cache"),
                progress=lambda message: print(message, file=sys.stderr, flush=True),
                core_storage=storage,
            )
        with prepared:
            root = getattr(prepared, "model", prepared)
            graph_names = None if not args.graphs else tuple(args.graphs)
            return check_disposable_zeroing_replay(
                root,
                graph_names=graph_names,
                storage=storage,
                include_pools=not args.no_pools,
                include_unused=not args.no_unused,
            )
    finally:
        storage.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Zero every export-disposable range before replaying each captured graph."
    )
    parser.add_argument(
        "model", help="Registered model alias, repository ID, or local checkpoint path"
    )
    parser.add_argument(
        "--gpus", default=None, help="Comma-separated GPU indices (default: planned)"
    )
    parser.add_argument(
        "--graphs",
        nargs="*",
        default=None,
        help="Subset of graph names to check (default: all)",
    )
    parser.add_argument(
        "--no-compile", action="store_true", help="Disable Inductor forward compilation"
    )
    parser.add_argument(
        "--no-pools", action="store_true", help="Exclude CoreStorage scratch pools"
    )
    parser.add_argument(
        "--no-unused", action="store_true", help="Exclude CoreStorage unused_ranges()"
    )
    parser.add_argument(
        "--output", type=Path, default=None, help="Optional path to write JSON report"
    )
    args, extra_args = parser.parse_known_args(argv)

    report = _prepare_and_check_cli(args, extra_args)
    mib = 1 << 20
    print(
        f"PASS: checked {len(report.graphs)} graphs; "
        f"zeroed {report.cleared_ranges_per_graph} ranges "
        f"({report.cleared_bytes_per_graph / mib:.2f} MiB) before each replay",
        flush=True,
    )
    for item in report.graphs:
        print(
            f"  - {item.name} (kind={item.kind}, outputs={list(item.checked_outputs)})",
            flush=True,
        )
    if args.output is not None:
        from qualify.provenance import write_json

        write_json(args.output, report.to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
