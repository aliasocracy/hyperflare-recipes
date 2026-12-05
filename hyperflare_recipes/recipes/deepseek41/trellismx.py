# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-V4.1-Flash TP=2 lossless-CSF Hybrid (E2M1 pg=1.4 + E4M3 K4) TrellisMX P8 loader."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open

from ignition.preparation.persistent import active_core_storage, persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor


def resolve_sidecar_dir(snapshot: str | Path | None = None, *, world_size: int | None = None) -> Path | None:
    """Resolve the DeepSeek-V4.1-Flash TrellisMX sidecar directory, if configured."""
    env = os.environ.get("DS41_TRELLISMX_SIDECAR_DIR", "").strip()
    if env:
        p = Path(env).expanduser().resolve()
        if p.is_dir():
            return p
        raise FileNotFoundError(f"DS41_TRELLISMX_SIDECAR_DIR does not exist: {p}")
    if snapshot is not None:
        base = Path(snapshot).expanduser().resolve()
        if world_size == 1:
            candidates = ("trellismx_tp1",)
        elif world_size == 2:
            candidates = ("trellismx_tp2",)
        else:
            candidates = ("trellismx_tp2", "trellismx_tp1")
        for name in candidates:
            cand = base / name
            if cand.is_dir():
                return cand
    return None


def sidecar_manifest_sha256(sidecar_dir: Path) -> str:
    """Return a deterministic SHA-256 fingerprint for the sidecar directory."""
    for cand in (sidecar_dir.parent / "manifest.json", sidecar_dir / "manifest.json"):
        if cand.is_file():
            return hashlib.sha256(cand.read_bytes()).hexdigest()
    h = hashlib.sha256()
    for p in sorted(sidecar_dir.glob("layer-*-rank-*.safetensors")):
        st = p.stat()
        h.update(f"{p.name}:{st.st_size}\n".encode())
    return h.hexdigest()


def ds41_inline_csf_options():
    from b12x.moe._shared.p8.options import GLM53_PER_EXPERT_SERVING_OPTIONS

    return dataclasses.replace(
        GLM53_PER_EXPERT_SERVING_OPTIONS,
        csf_inline_scales=True,
    )


def _persist_p8_runtime(runtime) -> None:
    """Move all resident P8 runtime tensors into Ignition CoreStorage persistent arena."""
    old = runtime.w13_stream
    runtime.w13_stream = persistent_copy(old)
    del old
    old = runtime.w2_stream
    runtime.w2_stream = persistent_copy(old)
    del old
    torch.cuda.empty_cache()

    # Re-alias dummy descriptor views onto persistent stream storage
    experts = runtime.experts
    hidden = runtime.hidden
    intermediate = runtime.intermediate
    w13_row_bytes = runtime.w13_stream.numel() * 4 // (experts * 2 * intermediate)
    w2_row_bytes = runtime.w2_stream.numel() * 4 // (experts * hidden)
    runtime.w13_dummy = (
        runtime.w13_stream.view(torch.uint8)
        .reshape(-1)[: experts * 2 * intermediate * w13_row_bytes]
        .reshape(experts, 2 * intermediate, w13_row_bytes)
    )
    runtime.w2_dummy = (
        runtime.w2_stream.view(torch.uint8)
        .reshape(-1)[: experts * hidden * w2_row_bytes]
        .reshape(experts, hidden, w2_row_bytes)
    )

    # Move inline-CSF packed storage into persistent arena & keep csf_payload.storage synced
    old_w13_p = runtime.w13_csf_payload
    w13_storage = persistent_copy(old_w13_p.storage)
    runtime.w13_csf_payload = dataclasses.replace(old_w13_p, storage=w13_storage)
    del old_w13_p
    old_w2_p = runtime.w2_csf_payload
    w2_storage = persistent_copy(old_w2_p.storage)
    runtime.w2_csf_payload = dataclasses.replace(old_w2_p, storage=w2_storage)
    del old_w2_p
    runtime.w13_sfb = w13_storage.view(torch.int32).reshape(-1)
    runtime.w2_sfb = w2_storage.view(torch.int32).reshape(-1)
    runtime.w13_scale_mx = runtime.w13_sfb
    runtime.w2_scale_mx = runtime.w2_sfb
    torch.cuda.empty_cache()

    for attr in (
        "scale_component_packed",
        "ones",
        "expert_rate",
        "w13_expert_base",
        "w2_expert_base",
        "w13_expert_base_upload",
        "sentinel",
        "zero_lut",
        "zero_rotation",
    ):
        t = getattr(runtime, attr, None)
        if t is not None:
            setattr(runtime, attr, persistent_copy(t))
            del t

    for attr in (
        "w13_stream", "w2_stream", "w13_scale_mx", "w2_scale_mx",
        "w13_sfb", "w2_sfb", "scale_component_packed", "ones",
        "expert_rate", "w13_expert_base", "w2_expert_base", "w13_expert_base_upload",
        "sentinel", "zero_lut", "zero_rotation",
    ):
        t = getattr(runtime, attr, None)
        if t is not None:
            record_numeric_tensor(t)


def _persist_tiny_prepared_fields(prepared):
    """Move any remaining tiny non-P8 tensors (gate_suh, up_suh, down_svh, alphas) into persistent arena."""
    from b12x.moe.fused_moe.trellismx_p8 import _record, _with_record

    rec = _record(prepared)
    rec_updates = {}
    for attr in ("gate_suh", "up_suh", "down_svh"):
        t = getattr(rec, attr, None)
        if isinstance(t, torch.Tensor) and t.is_cuda:
            pt = persistent_copy(t)
            record_numeric_tensor(pt)
            rec_updates[attr] = pt
    if rec_updates:
        prepared = _with_record(prepared, dataclasses.replace(rec, **rec_updates))

    impl = prepared._impl
    impl_updates = {}
    for f in dataclasses.fields(impl):
        if f.name in ("w1_fp4", "w2_fp4", "w1_blockscale", "w2_blockscale", "representation"):
            continue
        val = getattr(impl, f.name)
        if isinstance(val, torch.Tensor) and val.is_cuda:
            pt = persistent_copy(val)
            record_numeric_tensor(pt)
            impl_updates[f.name] = pt
    if impl_updates:
        prepared = dataclasses.replace(prepared, _impl=dataclasses.replace(impl, **impl_updates))
    return prepared


def load_ds41_trellis_experts(
    sidecar_dir: Path,
    *,
    layer: int,
    rank: int,
    world_size: int,
    hidden_size: int,
    global_intermediate_size: int,
    num_experts: int,
    top_k: int,
    swiglu_limit: float,
    device: torch.device,
):
    """Load one DS41 layer's TP=2 Hybrid TrellisMX inline-CSF P8 experts into CoreStorage."""
    import contextlib
    import gc

    from b12x.moe.fused_moe.trellismx import prepare_trellismx_experts
    from b12x.moe.fused_moe.trellismx_p8 import attach_trellismx_p8_runtime
    from b12x.moe.fused_moe.trellismx_p8_runtime import (
        P8NativeTPMoE,
        P8TensorSource,
        in_tree_p8_backend,
    )

    if world_size not in (1, 2):
        raise ValueError(f"DS41 TrellisMX sidecars require world_size in (1, 2), got {world_size}")
    local_inter = global_intermediate_size // world_size
    sidecar_path = sidecar_dir / f"layer-{layer:03d}-rank-{rank}.safetensors"
    if not sidecar_path.is_file():
        raise FileNotFoundError(f"Missing DS41 TrellisMX sidecar: {sidecar_path}")

    with safe_open(str(sidecar_path), framework="pt", device="cpu") as f:
        metadata = dict(f.metadata() or {})
        cpu_tensors = {k: f.get_tensor(k) for k in f.keys()}

    storage = active_core_storage()

    def _layer_pool():
        if storage is not None and not storage._retention_scope:
            return storage.transient()
        return contextlib.nullcontext()

    # Phase 1: Construct P8NativeTPMoE in an isolated per-layer transient pool, copy to persistent
    # CoreStorage arena, then destroy the transient pool immediately so 100% of temp VRAM returns.
    with _layer_pool():
        runtime = P8NativeTPMoE(
            P8TensorSource(cpu_tensors, metadata),
            layer=layer,
            tp_rank=rank,
            world_size=world_size,
            device=device,
            topk=top_k,
            hidden=hidden_size,
            intermediate=local_inter,
            swiglu_limit=float(swiglu_limit),
            options=ds41_inline_csf_options(),
        )
        _persist_p8_runtime(runtime)

    # Phase 2: Build temporary PreparedExperts bundle in a second isolated transient pool, persist
    # its tiny metadata vectors (~30 KiB), attach runtime (adopting persistent runtime buffers),
    # drop temporary expanded scales, and destroy the transient pool immediately.
    with _layer_pool():
        dev_payload = {k: v.to(device=device) for k, v in cpu_tensors.items()}
        del cpu_tensors
        prepared = prepare_trellismx_experts(
            dev_payload,
            metadata,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=local_inter,
            top_k=top_k,
            device=device,
            global_intermediate_size=global_intermediate_size,
            verify_sha256=False,
        )
        del dev_payload
        prepared = _persist_tiny_prepared_fields(prepared)
        attached = attach_trellismx_p8_runtime(prepared, runtime, backend=in_tree_p8_backend())
        del prepared
        gc.collect()

    return attached
