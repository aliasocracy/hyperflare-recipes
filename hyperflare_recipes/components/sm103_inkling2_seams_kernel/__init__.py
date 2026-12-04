# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation build for SM103 PDL Inkling-2 ResidualMix and CausalConvolution seam kernels."""

from functools import cache
import hashlib
import os
from pathlib import Path

import torch

from hyperflare_recipes.components.sm103 import is_sm103

_LOADED_MODULE = None


def default_cache_dir() -> Path:
    base = os.environ.get("FLASHINFER_WORKSPACE_BASE")
    if base:
        return Path(base).resolve()
    return (Path.home() / ".cache" / "flare-sm103-kernels").resolve()


def initialize(kernel_cache: Path | None = None, device=None):
    """Build the SM103 PDL Inkling-2 seam extension before CUDA graph capture."""
    global _LOADED_MODULE
    if _LOADED_MODULE is not None:
        return _LOADED_MODULE
    import torch

    target = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    if not is_sm103(target):
        raise ValueError("the SM103 Inkling-2 seam kernels require an SM103 device")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("the SM103 Inkling-2 seam kernels must be prepared before CUDA graph capture")
    resolved = default_cache_dir() if kernel_cache is None else Path(kernel_cache).resolve()
    _LOADED_MODULE = _build(resolved)
    return _LOADED_MODULE


@cache
def _build(kernel_cache: Path):
    import torch
    from torch.utils.cpp_extension import load

    root = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.cu")):
        digest.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes())
    digest.update((torch.__version__ + str(torch.version.cuda)).encode())
    build = Path(kernel_cache) / "sm103-inkling2-seams" / digest.hexdigest()
    build.mkdir(parents=True, exist_ok=True)
    return load(
        name="flare_sm103_inkling2_seams_" + digest.hexdigest()[:16],
        sources=[str(root / "csrc/sm103_inkling2_seams.cu")],
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "-lineinfo",
            "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",
            "-gencode=arch=compute_103a,code=sm_103a",
            "--expt-relaxed-constexpr",
        ],
        build_directory=str(build),
        verbose=False,
    )


def prepare(kernel_cache: Path | None = None, device=None):
    """Return the prepared SM103 PDL Inkling-2 seam extension, building it if needed before capture."""
    if _LOADED_MODULE is not None:
        return _LOADED_MODULE
    return initialize(kernel_cache, device=device)


def loaded_if_ready(device=None):
    """Return the SM103 seam extension if already loaded or safely buildable on an SM103 device, else None."""
    if _LOADED_MODULE is not None:
        return _LOADED_MODULE
    import torch

    if device is None:
        if not torch.cuda.is_available():
            return None
        target = torch.device("cuda", torch.cuda.current_device())
    else:
        target = torch.device(device)
        if target.type != "cuda":
            return None
    if not is_sm103(target):
        return None
    try:
        if torch.cuda.is_current_stream_capturing():
            return None
    except RuntimeError:
        return None
    return initialize(device=target)


# The capture worker traces this operator with fake tensors. The preparing process
# owns the loaded extension and launches it with the live request buffers.
torch.library.define(
    "flare::sm103_speculative_commit",
    "(Tensor generation, Tensor(a!) status, Tensor(b!) error_code, Tensor(c!) consumed, "
    "Tensor(d!) generated, Tensor(e!) pending, Tensor max_new, Tensor eos_ids, Tensor eos_count, "
    "Tensor(f!) counter, Tensor(g!) histogram, Tensor(h!)? rng_generation, Tensor(i!)? rng_offset, "
    "Tensor slots, Tensor generations, Tensor live_rows, Tensor inputs, Tensor tokens, Tensor proposed, "
    "Tensor accepted, Tensor offered, Tensor valid, Tensor rng_increment, Tensor? accepted_survival, "
    "Tensor? limits, Tensor? copy_offered_mask, Tensor(j!)? records, Tensor(k!)? survival, "
    "Tensor? frame, Tensor? sequence, Tensor(l!) emitted_ids, Tensor(m!) committed_ids, "
    "Tensor(n!) emitted_count, Tensor(o!) accepted_count, Tensor(p!) accepted_drafts, "
    "Tensor(q!) column, Tensor(r!) consumed_before, Tensor(s!) generated_before, "
    "Tensor(t!) history_before, int vocab_size, int token_capacity, int draft_context_lag) -> ()",
)


@torch.library.impl("flare::sm103_speculative_commit", "cuda")
def _speculative_commit(generation, *args):
    prepare(device=generation.device).launch_fused_speculative_commit_pdl(generation, *args)


@torch.library.register_fake("flare::sm103_speculative_commit")
def _speculative_commit_fake(*args):
    return None
