# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Build and cache the SM120/SM121 CUDA kernels for 3-tier MoE offloading."""

from __future__ import annotations

from functools import cache
import hashlib
from pathlib import Path

_LOADED: dict[str, object] = {}


def initialize(kernel_cache: Path | str):
    """Compile or load the cached tiered MoE offload CUDA extension before graph capture."""
    key = str(Path(kernel_cache).resolve())
    cached = _LOADED.get(key)
    if cached is not None:
        return cached

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("tiered MoE offload kernels require a CUDA device")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("tiered MoE offload kernels must be built before CUDA graph capture")
    major, minor = torch.cuda.get_device_capability()
    mod = _build(Path(key), major, minor)
    _LOADED[key] = mod
    return mod


@cache
def _build(kernel_cache: Path, major: int, minor: int):
    import torch
    from torch.utils.cpp_extension import load

    root = Path(__file__).parent
    csrc_dir = root / "csrc"
    digest = hashlib.sha256()
    source_globs = ("*.cu", "*.cuh", "*.cpp", "*.h")
    hashed_paths = sorted({p for pat in source_globs for p in csrc_dir.rglob(pat)})
    for path in hashed_paths:
        digest.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes())
    digest.update(f"{torch.__version__}|{torch.version.cuda}|sm_{major}{minor}".encode())
    build = Path(kernel_cache) / "tiered-moe-offload" / digest.hexdigest()
    build.mkdir(parents=True, exist_ok=True)

    arch_suffix = "a" if (major, minor) in ((9, 0), (10, 0), (10, 3), (12, 0), (12, 1)) else ""
    gencode = f"-gencode=arch=compute_{major}{minor}{arch_suffix},code=sm_{major}{minor}{arch_suffix}"
    sources = [
        str(csrc_dir / "directory_init.cu"),
        str(csrc_dir / "demand_and_wait.cu"),
        str(csrc_dir / "prefill_planner.cu"),
        str(csrc_dir / "predictor_int8.cu"),
        str(csrc_dir / "bindings.cpp"),
    ]
    return load(
        name="flare_tiered_moe_offload",
        sources=sources,
        extra_include_paths=[str(csrc_dir)],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "-lineinfo",
            "--use_fast_math",
            "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",
            gencode,
        ],
        build_directory=str(build),
        verbose=False,
    )
