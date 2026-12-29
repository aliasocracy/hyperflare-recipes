# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline SM120 PTX, CUDA parity/CUDAGraph, and SASS tests for vectorized LocalSpark local-window MQA."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F
import triton

from hyperflare_recipes.recipes.mistral5.localspark import (
    LOCALSPARK_HEAD_DIM,
    LocalMTPPool,
    MAX_LOCAL_DRAFT_DEPTH,
    _local_window_mqa_bf16_kernel,
)
from ignition.preparation.triton import launch_triton, prepare_triton


def _require_cuda() -> torch.device:
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires an assigned CUDA GPU (FLARE_RUN_CUDA_TESTS=1)")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    return torch.device("cuda", torch.cuda.current_device())


def _find_cuobjdump() -> str | None:
    for cand in (shutil.which("cuobjdump"), "/usr/local/cuda/bin/cuobjdump"):
        if cand and os.path.isfile(cand):
            return cand
    return None


def _ref_local_window_mqa(
    q: torch.Tensor,
    local_k: torch.Tensor,
    local_v: torch.Tensor,
    draft_k: torch.Tensor,
    draft_v: torch.Tensor,
    state_rows: torch.Tensor,
    committed_lens: torch.Tensor,
    positions: torch.Tensor,
    step_idx: int,
    window_size: int,
) -> torch.Tensor:
    bsz, n_heads, head_dim = q.shape
    scale = head_dim**-0.5
    out = torch.zeros_like(q)
    for b in range(bsz):
        if int(positions[b].item()) < 0:
            continue
        sr = int(state_rows[b].item())
        n_commit = min(max(int(committed_lens[b].item()), 0), window_size) if sr > 0 else 0
        k_parts = []
        v_parts = []
        if n_commit > 0:
            k_parts.append(local_k[sr, :n_commit].float())
            v_parts.append(local_v[sr, :n_commit].float())
        k_parts.append(draft_k[b, : step_idx + 1].float())
        v_parts.append(draft_v[b, : step_idx + 1].float())
        k_all = torch.cat(k_parts, dim=0)
        v_all = torch.cat(v_parts, dim=0)
        scores = torch.matmul(q[b].float(), k_all.T) * scale
        probs = torch.softmax(scores, dim=-1)
        out[b] = torch.matmul(probs, v_all).to(torch.bfloat16)
    return out


def test_local_mtp_pool_alignment_validation_cpu() -> None:
    """Verify LocalMTPPool enforces 16-element stride and 16-byte pointer alignment."""
    window_size = 4
    d = LOCALSPARK_HEAD_DIM

    # 1. Contiguous buffers pass.
    k_ok = torch.zeros((2, window_size, d), dtype=torch.bfloat16)
    v_ok = torch.zeros((2, window_size, d), dtype=torch.bfloat16)
    LocalMTPPool(k_ok, v_ok, window_size=window_size)

    # 2. Strided 128-element-aligned Mistral5StatePool-style views pass.
    row_elems = window_size * d + 128
    k_backing = torch.zeros((2, row_elems), dtype=torch.bfloat16)
    v_backing = torch.zeros((2, row_elems), dtype=torch.bfloat16)
    k_strided = k_backing[:, : window_size * d].as_strided((2, window_size, d), (row_elems, d, 1))
    v_strided = v_backing[:, : window_size * d].as_strided((2, window_size, d), (row_elems, d, 1))
    LocalMTPPool(k_strided, v_strided, window_size=window_size)

    # 3. Meta and FakeTensor buffers bypass concrete data_ptr alignment check while keeping stride checks.
    k_meta = torch.empty((2, window_size, d), dtype=torch.bfloat16, device="meta")
    v_meta = torch.empty((2, window_size, d), dtype=torch.bfloat16, device="meta")
    LocalMTPPool(k_meta, v_meta, window_size=window_size)
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        k_fake = torch.empty((2, window_size, d), dtype=torch.bfloat16)
        v_fake = torch.empty((2, window_size, d), dtype=torch.bfloat16)
        LocalMTPPool(k_fake, v_fake, window_size=window_size)

    # 4. Non-16-aligned slot stride (stride(1) = 260) is rejected.
    k_bad_slot = torch.zeros((2, window_size, d + 4), dtype=torch.bfloat16)[..., :d]
    v_bad_slot = torch.zeros((2, window_size, d + 4), dtype=torch.bfloat16)[..., :d]
    with pytest.raises(ValueError, match="16-element-aligned row and slot strides"):
        LocalMTPPool(k_bad_slot, v_bad_slot, window_size=window_size)

    # 5. Non-16-aligned row stride (stride(0) = window_size * d + 4) is rejected.
    bad_row_elems = window_size * d + 4
    k_bad_row = torch.zeros((2, bad_row_elems), dtype=torch.bfloat16).as_strided(
        (2, window_size, d), (bad_row_elems, d, 1)
    )
    v_bad_row = torch.zeros((2, bad_row_elems), dtype=torch.bfloat16).as_strided(
        (2, window_size, d), (bad_row_elems, d, 1)
    )
    with pytest.raises(ValueError, match="16-element-aligned row and slot strides"):
        LocalMTPPool(k_bad_row, v_bad_row, window_size=window_size)

    # 6. Non-16-byte-aligned concrete base pointers (local_k and local_v) are rejected.
    flat_k = torch.zeros((2 * window_size * d + 8,), dtype=torch.bfloat16)
    flat_v = torch.zeros((2 * window_size * d + 8,), dtype=torch.bfloat16)
    k_unaligned = flat_k[1 : 1 + 2 * window_size * d].view(2, window_size, d)
    v_unaligned = flat_v[1 : 1 + 2 * window_size * d].view(2, window_size, d)
    assert k_unaligned.data_ptr() % 16 != 0
    assert v_unaligned.data_ptr() % 16 != 0
    with pytest.raises(ValueError, match="local_k requires 16-byte-aligned storage"):
        LocalMTPPool(k_unaligned, v_ok, window_size=window_size)
    with pytest.raises(ValueError, match="local_v requires 16-byte-aligned storage"):
        LocalMTPPool(k_ok, v_unaligned, window_size=window_size)


@pytest.mark.parametrize(("h_local", "block_h"), [(4, 16), (16, 16), (32, 32)])
def test_local_window_mqa_bf16_sm120_ptx_cp_async_and_smem_cpu(
    h_local: int, block_h: int
) -> None:
    """Verify stride specialization lowers committed-ring loads to pipelined cp.async within SM12x SMEM."""
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("offline PTX compilation disabled under TRITON_INTERPRET=1")

    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile

    param_names = list(_local_window_mqa_bf16_kernel.arg_names)
    raw_dns = set(getattr(_local_window_mqa_bf16_kernel, "do_not_specialize", ()))
    dns_indices = {
        param_names.index(x) if isinstance(x, str) else int(x) for x in raw_dns
    }
    assert param_names.index("step_idx") in dns_indices
    assert param_names.index("lk_row_stride") not in dns_indices
    assert param_names.index("lk_slot_stride") not in dns_indices

    sig = {
        "qkv_ptr": "*bf16",
        "local_k_ptr": "*bf16",
        "local_v_ptr": "*bf16",
        "draft_k_ptr": "*bf16",
        "draft_v_ptr": "*bf16",
        "state_rows_ptr": "*i64",
        "committed_lens_ptr": "*i32",
        "positions_ptr": "*i64",
        "out_ptr": "*bf16",
        "qkv_stride": "i32",
        "lk_row_stride": "i32",
        "lk_slot_stride": "i32",
        "step_idx": "i32",
    }
    consts = {
        "Q_SIZE": h_local * 256,
        "SOFTMAX_SCALE": 256**-0.5,
        "H_LOCAL": h_local,
        "BLOCK_H": block_h,
        "WINDOW_SIZE": 512,
        "MAX_DEPTH": MAX_LOCAL_DRAFT_DEPTH,
        "BLOCK_K": 32,
    }
    # Apply Triton's divisibility=16 hint only to parameters NOT in do_not_specialize.
    attrs = {
        (idx,): [["tt.divisibility", 16]]
        for idx in range(13)
        if idx not in dns_indices
    }
    compiled = triton_compile(
        ASTSource(
            fn=_local_window_mqa_bf16_kernel,
            signature=sig,
            constexprs=consts,
            attrs=attrs,
        ),
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": 4, "num_stages": 3},
    )
    ptx = compiled.asm["ptx"]
    cp_async_count = len(re.findall(r"cp\.async\.cg\.shared\.global", ptx))
    ld_b16_count = len(re.findall(r"ld\.global[^\n;]*\.b16", ptx))
    assert cp_async_count >= 32, f"expected pipelined 128-bit cp.async loads, got {cp_async_count}"
    assert ld_b16_count <= 8, f"expected scalar 16-bit loads eliminated, got {ld_b16_count}"
    assert compiled.metadata.shared <= 101_376, (
        f"SMEM {compiled.metadata.shared} B exceeds SM12x 101,376 B opt-in limit"
    )


@pytest.mark.parametrize(
    ("h_local", "window_size"), [(4, 512), (16, 512), (16, 1024), (32, 512)]
)
@torch.no_grad()
def test_local_window_mqa_bf16_prepare_launch_and_cudagraph_cuda(
    h_local: int, window_size: int
) -> None:
    """Verify prepare_triton/launch_triton parity across step_idx 0..6 and CUDAGraph replay."""
    device = _require_cuda()
    torch.manual_seed(2401 + h_local + window_size)

    committed_cases = [0, 1, 33, window_size, window_size + 64, 0]
    bsz = len(committed_cases)
    state_rows = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int64, device=device)
    committed = torch.tensor(committed_cases, dtype=torch.int32, device=device)
    positions = torch.tensor(
        [0, 1, 33, window_size, window_size + 64, -1], dtype=torch.int64, device=device
    )

    local_k = torch.randn((8, window_size, 256), dtype=torch.bfloat16, device=device) * 0.5
    local_v = torch.randn((8, window_size, 256), dtype=torch.bfloat16, device=device) * 0.5
    draft_k = torch.empty((bsz, MAX_LOCAL_DRAFT_DEPTH, 256), dtype=torch.bfloat16, device=device)
    draft_v = torch.empty((bsz, MAX_LOCAL_DRAFT_DEPTH, 256), dtype=torch.bfloat16, device=device)
    ref_draft_k = torch.zeros_like(draft_k)
    ref_draft_v = torch.zeros_like(draft_v)

    q_size = h_local * 256
    qkv = torch.randn((bsz, q_size + 512), dtype=torch.bfloat16, device=device) * 0.5
    out = torch.full((bsz, h_local, 256), float("nan"), dtype=torch.bfloat16, device=device)
    opts = dict(
        Q_SIZE=q_size,
        SOFTMAX_SCALE=256**-0.5,
        H_LOCAL=h_local,
        BLOCK_H=max(16, triton.next_power_of_2(h_local)),
        WINDOW_SIZE=window_size,
        MAX_DEPTH=MAX_LOCAL_DRAFT_DEPTH,
        BLOCK_K=32,
        num_warps=4,
        num_stages=3,
    )
    prog = prepare_triton(
        _local_window_mqa_bf16_kernel,
        (
            qkv,
            local_k,
            local_v,
            draft_k,
            draft_v,
            state_rows,
            committed,
            positions,
            out,
            qkv.stride(0),
            local_k.stride(0),
            local_k.stride(1),
            0,
        ),
        (bsz, 1, 1),
        **opts,
    ).compiled

    for step_idx in range(7):
        draft_k[:, step_idx:].fill_(float("nan"))
        draft_v[:, step_idx:].fill_(float("nan"))
        out.fill_(float("nan"))
        qkv.copy_(torch.randn_like(qkv) * 0.5)
        ref_draft_k[:, step_idx].copy_(qkv[:, q_size : q_size + 256])
        ref_draft_v[:, step_idx].copy_(qkv[:, q_size + 256 : q_size + 512])
        launch_triton(
            _local_window_mqa_bf16_kernel,
            prog,
            (
                qkv,
                local_k,
                local_v,
                draft_k,
                draft_v,
                state_rows,
                committed,
                positions,
                out,
                qkv.stride(0),
                local_k.stride(0),
                local_k.stride(1),
                step_idx,
            ),
            (bsz, 1, 1),
            **opts,
        )
        torch.cuda.synchronize(device)
        assert torch.isfinite(out).all()
        assert torch.equal(out[-1], torch.zeros_like(out[-1]))
        ref = _ref_local_window_mqa(
            qkv[:, :q_size].view(bsz, h_local, 256),
            local_k,
            local_v,
            ref_draft_k,
            ref_draft_v,
            state_rows,
            committed,
            positions,
            step_idx,
            window_size,
        )
        diff = (out[:-1].float() - ref[:-1].float()).abs().max().item()
        cos = F.cosine_similarity(
            out[:-1].float().flatten(), ref[:-1].float().flatten(), dim=0
        ).item()
        assert diff < 2e-2, f"max diff {diff} at h_local={h_local}, W={window_size}, step={step_idx}"
        assert cos > 0.9999, f"cos {cos} at h_local={h_local}, W={window_size}, step={step_idx}"

    # Capture and replay at step_idx=6 inside a CUDA Graph with NaN-poisoned output.
    expected = out.clone()
    out.fill_(float("nan"))
    draft_k[:, 6:].fill_(float("nan"))
    draft_v[:, 6:].fill_(float("nan"))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch_triton(
            _local_window_mqa_bf16_kernel,
            prog,
            (
                qkv,
                local_k,
                local_v,
                draft_k,
                draft_v,
                state_rows,
                committed,
                positions,
                out,
                qkv.stride(0),
                local_k.stride(0),
                local_k.stride(1),
                6,
            ),
            (bsz, 1, 1),
            **opts,
        )
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(out, expected)


@torch.no_grad()
def test_local_window_mqa_bf16_sass_reg_and_single_cubin_cuda(tmp_path) -> None:
    """Verify isolated compilation produces 1 cubin across step_idx 0..6, REG <= 128 on SM12x, STACK:0, and LDGSTS."""
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("SASS/cubin audit disabled under TRITON_INTERPRET=1")
    device = _require_cuda()
    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not available")

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    cache_dir = str(tmp_path / "triton_cache")
    script = f"""
import torch, triton
from hyperflare_recipes.recipes.mistral5.localspark import (
    MAX_LOCAL_DRAFT_DEPTH,
    _local_window_mqa_bf16_kernel,
)
dev = torch.device("cuda", {dev_idx})
torch.cuda.set_device(dev)
bsz, h_local, window_size = 4, 16, 512
q_size = h_local * 256
qkv = torch.randn((bsz, q_size + 512), dtype=torch.bfloat16, device=dev)
lk = torch.randn((bsz + 1, window_size, 256), dtype=torch.bfloat16, device=dev)
lv = torch.randn((bsz + 1, window_size, 256), dtype=torch.bfloat16, device=dev)
dk = torch.zeros((bsz, MAX_LOCAL_DRAFT_DEPTH, 256), dtype=torch.bfloat16, device=dev)
dv = torch.zeros((bsz, MAX_LOCAL_DRAFT_DEPTH, 256), dtype=torch.bfloat16, device=dev)
sr = torch.arange(1, bsz + 1, dtype=torch.int64, device=dev)
cl = torch.full((bsz,), window_size, dtype=torch.int32, device=dev)
pos = torch.full((bsz,), window_size + 1, dtype=torch.int64, device=dev)
out = torch.empty((bsz, h_local, 256), dtype=torch.bfloat16, device=dev)
for step_idx in (0, 1, 3, 6):
    _local_window_mqa_bf16_kernel[(bsz,)](
        qkv, lk, lv, dk, dv, sr, cl, pos, out,
        qkv.stride(0), lk.stride(0), lk.stride(1), step_idx,
        Q_SIZE=q_size, SOFTMAX_SCALE=256**-0.5, H_LOCAL=h_local,
        BLOCK_H=16, WINDOW_SIZE=window_size, MAX_DEPTH=MAX_LOCAL_DRAFT_DEPTH,
        BLOCK_K=32, num_warps=4, num_stages=3,
    )
torch.cuda.synchronize(dev)
"""
    env = dict(os.environ)
    env["TRITON_CACHE_DIR"] = cache_dir
    subprocess.run([sys.executable, "-c", script], env=env, check=True)

    cubins = []
    for root, _, files in os.walk(cache_dir):
        for name in sorted(files):
            if name.endswith(".cubin"):
                cubins.append(os.path.join(root, name))
    assert len(cubins) == 1, f"expected exactly 1 cubin across step_idx 0..6, got {len(cubins)}"

    res = subprocess.check_output([cuobjdump, "--dump-resource-usage", cubins[0]], text=True)
    sass = subprocess.check_output([cuobjdump, "--dump-sass", cubins[0]], text=True)
    m_reg = re.search(r"REG:(\d+)", res)
    m_stk = re.search(r"STACK:(\d+)", res)
    assert m_reg is not None, f"missing REG in: {res}"
    if torch.cuda.get_device_capability(device)[0] == 12:
        assert int(m_reg.group(1)) <= 128, f"unexpected SM12x REG in: {res}"
    assert m_stk is not None and int(m_stk.group(1)) == 0, f"unexpected STACK in: {res}"
    assert len(re.findall(r"\bLDGSTS\b", sass)) > 0, "expected 128-bit LDGSTS in SASS"
