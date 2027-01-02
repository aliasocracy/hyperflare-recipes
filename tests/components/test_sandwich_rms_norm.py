# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU, FakeTensor/FunctionalTensor, offline SM120 PTX/ptxas, and CUDA parity tests for fused sandwich RMSNorm."""

from __future__ import annotations

import gc
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
from types import SimpleNamespace

import pytest
import torch
import triton
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile as triton_compile

import hyperflare_recipes.components._cuda_device as cuda_device_mod
import hyperflare_recipes.components.sandwich_rms_norm as sandwich_mod
from hyperflare_recipes.components.sandwich_rms_norm import (
    _post_rms_norm_residual_add_kernel,
    _sandwich_rms_norm_kernel,
    _select_block_and_warps,
    post_rms_norm_residual_add,
    post_rms_norm_residual_add_reference,
    sandwich_rms_norm,
    sandwich_rms_norm_reference,
)

_CUDA_ENABLED = os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()


def _div16_attrs(sig: dict[str, str]) -> dict[tuple[int], list[list[object]]]:
    return {(i,): [["tt.divisibility", 16]] for i in range(len(sig))}


def _bundled_ptxas_blackwell() -> pathlib.Path:
    ptxas = pathlib.Path(triton.__file__).resolve().parent / "backends/nvidia/bin/ptxas-blackwell"
    assert ptxas.is_file(), f"bundled ptxas-blackwell not found at {ptxas}"
    return ptxas


@pytest.mark.parametrize("zero_centered", [True, False])
@pytest.mark.parametrize("rows,hidden", [(1, 64), (7, 256), (16, 6656)])
def test_sandwich_rms_norm_cpu_matches_canonical_reference(zero_centered: bool, rows: int, hidden: int):
    gen = torch.Generator(device="cpu").manual_seed(17 + rows + int(zero_centered))
    branch = torch.randn((rows, hidden), dtype=torch.bfloat16, generator=gen)
    residual = torch.randn((rows, hidden), dtype=torch.bfloat16, generator=gen)
    post_w = torch.randn((hidden,), dtype=torch.bfloat16, generator=gen) * 0.1
    next_w = torch.randn((hidden,), dtype=torch.bfloat16, generator=gen) * 0.1

    got_res, got_next = sandwich_rms_norm(
        branch, residual, post_w, next_w, post_eps=1e-6, pre_eps=1e-5, zero_centered=zero_centered
    )
    exp_res, exp_next = sandwich_rms_norm_reference(
        branch, residual, post_w, next_w, post_eps=1e-6, pre_eps=1e-5, zero_centered=zero_centered
    )
    assert torch.equal(got_res, exp_res)
    assert torch.equal(got_next, exp_next)

    got_add = post_rms_norm_residual_add(branch, residual, post_w, eps=1e-6, zero_centered=zero_centered)
    exp_add = post_rms_norm_residual_add_reference(branch, residual, post_w, eps=1e-6, zero_centered=zero_centered)
    assert torch.equal(got_add, exp_add)


def test_sandwich_rms_norm_validation_and_zero_rows():
    b = torch.zeros((0, 64), dtype=torch.bfloat16)
    r = torch.zeros((0, 64), dtype=torch.bfloat16)
    w = torch.zeros((64,), dtype=torch.bfloat16)
    out_r, out_n = sandwich_rms_norm(b, r, w, w, post_eps=1e-6, pre_eps=1e-6)
    assert out_r.shape == (0, 64) and out_n.shape == (0, 64)
    out_add = post_rms_norm_residual_add(b, r, w, eps=1e-6)
    assert out_add.shape == (0, 64)

    with pytest.raises(ValueError, match="equal-shaped 2D"):
        sandwich_rms_norm(torch.zeros((2, 64), dtype=torch.bfloat16), torch.zeros((3, 64), dtype=torch.bfloat16), w, w, post_eps=1e-6, pre_eps=1e-6)
    with pytest.raises(ValueError, match="matching branch and residual dtypes"):
        sandwich_rms_norm(torch.zeros((2, 64), dtype=torch.bfloat16), torch.zeros((2, 64), dtype=torch.float32), w, w, post_eps=1e-6, pre_eps=1e-6)
    with pytest.raises(ValueError, match="contiguous 1D post_weight"):
        sandwich_rms_norm(torch.zeros((2, 64), dtype=torch.bfloat16), torch.zeros((2, 64), dtype=torch.bfloat16), torch.zeros((32,), dtype=torch.bfloat16), w, post_eps=1e-6, pre_eps=1e-6)
    with pytest.raises(ValueError, match="contiguous 1D next_weight"):
        sandwich_rms_norm(torch.zeros((2, 64), dtype=torch.bfloat16), torch.zeros((2, 64), dtype=torch.bfloat16), w, torch.zeros((128,), dtype=torch.bfloat16)[::2], post_eps=1e-6, pre_eps=1e-6)
    with pytest.raises(ValueError, match="finite non-negative"):
        sandwich_rms_norm(b, r, w, w, post_eps=-1e-6, pre_eps=1e-6)
    with pytest.raises(ValueError, match="finite non-negative"):
        post_rms_norm_residual_add(b, r, w, eps=True)  # type: ignore[arg-type]


def test_sandwich_rms_norm_fake_functional_make_fx_never_enters_cuda_device(monkeypatch):
    device_enters: list[object] = []

    def fail_cuda_device(dev):
        device_enters.append(dev)
        raise AssertionError(f"torch.cuda.device({dev!r}) must not be entered during Fake/FX tracing")

    monkeypatch.setattr(torch.cuda, "device", fail_cuda_device)

    launched: list[tuple[str, tuple[int, ...]]] = []

    class _RecordingWrapper:
        def __init__(self, fn):
            self.fn = fn

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                launched.append((self.fn.__name__, grid))
            return _launch

    monkeypatch.setattr(torch.library, "wrap_triton", _RecordingWrapper)

    with FakeTensorMode():
        b = torch.empty((4, 6656), dtype=torch.bfloat16, device="cuda:0")
        r = torch.empty((4, 6656), dtype=torch.bfloat16, device="cuda:0")
        pw = torch.empty((6656,), dtype=torch.bfloat16, device="cuda:0")
        nw = torch.empty((6656,), dtype=torch.bfloat16, device="cuda:0")
        with FunctionalTensorMode():
            fb = FunctionalTensor.to_functional(b)
            fr = FunctionalTensor.to_functional(r)
            fpw = FunctionalTensor.to_functional(pw)
            fnw = FunctionalTensor.to_functional(nw)
            out_r, out_n = sandwich_rms_norm(fb, fr, fpw, fnw, post_eps=1e-6, pre_eps=1e-6)
            assert out_r.shape == (4, 6656) and out_n.shape == (4, 6656)
            out_add = post_rms_norm_residual_add(fb, fr, fpw, eps=1e-6)
            assert out_add.shape == (4, 6656)

        gm = make_fx(lambda x, y, w1, w2: sandwich_rms_norm(x, y, w1, w2, post_eps=1e-6, pre_eps=1e-6))(b, r, pw, nw)
        assert gm is not None

    assert device_enters == []
    assert any(name == "_sandwich_rms_norm_kernel" for name, _ in launched)
    assert any(name == "_post_rms_norm_residual_add_kernel" for name, _ in launched)


def test_sandwich_rms_norm_multi_ordinal_cuda_device_scope(monkeypatch):
    entered: list[torch.device] = []
    launched: list[tuple[str, torch.device | None]] = []

    class _FakeCudaDeviceCtx:
        def __init__(self, dev):
            self.dev = torch.device(dev)

        def __enter__(self):
            entered.append(self.dev)

        def __exit__(self, *exc):
            return False

    class _FakeCudaTensor:
        def __init__(self, shape, dtype, device, strides=None):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.device = torch.device(device)
            self._strides = strides or (shape[1], 1) if len(shape) == 2 else (1,)
            self.is_meta = False

        def stride(self, dim):
            return self._strides[dim]

        def is_contiguous(self):
            return True

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "device", lambda dev: _FakeCudaDeviceCtx(dev))
    monkeypatch.setattr(
        torch,
        "empty",
        lambda shape, *, dtype, device: _FakeCudaTensor(shape, dtype, device),
    )

    class _FakeWrap:
        def __init__(self, fn):
            self.fn = fn

        def __getitem__(self, grid):
            def _run(*args, **kwargs):
                launched.append((self.fn.__name__, entered[-1] if entered else None))
            return _run

    monkeypatch.setattr(torch.library, "wrap_triton", _FakeWrap)

    b = _FakeCudaTensor((8, 6656), torch.bfloat16, "cuda:1")
    r = _FakeCudaTensor((8, 6656), torch.bfloat16, "cuda:1")
    pw = _FakeCudaTensor((6656,), torch.bfloat16, "cuda:1")
    nw = _FakeCudaTensor((6656,), torch.bfloat16, "cuda:1")

    sandwich_rms_norm(b, r, pw, nw, post_eps=1e-6, pre_eps=1e-6)  # type: ignore[arg-type]
    post_rms_norm_residual_add(b, r, pw, eps=1e-6)  # type: ignore[arg-type]
    assert launched == [
        ("_sandwich_rms_norm_kernel", torch.device("cuda:1")),
        ("_post_rms_norm_residual_add_kernel", torch.device("cuda:1")),
    ]

    # Reject mismatched device ordinals before entering cuda_device_context.
    r_other = _FakeCudaTensor((8, 6656), torch.bfloat16, "cuda:0")
    with pytest.raises(ValueError, match="requires all operands on cuda:1"):
        sandwich_rms_norm(b, r_other, pw, nw, post_eps=1e-6, pre_eps=1e-6)  # type: ignore[arg-type]


def test_sandwich_rms_norm_offline_sm120_ptx_evict_first_and_zero_spill():
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("offline PTX compilation skipped under TRITON_INTERPRET=1")

    ptxas = _bundled_ptxas_blackwell()
    target = GPUTarget("cuda", 120, 32)
    hidden = 6656
    block, num_warps = _select_block_and_warps(hidden)
    assert block == 8192 and num_warps == 16

    sig_sandwich = {
        "branch_ptr": "*bf16",
        "residual_ptr": "*bf16",
        "post_weight_ptr": "*bf16",
        "next_weight_ptr": "*bf16",
        "residual_out_ptr": "*bf16",
        "next_input_ptr": "*bf16",
        "branch_stride": "i32",
        "residual_stride": "i32",
        "residual_out_stride": "i32",
        "next_input_stride": "i32",
    }
    sig_add = {
        "branch_ptr": "*bf16",
        "residual_ptr": "*bf16",
        "post_weight_ptr": "*bf16",
        "residual_out_ptr": "*bf16",
        "branch_stride": "i32",
        "residual_stride": "i32",
        "residual_out_stride": "i32",
    }

    specs = [
        (
            "sandwich_h6656",
            _sandwich_rms_norm_kernel,
            sig_sandwich,
            {"hidden_size": hidden, "post_eps": 1e-6, "pre_eps": 1e-6, "ZERO_CENTERED": True, "BLOCK": block},
        ),
        (
            "post_add_h6656",
            _post_rms_norm_residual_add_kernel,
            sig_add,
            {"hidden_size": hidden, "post_eps": 1e-6, "ZERO_CENTERED": True, "BLOCK": block},
        ),
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        for label, fn, sig, consts in specs:
            compiled = triton_compile(
                ASTSource(fn=fn, signature=sig, constexprs=consts, attrs=_div16_attrs(sig)),
                target=target,
                options={"num_warps": num_warps, "enable_fp_fusion": False},
            )
            ptx = compiled.asm["ptx"]
            assert re.search(r"ld\.global\.[^\n]*evict_first[^\n]*\.v4\.", ptx), f"{label} missing 128-bit evict_first load"
            assert re.search(r"st\.global\.v4\.", ptx), f"{label} missing 128-bit vectorized store"
            assert not re.search(r"st\.global\.[^\n]*evict_first", ptx), f"{label} must not stream live outputs with evict_first"

            ptx_path = pathlib.Path(tmpdir) / f"{label}.ptx"
            cubin_path = pathlib.Path(tmpdir) / f"{label}.cubin"
            ptx_path.write_text(ptx)
            res = subprocess.run(
                [str(ptxas), "-v", "-arch=sm_120a", str(ptx_path), "-o", str(cubin_path)],
                capture_output=True,
                text=True,
            )
            assert res.returncode == 0, f"ptxas-blackwell failed for {label}: {res.stderr}"
            assert "0 bytes stack frame" in res.stderr, f"{label} spilled stack: {res.stderr}"
            assert "0 bytes spill stores" in res.stderr and "0 bytes spill loads" in res.stderr, (
                f"{label} spilled registers: {res.stderr}"
            )


def test_muse_glimmer_decoder_layer_steering_and_target_layer_wiring_cpu():
    from hyperflare_recipes.recipes.muse_glimmer.decoder import PreparedDecoderLayer

    hidden = 64
    tokens = 4
    gen = torch.Generator(device="cpu").manual_seed(41)

    def make_weights():
        return SimpleNamespace(
            input_norm=torch.randn((hidden,), dtype=torch.bfloat16, generator=gen) * 0.1,
            post_attention_norm=torch.randn((hidden,), dtype=torch.bfloat16, generator=gen) * 0.1,
            pre_feedforward_norm=torch.randn((hidden,), dtype=torch.bfloat16, generator=gen) * 0.1,
            post_feedforward_norm=torch.randn((hidden,), dtype=torch.bfloat16, generator=gen) * 0.1,
        )

    w0, w1 = make_weights(), make_weights()
    attn_proj = torch.randn((hidden, hidden), dtype=torch.bfloat16, generator=gen) * 0.05
    mlp_proj = torch.randn((hidden, hidden), dtype=torch.bfloat16, generator=gen) * 0.05

    class _StubAttn:
        def __call__(self, x):
            return x @ attn_proj, None

    class _StubMLP:
        def __call__(self, x):
            return x @ mlp_proj

    # Build layers manually without PreparationSession using CPU norm callables.
    def _build_cpu_layer(w, *, next_w, has_pre_norm):
        layer = PreparedDecoderLayer.__new__(PreparedDecoderLayer)
        layer.self_attn = _StubAttn()
        layer.mlp = _StubMLP()
        layer.rms_norm_eps = 1e-6
        layer.post_norm_eps = 1e-6
        layer.post_attention_norm_weight = w.post_attention_norm
        layer.pre_feedforward_norm_weight = w.pre_feedforward_norm
        layer.post_feedforward_norm_weight = w.post_feedforward_norm
        layer.next_input_norm_weight = next_w
        layer.has_pre_normalized_input = has_pre_norm
        layer.fuse_input_residual = False
        layer.defer_post_mlp_add = False
        layer.input_norm = (
            None
            if has_pre_norm
            else (lambda x: sandwich_mod._rms_norm_ref(x, w.input_norm, eps=1e-6, zero_centered=True))
        )
        layer.post_feedforward_norm = None
        return layer

    l0 = _build_cpu_layer(w0, next_w=w1.input_norm, has_pre_norm=False)
    l1 = _build_cpu_layer(w1, next_w=None, has_pre_norm=True)

    x = torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=gen)
    h0, next_in = l0(x, None)
    assert next_in is not None
    h1, pending = l1(h0, next_in)
    assert pending is None

    # Compare against unfused canonical sequence (including intermediate hidden h0 for target-layer capture).
    def _ref_norm(t, w):
        return sandwich_mod._rms_norm_ref(t, w, eps=1e-6, zero_centered=True)

    def _ref_layer(h, w):
        a = _ref_norm(h, w.input_norm) @ attn_proj
        h = h + _ref_norm(a, w.post_attention_norm)
        m = _ref_norm(h, w.pre_feedforward_norm) @ mlp_proj
        return h + _ref_norm(m, w.post_feedforward_norm)

    ref_h0 = _ref_layer(x, w0)
    ref_h1 = _ref_layer(ref_h0, w1)
    assert torch.equal(h0, ref_h0)
    assert torch.equal(h1, ref_h1)

    with pytest.raises(ValueError, match="incoming normalized activations"):
        l1(h0, None)
    with pytest.raises(ValueError, match="mutually exclusive"):
        PreparedDecoderLayer(
            w0, None, _StubAttn(), _StubMLP(),  # type: ignore[arg-type]
            rms_norm_eps=1e-6, post_norm_eps=1e-6,
            fuse_input_residual=True, has_pre_normalized_input=True,
            session=None, name="bad.a",
        )
    with pytest.raises(ValueError, match="mutually exclusive"):
        PreparedDecoderLayer(
            w0, None, _StubAttn(), _StubMLP(),  # type: ignore[arg-type]
            rms_norm_eps=1e-6, post_norm_eps=1e-6,
            defer_post_mlp_add=True, next_input_norm_weight=w1.input_norm,
            session=None, name="bad.b",
        )


@pytest.mark.skipif(not _CUDA_ENABLED, reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1")
@pytest.mark.parametrize("zero_centered", [True, False])
@pytest.mark.parametrize("rows,hidden", [(1, 6656), (16, 6656), (64, 6656), (257, 6656), (32, 256)])
def test_sandwich_rms_norm_cuda_parity_and_cudagraph(zero_centered: bool, rows: int, hidden: int):
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device).manual_seed(101 + rows + int(zero_centered))
    branch = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device, generator=gen)
    residual = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device, generator=gen)
    post_w = torch.randn((hidden,), dtype=torch.bfloat16, device=device, generator=gen) * 0.1
    next_w = torch.randn((hidden,), dtype=torch.bfloat16, device=device, generator=gen) * 0.1

    exp_res, exp_next = sandwich_rms_norm_reference(
        branch, residual, post_w, next_w, post_eps=1e-6, pre_eps=1e-6, zero_centered=zero_centered
    )
    exp_add = post_rms_norm_residual_add_reference(
        branch, residual, post_w, eps=1e-6, zero_centered=zero_centered
    )

    @torch.compile(fullgraph=True)
    def run_compiled(b, r, pw, nw):
        r1, n1 = sandwich_rms_norm(b, r, pw, nw, post_eps=1e-6, pre_eps=1e-6, zero_centered=zero_centered)
        r2 = post_rms_norm_residual_add(b, r, pw, eps=1e-6, zero_centered=zero_centered)
        return r1, n1, r2

    try:
        got_res, got_next, got_add = run_compiled(branch, residual, post_w, next_w)
        torch.testing.assert_close(got_res, exp_res, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(got_next, exp_next, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(got_add, exp_add, rtol=1e-2, atol=1e-2)

        cap_stream = torch.cuda.Stream(device=device)
        torch.cuda.synchronize(device)
        with torch.cuda.stream(cap_stream):
            _ = run_compiled(branch, residual, post_w, next_w)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=cap_stream):
                g_res, g_next, g_add = run_compiled(branch, residual, post_w, next_w)
        cap_stream.synchronize()

        g_res.fill_(float("nan"))
        g_next.fill_(float("nan"))
        g_add.fill_(float("nan"))
        with torch.cuda.stream(cap_stream):
            graph.replay()
        cap_stream.synchronize()

        assert torch.equal(g_res, got_res)
        assert torch.equal(g_next, got_next)
        assert torch.equal(g_add, got_add)
    finally:
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()


@pytest.mark.skipif(not _CUDA_ENABLED, reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1")
def test_sandwich_rms_norm_cuda_sass_evict_first_and_zero_spill():
    cuobjdump = shutil.which("cuobjdump")
    if cuobjdump is None:
        pytest.skip("cuobjdump not found in PATH")
    major, minor = torch.cuda.get_device_capability()
    if major != 12:
        pytest.skip(f"SM12x SASS check requires compute capability 12.x, got {major}.{minor}")

    target = GPUTarget("cuda", major * 10 + minor, 32)
    block, num_warps = _select_block_and_warps(6656)
    sig = {
        "branch_ptr": "*bf16",
        "residual_ptr": "*bf16",
        "post_weight_ptr": "*bf16",
        "next_weight_ptr": "*bf16",
        "residual_out_ptr": "*bf16",
        "next_input_ptr": "*bf16",
        "branch_stride": "i32",
        "residual_stride": "i32",
        "residual_out_stride": "i32",
        "next_input_stride": "i32",
    }
    compiled = triton_compile(
        ASTSource(
            fn=_sandwich_rms_norm_kernel,
            signature=sig,
            constexprs={"hidden_size": 6656, "post_eps": 1e-6, "pre_eps": 1e-6, "ZERO_CENTERED": True, "BLOCK": block},
            attrs=_div16_attrs(sig),
        ),
        target=target,
        options={"num_warps": num_warps, "enable_fp_fusion": False},
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        cubin = pathlib.Path(tmpdir) / "sandwich.cubin"
        cubin.write_bytes(compiled.asm["cubin"])
        out = subprocess.run(
            [cuobjdump, "--dump-resource-usage", "--dump-sass", str(cubin)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        stack = re.search(r"STACK:(\d+)", out)
        assert stack is not None and int(stack.group(1)) == 0, f"stack spill detected: {out[:400]}"
        assert re.search(r"\bLDG\.E(?:\.[A-Z0-9]+)*\.EF\b", out), "missing LDG.*.EF in SASS"
        assert not re.search(r"\bSTG\.E(?:\.[A-Z0-9]+)*\.EF\b", out), "unexpected STG.*.EF on live output"


@pytest.mark.skipif(not _CUDA_ENABLED, reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1")
def test_muse_glimmer_decoder_layer_interlayer_sandwich_and_steering_cuda():
    from b12x.preparation import PreparationSession

    from hyperflare_recipes.recipes.muse_glimmer.decoder import PreparedDecoderLayer
    from hyperflare_recipes.recipes.muse_glimmer.model import norm as canonical_norm

    device = torch.device("cuda", torch.cuda.current_device())
    tokens, hidden = 16, 6656
    eps, post_eps = 1e-6, 1e-6
    gen = torch.Generator(device=device).manual_seed(313)

    def rand_w():
        return (torch.randn((hidden,), dtype=torch.bfloat16, device=device, generator=gen) * 0.1).contiguous()

    weights = [
        SimpleNamespace(
            input_norm=rand_w(),
            post_attention_norm=rand_w(),
            pre_feedforward_norm=rand_w(),
            post_feedforward_norm=rand_w(),
        )
        for _ in range(3)
    ]
    attn_scale = (0.75 + 0.25 * torch.randn((hidden,), dtype=torch.bfloat16, device=device, generator=gen)).contiguous()
    mlp_scale = (0.75 + 0.25 * torch.randn((hidden,), dtype=torch.bfloat16, device=device, generator=gen)).contiguous()
    steer_delta = (torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.05).contiguous()

    class _ChannelAttn:
        def __call__(self, x):
            return x * attn_scale, None

    class _ChannelMLP:
        def __call__(self, x):
            return x * mlp_scale

    scratch = SimpleNamespace(
        embedding=torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device),
        normalized=torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device),
        attention=SimpleNamespace(output=torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)),
        mlp_output=torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device),
    )

    # Layer 0 -> Layer 1 fuses inter-layer sandwich; Layer 1 is steered (no fusion into Layer 2); Layer 2 is final.
    try:
        with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
            l0 = PreparedDecoderLayer(
                weights[0], scratch, _ChannelAttn(), _ChannelMLP(),
                rms_norm_eps=eps, post_norm_eps=post_eps,
                next_input_norm_weight=weights[1].input_norm, has_pre_normalized_input=False,
                session=session, name="test.l0",
            )
            l1 = PreparedDecoderLayer(
                weights[1], scratch, _ChannelAttn(), _ChannelMLP(),
                rms_norm_eps=eps, post_norm_eps=post_eps,
                next_input_norm_weight=None, has_pre_normalized_input=True,
                session=session, name="test.l1",
            )
            l2 = PreparedDecoderLayer(
                weights[2], scratch, _ChannelAttn(), _ChannelMLP(),
                rms_norm_eps=eps, post_norm_eps=post_eps,
                next_input_norm_weight=None, has_pre_normalized_input=False,
                session=session, name="test.l2",
            )
            assert l0.input_norm is not None and l1.input_norm is None and l2.input_norm is not None

            x = (torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.5).contiguous()

            @torch.compile(fullgraph=True)
            def run_stack(inp, delta):
                h0, next_in = l0(inp, None)
                h1, pending1 = l1(h0, next_in)
                assert pending1 is None
                h1_steered = h1 + delta
                h2, pending2 = l2(h1_steered, None)
                assert pending2 is None
                return h0, h2

            got_h0, got_h2 = run_stack(x, steer_delta)
            cap_stream = torch.cuda.Stream(device=device)
            torch.cuda.synchronize(device)
            with torch.cuda.stream(cap_stream):
                _ = run_stack(x, steer_delta)
                graph = torch.cuda.CUDAGraph()
                with session.capture(), torch.cuda.graph(graph, stream=cap_stream):
                    g_h0, g_h2 = run_stack(x, steer_delta)
            cap_stream.synchronize()
            g_h0.fill_(float("nan"))
            g_h2.fill_(float("nan"))
            with torch.cuda.stream(cap_stream):
                graph.replay()
            cap_stream.synchronize()
            assert torch.equal(g_h0, got_h0)
            assert torch.equal(g_h2, got_h2)
    finally:
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()

    def ref_layer(h, w):
        res = h
        a = canonical_norm("centered", w.input_norm, eps=eps)(h) * attn_scale
        h = res + canonical_norm("centered", w.post_attention_norm, eps=post_eps)(a)
        res = h
        m = canonical_norm("centered", w.pre_feedforward_norm, eps=eps)(h) * mlp_scale
        return res + canonical_norm("centered", w.post_feedforward_norm, eps=post_eps)(m)

    ref_h0 = ref_layer(x, weights[0])
    ref_h1 = ref_layer(ref_h0, weights[1]) + steer_delta
    ref_h2 = ref_layer(ref_h1, weights[2])
    torch.testing.assert_close(got_h0, ref_h0, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(got_h2, ref_h2, rtol=1e-2, atol=1e-2)
