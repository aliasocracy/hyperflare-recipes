# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA tests for the bounded proposal vocabulary correction GEMV."""

from __future__ import annotations

import os

import pytest
import torch
from flashinfer.experimental.b12x.gemm import bf16_gemv

from hyperflare_recipes.components.decode_gemv import (
    _decode_gemv,
    decode_gemv_grid,
    decode_gemv_options,
    decode_gemv_supported,
)
from hyperflare_recipes.components.linear import UnquantizedProjection
from ignition.preparation.triton import launch_triton, prepare_triton
from ignition.preparation.tuning import RecordedPreparationSession

needs_cuda = pytest.mark.skipif(
    not (os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA GPU",
)
pytestmark = needs_cuda

# BF16 has 7 explicit fraction bits (8 bits of significand precision): 1 ULP is
# 2**-7 and round-to-nearest error is at most 2**-8.
BF16_RTOL = 2**-8


def _is_sm120() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability(0) == (12, 0)


def _tensors(rows: int, inner: int, columns: int, *, with_bias: bool = True, seed: int = 7):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    source = (torch.randn((rows, inner), generator=gen, device="cuda", dtype=torch.bfloat16) / 4).contiguous()
    weight = (torch.randn((columns, inner), generator=gen, device="cuda", dtype=torch.bfloat16) / 8).contiguous()
    output = torch.empty((rows, columns), device="cuda", dtype=torch.bfloat16)
    bias = (torch.randn((columns,), generator=gen, device="cuda", dtype=torch.bfloat16) / 4).contiguous() if with_bias else None
    return source, weight, output, bias


def test_supported_bounds_only_match_sm120_single_row_short_inner_biased_vocab():
    if not _is_sm120():
        pytest.skip("route is SM120-only")
    assert decode_gemv_supported(*_tensors(1, 256, 201024, with_bias=True))
    assert decode_gemv_supported(*_tensors(1, 512, 16384, with_bias=True))
    # Unbiased, multi-row, large-K, and narrow-output projections stay on b12x.
    assert not decode_gemv_supported(*_tensors(1, 256, 201024, with_bias=False))
    assert not decode_gemv_supported(*_tensors(2, 256, 201024, with_bias=True))
    assert not decode_gemv_supported(*_tensors(1, 2304, 201024, with_bias=True))
    assert not decode_gemv_supported(*_tensors(1, 256, 4096, with_bias=True))
    assert not decode_gemv_supported(*_tensors(1, 128, 201024, with_bias=True))


def test_supported_rejects_bad_bias_and_non_contiguous():
    if not _is_sm120():
        pytest.skip("route is SM120-only")
    source, weight, output, bias = _tensors(1, 256, 16384, with_bias=True)
    assert not decode_gemv_supported(source, weight, output, bias.float())
    assert not decode_gemv_supported(source, weight, output, bias[:-1])
    assert not decode_gemv_supported(source, weight, output, bias[::2])
    assert not decode_gemv_supported(source, weight.t().contiguous().t(), output, bias)


@pytest.mark.parametrize("columns", [16480, 201024])
def test_kernel_matches_float64_and_b12x_plan(columns):
    if not _is_sm120():
        pytest.skip("route is SM120-only")
    source, weight, output, bias = _tensors(1, 256, columns, with_bias=True, seed=19)
    grid = decode_gemv_grid(columns)
    options = decode_gemv_options(1, 256, columns, bias)
    compiled = prepare_triton(_decode_gemv, (source, weight, output, bias), grid, **options).compiled
    launch_triton(_decode_gemv, compiled, (source, weight, output, bias), grid, **options)

    exact = source.double() @ weight.double().t() + bias.double()
    atol = BF16_RTOL * exact.abs().max().item()
    assert (output.double() - exact).abs().max().item() <= atol

    ref_out = torch.empty_like(output)
    query = bf16_gemv.query_from_call(source, weight, out=ref_out, bias=bias)
    plan = bf16_gemv.plan(query)
    bf16_gemv.mm(source, weight, out=ref_out, plan=plan, bias=bias)
    assert (output.float() - ref_out.float()).abs().max().item() <= atol


def test_bias_is_added_in_fp32_before_bf16_rounding():
    """Verify FP32 bias addition precedes BF16 rounding on a rounding boundary."""
    if not _is_sm120():
        pytest.skip("route is SM120-only")
    columns = 16384
    # Dot product = 1.0 + 3 * 2**-9 = 1.005859375 (rounds to 1.0078125 in BF16 if
    # truncated before bias, or with bias = -2**-9 gives 1.0 + 2**-8 -> 1.0078125 vs
    # 1.00390625 -> 1.0). Specifically:
    # sum = 1.0 + 3 * 2**-9 = 1.005859375; bias = -2 * 2**-9 = -0.00390625
    # FP32(sum + bias) = 1.0 + 2**-9 -> rounds to even = 1.0
    # BF16(sum) + bias = 1.0078125 - 0.00390625 = 1.00390625 -> rounds to even = 1.0
    # Choose sum = 1.0 + 3 * 2**-9, bias = 2**-9:
    # FP32(sum + bias) = 1.0 + 4 * 2**-9 = 1.0078125 (exact BF16)
    # Better: sum = 1.0 + 2**-8 + 2**-9 = 1.005859375; BF16(sum) = 1.0078125
    # With bias = -2**-8 = -0.00390625:
    #   FP32(sum + bias) = 1.0 + 2**-9 -> BF16 rounds-to-even -> 1.0
    #   BF16(BF16(sum) + bias) = BF16(1.0078125 - 0.00390625) = BF16(1.00390625) -> 1.0
    # Use 1.0 + 2**-8 (= 1.00390625, exact midpoint between 1.0 and 1.0078125):
    #   sum = 1.0 + 3 * 2**-9 (rounds UP to 1.0078125); bias = -2**-8 - 2**-9:
    #   sum = 1.0 + 0.00390625 (from 2 terms) + 0.001953125 (from 1 term) = 1.005859375
    #   bias = -0.00390625 -> sum + bias = 1.001953125 -> BF16 = 1.0
    #   If sum rounded to BF16 first (1.0078125) then + bias (-0.00390625) = 1.00390625 -> 1.0 (tie)
    # Use 1.0 + 2**-7 (= 1.0078125, odd mantissa!):
    #   sum = 1.0078125 + 3 * 2**-9 = 1.013671875 -> BF16(sum) = 1.015625
    #   bias = -2**-8 = -0.00390625
    #   FP32(sum + bias) = 1.009765625 -> BF16 = 1.0078125
    #   BF16(BF16(sum) + bias) = BF16(1.015625 - 0.00390625) = BF16(1.01171875, tie to even!) = 1.015625
    source = torch.zeros((1, 256), device="cuda", dtype=torch.bfloat16)
    weight = torch.zeros((columns, 256), device="cuda", dtype=torch.bfloat16)
    source[0, 0] = 1.0078125
    weight[:, 0] = 1.0
    source[0, 1] = 2**-9
    weight[:, 1] = 3.0
    bias = torch.full((columns,), -(2**-8), device="cuda", dtype=torch.bfloat16)
    output = torch.empty((1, columns), device="cuda", dtype=torch.bfloat16)

    grid = decode_gemv_grid(columns)
    options = decode_gemv_options(1, 256, columns, bias)
    compiled = prepare_triton(_decode_gemv, (source, weight, output, bias), grid, **options).compiled
    launch_triton(_decode_gemv, compiled, (source, weight, output, bias), grid, **options)

    expected_fp32_bias = torch.tensor(1.0078125, device="cuda", dtype=torch.bfloat16)
    assert torch.equal(output[0, :64], expected_fp32_bias.expand(64))


def test_prepared_functional_projection_replays_and_validates_inputs():
    if not _is_sm120():
        pytest.skip("route is SM120-only")
    source, weight, output, bias = _tensors(1, 256, 201024, with_bias=True, seed=31)
    with RecordedPreparationSession(device=source.device, checkpoint="synthetic-decode-gemv",
            workload_schema="decode", numerical_policy="bf16", autotune_effort="off") as session:
        proj = UnquantizedProjection(source, weight, output, session=session, name="vocab_corr", bias=bias)
        assert proj.fused
        proj.functional(session=session)
        # Validate call-time guards against wrong shape / non-contiguous inputs.
        with pytest.raises(ValueError, match="decode_gemv expected"):
            proj(torch.zeros((2, 256), device="cuda", dtype=torch.bfloat16))
        with pytest.raises(ValueError, match="decode_gemv expected"):
            proj(source, weight=torch.zeros((16384, 256), device="cuda", dtype=torch.bfloat16))
        direct = proj(source).clone()

        captured_out = torch.empty_like(direct)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            proj(source, captured_out)
        graph.replay()
        assert torch.equal(captured_out, direct)


class _FusedForward:
    def __init__(self, projection, x):
        self.projection = projection
        self.x = x

    def __call__(self):
        return self.projection(self.x)


def test_fused_projection_pickles_and_compiles_with_aot_forward(tmp_path):
    """Verify __getstate__ strips _program, eager restores it, and aot_forward serializes guards."""
    import pickle

    from ignition.preparation.aot import aot_forward

    if not _is_sm120():
        pytest.skip("route is SM120-only")
    source, weight, output, bias = _tensors(1, 256, 16384, with_bias=True, seed=41)
    with RecordedPreparationSession(device=source.device, checkpoint="synthetic-decode-gemv-aot",
            workload_schema="decode", numerical_policy="bf16", autotune_effort="off") as session:
        proj = UnquantizedProjection(source, weight, output, session=session, name="vocab_corr", bias=bias)
        assert proj.fused
        direct = proj(source).clone()

        # Pickle round-trip strips _program; eager call lazily restores it.
        restored = pickle.loads(pickle.dumps(proj))
        assert "_program" not in restored.__dict__
        assert torch.equal(restored(source), direct)
        assert restored._program is not None

        # AOT forward compilation + guard serialization succeeds with no CompiledKernel in guards.
        artifact = aot_forward(_FusedForward(proj, source), options={"compile_threads": 1})
        cache_path = tmp_path / "fused_decode_gemv.bin"
        artifact.save_compiled_function(str(cache_path))
        assert cache_path.stat().st_size > 0

