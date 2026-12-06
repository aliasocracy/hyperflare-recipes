# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity and CUDA-graph capture tests for SM120 PDL decode hyperconnection."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.hyperconnection_decode_pdl import (
    launch_decode_combine_mix_pdl,
    supports_decode_combine_mix_pdl,
    warmup_decode_combine_mix_pdl,
)
from hyperflare_recipes.recipes.qwen38.hyperconnection import (
    HyperconnectionScratch,
    PreparedHyperconnection,
    packed_down_projection,
)
from hyperflare_recipes.recipes.qwen38.moe import PreparedSharedExpert
from ignition.preparation.compilation import compile_forward
from ignition.preparation.tuning import RecordedPreparationSession

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="explicit CUDA assignment required",
)


def _requires_sm120():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if torch.cuda.get_device_capability(0)[0] < 12:
        pytest.skip("SM120+ required")


def _make_hc_module(
    hidden_size: int,
    lowrank: int,
    *,
    has_inject: bool,
    device: torch.device,
    seed: int,
) -> torch.nn.Module:
    g = torch.Generator(device=device).manual_seed(seed)
    residual_width = 4 * hidden_size
    mod = torch.nn.Module()
    mod.hc_count = 4
    mod.hidden_size = hidden_size
    mod.hc_norm = torch.nn.Module()
    mod.hc_norm.eps = 1e-6
    mod.hc_norm.weight = torch.nn.Parameter(
        torch.randn((residual_width,), dtype=torch.bfloat16, device=device, generator=g) * 0.1,
        requires_grad=False,
    )
    mod.input_mix_weight_down = torch.nn.Module()
    mod.input_mix_weight_down.weight = torch.nn.Parameter(
        torch.randn((lowrank, residual_width), dtype=torch.bfloat16, device=device, generator=g) * 0.05,
        requires_grad=False,
    )
    mod.input_mix_weight_up = torch.nn.Module()
    mod.input_mix_weight_up.weight = torch.nn.Parameter(
        torch.randn((residual_width, lowrank), dtype=torch.bfloat16, device=device, generator=g) * 0.05,
        requires_grad=False,
    )
    if has_inject:
        mod.block_inject_weight = torch.nn.Module()
        mod.block_inject_weight.weight = torch.nn.Parameter(
            torch.randn((4, residual_width), dtype=torch.bfloat16, device=device, generator=g) * 0.05,
            requires_grad=False,
        )
    else:
        mod.block_inject_weight = None
    packed_down_projection(mod)
    return mod


def _pytorch_reference(
    residual: torch.Tensor,
    block_out: torch.Tensor,
    injection: torch.Tensor,
    norm_gain: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    *,
    hidden_size: int,
    lowrank: int,
    has_next_injection: bool,
    fuse_mlp: bool,
    eps: float,
    shared_projected: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
):
    rows = residual.shape[0]
    k = 4 * hidden_size
    n_down = lowrank + (4 if has_next_injection else 0)
    if fuse_mlp:
        eff_block = PreparedSharedExpert.finish_runtime(shared_projected, shared_gate, block_out)
    else:
        eff_block = block_out
    scale = 2.0 * torch.sigmoid(injection.float() * 0.25)
    combined = (
        residual.view(rows, 4, hidden_size).float()
        + scale[:, :, None] * eff_block.float()[:, None, :]
    ).to(torch.bfloat16).view(rows, k)
    r4 = combined.view(rows, 4, hidden_size).float()
    inv_rms = torch.rsqrt((r4 * r4).mean(dim=-1, keepdim=True) + eps)
    normalized = (r4 * inv_rms * norm_gain.view(1, 4, hidden_size)).to(torch.bfloat16).view(rows, k)
    proj = (normalized.float() @ w_down[:n_down].float().T).to(torch.bfloat16)
    bn_in = (proj[:, :lowrank].float() * 0.25).to(torch.bfloat16)
    bottleneck = (bn_in.float() * torch.sigmoid(bn_in.float())).to(torch.bfloat16)
    next_inj = proj[:, lowrank:lowrank + 4] if has_next_injection else None
    up = (bottleneck.float() @ w_up.float().T).to(torch.bfloat16)
    gate = torch.sigmoid(up.float()).to(torch.bfloat16)
    out = (
        (gate.view(rows, 4, hidden_size).float() * normalized.view(rows, 4, hidden_size).float())
        .to(torch.bfloat16)
        .float()
        .sum(dim=1)
        * 0.25
    ).to(torch.bfloat16)
    return combined, out, next_inj


@pytest.mark.parametrize("hidden_size,lowrank", [(2560, 320), (2048, 256)])
@pytest.mark.parametrize("tokens", [1, 2, 4, 6, 8, 12, 16, 24, 32])
@pytest.mark.parametrize("fuse_mlp", [False, True])
@pytest.mark.parametrize("has_next_injection", [True, False])
@torch.inference_mode()
def test_decode_combine_mix_pdl_parity(hidden_size, lowrank, tokens, fuse_mlp, has_next_injection):
    _requires_sm120()
    device = torch.device("cuda", 0)
    k = 4 * hidden_size
    g = torch.Generator(device=device).manual_seed(tokens * 97 + hidden_size + int(fuse_mlp) * 7)
    residual = torch.randn((tokens, k), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    block_out = torch.randn((tokens, hidden_size), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    sp = torch.randn((tokens, hidden_size), dtype=torch.bfloat16, device=device, generator=g) * 0.5 if fuse_mlp else None
    sg = torch.randn((tokens, 1), dtype=torch.bfloat16, device=device, generator=g) * 0.5 if fuse_mlp else None
    inj = torch.randn((tokens, 4), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    gain = (1.0 + torch.randn((k,), dtype=torch.float32, device=device, generator=g) * 0.1).contiguous()
    n_down = lowrank + (4 if has_next_injection else 0)
    w_down_rows = ((n_down + 15) // 16 * 16) if has_next_injection else lowrank
    w_down = torch.randn((w_down_rows, k), dtype=torch.bfloat16, device=device, generator=g) * 0.05
    w_up = torch.randn((k, lowrank), dtype=torch.bfloat16, device=device, generator=g) * 0.05

    assert supports_decode_combine_mix_pdl(
        tokens, tokens, hidden_size, lowrank, w_down, w_up, device,
        has_next_injection=has_next_injection,
    )
    spec = warmup_decode_combine_mix_pdl(
        tokens=tokens, hidden_size=hidden_size, lowrank=lowrank,
        has_next_injection=has_next_injection, fuse_mlp=fuse_mlp, eps=1e-6, device=device,
    )
    comb, out, next_inj = launch_decode_combine_mix_pdl(
        residual, block_out, inj, gain, w_down, w_up,
        spec=spec, shared_projected=sp, shared_gate=sg,
    )
    ref_comb, ref_out, ref_next_inj = _pytorch_reference(
        residual, block_out, inj, gain, w_down, w_up,
        hidden_size=hidden_size, lowrank=lowrank,
        has_next_injection=has_next_injection, fuse_mlp=fuse_mlp, eps=1e-6,
        shared_projected=sp, shared_gate=sg,
    )
    torch.testing.assert_close(comb, ref_comb, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(out, ref_out, rtol=2e-2, atol=2e-2)
    if has_next_injection:
        assert next_inj is not None
        torch.testing.assert_close(next_inj, ref_next_inj, rtol=2e-2, atol=2e-2)
    else:
        assert next_inj is None


@pytest.mark.parametrize("tokens", [1, 6, 12, 24])
@pytest.mark.parametrize("fuse_mlp", [False, True])
@pytest.mark.parametrize("has_next_injection", [True, False])
@torch.inference_mode()
def test_prepared_hyperconnection_decode_pdl_matches_unfused_and_captures_graph(
    tokens, fuse_mlp, has_next_injection
):
    _requires_sm120()
    device = torch.device("cuda", 0)
    first_mod = _make_hc_module(2560, 320, has_inject=True, device=device, seed=101)
    second_mod = _make_hc_module(2560, 320, has_inject=has_next_injection, device=device, seed=202)

    g = torch.Generator(device=device).manual_seed(303 + tokens)
    residual = torch.randn((tokens, 10240), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    routed = torch.randn((tokens, 2560), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    shared = torch.randn((tokens, 2560), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    sgate = torch.randn((tokens, 1), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    injection = torch.randn((tokens, 4), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    block = PreparedSharedExpert.finish_runtime(shared, sgate, routed) if fuse_mlp else routed

    with RecordedPreparationSession(
        device=device,
        checkpoint=f"test-hc-pdl-{tokens}-{int(fuse_mlp)}-{int(has_next_injection)}",
        workload_schema="test-hc-pdl",
        numerical_policy="bf16",
        autotune_effort="off",
    ) as session:
        scratch = HyperconnectionScratch.allocate(tokens, device)
        priming = torch.zeros_like(scratch.normalized)

        ref_first = PreparedHyperconnection(
            first_mod, scratch, priming_state=priming, session=session, name="ref_first",
        )
        ref_second = PreparedHyperconnection(
            second_mod, scratch, priming_state=priming, session=session, name="ref_second",
        )
        ref_first.prepare_combine_norm(
            ref_second, priming_state=priming, session=session, name="ref_cn",
            fuse_mlp=False, allow_triton_combine_norm=False, allow_combine_mix=False,
        )
        assert not ref_first.has_combine_mix and not ref_first.has_combine_mix_mlp

        first = PreparedHyperconnection(
            first_mod, scratch, priming_state=priming, session=session, name="first",
        )
        second = PreparedHyperconnection(
            second_mod, scratch, priming_state=priming, session=session, name="second",
        )
        first.prepare_combine_norm(
            second, priming_state=priming, session=session, name="cn",
            fuse_mlp=fuse_mlp, allow_triton_combine_norm=False, allow_combine_mix=True,
        )
        assert "combine_norm" not in first.plans
        assert first.has_combine_mix_mlp is fuse_mlp
        assert first.has_combine_mix is (not fuse_mlp)

        for hc_op in (ref_first, ref_second, first, second):
            hc_op.functional(session=session)
        session.tune(show_progress=False)

        ref_c, ref_n = ref_first.combine_norm_runtime(residual, block, injection)
        ref_m, ref_ni = ref_second.mix_runtime(ref_c, ref_n)

        out_c = torch.empty_like(residual)
        out_m = torch.empty((tokens, 2560), dtype=torch.bfloat16, device=device)
        out_i = torch.empty((tokens, 4), dtype=torch.bfloat16, device=device) if has_next_injection else None

        def forward():
            if fuse_mlp:
                c, m, ni = first.combine_mix_mlp_runtime(residual, routed, shared, sgate, injection)
            else:
                c, m, ni = first.combine_mix_runtime(residual, block, injection)
            out_c.copy_(c)
            out_m.copy_(m)
            if ni is not None:
                out_i.copy_(ni)

        compiled = compile_forward(forward)
        compiled()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            compiled()
        before = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == before

        torch.testing.assert_close(out_c, ref_c, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(out_m, ref_m, rtol=2e-2, atol=2e-2)
        if has_next_injection:
            torch.testing.assert_close(out_i, ref_ni, rtol=2e-2, atol=2e-2)
        graph.reset()
