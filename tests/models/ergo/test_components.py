# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Component tests for per-expert route finalization and ungated MXFP8 expert loading."""

import inspect
import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.route_finalizer import PreparedPerExpertRouteFinalizer
from hyperflare_recipes.components.weights import DirectWeightLoader


def _per_expert_route_finalizer_reference(routes, scales, weights, ids, valid_tokens, *, eps):
    tokens, top_k, hidden = routes.shape
    num_experts = scales.shape[0]
    valid = max(0, min(tokens, int(valid_tokens.item())))
    acc = torch.zeros((tokens, hidden), dtype=torch.float32, device=routes.device)
    for token in range(valid):
        for slot in range(top_k):
            expert = int(ids[token, slot].item())
            if 0 <= expert < num_experts:
                x = routes[token, slot].float()
                rstd = torch.rsqrt((x * x).sum() / hidden + eps)
                normed = (x * rstd * scales[expert]).to(torch.bfloat16).float()
                acc[token] += normed * weights[token, slot]
    return acc.to(torch.bfloat16)


def _cpu_route_operands(tokens=4, top_k=3, hidden=64, num_experts=6):
    routes = torch.zeros((tokens, top_k, hidden), dtype=torch.bfloat16)
    scales = torch.ones((num_experts, hidden), dtype=torch.float32)
    weights = torch.ones((tokens, top_k), dtype=torch.float32)
    ids = torch.zeros((tokens, top_k), dtype=torch.int32)
    valid_tokens = torch.tensor([tokens], dtype=torch.int32)
    output = torch.empty((tokens, hidden), dtype=torch.bfloat16)
    return routes, scales, weights, ids, valid_tokens, output


@pytest.mark.parametrize(
    "case",
    [
        "routes_ndim",
        "routes_dtype",
        "scales_dtype",
        "scales_hidden",
        "scales_experts",
        "weights_dtype",
        "weights_shape",
        "ids_dtype",
        "ids_shape",
        "valid_tokens_dtype",
        "valid_tokens_numel",
        "output_dtype",
        "output_shape",
        "routes_noncontiguous",
        "scales_noncontiguous",
        "output_noncontiguous",
        "eps_zero",
        "eps_negative",
        "eps_nan",
        "eps_inf",
        "eps_bool",
        "num_experts_zero",
        "num_experts_float",
        "device_mismatch",
    ],
)
def test_per_expert_route_finalizer_rejects_invalid_inputs(case):
    routes, scales, weights, ids, valid_tokens, output = _cpu_route_operands()
    eps = 1e-12
    num_experts = scales.shape[0]

    if case == "routes_ndim":
        routes = routes[0]
    elif case == "routes_dtype":
        routes = routes.float()
    elif case == "scales_dtype":
        scales = scales.bfloat16()
    elif case == "scales_hidden":
        scales = torch.ones((num_experts, routes.shape[2] + 1), dtype=torch.float32)
    elif case == "scales_experts":
        num_experts = scales.shape[0] + 1
    elif case == "weights_dtype":
        weights = weights.bfloat16()
    elif case == "weights_shape":
        weights = torch.ones((routes.shape[0], routes.shape[1] + 1), dtype=torch.float32)
    elif case == "ids_dtype":
        ids = ids.long()
    elif case == "ids_shape":
        ids = torch.zeros((routes.shape[0], routes.shape[1] + 1), dtype=torch.int32)
    elif case == "valid_tokens_dtype":
        valid_tokens = valid_tokens.long()
    elif case == "valid_tokens_numel":
        valid_tokens = torch.tensor([1, 2], dtype=torch.int32)
    elif case == "output_dtype":
        output = output.float()
    elif case == "output_shape":
        output = torch.empty((routes.shape[0], routes.shape[2] + 1), dtype=torch.bfloat16)
    elif case == "routes_noncontiguous":
        routes = routes.transpose(0, 1).contiguous().transpose(0, 1)
    elif case == "scales_noncontiguous":
        scales = scales.t().contiguous().t()
    elif case == "output_noncontiguous":
        output = output.t().contiguous().t()
    elif case == "eps_zero":
        eps = 0.0
    elif case == "eps_negative":
        eps = -1e-12
    elif case == "eps_nan":
        eps = float("nan")
    elif case == "eps_inf":
        eps = float("inf")
    elif case == "eps_bool":
        eps = True
    elif case == "num_experts_zero":
        num_experts = 0
    elif case == "num_experts_float":
        num_experts = 6.0
    elif case == "device_mismatch":
        scales = torch.empty_like(scales, device="meta")

    with pytest.raises(ValueError):
        PreparedPerExpertRouteFinalizer(
            routes,
            scales,
            weights,
            ids,
            valid_tokens,
            output,
            eps=eps,
            num_experts=num_experts,
        )


def test_per_expert_route_finalizer_numeric_registration_and_functional_lifecycle(monkeypatch):
    import hyperflare_recipes.components.route_finalizer as route_finalizer

    recorded = []
    launches = []
    bound_calls = []

    class FakePreparedTriton:
        def __init__(self, kernel, args, grid, options):
            self.kernel = kernel
            self.compiled = object()
            self.args = tuple(args)
            self.grid = grid
            self.options = options

        def __call__(self):
            bound_calls.append(self.args)

    def fake_prepare_triton(kernel, args, grid, **options):
        return FakePreparedTriton(kernel, args, grid, options)

    def fake_launch_triton(kernel, compiled, args, grid, **options):
        launches.append((kernel, compiled, args, grid, options))

    monkeypatch.setattr(route_finalizer, "record_numeric_tensor", recorded.append)
    monkeypatch.setattr(route_finalizer, "prepare_triton", fake_prepare_triton)
    monkeypatch.setattr(route_finalizer, "launch_triton", fake_launch_triton)

    routes, scales, weights, ids, valid_tokens, output = _cpu_route_operands(
        tokens=5, top_k=3, hidden=96, num_experts=7
    )
    finalizer = PreparedPerExpertRouteFinalizer(
        routes, scales, weights, ids, valid_tokens, output, eps=1e-12
    )

    assert recorded == [scales]
    assert finalizer.kernel.grid == (5, 1, 1)
    assert finalizer.kernel.options == {"num_warps": 8, "enable_fp_fusion": False}
    assert finalizer.kernel.args[6:] == (96, 3, 7, 1e-12, 128)

    assert finalizer() is output
    assert len(bound_calls) == 1

    assert finalizer.functional() is finalizer
    assert finalizer.output is None
    assert finalizer.kernel.args[:6] == (None, scales, None, None, None, None)

    with pytest.raises(ValueError, match="functional per-expert route finalizer"):
        finalizer()
    with pytest.raises(TypeError):
        finalizer(routes)

    r2, _, w2, i2, v2, _ = _cpu_route_operands(tokens=5, top_k=3, hidden=96, num_experts=7)
    out_run = finalizer.run(r2, w2, i2, v2)
    out_call = finalizer(r2, w2, i2, v2)
    assert out_run.shape == (5, 96) and out_run.dtype == torch.bfloat16
    assert out_call.shape == (5, 96) and out_call.dtype == torch.bfloat16
    assert len(launches) == 2
    for launch_out, (_, _, launch_args, grid, options) in zip((out_run, out_call), launches, strict=True):
        assert launch_args[:6] == (r2, scales, w2, i2, v2, launch_out)
        assert grid == (5, 1, 1)
        assert options == {"num_warps": 8, "enable_fp_fusion": False}


def test_load_mxfp8_experts_signature_defaults():
    params = inspect.signature(DirectWeightLoader.load_mxfp8_experts).parameters
    assert params["intermediate_range"].default is None
    assert params["swiglu_limit"].default is None
    assert params["activation"].default == "silu"
    assert params["projection_names"].default == ("up_proj", "gate_proj", "down_proj")
    assert params["scale_name"].default == "weight_scale"
    assert params["weight_name"].default == "weight"


def test_load_mxfp8_experts_rejects_mismatched_projection_names(monkeypatch):
    from hyperflare_recipes.components import sm103

    loader = DirectWeightLoader(SimpleNamespace(), "cpu")
    loader._session = object()
    monkeypatch.setattr(sm103, "is_sm103", lambda device: False)

    with pytest.raises(ValueError, match="two projection names"):
        loader.load_mxfp8_experts(
            ("experts.0",),
            hidden_size=128,
            intermediate_size=64,
            activation="relu2",
        )

    with pytest.raises(ValueError, match="three projection names"):
        loader.load_mxfp8_experts(
            ("experts.0",),
            hidden_size=128,
            intermediate_size=64,
            activation="silu",
            projection_names=("up_proj", "down_proj"),
        )


def test_load_mxfp8_experts_ungated_relu2_layout_and_custom_names(monkeypatch):
    from b12x.moe import fused_moe as moe
    from hyperflare_recipes.components import sm103

    loader = DirectWeightLoader(SimpleNamespace(), "cpu")
    flushed = []
    loader._session = SimpleNamespace(flush=lambda: flushed.append(True))
    monkeypatch.setattr(sm103, "is_sm103", lambda device: False)
    monkeypatch.setattr(loader, "_copy", lambda destination, source: destination.copy_(source))

    captured = {}

    def fake_plan_weights(*, source, activation, geometry):
        captured["source"] = source
        captured["activation"] = activation
        captured["geometry"] = geometry
        return "fake-plan"

    def fake_prepare_weights(*, plan, weights, allocate):
        captured["plan"] = plan
        captured["weights"] = weights
        captured["allocate"] = allocate
        return weights

    monkeypatch.setattr(moe, "plan_weights", fake_plan_weights)
    monkeypatch.setattr(moe, "prepare_weights", fake_prepare_weights)

    hidden, inter = 128, 128
    first, last = 32, 96
    local = last - first
    loader._sources = {}
    for idx in range(2):
        up_w = torch.full((inter, hidden), float(idx + 1)).to(torch.float8_e4m3fn)
        up_s = torch.arange(inter * (hidden // 32), dtype=torch.uint8).reshape(inter, hidden // 32) + idx
        down_w = torch.full((hidden, inter), float(idx + 3)).to(torch.float8_e4m3fn)
        down_s = torch.arange(hidden * (inter // 32), dtype=torch.uint8).reshape(hidden, inter // 32) + 50 + idx
        loader._sources[f"experts.{idx}.fc1.fp8_weight"] = up_w
        loader._sources[f"experts.{idx}.fc1.scale_inv"] = up_s
        loader._sources[f"experts.{idx}.fc2.fp8_weight"] = down_w
        loader._sources[f"experts.{idx}.fc2.scale_inv"] = down_s

    prepared = loader.load_mxfp8_experts(
        ("experts.0", "experts.1"),
        hidden_size=hidden,
        intermediate_size=inter,
        intermediate_range=(first, last),
        activation="relu2",
        projection_names=("fc1", "fc2"),
        scale_name="scale_inv",
        weight_name="fp8_weight",
    )

    assert flushed == [True]
    assert captured["plan"] == "fake-plan"
    assert captured["activation"].nonlinearity == "relu2"
    assert captured["activation"].mode.value == "a8"
    assert captured["geometry"].num_experts == 2
    assert captured["geometry"].hidden_size == hidden
    assert captured["geometry"].intermediate_size == local
    assert prepared.w13.shape == (2, local, hidden)
    assert prepared.w13_block_scales.shape == (2, local, hidden // 32)
    assert prepared.w2.shape == (2, hidden, local)
    assert prepared.w2_block_scales.shape == (2, hidden, local // 32)
    for idx in range(2):
        assert torch.equal(
            prepared.w13[idx].view(torch.uint8),
            loader._sources[f"experts.{idx}.fc1.fp8_weight"][first:last].view(torch.uint8),
        )
        assert torch.equal(
            prepared.w13_block_scales[idx],
            loader._sources[f"experts.{idx}.fc1.scale_inv"][first:last],
        )
        assert torch.equal(
            prepared.w2[idx].view(torch.uint8),
            loader._sources[f"experts.{idx}.fc2.fp8_weight"][:, first:last].view(torch.uint8),
        )
        assert torch.equal(
            prepared.w2_block_scales[idx],
            loader._sources[f"experts.{idx}.fc2.scale_inv"][:, first // 32 : last // 32],
        )


def test_load_mxfp8_experts_default_gated_layout_preserved(monkeypatch):
    from b12x.moe import fused_moe as moe
    from hyperflare_recipes.components import sm103

    loader = DirectWeightLoader(SimpleNamespace(), "cpu")
    loader._session = SimpleNamespace(flush=lambda: None)
    monkeypatch.setattr(sm103, "is_sm103", lambda device: False)
    monkeypatch.setattr(loader, "_copy", lambda destination, source: destination.copy_(source))

    captured = {}
    monkeypatch.setattr(
        moe,
        "plan_weights",
        lambda *, source, activation, geometry: captured.update(activation=activation, geometry=geometry) or "plan",
    )
    monkeypatch.setattr(moe, "prepare_weights", lambda *, plan, weights, allocate: weights)

    hidden, inter = 64, 64
    loader._sources = {
        "e0.up_proj.weight": torch.full((inter, hidden), 1.0).to(torch.float8_e4m3fn),
        "e0.up_proj.weight_scale": torch.full((inter, hidden // 32), 11, dtype=torch.uint8),
        "e0.gate_proj.weight": torch.full((inter, hidden), 2.0).to(torch.float8_e4m3fn),
        "e0.gate_proj.weight_scale": torch.full((inter, hidden // 32), 22, dtype=torch.uint8),
        "e0.down_proj.weight": torch.full((hidden, inter), 3.0).to(torch.float8_e4m3fn),
        "e0.down_proj.weight_scale": torch.full((hidden, inter // 32), 33, dtype=torch.uint8),
    }

    prepared = loader.load_mxfp8_experts(("e0",), hidden_size=hidden, intermediate_size=inter)
    assert captured["activation"].nonlinearity == "silu"
    assert prepared.w13.shape == (1, 2 * inter, hidden)
    assert prepared.w13_block_scales.shape == (1, 2 * inter, hidden // 32)
    assert torch.equal(
        prepared.w13[0, :inter].view(torch.uint8),
        loader._sources["e0.up_proj.weight"].view(torch.uint8),
    )
    assert torch.equal(
        prepared.w13[0, inter:].view(torch.uint8),
        loader._sources["e0.gate_proj.weight"].view(torch.uint8),
    )
    assert torch.equal(prepared.w13_block_scales[0, :inter], loader._sources["e0.up_proj.weight_scale"])
    assert torch.equal(prepared.w13_block_scales[0, inter:], loader._sources["e0.gate_proj.weight_scale"])


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1 and an assigned CUDA_VISIBLE_DEVICES",
)
@pytest.mark.parametrize("tokens,valid", [(1, 1), (17, 13), (64, 49)])
def test_per_expert_route_finalizer_cuda_parity(tokens, valid):
    hidden = 8192
    top_k = 8
    num_experts = 16
    eps = 1e-12

    torch.manual_seed(2026 + tokens)
    routes = torch.randn((tokens, top_k, hidden), device="cuda", dtype=torch.bfloat16)
    scales = 1.0 + 0.25 * torch.randn((num_experts, hidden), device="cuda", dtype=torch.float32)
    weights = torch.softmax(torch.randn((tokens, top_k), device="cuda", dtype=torch.float32), dim=-1) * 2.5
    ids = torch.rand((tokens, num_experts), device="cuda").topk(top_k, dim=-1).indices.to(torch.int32)
    ids[0, -1] = -1
    if tokens > 1:
        ids[1, 0] = num_experts
    if valid < tokens:
        ids[valid:] = -1
        routes[valid:] = float("nan")
        weights[valid:] = float("nan")
    routes[0, -1] = float("nan")
    valid_tokens = torch.tensor([valid], device="cuda", dtype=torch.int32)
    output = torch.full((tokens, hidden), 7.0, device="cuda", dtype=torch.bfloat16)

    expected = _per_expert_route_finalizer_reference(routes, scales, weights, ids, valid_tokens, eps=eps)

    bound = PreparedPerExpertRouteFinalizer(
        routes, scales, weights, ids, valid_tokens, output, eps=eps, num_experts=num_experts
    )
    assert bound() is output
    assert torch.count_nonzero(output[valid:]) == 0
    error = (output.float() - expected.float()).abs()
    assert error.max().item() <= 0.015625
    assert error.norm().item() / expected.float().norm().clamp_min(1e-6).item() < 0.001

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        bound()
    output.fill_(7.0)
    graph.replay()
    torch.testing.assert_close(output, expected, rtol=0.016, atol=0.015625)
    assert torch.count_nonzero(output[valid:]) == 0

    functional = bound.functional()
    out_run = functional.run(routes, weights, ids, valid_tokens)
    out_call = functional(routes, weights, ids, valid_tokens)
    torch.testing.assert_close(out_run, expected, rtol=0.016, atol=0.015625)
    torch.testing.assert_close(out_call, expected, rtol=0.016, atol=0.015625)
    assert torch.equal(out_run, out_call)
    assert torch.count_nonzero(out_run[valid:]) == 0
