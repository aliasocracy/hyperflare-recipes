# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120/SM121 CUDA parity tests for compressed-tensors NVFP4 Qwen3.8 components."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from contextlib import contextmanager
from safetensors import safe_open
from safetensors.torch import save_file

from hyperflare_recipes.components.linear import UnquantizedProjection, prepare_projection
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.qwen38 import checkpoint_schema as qwen38
from hyperflare_recipes.recipes.qwen38.geometry import QWEN38_GEOMETRY
from hyperflare_recipes.recipes.qwen38.mtp_weights import MTPWeightLoader
from hyperflare_recipes.recipes.qwen38.weights import QwenWeightLoader
from hyperflare_recipes.reference.qwen38_quant import (
    Nvfp4Projection,
    nvfp4_linear_reference,
)
from ignition.preparation.checkpoint import inspect_indexed_checkpoint

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1 and an explicitly assigned CUDA_VISIBLE_DEVICES",
)


def _require_sm12x():
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        pytest.fail("assign a CUDA device explicitly")
    assert torch.cuda.get_device_capability(0) in ((12, 0), (12, 1))


_FP4_LEVELS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def _quantize_nvfp4_matrix(weight_bf16: torch.Tensor, *, global_scale: torch.Tensor | None = None):
    rows, cols = weight_bf16.shape
    w = weight_bf16.float().cpu()
    if global_scale is None:
        amax = w.abs().max().clamp_min(1e-6)
        weight_global_scale = ((448.0 * 6.0) / amax).reshape(1).to(torch.float32)
    else:
        weight_global_scale = global_scale.reshape(1).to(torch.float32)
    blocks = w.reshape(rows, cols // 16, 16)
    block_max = blocks.abs().amax(dim=-1)
    scales_fp8 = ((block_max / 6.0) * weight_global_scale.item()).clamp(max=448.0).to(torch.float8_e4m3fn)
    eff_scale = (scales_fp8.float() / weight_global_scale.item()).unsqueeze(-1)
    normed = torch.where(eff_scale > 0, blocks / eff_scale, torch.zeros_like(blocks))
    signs = (normed < 0).to(torch.uint8) << 3
    mags = (normed.abs().unsqueeze(-1) - _FP4_LEVELS).abs().argmin(dim=-1).to(torch.uint8)
    codes = (signs | mags).reshape(rows, cols // 2, 2)
    packed = (codes[..., 0] | (codes[..., 1] << 4)).contiguous()
    return packed, scales_fp8.contiguous(), weight_global_scale.contiguous()


def _expert_ref(x: torch.Tensor, gate: Nvfp4Projection, up: Nvfp4Projection, down: Nvfp4Projection) -> torch.Tensor:
    gate_out = nvfp4_linear_reference(x, gate)
    up_out = nvfp4_linear_reference(x, up)
    mid = (F.silu(gate_out) * up_out).to(torch.bfloat16)
    return nvfp4_linear_reference(mid, down)


def _assert_close_l2(actual: torch.Tensor, expected: torch.Tensor, *, max_rel_l2: float = 0.015):
    actual_f, expected_f = actual.float().cpu(), expected.float().cpu()
    rel_l2 = torch.linalg.vector_norm(actual_f - expected_f) / torch.linalg.vector_norm(expected_f).clamp_min(1e-12)
    assert float(rel_l2) < max_rel_l2, f"relative L2 error {float(rel_l2):.5f} >= {max_rel_l2}"


@contextmanager
def _open_loader(loader):
    try:
        with loader as active:
            yield active
            return
    except RuntimeError as exc:
        if "nvcc" not in str(exc):
            raise
    sources = {}
    with safe_open(str(loader.manifest.snapshot / "model.safetensors"), framework="pt", device="cpu") as handle:
        for name in handle.keys():
            sources[name] = handle.get_tensor(name).clone()
    loader._session = SimpleNamespace(flush=lambda: None)
    loader._sources = sources
    loader._copy = lambda dst, src, numeric=True: dst.copy_(src)
    try:
        yield loader
    finally:
        loader._session = None
        loader._sources = {}


def _make_manifest(directory: Path, tensors: dict[str, torch.Tensor], qcfg: dict, *, hidden: int, inter: int, experts: int):
    save_file(tensors, str(directory / "model.safetensors"))
    cfg = {
        "architectures": [QWEN38_GEOMETRY.architecture],
        "model_type": QWEN38_GEOMETRY.model_type,
        "text_config": {
            **QWEN38_GEOMETRY.text_geometry,
            "ple_embedding_dtype": "float8_e4m3fn",
        },
        "vision_config": dict(QWEN38_GEOMETRY.vision_geometry),
        "quantization_config": qcfg,
    }
    (directory / "config.json").write_text(json.dumps(cfg))
    indexed = inspect_indexed_checkpoint(directory)
    return SimpleNamespace(
        snapshot=directory,
        metadata_path=directory,
        tensors=indexed.tensors,
        shards=indexed.shards,
        index_path=indexed.index_path,
        geometry=SimpleNamespace(
            num_hidden_layers=4,
            num_experts=experts,
            hidden_size=hidden,
            moe_intermediate_size=inter,
        ),
    )


@pytest.mark.parametrize("w4a4,scalar_shape,world", [
    (False, (1,), 1),
    (False, (), 2),
    (True, (1,), 1),
])
def test_compressed_tensors_experts_sm120_parity(tmp_path, w4a4, scalar_shape, world):
    _require_sm12x()
    from b12x.moe import fused_moe as moe
    from b12x.preparation import PreparationSession, PreparedCall

    hidden, inter, num_experts = 512, 256, 2
    torch.manual_seed(42 + int(w4a4) + world)
    prefix = f"{qwen38.TEXT_PREFIX}.layers.0.mlp.experts"
    tensors: dict[str, torch.Tensor] = {}
    projections = []

    cpu_input = (torch.randn(2, hidden, generator=torch.Generator().manual_seed(101)) * 0.2).to(torch.bfloat16)
    act_amax = cpu_input.abs().max().float().clamp_min(1e-6)
    input_gscale_up = float((448.0 * 6.0) / (act_amax * 1.1))
    input_gscale_gate = float((448.0 * 6.0) / (act_amax * 1.4))
    shared_a1_inv = torch.tensor(1.0 / min(input_gscale_up, input_gscale_gate), dtype=torch.float32) if w4a4 else None

    for expert in range(num_experts):
        w_gate = (torch.randn(inter, hidden) * (0.12 + 0.05 * expert)).to(torch.bfloat16)
        w_up = (torch.randn(inter, hidden) * (0.28 + 0.04 * expert)).to(torch.bfloat16)
        w_down = (torch.randn(hidden, inter) * (0.18 + 0.03 * expert)).to(torch.bfloat16)
        # W4A16 uses shared FC1 weight_global_scale per expert (llm-compressor fused-layer scale);
        # W4A4 uses intentionally distinct gate_proj vs up_proj global scales to exercise exact [E, 2] gains.
        shared_fc1_gscale = None
        if not w4a4:
            fc1_amax = max(w_gate.abs().max().float(), w_up.abs().max().float()).clamp_min(1e-6)
            shared_fc1_gscale = ((448.0 * 6.0) / fc1_amax).reshape(1).to(torch.float32)

        expert_projs = {}
        for name, mat in (("gate_proj", w_gate), ("up_proj", w_up), ("down_proj", w_down)):
            gscale = shared_fc1_gscale if (not w4a4 and name != "down_proj") else None
            packed, scales, wg = _quantize_nvfp4_matrix(mat, global_scale=gscale)
            p = f"{prefix}.{expert}.{name}"
            tensors[f"{p}.weight_packed"] = packed
            tensors[f"{p}.weight_scale"] = scales
            tensors[f"{p}.weight_global_scale"] = wg.reshape(scalar_shape).clone()
            expert_projs[name] = Nvfp4Projection(
                packed,
                scales,
                wg.reciprocal().reshape(()),
                shared_a1_inv if (w4a4 and name != "down_proj") else None,
            )
        if w4a4:
            gate_out = nvfp4_linear_reference(cpu_input, expert_projs["gate_proj"])
            up_out = nvfp4_linear_reference(cpu_input, expert_projs["up_proj"])
            mid_amax = (F.silu(gate_out) * up_out).abs().max().float().clamp_min(1e-6)
            down_a = float((448.0 * 6.0) / (mid_amax * 1.2))
            expert_projs["down_proj"] = Nvfp4Projection(
                expert_projs["down_proj"].packed,
                expert_projs["down_proj"].scales,
                expert_projs["down_proj"].weight_scale_2,
                torch.tensor(1.0 / down_a, dtype=torch.float32),
            )
            for name, aval in (
                ("up_proj", input_gscale_up),
                ("gate_proj", input_gscale_gate),
                ("down_proj", down_a),
            ):
                tensors[f"{prefix}.{expert}.{name}.input_global_scale"] = torch.tensor(
                    aval, dtype=torch.float32
                ).reshape(scalar_shape)
        projections.append((expert_projs["gate_proj"], expert_projs["up_proj"], expert_projs["down_proj"]))

    qcfg = {
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
        "kv_cache_scheme": None,
        "sparsity_config": {},
        "format": "nvfp4-pack-quantized",
        "config_groups": {
            "group_0": {
                "format": "nvfp4-pack-quantized",
                "targets": [r"re:.*mlp\.experts\."],
                "weights": {"num_bits": 4, "type": "float", "group_size": 16, "dynamic": False, "symmetric": True},
                "input_activations": (
                    {"num_bits": 4, "type": "float", "group_size": 16, "dynamic": "local", "symmetric": True}
                    if w4a4 else None
                ),
                "output_activations": None,
            }
        },
        "ignore": ["lm_head"],
    }
    manifest = _make_manifest(tmp_path, tensors, qcfg, hidden=hidden, inter=inter, experts=num_experts)

    shard = TensorParallelShard(0, world)
    first, last = shard.partition(inter, alignment=16)
    with _open_loader(QwenWeightLoader(manifest, "cuda:0", shard=shard)) as loader:
        loader.quantization = {
            prefix: {
                "quant_algo": "NVFP4" if w4a4 else "W4A16_NVFP4",
                "group_size": 16,
                "storage": "compressed_tensors",
            }
        }
        experts = loader.load_experts(0, expert_ids=(0, 1))

    source = cpu_input.cuda()
    routes = torch.tensor([[0], [1]], dtype=torch.int32, device="cuda")
    weights = torch.ones((2, 1), dtype=torch.float32, device="cuda")
    output = torch.empty_like(source)
    declaration = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=2, top_k=1),
        invocation={"fast_math": False},
        routing=moe.RoutingSpec(deterministic_output=True),
    )

    def prepare_call(state):
        scratch = tuple(torch.empty(s.shape, dtype=s.dtype, device="cuda") for s in state.scratch.scratch_specs())
        binding = state.bind(
            a=source, topk_ids=routes, topk_weights=weights, output=output, scratch=scratch, input_scales_static=True
        )
        return PreparedCall(run=lambda: state.run(binding), owners=(scratch, binding))

    with PreparationSession(device=source.device, autotune=False, compile_workers=0) as session:
        session.prepare((declaration.request(name="compressed:experts", prepare_call=prepare_call),))
        scratch = tuple(torch.empty(s.shape, dtype=s.dtype, device="cuda") for s in declaration.scratch_specs())
        binding = moe.bind(
            declaration, a=source, topk_ids=routes, topk_weights=weights, output=output, scratch=scratch, input_scales_static=True
        )
        session.freeze()
        moe.run(binding=binding)
        torch.cuda.synchronize()

    expected_rows = []
    for row, expert_idx in enumerate((0, 1)):
        gate, up, down = projections[expert_idx]
        gate_s = Nvfp4Projection(gate.packed[first:last], gate.scales[first:last], gate.weight_scale_2, gate.input_scale)
        up_s = Nvfp4Projection(up.packed[first:last], up.scales[first:last], up.weight_scale_2, up.input_scale)
        down_s = Nvfp4Projection(
            down.packed[:, first // 2 : last // 2],
            down.scales[:, first // 16 : last // 16],
            down.weight_scale_2,
            down.input_scale,
        )
        expected_rows.append(_expert_ref(cpu_input[row : row + 1], gate_s, up_s, down_s))
    expected = torch.cat(expected_rows, dim=0)
    _assert_close_l2(output, expected, max_rel_l2=0.02 if w4a4 else 0.015)


def test_compressed_tensors_dense_nvfp4_w4a16_w4a4_bf16_and_mtp_sm120_parity(tmp_path):
    _require_sm12x()
    from b12x.gemm import blockscaled
    from b12x.gemm.blockscaled._a16 import _weight_parts
    from b12x.moe import fused_moe as moe
    from b12x.preparation import PreparationSession, PreparedCall

    hidden, out_dim, inter = 512, 256, 256
    torch.manual_seed(77)
    w_dense_a16 = (torch.randn(out_dim, hidden) * 0.2).to(torch.bfloat16)
    w_dense_a4 = (torch.randn(out_dim, hidden) * 0.25).to(torch.bfloat16)
    w_dense_bf16 = (torch.randn(out_dim, hidden) * 0.2).to(torch.bfloat16)
    packed_a16, scales_a16, wg_a16 = _quantize_nvfp4_matrix(w_dense_a16)
    packed_a4, scales_a4, wg_a4 = _quantize_nvfp4_matrix(w_dense_a4)

    cpu_x = (torch.randn(3, hidden) * 0.25).to(torch.bfloat16)
    act_amax = cpu_x.abs().max().float().clamp_min(1e-6)
    in_gscale = ((448.0 * 6.0) / (act_amax * 1.1)).reshape(1).to(torch.float32)

    a16_prefix = f"{qwen38.TEXT_PREFIX}.layers.0.linear_attn.out_proj"
    a4_prefix = f"{qwen38.TEXT_PREFIX}.layers.1.linear_attn.out_proj"
    bf16_prefix = f"{qwen38.TEXT_PREFIX}.layers.3.self_attn.o_proj"
    mtp_prefix = "mtp.layers.0.mlp.experts"

    tensors = {
        f"{a16_prefix}.weight_packed": packed_a16,
        f"{a16_prefix}.weight_scale": scales_a16,
        f"{a16_prefix}.weight_global_scale": wg_a16,
        f"{a4_prefix}.weight_packed": packed_a4,
        f"{a4_prefix}.weight_scale": scales_a4,
        f"{a4_prefix}.weight_global_scale": wg_a4,
        f"{a4_prefix}.input_global_scale": in_gscale,
        f"{bf16_prefix}.weight": w_dense_bf16,
    }
    w_mtp_gate = (torch.randn(inter, hidden) * 0.15).to(torch.bfloat16)
    w_mtp_up = (torch.randn(inter, hidden) * 0.30).to(torch.bfloat16)
    w_mtp_down = (torch.randn(hidden, inter) * 0.20).to(torch.bfloat16)
    mtp_fc1_amax = max(w_mtp_gate.abs().max().float(), w_mtp_up.abs().max().float()).clamp_min(1e-6)
    mtp_fc1_gscale = ((448.0 * 6.0) / mtp_fc1_amax).reshape(1).to(torch.float32)
    mtp_projs = {}
    for name, mat, gscale in (
        ("gate_proj", w_mtp_gate, mtp_fc1_gscale),
        ("up_proj", w_mtp_up, mtp_fc1_gscale),
        ("down_proj", w_mtp_down, None),
    ):
        p, s, wg = _quantize_nvfp4_matrix(mat, global_scale=gscale)
        tensors[f"{mtp_prefix}.0.{name}.weight_packed"] = p
        tensors[f"{mtp_prefix}.0.{name}.weight_scale"] = s
        tensors[f"{mtp_prefix}.0.{name}.weight_global_scale"] = wg.clone()
        mtp_projs[name] = Nvfp4Projection(p, s, wg.reciprocal().reshape(()), None)

    qcfg = {
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
        "kv_cache_scheme": None,
        "sparsity_config": {},
        "format": "nvfp4-pack-quantized",
        "config_groups": {
            "group_0": {
                "format": "nvfp4-pack-quantized",
                "targets": [r"re:.*mlp\.experts\."],
                "weights": {"num_bits": 4, "type": "float", "group_size": 16, "dynamic": False, "symmetric": True},
                "input_activations": None,
                "output_activations": None,
            }
        },
        "ignore": ["lm_head"],
    }
    manifest = _make_manifest(tmp_path, tensors, qcfg, hidden=hidden, inter=inter, experts=1)

    with _open_loader(QwenWeightLoader(manifest, "cuda:0")) as loader:
        loader.quantization = {
            a16_prefix: {"quant_algo": "W4A16_NVFP4", "group_size": 16, "storage": "compressed_tensors"},
            a4_prefix: {"quant_algo": "NVFP4", "group_size": 16, "storage": "compressed_tensors"},
        }
        packed_linear_a16 = loader.load_linear(a16_prefix)
        packed_linear_a4 = loader.load_linear(a4_prefix)
        bf16_weight = loader.load_linear(bf16_prefix)

    # 1. Compressed-tensors W4A16 dense NVFP4 linear parity.
    src = cpu_x.cuda()
    out = torch.empty((3, out_dim), dtype=torch.bfloat16, device="cuda")
    query = blockscaled.query_from_call(src, packed_linear_a16, activation_mode="a16", out=out)
    decl = blockscaled.plan(query)
    vals, scs, gain, _ = _weight_parts(packed_linear_a16)
    with PreparationSession(device=src.device, autotune=False, compile_workers=0) as session:
        session.prepare((decl.request(
            name="compressed:dense:a16",
            prepare_call=lambda st: PreparedCall(run=lambda: st.run(src, vals, scs, gain, out=out)),
        ),))
        session.freeze()
        blockscaled.mm(src, packed_linear_a16, out=out, plan=decl)
        torch.cuda.synchronize()
    ref_a16 = nvfp4_linear_reference(cpu_x, Nvfp4Projection(packed_a16, scales_a16, wg_a16.reciprocal().reshape(()), None))
    _assert_close_l2(out, ref_a16, max_rel_l2=0.015)

    # 2. Compressed-tensors W4A4 dense NVFP4 linear parity (proves direct un-inverted input_global_scale).
    out_a4 = torch.empty((3, out_dim), dtype=torch.bfloat16, device="cuda")
    query_a4 = blockscaled.query_from_call(src, packed_linear_a4, activation_mode="quantized", out=out_a4)
    decl_a4 = blockscaled.plan(query_a4)
    vals_a4, scs_a4, gain_a4, _ = _weight_parts(packed_linear_a4)
    act_scale_a4 = packed_linear_a4.activation_global_scale
    with PreparationSession(device=src.device, autotune=False, compile_workers=0) as session:
        session.prepare((decl_a4.request(
            name="compressed:dense:a4",
            prepare_call=lambda st: PreparedCall(
                run=lambda: st.run(
                    src, vals_a4, scs_a4, gain_a4, activation_scale=act_scale_a4, out=out_a4
                )
            ),
        ),))
        session.freeze()
        blockscaled.mm(src, packed_linear_a4, out=out_a4, plan=decl_a4)
        torch.cuda.synchronize()
    ref_a4 = nvfp4_linear_reference(
        cpu_x,
        Nvfp4Projection(packed_a4, scales_a4, wg_a4.reciprocal().reshape(()), in_gscale.reciprocal().reshape(())),
    )
    _assert_close_l2(out_a4, ref_a4, max_rel_l2=0.02)

    # 3. BF16 dense UnquantizedProjection parity via prepare_projection.
    from ignition.preparation.tuning import RecordedPreparationSession

    bf16_out = torch.empty((3, out_dim), dtype=torch.bfloat16, device="cuda")
    with RecordedPreparationSession(
        device=src.device,
        checkpoint="test",
        workload_schema="test",
        numerical_policy="test",
        autotune_effort="off",
        compile_workers=1,
    ) as rec_session:
        proj = prepare_projection(src, bf16_weight, bf16_out, session=rec_session, name="compressed:bf16", workspace=None)
        assert isinstance(proj, UnquantizedProjection)
        rec_session.tune()
        bf16_out = proj(src)
        torch.cuda.synchronize()
    _assert_close_l2(bf16_out, F.linear(cpu_x.float(), w_dense_bf16.float()).to(torch.bfloat16), max_rel_l2=0.005)

    # 4. MTPWeightLoader compressed-tensors W4A16 expert parity.
    with _open_loader(MTPWeightLoader(manifest, "cuda:0")) as mtp_loader:
        mtp_loader.quantization = {
            mtp_prefix: {"quant_algo": "W4A16_NVFP4", "group_size": 16, "storage": "compressed_tensors"},
        }
        mtp_experts = mtp_loader.load_experts(expert_ids=(0,))
    routes = torch.zeros((3, 1), dtype=torch.int32, device="cuda")
    probs = torch.ones((3, 1), dtype=torch.float32, device="cuda")
    mtp_out = torch.empty_like(src)
    mtp_decl = moe.plan_execution(
        experts=mtp_experts,
        capacity=moe.ExecutionCapacity(max_tokens=3, top_k=1),
        invocation={"fast_math": False},
        routing=moe.RoutingSpec(deterministic_output=True),
    )

    def mtp_prepare_call(state):
        scratch = tuple(torch.empty(s.shape, dtype=s.dtype, device="cuda") for s in state.scratch.scratch_specs())
        binding = state.bind(
            a=src, topk_ids=routes, topk_weights=probs, output=mtp_out, scratch=scratch, input_scales_static=True
        )
        return PreparedCall(run=lambda: state.run(binding), owners=(scratch, binding))

    with PreparationSession(device=src.device, autotune=False, compile_workers=0) as session:
        session.prepare((mtp_decl.request(name="compressed:mtp", prepare_call=mtp_prepare_call),))
        scratch = tuple(torch.empty(s.shape, dtype=s.dtype, device="cuda") for s in mtp_decl.scratch_specs())
        binding = moe.bind(
            mtp_decl, a=src, topk_ids=routes, topk_weights=probs, output=mtp_out, scratch=scratch, input_scales_static=True
        )
        session.freeze()
        moe.run(binding=binding)
        torch.cuda.synchronize()
    ref_mtp = _expert_ref(cpu_x, mtp_projs["gate_proj"], mtp_projs["up_proj"], mtp_projs["down_proj"])
    _assert_close_l2(mtp_out, ref_mtp, max_rel_l2=0.015)
