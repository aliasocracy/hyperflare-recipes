# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity tests for GLM-5.3 KDA prefill MXFP8 norm fusion and direct split projections."""

import os
from types import SimpleNamespace

import pytest
import torch
from b12x.gemm.blockscaled import pack_mxfp8_linear_weight

import hyperflare_recipes.recipes.glm53.kda as kda_module
from hyperflare_recipes.components.gated_norm import PreparedGatedRMSNorm
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.recurrent import DeltaMetadata, DeltaState
from hyperflare_recipes.components.weights import GroupedLinearWeights
from hyperflare_recipes.recipes.glm53.kda import KDAScratch, PreparedGlmKDA
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1",
)


def _make_mxfp8_weight(out_features: int, in_features: int, device, seed: int):
    gen = torch.Generator(device=device).manual_seed(seed)
    raw = torch.randn((out_features, in_features), generator=gen, device=device, dtype=torch.bfloat16) * 0.05
    vals = raw.to(torch.float8_e4m3fn)
    scales = torch.full((out_features, in_features // 32), 127, dtype=torch.uint8, device=device)
    return pack_mxfp8_linear_weight(vals, scales)


def _make_bf16_weight(out_features: int, in_features: int, device, seed: int):
    gen = torch.Generator(device=device).manual_seed(seed)
    return torch.randn((out_features, in_features), generator=gen, device=device, dtype=torch.bfloat16) * 0.05


def _dummy_kda_module():
    return SimpleNamespace(
        num_heads=64,
        head_dim=128,
        conv_kernel_size=4,
        layer_norm_epsilon=1e-6,
        o_norm=SimpleNamespace(activation="sigmoid", variance_epsilon=1e-6, weight=None),
        forget_gate=SimpleNamespace(safe_gate_lower_bound=-5.0),
    )


def test_kda_scratch_shared_encoded_o_proj_scoped_to_scratch():
    device = torch.device("cuda", 0)
    sc_a = KDAScratch.allocate(256, 32, device)
    sc_b = KDAScratch.allocate(256, 32, device)
    slice_128 = sc_a.rows(128)
    slice_256 = sc_a.rows(256)

    enc_1 = slice_128.shared_encoded_o_proj(128)
    enc_2 = sc_a.shared_encoded_o_proj(128)
    assert enc_1 is enc_2
    assert enc_1.values.shape[0] == 128
    assert enc_1.values.view(torch.uint8).count_nonzero() == 0
    assert torch.all(enc_1.scale_rows.view(torch.uint8) == 127)
    assert torch.all(enc_1.scale_mma.view(torch.uint8) == 127)

    enc_256 = slice_256.shared_encoded_o_proj(256)
    assert enc_256 is not enc_1
    assert enc_256.values.shape[0] == 256

    # Distinct KDAScratch owners never share encoded buffers.
    enc_b = sc_b.shared_encoded_o_proj(128)
    assert enc_b is not enc_1
    assert enc_b.values.data_ptr() != enc_1.values.data_ptr()


@pytest.mark.parametrize(
    "part0_kind,part1_kind",
    [("mxfp8", "bf16"), ("mxfp8", "mxfp8"), ("bf16", "mxfp8"), ("bf16", "bf16")],
)
@torch.no_grad()
def test_non_row_shard_prefill_split_input_proj_mixed_weight_formats_and_compiles(
    monkeypatch, part0_kind, part1_kind
):
    device = torch.device("cuda", 0)
    rows, heads = 128, 16
    width = heads * 128
    w0, w1 = 3 * width, heads + 128
    part0 = _make_mxfp8_weight(w0, 4096, device, seed=31) if part0_kind == "mxfp8" else _make_bf16_weight(w0, 4096, device, seed=31)
    part1 = _make_mxfp8_weight(w1, 4096, device, seed=32) if part1_kind == "mxfp8" else _make_bf16_weight(w1, 4096, device, seed=32)
    weights = {
        "input_proj": GroupedLinearWeights(parts=(part0, part1), widths=(w0, w1)),
        "f_b_proj": _make_bf16_weight(width, 128, device, seed=33),
        "g_a_proj": _make_bf16_weight(128, 4096, device, seed=34),
        "g_b_proj": _make_bf16_weight(width, 128, device, seed=35),
        "o_proj": _make_mxfp8_weight(4096, width, device, seed=36),
        "A_log": torch.full((heads,), -1.0, dtype=torch.float32, device=device),
        "dt_bias": torch.zeros((width,), dtype=torch.float32, device=device),
        "o_norm.weight": torch.ones((128,), dtype=torch.bfloat16, device=device),
        "conv1d.weight": _make_bf16_weight(3 * width, 4, device, seed=37),
    }

    gen = torch.Generator(device=device).manual_seed(38)
    source = torch.randn((rows, 4096), generator=gen, device=device, dtype=torch.bfloat16) * 0.1
    zero_source = torch.zeros_like(source)

    state_split = DeltaState.allocate(6, device, heads=heads, channels=3 * width)
    state_ref = DeltaState.allocate(6, device, heads=heads, channels=3 * width)
    meta_split = DeltaMetadata.allocate(2, device)
    meta_ref = DeltaMetadata.allocate(2, device)
    scratch_split = KDAScratch.allocate(rows, heads, device)
    scratch_ref = KDAScratch.allocate(rows, heads, device)
    arena = ScratchArena(device, overlap=True)

    with RecordedPreparationSession(device=device, checkpoint="test", workload_schema="kda-split-prefill",
                                    numerical_policy="default") as session:
        session.register_scratch(arena)
        op_split = PreparedGlmKDA(
            _dummy_kda_module(), weights, zero_source, scratch_split, state_split, meta_split,
            mode="prefill", session=session, name="kda.split", workspace=arena,
        )
        assert op_split._split_prefill_input_proj is True
        assert "qkv_proj" in op_split.projections and "beta_forget_proj" in op_split.projections

        with monkeypatch.context() as mp:
            mp.setattr(kda_module, "_has_split_input_proj", lambda *args, **kwargs: False)
            op_ref = PreparedGlmKDA(
                _dummy_kda_module(), weights, zero_source, scratch_ref, state_ref, meta_ref,
                mode="prefill", session=session, name="kda.ref", workspace=arena,
            )
        assert op_ref._split_prefill_input_proj is False
        assert "input_proj" in op_ref.projections

        op_split.functional(session=session)
        op_ref.functional(session=session)
        assert op_split.output_norm.encoded is True
        assert op_split.projections["qkv_proj"].output_layout == ((rows, w0), (w0, 1), torch.bfloat16)
        assert op_split.projections["beta_forget_proj"].output_layout == ((rows, w1), (w1, 1), torch.bfloat16)
        session.tune()
        arena.release_preparation()

        for meta in (meta_split, meta_ref):
            meta.query_start_loc.copy_(torch.tensor([0, 96, 96], dtype=torch.int32, device=device))
            meta.convolution_slots.copy_(torch.tensor([1, -1], dtype=torch.int64, device=device))
            meta.fresh.fill_(True)
            meta.initial_state_indices[0] = 0
            meta.final_state_indices[0] = 1
            meta.num_seqs.fill_(1)
            meta.num_tokens.fill_(96)

        compiled_split = torch.compile(lambda x: op_split(x, meta_split), fullgraph=True)
        out_split = compiled_split(source)
        out_ref = op_ref(source, meta_ref)

        assert bool(torch.isfinite(out_split).all())
        torch.testing.assert_close(out_split, out_ref, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(state_split.recurrent, state_ref.recurrent, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(state_split.convolution, state_ref.convolution, rtol=1e-2, atol=1e-2)


@torch.no_grad()
def test_fused_gated_rmsnorm_mxfp8_o_proj_matches_unfused_and_runtime_weights():
    device = torch.device("cuda", 0)
    rows, heads, head_dim, hidden = 128, 16, 128, 512
    width = heads * head_dim
    w_o = _make_mxfp8_weight(hidden, width, device, seed=21)
    w_o_alt = _make_mxfp8_weight(hidden, width, device, seed=22)

    rec = torch.randn((rows, heads, head_dim), device=device, dtype=torch.bfloat16)
    z = torch.randn((rows, heads, head_dim), device=device, dtype=torch.bfloat16)
    norm_w = torch.ones((head_dim,), device=device, dtype=torch.bfloat16)
    live = torch.tensor([rows], device=device, dtype=torch.int32)
    sc = KDAScratch.allocate(rows, heads, device)
    out_ref = torch.empty((rows, hidden), device=device, dtype=torch.bfloat16)
    out_fused = torch.empty((rows, hidden), device=device, dtype=torch.bfloat16)
    arena = ScratchArena(device, overlap=False)

    with RecordedPreparationSession(device=device, checkpoint="test", workload_schema="kda-norm-mxfp8",
                                    numerical_policy="default") as session:
        session.register_scratch(arena)
        encoded = sc.shared_encoded_o_proj(rows)
        proj_ref = prepare_projection(sc.gated, w_o, out_ref, session=session,
                                      name="o_proj_ref", workspace=arena, activation_mode="quantized")
        proj_fused = prepare_projection(sc.gated, w_o, out_fused, session=session,
                                        name="o_proj_fused", workspace=arena,
                                        activation_mode="auto", encoded=encoded)
        norm_ref = PreparedGatedRMSNorm(rec, z, norm_w, sc.gated.view(rows, heads, head_dim), live, eps=1e-6)
        norm_fused = PreparedGatedRMSNorm(rec, z, norm_w, None, live, eps=1e-6, encoded=encoded)

        proj_ref.functional(session=session)
        proj_fused.functional(session=session)
        norm_ref.functional(session=session, dynamic_live=True)
        norm_fused.functional(session=session, dynamic_live=True)
        session.tune()
        arena.release_preparation()

        assert norm_fused.encoded
        assert proj_fused.encoded_layout is not None

        def run_fused(x_rec, x_z, x_live, weight=None):
            bases = tuple(torch.empty(shape, dtype=dtype, device=x_rec.device)
                          for shape, dtype in proj_fused.encoded_layout)
            norm_fused(x_rec, x_z, encoded_bases=bases, live=x_live)
            return proj_fused(x_rec.reshape(rows, -1), encoded_bases=bases, weight=weight)

        # Both paths quantize activations to MXFP8, so fused and unfused outputs match bitwise.
        gated_ref = norm_ref(rec, z, live=live)
        y_ref = proj_ref(gated_ref.reshape(rows, -1))
        y_fused = torch.compile(run_fused, fullgraph=True)(rec, z, live)
        torch.testing.assert_close(y_fused, y_ref, rtol=0, atol=0)

        # Runtime weight override exercises the Dynamo-safe scale_mma inverse permute under fullgraph compile.
        y_ref_alt = proj_ref(gated_ref.reshape(rows, -1), weight=w_o_alt)
        y_fused_alt = torch.compile(lambda r, g, l: run_fused(r, g, l, weight=w_o_alt), fullgraph=True)(
            rec, z, live
        )
        torch.testing.assert_close(y_fused_alt, y_ref_alt, rtol=0, atol=0)
