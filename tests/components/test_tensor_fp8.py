# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU regression tests for TensorFP8Projection functional output layout preservation."""

from types import SimpleNamespace

import pytest
import torch
from b12x.sequence.gdn_decode import _fused_verify
from torch._subclasses.fake_tensor import FakeTensorMode

import hyperflare_recipes.components.tensor_fp8 as tensor_fp8_mod
from hyperflare_recipes.components.gated_delta import GDNScratch
from hyperflare_recipes.components.tensor_fp8 import TensorFP8Projection, TensorFP8Weight


_OBSERVED_STRIDES: list[tuple[int, ...]] = []


@torch.library.custom_op("flare_test_tensor_fp8::mm_contiguous", mutates_args=())
def _fake_mm_contiguous(quantized: torch.Tensor, out_features: int) -> torch.Tensor:
    rows = quantized.shape[0]
    row_base = quantized.float().sum(dim=-1, keepdim=True).to(torch.bfloat16)
    return row_base.expand(rows, out_features).contiguous()


@_fake_mm_contiguous.register_fake
def _fake_mm_contiguous_meta(quantized: torch.Tensor, out_features: int) -> torch.Tensor:
    return torch.empty((quantized.shape[0], out_features), dtype=torch.bfloat16, device=quantized.device)


@torch.library.custom_op("flare_test_tensor_fp8::consume_projected", mutates_args=())
def _consume_projected(x: torch.Tensor) -> torch.Tensor:
    _OBSERVED_STRIDES.append(x.stride())
    return x.sum()


@_consume_projected.register_fake
def _consume_projected_meta(x: torch.Tensor) -> torch.Tensor:
    return torch.empty((), dtype=x.dtype, device=x.device)


def _make_weight(in_features: int, out_features: int, *, padded_in_features: int | None = None) -> TensorFP8Weight:
    packed = SimpleNamespace(
        in_features=in_features,
        padded_in_features=in_features if padded_in_features is None else padded_in_features,
        out_features=out_features,
        values=torch.zeros((out_features, in_features), dtype=torch.float8_e4m3fn),
        scale_mma=torch.ones((1,), dtype=torch.float32),
        block_scale=torch.ones((1,), dtype=torch.float32),
        output_scale=torch.ones((1,), dtype=torch.float32),
    )
    return TensorFP8Weight(packed=packed, input_scale=torch.tensor(0.25, dtype=torch.float32))


def _make_projection(
    monkeypatch,
    source: torch.Tensor,
    output: torch.Tensor,
    *,
    in_features: int,
    out_features: int,
    padded_in_features: int | None = None,
) -> TensorFP8Projection:
    weight = _make_weight(in_features, out_features, padded_in_features=padded_in_features)
    fake_plan = SimpleNamespace(handle=17, request=lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(tensor_fp8_mod, "record_numeric_tensor", lambda tensor: None)
    monkeypatch.setattr(tensor_fp8_mod, "persistent_copy", lambda tensor: tensor)
    monkeypatch.setattr(tensor_fp8_mod, "declare", lambda session, requests: None)
    monkeypatch.setattr(tensor_fp8_mod.blockscaled, "query_from_call", lambda q, packed: ("query", q.shape, packed.out_features))
    monkeypatch.setattr(tensor_fp8_mod.blockscaled, "plan", lambda query: fake_plan)
    return TensorFP8Projection(source, weight, output, session=None, name="test-tensor-fp8")


@pytest.mark.parametrize("tokens", [1, 4, 128])
def test_functional_tensor_fp8_preserves_gdn_scratch_strides_for_fused_verify(monkeypatch, tokens):
    hidden = 5120
    generator = torch.Generator().manual_seed(719 + tokens)
    scratch = GDNScratch.allocate(tokens, torch.device("cpu"), hidden_size=hidden, pack_ba=False)
    source = torch.randn((tokens, hidden), generator=generator, dtype=torch.bfloat16)

    qkv_proj = _make_projection(monkeypatch, source, scratch.projected_qkv, in_features=hidden, out_features=10240)
    z_proj = _make_projection(monkeypatch, source, scratch.z, in_features=hidden, out_features=6144)

    assert not qkv_proj.use_scaled_mm
    assert not z_proj.use_scaled_mm
    assert qkv_proj.output_layout is None
    assert z_proj.output_layout is None

    qkv_proj.functional(session=None)
    qkv_proj.functional(session=None)
    z_proj.functional(session=None)
    assert qkv_proj.output_layout == ((tokens, 10240), (16384, 1), torch.bfloat16)
    assert z_proj.output_layout == ((tokens, 6144), (16384, 1), torch.bfloat16)

    raw_qkv = torch.randn((tokens, 10240), generator=generator, dtype=torch.bfloat16).contiguous()
    raw_z = torch.randn((tokens, 6144), generator=generator, dtype=torch.bfloat16).contiguous()
    seen_quantized_contiguous = []

    def fake_mm(quantized, packed, *, plan=None):
        seen_quantized_contiguous.append(quantized.is_contiguous())
        assert plan is not None
        return raw_qkv if packed.out_features == 10240 else raw_z

    monkeypatch.setattr(tensor_fp8_mod.blockscaled, "mm", fake_mm)

    projected = qkv_proj(source)
    z = z_proj(source)

    assert seen_quantized_contiguous == [True, True]
    assert projected.shape == (tokens, 10240)
    assert projected.stride() == (16384, 1)
    assert projected.dtype == torch.bfloat16
    assert torch.equal(projected, raw_qkv)

    assert z.shape == (tokens, 6144)
    assert z.stride() == (16384, 1)
    assert z.dtype == torch.bfloat16
    assert torch.equal(z, raw_z)

    prepared_z_view = scratch.z.view(tokens, 48, 128)
    runtime_z_view = z.view(tokens, 48, 128)
    assert runtime_z_view.stride() == prepared_z_view.stride()

    x_spec = (scratch.projected_qkv.shape, scratch.projected_qkv.dtype, scratch.projected_qkv.device, scratch.projected_qkv.stride())
    z_spec = (prepared_z_view.shape, prepared_z_view.dtype, prepared_z_view.device, prepared_z_view.stride())

    _fused_verify._check_operands(
        (projected, runtime_z_view),
        (x_spec, z_spec),
        operand_names=("x", "z"),
        mutable=set(),
        paged=set(),
    )

    with pytest.raises(ValueError, match="fused KDA x differs from its compiled strides"):
        _fused_verify._check_operands(
            (raw_qkv, runtime_z_view),
            (x_spec, z_spec),
            operand_names=("x", "z"),
            mutable=set(),
            paged=set(),
        )

    # At tokens == 1, view(1, 48, 128) normalizes dim-0 stride to 6144 for both layouts.
    if tokens > 1:
        with pytest.raises(ValueError, match="fused KDA z differs from its compiled strides"):
            _fused_verify._check_operands(
                (projected, raw_z.view(tokens, 48, 128)),
                (x_spec, z_spec),
                operand_names=("x", "z"),
                mutable=set(),
                paged=set(),
            )


def test_functional_tensor_fp8_contiguous_output_is_zero_copy(monkeypatch):
    generator = torch.Generator().manual_seed(11)
    source = torch.randn((4, 64), generator=generator, dtype=torch.bfloat16)
    output = torch.empty((4, 128), dtype=torch.bfloat16)
    projection = _make_projection(monkeypatch, source, output, in_features=64, out_features=128)
    assert not projection.use_scaled_mm
    projection.functional(session=None)

    mm_result = torch.randn((4, 128), generator=generator, dtype=torch.bfloat16).contiguous()
    monkeypatch.setattr(tensor_fp8_mod.blockscaled, "mm", lambda quantized, packed, *, plan=None: mm_result)

    result = projection(source)
    assert result is mm_result
    assert result.stride() == (128, 1)


def test_functional_tensor_fp8_rejects_shape_mismatch_without_broadcasting(monkeypatch):
    generator = torch.Generator().manual_seed(13)
    source = torch.randn((4, 64), generator=generator, dtype=torch.bfloat16)
    base = torch.empty((4, 256), dtype=torch.bfloat16)
    projection = _make_projection(monkeypatch, source, base[:, :128], in_features=64, out_features=128)
    projection.functional(session=None)

    bad_result = torch.randn((1, 128), generator=generator, dtype=torch.bfloat16).contiguous()
    monkeypatch.setattr(tensor_fp8_mod.blockscaled, "mm", lambda quantized, packed, *, plan=None: bad_result)

    with pytest.raises(ValueError, match="result shape or dtype differs from prepared layout"):
        projection(source)


def test_functional_tensor_fp8_rejects_dtype_mismatch(monkeypatch):
    generator = torch.Generator().manual_seed(17)
    source = torch.randn((4, 64), generator=generator, dtype=torch.bfloat16)
    base = torch.empty((4, 256), dtype=torch.bfloat16)
    projection = _make_projection(monkeypatch, source, base[:, :128], in_features=64, out_features=128)
    projection.functional(session=None)

    raw_fp32 = torch.randn((4, 128), generator=generator, dtype=torch.float32).contiguous()
    monkeypatch.setattr(tensor_fp8_mod.blockscaled, "mm", lambda quantized, packed, *, plan=None: raw_fp32)

    with pytest.raises(ValueError, match="result shape or dtype differs from prepared layout"):
        projection(source)


@pytest.mark.parametrize("tokens", [1, 4])
def test_functional_tensor_fp8_inductor_preserves_strided_layout_for_custom_op(monkeypatch, tokens):
    generator = torch.Generator().manual_seed(23 + tokens)
    source = torch.randn((tokens, 64), generator=generator, dtype=torch.bfloat16)
    base = torch.empty((tokens, 256), dtype=torch.bfloat16)
    projection = _make_projection(monkeypatch, source, base[:, :128], in_features=64, out_features=128)
    projection.functional(session=None)

    monkeypatch.setattr(
        tensor_fp8_mod.blockscaled,
        "mm",
        lambda quantized, packed, *, plan=None: _fake_mm_contiguous(quantized, packed.out_features),
    )

    def forward(x: torch.Tensor):
        projected = projection(x)
        return projected, _consume_projected(projected)

    _OBSERVED_STRIDES.clear()
    torch._dynamo.reset()
    try:
        compiled = torch.compile(forward, backend="inductor", fullgraph=True, dynamic=False)
        with torch.no_grad():
            projected, reduced = compiled(source)

        assert projected.shape == (tokens, 128)
        assert projected.stride() == (256, 1)
        assert _OBSERVED_STRIDES == [(256, 1)]
        assert torch.isfinite(reduced)
    finally:
        _OBSERVED_STRIDES.clear()
        torch._dynamo.reset()


def test_functional_tensor_fp8_fake_tensor_mode_preserves_layout(monkeypatch):
    strided_base = torch.empty((4, 256), dtype=torch.bfloat16)
    source = torch.empty((4, 64), dtype=torch.bfloat16)
    strided_proj = _make_projection(monkeypatch, source, strided_base[:, :128], in_features=64, out_features=128)
    strided_proj.functional(session=None)

    contig_proj = _make_projection(
        monkeypatch,
        source,
        torch.empty((4, 128), dtype=torch.bfloat16),
        in_features=64,
        out_features=128,
    )
    contig_proj.functional(session=None)

    monkeypatch.setattr(
        tensor_fp8_mod.blockscaled,
        "mm",
        lambda quantized, packed, *, plan=None: torch.empty(
            (quantized.shape[0], packed.out_features), dtype=torch.bfloat16, device=quantized.device
        ),
    )

    with FakeTensorMode():
        fake_source = torch.empty((4, 64), dtype=torch.bfloat16)
        # Rebind input_scale inside FakeTensorMode so division operates on fake tensors.
        strided_proj.weight = TensorFP8Weight(strided_proj.weight.packed, torch.tensor(0.25, dtype=torch.float32))
        contig_proj.weight = TensorFP8Weight(contig_proj.weight.packed, torch.tensor(0.25, dtype=torch.float32))
        strided_out = strided_proj(fake_source)
        contig_out = contig_proj(fake_source)

    assert strided_out.shape == (4, 128)
    assert strided_out.stride() == (256, 1)
    assert strided_out.dtype == torch.bfloat16
    assert contig_out.shape == (4, 128)
    assert contig_out.stride() == (128, 1)
    assert contig_out.dtype == torch.bfloat16


def test_non_functional_and_scaled_mm_paths_preserve_contract(monkeypatch):
    generator = torch.Generator().manual_seed(29)
    # Non-functional blockscaled.mm path preserves caller-owned strided output in place.
    source_small = torch.randn((4, 64), generator=generator, dtype=torch.bfloat16)
    base_small = torch.empty((4, 256), dtype=torch.bfloat16)
    strided_target = base_small[:, :128]
    non_func = _make_projection(monkeypatch, source_small, strided_target, in_features=64, out_features=128)
    assert not non_func.use_scaled_mm

    mm_small = torch.randn((4, 128), generator=generator, dtype=torch.bfloat16).contiguous()
    monkeypatch.setattr(tensor_fp8_mod.blockscaled, "mm", lambda quantized, packed, *, plan=None: mm_small)

    out_small = non_func(source_small)
    assert out_small is strided_target
    assert out_small.stride() == (256, 1)
    assert torch.equal(out_small, mm_small)

    # Functional scaled_mm path uses output_layout and invokes _scaled_mm_out.
    source_large = torch.randn((128, 64), generator=generator, dtype=torch.bfloat16)
    output_large = torch.empty((128, 128), dtype=torch.bfloat16)
    scaled_proj = _make_projection(monkeypatch, source_large, output_large, in_features=64, out_features=128)
    assert scaled_proj.use_scaled_mm
    scaled_proj.functional(session=None)

    seen_scaled_mm_out = []

    def fake_scaled_mm_out(q, w, unit_scale, output_scale, out):
        seen_scaled_mm_out.append((tuple(out.shape), out.stride(), out.dtype))
        out.fill_(1.5)

    monkeypatch.setattr(tensor_fp8_mod, "_scaled_mm_out", fake_scaled_mm_out)
    out_large = scaled_proj(source_large)
    assert seen_scaled_mm_out == [((128, 128), (128, 1), torch.bfloat16)]
    assert out_large.shape == (128, 128)
    assert out_large.stride() == (128, 1)
    assert torch.all(out_large == 1.5)
