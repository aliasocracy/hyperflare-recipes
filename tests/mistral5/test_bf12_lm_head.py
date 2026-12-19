# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU and GPU tests for opt-in bit-exact BF12 + CSR lm_head in Mistral 5."""

from __future__ import annotations

from dataclasses import dataclass
import os
from types import SimpleNamespace

import pytest
import torch

from b12x.gemm import bf12_csr_gemv
from b12x.gemm.bf12_csr_gemv import unpack_bf12_csr_weight
from ignition.preparation.rebuild_manifest import declare_weights, declared_views
from ignition.preparation.tuning import PreparationSession

from hyperflare_recipes.components import bf12_csr as bf12_mod
from hyperflare_recipes.components.bf12_csr import (
    BF12CSRLinearWeight,
    BF12CSRProjection,
    pack_bf12_csr_head,
)
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection


def _require_sm12x() -> torch.device:
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for BF12 + CSR lm_head GPU tests")
    device = torch.device("cuda", 0)
    if not bf12_csr_gemv.is_supported(device):
        major, minor = torch.cuda.get_device_capability(0)
        pytest.skip(f"SM120/SM121 with CuTe-DSL required, found sm_{major}{minor}")
    return device


@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_lm_head_quantization_parameters_and_planning_cpu(
    tmp_path, world_size: int
) -> None:
    """--lm-head-quantization bf12 parses, validates, reproduces, and adjusts planned weight bytes."""
    from hyperflare_recipes.recipes import ResolvedModel
    from hyperflare_recipes.recipes.mistral5.bootstrap import (
        PreparationConfig,
        _preparation_identities,
    )
    from hyperflare_recipes.recipes.mistral5.recipe import (
        LMHeadQuantizationParameters,
        Mistral5Parameters,
        RECIPE,
        _bf12_lm_head_weight_savings,
    )
    from ignition import planning
    from ignition.cli import parse_args, preparation
    from ignition.cli.config import Configuration
    from ignition.parameters import ParameterContext

    expected_savings = {
        1: 397_410_300,
        2: 198_705_148,
        4: 99_352_572,
    }[world_size]
    assert _bf12_lm_head_weight_savings(world_size) == expected_savings

    cfg_path = tmp_path / "flare.toml"
    cfg_path.write_text("", encoding="utf-8")
    configuration = Configuration.load(cfg_path)
    model = ResolvedModel(RECIPE, RECIPE.checkpoints[0])

    args_default = parse_args(["export", "nemochonk-nano"], recipes=(RECIPE,))
    params_default = preparation.resolve_parameters(model, args_default, configuration)
    assert params_default.lm_head_quantization.lm_head_quantization is None

    args_bf12 = parse_args(
        ["export", "nemochonk-nano", "--lm-head-quantization", "bf12"],
        recipes=(RECIPE,),
    )
    params_bf12 = preparation.resolve_parameters(model, args_bf12, configuration)
    assert params_bf12.lm_head_quantization.lm_head_quantization == "bf12"

    assert PreparationConfig(parameters=params_default).lm_head_quantization is None
    assert PreparationConfig(parameters=params_bf12).lm_head_quantization == "bf12"

    with pytest.raises(ValueError, match="lm_head_quantization"):
        PreparationConfig(
            parameters=Mistral5Parameters(
                lm_head_quantization=LMHeadQuantizationParameters(
                    lm_head_quantization="mxfp8"
                )
            )
        )

    devices = tuple(
        planning.Gpu(i, "NVIDIA GB10", f"GPU-{i:04d}", 128 << 30, 120 << 30, (12, 1))
        for i in range(world_size)
    )
    host = preparation.Host(devices, None)
    gpu_sel = ",".join(str(i) for i in range(world_size))
    base_plan = preparation.derive(
        configuration, model, host, gpus=gpu_sel, parameters=params_default
    )
    bf12_plan = preparation.derive(
        configuration, model, host, gpus=gpu_sel, parameters=params_bf12
    )
    assert base_plan.weights_bytes - bf12_plan.weights_bytes == expected_savings

    ctx = ParameterContext(
        recipe=RECIPE,
        checkpoint=RECIPE.checkpoints[0],
        world_size=world_size,
        root=params_bf12,
    )
    assert "--lm-head-quantization" not in params_default.reproduction_args(ctx)
    assert "--lm-head-quantization" in params_bf12.reproduction_args(ctx)
    assert "bf12" in params_bf12.reproduction_args(ctx)

    t_bf, ns_bf, id_bf = _preparation_identities(
        {"dim": 3072}, ["h0"], PreparationConfig(parameters=params_default), world_size
    )
    t_b12, ns_b12, id_b12 = _preparation_identities(
        {"dim": 3072}, ["h0"], PreparationConfig(parameters=params_bf12), world_size
    )
    assert ns_bf == {}
    assert ns_b12 == {"lm_head_quantization": "bf12"}
    assert t_bf != t_b12
    assert id_bf != id_b12


def test_bf12_csr_rejects_cpu_and_unsupported_devices_cpu(monkeypatch) -> None:
    """Public pack_bf12_csr_head, BF12CSRProjection, prepare_projection, and validate reject unsupported inputs."""
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext
    from hyperflare_recipes.components.linear import prepare_projection
    from hyperflare_recipes.recipes.mistral5.recipe import RECIPE

    cpu_w = torch.randn((16, 32), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="SM120/SM121"):
        pack_bf12_csr_head(cpu_w)

    fake_weight = BF12CSRLinearWeight(
        packed_dense=torch.zeros((1, 1, 3072), dtype=torch.uint8),
        csr_row_ptr=torch.zeros((17,), dtype=torch.int32),
        csr_col_val=torch.zeros((0,), dtype=torch.uint32),
        exp_lut=(0,) * 16,
        out_features=16,
        in_features=128,
    )
    with pytest.raises(ValueError, match="SM120/SM121"):
        BF12CSRProjection(torch.zeros((1, 128), dtype=torch.bfloat16), fake_weight, torch.zeros((1, 16), dtype=torch.bfloat16), session=SimpleNamespace(), name="lm_head")

    with pytest.raises(TypeError, match="BF12CSRLinearWeight"):
        prepare_projection(torch.zeros((1, 128), dtype=torch.bfloat16), fake_weight, torch.zeros((1, 16), dtype=torch.bfloat16), session=SimpleNamespace(), name="lm_head", workspace=None)

    monkeypatch.setattr(bf12_mod.bf12_csr_gemv, "is_supported", lambda device: False)
    fake_cuda_tensor = SimpleNamespace(device=SimpleNamespace(type="cuda", index=0))
    with pytest.raises(ValueError, match="SM120/SM121"):
        pack_bf12_csr_head(fake_cuda_tensor)
    fake_cuda_weight = SimpleNamespace(
        packed_dense=fake_cuda_tensor,
        csr_row_ptr=fake_cuda_tensor,
        csr_col_val=fake_cuda_tensor,
        exp_lut=(0,) * 16,
        out_features=16,
        in_features=128,
        as_b12x_weight=lambda: fake_cuda_tensor,
    )
    monkeypatch.setattr(bf12_mod, "_as_b12x_weight", lambda w: fake_cuda_weight)
    with pytest.raises(ValueError, match="SM120/SM121"):
        BF12CSRProjection(fake_cuda_tensor, fake_cuda_weight, fake_cuda_tensor, session=SimpleNamespace(), name="lm_head")

    from dataclasses import replace
    from hyperflare_recipes.recipes.mistral5.recipe import LMHeadQuantizationParameters

    params_bf12 = replace(
        RECIPE.parameters,
        lm_head_quantization=LMHeadQuantizationParameters(lm_head_quantization="bf12"),
    )
    sm103_ctx = ParameterContext(
        checkpoint=RECIPE.checkpoints[0],
        world_size=1,
        gpus=(SimpleNamespace(capability=(10, 3)),),
        root=params_bf12,
    )
    with pytest.raises(UsageError, match="SM120 or SM121"):
        params_bf12.validate(sm103_ctx)
    sm120_ctx = ParameterContext(
        checkpoint=RECIPE.checkpoints[0],
        world_size=1,
        gpus=(SimpleNamespace(capability=(12, 0)),),
        root=params_bf12,
    )
    params_bf12.validate(sm120_ctx)


def test_bf12_csr_head_numeric_metadata_and_declare_weights_cuda(monkeypatch) -> None:
    """pack_bf12_csr_head records numeric metadata and exposes all tensors to declare_weights."""
    device = _require_sm12x()

    recorded_ids: list[int] = []
    monkeypatch.setattr(
        bf12_mod, "record_numeric_tensor", lambda t: recorded_ids.append(id(t))
    )

    gen = torch.Generator(device=device).manual_seed(17)
    raw = (
        torch.randn((256, 512), generator=gen, device=device, dtype=torch.float32)
        * 0.05
    ).to(torch.bfloat16)
    raw[0, 0] = torch.tensor(65504.0, dtype=torch.bfloat16, device=device)

    packed = pack_bf12_csr_head(raw)
    assert isinstance(packed, BF12CSRLinearWeight)
    assert packed.nnz > 0
    assert packed.total_bytes == (
        packed.packed_dense.nbytes + packed.csr_row_ptr.nbytes + packed.csr_col_val.nbytes
    )
    assert {
        id(packed.packed_dense),
        id(packed.csr_row_ptr),
        id(packed.csr_col_val),
    } <= set(recorded_ids)

    unpacked = unpack_bf12_csr_weight(packed.as_b12x_weight())
    assert torch.equal(unpacked.view(torch.uint16), raw.view(torch.uint16))

    @dataclass(frozen=True)
    class _Holder:
        lm_head: BF12CSRLinearWeight

    decl = declare_weights(
        {"weights": _Holder(lm_head=packed)}, components={"weights.lm_head": "lm_head"}
    )
    view_ids = {id(tensor) for _, _, tensor, _, _ in declared_views(decl)}
    assert {
        id(packed.packed_dense),
        id(packed.csr_row_ptr),
        id(packed.csr_col_val),
    } <= view_ids

    # Zero-outlier weight matrix (nnz == 0) packs and unpacks losslessly as well.
    raw_zero_nnz = torch.ones((256, 256), dtype=torch.bfloat16, device=device)
    packed_zero = pack_bf12_csr_head(raw_zero_nnz)
    assert packed_zero.nnz == 0
    assert torch.equal(
        unpack_bf12_csr_weight(packed_zero.as_b12x_weight()).view(torch.uint16),
        raw_zero_nnz.view(torch.uint16),
    )


@pytest.mark.parametrize("rows", [1, 8, 32, 64, 128, 256])
def test_bf12_csr_vocabulary_projection_parity_and_cudagraph_cuda(
    rows: int, monkeypatch
) -> None:
    """PreparedVocabularyProjection with BF12CSRLinearWeight matches BF16 FP32 logits and replays under freeze/CUDAGraph."""
    device = _require_sm12x()
    vocab_local, hidden = 4096, 3072

    gen = torch.Generator(device=device).manual_seed(100 + rows)
    raw_head = (
        torch.randn(
            (vocab_local, hidden), generator=gen, device=device, dtype=torch.float32
        )
        * 0.04
    ).to(torch.bfloat16)
    # Inject distinct realistic-scale outliers across several rows to exercise CSR accumulation.
    for r_idx, r in enumerate((0, 15, 1024, vocab_local - 1)):
        for c in range(24):
            col = (c * 17 + r_idx * 31) % hidden
            raw_head[r, col] = float(2.0 ** (4 + (c % 5))) * (
                1.0 if (c + r_idx) % 2 == 0 else -1.0
            )

    recorded_ids: list[int] = []
    monkeypatch.setattr(
        bf12_mod, "record_numeric_tensor", lambda t: recorded_ids.append(id(t))
    )
    bf12_head = pack_bf12_csr_head(raw_head)

    x_live = (
        torch.randn((rows, hidden), generator=gen, device=device, dtype=torch.float32)
        * 0.5
    ).to(torch.bfloat16)
    local_bf16 = torch.full(
        (rows, vocab_local), float("nan"), dtype=torch.float32, device=device
    )
    local_bf12 = torch.full(
        (rows, vocab_local), float("nan"), dtype=torch.float32, device=device
    )

    with PreparationSession(device=device, autotune=False) as session:
        proj_bf16 = PreparedVocabularyProjection(
            x_live,
            raw_head,
            local_bf16,
            local_bf16,
            runtime=None,
            session=session,
            coordinator=None,
            name="ref.lm_head",
            gather=False,
        )
        proj_bf12 = PreparedVocabularyProjection(
            x_live,
            bf12_head,
            local_bf12,
            local_bf12,
            runtime=None,
            session=session,
            coordinator=None,
            name="bf12.lm_head",
            gather=False,
        )
        proj_bf12_func = PreparedVocabularyProjection(
            x_live,
            bf12_head,
            torch.empty((rows, vocab_local), dtype=torch.float32, device=device),
            torch.empty((rows, vocab_local), dtype=torch.float32, device=device),
            runtime=None,
            session=session,
            coordinator=None,
            name="bf12.lm_head.func",
            gather=False,
        ).functional(session=session)
        assert isinstance(proj_bf12.projection, BF12CSRProjection)
        session.freeze()

        assert {
            id(bf12_head.packed_dense),
            id(bf12_head.csr_row_ptr),
            id(bf12_head.csr_col_val),
        } <= set(recorded_ids)

        # Eager execution parity under frozen session (no lazy kernel resolution allowed).
        local_bf16.fill_(float("nan"))
        local_bf12.fill_(float("nan"))
        out_bf16 = proj_bf16(x_live)
        out_bf12 = proj_bf12(x_live)
        out_func = proj_bf12_func(x_live)
        torch.cuda.synchronize()
        assert torch.isfinite(out_bf12).all()
        assert torch.equal(out_func, out_bf12)

        ref_fp32 = torch.mm(x_live.float(), raw_head.float().T)
        rel_vs_bf16 = ((out_bf12 - out_bf16).norm() / out_bf16.norm()).item()
        rel_vs_fp32 = ((out_bf12 - ref_fp32).norm() / ref_fp32.norm()).item()
        assert rel_vs_bf16 < 1e-5, f"M={rows}: rel_vs_bf16={rel_vs_bf16:.3e}"
        assert rel_vs_fp32 < 1e-5, f"M={rows}: rel_vs_fp32={rel_vs_fp32:.3e}"
        assert torch.equal(out_bf12.argmax(dim=-1), out_bf16.argmax(dim=-1))
        assert torch.equal(out_bf12.argmax(dim=-1), ref_fp32.argmax(dim=-1))

        # CUDAGraph capture + NaN-poisoned mutated live-input replay with zero allocations.
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            proj_bf12(x_live)

        for step in range(2):
            step_gen = torch.Generator(device=device).manual_seed(500 + rows * 10 + step)
            new_x = (
                torch.randn(
                    (rows, hidden), generator=step_gen, device=device, dtype=torch.float32
                )
                * 0.5
            ).to(torch.bfloat16)
            x_live.copy_(new_x)
            local_bf12.fill_(float("nan"))

            alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            alloc_after = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            assert alloc_after == alloc_before
            assert torch.isfinite(local_bf12).all()

            ref_step = torch.mm(new_x.float(), raw_head.float().T)
            rel_step = ((local_bf12 - ref_step).norm() / ref_step.norm()).item()
            assert rel_step < 1e-5, f"M={rows} step={step}: rel={rel_step:.3e}"
            assert torch.equal(local_bf12.argmax(dim=-1), ref_step.argmax(dim=-1))


def test_bf12_csr_autotune_bf16_compile_and_release_weight_cuda() -> None:
    """BF12CSRProjection supports autotune=True, BF16 output, release_weight=True, and torch.compile."""
    device = _require_sm12x()
    vocab_local, hidden, rows = 512, 512, 16
    gen = torch.Generator(device=device).manual_seed(42)
    raw = (
        torch.randn((vocab_local, hidden), generator=gen, device=device, dtype=torch.float32)
        * 0.05
    ).to(torch.bfloat16)
    raw[0, 0] = 512.0
    packed = pack_bf12_csr_head(raw)
    x = (
        torch.randn((rows, hidden), generator=gen, device=device, dtype=torch.float32) * 0.5
    ).to(torch.bfloat16)
    out_bf16 = torch.full((rows, vocab_local), float("nan"), dtype=torch.bfloat16, device=device)
    out_fp32 = torch.full((rows, vocab_local), float("nan"), dtype=torch.float32, device=device)

    with PreparationSession(device=device, autotune=True) as session:
        proj_bf16 = BF12CSRProjection(x, packed, out_bf16, session=session, name="auto.bf16")
        proj_fp32 = BF12CSRProjection(x, packed, out_fp32, session=session, name="auto.fp32")
        proj_rel = BF12CSRProjection(
            x,
            packed,
            torch.empty((rows, vocab_local), dtype=torch.float32, device=device),
            session=session,
            name="auto.rel",
        ).functional(session=session, release_weight=True)
        session.freeze()

        ref = torch.mm(x.float(), raw.float().T)
        res_bf16 = proj_bf16(x)
        res_fp32 = proj_fp32(x)
        torch.cuda.synchronize()
        assert torch.isfinite(res_bf16).all()
        assert torch.isfinite(res_fp32).all()
        assert ((res_fp32 - ref).norm() / ref.norm()).item() < 1e-5
        assert ((res_bf16.float() - ref).norm() / ref.norm()).item() < 5e-3

        # Released weight requires explicit weight= at call time.
        assert proj_rel.weight is None
        with pytest.raises(RuntimeError, match="released"):
            proj_rel(x)
        res_rel = proj_rel(x, weight=packed)
        torch.cuda.synchronize()
        assert torch.equal(res_rel, res_fp32)

        @torch.compile(fullgraph=True)
        def _compiled(inp: torch.Tensor) -> torch.Tensor:
            return proj_fp32(inp)

        out_fp32.fill_(float("nan"))
        res_compiled = _compiled(x)
        torch.cuda.synchronize()
        assert torch.equal(res_compiled, res_fp32)


def test_mistral5_mtp_helpers_and_weights_validation_cuda() -> None:
    """MTP lm_head device/out_features helpers and Mistral5Weights validation support BF12CSRLinearWeight."""
    from hyperflare_recipes.recipes.mistral5.mtp import (
        _lm_head_device,
        _lm_head_out_features,
    )
    from hyperflare_recipes.recipes.mistral5.weights import Mistral5Weights

    device = _require_sm12x()
    raw = (torch.randn((256, 256), device=device, dtype=torch.float32) * 0.05).to(
        torch.bfloat16
    )
    packed = pack_bf12_csr_head(raw)
    assert _lm_head_out_features(packed) == 256
    assert _lm_head_device(packed) == device

    with pytest.raises(ValueError, match="lm_head_quantization"):
        Mistral5Weights.load(None, device, lm_head_quantization="nvfp4")  # type: ignore[arg-type]


@pytest.mark.parametrize("world_size", [1, 2])
@pytest.mark.parametrize("draft_fmt", [None, "mxfp8"])
def test_mistral5_weights_load_bf12_lm_head_and_draft_head_cuda(
    monkeypatch, world_size: int, draft_fmt: str | None
) -> None:
    """Mistral5Weights.load with lm_head_quantization=bf12 loads temporary BF16, packs per-rank shard, and preserves draft_head."""
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.mistral5 import weights as wmod

    device = _require_sm12x()
    vocab_full, hidden = 512, 256
    shard = TensorParallelShard(0, world_size)
    local_vocab = vocab_full // world_size

    gen = torch.Generator(device=device).manual_seed(777 + world_size)
    expected_shard = (
        torch.randn(
            (local_vocab, hidden), generator=gen, device=device, dtype=torch.float32
        )
        * 0.05
    ).to(torch.bfloat16)
    expected_shard[0, 0] = torch.tensor(1024.0, dtype=torch.bfloat16, device=device)

    load_lm_head_calls: list[bool] = []
    recorded_draft_heads: list[object] = []

    class _FakeLoader:
        def __init__(self, manifest, dev, *, shard, include_mtp, progress=None):
            self.device = dev

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def load_embeddings(self):
            return torch.zeros(
                (local_vocab, hidden), dtype=torch.bfloat16, device=self.device
            )

        def load_readout(self):
            return (
                torch.zeros((1,), dtype=torch.float32, device=self.device),
                torch.ones((hidden,), dtype=torch.bfloat16, device=self.device),
            )

        def load_lm_head(self, *, temporary: bool = False):
            load_lm_head_calls.append(temporary)
            return expected_shard.clone()

        def load_block(self, block_idx, *, prepare_b12x=True, gdp_quantization=None):
            return SimpleNamespace(block_idx=block_idx)

        def load_mtp(self, idx, *, prepare_b12x=True, draft_head=None):
            recorded_draft_heads.append(draft_head)
            return SimpleNamespace(draft_head=draft_head)

    monkeypatch.setattr(wmod, "Mistral5WeightLoader", _FakeLoader)
    fake_manifest = SimpleNamespace(
        config=SimpleNamespace(blocks=(), mtp=SimpleNamespace(num_layers=1))
    )
    loaded = wmod.Mistral5Weights.load(
        fake_manifest,
        device,
        shard=shard,
        include_mtp=True,
        draft_head_quantization=draft_fmt,
        lm_head_quantization="bf12",
    )
    assert load_lm_head_calls == [True]
    assert isinstance(loaded.lm_head, BF12CSRLinearWeight)
    assert loaded.lm_head.shape == (local_vocab, hidden)
    unpacked = unpack_bf12_csr_weight(loaded.lm_head.as_b12x_weight())
    assert torch.equal(unpacked.view(torch.uint16), expected_shard.view(torch.uint16))
    if draft_fmt is None:
        assert recorded_draft_heads == [None]
    else:
        assert recorded_draft_heads[0] is not None


def test_pack_bf12_csr_head_pads_csr_col_val_across_tp_ranks(monkeypatch) -> None:
    """TP>1 packing zero-pads csr_col_val to cross-rank max_nnz for AOT guard parity."""
    from b12x.gemm.bf12_csr_gemv import unpack_bf12_csr_weight
    from hyperflare_recipes.components.bf12_csr import (
        BF12CSRProjection,
        pack_bf12_csr_head,
    )

    device = _require_sm12x()
    gen = torch.Generator(device=device).manual_seed(77)
    w = (torch.randn((256, 512), generator=gen, device=device, dtype=torch.float32) * 0.05).to(
        torch.bfloat16
    )
    w[0, 0] = torch.tensor(1024.0, dtype=torch.bfloat16, device=device)
    w[17, 33] = torch.tensor(-2048.0, dtype=torch.bfloat16, device=device)

    unpadded = pack_bf12_csr_head(w)
    local_nnz = int(unpadded.csr_col_val.numel())
    assert local_nnz >= 2
    peer_max_nnz = local_nnz + 128

    fake_group = object()
    all_reduce_calls: list[tuple[int, object, object]] = []

    def _fake_all_reduce(tensor, op=None, group=None):
        all_reduce_calls.append((int(tensor.item()), op, group))
        tensor.fill_(peer_max_nnz)

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda g=None: 2 if g is fake_group else 1)
    monkeypatch.setattr(torch.distributed, "all_reduce", _fake_all_reduce)

    # Without an explicit group, packing never issues an ambient WORLD collective.
    unpadded_in_pg = pack_bf12_csr_head(w)
    assert all_reduce_calls == []
    assert unpadded_in_pg.csr_col_val.shape == (local_nnz,)

    padded = pack_bf12_csr_head(w, group=fake_group)
    assert all_reduce_calls == [(local_nnz, torch.distributed.ReduceOp.MAX, fake_group)]
    assert padded.csr_col_val.shape == (peer_max_nnz,)
    assert padded.nnz == local_nnz
    assert int(padded.csr_row_ptr[-1].item()) == local_nnz
    assert torch.all(padded.csr_col_val[local_nnz:] == 0)

    from b12x.gemm.bf12_csr_gemv import BF12CSRWeight
    unpacked = unpack_bf12_csr_weight(
        BF12CSRWeight(
            packed_dense=padded.packed_dense,
            csr_row_ptr=padded.csr_row_ptr,
            csr_col_val=padded.csr_col_val[:local_nnz],
            exp_lut=padded.exp_lut,
            out_features=padded.out_features,
            in_features=padded.in_features,
        )
    )
    assert torch.equal(unpacked.view(torch.uint16), w.view(torch.uint16))

    x = torch.randn((8, 512), generator=gen, device=device, dtype=torch.float32).to(torch.bfloat16)
    out = torch.full((8, 256), float("nan"), device=device, dtype=torch.float32)
    session = PreparationSession()
    proj = BF12CSRProjection(x, padded, out, session=session, name="test.bf12.padded")
    session.freeze()
    proj(x)
    ref = x.float() @ w.float().T
    cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
    max_abs = (out - ref).abs().max().item()
    assert torch.isfinite(out).all()
    assert cos > 0.99999 and max_abs < 2e-2


def test_mtp_lane_bf12_lm_head_real_checkpoint() -> None:
    """Verify real-checkpoint output.weight BF12 CSR headroom and _MTPLane BF12 execution parity."""
    import os
    from b12x.gemm.bf12_csr_gemv import unpack_bf12_csr_weight
    from hyperflare_recipes.components.bf12_csr import (
        BF12CSRProjection,
        pack_bf12_csr_head,
    )
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.mistral5.weights import inspect_mistral5_checkpoint
    from hyperflare_recipes.recipes.mistral5.mtp import MTPPool, PreparedMistral5MTP
    from hyperflare_recipes.recipes.mistral5.weights import Mistral5WeightLoader

    snap = os.environ.get("FLARE_MISTRAL5_SNAPSHOT")
    if not snap:
        pytest.skip("set FLARE_MISTRAL5_SNAPSHOT to run real-checkpoint MTP BF12 test")

    device = _require_sm12x()
    manifest = inspect_mistral5_checkpoint(snap)
    cfg = manifest.config
    with Mistral5WeightLoader(
        manifest,
        device,
        shard=TensorParallelShard(0, 1),
        prefixes=("tok_embeddings.", "output.", "mtp_"),
        include_mtp=True,
    ) as loader:
        tok_embeddings = loader.load_embeddings(temporary=True)
        raw_lm_head = loader.load_lm_head(temporary=True)
        mtp_weights = loader.load_mtp(0, prepare_b12x=True, temporary=True)

    bf12_lm_head = pack_bf12_csr_head(raw_lm_head)
    # Confirm real-checkpoint CSR outlier storage stays well inside the 4 MiB planning headroom.
    assert bf12_lm_head.csr_col_val.nbytes < (4 << 20)
    unpacked = unpack_bf12_csr_weight(bf12_lm_head.as_b12x_weight())
    assert torch.equal(unpacked.view(torch.uint16), raw_lm_head.view(torch.uint16))

    pool_bf16 = MTPPool.allocate(num_pages=4, device=device, head_dim=cfg.head_dim)
    pool_bf12 = MTPPool.allocate(num_pages=4, device=device, head_dim=cfg.head_dim)
    mtp_bf16 = PreparedMistral5MTP(
        cfg,
        mtp_weights,
        tok_embeddings,
        raw_lm_head,
        pool_bf16,
        max_batch_size=1,
        max_prefill_tokens=64,
        max_pages_per_seq=4,
    )
    mtp_bf12 = PreparedMistral5MTP(
        cfg,
        mtp_weights,
        tok_embeddings,
        bf12_lm_head,
        pool_bf12,
        max_batch_size=1,
        max_prefill_tokens=64,
        max_pages_per_seq=4,
    )
    assert isinstance(mtp_bf12._decode.lm_head_proj, BF12CSRProjection)

    gen = torch.Generator(device=device).manual_seed(2026)
    prompt_tokens = torch.tensor([1, 200, 400, 800, 1600], dtype=torch.int64, device=device)
    prompt_hiddens = (
        torch.randn((5, cfg.dim), generator=gen, device=device, dtype=torch.float32) * 0.2
    ).to(torch.bfloat16)
    page_table = torch.tensor([[0, 1]], dtype=torch.int32, device=device)

    pool_bf16.zero_()
    pool_bf12.zero_()
    mtp_bf16.absorb(prompt_tokens[1:4], prompt_hiddens[:3], page_table=page_table[0])
    mtp_bf12.absorb(prompt_tokens[1:4], prompt_hiddens[:3], page_table=page_table[0])

    positions = torch.tensor([3], dtype=torch.int64, device=device)
    out_bf16 = mtp_bf16.rollout(
        prompt_tokens[4:5],
        prompt_hiddens[3:4],
        positions=positions,
        page_table=page_table,
        depth=3,
    )
    out_bf12 = mtp_bf12.rollout(
        prompt_tokens[4:5],
        prompt_hiddens[3:4],
        positions=positions,
        page_table=page_table,
        depth=3,
    )
    assert torch.equal(out_bf12.draft_tokens, out_bf16.draft_tokens)
    assert mtp_bf16._decode.logits is not None and mtp_bf12._decode.logits is not None
    cos = torch.nn.functional.cosine_similarity(
        mtp_bf12._decode.logits[:1].float().flatten(),
        mtp_bf16._decode.logits[:1].float().flatten(),
        dim=0,
    ).item()
    assert cos > 0.9995
