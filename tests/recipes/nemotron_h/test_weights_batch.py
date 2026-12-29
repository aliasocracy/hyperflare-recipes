# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Flush-batching, validation, and parity tests for NemotronWeightLoader.load_layer."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import DirectWeightLoader
from hyperflare_recipes.recipes.nemotron_h import weights as nemotron_weights

cuda = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires an explicitly assigned CUDA device and FLARE_RUN_CUDA_TESTS=1",
)


def _save_indexed(root: Path, tensors: dict[str, torch.Tensor]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    shard_file = "model-00001-of-00001.safetensors"
    save_file(tensors, str(root / shard_file))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: shard_file for k in sorted(tensors)}})
    )
    return root


def _make_config(layers: tuple[str, ...], *, hidden: int = 64, heads: int = 8, width: int = 64,
                 n_groups: int = 2, ssm_state: int = 16, conv_kernel: int = 4,
                 experts: int = 8, inter: int = 64, latent: int = 32, shared_inter: int = 64):
    group_width = n_groups * ssm_state
    conv_width = width + 2 * group_width
    text = {
        "mamba_num_heads": heads,
        "n_groups": n_groups,
        "ssm_state_size": ssm_state,
        "conv_kernel": conv_kernel,
        "head_dim": 16,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "moe_latent_size": latent,
        "moe_shared_expert_intermediate_size": shared_inter,
    }
    return SimpleNamespace(
        text=text,
        layers=layers,
        hidden=hidden,
        mamba_width=width,
        convolution_width=conv_width,
        block_config=lambda idx: {"n_routed_experts": experts, "moe_intermediate_size": inter},
    )


def _mamba_tensors(index: int, cfg, *, split_in_proj: bool = False, seed: int = 7101) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed + index)
    c = cfg.text
    p = f"{nemotron_weights.PREFIX}.layers.{index}"
    m = p + ".mixer"
    heads = c["mamba_num_heads"]
    width = cfg.mamba_width
    channels = cfg.convolution_width
    kernel = c["conv_kernel"]

    def bf16(shape):
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.25).to(torch.bfloat16)

    def fp32(shape):
        return torch.randn(shape, generator=gen, dtype=torch.float32) * 0.25

    tensors = {
        p + ".norm.weight": bf16((cfg.hidden,)),
        m + ".A_log": fp32((heads,)),
        m + ".D": fp32((heads,)),
        m + ".dt_bias": fp32((heads,)),
        m + ".norm.weight": bf16((width,)),
        m + ".conv1d.weight": bf16((channels, 1, kernel)),
        m + ".conv1d.bias": bf16((channels,)),
    }
    if split_in_proj:
        for name in ("z_proj", "x_proj", "B_proj", "C_proj", "dt_proj"):
            tensors[f"{m}.{name}.weight"] = bf16((4, 4))
    else:
        tensors[m + ".in_proj.weight"] = bf16((4, 4))
    return tensors


def _moe_tensors(index: int, cfg, *, seed: int = 7201) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed + index)
    block = cfg.block_config(index)
    p = f"{nemotron_weights.PREFIX}.layers.{index}"
    m = p + ".mixer"
    count = block["n_routed_experts"]
    return {
        p + ".norm.weight": (torch.randn((cfg.hidden,), generator=gen) * 0.25).to(torch.bfloat16),
        m + ".gate.weight": (torch.randn((count, cfg.hidden), generator=gen) * 0.25).to(torch.bfloat16),
        m + ".gate.e_score_correction_bias": torch.randn((count,), generator=gen, dtype=torch.float32) * 0.25,
    }


def _make_cpu_loader(cfg, sources: dict[str, torch.Tensor], *, rank: int = 0, world_size: int = 1):
    loader = nemotron_weights.NemotronWeightLoader.__new__(nemotron_weights.NemotronWeightLoader)
    loader.device = torch.device("cpu")
    loader.config = cfg
    loader.shard = TensorParallelShard(rank, world_size)
    loader._sources = dict(sources)
    loader.quantization = {}
    loader.nrv2_mock_mode = None
    loader.expert_scale_compression = None
    loader.expert_scale_scratch = {}

    state = {"flushes": 0, "queued": [], "batch_calls": [], "single_calls": []}

    def _flush():
        state["flushes"] += 1

    loader._session = SimpleNamespace(flush=_flush)
    loader._require_open = lambda: None

    def _queue(name, *, dtype=None, extent=None, temporary=False):
        state["queued"].append((name, dtype, extent, temporary))
        t = loader._sources[name]
        if extent is not None:
            t = t[extent]
        return t.to(dtype) if dtype is not None else t.clone()

    def _load_tensor(name, *, dtype=None, extent=None, temporary=False):
        state["single_calls"].append(name)
        t = loader._sources[name]
        if extent is not None:
            t = t[extent]
        return t.to(dtype) if dtype is not None else t.clone()

    def _load_tensors(names, *, extents=None, temporary=False):
        state["batch_calls"].append(tuple(names))
        extents = (None,) * len(names) if extents is None else extents
        return tuple(
            loader._sources[n][e].clone() if e is not None else loader._sources[n].clone()
            for n, e in zip(names, extents, strict=True)
        )

    loader._queue_tensor = _queue
    loader.load_tensor = _load_tensor
    loader.load_tensors = _load_tensors
    loader.load_linear = lambda prefix, **kw: ("linear", prefix, kw)
    loader.load_linear_group = lambda prefixes, **kw: ("linear_group", prefixes, kw)
    loader.load_mixed_linear_group = lambda prefixes, **kw: ("mixed_linear_group", prefixes, kw)
    loader._resolve_nrv_expert_spec = lambda mixer, prefixes: None
    loader.load_fp4_experts = lambda prefixes, **kw: ("fp4_experts", len(prefixes))
    return loader, state


def test_nemotron_h_mamba_layer_batches_all_small_tensors_tp1_and_tp2(monkeypatch):
    """Mamba layers coalesce norm, A_log, D, dt_bias, mixer.norm, and conv1d into 1 flush for TP=1 and TP=2."""
    monkeypatch.setattr(nemotron_weights, "persistent_copy", lambda t: t.clone())
    monkeypatch.setattr(nemotron_weights, "persistent_cat", lambda ts, dim=0: torch.cat(ts, dim=dim))

    cfg = _make_config(("mamba", "mamba"))

    # 1. TP=1 standard in_proj: 1 flush for all 7 tensors (no load_tensor / load_tensors calls).
    src0 = _mamba_tensors(0, cfg, split_in_proj=False, seed=7101)
    loader1, st1 = _make_cpu_loader(cfg, src0, rank=0, world_size=1)
    layer0 = loader1.load_layer(0)
    assert st1["flushes"] == 1
    assert st1["single_calls"] == [] and st1["batch_calls"] == []
    assert len(st1["queued"]) == 7
    assert torch.equal(layer0["norm"], src0[f"{nemotron_weights.PREFIX}.layers.0.norm.weight"])
    assert torch.equal(layer0["A"], -src0[f"{nemotron_weights.PREFIX}.layers.0.mixer.A_log"].float().exp())
    assert torch.equal(layer0["D"], src0[f"{nemotron_weights.PREFIX}.layers.0.mixer.D"])
    assert torch.equal(layer0["dt_bias"], src0[f"{nemotron_weights.PREFIX}.layers.0.mixer.dt_bias"])
    assert torch.equal(layer0["output_norm"], src0[f"{nemotron_weights.PREFIX}.layers.0.mixer.norm.weight"])
    assert torch.equal(layer0["convolution"], src0[f"{nemotron_weights.PREFIX}.layers.0.mixer.conv1d.weight"].squeeze(1))
    assert torch.equal(layer0["convolution_bias"], src0[f"{nemotron_weights.PREFIX}.layers.0.mixer.conv1d.bias"])

    # 2. TP=2 split_in_proj (rank 1): 1 flush for all 11 queued pieces (5 scalars/norms + 3 conv weight + 3 conv bias).
    src1 = _mamba_tensors(1, cfg, split_in_proj=True, seed=7111)
    loader2, st2 = _make_cpu_loader(cfg, src1, rank=1, world_size=2)
    layer1 = loader2.load_layer(1)
    assert st2["flushes"] == 1
    assert st2["single_calls"] == [] and st2["batch_calls"] == []
    assert len(st2["queued"]) == 11
    p1 = f"{nemotron_weights.PREFIX}.layers.1.mixer"
    assert torch.equal(layer1["A"], -src1[p1 + ".A_log"][4:8].float().exp())
    assert torch.equal(layer1["output_norm"], src1[p1 + ".norm.weight"][32:64])
    expected_conv = torch.cat((
        src1[p1 + ".conv1d.weight"][32:64],
        src1[p1 + ".conv1d.weight"][80:96],
        src1[p1 + ".conv1d.weight"][112:128],
    ), dim=0).squeeze(1)
    expected_bias = torch.cat((
        src1[p1 + ".conv1d.bias"][32:64],
        src1[p1 + ".conv1d.bias"][80:96],
        src1[p1 + ".conv1d.bias"][112:128],
    ), dim=0)
    assert torch.equal(layer1["convolution"], expected_conv)
    assert torch.equal(layer1["convolution_bias"], expected_bias)
    assert set(layer1["input"]) == {"gate", "xbc_dt"}

    # 3. Invalid geometry or missing split_in_proj fails before queueing/flushing.
    bad_geo = dict(src0)
    bad_geo[f"{nemotron_weights.PREFIX}.layers.0.mixer.D"] = torch.zeros((4,), dtype=torch.float32)
    bad_loader, bad_st = _make_cpu_loader(cfg, bad_geo)
    with pytest.raises(ValueError, match="Mamba parameter geometry differs"):
        bad_loader.load_layer(0)
    assert bad_st["flushes"] == 0 and bad_st["queued"] == []

    bad_split = dict(src1)
    del bad_split[p1 + ".dt_proj.weight"]
    bad_split_loader, bad_split_st = _make_cpu_loader(cfg, bad_split)
    with pytest.raises(ValueError, match="split Mamba input requires"):
        bad_split_loader.load_layer(1)
    assert bad_split_st["flushes"] == 0 and bad_split_st["queued"] == []


def test_nemotron_h_moe_and_attention_layers_batch_small_tensors(monkeypatch):
    """MoE layers coalesce norm + router + correction into 1 load_tensors call; attention keeps 1 norm load."""
    monkeypatch.setattr(nemotron_weights, "expert_format", lambda q, prefix: ("mxfp4", "a8"))
    cfg = _make_config(("attention", "moe"))

    # Attention layer: single norm load_tensor.
    p = nemotron_weights.PREFIX
    attn_src = {f"{p}.layers.0.norm.weight": torch.ones((64,), dtype=torch.bfloat16)}
    attn_loader, attn_st = _make_cpu_loader(cfg, attn_src)
    attn_layer = attn_loader.load_layer(0)
    assert attn_st["single_calls"] == [f"{p}.layers.0.norm.weight"]
    assert attn_st["batch_calls"] == []
    assert torch.equal(attn_layer["norm"], attn_src[f"{p}.layers.0.norm.weight"])

    # MoE layer: 1 load_tensors call for norm + router + correction (0 load_tensor calls).
    moe_src = _moe_tensors(1, cfg, seed=7201)
    moe_loader, moe_st = _make_cpu_loader(cfg, moe_src)
    moe_layer = moe_loader.load_layer(1)
    assert moe_st["single_calls"] == []
    assert moe_st["batch_calls"] == [(
        f"{p}.layers.1.norm.weight",
        f"{p}.layers.1.mixer.gate.weight",
        f"{p}.layers.1.mixer.gate.e_score_correction_bias",
    )]
    assert torch.equal(moe_layer["norm"], moe_src[f"{p}.layers.1.norm.weight"])
    assert torch.equal(moe_layer["router"], moe_src[f"{p}.layers.1.mixer.gate.weight"])
    assert torch.equal(moe_layer["correction"], moe_src[f"{p}.layers.1.mixer.gate.e_score_correction_bias"])

    # Bad router geometry fails fast before any transfer.
    bad_moe = dict(moe_src)
    bad_moe[f"{p}.layers.1.mixer.gate.weight"] = torch.zeros((4, 64), dtype=torch.bfloat16)
    bad_loader, bad_st = _make_cpu_loader(cfg, bad_moe)
    with pytest.raises(ValueError, match="router geometry differs"):
        bad_loader.load_layer(1)
    assert bad_st["single_calls"] == [] and bad_st["batch_calls"] == []


@cuda
def test_nemotron_h_load_layer_batched_flushes_on_disk_cuda(monkeypatch, tmp_path):
    """Exercise real on-disk safetensors DirectWeightLoader flush counts and parity for Mamba TP1/TP2 and MoE."""
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    monkeypatch.setattr(nemotron_weights, "expert_format", lambda q, prefix: ("mxfp4", "a8"))

    cfg = _make_config(("mamba", "moe"))
    sources = {}
    sources.update(_mamba_tensors(0, cfg, split_in_proj=False, seed=7301))
    sources.update(_moe_tensors(1, cfg, seed=7401))
    ckpt_dir = _save_indexed(tmp_path / "nemotron_h", sources)
    manifest = inspect_indexed_checkpoint(ckpt_dir)

    flushes = 0
    orig_enter = DirectWeightLoader.__enter__

    def _counting_enter(self):
        loader = orig_enter(self)
        orig_flush = loader._session.flush

        def _count():
            nonlocal flushes
            if loader._session.records:
                flushes += 1
            return orig_flush()

        loader._session.flush = _count
        return loader

    monkeypatch.setattr(DirectWeightLoader, "__enter__", _counting_enter)

    class _NemotronHarness(nemotron_weights.NemotronWeightLoader):
        def __init__(self, manifest, shard):
            DirectWeightLoader.__init__(self, manifest, device)
            self.config = cfg
            self.shard = shard
            self.nrv2_mock_mode = None
            self.expert_scale_compression = None
            self.expert_scale_scratch = {}

        _selected_names = DirectWeightLoader._selected_names

        @property
        def quantization(self):
            return {}

        def load_linear(self, prefix, **kw):
            return ("linear", prefix)

        def load_linear_group(self, prefixes, **kw):
            return ("linear_group", prefixes)

        def _resolve_nrv_expert_spec(self, mixer, prefixes):
            return None

        def load_fp4_experts(self, prefixes, **kw):
            return ("fp4_experts", len(prefixes))

    # 1. Mamba TP=1 (1 flush, down from 4) + MoE (1 flush, down from 2).
    p = nemotron_weights.PREFIX
    with _NemotronHarness(manifest, TensorParallelShard(0, 1)) as loader:
        flushes = 0
        m0 = loader.load_layer(0)
        torch.cuda.synchronize(device)
        assert flushes == 1
        assert torch.equal(m0["norm"].cpu(), sources[f"{p}.layers.0.norm.weight"])
        assert torch.allclose(m0["A"].cpu(), -sources[f"{p}.layers.0.mixer.A_log"].float().exp(), atol=1e-6, rtol=1e-6)
        assert torch.equal(m0["convolution"].cpu(), sources[f"{p}.layers.0.mixer.conv1d.weight"].squeeze(1))
        assert torch.equal(m0["convolution_bias"].cpu(), sources[f"{p}.layers.0.mixer.conv1d.bias"])

        flushes = 0
        e1 = loader.load_layer(1)
        torch.cuda.synchronize(device)
        assert flushes == 1
        assert torch.equal(e1["norm"].cpu(), sources[f"{p}.layers.1.norm.weight"])
        assert torch.equal(e1["router"].cpu(), sources[f"{p}.layers.1.mixer.gate.weight"])
        assert torch.equal(e1["correction"].cpu(), sources[f"{p}.layers.1.mixer.gate.e_score_correction_bias"])

    # 2. Mamba TP=2 rank 1 (1 flush, down from 5).
    with _NemotronHarness(manifest, TensorParallelShard(1, 2)) as loader:
        flushes = 0
        m0_tp2 = loader.load_layer(0)
        torch.cuda.synchronize(device)
        assert flushes == 1
        expected_conv = torch.cat((
            sources[f"{p}.layers.0.mixer.conv1d.weight"][32:64],
            sources[f"{p}.layers.0.mixer.conv1d.weight"][80:96],
            sources[f"{p}.layers.0.mixer.conv1d.weight"][112:128],
        ), dim=0).squeeze(1)
        assert torch.equal(m0_tp2["convolution"].cpu(), expected_conv)
        assert torch.allclose(
            m0_tp2["A"].cpu(),
            -sources[f"{p}.layers.0.mixer.A_log"][4:8].float().exp(),
            atol=1e-6,
            rtol=1e-6,
        )
