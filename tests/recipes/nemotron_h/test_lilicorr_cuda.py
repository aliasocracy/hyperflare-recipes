# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LiLiCorr checkpoint scores against independently decoded PyTorch computation."""

import gc
import os
from functools import partial
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                                reason="requires an explicitly assigned CUDA device")


@pytest.mark.parametrize("batch", [1, 4, 8])
@torch.no_grad()
def test_selector_returns_local_masked_logits(batch):
    from ignition.preparation.compilation import compile_forward
    from hyperflare_recipes.recipes.nemotron_h.lilicorr import PreparedLatticeSelector

    selector = object.__new__(PreparedLatticeSelector)
    selector.batch, selector.top_k, selector.slots = batch, 8, 7
    logits = torch.randn((batch, 8, 131072), device="cuda", dtype=torch.float32)
    features = torch.randn((batch, 7, 8, 8), device="cuda", dtype=torch.float32)
    predecessor = torch.zeros((batch, 7), device="cuda", dtype=torch.int64)
    ids = (torch.arange(56, device="cuda").view(1, 7, 8).expand(batch, -1, -1) * 101) % 131072
    logits[:, 1:].scatter_(2, ids, 2.0)
    unary, selected_ids = selector.prepare_shortlists(logits, features=features)
    selected_ids[:, 1:].copy_(ids)
    retained = torch.empty((batch, 7, 131072), device="cuda", dtype=torch.float32)

    def forward():
        for step in range(7):
            retained[:, step].copy_(selector.apply_shortlist(logits[:, step + 1], predecessor[:, step],
                step + 1, features, unary, selected_ids))

    compiled = compile_forward(forward)
    compiled()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled()
    for candidate in (0, 5, None):
        features.normal_()
        predecessor.copy_(torch.roll(selected_ids[:, 1:, candidate or 0], 1, 1))
        if candidate is None:
            predecessor.fill_(-1)
        retained.fill_(torch.nan)
        torch.cuda.synchronize()
        allocations = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocations
        expected = torch.full_like(retained, -torch.inf)
        for step in range(7):
            row = candidate if step and candidate is not None else 0
            expected[:, step].scatter_(1, selected_ids[:, step + 1], features[:, step, row])
        torch.testing.assert_close(retained, expected, rtol=0, atol=0)


def reference(weights, config, tokens, logp, passed, anchor, valid):
    b, slots, k, _ = tokens.shape
    d = config.text["dflash_config"]
    h, heads = d["lilicorr_hidden_size"], d["lilicorr_num_heads"]

    def linear(x, prefix):
        weight, scale = weights[prefix + ".weight"]
        bias = weights.get(prefix + ".bias")
        if isinstance(scale, float):
            return F.linear(x, weight, bias)
        result = (F.linear(x.float(), weight.float()) * scale).bfloat16()
        return result if bias is None else result + bias

    def norm(x, prefix):
        return F.rms_norm(x, (h,), weights[prefix + ".weight"][0], config.text["rms_norm_eps"])

    def mlp(x, prefix):
        return linear(F.silu(linear(x, prefix + ".up_proj")), prefix + ".down_proj")

    rank = torch.arange(k, device=tokens.device).float()
    features = torch.stack((logp, logp.exp(), logp - logp.amax(-1, keepdim=True),
        (rank / (k - 1)).expand_as(logp), (rank == 0).float().expand_as(logp)), -1).bfloat16()
    features = F.layer_norm(features, (5,), weights["feature_norm.weight"][0], weights["feature_norm.bias"], 1e-5)
    x = linear(tokens, "token_proj") + linear(passed, "pass_hidden_proj")[:, :, None]
    x = x + mlp(features, "feature_mlp")
    x = x + weights["slot_embedding"][:, 0, :slots]
    x = x + weights["rank_embedding"][:, 0]
    x = x.view(b, slots * k, h)
    sid = torch.arange(slots, device=tokens.device).repeat_interleave(k)
    relative = sid[:, None] - sid[None]
    bias = weights["relative_slot_bias"][:, relative + config.block_size - 1]
    bias = bias + (relative == 0).bfloat16()[None] * weights["same_slot_bias"][:, None, None]
    for i in range(d["lilicorr_num_layers"]):
        p = f"layers.{i}."
        qkv = F.linear(norm(x, p + "attn_norm"), weights[p + "attn.in_proj_weight"], weights[p + "attn.in_proj_bias"])
        q, key, v = (t.view(b, slots * k, heads, h // heads).transpose(1, 2) for t in qkv.chunk(3, -1))
        attended = F.scaled_dot_product_attention(q, key, v, attn_mask=bias[None]).transpose(1, 2).reshape_as(x)
        x = x + linear(attended, p + "attn.out_proj")
        x = x + mlp(norm(x, p + "mlp_norm"), p + "mlp")
    x = norm(x, "output_norm").view(b, slots, k, h)
    a = norm(linear(anchor, "context_proj") * valid[:, None].bfloat16(), "anchor_norm")
    w = weights["factor_input_proj.weight"][0]
    wx, wa, wc = w.split(h, -1)
    pre = F.linear(x, wx, weights["factor_input_proj.bias"]) + F.linear(a[:, None, None], wa)
    pre = pre + F.linear(x * a[:, None, None], wc)
    f = F.silu(pre)
    out = F.normalize(linear(f, "out_head"), dim=-1, eps=d["lilicorr_vector_eps"])
    incoming = F.normalize(linear(f, "in_head"), dim=-1, eps=d["lilicorr_vector_eps"])
    a = F.normalize(linear(a, "anchor_out_head"), dim=-1, eps=d["lilicorr_vector_eps"])
    first = (a[:, None] * incoming[:, 0]).sum(-1).float() * d["lilicorr_logit_scale"]
    pairs = torch.matmul(out[:, :-1], incoming[:, 1:].transpose(-1, -2)).float() * d["lilicorr_logit_scale"]
    return torch.cat((first[:, None, None].expand(-1, 1, k, -1), pairs), 1)


@pytest.mark.parametrize("batch,slots", [(1, 1), (1, 7), (3, 7), (4, 7)])
@torch.no_grad()
def test_checkpoint_lattice_scores(batch, slots, tmp_path):
    from b12x.preparation import PreparationSession
    from safetensors import safe_open
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from ignition.preparation.compile_pool import CompilePool
    from ignition.preparation.scratch import ScratchArena
    from hyperflare_recipes.recipes.nemotron_h.config import ModelConfig
    from hyperflare_recipes.recipes.nemotron_h.draft_config import DraftConfig
    from hyperflare_recipes.recipes.nemotron_h.draft_weights import DraftWeightLoader
    from hyperflare_recipes.recipes.nemotron_h.lilicorr import PreparedLattice
    from hyperflare_recipes.reference.qwen38_quant import decode_nvfp4

    target = Path(os.environ.get("FLARE_NEMOTRON_CHECKPOINT", "/data/models/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB"))
    path = Path(os.environ.get("FLARE_LILICORR_CHECKPOINT", str(target) + "-LiLiCorr"))
    if not target.is_dir() or not path.is_dir():
        pytest.skip("requires the Nemotron Bolt target and LiLiCorr checkpoints")
    config = DraftConfig.load(path, ModelConfig.load(target))
    manifest = inspect_indexed_checkpoint(path)
    with DraftWeightLoader(manifest, "cuda:0", prefixes=("lilicorr.",)) as loader:
        weights = loader.lattice(config)
    raw = {}
    with safe_open(path / "model.safetensors", framework="pt", device="cuda:0") as reader:
        for name in reader.keys():
            if name.startswith("lilicorr."):
                raw[name.removeprefix("lilicorr.")] = reader.get_tensor(name)
    references = {}
    for name, value in raw.items():
        if name.endswith(".weight"):
            prefix = name.removesuffix(".weight")
            references[name] = ((decode_nvfp4(value, raw[prefix + ".weight_scale"],
                torch.ones_like(raw[prefix + ".weight_scale_2"])).bfloat16(), raw[prefix + ".weight_scale_2"])
                if value.dtype == torch.uint8 else (value, 1.))
        elif not name.endswith(("weight_scale", "weight_scale_2")):
            references[name] = value
    torch.manual_seed(817)
    tokens = torch.randn((batch, slots, 8, 4096), device="cuda", dtype=torch.bfloat16) * .2
    passed = torch.randn((batch, slots, 4096), device="cuda", dtype=torch.bfloat16) * .2
    anchor = torch.randn((batch, 4096), device="cuda", dtype=torch.bfloat16) * .2
    logp = torch.randn((batch, slots, 8), device="cuda").log_softmax(-1) - 2
    valid = torch.arange(batch, device="cuda") % 2 == 0
    with PreparationSession(device="cuda:0", autotune=False) as session:
        arena = ScratchArena("cuda:0")
        lattice = PreparedLattice(weights, config, tokens, logp, passed, anchor, session=session,
            name="lilicorr", workspace=arena)
        lattice.functional(session=session)
        arena.finalize()
        operation = partial(lattice, tokens, logp, passed, anchor, valid)
        path = tmp_path / "lattice.bin"
        with CompilePool(tokens.device) as compiler:
            compiler.submit(operation, path).result()
        with path.open("rb") as file:
            artifact = torch.compiler.load_compiled_function(file)
        forward = lambda: artifact(operation)
        forward()
        session.freeze()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            actual = forward()
        for _ in range(2):
            tokens.normal_(std=.2)
            valid.logical_not_()
            gc.collect()
            torch.cuda.synchronize()
            allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
            expected = reference(references, config, tokens, logp, passed, anchor, valid)
            error = (actual - expected).norm() / expected.norm()
            assert error < .03, error.item()
            torch.testing.assert_close(actual, expected, rtol=.05, atol=.06)


@pytest.mark.parametrize("batch", [1, 4])
@torch.no_grad()
def test_fused_lattice_draft_walk_matches_sequential_proposals(batch):
    """Verify fused_lattice_draft_walk matches 7-step PreparedDraftDistribution bit-for-bit."""
    from hyperflare_recipes.components.draft_sampling import (
        DRAFT_CANDIDATES,
        PreparedDraftBlockBroadcast,
        PreparedDraftDistribution,
        can_fused_lattice_draft_walk,
        fused_lattice_draft_walk,
    )
    from ignition.components.sampling import DeviceRequestState, RUNNING

    depth, k, vocab, cap = 7, 8, 4096, max(8, batch * 2)
    req = DeviceRequestState.allocate("cuda", vocab_size=vocab, capacity=cap)
    req.status.fill_(RUNNING)
    req.generation.copy_(torch.arange(1, cap + 1, device="cuda", dtype=req.generation.dtype))
    temps = [0.0, 0.7, 1.2, 0.9][:batch]
    top_ps = [1.0, 0.85, 0.95, 0.5][:batch]
    min_ps = [0.0, 0.05, 0.0, 0.1][:batch]
    reps = [1.0, 1.15, 1.0, 1.2][:batch]
    pres = [0.0, 0.1, 0.0, 0.2][:batch]
    freqs = [0.0, 0.05, 0.0, 0.1][:batch]
    req.parameters[:batch, 0] = torch.tensor(temps, device="cuda")
    req.parameters[:batch, 1] = torch.tensor(top_ps, device="cuda")
    req.parameters[:batch, 2] = torch.tensor(min_ps, device="cuda")
    req.parameters[:batch, 3] = torch.tensor(reps, device="cuda")
    req.parameters[:batch, 4] = torch.tensor(pres, device="cuda")
    req.parameters[:batch, 5] = torch.tensor(freqs, device="cuda")
    req.top_k[:batch] = torch.tensor([0, 6, 4, 8][:batch], device="cuda", dtype=req.top_k.dtype)
    req.grammar_enabled[:batch] = torch.tensor([False, True, False, True][:batch], device="cuda")
    req.grammar_mask.fill_(-1)
    if batch > 1:
        req.grammar_mask[1, 0] = 0x55555555
        req.histogram[1, :64] = 2

    torch.manual_seed(1234 + batch)
    scores = torch.randn((batch, depth, k, k), device="cuda", dtype=torch.float32) * 3.0
    ids = torch.stack([torch.stack([torch.randperm(64, device="cuda")[:k] for _ in range(depth)]) for _ in range(batch)])
    initial_pred = torch.arange(1, batch + 1, device="cuda", dtype=torch.int64)
    slots = torch.arange(batch, device="cuda", dtype=torch.int32)
    generations = req.generation[:batch].clone()
    live_rows = torch.tensor([batch], device="cuda", dtype=torch.int32)
    seed = torch.arange(100, 100 + batch, device="cuda", dtype=torch.int64)
    base_offset = torch.arange(10, 10 + 10 * batch, 10, device="cuda", dtype=torch.int64)

    layout = PreparedDraftBlockBroadcast.broadcast_layout(batch, depth, support_width=DRAFT_CANDIDATES, compact=False)
    block_fused = {key: torch.empty(shape, dtype=dtype, device="cuda") for key, (shape, dtype) in layout.items()}
    assert can_fused_lattice_draft_walk(scores, ids, initial_pred, req, slots, generations, live_rows, seed, base_offset, block_fused)
    fused_lattice_draft_walk(scores, ids, initial_pred, req, slots, generations, live_rows, seed, base_offset, block_fused)

    drafts_ref = torch.zeros((batch, depth), device="cuda", dtype=torch.int64)
    logits_dummy = torch.zeros((batch, 1, vocab), device="cuda", dtype=torch.float32)
    sampled_buf = torch.zeros((batch,), device="cuda", dtype=torch.int64)
    offset_buf = torch.zeros((batch,), device="cuda", dtype=torch.int64)
    prev = initial_pred.clone()
    for t in range(depth):
        if t == 0:
            step_scores = scores[:, 0, 0]
        else:
            prev_idx = (ids[:, t - 1] == prev[:, None]).int().argmax(-1)
            step_scores = scores[torch.arange(batch, device="cuda"), t, prev_idx]
        dist = PreparedDraftDistribution(
            logits_dummy, req, slots, generations, live_rows, drafts_ref,
            prefix_offset=t, seed=seed, offset=offset_buf, sampled=sampled_buf,
        )
        sup_ids = torch.empty((batch, DRAFT_CANDIDATES), dtype=torch.int64, device="cuda")
        sup_probs = torch.empty((batch, DRAFT_CANDIDATES), dtype=torch.float32, device="cuda")
        dist.proposal.bind_support(sup_ids, sup_probs, write_dense=False)
        dist.bind_shortlist_scores(step_scores, ids[:, t])
        dist.prepare()
        offset_buf.copy_(base_offset + 4 * t)
        dist()
        torch.testing.assert_close(block_fused["sampled"][t], sampled_buf, rtol=0, atol=0)
        torch.testing.assert_close(block_fused["valid"][t], dist.valid.squeeze(-1), rtol=0, atol=0)
        torch.testing.assert_close(block_fused["support_ids"][t], sup_ids, rtol=0, atol=0)
        torch.testing.assert_close(block_fused["support_probabilities"][t], sup_probs, rtol=1e-5, atol=1e-6)
        drafts_ref[:, t].copy_(sampled_buf)
        prev = sampled_buf.clone()


@pytest.mark.parametrize(
    "batch,seq,heads,head_dim",
    [
        (1, 120, 8, 128),
        (4, 120, 8, 128),
        (2, 128, 8, 128),
        (2, 112, 8, 64),
        (2, 56, 8, 128),
    ],
)
@torch.no_grad()
def test_lattice_attention_q_tiled_parity_graph_and_sass(batch, seq, heads, head_dim):
    import math
    import re
    import shutil
    import subprocess
    import tempfile
    import triton
    from hyperflare_recipes.recipes.nemotron_h.lilicorr import (
        _lattice_attention_kernel,
        _lattice_attention_launch_config,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    hidden = heads * head_dim
    seq_pad = max(16, triton.next_power_of_2(seq))
    block_q, num_warps = _lattice_attention_launch_config(seq_pad, head_dim)
    q_tiles = triton.cdiv(seq, block_q)
    scale = 1.0 / math.sqrt(head_dim)

    torch.manual_seed(900 + batch * 17 + seq + head_dim)
    qkv = torch.randn((batch * seq, 3 * hidden), device=device, dtype=torch.bfloat16) * 0.25
    bias = torch.randn((1, heads, seq, seq), device=device, dtype=torch.bfloat16) * 0.25
    out = torch.empty((batch * seq, hidden), device=device, dtype=torch.bfloat16)

    def _run():
        return _lattice_attention_kernel[(batch, heads, q_tiles)](
            qkv,
            bias,
            out,
            qkv.stride(0),
            bias.stride(1),
            out.stride(0),
            SEQ=seq,
            SEQ_PAD=seq_pad,
            BLOCK_Q=block_q,
            HEADS=heads,
            HEAD_DIM=head_dim,
            SCALE=scale,
            num_warps=num_warps,
            enable_fp_fusion=False,
        )

    compiled = _run()
    torch.cuda.synchronize(device)

    def _sdpa_ref(qkv_in: torch.Tensor, bias_in: torch.Tensor) -> torch.Tensor:
        view = qkv_in.view(batch, seq, 3, heads, head_dim)
        q_t, k_t, v_t = (view[:, :, i].transpose(1, 2) for i in range(3))
        return (
            F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=bias_in)
            .transpose(1, 2)
            .reshape(batch * seq, hidden)
        )

    expected = _sdpa_ref(qkv, bias)
    torch.testing.assert_close(out, expected, rtol=1e-2, atol=2e-3)

    # Stream-synced CUDA graph capture and replay with mutated inputs.
    capture_stream = torch.cuda.Stream(device=device)
    capture_stream.wait_stream(torch.cuda.current_stream(device))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(capture_stream):
        with torch.cuda.graph(graph, stream=capture_stream):
            _run()
    capture_stream.synchronize()

    qkv.normal_(std=0.25)
    bias.normal_(std=0.25)
    out.fill_(float("nan"))
    torch.cuda.current_stream(device).synchronize()
    alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
    with torch.cuda.stream(capture_stream):
        graph.replay()
    capture_stream.synchronize()
    assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == alloc_before
    torch.testing.assert_close(out, _sdpa_ref(qkv, bias), rtol=1e-2, atol=2e-3)

    # Verify zero stack spills on the tiled production (SEQ_PAD=128, HEAD_DIM=128) cubin.
    if seq_pad >= 128 and head_dim >= 128:
        cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
        if os.path.isfile(cuobjdump):
            with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
                f.write(compiled.asm["cubin"])
                f.flush()
                ru = subprocess.run(
                    [cuobjdump, "--dump-resource-usage", f.name],
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout
                sass = subprocess.run(
                    [cuobjdump, "--dump-sass", f.name],
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout
            m_stk = re.search(r"STACK:(\d+)", ru)
            assert m_stk is not None and int(m_stk.group(1)) == 0, ru
            ops = re.findall(r"\*/\s*(?:@!?P\d+\s+)?([A-Z0-9_.]+)", sass)
            assert sum(1 for o in ops if o.startswith("LDL")) == 0
            assert sum(1 for o in ops if o.startswith("STL")) == 0
