# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph operator and MoE strategy profiler for Inkling-2-Small Parallax on SM103 GB300.

Loads Layer 0 (local sliding-window attention, window=1024, plus all 384 NVFP4-CSF SiTU experts),
Layer 5 (global attention, causal convolutions, norms, and router weights), vocabulary matrices,
and DSpark 5-layer draft weights onto an NVIDIA GB300 with Grace HOST_NUMA expert storage.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import gc
import json
import os
from pathlib import Path
from statistics import median
import time
from typing import Any, Callable

SNAP_DEFAULT = Path("/data/checkpoints/Inkling-2-Small-NVFP4-CSF")
KCACHE_DEFAULT = Path("/data/checkpoints/flare-research/kernels-sm103")
OUT_DEFAULT = Path(
    "/home/jasonc/.gemini/antigravity-cli/brain/abb9f92a-5d76-4667-87f8-4d176dbd339d/scratch/inkling2_gb300_profile.json"
)


def _configure_environment(kernel_cache: Path) -> None:
    venv_bin = "/home/jasonc/venvs/flare-sm103/bin"
    cuda_bin = "/usr/local/cuda/bin"
    cur_path = os.environ.get("PATH", "")
    os.environ["PATH"] = f"{venv_bin}:{cuda_bin}:{cur_path}"
    os.environ.setdefault("CUTE_DSL_ARCH", "sm_103a")

    from ignition import runtime_patches
    from ignition.cli.environment import flashinfer_workspace

    os.environ.update({
        "B12X_COMPILE_CACHE_DIR": str(kernel_cache / "b12x"),
        "FLASHINFER_WORKSPACE_BASE": str(flashinfer_workspace(kernel_cache)),
        "TRITON_CACHE_DIR": str(kernel_cache / "triton"),
        "TORCHINDUCTOR_CACHE_DIR": str(kernel_cache / "inductor"),
    })
    runtime_patches.apply()


def _load_selected_parallax_weights(
    snapshot: Path,
    device,
    *,
    parallax,
    storage,
):
    """Load vocabulary, DSpark draft weights, Layer 0 (with 384 NVFP4-CSF experts), and Layer 5 dense/router weights."""
    import torch
    from hyperflare_recipes.components.inkling2_sm103_attention import shift_rel_proj
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.components.sm103_nvfp4_csf_moe import IndexedShardReader as _ShardReader
    from hyperflare_recipes.recipes.inkling2.attention import Columns, fuse_projections
    from hyperflare_recipes.recipes.inkling2.config import ModelConfig, TEXT_PREFIX
    from hyperflare_recipes.recipes.inkling2.dspark_weights import DraftWeights
    from hyperflare_recipes.recipes.inkling2.weights import scaled_query
    from hyperflare_recipes.recipes.inkling2_parallax.weights import (
        ParallaxLayerWeights,
        ParallaxModelWeights,
        Sm103AttentionWeights,
        _trtllm_row_permutations,
        load_inkling2_parallax_layer_experts,
    )
    from ignition.preparation.persistent import allocated_tensor_bytes, persistent_copy, persistent_zeros

    config = ModelConfig.load(snapshot)
    c = config.text
    shard = TensorParallelShard(0, 1)
    before = allocated_tensor_bytes(device)
    w13_perm, s13_perm_np, w2_perm, s2_perm_np = _trtllm_row_permutations(c.hidden, c.intermediate)

    reader = _ShardReader(snapshot)
    loaded_layers: dict[int, ParallaxLayerWeights] = {}
    try:
        def load_dev(name: str, dtype: torch.dtype | None = None) -> torch.Tensor:
            t = reader.tensor(name)
            if dtype is not None and t.dtype != dtype:
                t = t.to(dtype)
            return persistent_copy(t.to(device=device, non_blocking=True).contiguous())

        first, last = shard.padded_partition(c.vocabulary, alignment=64)
        stop = min(last, c.vocabulary)

        def load_vocab(name: str) -> torch.Tensor:
            buf = persistent_zeros((last - first, c.hidden), dtype=torch.bfloat16, device=device)
            src = reader.tensor(name)[first:stop].to(device=device, dtype=torch.bfloat16)
            buf[: stop - first].copy_(src)
            return buf

        t0_all = time.monotonic()
        embedding = load_vocab(TEXT_PREFIX + ".embed_tokens.weight")
        unembedding = load_vocab("lm_head.weight")
        final_norm = load_dev(TEXT_PREFIX + ".norm.weight")
        embedding_norm = load_dev(TEXT_PREFIX + ".embed_norm.weight")
        output_query = scaled_query(reader.tensor(TEXT_PREFIX + ".final_input.query").to(device), c.hidden)

        l0_experts = None
        for idx in (0, 5):
            t_l = time.monotonic()
            prefix = f"{TEXT_PREFIX}.layers.{idx}"
            a = prefix + ".self_attn"
            local = c.local(idx)
            placed = {
                "query": reader.tensor(a + ".q_proj.weight").to(device=device, dtype=torch.bfloat16),
                "output_gate": reader.tensor(a + ".gate_proj.weight").to(device=device, dtype=torch.bfloat16),
                "key": reader.tensor(a + ".k_proj.weight").to(device=device, dtype=torch.bfloat16),
                "value": reader.tensor(a + ".v_proj.weight").to(device=device, dtype=torch.bfloat16),
                "relative_query": reader.tensor(a + ".r_proj.weight").to(device=device, dtype=torch.bfloat16),
                "sink": reader.tensor(a + ".sink_proj.weight").to(device=device, dtype=torch.bfloat16),
            }
            if local:
                key_conv = load_dev(a + ".k_sconv.conv1d.weight")
                val_conv = load_dev(a + ".v_sconv.conv1d.weight")
                norms = (load_dev(prefix + ".input_layernorm.weight"),)
            else:
                key_conv = load_dev(a + ".k_sconv.static_weight")
                val_conv = load_dev(a + ".v_sconv.static_weight")
                placed["key_convolution_dynamic"] = reader.tensor(a + ".k_sconv.weight_proj").to(
                    device=device, dtype=torch.bfloat16
                )
                placed["value_convolution_dynamic"] = reader.tensor(a + ".v_sconv.weight_proj").to(
                    device=device, dtype=torch.bfloat16
                )
                norms = tuple(load_dev(prefix + f".{n}_input_layernorm.weight") for n in ("q", "k", "v"))

            cols = Columns.of(local, c.heads, c.kv_heads, c.head_dim, c.convolution_width, separate_inputs=False)
            fused_projs = fuse_projections(placed, cols, local=local)
            del placed

            rel_proj = reader.tensor(a + ".rel_logits_proj.proj").to(device=device, dtype=torch.bfloat16)
            shifted_rel = persistent_copy(shift_rel_proj(rel_proj, is_local=local))
            del rel_proj

            attn_w = Sm103AttentionWeights(
                projections=fused_projs,
                query_clip_scale=load_dev(a + ".q_l2_clip.scale"),
                relative_clip_scale=load_dev(a + ".rel_l2_clip.scale"),
                shifted_rel_proj=shifted_rel,
                key_convolution=key_conv,
                value_convolution=val_conv,
                output=load_dev(a + ".o_proj.weight", torch.bfloat16),
            )
            if idx == 0:
                experts = load_inkling2_parallax_layer_experts(
                    reader=reader,
                    layer_idx=0,
                    num_experts=c.experts,
                    hidden_size=c.hidden,
                    intermediate_size=c.intermediate,
                    parallax=parallax,
                    storage=storage,
                    device=device,
                    w13_perm=w13_perm,
                    s13_perm_np=s13_perm_np,
                    w2_perm=w2_perm,
                    s2_perm_np=s2_perm_np,
                )
                l0_experts = experts
            else:
                assert l0_experts is not None
                experts = l0_experts

            router = load_dev(prefix + ".mlp.gate.weight")
            correction = load_dev(prefix + ".mlp.gate.e_score_correction_bias", torch.float32)
            attn_conv = load_dev(prefix + ".post_attention_convolution.conv1d.weight")
            mlp_conv = load_dev(prefix + ".post_mlp_convolution.conv1d.weight")
            mlp_norm = load_dev(prefix + ".post_attention_layernorm.weight")
            attn_query = (
                None
                if idx == 0
                else scaled_query(reader.tensor(prefix + ".attention_input.query").to(device), c.hidden)
            )
            mlp_query = scaled_query(reader.tensor(prefix + ".mlp_input.query").to(device), c.hidden)
            loaded_layers[idx] = ParallaxLayerWeights(
                attention=attn_w,
                experts=experts,
                router=router,
                correction=correction,
                attention_convolution=attn_conv,
                mlp_convolution=mlp_conv,
                input_norms=norms,
                mlp_norm=mlp_norm,
                attention_query=attn_query,
                mlp_query=mlp_query,
            )
            print(
                f"  Loaded layer {idx} ({'local+384 experts' if idx == 0 else 'global+router'}) "
                f"in {time.monotonic() - t_l:.2f}s",
                flush=True,
            )
    finally:
        reader.close()

    t_d = time.monotonic()
    draft = DraftWeights.load(
        snapshot,
        config,
        device,
        shard,
        target_head=unembedding,
        draft_head_quantization="nvfp4",
        markov_head_quantization="nvfp4",
    )
    print(f"  Loaded DSpark 5-layer draft + NVFP4 heads in {time.monotonic() - t_d:.2f}s", flush=True)
    torch.cuda.synchronize(device)
    total_load_s = time.monotonic() - t0_all

    model_weights = ParallaxModelWeights(
        config=config,
        parallax=parallax,
        shard=shard,
        layers=(loaded_layers[0], loaded_layers[5]),
        embedding=embedding,
        embedding_norm=embedding_norm,
        final_norm=final_norm,
        output_query=output_query,
        unembedding=unembedding,
        allocated_bytes=allocated_tensor_bytes(device) - before,
        draft=draft,
    )
    return model_weights, loaded_layers, total_load_s


class GraphTimer:
    """Capture and replay operations as CUDA graphs on compute_stream."""

    def __init__(self, compute_stream, graph_pool, l2_flush_buf, device):
        import torch

        self.stream = compute_stream
        self.pool = graph_pool
        self.l2_flush = l2_flush_buf
        self.device = device
        self.start_ev = torch.cuda.Event(enable_timing=True)
        self.end_ev = torch.cuda.Event(enable_timing=True)
        self.sync_ev = torch.cuda.Event(enable_timing=False)

    def measure(
        self,
        fn: Callable[[], Any],
        *,
        warmup: int = 8,
        iters_cold: int = 20,
        iters_warm: int = 30,
    ) -> dict[str, float]:
        import torch

        with torch.cuda.stream(self.stream):
            for _ in range(2):
                fn()
            self.stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.pool, stream=self.stream):
                fn()
            self.stream.synchronize()

            for _ in range(warmup):
                graph.replay()
            self.stream.synchronize()

            self.start_ev.record(self.stream)
            for _ in range(iters_warm):
                graph.replay()
            self.end_ev.record(self.stream)
            self.end_ev.synchronize()
            warm_us = (self.start_ev.elapsed_time(self.end_ev) * 1000.0) / float(iters_warm)

            cold_samples: list[float] = []
            for i in range(3 + iters_cold):
                self.l2_flush.zero_()
                self.start_ev.record(self.stream)
                graph.replay()
                self.end_ev.record(self.stream)
                self.end_ev.synchronize()
                if i >= 3:
                    cold_samples.append(self.start_ev.elapsed_time(self.end_ev) * 1000.0)
            cold_us = float(median(cold_samples))

            graph.reset()
            del graph

        return {
            "cold_l2_us": round(cold_us, 2),
            "warm_l2_us": round(warm_us, 2),
            "cold_48L_ms": round(cold_us * 48.0 / 1000.0, 3),
            "warm_48L_ms": round(warm_us * 48.0 / 1000.0, 3),
        }

    def measure_with_live_mover(
        self,
        mover,
        worker_stream,
        stager,
        fn: Callable[[], Any],
        *,
        warmup: int = 4,
        iters_cold: int = 10,
        iters_warm: int = 12,
        prime_fn: Callable[[], Any] | None = None,
        drain_fn: Callable[[], Any] | None = None,
    ) -> dict[str, float]:
        """Deadlock-free live persistent-worker timing: capture while stopped, replay-only while live."""
        import torch

        # 1. Warmup & capture ALL graphs BEFORE starting persistent worker (worker_running == 0).
        with torch.cuda.stream(self.stream):
            for _ in range(2):
                if prime_fn is not None:
                    prime_fn()
                fn()
                if drain_fn is not None:
                    drain_fn()
        self.stream.synchronize()

        g_prime = None
        if prime_fn is not None:
            g_prime = torch.cuda.CUDAGraph()
            with torch.cuda.stream(self.stream), torch.cuda.graph(g_prime, pool=self.pool, stream=self.stream):
                prime_fn()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(self.stream), torch.cuda.graph(graph, pool=self.pool, stream=self.stream):
            fn()

        g_drain = None
        if drain_fn is not None:
            g_drain = torch.cuda.CUDAGraph()
            with torch.cuda.stream(self.stream), torch.cuda.graph(g_drain, pool=self.pool, stream=self.stream):
                drain_fn()

        torch.cuda.synchronize(self.device)
        stager.reset_state()
        mover.reset_runtime_state()
        mover.reset_stop_flag()

        # 2. Launch persistent 8-SM worker on worker_stream; ZERO allocations / Stream-0 ops until stopped!
        with torch.cuda.stream(worker_stream):
            mover.launch_worker(stream_handle=int(worker_stream.cuda_stream))
        time.sleep(0.025)

        cold_samples: list[float] = []
        warm_us = 0.0
        try:
            with torch.cuda.stream(self.stream):
                if g_prime is not None:
                    g_prime.replay()
                    self.sync_ev.record(self.stream)
                    self.sync_ev.synchronize()

                for _ in range(warmup):
                    graph.replay()
                self.sync_ev.record(self.stream)
                self.sync_ev.synchronize()

                self.start_ev.record(self.stream)
                for _ in range(iters_warm):
                    graph.replay()
                self.end_ev.record(self.stream)
                self.end_ev.synchronize()
                warm_us = (self.start_ev.elapsed_time(self.end_ev) * 1000.0) / float(iters_warm)

                for i in range(2 + iters_cold):
                    self.l2_flush.zero_()
                    self.start_ev.record(self.stream)
                    graph.replay()
                    self.end_ev.record(self.stream)
                    self.end_ev.synchronize()
                    if i >= 2:
                        cold_samples.append(self.start_ev.elapsed_time(self.end_ev) * 1000.0)

                if g_drain is not None:
                    g_drain.replay()
                    self.sync_ev.record(self.stream)
                    self.sync_ev.synchronize()
        finally:
            mover.signal_stop()
            worker_stream.synchronize()

        graph.reset()
        if g_prime is not None:
            g_prime.reset()
        if g_drain is not None:
            g_drain.reset()

        cold_us = float(median(cold_samples))
        return {
            "cold_l2_us": round(cold_us, 2),
            "warm_l2_us": round(warm_us, 2),
            "cold_48L_ms": round(cold_us * 48.0 / 1000.0, 3),
            "warm_48L_ms": round(warm_us * 48.0 / 1000.0, 3),
        }


def _build_real_token_ids(snapshot: Path, count: int, device):
    import torch
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    corpus = (
        "Distributed heterogeneous LLM serving on NVIDIA Grace-Blackwell GB300 SM103 combines "
        "high-bandwidth HBM3e hot expert pools with coherent NVLink-C2C Grace LPDDR5X host memory. "
        "def binary_search_bounds(arr: list[int], target: int) -> tuple[int, int]:\n"
        "    lo, hi = 0, len(arr)\n"
        "    while lo < hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if arr[mid] < target: lo = mid + 1\n"
        "        else: hi = mid\n"
        "    return lo, hi\n"
        "Theorem: Let A be a symmetric positive-definite operator on R^n with eigenvalues "
        "0 < lambda_1 <= ... <= lambda_n. Conjugate gradient converges in at most n exact steps, "
        "with error bounded by 2 * ((sqrt(kappa) - 1) / (sqrt(kappa) + 1))^k. "
        "In CUDA Green Contexts, 8 streaming multiprocessors run a persistent 1D-TMA mover "
        "under Dekker epoch-RCU synchronization while 144 compute SMs execute FlashAttention-4 "
        "and TensorRT-LLM NVFP4 block-scaled SiTU MoE grouped GEMMs.\n"
    )
    ids: list[int] = []
    idx = 0
    while len(ids) < count:
        chunk_ids = tok.encode(f"[Section {idx}] " + corpus).ids
        ids.extend(chunk_ids)
        idx += 1
    return torch.tensor(ids[:count], dtype=torch.int64, device=device)


def _set_layer_hbm_residency(layer_experts, resident_experts: list[int] | tuple[int, ...], scale_scratch, csf_ext) -> None:
    """Install exact resident_experts into HBM slots [0..len(resident_experts)) while worker is stopped."""
    import torch

    tier = layer_experts.host_tier
    device = layer_experts.w13_hbm.device
    E = layer_experts.num_experts
    slots = layer_experts.hbm_slots
    res = [int(e) for e in resident_experts]
    assert len(res) == len(set(res)) and len(res) < slots

    slot_map = [-1] * E
    slot_owner = [-1] * slots
    for s, e in enumerate(res):
        slot_map[e] = s
        slot_owner[s] = e

    idx_cpu = torch.tensor(res, dtype=torch.long)
    n_res = len(res)
    layer_experts.w13_hbm[:n_res].copy_(tier.w13_host[idx_cpu], non_blocking=True)
    layer_experts.w2_hbm[:n_res].copy_(tier.w2_host[idx_cpu], non_blocking=True)
    layer_experts.scalars_hbm[:n_res].copy_(tier.scalars_host[idx_cpu], non_blocking=True)
    assert tier.csf_host is not None
    layer_experts.csf_hbm[:n_res].copy_(tier.csf_host[idx_cpu], non_blocking=True)
    tier.live_slot_map.copy_(torch.tensor(slot_map, dtype=torch.int32, device=device))
    tier.slot_owner.copy_(torch.tensor(slot_owner, dtype=torch.int32, device=device))
    tier.layer_epoch.zero_()

    rows13, cols13 = 2 * layer_experts.intermediate_size, layer_experts.hidden_size // 16
    rows2, cols2 = layer_experts.hidden_size, layer_experts.intermediate_size // 16
    dummy = torch.zeros((1,), dtype=torch.int32, device=device)
    csf_ext.launch_expand_nvfp4_csf_rows(
        layer_experts.csf_hbm, layer_experts.csf_row_bytes,
        scale_scratch.hbm_w13_scale, rows13, cols13,
        scale_scratch.hbm_w2_scale, rows2, cols2,
        dummy, dummy, dummy, slots, True,
    )
    torch.cuda.synchronize(device)


def _calibrate_residency_for_hit_rate(
    top8_ids: "torch.Tensor",
    num_experts: int,
    hbm_active_slots: int,
    target_hit_rate: float = 0.98,
) -> tuple[list[int], float]:
    """Select hbm_active_slots experts achieving closest to target_hit_rate on empirical top8_ids."""
    import torch

    counts = torch.bincount(top8_ids.reshape(-1), minlength=num_experts).cpu().tolist()
    total_routes = int(top8_ids.numel())
    ranked = sorted(range(num_experts), key=lambda e: (-counts[e], e))
    resident = set(ranked[:hbm_active_slots])
    cur_hits = sum(counts[e] for e in resident)
    target_hits = int(round(total_routes * target_hit_rate))

    cold_pool = [e for e in reversed(ranked[hbm_active_slots:])]
    if cur_hits > target_hits:
        res_sorted_asc = sorted(resident, key=lambda e: (counts[e], e))
        for cold_e in cold_pool:
            if cur_hits <= target_hits:
                break
            best_r = None
            best_err = abs(cur_hits - target_hits)
            for r_e in res_sorted_asc:
                delta = counts[r_e] - counts[cold_e]
                if delta <= 0:
                    continue
                new_err = abs((cur_hits - delta) - target_hits)
                if new_err < best_err:
                    best_err = new_err
                    best_r = r_e
                    if new_err <= max(1, total_routes // 2000):
                        break
            if best_r is None:
                break
            resident.remove(best_r)
            resident.add(cold_e)
            res_sorted_asc.remove(best_r)
            cur_hits = sum(counts[e] for e in resident)

    res_list = sorted(resident)
    actual_rate = sum(counts[e] for e in res_list) / max(1, total_routes)
    return res_list, actual_rate


def _compute_top8(logits_f32, correction_f32, k: int = 8):
    import torch

    probs = torch.sigmoid(logits_f32.float())
    scores = probs + correction_f32.float()[None, :]
    top_ids = torch.topk(scores, k, dim=-1).indices
    top_p = probs.gather(1, top_ids)
    top_w = (top_p / top_p.sum(dim=-1, keepdim=True).clamp_min(1e-20)) * 8.0
    return top_ids, top_w


def _top8_match_metrics(ref_ids, cand_ids, ref_w, cand_w) -> dict[str, float]:
    ordered_match = float((ref_ids == cand_ids).float().mean().item() * 100.0)
    in_set = (cand_ids[:, :, None] == ref_ids[:, None, :]).any(dim=-1)
    set_match = float(in_set.float().mean().item() * 100.0)
    exact_all8_rows = float(in_set.all(dim=-1).float().mean().item() * 100.0)
    w_l1 = float((ref_w - cand_w).abs().mean().item())
    return {
        "top8_set_match_pct": round(set_match, 4),
        "top8_ordered_match_pct": round(ordered_match, 4),
        "all8_exact_token_pct": round(exact_all8_rows, 4),
        "route_weight_mean_abs_diff": round(w_l1, 6),
    }


def _parity_metrics(ref_bf16, cand_bf16) -> dict[str, float]:
    import torch.nn.functional as F

    r = ref_bf16.float()
    c = cand_bf16.float()
    diff = (r - c).abs()
    cos = float(F.cosine_similarity(r.reshape(-1), c.reshape(-1), dim=0).item())
    exact = float((ref_bf16 == cand_bf16).float().mean().item() * 100.0)
    return {
        "cosine_sim": round(cos, 8),
        "max_abs_diff": round(float(diff.max().item()), 6),
        "mean_abs_diff": round(float(diff.mean().item()), 6),
        "bitwise_equal_pct": round(exact, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, default=SNAP_DEFAULT)
    parser.add_argument("--kernel-cache", type=Path, default=KCACHE_DEFAULT)
    parser.add_argument("--output", type=Path, default=OUT_DEFAULT)
    args = parser.parse_args()

    _configure_environment(args.kernel_cache)

    import torch
    from flash_attn.cute.interface import _flash_attn_fwd
    from flashinfer.gemm import mm_bf16
    from flashinfer.norm import rmsnorm as fi_rmsnorm

    from hyperflare_recipes.components.causal_convolution import PreparedCausalConvolution
    from hyperflare_recipes.components.inkling2_sm103_attention import (
        compute_log_scaling_tau,
        gate_sink,
        plan_decode_splits,
        qr_clip_and_shear,
        retain_local_kv_bf16,
        sm103_gluon_decode_attention,
        sm103_tml_fa4_prefill_attention,
        stage_local_kv_bf16,
        write_kv_interleaved,
    )
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.components.sm103_expert_mover import (
        PredictorConfig,
        SM103ExpertMoverRuntime,
        query_green_context_compute_sms,
    )
    from hyperflare_recipes.components.sm103_nvfp4_csf_kernel import prepare as prepare_csf_kernels
    from hyperflare_recipes.components.sm103_nvfp4_csf_moe import (
        Nvfp4CsfPrefillStager,
        Nvfp4CsfSharedScaleScratch,
        PreparedSm103Nvfp4CsfMoE,
        PreparedTrtllmTierRunner,
        _tuning_l2_flush_buffer,
    )
    from hyperflare_recipes.recipes.inkling2.arithmetic import l2_clip
    from hyperflare_recipes.recipes.inkling2.attention import Columns
    from hyperflare_recipes.recipes.inkling2.dspark import DraftScratch
    from hyperflare_recipes.recipes.inkling2.residual import PreparedResidualMix
    from hyperflare_recipes.recipes.inkling2_parallax.decoder import allocate_parallax_scratch
    from hyperflare_recipes.recipes.inkling2_parallax.pool import ContinuationPool, KV_DTYPE, PAGE_TOKENS, RankGeometry
    from hyperflare_recipes.recipes.inkling2_parallax.sm103_blocks import (
        PreparedSm103Attention,
        PreparedSm103Draft,
        PreparedSm103DraftContext,
        Sm103LayerCache,
        _bf16_linear,
        _page_slots,
        _ring_slots,
        _rotated_ring,
    )
    from hyperflare_recipes.recipes.inkling2_parallax.weights import Inkling2ParallaxConfig
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    if torch.cuda.get_device_capability(device) != (10, 3):
        raise RuntimeError(f"Expected SM103 GB300 on cuda:0, got {torch.cuda.get_device_capability(device)}")

    props = torch.cuda.get_device_properties(device)
    worker_sms, compute_sms = query_green_context_compute_sms(0, 8)
    print(
        f"=== Device={props.name} | total_sms={props.multi_processor_count} | "
        f"GreenCtx split: worker={worker_sms} SMs + compute={compute_sms} SMs ===",
        flush=True,
    )

    parallax = Inkling2ParallaxConfig(hbm_active_slots=264, spare_slots=2, worker_sm_count=8)
    mover: SM103ExpertMoverRuntime | None = None
    session: RecordedPreparationSession | None = None
    worker_stream = torch.cuda.Stream(device=device)
    compute_stream = torch.cuda.Stream(device=device)
    cold_stream = torch.cuda.Stream(device=device)
    storage = CoreStorage(world=1, device=0)

    results: dict[str, Any] = {
        "hardware": {
            "device_name": props.name,
            "compute_capability": [props.major, props.minor],
            "total_sms": props.multi_processor_count,
            "green_ctx_worker_sms": worker_sms,
            "green_ctx_compute_sms": compute_sms,
            "l2_cache_bytes": props.L2_cache_size,
            "torch_version": torch.__version__,
        },
    }

    try:
        with storage:
            print("\n=== Loading Layer 0 (local + 384 experts), Layer 5 (global), lm_head, and DSpark ===", flush=True)
            weights, layer_map, load_s = _load_selected_parallax_weights(
                args.snapshot, device, parallax=parallax, storage=storage
            )
            print(f"  Total selective checkpoint load finished in {load_s:.2f}s", flush=True)
            results["checkpoint_load_seconds"] = round(load_s, 3)

            text = weights.config.text
            draft_cfg = weights.config.draft
            l0_w = layer_map[0]
            l5_w = layer_map[5]
            csf_ext = prepare_csf_kernels(args.kernel_cache)

            mover_layers = [(l0_w.experts.host_tier, l0_w.experts.hbm_mover_planes)]
            mover = SM103ExpertMoverRuntime(
                mover_layers,
                storage=storage,
                kernel_cache=args.kernel_cache,
                worker_sm_count=parallax.worker_sm_count,
                queue_capacity=parallax.queue_capacity,
            )
            mover.attach_predictors(
                PredictorConfig(
                    decay_shift=parallax.decay_shift,
                    promote_threshold=parallax.promote_threshold,
                    min_age_steps=parallax.min_age_steps,
                    interval_steps=parallax.interval_steps,
                    cooldown_steps=parallax.cooldown_steps,
                    max_enqueues=0,
                    max_predict_rows=parallax.max_predict_rows,
                )
            )

            scale_scratch = Nvfp4CsfSharedScaleScratch.allocate(
                text.experts, parallax.hbm_slots, text.hidden, text.intermediate, device, num_host_experts=text.experts
            )
            max_staged_rows = min(text.experts, text.experts - parallax.hbm_active_slots + 2)
            prefill_stager = Nvfp4CsfPrefillStager(
                num_host_experts=text.experts,
                max_staged_rows=max_staged_rows,
                hidden_size=text.hidden,
                intermediate_size=text.intermediate,
                max_csf_row_bytes=l0_w.experts.csf_row_bytes,
                kernel_cache=args.kernel_cache,
                device=device,
                num_buffers=2,
                gate_alpha_val=4.0,
                gate_beta_val=25.0,
            )

            max_pages = 2700  # 2700 * 64 = 172,800 tokens (> 163,840 + 8,192)
            max_M = 8192
            max_reqs = 16
            geom = RankGeometry.of(text)
            pool = ContinuationPool.allocate(
                text, geom, 1 + max_reqs, max_pages, device,
                storage=storage, maximum_pages=max_pages, maximum_rows=1 + max_reqs,
                backed_slots=1 + max_reqs, draft=draft_cfg,
            )

            torch.manual_seed(42)
            l5_kv = pool.kv_cache(5)
            l5_kv.copy_((torch.randn(l5_kv.shape, dtype=torch.bfloat16, device=device) * 0.35).to(KV_DTYPE))
            d2_kv = pool.kv_cache(2, draft=True)
            d2_kv.copy_((torch.randn(d2_kv.shape, dtype=torch.bfloat16, device=device) * 0.35).to(KV_DTYPE))
            l0_ring = pool.ring_pages(0)
            l0_ring.copy_((torch.randn(l0_ring.shape, dtype=torch.bfloat16, device=device) * 0.35).to(KV_DTYPE))
            for dl in sorted(draft_cfg.local_layers):
                dkv = pool.kv_cache(dl, draft=True)
                dkv.copy_((torch.randn(dkv.shape, dtype=torch.bfloat16, device=device) * 0.35).to(KV_DTYPE))
            torch.cuda.synchronize(device)

            shared_scratch = allocate_parallax_scratch(
                max_tokens=max_M,
                max_requests=max_reqs,
                max_query_tokens=max_M,
                text=text,
                parallax=parallax,
                device=device,
                draft=draft_cfg,
                decode_tokens=64,
                decode_width=8,
            )
            l2_flush_buf = _tuning_l2_flush_buffer(device, None)
            timer = GraphTimer(compute_stream, storage.graph_pool, l2_flush_buf, device)

            session = RecordedPreparationSession(
                compile_workers=4,
                autotune_effort="off",
                tuning_replica=None,
                native_dense_activations=False,
                lock_gpu_clocks=False,
                device=device,
                checkpoint="profile-inkling2-parallax",
                workload_schema="inkling2-parallax-sm103",
                numerical_policy="nvfp4-csf-checkpoint",
                coordinator=None,
                benchmark_storage=storage,
            )
            session.__enter__()
            arena = ScratchArena(device)
            session.register_scratch(arena)

            # Generate real 8192-token corpus embeddings & genuine Layer 0 and Layer 5 activations
            real_token_ids = _build_real_token_ids(args.snapshot, max_M, device)
            emb_8k = weights.embedding[real_token_ids]
            h0_8k = fi_rmsnorm(emb_8k, weights.embedding_norm, eps=text.eps)
            pt_1x = torch.arange(max_pages, dtype=torch.int32, device=device).view(1, max_pages)
            m_8k_init = Metadata.pack(
                torch.tensor([0], dtype=torch.int64, device=device),
                torch.tensor([max_M], dtype=torch.int32, device=device),
                torch.tensor([1], dtype=torch.int64, device=device),
                pt_1x,
                real_token_ids.view(1, max_M),
                torch.tensor([1], dtype=torch.int32, device=device),
                token_capacity=max_M,
                sample_count=1,
                max_query_tokens=max_M,
            )
            attn0_init = PreparedSm103Attention(
                0, l0_w.attention, text, Sm103LayerCache.of(pool, 0), m_8k_init,
                mode="prefill", tokens=max_M, mm_workspace=shared_scratch["mm_workspace"],
                shared_attn_scratch=shared_scratch,
            )
            s0_init = (fi_rmsnorm(h0_8k, l0_w.input_norms[0], eps=text.eps),)
            a0_raw_8k, _ = attn0_init.attend(s0_init, m_8k_init)
            aconv0_init = PreparedCausalConvolution(l0_w.attention_convolution, pool.history(0, "attention_convolution"))
            a0_8k, _ = aconv0_init(a0_raw_8k, m_8k_init)
            mlp_mix0_init = PreparedResidualMix(
                shared_scratch["res_source_ex"][:max_M], l0_w.mlp_query, (l0_w.mlp_norm,),
                sources=2, eps=text.eps, session=session, name="init.l0.mlp_mix", addend=False,
            )
            mlp_in_l0_8k = mlp_mix0_init((h0_8k, a0_8k))[0].contiguous()

            in_mix5_init = PreparedResidualMix(
                shared_scratch["res_source_ex"][:max_M], l5_w.attention_query, l5_w.input_norms,
                sources=2, eps=text.eps, session=session, name="init.l5.in_mix", addend=False,
            )
            s5_init = in_mix5_init((h0_8k, a0_8k))
            attn5_init = PreparedSm103Attention(
                5, l5_w.attention, text, Sm103LayerCache.of(pool, 5), m_8k_init,
                mode="prefill", tokens=max_M, mm_workspace=shared_scratch["mm_workspace"],
                shared_attn_scratch=shared_scratch,
            )
            a5_raw_8k, _ = attn5_init.attend(s5_init, m_8k_init)
            aconv5_init = PreparedCausalConvolution(l5_w.attention_convolution, pool.history(5, "attention_convolution"))
            a5_8k, _ = aconv5_init(a5_raw_8k, m_8k_init)
            mlp_mix5_init = PreparedResidualMix(
                shared_scratch["res_source_ex"][:max_M], l5_w.mlp_query, (l5_w.mlp_norm,),
                sources=2, eps=text.eps, session=session, name="init.l5.mlp_mix", addend=True,
            )
            mlp_in_l5_8k = mlp_mix5_init((h0_8k, a0_8k), addend=a5_8k)[0].contiguous()
            torch.cuda.synchronize(device)

            M_LIST = (1, 8, 128, 1024, 4096, 8192)
            mm_ws = shared_scratch["mm_workspace"]

            # =========================================================================
            # SECTION 1: Per-Operator Layer 0 (local) & Layer 5 (global) Breakdown
            # =========================================================================
            print("\n=== SECTION 1: Per-Operator Breakdown ===", flush=True)
            sec1: dict[str, Any] = {
                "residual_mix": {},
                "dense_projections": {},
                "causal_convolutions": {},
                "kv_preparation": {},
                "qr_clip_and_shear": {},
                "fa4_prefill_attention": {},
                "gluon_decode_verify_attention": {},
                "router_gemm": {},
                "residual_update": {},
            }

            # --- 1.1 PreparedResidualMix (_mixture_norm) ---
            print("  [1.1] Timing PreparedResidualMix (_mixture_norm)...", flush=True)
            src_blocks_8k = tuple(
                (h0_8k * (0.9 + 0.03 * i) + 0.02 * torch.randn_like(h0_8k)).contiguous()
                for i in range(8)
            )
            addend_8k = a0_8k.contiguous()
            for M in M_LIST:
                ex_m = shared_scratch["res_source_ex"][:M]
                srcs_m = tuple(t[:M] for t in src_blocks_8k)
                add_m = addend_8k[:M]
                mix_2_1 = PreparedResidualMix(
                    ex_m, l0_w.mlp_query, (l0_w.mlp_norm,),
                    sources=2, eps=text.eps, session=session, name=f"mix2_1_m{M}", addend=False,
                )
                mix_2_1_add = PreparedResidualMix(
                    ex_m, l5_w.mlp_query, (l5_w.mlp_norm,),
                    sources=2, eps=text.eps, session=session, name=f"mix2_1a_m{M}", addend=True,
                )
                mix_8_1 = PreparedResidualMix(
                    ex_m, l0_w.mlp_query, (l0_w.mlp_norm,),
                    sources=8, eps=text.eps, session=session, name=f"mix8_1_m{M}", addend=False,
                )
                mix_8_3 = PreparedResidualMix(
                    ex_m, l5_w.attention_query, l5_w.input_norms,
                    sources=8, eps=text.eps, session=session, name=f"mix8_3_m{M}", addend=False,
                )
                t_2_1 = timer.measure(lambda: mix_2_1(srcs_m[:2]))
                t_2_1a = timer.measure(lambda: mix_2_1_add(srcs_m[:2], addend=add_m))
                t_8_1 = timer.measure(lambda: mix_8_1(srcs_m[:8]))
                t_8_3 = timer.measure(lambda: mix_8_3(srcs_m[:8]))
                sec1["residual_mix"][str(M)] = {
                    "sources2_streams1": t_2_1,
                    "sources2_streams1_addend": t_2_1a,
                    "sources8_streams1": t_8_1,
                    "sources8_streams3": t_8_3,
                }
                print(
                    f"    M={M:4d}: (2,1)={t_2_1['cold_l2_us']:6.2f}us [warm {t_2_1['warm_l2_us']:5.2f}] | "
                    f"(8,1)={t_8_1['cold_l2_us']:6.2f}us [warm {t_8_1['warm_l2_us']:5.2f}] | "
                    f"(8,3)={t_8_3['cold_l2_us']:6.2f}us [warm {t_8_3['warm_l2_us']:5.2f}]",
                    flush=True,
                )

            # --- 1.2 Dense attention projections + o_proj via _bf16_linear ---
            print("  [1.2] Timing Dense Attention Projections + o_proj (_bf16_linear)...", flush=True)
            attn_mid_8k = torch.randn((max_M, text.heads * text.head_dim), dtype=torch.bfloat16, device=device) * 0.2
            for M in M_LIST:
                x0_m = s0_init[0][:M]
                x5_m = tuple(s[:M] for s in s5_init)
                mid_m = attn_mid_8k[:M]

                t_l0_proj = timer.measure(lambda: _bf16_linear(x0_m, l0_w.attention.projections[0], mm_ws))
                t_l0_out = timer.measure(lambda: _bf16_linear(mid_m, l0_w.attention.output, mm_ws))
                t_l5_proj = timer.measure(
                    lambda: [_bf16_linear(src, w, mm_ws) for src, w in zip(x5_m, l5_w.attention.projections, strict=True)]
                )
                t_l5_out = timer.measure(lambda: _bf16_linear(mid_m, l5_w.attention.output, mm_ws))
                sec1["dense_projections"][str(M)] = {
                    "layer0_local_qkv_gate_rel_sink_1x15152": t_l0_proj,
                    "layer0_local_o_proj_6144x4608": t_l0_out,
                    "layer5_global_qkv_gate_rel_sink_lags_3gemms": t_l5_proj,
                    "layer5_global_o_proj_6144x4608": t_l5_out,
                }
                print(
                    f"    M={M:4d}: L0 proj={t_l0_proj['cold_l2_us']:6.1f}us + o={t_l0_out['cold_l2_us']:6.1f}us | "
                    f"L5 proj(3x)={t_l5_proj['cold_l2_us']:6.1f}us + o={t_l5_out['cold_l2_us']:6.1f}us",
                    flush=True,
                )

            # --- 1.3 Causal Convolutions & 1.4 KV Preparation & 1.5 qr_clip_and_shear ---
            print("  [1.3-1.5] Timing Causal Convolutions, KV Preparation, and qr_clip_and_shear...", flush=True)
            cols_l0 = Columns.of(True, text.heads, text.kv_heads, text.head_dim, text.convolution_width)
            cols_l5 = Columns.of(False, text.heads, text.kv_heads, text.head_dim, text.convolution_width)
            parts_l0_8k = cols_l0.split([_bf16_linear(s0_init[0], l0_w.attention.projections[0], mm_ws)])
            parts_l5_8k = cols_l5.split(
                [_bf16_linear(src, w, mm_ws) for src, w in zip(s5_init, l5_w.attention.projections, strict=True)]
            )
            torch.cuda.synchronize(device)

            kconv0 = PreparedCausalConvolution(l0_w.attention.key_convolution, pool.history(0, "key_convolution"), dynamic_heads=0)
            vconv0 = PreparedCausalConvolution(l0_w.attention.value_convolution, pool.history(0, "value_convolution"), dynamic_heads=0)
            aconv0 = PreparedCausalConvolution(l0_w.attention_convolution, pool.history(0, "attention_convolution"))
            mconv0 = PreparedCausalConvolution(l0_w.mlp_convolution, pool.history(0, "mlp_convolution"))

            kconv5 = PreparedCausalConvolution(l5_w.attention.key_convolution, pool.history(5, "key_convolution"), dynamic_heads=text.kv_heads)
            vconv5 = PreparedCausalConvolution(l5_w.attention.value_convolution, pool.history(5, "value_convolution"), dynamic_heads=text.kv_heads)
            aconv5 = PreparedCausalConvolution(l5_w.attention_convolution, pool.history(5, "attention_convolution"))
            mconv5 = PreparedCausalConvolution(l5_w.mlp_convolution, pool.history(5, "mlp_convolution"))

            for M in M_LIST:
                is_decode = (M == 1)
                is_verify = (M == 8)
                start_pos = 4096
                m_op = Metadata.pack(
                    torch.tensor([start_pos], dtype=torch.int64, device=device),
                    torch.tensor([M], dtype=torch.int32, device=device),
                    torch.tensor([1], dtype=torch.int64, device=device),
                    pt_1x,
                    real_token_ids[:M].view(1, M),
                    torch.tensor([1], dtype=torch.int32, device=device),
                    token_capacity=M,
                    sample_count=1 if not is_verify else M,
                    max_query_tokens=M,
                )
                k0_raw = parts_l0_8k["key"][:M].contiguous()
                v0_raw = parts_l0_8k["value"][:M].contiguous()
                k5_raw = parts_l5_8k["key"][:M].contiguous()
                v5_raw = parts_l5_8k["value"][:M].contiguous()
                k5_dyn = parts_l5_8k["key_lags"][:M].reshape(M, text.kv_heads, text.convolution_width).contiguous()
                v5_dyn = parts_l5_8k["value_lags"][:M].reshape(M, text.kv_heads, text.convolution_width).contiguous()
                araw_m = a0_raw_8k[:M].contiguous()
                mraw_m = mlp_in_l0_8k[:M].contiguous()

                if is_decode:
                    t_kc0 = timer.measure(lambda: kconv0.forward_and_commit(k0_raw, m_op))
                    t_vc0 = timer.measure(lambda: vconv0.forward_and_commit(v0_raw, m_op))
                    t_kc5 = timer.measure(lambda: kconv5.forward_and_commit(k5_raw, m_op, dynamic=k5_dyn))
                    t_vc5 = timer.measure(lambda: vconv5.forward_and_commit(v5_raw, m_op, dynamic=v5_dyn))
                    t_ac = timer.measure(lambda: aconv0.forward_and_commit(araw_m, m_op))
                    t_mc = timer.measure(lambda: mconv0.forward_and_commit(mraw_m, m_op))
                    t_all4_l0 = timer.measure(lambda: (
                        kconv0.forward_and_commit(k0_raw, m_op),
                        vconv0.forward_and_commit(v0_raw, m_op),
                        aconv0.forward_and_commit(araw_m, m_op),
                        mconv0.forward_and_commit(mraw_m, m_op),
                    ))
                    t_all4_l5 = timer.measure(lambda: (
                        kconv5.forward_and_commit(k5_raw, m_op, dynamic=k5_dyn),
                        vconv5.forward_and_commit(v5_raw, m_op, dynamic=v5_dyn),
                        aconv5.forward_and_commit(araw_m, m_op),
                        mconv5.forward_and_commit(mraw_m, m_op),
                    ))
                else:
                    def _kc0_fc():
                        y, p = kconv0(k0_raw, m_op)
                        kconv0.commit(p, k0_raw, m_op)
                    def _vc0_fc():
                        y, p = vconv0(v0_raw, m_op)
                        vconv0.commit(p, v0_raw, m_op)
                    def _kc5_fc():
                        y, p = kconv5(k5_raw, m_op, dynamic=k5_dyn)
                        kconv5.commit(p, k5_raw, m_op)
                    def _vc5_fc():
                        y, p = vconv5(v5_raw, m_op, dynamic=v5_dyn)
                        vconv5.commit(p, v5_raw, m_op)
                    def _ac_fc():
                        y, p = aconv0(araw_m, m_op)
                        aconv0.commit(p, araw_m, m_op)
                    def _mc_fc():
                        y, p = mconv0(mraw_m, m_op)
                        mconv0.commit(p, mraw_m, m_op)

                    t_kc0 = timer.measure(_kc0_fc)
                    t_vc0 = timer.measure(_vc0_fc)
                    t_kc5 = timer.measure(_kc5_fc)
                    t_vc5 = timer.measure(_vc5_fc)
                    t_ac = timer.measure(_ac_fc)
                    t_mc = timer.measure(_mc_fc)
                    t_all4_l0 = timer.measure(lambda: (_kc0_fc(), _vc0_fc(), _ac_fc(), _mc_fc()))
                    t_all4_l5 = timer.measure(lambda: (_kc5_fc(), _vc5_fc(), _ac_fc(), _mc_fc()))

                sec1["causal_convolutions"][str(M)] = {
                    "mode": "decode_fused" if is_decode else ("verify_fwd_plus_commit" if is_verify else "prefill_fwd_plus_commit"),
                    "key_conv_local_static": t_kc0,
                    "val_conv_local_static": t_vc0,
                    "key_conv_global_dynamic": t_kc5,
                    "val_conv_global_dynamic": t_vc5,
                    "attn_conv_4608": t_ac,
                    "mlp_conv_4608": t_mc,
                    "all4_convs_layer0_local": t_all4_l0,
                    "all4_convs_layer5_global": t_all4_l5,
                }
                print(
                    f"    [Conv] M={M:4d}: L0_all4={t_all4_l0['cold_l2_us']:6.1f}us (k={t_kc0['cold_l2_us']:.1f}, a={t_ac['cold_l2_us']:.1f}) | "
                    f"L5_all4={t_all4_l5['cold_l2_us']:6.1f}us (k_dyn={t_kc5['cold_l2_us']:.1f})",
                    flush=True,
                )

                # 1.4 KV Preparation
                ones_gain = shared_scratch["ones_gain"]
                tau_buf_m = shared_scratch["tau_buf"][:M]
                k_3d = k0_raw.view(M, text.kv_heads, text.head_dim)
                v_3d = v0_raw.view(M, text.kv_heads, text.head_dim)
                l0_cache = Sm103LayerCache.of(pool, 0)
                l5_cache = Sm103LayerCache.of(pool, 5)
                ring_len = text.window + PAGE_TOKENS

                def _kv_norm_clip():
                    kc = l2_clip(k_3d, text.qk_clip)
                    vn = fi_rmsnorm(v_3d.reshape(-1, text.head_dim), ones_gain, eps=text.eps).view(M, text.kv_heads, text.head_dim)
                    return kc, vn

                kc_m, vn_m = _kv_norm_clip()
                torch.cuda.synchronize(device)

                t_kv_norm = timer.measure(_kv_norm_clip)
                t_l5_write = timer.measure(lambda: write_kv_interleaved(kc_m, vn_m, l5_cache.kv, _page_slots(m_op)))
                t_l5_full = timer.measure(lambda: (
                    compute_log_scaling_tau(m_op.positions, text.log_scaling_floor, text.log_scaling_alpha, out=tau_buf_m),
                    write_kv_interleaved(
                        l2_clip(k_3d, text.qk_clip),
                        fi_rmsnorm(v_3d.reshape(-1, text.head_dim), ones_gain, eps=text.eps).view(M, text.kv_heads, text.head_dim),
                        l5_cache.kv,
                        _page_slots(m_op),
                    ),
                ))

                if is_decode:
                    t_l0_stage = timer.measure(lambda: (
                        write_kv_interleaved(
                            kc_m, vn_m, l0_cache.kv,
                            _ring_slots(m_op.positions, m_op.state_rows[m_op.requests], ring_len, l0_cache.ring_row_pages),
                        ),
                        _rotated_ring(m_op, ring_len, text.window, l0_cache.ring_row_pages),
                    ))
                    t_l0_retain = {"cold_l2_us": 0.0, "warm_l2_us": 0.0, "cold_48L_ms": 0.0, "warm_48L_ms": 0.0}
                    t_l0_full = timer.measure(lambda: (
                        write_kv_interleaved(
                            l2_clip(k_3d, text.qk_clip),
                            fi_rmsnorm(v_3d.reshape(-1, text.head_dim), ones_gain, eps=text.eps).view(M, text.kv_heads, text.head_dim),
                            l0_cache.kv,
                            _ring_slots(m_op.positions, m_op.state_rows[m_op.requests], ring_len, l0_cache.ring_row_pages),
                        ),
                        _rotated_ring(m_op, ring_len, text.window, l0_cache.ring_row_pages),
                    ))
                else:
                    staged_pages = -(-(text.window - 1 + M) // PAGE_TOKENS)
                    staged_kv_m = shared_scratch["staged_kv"][:staged_pages]
                    staged_len_m = shared_scratch["staged_lengths"][:1]
                    t_l0_stage = timer.measure(lambda: stage_local_kv_bf16(
                        l0_cache.kv_rings, kc_m, vn_m, m_op.state_rows, m_op.starts, m_op.lengths,
                        m_op.query_start_loc, staged_kv_m, staged_len_m, window=text.window, ring_len=ring_len,
                    ))
                    t_l0_retain = timer.measure(lambda: retain_local_kv_bf16(
                        l0_cache.kv_rings, kc_m, vn_m, m_op.state_rows, m_op.starts, m_op.lengths,
                        m_op.query_start_loc, ring_len=ring_len, max_query_tokens=M, kv_dtype=KV_DTYPE,
                    ))
                    t_l0_full = timer.measure(lambda: (
                        stage_local_kv_bf16(
                            l0_cache.kv_rings,
                            l2_clip(k_3d, text.qk_clip),
                            fi_rmsnorm(v_3d.reshape(-1, text.head_dim), ones_gain, eps=text.eps).view(M, text.kv_heads, text.head_dim),
                            m_op.state_rows, m_op.starts, m_op.lengths, m_op.query_start_loc,
                            staged_kv_m, staged_len_m, window=text.window, ring_len=ring_len,
                        ),
                        retain_local_kv_bf16(
                            l0_cache.kv_rings, kc_m, vn_m, m_op.state_rows, m_op.starts, m_op.lengths,
                            m_op.query_start_loc, ring_len=ring_len, max_query_tokens=M, kv_dtype=KV_DTYPE,
                        ),
                    ))

                sec1["kv_preparation"][str(M)] = {
                    "l2_clip_key_plus_rmsnorm_val": t_kv_norm,
                    "layer5_page_slots_plus_write_kv": t_l5_write,
                    "layer5_full_kv_prep": t_l5_full,
                    "layer0_stage_or_ring_write": t_l0_stage,
                    "layer0_retain_local_kv": t_l0_retain,
                    "layer0_full_kv_prep": t_l0_full,
                }
                print(
                    f"    [KV  ] M={M:4d}: L0_full={t_l0_full['cold_l2_us']:6.1f}us "
                    f"(stage={t_l0_stage['cold_l2_us']:.1f}, retain={t_l0_retain['cold_l2_us']:.1f}) | "
                    f"L5_full={t_l5_full['cold_l2_us']:6.1f}us (write={t_l5_write['cold_l2_us']:.1f})",
                    flush=True,
                )

                # 1.5 qr_clip_and_shear
                q0_raw = parts_l0_8k["query"][:M].contiguous()
                r0_raw = parts_l0_8k["relative"][:M].contiguous()
                q5_raw = parts_l5_8k["query"][:M].contiguous()
                r5_raw = parts_l5_8k["relative"][:M].contiguous()
                q_out_m = shared_scratch["q_buf"][:M]
                rel_out_m = shared_scratch["rel_buf"][: M + 128]
                lens_l0 = torch.tensor([min(text.window, start_pos) + M], dtype=torch.int32, device=device)
                lens_l5 = torch.tensor([start_pos + M], dtype=torch.int32, device=device)
                compute_log_scaling_tau(m_op.positions, text.log_scaling_floor, text.log_scaling_alpha, out=tau_buf_m)
                torch.cuda.synchronize(device)

                t_qr0 = timer.measure(lambda: qr_clip_and_shear(
                    q0_raw, r0_raw, l0_w.attention.query_clip_scale, l0_w.attention.relative_clip_scale,
                    l0_w.attention.shifted_rel_proj, m_op.requests, m_op.query_start_loc, lens_l0,
                    q_out=q_out_m, rel_out=rel_out_m, tau=None,
                    q_threshold=text.qk_clip, r_threshold=text.relative_clip, eps=text.eps, rel_extent=text.window,
                ))
                t_qr5 = timer.measure(lambda: qr_clip_and_shear(
                    q5_raw, r5_raw, l5_w.attention.query_clip_scale, l5_w.attention.relative_clip_scale,
                    l5_w.attention.shifted_rel_proj, m_op.requests, m_op.query_start_loc, lens_l5,
                    q_out=q_out_m, rel_out=rel_out_m, tau=tau_buf_m,
                    q_threshold=text.qk_clip, r_threshold=text.relative_clip, eps=text.eps, rel_extent=text.window,
                ))
                sec1["qr_clip_and_shear"][str(M)] = {
                    "layer0_local_no_tau": t_qr0,
                    "layer5_global_with_tau": t_qr5,
                }
                print(
                    f"    [QRS ] M={M:4d}: L0={t_qr0['cold_l2_us']:6.1f}us | L5={t_qr5['cold_l2_us']:6.1f}us",
                    flush=True,
                )

            # --- 1.6a Prefill sm103_tml_fa4_prefill_attention (M=128, 1024, 4096, 8192) ---
            print("  [1.6a] Timing & Validating tml-fa4 Prefill Attention...", flush=True)
            scale = text.head_dim ** -0.5
            for M in (128, 1024, 4096, 8192):
                sec1["fa4_prefill_attention"][str(M)] = {}
                q_m = shared_scratch["q_buf"][:M]
                rel_m = shared_scratch["rel_buf"][: M + 128]
                fa4_f32_m = shared_scratch["fa4_f32"][:M]
                fa4_lse_m = shared_scratch["fa4_lse"][:, :M]
                out_ref = torch.empty((M, text.heads * text.head_dim), dtype=torch.bfloat16, device=device)
                out_cand = torch.empty((M, text.heads * text.head_dim), dtype=torch.bfloat16, device=device)
                gate0 = parts_l0_8k["gate"][:M].contiguous()
                sink0 = parts_l0_8k["sink"][:M].contiguous()
                gate5 = parts_l5_8k["gate"][:M].contiguous()
                sink5 = parts_l5_8k["sink"][:M].contiguous()
                cu_q = torch.tensor([0, M], dtype=torch.int32, device=device)
                reqs_m = torch.zeros((M,), dtype=torch.int64, device=device)

                staged_p = -(-(text.window - 1 + M) // PAGE_TOKENS)
                staged_kv_l0 = shared_scratch["staged_kv"][:staged_p]
                staged_kv_l0.copy_(
                    (torch.randn(staged_kv_l0.shape, dtype=torch.bfloat16, device=device) * 0.35).to(KV_DTYPE)
                )
                staged_pt = torch.arange(staged_p, dtype=torch.int32, device=device).view(1, staged_p)
                seqk_l0 = torch.tensor([(text.window - 1) + M], dtype=torch.int32, device=device)
                qr_clip_and_shear(
                    parts_l0_8k["query"][:M], parts_l0_8k["relative"][:M],
                    l0_w.attention.query_clip_scale, l0_w.attention.relative_clip_scale,
                    l0_w.attention.shifted_rel_proj, reqs_m, cu_q, seqk_l0,
                    q_out=q_m, rel_out=rel_m, tau=None,
                    q_threshold=text.qk_clip, r_threshold=text.relative_clip, eps=text.eps, rel_extent=text.window,
                )
                torch.cuda.synchronize(device)

                def _fa4_l0_s2_f32():
                    sm103_tml_fa4_prefill_attention(
                        q_m, staged_kv_l0, rel_m, gate0, sink0, staged_pt, seqk_l0, cu_q,
                        max_seqlen_q=M, softmax_scale=scale, is_local=True, window=text.window,
                        num_splits=2, fa4_out_f32=fa4_f32_m, fa4_lse=fa4_lse_m, out_bf16=out_ref,
                    )

                def _fa4_l0_s1_f32():
                    sm103_tml_fa4_prefill_attention(
                        q_m, staged_kv_l0, rel_m, gate0, sink0, staged_pt, seqk_l0, cu_q,
                        max_seqlen_q=M, softmax_scale=scale, is_local=True, window=text.window,
                        num_splits=1, fa4_out_f32=fa4_f32_m, fa4_lse=fa4_lse_m, out_bf16=out_ref,
                    )

                def _fa4_l0_s1_bf16():
                    _flash_attn_fwd(
                        q_m, staged_kv_l0[:, :, :, 0, :], staged_kv_l0[:, :, :, 1, :],
                        bias=rel_m, bias_ex2_emu=True, cu_seqlens_q=cu_q, seqused_k=seqk_l0,
                        max_seqlen_q=M, page_table=staged_pt, softmax_scale=scale, causal=True,
                        window_size_left=text.window - 1, window_size_right=0,
                        pack_gqa=False, num_splits=1, disable_scheduler_metadata=True,
                        return_lse=True, out=out_cand.view(M, text.heads, text.head_dim), lse=fa4_lse_m,
                    )
                    gate_sink(out_cand, gate0, fa4_lse_m, sink0, out_cand)

                _fa4_l0_s2_f32()
                ref_copy = out_ref.clone()
                _fa4_l0_s1_f32()
                s1_f32_copy = out_ref.clone()
                _fa4_l0_s1_bf16()
                torch.cuda.synchronize(device)
                par_l0_vs_s2 = _parity_metrics(ref_copy, out_cand)
                par_l0_vs_s1f32 = _parity_metrics(s1_f32_copy, out_cand)
                t_l0_s2 = timer.measure(_fa4_l0_s2_f32)
                t_l0_s1_f32 = timer.measure(_fa4_l0_s1_f32)
                t_l0_s1_bf16 = timer.measure(_fa4_l0_s1_bf16)
                sec1["fa4_prefill_attention"][str(M)]["layer0_local_w1024"] = {
                    "splits2_f32": t_l0_s2,
                    "splits1_f32": t_l0_s1_f32,
                    "splits1_bf16": t_l0_s1_bf16,
                    "parity_s1bf16_vs_s2f32": par_l0_vs_s2,
                    "parity_s1bf16_vs_s1f32": par_l0_vs_s1f32,
                }
                print(
                    f"    [FA4 L0 w=1024] M={M:4d}: s2_f32={t_l0_s2['cold_l2_us']:6.1f}us | "
                    f"s1_f32={t_l0_s1_f32['cold_l2_us']:6.1f}us | s1_bf16={t_l0_s1_bf16['cold_l2_us']:6.1f}us "
                    f"(max_diff={par_l0_vs_s2['max_abs_diff']:.5f}, cos={par_l0_vs_s2['cosine_sim']:.7f})",
                    flush=True,
                )

                l5_kv_pool = pool.kv_cache(5)
                seqk_targets = [M] + [sk for sk in (4096, 40960, 163840) if sk >= M and sk != M]
                for sk in seqk_targets:
                    seqk_t = torch.tensor([sk], dtype=torch.int32, device=device)
                    pos_m = torch.arange(sk - M, sk, dtype=torch.int64, device=device)
                    tau_m = shared_scratch["tau_buf"][:M]
                    compute_log_scaling_tau(pos_m, text.log_scaling_floor, text.log_scaling_alpha, out=tau_m)
                    qr_clip_and_shear(
                        parts_l5_8k["query"][:M], parts_l5_8k["relative"][:M],
                        l5_w.attention.query_clip_scale, l5_w.attention.relative_clip_scale,
                        l5_w.attention.shifted_rel_proj, reqs_m, cu_q, seqk_t,
                        q_out=q_m, rel_out=rel_m, tau=tau_m,
                        q_threshold=text.qk_clip, r_threshold=text.relative_clip, eps=text.eps, rel_extent=text.window,
                    )
                    torch.cuda.synchronize(device)

                    def _fa4_l5_s2_f32():
                        sm103_tml_fa4_prefill_attention(
                            q_m, l5_kv_pool, rel_m, gate5, sink5, pt_1x, seqk_t, cu_q,
                            max_seqlen_q=M, softmax_scale=scale, is_local=False, window=text.window,
                            num_splits=2, fa4_out_f32=fa4_f32_m, fa4_lse=fa4_lse_m, out_bf16=out_ref,
                        )

                    def _fa4_l5_s1_f32():
                        sm103_tml_fa4_prefill_attention(
                            q_m, l5_kv_pool, rel_m, gate5, sink5, pt_1x, seqk_t, cu_q,
                            max_seqlen_q=M, softmax_scale=scale, is_local=False, window=text.window,
                            num_splits=1, fa4_out_f32=fa4_f32_m, fa4_lse=fa4_lse_m, out_bf16=out_ref,
                        )

                    def _fa4_l5_s1_bf16():
                        _flash_attn_fwd(
                            q_m, l5_kv_pool[:, :, :, 0, :], l5_kv_pool[:, :, :, 1, :],
                            bias=rel_m, bias_ex2_emu=True, cu_seqlens_q=cu_q, seqused_k=seqk_t,
                            max_seqlen_q=M, page_table=pt_1x, softmax_scale=scale, causal=True,
                            window_size_left=None, window_size_right=None,
                            pack_gqa=False, num_splits=1, disable_scheduler_metadata=True,
                            return_lse=True, out=out_cand.view(M, text.heads, text.head_dim), lse=fa4_lse_m,
                        )
                        gate_sink(out_cand, gate5, fa4_lse_m, sink5, out_cand)

                    _fa4_l5_s2_f32()
                    ref5_copy = out_ref.clone()
                    _fa4_l5_s1_f32()
                    s1f32_5_copy = out_ref.clone()
                    _fa4_l5_s1_bf16()
                    torch.cuda.synchronize(device)

                    par5_s2 = _parity_metrics(ref5_copy, out_cand)
                    par5_s1 = _parity_metrics(s1f32_5_copy, out_cand)
                    iters_c = 12 if (sk >= 40960 and M >= 4096) else 20
                    iters_w = 15 if (sk >= 40960 and M >= 4096) else 25
                    t_l5_s2 = timer.measure(_fa4_l5_s2_f32, iters_cold=iters_c, iters_warm=iters_w)
                    t_l5_s1_f32 = timer.measure(_fa4_l5_s1_f32, iters_cold=iters_c, iters_warm=iters_w)
                    t_l5_s1_bf16 = timer.measure(_fa4_l5_s1_bf16, iters_cold=iters_c, iters_warm=iters_w)
                    sec1["fa4_prefill_attention"][str(M)][f"layer5_global_seqk_{sk}"] = {
                        "seqlen_k": sk,
                        "splits2_f32": t_l5_s2,
                        "splits1_f32": t_l5_s1_f32,
                        "splits1_bf16": t_l5_s1_bf16,
                        "parity_s1bf16_vs_s2f32": par5_s2,
                        "parity_s1bf16_vs_s1f32": par5_s1,
                    }
                    print(
                        f"    [FA4 L5 K={sk:6d}] M={M:4d}: s2_f32={t_l5_s2['cold_l2_us']:7.1f}us | "
                        f"s1_f32={t_l5_s1_f32['cold_l2_us']:7.1f}us | s1_bf16={t_l5_s1_bf16['cold_l2_us']:7.1f}us "
                        f"(max_diff={par5_s2['max_abs_diff']:.5f}, cos={par5_s2['cosine_sim']:.7f})",
                        flush=True,
                    )

            # --- 1.6b Gluon Decode/Verify Attention (M=1, 8 at 4K, 40K, 160K; num_sms=160 vs 152 vs 144) ---
            print("  [1.6b] Timing Gluon Decode/Verify Attention (num_sms=160 vs 152 vs 144)...", flush=True)
            for M in (1, 8):
                sec1["gluon_decode_verify_attention"][str(M)] = {}
                q_g = shared_scratch["q_buf"][:M]
                rel_g = shared_scratch["rel_buf"][: M + 128]
                gate0_g = parts_l0_8k["gate"][:M].contiguous()
                sink0_g = parts_l0_8k["sink"][:M].contiguous()
                gate5_g = parts_l5_8k["gate"][:M].contiguous()
                sink5_g = parts_l5_8k["sink"][:M].contiguous()
                cu_q_g = torch.tensor([0, M], dtype=torch.int32, device=device)
                reqs_g = torch.zeros((M,), dtype=torch.int64, device=device)
                out_g = torch.empty((M, text.heads * text.head_dim), dtype=torch.bfloat16, device=device)

                staged_p_g = -(-(text.window - 1 + M) // PAGE_TOKENS)
                staged_kv_g = shared_scratch["staged_kv"][:staged_p_g]
                staged_pt_g = torch.arange(staged_p_g, dtype=torch.int32, device=device).view(1, staged_p_g)
                seqk_l0_g = torch.tensor([(text.window - 1) + M], dtype=torch.int32, device=device)
                qr_clip_and_shear(
                    parts_l0_8k["query"][:M], parts_l0_8k["relative"][:M],
                    l0_w.attention.query_clip_scale, l0_w.attention.relative_clip_scale,
                    l0_w.attention.shifted_rel_proj, reqs_g, cu_q_g, seqk_l0_g,
                    q_out=q_g, rel_out=rel_g, tau=None,
                    q_threshold=text.qk_clip, r_threshold=text.relative_clip, eps=text.eps, rel_extent=text.window,
                )
                torch.cuda.synchronize(device)

                l0_sms_res = {}
                for sms in (160, 152, 144):
                    sp = plan_decode_splits(True, 1, M, text.heads, text.kv_heads, text.window, sms)
                    o_p = torch.empty((sp, M, text.heads, text.head_dim), dtype=torch.float32, device=device) if sp > 1 else None
                    l_p = torch.empty((sp, M, text.heads), dtype=torch.float32, device=device) if sp > 1 else None
                    t_gl0 = timer.measure(lambda: sm103_gluon_decode_attention(
                        q_g, staged_kv_g, staged_pt_g, seqk_l0_g, cu_q_g, out_g,
                        rel_logits=rel_g, gate=gate0_g, sinks=sink0_g,
                        o_part=o_p, lse_part=l_p, softmax_scale=scale, window=text.window, num_splits=sp, draft=False,
                    ))
                    l0_sms_res[f"num_sms_{sms}"] = {"num_splits": sp, **t_gl0}
                sec1["gluon_decode_verify_attention"][str(M)]["layer0_local_w1024"] = l0_sms_res
                print(
                    f"    [Gluon L0 w=1024] M={M}: sms160(sp={l0_sms_res['num_sms_160']['num_splits']})="
                    f"{l0_sms_res['num_sms_160']['cold_l2_us']:.1f}us | "
                    f"sms144(sp={l0_sms_res['num_sms_144']['num_splits']})="
                    f"{l0_sms_res['num_sms_144']['cold_l2_us']:.1f}us",
                    flush=True,
                )

                l5_kv_pool = pool.kv_cache(5)
                for sk in (4096, 40960, 163840):
                    seqk_g = torch.tensor([sk], dtype=torch.int32, device=device)
                    pos_g = torch.arange(sk - M, sk, dtype=torch.int64, device=device)
                    tau_g = shared_scratch["tau_buf"][:M]
                    compute_log_scaling_tau(pos_g, text.log_scaling_floor, text.log_scaling_alpha, out=tau_g)
                    qr_clip_and_shear(
                        parts_l5_8k["query"][:M], parts_l5_8k["relative"][:M],
                        l5_w.attention.query_clip_scale, l5_w.attention.relative_clip_scale,
                        l5_w.attention.shifted_rel_proj, reqs_g, cu_q_g, seqk_g,
                        q_out=q_g, rel_out=rel_g, tau=tau_g,
                        q_threshold=text.qk_clip, r_threshold=text.relative_clip, eps=text.eps, rel_extent=text.window,
                    )
                    torch.cuda.synchronize(device)

                    sk_res = {}
                    outs_by_sms: dict[int, torch.Tensor] = {}
                    for sms in (160, 152, 144):
                        sp = plan_decode_splits(False, 1, M, text.heads, text.kv_heads, text.window, sms)
                        o_p = torch.empty((sp, M, text.heads, text.head_dim), dtype=torch.float32, device=device)
                        l_p = torch.empty((sp, M, text.heads), dtype=torch.float32, device=device)
                        sm103_gluon_decode_attention(
                            q_g, l5_kv_pool, pt_1x, seqk_g, cu_q_g, out_g,
                            rel_logits=rel_g, gate=gate5_g, sinks=sink5_g,
                            o_part=o_p, lse_part=l_p, softmax_scale=scale, window=0, num_splits=sp, draft=False,
                        )
                        torch.cuda.synchronize(device)
                        outs_by_sms[sms] = out_g.clone()
                        t_gl5 = timer.measure(lambda: sm103_gluon_decode_attention(
                            q_g, l5_kv_pool, pt_1x, seqk_g, cu_q_g, out_g,
                            rel_logits=rel_g, gate=gate5_g, sinks=sink5_g,
                            o_part=o_p, lse_part=l_p, softmax_scale=scale, window=0, num_splits=sp, draft=False,
                        ))
                        sk_res[f"num_sms_{sms}"] = {"num_splits": sp, "ctas": sp * text.kv_heads, **t_gl5}
                    sk_res["parity_144_vs_160"] = _parity_metrics(outs_by_sms[160], outs_by_sms[144])
                    sec1["gluon_decode_verify_attention"][str(M)][f"layer5_global_seqk_{sk}"] = sk_res
                    print(
                        f"    [Gluon L5 K={sk:6d}] M={M}: "
                        f"sms160(sp={sk_res['num_sms_160']['num_splits']}, {sk_res['num_sms_160']['ctas']} CTAs)="
                        f"{sk_res['num_sms_160']['cold_l2_us']:6.1f}us | "
                        f"sms152(sp={sk_res['num_sms_152']['num_splits']}, {sk_res['num_sms_152']['ctas']} CTAs)="
                        f"{sk_res['num_sms_152']['cold_l2_us']:6.1f}us | "
                        f"sms144(sp={sk_res['num_sms_144']['num_splits']}, {sk_res['num_sms_144']['ctas']} CTAs)="
                        f"{sk_res['num_sms_144']['cold_l2_us']:6.1f}us",
                        flush=True,
                    )

            # --- 1.7 Router GEMM (FP32 SGEMM vs BF16 cuBLASLt->FP32 vs BF16 CuTeDSL->BF16->FP32) ---
            print("  [1.7] Timing & Validating Router GEMM on Real Layer 0 & Layer 5 Router Weights...", flush=True)
            r0_f32 = l0_w.router
            r0_bf16 = l0_w.router.to(torch.bfloat16).contiguous()
            r5_f32 = l5_w.router
            r5_bf16 = l5_w.router.to(torch.bfloat16).contiguous()
            print(f"    Checkpoint router dtype: L0={r0_f32.dtype}, L5={r5_f32.dtype}, shape={tuple(r0_f32.shape)}", flush=True)

            for M in M_LIST:
                x0_r = mlp_in_l0_8k[:M].contiguous()
                x5_r = mlp_in_l5_8k[:M].contiguous()
                in_f32 = shared_scratch["router_in_f32"][:M]
                out_ref0 = torch.empty((M, text.experts), dtype=torch.float32, device=device)
                out_cub0 = torch.empty((M, text.experts), dtype=torch.float32, device=device)
                out_ref5 = torch.empty((M, text.experts), dtype=torch.float32, device=device)
                out_cub5 = torch.empty((M, text.experts), dtype=torch.float32, device=device)

                def _r_fp32_l0():
                    in_f32.copy_(x0_r)
                    torch.mm(in_f32, r0_f32.T, out=out_ref0)

                def _r_cublaslt_l0():
                    mm_bf16(x0_r, r0_bf16.T, out=out_cub0, out_dtype=torch.float32, backend="cublaslt", workspace_buffer=mm_ws)

                _r_fp32_l0()
                _r_cublaslt_l0()
                in_f32.copy_(x5_r)
                torch.mm(in_f32, r5_f32.T, out=out_ref5)
                mm_bf16(x5_r, r5_bf16.T, out=out_cub5, out_dtype=torch.float32, backend="cublaslt", workspace_buffer=mm_ws)
                torch.cuda.synchronize(device)

                ref0_ids, ref0_w = _compute_top8(out_ref0, l0_w.correction)
                cub0_ids, cub0_w = _compute_top8(out_cub0, l0_w.correction)
                ref5_ids, ref5_w = _compute_top8(out_ref5, l5_w.correction)
                cub5_ids, cub5_w = _compute_top8(out_cub5, l5_w.correction)

                t_r_fp32 = timer.measure(_r_fp32_l0)
                t_r_cub = timer.measure(_r_cublaslt_l0)

                entry_r: dict[str, Any] = {
                    "fp32_copy_plus_sgemm": t_r_fp32,
                    "mm_bf16_cublaslt_f32out": t_r_cub,
                    "layer0_cublaslt_vs_fp32": {
                        **_top8_match_metrics(ref0_ids, cub0_ids, ref0_w, cub0_w),
                        "max_logit_abs_diff": round(float((out_ref0 - out_cub0).abs().max().item()), 6),
                    },
                    "layer5_cublaslt_vs_fp32": {
                        **_top8_match_metrics(ref5_ids, cub5_ids, ref5_w, cub5_w),
                        "max_logit_abs_diff": round(float((out_ref5 - out_cub5).abs().max().item()), 6),
                    },
                }

                if M <= 16:
                    out_cute_bf0 = torch.empty((M, text.experts), dtype=torch.bfloat16, device=device)
                    out_cute_f0 = torch.empty((M, text.experts), dtype=torch.float32, device=device)
                    out_cute_bf5 = torch.empty((M, text.experts), dtype=torch.bfloat16, device=device)
                    out_cute_f5 = torch.empty((M, text.experts), dtype=torch.float32, device=device)

                    def _r_cutedsl_bf16only_l0():
                        mm_bf16(x0_r, r0_bf16.T, out=out_cute_bf0, backend="cute-dsl", pdl=True, workspace_buffer=mm_ws)

                    def _r_cutedsl_f32cast_l0():
                        mm_bf16(x0_r, r0_bf16.T, out=out_cute_bf0, backend="cute-dsl", pdl=True, workspace_buffer=mm_ws)
                        out_cute_f0.copy_(out_cute_bf0)

                    _r_cutedsl_f32cast_l0()
                    mm_bf16(x5_r, r5_bf16.T, out=out_cute_bf5, backend="cute-dsl", pdl=True, workspace_buffer=mm_ws)
                    out_cute_f5.copy_(out_cute_bf5)
                    torch.cuda.synchronize(device)

                    cute0_ids, cute0_w = _compute_top8(out_cute_f0, l0_w.correction)
                    cute5_ids, cute5_w = _compute_top8(out_cute_f5, l5_w.correction)
                    t_cute_bf = timer.measure(_r_cutedsl_bf16only_l0)
                    t_cute_f32 = timer.measure(_r_cutedsl_f32cast_l0)
                    entry_r["mm_bf16_cutedsl_bf16only"] = t_cute_bf
                    entry_r["mm_bf16_cutedsl_bf16_plus_f32copy"] = t_cute_f32
                    entry_r["cute_dsl_note"] = "FlashInfer CuTeDSL low-M backend requires bfloat16 output tensor"
                    entry_r["layer0_cutedsl_vs_fp32"] = {
                        **_top8_match_metrics(ref0_ids, cute0_ids, ref0_w, cute0_w),
                        "max_logit_abs_diff": round(float((out_ref0 - out_cute_f0).abs().max().item()), 6),
                    }
                    entry_r["layer5_cutedsl_vs_fp32"] = {
                        **_top8_match_metrics(ref5_ids, cute5_ids, ref5_w, cute5_w),
                        "max_logit_abs_diff": round(float((out_ref5 - out_cute_f5).abs().max().item()), 6),
                    }
                    print(
                        f"    [Router] M={M:4d}: fp32={t_r_fp32['cold_l2_us']:5.1f}us | "
                        f"cublaslt={t_r_cub['cold_l2_us']:5.1f}us (L0 match={entry_r['layer0_cublaslt_vs_fp32']['top8_set_match_pct']:.2f}%, "
                        f"L5={entry_r['layer5_cublaslt_vs_fp32']['top8_set_match_pct']:.2f}%) | "
                        f"cute-dsl(+f32)={t_cute_f32['cold_l2_us']:5.1f}us ({t_cute_bf['cold_l2_us']:4.1f}us bf16) "
                        f"(L0={entry_r['layer0_cutedsl_vs_fp32']['top8_set_match_pct']:.2f}%, "
                        f"L5={entry_r['layer5_cutedsl_vs_fp32']['top8_set_match_pct']:.2f}%)",
                        flush=True,
                    )
                else:
                    print(
                        f"    [Router] M={M:4d}: fp32={t_r_fp32['cold_l2_us']:6.1f}us | "
                        f"cublaslt={t_r_cub['cold_l2_us']:6.1f}us "
                        f"(L0 set_match={entry_r['layer0_cublaslt_vs_fp32']['top8_set_match_pct']:.3f}%, "
                        f"L5 set_match={entry_r['layer5_cublaslt_vs_fp32']['top8_set_match_pct']:.3f}%)",
                        flush=True,
                    )
                sec1["router_gemm"][str(M)] = entry_r

            # --- 1.8 Residual Update (eager f32 cast+add vs launch_add3_bf16 / launch_add2_bf16) ---
            print("  [1.8] Timing Residual Update (PyTorch f32 cast+add vs csf_ext.launch_add3_bf16)...", flush=True)
            for M in M_LIST:
                part_m = h0_8k[:M].contiguous()
                attn_m = a0_8k[:M].contiguous()
                mlp_m = a5_8k[:M].contiguous()
                out_add3 = torch.empty_like(part_m)
                out_add2 = torch.empty_like(part_m)

                ref_add3 = (part_m.float() + attn_m.float() + mlp_m.float()).to(torch.bfloat16)
                csf_ext.launch_add3_bf16(part_m, attn_m, mlp_m, out_add3)
                ref_add2 = (attn_m.float() + mlp_m.float()).to(torch.bfloat16)
                csf_ext.launch_add2_bf16(attn_m, mlp_m, out_add2)
                torch.cuda.synchronize(device)

                par3 = _parity_metrics(ref_add3, out_add3)
                par2 = _parity_metrics(ref_add2, out_add2)
                t_pt3 = timer.measure(lambda: (part_m.float() + attn_m.float() + mlp_m.float()).to(torch.bfloat16))
                t_ext3 = timer.measure(lambda: csf_ext.launch_add3_bf16(part_m, attn_m, mlp_m, out_add3))
                t_pt2 = timer.measure(lambda: (attn_m.float() + mlp_m.float()).to(torch.bfloat16))
                t_ext2 = timer.measure(lambda: csf_ext.launch_add2_bf16(attn_m, mlp_m, out_add2))
                sec1["residual_update"][str(M)] = {
                    "pytorch_add3_f32_to_bf16": t_pt3,
                    "csf_launch_add3_bf16": t_ext3,
                    "add3_parity": par3,
                    "pytorch_add2_f32_to_bf16": t_pt2,
                    "csf_launch_add2_bf16": t_ext2,
                    "add2_parity": par2,
                }
                print(
                    f"    [Add3] M={M:4d}: pt_f32={t_pt3['cold_l2_us']:6.2f}us [warm {t_pt3['warm_l2_us']:5.2f}] vs "
                    f"launch_add3_bf16={t_ext3['cold_l2_us']:6.2f}us [warm {t_ext3['warm_l2_us']:5.2f}] "
                    f"(bitwise_eq={par3['bitwise_equal_pct']:.2f}%)",
                    flush=True,
                )

            results["section1_per_operator"] = sec1

            # =========================================================================
            # SECTION 2: Prefill & Decode MoE Strategy Shootout on Real Layer 0 Experts
            # =========================================================================
            print("\n=== SECTION 2: Prefill & Decode MoE Strategy Shootout (Layer 0, 264+2 HBM / 384 Grace) ===", flush=True)
            sec2: dict[str, Any] = {
                "expert_geometry": {},
                "standalone_tma_staging": {},
                "tactics": {},
                "prefill_shootout": {},
                "decode_verify_breakdown": {},
            }

            l0_exp = l0_w.experts
            tier0 = l0_exp.host_tier
            bytes_per_expert = sum(int(b) for b in tier0.plane_row_bytes)
            sec2["expert_geometry"] = {
                "num_experts": text.experts,
                "hbm_active_slots": parallax.hbm_active_slots,
                "spare_slots": parallax.spare_slots,
                "plane_row_bytes": [int(b) for b in tier0.plane_row_bytes],
                "total_bytes_per_expert": bytes_per_expert,
                "mib_per_expert": round(bytes_per_expert / (1024 * 1024), 4),
            }
            print(
                f"  Expert payload: {bytes_per_expert:,} B ({bytes_per_expert/(1024*1024):.3f} MiB/expert; "
                f"120 cold = {120*bytes_per_expert/(1024*1024):.1f} MiB)",
                flush=True,
            )

            # --- 2.1 Standalone 8-SM TMA Staging Latency (120, 60, 30 cold experts) ---
            print("  [2.1] Timing Standalone 8-SM TMA Cold-Expert Staging (120, 60, 30 experts)...", flush=True)
            saved_map = tier0.live_slot_map.clone()
            for k_cold in (120, 60, 30):
                temp_map = torch.full((text.experts,), -1, dtype=torch.int32, device=device)
                n_hot = text.experts - k_cold
                temp_map[:n_hot] = torch.arange(n_hot, dtype=torch.int32, device=device) % parallax.hbm_active_slots
                tier0.live_slot_map.copy_(temp_map)
                torch.cuda.synchronize(device)

                def _stage_k():
                    prefill_stager.start(mover.queue_header, 0, buf_idx=0, min_cold=1)
                    prefill_stager.wait(mover.queue_header, buf_idx=0)

                t_st = timer.measure_with_live_mover(
                    mover, worker_stream, prefill_stager, _stage_k,
                    warmup=4, iters_cold=12, iters_warm=15,
                )
                actual_staged = int((prefill_stager.staged_mask[0] > 0).sum().item())
                assert actual_staged == k_cold, f"Expected {k_cold} staged experts, got {actual_staged}"

                copied_bytes = k_cold * bytes_per_expert
                gbps = (copied_bytes / 1e9) / (t_st["cold_l2_us"] / 1e6)
                sec2["standalone_tma_staging"][f"{k_cold}_experts"] = {
                    "cold_experts": k_cold,
                    "verified_staged_count": actual_staged,
                    "total_megabytes": round(copied_bytes / 1e6, 2),
                    "effective_c2c_gbps": round(gbps, 2),
                    **t_st,
                }
                print(
                    f"    stage {k_cold:3d} experts ({copied_bytes/1e6:7.1f} MB): "
                    f"cold_l2={t_st['cold_l2_us']:7.1f}us ({t_st['cold_48L_ms']:6.1f} ms x 48L, {gbps:6.1f} GB/s)",
                    flush=True,
                )
            tier0.live_slot_map.copy_(saved_map)
            torch.cuda.synchronize(device)

            # --- 2.2 Expand scales & Autotune MoE Tactics (worker stopped) ---
            print("  [2.2] Preparing / Autotuning HBM, Staged-Cold, and 2%-Sparse Grace-Cold SiTU Tactics...", flush=True)
            rows13, cols13 = 2 * text.intermediate, text.hidden // 16
            rows2, cols2 = text.hidden, text.intermediate // 16
            dummy_z = torch.zeros((1,), dtype=torch.int32, device=device)
            csf_ext.launch_expand_nvfp4_csf_rows(
                l0_exp.csf_hbm, l0_exp.csf_row_bytes,
                scale_scratch.hbm_w13_scale, rows13, cols13,
                scale_scratch.hbm_w2_scale, rows2, cols2,
                dummy_z, dummy_z, dummy_z, l0_exp.hbm_slots, True,
            )
            csf_ext.launch_expand_nvfp4_csf_rows(
                tier0.csf_device, l0_exp.csf_row_bytes,
                scale_scratch.cold_w13_scale, rows13, cols13,
                scale_scratch.cold_w2_scale, rows2, cols2,
                dummy_z, dummy_z, dummy_z, text.experts, True,
            )
            torch.cuda.synchronize(device)

            def _load_json_dict(p: Path) -> dict:
                return json.loads(p.read_text()) if p.exists() else {}

            hbm_cache_mem = _load_json_dict(args.kernel_cache / "inkling2_parallax_hbm_situ_tactics.json")
            staged_cache_mem = _load_json_dict(args.kernel_cache / "inkling2_parallax_staged_situ_tactics.json")
            cold_cache_mem = _load_json_dict(args.kernel_cache / "inkling2_parallax_cold_situ_tactics.json")

            hbm_o1 = l0_exp.scalars_hbm[:, 0].contiguous()
            hbm_o1g = l0_exp.scalars_hbm[:, 1].contiguous()
            hbm_o2 = l0_exp.scalars_hbm[:, 2].contiguous()
            sc_n = prefill_stager.max_staged_rows
            prefill_stager.w13[0].copy_(l0_exp.w13_hbm[:sc_n])
            prefill_stager.w2[0].copy_(l0_exp.w2_hbm[:sc_n])
            torch.cuda.synchronize(device)

            hbm_tactics: dict[int, tuple[int, int]] = {}
            staged_tactics: dict[int, tuple[int, int]] = {}
            cold_2pct_tactics: dict[int, tuple[int, int]] = {}
            cold_capped120_tactics: dict[int, tuple[int, int]] = {}
            cold_20pct_decode_tactics: dict[int, tuple[int, int]] = {}

            for M in M_LIST:
                ht, hus = PreparedTrtllmTierRunner.autotune_tactic(
                    num_tokens=M, num_local_experts=l0_exp.hbm_slots,
                    hidden_size=text.hidden, intermediate_size=text.intermediate, top_k=text.experts_per_token,
                    w13=l0_exp.w13_hbm, w13_scale=scale_scratch.hbm_w13_scale,
                    w2=l0_exp.w2_hbm, w2_scale=scale_scratch.hbm_w2_scale,
                    output1_scale=hbm_o1, output1_gate_scale=hbm_o1g, output2_scale=hbm_o2,
                    gate_alpha=l0_exp.gate_alpha_hbm, gate_beta=l0_exp.gate_beta_hbm,
                    device=device, activation="situ",
                    finalists=6, iters=6, warmup=2, l2_flush_buf=l2_flush_buf, tactic_cache=hbm_cache_mem,
                )
                hbm_tactics[M] = ht

                ac_2pct = max(1, int(round(M * text.experts_per_token * 0.02)))
                ct2, cus2 = PreparedTrtllmTierRunner.autotune_tactic(
                    num_tokens=M, num_local_experts=text.experts,
                    hidden_size=text.hidden, intermediate_size=text.intermediate, top_k=text.experts_per_token,
                    w13=tier0.w13_device, w13_scale=scale_scratch.cold_w13_scale,
                    w2=tier0.w2_device, w2_scale=scale_scratch.cold_w2_scale,
                    output1_scale=l0_exp.cold_o1, output1_gate_scale=l0_exp.cold_o1g, output2_scale=l0_exp.cold_o2,
                    gate_alpha=l0_exp.gate_alpha_cold, gate_beta=l0_exp.gate_beta_cold,
                    device=device, activation="situ",
                    finalists=5, iters=5, warmup=2, l2_flush_buf=l2_flush_buf, tactic_cache=cold_cache_mem,
                    active_cold_experts=ac_2pct,
                )
                cold_2pct_tactics[M] = ct2

                if M >= 128:
                    st, sus = PreparedTrtllmTierRunner.autotune_tactic(
                        num_tokens=M, num_local_experts=sc_n,
                        hidden_size=text.hidden, intermediate_size=text.intermediate, top_k=text.experts_per_token,
                        w13=prefill_stager.w13[0], w13_scale=scale_scratch.cold_w13_scale[:sc_n],
                        w2=prefill_stager.w2[0], w2_scale=scale_scratch.cold_w2_scale[:sc_n],
                        output1_scale=hbm_o1[:sc_n], output1_gate_scale=hbm_o1g[:sc_n], output2_scale=hbm_o2[:sc_n],
                        gate_alpha=prefill_stager.gate_alpha_cold, gate_beta=prefill_stager.gate_beta_cold,
                        device=device, activation="situ",
                        finalists=6, iters=6, warmup=2, l2_flush_buf=l2_flush_buf, tactic_cache=staged_cache_mem,
                    )
                    staged_tactics[M] = st
                    ac_cap = min(120, ac_2pct)
                    ct_cap, cus_cap = (
                        (ct2, cus2)
                        if ac_cap == ac_2pct
                        else PreparedTrtllmTierRunner.autotune_tactic(
                            num_tokens=M, num_local_experts=text.experts,
                            hidden_size=text.hidden, intermediate_size=text.intermediate, top_k=text.experts_per_token,
                            w13=tier0.w13_device, w13_scale=scale_scratch.cold_w13_scale,
                            w2=tier0.w2_device, w2_scale=scale_scratch.cold_w2_scale,
                            output1_scale=l0_exp.cold_o1, output1_gate_scale=l0_exp.cold_o1g, output2_scale=l0_exp.cold_o2,
                            gate_alpha=l0_exp.gate_alpha_cold, gate_beta=l0_exp.gate_beta_cold,
                            device=device, activation="situ",
                            finalists=5, iters=5, warmup=2, l2_flush_buf=l2_flush_buf, tactic_cache=cold_cache_mem,
                            active_cold_experts=ac_cap,
                        )
                    )
                    cold_capped120_tactics[M] = ct_cap
                    sec2["tactics"][str(M)] = {
                        "hbm_tactic": list(ht), "hbm_tune_us": round(hus, 1),
                        "staged_tactic": list(st), "staged_tune_us": round(sus, 1),
                        "cold_2pct_active": ac_2pct, "cold_2pct_tactic": list(ct2), "cold_2pct_tune_us": round(cus2, 1),
                        "cold_cap120_active": ac_cap, "cold_cap120_tactic": list(ct_cap), "cold_cap120_tune_us": round(cus_cap, 1),
                    }
                    print(
                        f"    M={M:4d}: HBM={ht} ({hus:.1f}us) | Staged={st} ({sus:.1f}us) | "
                        f"Cold2%(ac={ac_2pct})={ct2} ({cus2:.1f}us) | ColdCap120(ac={ac_cap})={ct_cap} ({cus_cap:.1f}us)",
                        flush=True,
                    )
                else:
                    ac_20pct = max(1, int(round(M * text.experts_per_token * 0.20)))
                    ct20, cus20 = PreparedTrtllmTierRunner.autotune_tactic(
                        num_tokens=M, num_local_experts=text.experts,
                        hidden_size=text.hidden, intermediate_size=text.intermediate, top_k=text.experts_per_token,
                        w13=tier0.w13_device, w13_scale=scale_scratch.cold_w13_scale,
                        w2=tier0.w2_device, w2_scale=scale_scratch.cold_w2_scale,
                        output1_scale=l0_exp.cold_o1, output1_gate_scale=l0_exp.cold_o1g, output2_scale=l0_exp.cold_o2,
                        gate_alpha=l0_exp.gate_alpha_cold, gate_beta=l0_exp.gate_beta_cold,
                        device=device, activation="situ",
                        finalists=5, iters=5, warmup=2, l2_flush_buf=l2_flush_buf, tactic_cache=cold_cache_mem,
                        active_cold_experts=ac_20pct,
                    )
                    cold_20pct_decode_tactics[M] = ct20
                    sec2["tactics"][str(M)] = {
                        "hbm_tactic": list(ht), "hbm_tune_us": round(hus, 1),
                        "cold_2pct_active": ac_2pct, "cold_2pct_tactic": list(ct2), "cold_2pct_tune_us": round(cus2, 1),
                        "cold_20pct_active": ac_20pct, "cold_20pct_tactic": list(ct20), "cold_20pct_tune_us": round(cus20, 1),
                    }
                    print(
                        f"    M={M:4d}: HBM={ht} ({hus:.1f}us) | Cold2%(ac={ac_2pct})={ct2} ({cus2:.1f}us) | "
                        f"Cold20%(ac={ac_20pct})={ct20} ({cus20:.1f}us)",
                        flush=True,
                    )

            # Compute genuine Layer 0 router logits across all 8192 real tokens
            logits_l0_8k = torch.empty((max_M, text.experts), dtype=torch.float32, device=device)
            in_f32_8k = shared_scratch["router_in_f32"][:max_M]
            in_f32_8k.copy_(mlp_in_l0_8k)
            torch.mm(in_f32_8k, l0_w.router.T, out=logits_l0_8k)
            top8_8k, _ = _compute_top8(logits_l0_8k, l0_w.correction)
            torch.cuda.synchronize(device)

            init_res_list = list(range(parallax.hbm_active_slots))
            init_hit_8k = float((top8_8k < parallax.hbm_active_slots).float().mean().item())
            counts_8k = torch.bincount(top8_8k.reshape(-1), minlength=text.experts).cpu().tolist()
            top264_natural_hit = sum(sorted(counts_8k, reverse=True)[: parallax.hbm_active_slots]) / float(top8_8k.numel())
            res_98_list, hit_98_8k = _calibrate_residency_for_hit_rate(
                top8_8k, text.experts, parallax.hbm_active_slots, target_hit_rate=0.98
            )
            sec2["residency_distributions"] = {
                "initial_0_264_hbm_hit_rate_8k": round(init_hit_8k * 100.0, 3),
                "natural_top264_hbm_hit_rate_8k": round(top264_natural_hit * 100.0, 3),
                "calibrated_98pct_hbm_hit_rate_8k": round(hit_98_8k * 100.0, 3),
            }
            print(
                f"  Layer 0 route stats (8192 real tokens): initial [0..264) hit={init_hit_8k*100:.2f}% | "
                f"natural top-264 hit={top264_natural_hit*100:.2f}% | calibrated 98% hit={hit_98_8k*100:.2f}%",
                flush=True,
            )

            # --- 2.3 Prefill MoE Strategy Shootout (M=128, 1024, 4096, 8192) ---
            print("  [2.3] Running Prefill MoE Strategy A (Staged) vs Strategy B (Direct Grace C2C)...", flush=True)
            for residency_tag, res_experts in (
                ("residency_98pct_hit", res_98_list),
                ("residency_initial_0_264", init_res_list),
            ):
                _set_layer_hbm_residency(l0_exp, res_experts, scale_scratch, csf_ext)
                res_Set = torch.tensor(res_experts, dtype=torch.int64, device=device)
                sec2["prefill_shootout"][residency_tag] = {}

                for M in (128, 1024, 4096, 8192):
                    x_m = mlp_in_l0_8k[:M].contiguous()
                    log_m = logits_l0_8k[:M].contiguous()
                    pos_m = torch.arange(M, dtype=torch.int64, device=device)
                    top8_m = top8_8k[:M]
                    hit_mask = torch.isin(top8_m, res_Set)
                    hit_pct = float(hit_mask.float().mean().item() * 100.0)
                    cold_routes = int((~hit_mask).sum().item())
                    distinct_cold = int(torch.unique(top8_m[~hit_mask]).numel()) if cold_routes > 0 else 0

                    runner_staged = PreparedSm103Nvfp4CsfMoE(
                        num_tokens=M, num_experts=text.experts, hbm_slots=parallax.hbm_slots,
                        hidden_size=text.hidden, intermediate_size=text.intermediate,
                        top_k=text.experts_per_token, scaling_factor=text.route_scale,
                        scale_scratch=scale_scratch, kernel_cache=args.kernel_cache, device=device,
                        hbm_tactic=hbm_tactics[M], cold_tactic=staged_tactics[M],
                        queue_header=mover.queue_header,
                        rank0_experts=text.experts, num_host_experts=text.experts,
                        cold_local_experts=prefill_stager.max_staged_rows,
                        sample_layer=l0_exp, shared_scratch=shared_scratch,
                        cold_stream=cold_stream, activation="situ",
                    )
                    runner_direct_2pct = PreparedSm103Nvfp4CsfMoE(
                        num_tokens=M, num_experts=text.experts, hbm_slots=parallax.hbm_slots,
                        hidden_size=text.hidden, intermediate_size=text.intermediate,
                        top_k=text.experts_per_token, scaling_factor=text.route_scale,
                        scale_scratch=scale_scratch, kernel_cache=args.kernel_cache, device=device,
                        hbm_tactic=hbm_tactics[M], cold_tactic=cold_2pct_tactics[M],
                        queue_header=None,
                        rank0_experts=text.experts, num_host_experts=text.experts,
                        cold_local_experts=text.experts,
                        sample_layer=l0_exp, shared_scratch=shared_scratch,
                        cold_stream=cold_stream, activation="situ",
                    )

                    out_A = torch.empty((M, text.hidden), dtype=torch.bfloat16, device=device)
                    out_B = torch.empty((M, text.hidden), dtype=torch.bfloat16, device=device)

                    iters_c = 8 if M >= 4096 else 12
                    iters_w = 10 if M >= 4096 else 15

                    # Strategy A (1): End-to-end sequential stage(120) + wait + forward_layer (live 8-SM mover)
                    def _stratA_seq():
                        prefill_stager.start(mover.queue_header, 0, buf_idx=0, min_cold=8)
                        runner_staged.forward_layer(
                            x_m, log_m, l0_w.correction, l0_exp, None, out_A,
                            use_dekker=True, prefill_stager=prefill_stager, stage_buf_idx=0,
                            wait_stage=True, positions=pos_m,
                        )

                    t_A_seq = timer.measure_with_live_mover(
                        mover, worker_stream, prefill_stager, _stratA_seq,
                        warmup=3, iters_cold=iters_c, iters_warm=iters_w,
                    )
                    out_A_snapshot = out_A.clone()

                    # Strategy A (2): Compute-only with already-populated stager.w13[0]/w2[0]/scalars[0]/csf[0] (worker stopped!)
                    t_A_compute = timer.measure(
                        lambda: runner_staged.forward_layer(
                            x_m, log_m, l0_w.correction, l0_exp, None, out_A,
                            use_dekker=False, prefill_stager=prefill_stager, stage_buf_idx=0,
                            wait_stage=False, positions=pos_m,
                        ),
                        warmup=4, iters_cold=iters_c, iters_warm=iters_w,
                    )

                    # Strategy A (3): Steady-state 2-buffer ping-pong (start next buf before waiting cur buf + MoE compute)
                    def _prime_pp():
                        prefill_stager.start(mover.queue_header, 0, buf_idx=0, min_cold=8)

                    def _stratA_pingpong_pair():
                        prefill_stager.start(mover.queue_header, 0, buf_idx=1, min_cold=8)
                        prefill_stager.wait(mover.queue_header, buf_idx=0)
                        runner_staged.forward_layer(
                            x_m, log_m, l0_w.correction, l0_exp, None, out_A,
                            use_dekker=True, prefill_stager=prefill_stager, stage_buf_idx=0,
                            wait_stage=False, positions=pos_m,
                        )
                        prefill_stager.start(mover.queue_header, 0, buf_idx=0, min_cold=8)
                        prefill_stager.wait(mover.queue_header, buf_idx=1)
                        runner_staged.forward_layer(
                            x_m, log_m, l0_w.correction, l0_exp, None, out_A,
                            use_dekker=True, prefill_stager=prefill_stager, stage_buf_idx=1,
                            wait_stage=False, positions=pos_m,
                        )

                    def _drain_pp():
                        prefill_stager.wait(mover.queue_header, buf_idx=0)

                    t_A_pp2 = timer.measure_with_live_mover(
                        mover, worker_stream, prefill_stager, _stratA_pingpong_pair,
                        warmup=2, iters_cold=6, iters_warm=8,
                        prime_fn=_prime_pp, drain_fn=_drain_pp,
                    )
                    t_A_pingpong = {k: round(v / 2.0, 2) for k, v in t_A_pp2.items()}

                    # Strategy B: Direct Grace C2C cold_runner (use_staged=False, use_dekker=False, worker stopped)
                    runner_direct_2pct.forward_layer(
                        x_m, log_m, l0_w.correction, l0_exp, None, out_B,
                        use_dekker=False, prefill_stager=None, wait_stage=False, positions=pos_m,
                    )
                    torch.cuda.synchronize(device)
                    parity_AB = _parity_metrics(out_A_snapshot, out_B)
                    active_hbm_cnt = int(runner_direct_2pct.hbm_active_count.item())
                    active_cold_cnt = int(runner_direct_2pct.cold_active_count.item())

                    t_B_2pct = timer.measure(
                        lambda: runner_direct_2pct.forward_layer(
                            x_m, log_m, l0_w.correction, l0_exp, None, out_B,
                            use_dekker=False, prefill_stager=None, wait_stage=False, positions=pos_m,
                        ),
                        warmup=4, iters_cold=iters_c, iters_warm=iters_w,
                    )

                    x_sf_m = runner_direct_2pct.x_sf_raw[:M].view(torch.float8_e4m3fn)
                    t_B_hbm_only = timer.measure(
                        lambda: runner_direct_2pct.hbm_runner.run(
                            runner_direct_2pct.x_fp4, x_sf_m, runner_direct_2pct.hbm_ids, runner_direct_2pct.hbm_weights,
                            l0_exp.w13_hbm, scale_scratch.hbm_w13_scale, l0_exp.w2_hbm, scale_scratch.hbm_w2_scale,
                            runner_direct_2pct.hbm_o1, runner_direct_2pct.hbm_o1g, runner_direct_2pct.hbm_o2,
                            l0_exp.gate_alpha_hbm, runner_direct_2pct.hbm_out, gate_beta=l0_exp.gate_beta_hbm,
                        ),
                        warmup=4, iters_cold=iters_c, iters_warm=iters_w,
                    )
                    t_B_cold_only = timer.measure(
                        lambda: runner_direct_2pct.cold_runner.run(
                            runner_direct_2pct.x_fp4, x_sf_m, runner_direct_2pct.cold_ids, runner_direct_2pct.cold_weights,
                            tier0.w13_device, scale_scratch.cold_w13_scale, tier0.w2_device, scale_scratch.cold_w2_scale,
                            l0_exp.cold_o1, l0_exp.cold_o1g, l0_exp.cold_o2,
                            l0_exp.gate_alpha_cold, runner_direct_2pct.cold_out, gate_beta=l0_exp.gate_beta_cold,
                        ),
                        warmup=4, iters_cold=iters_c, iters_warm=iters_w,
                    )

                    entry_m: dict[str, Any] = {
                        "hbm_hit_pct": round(hit_pct, 3),
                        "cold_route_count": cold_routes,
                        "total_routes": M * text.experts_per_token,
                        "active_hbm_experts": active_hbm_cnt,
                        "active_cold_experts": active_cold_cnt,
                        "distinct_cold_experts_check": distinct_cold,
                        "strategy_A_staged_compute_only": t_A_compute,
                        "strategy_A_staged_sequential_e2e": t_A_seq,
                        "strategy_A_staged_pingpong_moe_only": t_A_pingpong,
                        "strategy_B_direct_grace_2pct_tactic": t_B_2pct,
                        "strategy_B_hbm_runner_alone": t_B_hbm_only,
                        "strategy_B_cold_runner_alone": t_B_cold_only,
                        "parity_B_vs_A": parity_AB,
                    }

                    if cold_capped120_tactics[M] != cold_2pct_tactics[M]:
                        runner_direct_cap120 = PreparedSm103Nvfp4CsfMoE(
                            num_tokens=M, num_experts=text.experts, hbm_slots=parallax.hbm_slots,
                            hidden_size=text.hidden, intermediate_size=text.intermediate,
                            top_k=text.experts_per_token, scaling_factor=text.route_scale,
                            scale_scratch=scale_scratch, kernel_cache=args.kernel_cache, device=device,
                            hbm_tactic=hbm_tactics[M], cold_tactic=cold_capped120_tactics[M],
                            queue_header=None,
                            rank0_experts=text.experts, num_host_experts=text.experts,
                            cold_local_experts=text.experts,
                            sample_layer=l0_exp, shared_scratch=shared_scratch,
                            cold_stream=cold_stream, activation="situ",
                        )
                        t_B_cap120 = timer.measure(
                            lambda: runner_direct_cap120.forward_layer(
                                x_m, log_m, l0_w.correction, l0_exp, None, out_B,
                                use_dekker=False, prefill_stager=None, wait_stage=False, positions=pos_m,
                            ),
                            warmup=4, iters_cold=iters_c, iters_warm=iters_w,
                        )
                        entry_m["strategy_B_direct_grace_cap120_tactic"] = t_B_cap120

                    sec2["prefill_shootout"][residency_tag][str(M)] = entry_m
                    print(
                        f"    [{residency_tag}] M={M:4d} (hit={hit_pct:5.2f}%, cold_exp={active_cold_cnt:3d}): "
                        f"StratA_pp={t_A_pingpong['cold_l2_us']:7.1f}us (compute={t_A_compute['cold_l2_us']:6.1f}us, seq={t_A_seq['cold_l2_us']:7.1f}us) | "
                        f"StratB_C2C={t_B_2pct['cold_l2_us']:7.1f}us (hbm={t_B_hbm_only['cold_l2_us']:6.1f}us, cold={t_B_cold_only['cold_l2_us']:6.1f}us) | "
                        f"cos={parity_AB['cosine_sim']:.7f}, max_diff={parity_AB['max_abs_diff']:.5f}",
                        flush=True,
                    )

            # --- 2.4 Decode / Verify (M=1, 8) Breakdown: 0, 1, 2 Cold Experts Hit + Sub-Op Timings ---
            print("  [2.4] Timing M=1 & M=8 Decode/Verify MoE Breakdown (0, 1, 2 cold experts)...", flush=True)
            for M in (1, 8):
                x_d = mlp_in_l0_8k[:M].contiguous()
                log_d = logits_l0_8k[:M].contiguous()
                pos_d = torch.arange(M, dtype=torch.int64, device=device)
                routed_unique = sorted(set(top8_8k[:M].reshape(-1).cpu().tolist()))
                unrouted = [e for e in range(text.experts) if e not in routed_unique]

                runner_dec = PreparedSm103Nvfp4CsfMoE(
                    num_tokens=M, num_experts=text.experts, hbm_slots=parallax.hbm_slots,
                    hidden_size=text.hidden, intermediate_size=text.intermediate,
                    top_k=text.experts_per_token, scaling_factor=text.route_scale,
                    scale_scratch=scale_scratch, kernel_cache=args.kernel_cache, device=device,
                    hbm_tactic=hbm_tactics[M], cold_tactic=cold_2pct_tactics[M],
                    queue_header=None,
                    rank0_experts=text.experts, num_host_experts=text.experts,
                    cold_local_experts=text.experts,
                    sample_layer=l0_exp, shared_scratch=shared_scratch,
                    cold_stream=cold_stream, activation="situ",
                )
                out_d = torch.empty((M, text.hidden), dtype=torch.bfloat16, device=device)
                m_dec_entry: dict[str, Any] = {"distinct_routed_experts": len(routed_unique)}

                for num_cold_target in (0, 1, 2):
                    keep_routed = routed_unique[num_cold_target:]
                    fill_needed = parallax.hbm_active_slots - len(keep_routed)
                    res_d = sorted(keep_routed + unrouted[:fill_needed])
                    _set_layer_hbm_residency(l0_exp, res_d, scale_scratch, csf_ext)

                    runner_dec.forward_layer(
                        x_d, log_d, l0_w.correction, l0_exp, None, out_d,
                        use_dekker=False, prefill_stager=None, wait_stage=False, positions=pos_d,
                    )
                    torch.cuda.synchronize(device)

                    act_hbm = int(runner_dec.hbm_active_count.item())
                    act_cold = int(runner_dec.cold_active_count.item())
                    assert act_cold == num_cold_target, f"Expected {num_cold_target} cold experts, got {act_cold}"

                    t_e2e = timer.measure(
                        lambda: runner_dec.forward_layer(
                            x_d, log_d, l0_w.correction, l0_exp, None, out_d,
                            use_dekker=False, prefill_stager=None, wait_stage=False, positions=pos_d,
                        )
                    )
                    # Also measure Dekker + queue_header overhead when Dekker is enabled
                    t_e2e_dekker = timer.measure(
                        lambda: (
                            csf_ext.launch_glm_route_split(
                                log_d, l0_w.correction, tier0.live_slot_map, l0_exp.scalars_hbm,
                                runner_dec.hbm_o1, runner_dec.hbm_o1g, runner_dec.hbm_o2,
                                tier0.layer_epoch, runner_dec.hbm_ids, runner_dec.hbm_weights,
                                runner_dec.cold_ids, runner_dec.cold_weights,
                                runner_dec.hbm_active_count, runner_dec.hbm_src_experts, runner_dec.hbm_dst_slots,
                                runner_dec.cold_active_count, runner_dec.cold_src_experts, runner_dec.cold_dst_slots,
                                None, l0_exp.layer_idx, l0_exp.hbm_slots,
                                text.experts_per_token, text.route_scale, pos_d, runner_dec.route_scratch,
                                text.experts, None, None, None, None, None, text.experts,
                            ),
                            csf_ext.launch_layer_exit(tier0.layer_epoch),
                        )
                    )
                    x_sf_d = runner_dec.x_sf_raw[:M].view(torch.float8_e4m3fn)
                    t_quant = timer.measure(lambda: runner_dec.quantize_fp4(
                        x_d, l0_exp.input_global_scale, runner_dec.x_fp4, runner_dec.x_sf_raw,
                        16, False, False, False, False, True, 0,
                    ))
                    t_route = timer.measure(lambda: csf_ext.launch_glm_route_split(
                        log_d, l0_w.correction, tier0.live_slot_map, l0_exp.scalars_hbm,
                        runner_dec.hbm_o1, runner_dec.hbm_o1g, runner_dec.hbm_o2,
                        None, runner_dec.hbm_ids, runner_dec.hbm_weights,
                        runner_dec.cold_ids, runner_dec.cold_weights,
                        runner_dec.hbm_active_count, runner_dec.hbm_src_experts, runner_dec.hbm_dst_slots,
                        runner_dec.cold_active_count, runner_dec.cold_src_experts, runner_dec.cold_dst_slots,
                        None, l0_exp.layer_idx, l0_exp.hbm_slots,
                        text.experts_per_token, text.route_scale, pos_d, runner_dec.route_scratch,
                        text.experts, None, None, None, None, None, text.experts,
                    ))
                    t_exp_hot = timer.measure(lambda: csf_ext.launch_expand_nvfp4_csf_rows(
                        l0_exp.csf_hbm, l0_exp.csf_row_bytes,
                        scale_scratch.hbm_w13_scale, rows13, cols13,
                        scale_scratch.hbm_w2_scale, rows2, cols2,
                        runner_dec.hbm_active_count, runner_dec.hbm_dst_slots, runner_dec.hbm_dst_slots,
                        runner_dec.max_active_hbm, False,
                    ))
                    t_exp_cold = timer.measure(lambda: csf_ext.launch_expand_nvfp4_csf_rows(
                        tier0.csf_device, l0_exp.csf_row_bytes,
                        scale_scratch.cold_w13_scale, rows13, cols13,
                        scale_scratch.cold_w2_scale, rows2, cols2,
                        runner_dec.cold_active_count, runner_dec.cold_dst_slots, runner_dec.cold_dst_slots,
                        runner_dec.max_active_cold, False,
                    ))
                    t_hbm_run = timer.measure(lambda: runner_dec.hbm_runner.run(
                        runner_dec.x_fp4, x_sf_d, runner_dec.hbm_ids, runner_dec.hbm_weights,
                        l0_exp.w13_hbm, scale_scratch.hbm_w13_scale, l0_exp.w2_hbm, scale_scratch.hbm_w2_scale,
                        runner_dec.hbm_o1, runner_dec.hbm_o1g, runner_dec.hbm_o2,
                        l0_exp.gate_alpha_hbm, runner_dec.hbm_out, gate_beta=l0_exp.gate_beta_hbm,
                    ))
                    t_cold_run = timer.measure(lambda: runner_dec.cold_runner.run(
                        runner_dec.x_fp4, x_sf_d, runner_dec.cold_ids, runner_dec.cold_weights,
                        tier0.w13_device, scale_scratch.cold_w13_scale, tier0.w2_device, scale_scratch.cold_w2_scale,
                        l0_exp.cold_o1, l0_exp.cold_o1g, l0_exp.cold_o2,
                        l0_exp.gate_alpha_cold, runner_dec.cold_out, gate_beta=l0_exp.gate_beta_cold,
                    ))
                    t_add2 = timer.measure(lambda: csf_ext.launch_add2_bf16(runner_dec.hbm_out, runner_dec.cold_out, out_d))

                    m_dec_entry[f"cold_experts_{num_cold_target}"] = {
                        "active_hbm_experts": act_hbm,
                        "active_cold_experts": act_cold,
                        "forward_layer_e2e": t_e2e,
                        "quantize_fp4": t_quant,
                        "glm_route_split": t_route,
                        "glm_route_split_plus_dekker_exit": t_e2e_dekker,
                        "expand_csf_hot": t_exp_hot,
                        "expand_csf_cold": t_exp_cold,
                        "hbm_runner": t_hbm_run,
                        "cold_runner": t_cold_run,
                        "add2_bf16": t_add2,
                    }
                    print(
                        f"    [Dec M={M}] cold_hit={act_cold}: e2e={t_e2e['cold_l2_us']:6.1f}us | "
                        f"q_fp4={t_quant['cold_l2_us']:4.1f} | route={t_route['cold_l2_us']:4.1f} (+dekker={t_e2e_dekker['cold_l2_us']:4.1f}) | "
                        f"csf_hot={t_exp_hot['cold_l2_us']:4.1f} | csf_cold={t_exp_cold['cold_l2_us']:4.1f} | "
                        f"hbm_moe={t_hbm_run['cold_l2_us']:5.1f} | cold_moe={t_cold_run['cold_l2_us']:6.1f} | "
                        f"add2={t_add2['cold_l2_us']:4.1f}us",
                        flush=True,
                    )

                _set_layer_hbm_residency(l0_exp, init_res_list, scale_scratch, csf_ext)
                sec2["decode_verify_breakdown"][str(M)] = m_dec_entry

            results["section2_moe_shootout"] = sec2

            # =========================================================================
            # SECTION 3: End-of-Chunk Overhead (lm_head, DraftContext, DSpark Draft)
            # =========================================================================
            print("\n=== SECTION 3: End-of-Chunk & Speculative Draft Overhead ===", flush=True)
            sec3: dict[str, Any] = {
                "lm_head_and_softcap": {},
                "draft_context": {},
                "dspark_draft_b1_w8": {},
            }

            # --- 3.1 [N, 200058] lm_head + tanh softcap (1 row vs 8 rows vs 4096 rows vs 8192 rows) ---
            print("  [3.1] Timing lm_head [N, 200058] + tanh softcap...", flush=True)
            head_valid_T = weights.head[: text.valid_vocabulary].T
            for n_rows in (1, 8, 4096, 8192):
                samp_h = mlp_in_l0_8k[:n_rows].contiguous()
                raw_log = torch.empty((n_rows, text.valid_vocabulary), dtype=torch.float32, device=device)

                def _lm_gemm():
                    mm_bf16(
                        samp_h, head_valid_T, out=raw_log, out_dtype=torch.float32,
                        backend="cublaslt", workspace_buffer=mm_ws,
                    )

                def _lm_softcap():
                    return text.softcap * torch.tanh(raw_log / text.softcap)

                def _lm_both():
                    _lm_gemm()
                    return text.softcap * torch.tanh(raw_log / text.softcap)

                iters_c = 8 if n_rows >= 4096 else 20
                iters_w = 8 if n_rows >= 4096 else 25
                t_gemm = timer.measure(_lm_gemm, warmup=3, iters_cold=iters_c, iters_warm=iters_w)
                t_cap = timer.measure(_lm_softcap, warmup=3, iters_cold=iters_c, iters_warm=iters_w)
                t_both = timer.measure(_lm_both, warmup=3, iters_cold=iters_c, iters_warm=iters_w)
                sec3["lm_head_and_softcap"][f"rows_{n_rows}"] = {
                    "rows": n_rows,
                    "vocab": text.valid_vocabulary,
                    "mm_bf16_f32_gemm": t_gemm,
                    "tanh_softcap": t_cap,
                    "combined_lm_head_plus_softcap": t_both,
                }
                print(
                    f"    lm_head rows={n_rows:4d}: gemm={t_gemm['cold_l2_us']:8.1f}us + "
                    f"softcap={t_cap['cold_l2_us']:7.1f}us -> total={t_both['cold_l2_us']:8.1f}us "
                    f"({t_both['cold_l2_us']/1000.0:.3f} ms)",
                    flush=True,
                )
                del raw_log
                torch.cuda.empty_cache()

            # --- 3.2 PreparedSm103DraftContext (all 5 layers vs global layer 2 only) at M=8, 4096, 8192 ---
            print("  [3.2] Timing PreparedSm103DraftContext (all 5 layers vs global layer 2 only)...", flush=True)
            aux_8k = shared_scratch["auxiliary"][:max_M]
            aux_8k.copy_(torch.randn_like(aux_8k) * 0.25)
            torch.cuda.synchronize(device)

            from hyperflare_recipes.recipes.inkling2.dspark_state import context_slots, mix_features, rotary
            from ignition.components.state import save_hidden

            for M in (8, 4096, 8192):
                m_ctx = Metadata.pack(
                    torch.tensor([4096], dtype=torch.int64, device=device),
                    torch.tensor([M], dtype=torch.int32, device=device),
                    torch.tensor([1], dtype=torch.int64, device=device),
                    pt_1x,
                    real_token_ids[:M].view(1, M),
                    torch.tensor([1], dtype=torch.int32, device=device),
                    token_capacity=M,
                    sample_count=1,
                    max_query_tokens=M,
                )
                aux_m = aux_8k[:M]
                counts_m = torch.tensor([M], dtype=torch.int32, device=device)

                dctx_all5 = PreparedSm103DraftContext(
                    weights, aux_m, m_ctx, pool, session=session, name=f"dctx5_m{M}",
                    workspace=arena, shared_scratch=shared_scratch,
                )
                stage2_tuple = dctx_all5.stages[2]
                alpha2 = dctx_all5.alpha[2]

                def _run_dctx_global_l2_only():
                    full_slots = context_slots(m_ctx, counts_m, page_tokens=PAGE_TOKENS)
                    context_kv_w, key_norm_w, context_norm_w, kv_cache, _local = stage2_tuple
                    ctx = mix_features(aux_m, alpha2, context_norm_w, dctx_all5.eps)
                    kv = _bf16_linear(ctx, context_kv_w, dctx_all5.mm_ws)
                    key, value = kv.chunk(2, -1)
                    key = fi_rmsnorm(key.contiguous().view(-1, dctx_all5.key_shape[-1]), key_norm_w, eps=dctx_all5.eps).view(dctx_all5.key_shape)
                    key = rotary(key, m_ctx.positions, dctx_all5.inverse)
                    value = value.contiguous().view(dctx_all5.key_shape)
                    write_kv_interleaved(key, value, kv_cache, full_slots)
                    indices = (m_ctx.query_start_loc[:-1].long() + counts_m.long() - 1).clamp(0, aux_m.shape[0] - 1)
                    rctx = mix_features(aux_m[indices], dctx_all5.alpha[-1], dctx_all5.recurrent_norm, dctx_all5.eps)
                    save_hidden(rctx, pool.reserved_region("draft.rnn_context"), m_ctx.state_rows, counts_m > 0)

                iters_c = 12 if M >= 4096 else 20
                t_all5 = timer.measure(lambda: dctx_all5(aux_m, counts_m, m_ctx), warmup=4, iters_cold=iters_c, iters_warm=15)
                t_l2 = timer.measure(_run_dctx_global_l2_only, warmup=4, iters_cold=iters_c, iters_warm=15)
                sec3["draft_context"][f"M_{M}"] = {
                    "tokens": M,
                    "all_5_layers": t_all5,
                    "global_layer2_only": t_l2,
                    "speedup_x": round(t_all5["cold_l2_us"] / max(1e-6, t_l2["cold_l2_us"]), 3),
                }
                print(
                    f"    DraftContext M={M:4d}: all_5_layers={t_all5['cold_l2_us']:7.1f}us ({t_all5['cold_l2_us']/1000:.2f}ms) vs "
                    f"global_layer2_only={t_l2['cold_l2_us']:7.1f}us ({t_l2['cold_l2_us']/1000:.2f}ms) "
                    f"[{t_all5['cold_l2_us']/t_l2['cold_l2_us']:.2f}x]",
                    flush=True,
                )

            # --- 3.3 PreparedSm103Draft (5 layers + draft_head + 7 RNN steps at B=1, block=8) ---
            print("  [3.3] Timing PreparedSm103Draft (5 layers + NVFP4 draft_head + 7 RNN steps, B=1, W=8)...", flush=True)
            B_d, W_d = 1, 8
            d_meta_alloc = Metadata.allocate(B_d * W_d, B_d, max_pages, device, samples=B_d * W_d, max_query_tokens=W_d)
            d_scratch = DraftScratch.allocate(weights.config, weights.shard, B_d * W_d, W_d, device)
            drafter = PreparedSm103Draft(
                weights, d_scratch, d_meta_alloc, pool,
                session=session, name="profile_draft", workspace=arena, shared_scratch=shared_scratch,
            )
            with storage.transient():
                session.tune(show_progress=False)

            prev_tok = torch.tensor([1024], dtype=torch.int64, device=device)
            for sk in (4096, 40960, 163840):
                m_draft = Metadata.pack(
                    torch.tensor([sk], dtype=torch.int64, device=device),
                    torch.tensor([W_d], dtype=torch.int32, device=device),
                    torch.tensor([1], dtype=torch.int64, device=device),
                    pt_1x,
                    real_token_ids[:W_d].view(1, W_d),
                    torch.tensor([1], dtype=torch.int32, device=device),
                    token_capacity=B_d * W_d,
                    sample_count=B_d * W_d,
                    max_query_tokens=W_d,
                )

                d_logits0, _, d_feats0 = drafter(m_draft)
                torch.cuda.synchronize(device)

                def _draft_5layers_only():
                    ids = m_draft.token_ids
                    owned = (ids >= 0) & (ids < drafter.embedding_weight.shape[0])
                    local = torch.nn.functional.embedding(ids.clamp(0, drafter.embedding_weight.shape[0] - 1), drafter.embedding_weight)
                    h = fi_rmsnorm(torch.where(owned[:, None], local, 0), drafter.embed_norm_w, eps=drafter.eps)
                    pos = torch.arange(h.shape[0], device=h.device) % drafter.block
                    h = torch.where((pos == 0)[:, None], h, drafter.mask)
                    res = None
                    for lyr in drafter.layers:
                        h, res = lyr(h, res, m_draft)
                    return fi_rmsnorm((h.float() + res.float()).bfloat16(), drafter.norm_w, eps=drafter.eps)

                h_draft_ex = d_feats0["hidden"].contiguous()
                rctx_ex = d_feats0["recurrent_context"].contiguous()
                base_ex = d_logits0.view(B_d, W_d, -1).contiguous()
                h_3d_ex = h_draft_ex.view(B_d, W_d, -1).contiguous()

                def _draft_head_only():
                    return drafter.head(h_draft_ex)

                def _draft_7_rnn_steps():
                    st = drafter.recurrent.begin(rctx_ex)
                    cur_prev = prev_tok
                    for step_i in range(1, W_d):
                        st, corr = drafter.recurrent.step(
                            st, cur_prev, h_3d_ex[:, step_i].contiguous(), rctx_ex, base_ex[:, step_i].contiguous()
                        )
                        cur_prev = corr.argmax(dim=-1)
                    return corr

                def _draft_full_b1_w8():
                    lg, _, ft = drafter(m_draft)
                    st = drafter.recurrent.begin(ft["recurrent_context"])
                    h3 = ft["hidden"].view(B_d, W_d, -1)
                    b3 = lg.view(B_d, W_d, -1)
                    cur_prev = prev_tok
                    for step_i in range(1, W_d):
                        st, corr = drafter.recurrent.step(
                            st, cur_prev, h3[:, step_i].contiguous(), ft["recurrent_context"], b3[:, step_i].contiguous()
                        )
                        cur_prev = corr.argmax(dim=-1)
                    return corr

                t_5l = timer.measure(_draft_5layers_only)
                t_dhead = timer.measure(_draft_head_only)
                t_7rnn = timer.measure(_draft_7_rnn_steps)
                t_dfull = timer.measure(_draft_full_b1_w8)

                sec3["dspark_draft_b1_w8"][f"seqk_{sk}"] = {
                    "prefix_tokens": sk,
                    "draft_5_layers": t_5l,
                    "draft_nvfp4_head_8rows": t_dhead,
                    "recurrent_7_steps": t_7rnn,
                    "recurrent_per_step_cold_us": round(t_7rnn["cold_l2_us"] / 7.0, 2),
                    "full_draft_plus_7_rnn_steps": t_dfull,
                }
                print(
                    f"    DSpark (B=1,W=8, K={sk:6d}): 5L={t_5l['cold_l2_us']:6.1f}us + "
                    f"head={t_dhead['cold_l2_us']:6.1f}us + 7xRNN={t_7rnn['cold_l2_us']:6.1f}us "
                    f"({t_7rnn['cold_l2_us']/7.0:.1f}us/step) -> full={t_dfull['cold_l2_us']:7.1f}us "
                    f"({t_dfull['cold_l2_us']/1000.0:.3f} ms)",
                    flush=True,
                )

            results["section3_end_of_chunk_and_draft"] = sec3
            session.freeze()

            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(results, indent=2) + "\n")
            print(f"\n=== Saved full profile JSON to {args.output} ===", flush=True)

    finally:
        print("Cleaning up mover, session, and storage...", flush=True)
        if mover is not None:
            mover.signal_stop()
            worker_stream.synchronize()
            mover.close()
        if session is not None:
            try:
                session.__exit__(None, None, None)
            except Exception:
                pass
        torch.cuda.synchronize(device)
        gc.collect()
        torch.cuda.empty_cache()
        try:
            storage.close()
        except Exception:
            pass
        print("Clean shutdown complete.", flush=True)


if __name__ == "__main__":
    main()
