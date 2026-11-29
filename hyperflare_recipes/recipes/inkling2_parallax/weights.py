# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU GB300 SM103 + Grace Parallax NVFP4-CSF SiTU weight loader for Inkling-2-Small."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
from safetensors import safe_open
import torch

from hyperflare_recipes.components.inkling2_sm103_attention import shift_rel_proj
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.sm103_nvfp4_csf_moe import (
    IndexedShardReader as _ShardReader,
    Nvfp4CsfDynamicHostTier,
    Nvfp4CsfLayerWeights,
    decode_csf32_numpy as _decode_csf32_numpy,
    pack_expert_csf_pair_rows,
)
from hyperflare_recipes.recipes.inkling2.attention import Columns, fuse_projections
from hyperflare_recipes.recipes.inkling2.config import ModelConfig, TEXT_PREFIX
from hyperflare_recipes.recipes.inkling2.dspark_weights import DraftWeights
from hyperflare_recipes.recipes.inkling2.weights import scaled_query
from ignition.preparation.persistent import allocated_tensor_bytes, persistent_copy, persistent_empty, persistent_zeros
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor


@weight_container((
    "projections",
    "query_clip_scale",
    "relative_clip_scale",
    "shifted_rel_proj",
    "key_convolution",
    "value_convolution",
    "output",
))
@dataclass(frozen=True)
class Sm103AttentionWeights:
    projections: tuple[torch.Tensor, ...]
    query_clip_scale: torch.Tensor
    relative_clip_scale: torch.Tensor
    shifted_rel_proj: torch.Tensor
    key_convolution: torch.Tensor
    value_convolution: torch.Tensor
    output: torch.Tensor


@dataclass(frozen=True)
class Inkling2ParallaxConfig:
    """Dynamic HBM + Grace LPDDR5X Parallax parameters for 384-expert Inkling-2-Small."""

    hbm_active_slots: int = 265
    spare_slots: int = 1
    worker_sm_count: int = 8
    queue_capacity: int = 1024
    decay_shift: int = 6
    promote_threshold: int = 256
    min_age_steps: int = 64
    interval_steps: int = 8
    cooldown_steps: int = 16
    max_enqueues: int = 1
    max_predict_rows: int = 128

    @property
    def hbm_slots(self) -> int:
        return self.hbm_active_slots + self.spare_slots


@weight_container((
    "attention", "experts", "router", "correction",
    "attention_convolution", "mlp_convolution", "input_norms", "mlp_norm",
    "attention_query", "mlp_query",
))
@dataclass(frozen=True)
class ParallaxLayerWeights:
    attention: Sm103AttentionWeights
    experts: Nvfp4CsfLayerWeights
    router: torch.Tensor
    correction: torch.Tensor
    attention_convolution: torch.Tensor
    mlp_convolution: torch.Tensor
    input_norms: tuple[torch.Tensor, ...]
    mlp_norm: torch.Tensor
    attention_query: torch.Tensor | None
    mlp_query: torch.Tensor


@dataclass(frozen=True)
class ParallaxModelWeights:
    config: ModelConfig
    parallax: Inkling2ParallaxConfig
    shard: TensorParallelShard
    layers: tuple[ParallaxLayerWeights, ...]
    embedding: torch.Tensor
    embedding_norm: torch.Tensor
    final_norm: torch.Tensor
    output_query: torch.Tensor
    unembedding: torch.Tensor
    allocated_bytes: int
    draft: DraftWeights | None = None

    @property
    def rank(self) -> int:
        return 0

    @property
    def world(self) -> int:
        return 1

    @property
    def head(self) -> torch.Tensor:
        return self.unembedding

    @property
    def embed_norm(self) -> torch.Tensor:
        return self.embedding_norm


def maybe_exact_bf16_router(router: torch.Tensor) -> torch.Tensor:
    """Convert an FP32 router weight tensor to BF16 only when every value is exact in BF16."""
    if router.dtype == torch.float32 and bool((router.to(torch.bfloat16).float() == router).all()):
        return router.to(torch.bfloat16)
    return router


def select_initial_hbm_experts(
    num_experts: int,
    hbm_active_slots: int,
    correction_bias: torch.Tensor | None = None,
) -> tuple[int, ...]:
    """Select sorted initial HBM-resident expert IDs, ranked by router ``e_score_correction_bias`` when supplied."""
    if not 1 <= hbm_active_slots <= num_experts:
        raise ValueError(f"hbm_active_slots={hbm_active_slots} must be in [1, {num_experts}]")
    if correction_bias is None:
        return tuple(range(hbm_active_slots))
    if correction_bias.ndim != 1 or correction_bias.numel() != num_experts:
        raise ValueError(
            f"correction_bias shape {tuple(correction_bias.shape)} must match ({num_experts},)"
        )
    top_indices = torch.topk(correction_bias.detach().cpu().float(), hbm_active_slots, largest=True).indices
    return tuple(sorted(int(i) for i in top_indices.tolist()))


def _trtllm_row_permutations(hidden: int, intermediate: int):
    from flashinfer.fused_moe.core import (
        _maybe_get_cached_w3_w1_permute_indices,
        get_w2_permute_indices_with_cache,
    )

    cache: dict = {}
    w13_dummy = torch.empty((2 * intermediate, hidden // 2), dtype=torch.uint8)
    s13_dummy = torch.empty((2 * intermediate, hidden // 16), dtype=torch.uint8)
    w2_dummy = torch.empty((hidden, intermediate // 2), dtype=torch.uint8)
    s2_dummy = torch.empty((hidden, intermediate // 16), dtype=torch.uint8)
    w13_perm = _maybe_get_cached_w3_w1_permute_indices(cache, w13_dummy, 128, is_gated_act_gemm=True).long().cpu()
    s13_perm = _maybe_get_cached_w3_w1_permute_indices(
        cache, s13_dummy, 128, num_elts_per_sf=16, is_gated_act_gemm=True
    ).long().cpu().numpy()
    w2_perm = get_w2_permute_indices_with_cache(cache, w2_dummy, 128, is_gated_act_gemm=True).long().cpu()
    s2_perm = get_w2_permute_indices_with_cache(
        cache, s2_dummy, 128, num_elts_per_sf=16, is_gated_act_gemm=True
    ).long().cpu().numpy()
    return w13_perm, s13_perm, w2_perm, s2_perm


def load_inkling2_parallax_layer_experts(
    *,
    reader: _ShardReader,
    layer_idx: int,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    parallax: Inkling2ParallaxConfig,
    storage,
    device: torch.device,
    w13_perm: torch.Tensor,
    s13_perm_np: np.ndarray,
    w2_perm: torch.Tensor,
    s2_perm_np: np.ndarray,
    correction_bias: torch.Tensor | None = None,
    gate_softcap: float = 4.0,
    up_softcap: float = 25.0,
) -> Nvfp4CsfLayerWeights:
    """Load all 384 Inkling-2 NVFP4-CSF SiTU experts into Grace HOST_NUMA + hot HBM pool."""
    E, H, I = int(num_experts), int(hidden_size), int(intermediate_size)
    initial_hbm = select_initial_hbm_experts(E, parallax.hbm_active_slots, correction_bias)
    prefix = f"{TEXT_PREFIX}.layers.{layer_idx}.mlp.experts"

    tier = Nvfp4CsfDynamicHostTier(
        num_experts=E,
        hidden_size=H,
        intermediate_size=I,
        hbm_slots=parallax.hbm_slots,
        initial_hbm_experts=initial_hbm,
        storage=storage,
        name=f"layer{layer_idx}.experts",
        num_host_experts=E,
    )
    w13_hbm = persistent_empty((parallax.hbm_slots, 2 * I, H // 2), dtype=torch.uint8, device=device)
    w2_hbm = persistent_empty((parallax.hbm_slots, H, I // 2), dtype=torch.uint8, device=device)
    scalars_hbm = persistent_empty((parallax.hbm_slots, 4), dtype=torch.float32, device=device)
    scalars_hbm.zero_()
    scalars_hbm[:, 3].fill_(float(gate_softcap))
    for t in (w13_hbm, w2_hbm, scalars_hbm):
        record_numeric_tensor(t)

    is_csf = reader.has(f"{prefix}.0.up_proj.weight_scale.csf32_bases")
    scale_suffix = ".weight_scale.csf32_bases" if is_csf else ".weight_scale"
    layer_shards: set[str] = set()
    for e in range(E):
        for proj in ("up_proj", "gate_proj", "down_proj"):
            for suf in (".weight", scale_suffix, ".input_scale", ".weight_scale_2"):
                k = f"{prefix}.{e}.{proj}{suf}"
                if k in reader.weight_map:
                    layer_shards.add(reader.weight_map[k])
    shard_handles = {
        s: safe_open(str(reader.snapshot / s), framework="pt", device="cpu").__enter__()
        for s in layer_shards
    }

    def get_t(name: str) -> torch.Tensor:
        return shard_handles[reader.weight_map[name]].get_tensor(name)

    def get_np(name: str) -> np.ndarray:
        t = get_t(name)
        return t.view(torch.uint8).numpy() if t.dtype == torch.float8_e4m3fn else t.numpy()

    csf_suffixes = ("bases", "codes", "page_bases", "offsets", "exceptions")

    def process_expert(e: int):
        ep = f"{prefix}.{e}"
        up_w = get_t(f"{ep}.up_proj.weight").view(torch.uint8)
        gate_w = get_t(f"{ep}.gate_proj.weight").view(torch.uint8)
        w13_e = torch.cat((up_w, gate_w), dim=0).index_select(0, w13_perm)
        w2_e = get_t(f"{ep}.down_proj.weight").view(torch.uint8).index_select(0, w2_perm)

        w13_gs = float(get_t(f"{ep}.up_proj.weight_scale_2").item())
        w2_gs = float(get_t(f"{ep}.down_proj.weight_scale_2").item())
        a1_inv = 1.0 / float(get_t(f"{ep}.up_proj.input_scale").item())
        a2_inv = 1.0 / float(get_t(f"{ep}.down_proj.input_scale").item())
        gate_sc = w13_gs / a1_inv
        o1_sc = a2_inv
        o2_sc = w2_gs / a2_inv

        tier.w13_host[e].copy_(w13_e)
        tier.w2_host[e].copy_(w2_e)
        tier.scalars_host[e, 0] = o1_sc
        tier.scalars_host[e, 1] = gate_sc
        tier.scalars_host[e, 2] = o2_sc
        tier.scalars_host[e, 3] = float(gate_softcap)

        if is_csf:
            up_p = {c: get_np(f"{ep}.up_proj.weight_scale.csf32_{c}") for c in csf_suffixes}
            gate_p = {c: get_np(f"{ep}.gate_proj.weight_scale.csf32_{c}") for c in csf_suffixes}
            dn_p = {c: get_np(f"{ep}.down_proj.weight_scale.csf32_{c}") for c in csf_suffixes}
            up_s = _decode_csf32_numpy(up_p, I, H // 16)
            gate_s = _decode_csf32_numpy(gate_p, I, H // 16)
            dn_s = _decode_csf32_numpy(dn_p, H, I // 16)
        else:
            up_s = get_np(f"{ep}.up_proj.weight_scale")
            gate_s = get_np(f"{ep}.gate_proj.weight_scale")
            dn_s = get_np(f"{ep}.down_proj.weight_scale")
        s13_raw = np.concatenate((up_s, gate_s), axis=0)
        return a1_inv, s13_raw, dn_s

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with ThreadPoolExecutor(max_workers=16) as pool_ex:
            results = list(pool_ex.map(process_expert, range(E)))
    finally:
        torch.set_num_threads(prev_threads)
        for h in shard_handles.values():
            h.__exit__(None, None, None)

    a1_shared = results[0][0]
    s13_raw_list = [r[1] for r in results]
    s2_raw_list = [r[2] for r in results]
    csf_rows_np, csf_row_bytes = pack_expert_csf_pair_rows(
        s13_raw_list, s13_perm_np, s2_raw_list, s2_perm_np, workers=16
    )
    del s13_raw_list, s2_raw_list
    tier.attach_csf_plane(csf_row_bytes, storage)
    csf_rows_cpu = torch.from_numpy(csf_rows_np)
    assert tier.csf_host is not None
    tier.csf_host.copy_(csf_rows_cpu)

    csf_hbm = persistent_empty((parallax.hbm_slots, csf_row_bytes), dtype=torch.uint8, device=device)
    record_numeric_tensor(csf_hbm)

    # Populate initial hot HBM slots directly from Grace host buffers (zero extra CPU copy)
    hot_indices = torch.tensor(list(initial_hbm), dtype=torch.long)
    w13_hbm[: len(initial_hbm)].copy_(tier.w13_host[hot_indices], non_blocking=True)
    w2_hbm[: len(initial_hbm)].copy_(tier.w2_host[hot_indices], non_blocking=True)
    scalars_hbm[: len(initial_hbm)].copy_(tier.scalars_host[hot_indices], non_blocking=True)
    csf_hbm[: len(initial_hbm)].copy_(csf_rows_cpu[hot_indices], non_blocking=True)

    cold_o1 = persistent_copy(tier.scalars_host[:, 0].to(device=device).contiguous())
    cold_o1g = persistent_copy(tier.scalars_host[:, 1].to(device=device).contiguous())
    cold_o2 = persistent_copy(tier.scalars_host[:, 2].to(device=device).contiguous())
    gate_alpha_hbm = persistent_empty((parallax.hbm_slots,), dtype=torch.float32, device=device).fill_(float(gate_softcap))
    gate_alpha_cold = persistent_empty((E,), dtype=torch.float32, device=device).fill_(float(gate_softcap))
    gate_beta_hbm = persistent_empty((parallax.hbm_slots,), dtype=torch.float32, device=device).fill_(float(up_softcap))
    gate_beta_cold = persistent_empty((E,), dtype=torch.float32, device=device).fill_(float(up_softcap))
    input_global_scale = persistent_empty((1,), dtype=torch.float32, device=device).fill_(float(a1_shared))
    for t in (cold_o1, cold_o1g, cold_o2, gate_alpha_hbm, gate_alpha_cold, gate_beta_hbm, gate_beta_cold, input_global_scale):
        record_numeric_tensor(t)

    return Nvfp4CsfLayerWeights(
        layer_idx=layer_idx,
        num_experts=E,
        hbm_slots=parallax.hbm_slots,
        hidden_size=H,
        intermediate_size=I,
        w13_hbm=w13_hbm,
        w2_hbm=w2_hbm,
        scalars_hbm=scalars_hbm,
        cold_o1=cold_o1,
        cold_o1g=cold_o1g,
        cold_o2=cold_o2,
        gate_alpha_hbm=gate_alpha_hbm,
        gate_alpha_cold=gate_alpha_cold,
        gate_beta_hbm=gate_beta_hbm,
        gate_beta_cold=gate_beta_cold,
        input_global_scale=input_global_scale,
        csf_hbm=csf_hbm,
        csf_row_bytes=csf_row_bytes,
        host_tier=tier,
    )


def load_inkling2_parallax_weights(
    snapshot: Path,
    device: torch.device,
    *,
    parallax: Inkling2ParallaxConfig,
    storage,
    drafting: bool = True,
    decoder_layers: int | None = None,
    draft_head_quantization: str | None = "nvfp4",
    markov_head_quantization: str | None = "nvfp4",
    progress=None,
) -> ParallaxModelWeights:
    """Load Inkling-2-Small onto GB300 HBM + Grace HOST_NUMA for single-GPU Parallax."""
    snapshot = Path(snapshot).resolve()
    config = ModelConfig.load(snapshot)
    c = config.text
    shard = TensorParallelShard(0, 1)
    count = c.layers if decoder_layers is None else int(decoder_layers)
    before = allocated_tensor_bytes(device)
    w13_perm, s13_perm_np, w2_perm, s2_perm_np = _trtllm_row_permutations(c.hidden, c.intermediate)

    reader = _ShardReader(snapshot)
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

        embedding = load_vocab(TEXT_PREFIX + ".embed_tokens.weight")
        unembedding = load_vocab("lm_head.weight")
        final_norm = load_dev(TEXT_PREFIX + ".norm.weight")
        embedding_norm = load_dev(TEXT_PREFIX + ".embed_norm.weight")
        output_query = scaled_query(reader.tensor(TEXT_PREFIX + ".final_input.query").to(device), c.hidden)

        layers: list[ParallaxLayerWeights] = []
        for idx in range(count):
            t0 = time.monotonic()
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
            correction_cpu = reader.tensor(f"{prefix}.mlp.gate.e_score_correction_bias").float()
            experts = load_inkling2_parallax_layer_experts(
                reader=reader,
                layer_idx=idx,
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
                correction_bias=correction_cpu,
            )
            router_cpu = maybe_exact_bf16_router(reader.tensor(prefix + ".mlp.gate.weight"))
            router = persistent_copy(router_cpu.to(device=device, non_blocking=True).contiguous())
            correction = persistent_copy(correction_cpu.to(device=device, non_blocking=True).contiguous())
            del correction_cpu
            attn_conv = load_dev(prefix + ".post_attention_convolution.conv1d.weight")
            mlp_conv = load_dev(prefix + ".post_mlp_convolution.conv1d.weight")
            mlp_norm = load_dev(prefix + ".post_attention_layernorm.weight")
            attn_query = (
                None
                if idx == 0
                else scaled_query(reader.tensor(prefix + ".attention_input.query").to(device), c.hidden)
            )
            mlp_query = scaled_query(reader.tensor(prefix + ".mlp_input.query").to(device), c.hidden)
            layers.append(
                ParallaxLayerWeights(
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
            )
            if progress is not None and ((idx + 1) % 8 == 0 or idx == 0 or idx + 1 == count):
                progress(
                    f"Loaded Parallax layer {idx + 1}/{count} ({time.monotonic() - t0:.1f}s, "
                    f"csf_row={experts.csf_row_bytes}B)"
                )
    finally:
        reader.close()

    draft = None
    if drafting:
        draft = DraftWeights.load(
            snapshot,
            config,
            device,
            shard,
            target_head=unembedding,
            progress=progress,
            draft_head_quantization=draft_head_quantization,
            markov_head_quantization=markov_head_quantization,
        )

    return ParallaxModelWeights(
        config=config,
        parallax=parallax,
        shard=shard,
        layers=tuple(layers),
        embedding=embedding,
        embedding_norm=embedding_norm,
        final_norm=final_norm,
        output_query=output_query,
        unembedding=unembedding,
        allocated_bytes=allocated_tensor_bytes(device) - before,
        draft=draft,
    )
